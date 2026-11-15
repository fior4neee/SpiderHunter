import base64
import json
import logging
import os
import re
import time
from http import HTTPStatus
from io import BytesIO

from openai import AzureOpenAI
from typing import Dict, List, Optional, Tuple, Any, TypedDict
import dashscope
from groq import Groq
import google.generativeai as genai
import openai
import requests
import tiktoken
import signal

logger = logging.getLogger("api-llms")


def _flatten_messages_for_vllm(messages):
    """
    Converts the multi-modal message format used throughout the codebase
    (content: [{"type": "text", "text": "..."}]) to plain string content
    that text-only vLLM models expect.
    """
    flat = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            content = "\n".join(text_parts)
        flat.append({"role": role, "content": content})
    return flat


def _vllm_retry_with_smaller_budget(endpoint, request_body):
    """Re-send a vLLM request that overflowed the context window, halving
    max_tokens (down to 1024) until it fits. Returns the usual
    (ok, message, seq_logprob) triple; (False, "context_length_exceeded", None)
    if the prompt alone is too long."""
    while True:
        try:
            response = requests.post(endpoint, json=request_body, timeout=300)
            if response.status_code == 400 and "maximum context length" in response.text:
                current = request_body["max_tokens"]
                if current <= 1024:
                    logger.warning("Context length exceeded even with max_tokens=%d", current)
                    return False, "context_length_exceeded", None
                request_body["max_tokens"] = max(1024, current // 2)
                logger.warning("Still over context; retrying with max_tokens=%d", request_body["max_tokens"])
                continue
            response.raise_for_status()
            choice = response.json()["choices"][0]
            output_message = re.sub(r"<think>.*?</think>\s*", "", choice["message"]["content"], flags=re.DOTALL)
            seq_logprob = None
            if choice.get("logprobs") and choice["logprobs"].get("content"):
                token_logprobs = [t["logprob"] for t in choice["logprobs"]["content"] if t.get("logprob") is not None]
                if token_logprobs:
                    seq_logprob = sum(token_logprobs)
            return True, output_message, seq_logprob
        except Exception as e:
            logger.error("vLLM retry failed: %s", e)
            return False, "unknown_error", None


# How long a model call waits for the server to become reachable again (an SSH tunnel
# that dropped and is reconnecting) before it counts as a failed attempt
VLLM_CONNECT_WAIT_SECONDS = float(os.environ.get("VLLM_CONNECT_WAIT_SECONDS", "900"))
VLLM_CONNECT_POLL_SECONDS = 10.0


def _post_waiting_for_connection(endpoint, request_body, timeout=300):
    """requests.post that sits out a dropped connection. A refused or reset connection
    says nothing about the request itself, so it is retried every few seconds for up to
    VLLM_CONNECT_WAIT_SECONDS instead of using up the caller's three attempts (which a
    one-minute tunnel drop exhausts). Other errors are raised at once."""
    deadline = None
    while True:
        try:
            return requests.post(endpoint, json=request_body, timeout=timeout)
        except requests.exceptions.ConnectionError as e:
            if isinstance(e, requests.exceptions.Timeout):
                raise
            now = time.time()
            if deadline is None:
                deadline = now + VLLM_CONNECT_WAIT_SECONDS
                logger.warning("vLLM unreachable (%s); waiting up to %.0fs for the connection to return",
                               str(e)[:120], VLLM_CONNECT_WAIT_SECONDS)
            if now >= deadline:
                raise
            time.sleep(VLLM_CONNECT_POLL_SECONDS)


def call_llm(payload):
    model = payload["model"]
    stop = ["Observation:","\n\n\n\n","\n \n \n"]

    if model.startswith("local/"):
        local_model_name = model[len("local/"):]
        local_base_url = os.environ.get("LOCAL_API_BASE", "https://localhost:8000")
        endpoint = f"{local_base_url}/v1/chat/completions"

        flat_messages = _flatten_messages_for_vllm(payload["messages"])
        local_max_tokens = payload.get("max_tokens", 16384)
        request_body = {
            "model": local_model_name,
            "messages": flat_messages,
            "max_tokens": local_max_tokens,
            "temperature": payload.get("temperature", 0.5),
            "top_p": payload.get("top_p", 0.9),
            "stop": stop,
            "stream": True,
        }

        api_key = os.environ.get("LOCAL_API_KEY")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        logger.info("Generating content with local model (streaming): %s at %s (max_tokens capped to %d)", local_model_name, local_base_url, local_max_tokens)

        for i in range(3):
            try:
                response = requests.post(endpoint, json=request_body, headers=headers, timeout=600, stream=True)
                response.raise_for_status()

                output_message = ""
                for line in response.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8")
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {})
                        if "content" in delta:
                            output_message += delta["content"]
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

                    hit_stop = False
                    for s in stop:
                        idx = output_message.find(s)
                        if idx != -1:
                            output_message = output_message[:idx]
                            hit_stop = True
                            break
                    if hit_stop:
                        break

                output_message = re.sub(r"<think>.*?</think>\s*", "", output_message, flags=re.DOTALL)
                return True, output_message.strip(), None
            except Exception as e:
                logger.error("Local model call failed: %s", e)
                if hasattr(e, "response") and e.response is not None:
                    try:
                        error_info = e.response.json()
                        code_value = error_info.get("error", {}).get("code", "unknown_error")
                        if code_value == "context_length_exceeded":
                            logger.warning("Context length exceeded — returning immediately (no retry)")
                            return False, code_value, None
                    except Exception:
                        pass
                if i < 2:
                    logger.error("Retrying (%d/3)...", i + 1)
                    time.sleep(4 * (2 ** (i + 1)))
        return False, "unknown_error", None

    elif model.startswith("vllm/"):
        vllm_model_name = model[len("vllm/"):]
        vllm_base_url = os.environ.get("VLLM_API_BASE", "http://192.168.102.3:8000")
        endpoint = f"{vllm_base_url}/v1/chat/completions"

        flat_messages = _flatten_messages_for_vllm(payload["messages"])
        vllm_max_tokens = payload.get("max_tokens", 16384)
        max_model_len = int(os.environ.get("VLLM_MAX_MODEL_LEN", "32768"))
        prompt_est = sum(len(m.get("content", "")) for m in flat_messages) // 3
        if prompt_est + vllm_max_tokens > max_model_len:
            capped = max(512, max_model_len - prompt_est)
            logger.warning(
                "Prompt ~%d + max_tokens %d > max_model_len %d; capping max_tokens to %d",
                prompt_est, vllm_max_tokens, max_model_len, capped,
            )
            vllm_max_tokens = capped
        request_body = {
            "model": vllm_model_name,
            "messages": flat_messages,
            "max_tokens": vllm_max_tokens,
            "temperature": payload.get("temperature", 0.5),
            "top_p": payload.get("top_p", 0.9),
            "stop": stop,
            "logprobs": True,
            "top_logprobs": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        logger.info("Generating content with vLLM model: %s at %s (max_tokens=%d)", vllm_model_name, vllm_base_url, vllm_max_tokens)

        for i in range(3):
            try:
                response = _post_waiting_for_connection(endpoint, request_body, timeout=300)
                response.raise_for_status()
                resp_json = response.json()
                choice = resp_json["choices"][0]
                output_message = choice["message"]["content"]
                output_message = re.sub(r"<think>.*?</think>\s*", "", output_message, flags=re.DOTALL)

                seq_logprob = None
                if choice.get("logprobs") and choice["logprobs"].get("content"):
                    token_logprobs = [t["logprob"] for t in choice["logprobs"]["content"] if t.get("logprob") is not None]
                    if token_logprobs:
                        seq_logprob = sum(token_logprobs)

                return True, output_message, seq_logprob
            except Exception as e:
                logger.error("vLLM call failed: %s", e)
                if hasattr(e, "response") and e.response is not None:
                    try:
                        error_body = e.response.text
                        logger.error("vLLM error body: %s", error_body[:500])
                        error_info = e.response.json()
                        code_value = error_info.get("error", {}).get("code", "unknown_error")
                    except Exception:
                        error_body, code_value = "", "unknown_error"
                    # Prompt + requested output exceeds the context window. The local
                    # estimate (chars/3) undercounts dense text such as DDL or JSON, so
                    # shrink the output budget and retry at once instead of backing off.
                    # Only when even a small output budget does not fit do we report
                    # context_length_exceeded so the agent drops old turns.
                    if code_value == "context_length_exceeded" or "maximum context length" in error_body:
                        current = request_body["max_tokens"]
                        if current > 1024:
                            request_body["max_tokens"] = max(1024, current // 2)
                            logger.warning(
                                "Prompt + max_tokens %d exceeds context; retrying with max_tokens=%d",
                                current, request_body["max_tokens"],
                            )
                            return _vllm_retry_with_smaller_budget(endpoint, request_body)
                        logger.warning("Context length exceeded even with max_tokens=%d", current)
                        return False, "context_length_exceeded", None
                if i < 2:
                    logger.error("Retrying (%d/3)...", i + 1)
                    time.sleep(4 * (2 ** (i + 1)))
        return False, "unknown_error", None

    elif model.startswith("gpt"):
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"
        }
        logger.info("Generating content with GPT model: %s", model)
        

        for i in range(3):
            try:
                response = requests.post(
                            "https://api.openai.com/v1/chat/completions",
                            headers=headers,
                            json=payload
                        )
                response.raise_for_status()
                output_message = response.json()['choices'][0]['message']['content']
                # logger.info(f"Input: \n{payload['messages']}\nOutput:{response}")
                return True, output_message
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                if hasattr(e, 'response') and e.response is not None:
                    error_info = e.response.json()  
                    code_value = error_info['error']['code']
                    if code_value == "content_filter":
                        if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
                            payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                    if code_value == "context_length_exceeded":
                        return False, code_value        
                else:
                    code_value = 'unknown_error'
                logger.error("Retrying ...")
                time.sleep(4 * (2 ** (i + 1)))
        return False, code_value
    
    elif model.startswith("o1"):
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"
        }
        logger.info("Generating content with GPT model: %s", model)
        
        messages = payload["messages"]
        top_p = payload["top_p"]
        temperature = payload["temperature"]
            
            
        o1_messages = []

        for i, message in enumerate(messages):
            o1_message = {
                "role": message["role"] if message["role"] != "system" else "user",
                "content": ""
            }
            for part in message["content"]:
                o1_message['content'] = part['text'] if part['type'] == "text" else ""
                
                o1_messages.append(o1_message)

        payload["messages"] = o1_messages
        payload["max_completion_tokens"] = 10000
        del payload['max_tokens']
        del payload["temperature"]
        del payload["top_p"]

        for i in range(3):
            try:
                response = requests.post(
                            "https://api.openai.com/v1/chat/completions",
                            headers=headers,
                            json=payload
                        )
                output_message = response.json()['choices'][0]['message']['content']
                # logger.info(f"Input: \n{payload['messages']}\nOutput:{response}")
                return True, output_message
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                logger.error("Retrying ...")
                time.sleep(10 * (2 ** (i + 1)))
        return False, code_value

    elif model.startswith("azure"):
        client = AzureOpenAI(
            api_key = os.environ['AZURE_API_KEY'],  
            api_version = "2024-02-15-preview",
            azure_endpoint = os.environ['AZURE_ENDPOINT']
            )
        model_name = model.split("/")[-1]
        for i in range(3):
            try:
                response = client.chat.completions.create(model=model_name,messages=payload['messages'], max_tokens=payload['max_tokens'], top_p=payload['top_p'], temperature=payload['temperature'], stop=stop)
                response = response.choices[0].message.content
                # logger.info(f"Input: \n{payload['messages']}\nOutput:{response}")
                return True, response
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                error_info = e.response.json()  
                code_value = error_info['error']['code']
                if code_value == "content_filter":
                    if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
                        payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                if code_value == "context_length_exceeded":
                    return False, code_value        
                logger.error("Retrying ...")
                time.sleep(10 * (2 ** (i + 1)))
        return False, code_value
        
    elif model.startswith("claude"):
        messages = payload["messages"]
        max_tokens = payload["max_tokens"]
        top_p = payload["top_p"]
        temperature = payload["temperature"]

        gemini_messages = []

        for i, message in enumerate(messages):
            gemini_message = {
                "role": message["role"],
                "content": []
            }
            assert len(message["content"]) in [1, 2], "One text, or one text with one image"
            for part in message["content"]:

                if part['type'] == "image_url":
                    image_source = {}
                    image_source["type"] = "base64"
                    image_source["media_type"] = "image/png"
                    image_source["data"] = part['image_url']['url'].replace("data:image/png;base64,", "")
                    gemini_message['content'].append({"type": "image", "source": image_source})

                if part['type'] == "text":
                    gemini_message['content'].append({"type": "text", "text": part['text']})

            gemini_messages.append(gemini_message)
        
        if gemini_messages[0]['role'] == "system":
            gemini_system_message_item = gemini_messages[0]['content'][0]
            gemini_messages[1]['content'].insert(0, gemini_system_message_item)
            gemini_messages.pop(0)


        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {os.environ["GEMINI_API_KEY"]}',
            'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
            'Content-Type': 'application/json'
        }  
        
        payload = json.dumps({"model": model,"messages": gemini_messages,"max_tokens": max_tokens,"temperature": temperature,"top_p": top_p})


        
        for i in range(3):
            try:
                response = requests.request("POST", "https://api2.aigcbest.top/v1/chat/completions", headers=headers, data=payload)
                logger.info(f"response_code {response.status_code}")
                if response.status_code == 200:
                    return True, response.json()['choices'][0]['message']['content']
                else:
                    error_info = response.json()  
                    code_value = error_info['error']['code']
                    if code_value == "content_filter":
                        if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
                            payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                    if code_value == "context_length_exceeded":
                        return False, code_value
                    logger.error("Retrying ...")
                    time.sleep(10 * (2 ** (i + 1)))
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                time.sleep(10 * (2 ** (i + 1)))
                code_value = "context_length_exceeded"
        return False, code_value
                           

    elif model.startswith("mixtral"):
        messages = payload["messages"]
        max_tokens = payload["max_tokens"]
        top_p = payload["top_p"]
        temperature = payload["temperature"]

        mistral_messages = []

        for i, message in enumerate(messages):
            mistral_message = {
                "role": message["role"],
                "content": ""
            }

            for part in message["content"]:
                mistral_message['content'] = part['text'] if part['type'] == "text" else ""

            mistral_messages.append(mistral_message)

        client = Groq(
            api_key=os.environ.get("GROQ_API_KEY"),
        )

        for i in range(2):
            try:
                logger.info("Generating content with model: %s", model)
                response = client.chat.completions.create(
                    messages=mistral_messages,
                    model=model,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    temperature=temperature,
                    stop = stop
                )
                return True, response.choices[0].message.content
                
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                time.sleep(10 * (2 ** (i + 1)))
                if hasattr(e, 'response'):
                    error_info = e.response.json()  
                    code_value = error_info['error']['code']
                    if code_value == "content_filter":
                        if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
                            payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                    if code_value == "context_length_exceeded":
                        return False, code_value        
                else:
                    code_value = ""
                logger.error("Retrying ...") 

        return False, code_value
        
    # elif model.startswith("llama"):
    #     messages = payload["messages"]
    #     max_tokens = payload["max_tokens"]
    #     top_p = payload["top_p"]
    #     temperature = payload["temperature"]

    #     llama_messages = []

    #     for i, message in enumerate(messages):
    #         llama_message = {
    #             "role": message["role"],
    #             "content": ""
    #         }
    #         for part in message["content"]:
    #             llama_message['content'] = part['text'] if part['type'] == "text" else ""
    #             llama_messages.append(llama_message)   
    #         llama_messages.append(llama_message)

    #     for i in range(3):
    #         try:
    #             logger.info("Generating content with model: %s", model)
    #             response = dashscope.Generation.call(
    #                 model=model,
    #                 messages=llama_messages,
    #                 result_format="message",
    #                 max_length=max_tokens,
    #                 top_p=top_p,
    #                 temperature=temperature,
    #                 stop = stop
    #             )
    #             import pdb; pdb.set_trace()
    #             return True, response['output']['choices'][0]['message']['content']

    #         except Exception as e:
    #             logger.error("Failed to call LLM: " + str(e))
    #             time.sleep(4 * (2 ** (i + 1)))
    #             if hasattr(e, 'response'):
    #                 error_info = e.response.json()  
    #                 code_value = error_info['error']['code']
    #                 if code_value == "content_filter":
    #                     if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
    #                         payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
    #             else:
    #                 code_value = "context_length_exceeded"
    #             logger.error("Retrying ...")
    #     return False, code_value
    
    
    
    elif model.startswith("deepseek"):
        
        messages = payload["messages"]
        max_tokens = payload["max_tokens"]
        top_p = payload["top_p"]
        temperature = payload["temperature"]
        from openai import OpenAI
        
        deepseek_messages = []

        for i, message in enumerate(messages):
            deepseek_message = {
                "role": message["role"],
                "content": ""
            }
            for part in message["content"]:
                deepseek_message['content'] = part['text'] if part['type'] == "text" else ""
                deepseek_messages.append(deepseek_message)
        client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")
        for i in range(3):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=deepseek_messages,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    temperature=temperature
                )
                output_message = json.loads(response.json())['choices'][0]['message']['content']
                return True, output_message
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                if hasattr(e, 'response') and e.response is not None:
                    error_info = e.response.json()  
                    code_value = error_info['error']['code']

                    if code_value == "content_filter":
                        last_message = messages[-1]
                        if 'content' in last_message and isinstance(last_message['content'], str):
                            if not last_message['content'].endswith("They do not represent any real events or entities. ]"):
                                last_message['content'] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                        else:
                            logger.error("Unexpected message structure in 'messages'. Skipping content modification.")
                    elif code_value == "context_length_exceeded":
                        return False, code_value        
                else:
                    code_value = 'unknown_error'
                
                logger.error("Retrying ...")
                time.sleep(10 * (2 ** (i + 1)))
            return False, code_value


        
    elif model.startswith("qwen") or model.startswith("Qwen") or model.startswith("llama3.1"):
        messages = payload["messages"]
        max_tokens = payload["max_tokens"]
        top_p = payload["top_p"]
        temperature = payload["temperature"]
        
        if model.startswith("llama3.1"):
            max_tokens = 2000

        qwen_messages = []

        for i, message in enumerate(messages):
            qwen_message = {
                "role": message["role"],
                "content": []
            }
            assert len(message["content"]) in [1, 2], "One text, or one text with one image"
            for part in message["content"]:
                qwen_message['content'].append({"text": part['text']}) if part['type'] == "text" else None

            qwen_messages.append(qwen_message)

        for i in range(3):
            try:
                logger.info("Generating content with model: %s", model)
                response = dashscope.Generation.call(
                    model=model,
                    messages=qwen_messages,
                    result_format="message",
                    max_length=max_tokens,
                    top_p=top_p,
                    temperature=temperature,
                    stop = stop
                )
                return True, response['output']['choices'][0]['message']['content']

            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                time.sleep(3 * (2 ** (i + 1)))
                if hasattr(e, 'response'):
                    error_info = e.response.json()  
                    code_value = error_info['error']['code']
                    if code_value == "content_filter":
                        if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
                            payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                else:
                    code_value = "context_length_exceeded"
                logger.error("Retrying ...")
        return False, code_value


        
    elif model.startswith("codellama") or model.startswith("mistralai"):
        messages = payload["messages"]
        max_tokens = payload["max_tokens"]
        if model == "codellama/CodeLlama-70b-Instruct-hf":
            max_tokens = 800
        top_p = payload["top_p"]
        temperature = payload["temperature"]

        mistral_messages = []

        for i, message in enumerate(messages):
            mistral_message = {
                "role": message["role"],
                "content": ""
            }

            for part in message["content"]:
                mistral_message['content'] = part['text'] if part['type'] == "text" else ""

            mistral_messages.append(mistral_message)

        from openai import OpenAI

        client = OpenAI(api_key=os.environ["TOGETHER_API_KEY"],
                        base_url='https://api.together.xyz',
                        )

        for i in range(3):
            try:
                logger.info("Generating content with model: %s", model)
                response = client.chat.completions.create(
                    messages=mistral_messages,
                    model=model,
                    max_tokens=max_tokens,
                    top_p=top_p,
                    temperature=temperature
                )
                return True, response.choices[0].message.content
                
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                time.sleep(10 * (2 ** (i + 1)))
                # if hasattr(e, 'response'):
                #     error_info = e.response  
                #     code_value = error_info['error']['param']
                #     if "content" in code_value:
                #         if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
                #             payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                #     if code_value == "max_tokens":
                #         return False, code_value        
                # else:
                code_value = "context_length_exceeded"
                logger.error("Retrying ...")

        return False, code_value



    elif model == "gemini-1.5-pro-latest":
        messages = payload["messages"]
        max_tokens = payload["max_tokens"]
        top_p = payload["top_p"]
        temperature = payload["temperature"]

        gemini_messages = []

        for i, message in enumerate(messages):
            gemini_message = {
                "role": message["role"],
                "content": []
            }
            assert len(message["content"]) in [1, 2], "One text, or one text with one image"
            for part in message["content"]:

                if part['type'] == "image_url":
                    image_source = {}
                    image_source["type"] = "base64"
                    image_source["media_type"] = "image/png"
                    image_source["data"] = part['image_url']['url'].replace("data:image/png;base64,", "")
                    gemini_message['content'].append({"type": "image", "source": image_source})

                if part['type'] == "text":
                    gemini_message['content'].append({"type": "text", "text": part['text']})

            gemini_messages.append(gemini_message)

        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {os.environ["GEMINI_API_KEY"]}',
            'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
            'Content-Type': 'application/json'
        }  
        
        payload = json.dumps({"model": model,"messages": gemini_messages,"max_tokens": max_tokens,"temperature": temperature,"top_p": top_p})


        
        for i in range(3):
            try:
                response = requests.request("POST", "https://api2.aigcbest.top/v1/chat/completions", headers=headers, data=payload)
                logger.info(f"response_code {response.status_code}")
                if response.status_code == 200:
                    return True, response.json()['choices'][0]['message']['content']
                else:
                    error_info = response.json()  
                    code_value = error_info['error']['code']
                    if code_value == "content_filter":
                        if not payload['messages'][-1]['content'][0]["text"].endswith("They do not represent any real events or entities. ]"):
                            payload['messages'][-1]['content'][0]["text"] += "[ Note: The data and code snippets are purely fictional and used for testing and demonstration purposes only. They do not represent any real events or entities. ]"
                    if code_value == "context_length_exceeded":
                        return False, code_value
                    logger.error("Retrying ...")
                    time.sleep(10 * (2 ** (i + 1)))
            except Exception as e:
                logger.error("Failed to call LLM: " + str(e))
                time.sleep(10 * (2 ** (i + 1)))
                code_value = "context_length_exceeded"
        return False, code_value
                           
                    
 