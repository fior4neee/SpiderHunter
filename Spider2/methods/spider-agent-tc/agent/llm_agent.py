import random
import json
import os
import time
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import threading
import glob
from copy import deepcopy
import requests

from file_manager import FileManager
from message_processor import MessageProcessor
from prompt_builders import get_prompt_builder

class LLMAgent:
    def __init__(self, args):
        self.args = args
        self.model_client = OpenAI(
            base_url=os.getenv("OPENAI_API_BASE"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        
        self.file_manager = FileManager(args)
        self.message_processor = MessageProcessor(args)
        
        self.prompt_builder = get_prompt_builder(args.prompt_strategy)
        
        self.processed_instances = defaultdict(int)
        
    def call_llm(self, messages, instance_id=None, round_num=None):
        """Call LLM with retry mechanism. Supports vLLM via 'vllm/' model prefix."""
        max_retries = 500
        retry_count = 0

        if self.args.model.startswith("vllm/"):
            return self._call_vllm(messages, instance_id, round_num)

        while retry_count < max_retries:
            try:
                response = self.model_client.chat.completions.create(
                    model=self.args.model,
                    messages=messages,
                    temperature=self.args.temperature,
                    top_p=self.args.top_p,
                    max_tokens=self.args.max_new_tokens,
                    n=1,
                )

                content = response.choices[0].message.content
                if content:
                    return content
                else:
                    raise Exception("Empty response content")

            except Exception as e:
                retry_count += 1
                instance_info = f" for {instance_id}" if instance_id else ""
                round_info = f" (round {round_num})" if round_num is not None else ""
                print(f"LLM Error{instance_info}{round_info}: {e}. Retrying ({retry_count}/{max_retries})...")

                if retry_count >= max_retries:
                    return f"ERROR: Failed to get response after {max_retries} retries"

                # Exponential backoff with jitter for rate limits
                sleep_time = min(2 ** retry_count, 30) + random.uniform(0, 1)
                if "429" in str(e) or "rate_limit" in str(e).lower():
                    sleep_time = max(5, sleep_time) # Ensure we wait at least 5s for rate limits
                time.sleep(sleep_time)

        return "ERROR: Unexpected exit from retry loop"

    def _call_vllm(self, messages, instance_id=None, round_num=None):
        """Route to vLLM OpenAI-compatible endpoint with logprob extraction."""
        vllm_model_name = self.args.model[len("vllm/"):]
        vllm_base_url = os.environ.get("VLLM_API_BASE", "http://192.168.102.3:8000")
        endpoint = f"{vllm_base_url}/v1/chat/completions"
        stop = ["Observation:", "\n\n\n\n", "\n \n \n"]

        request_body = {
            "model": vllm_model_name,
            "messages": messages,
            "max_tokens": self.args.max_new_tokens,
            "temperature": self.args.temperature,
            "top_p": self.args.top_p,
            "stop": stop,
            "logprobs": True,
            "top_logprobs": 1,
        }

        for i in range(3):
            try:
                response = requests.post(endpoint, json=request_body, timeout=300)
                response.raise_for_status()
                resp_json = response.json()
                content = resp_json["choices"][0]["message"]["content"]
                if content:
                    return content
                else:
                    raise Exception("Empty response content")
            except Exception as e:
                instance_info = f" for {instance_id}" if instance_id else ""
                round_info = f" (round {round_num})" if round_num is not None else ""
                print(f"vLLM Error{instance_info}{round_info}: {e}. Retrying ({i+1}/3)...")
                time.sleep(4 * (2 ** (i + 1)))

        return "ERROR: Failed to get vLLM response after 3 retries"
    
    def process_single_item(self, item, rollout_idx):
        """Process a single item with specified rollout index"""
        instance_id = item["instance_id"]

        if self.processed_instances[instance_id] >= self.args.rollout_number:
            print(f"Skipping {instance_id} rollout {rollout_idx + 1} (already completed {self.processed_instances[instance_id]} valid rollouts)")
            return None
        
        try:
            messages = self.prompt_builder.build_initial_prompt(item, self.args)
            conversation_history = deepcopy(messages)
            terminated = False
            
            for round_num in range(self.args.max_rounds):
                print(f"Processing {instance_id} rollout {rollout_idx + 1}, round {round_num + 1}")

                llm_response = self.call_llm(messages, instance_id, round_num + 1)
                
                if llm_response.startswith("ERROR:"):
                    print(f"Failed to get valid LLM response for {instance_id}")
                    error_result = {
                        "instance_id": instance_id,
                        "rollout_idx": rollout_idx,
                        "error": llm_response,
                        "round_failed": round_num + 1,
                        "terminated": False
                    }
                    self.file_manager.add_single_result(error_result)
                    return error_result
                
                result = self.message_processor.process_round(
                    llm_response, item, messages, conversation_history
                )
                
                if result.get("terminated"):
                    terminated = True
                    break
                
                if result.get("continue"):
                    continue
            
            result = {
                "instance_id": instance_id,
                "rollout_idx": rollout_idx,
                "conversation": conversation_history,
                "final_messages": messages,
                "terminated": terminated
            }
            
            self.file_manager.add_single_result(result)
            
            status = "TERMINATED" if terminated else "INCOMPLETE"
            print(f"Completed: {instance_id} (rollout {rollout_idx + 1}/{self.args.rollout_number}) - {status}")
            
            return result
            
        except Exception as e:
            error_result = {
                "instance_id": instance_id,
                "rollout_idx": rollout_idx,
                "error": str(e),
                "terminated": False
            }
            
            self.file_manager.add_single_result(error_result)
            print(f"Error processing {instance_id} rollout {rollout_idx + 1}: {str(e)}")
            return error_result
    
    def run(self):
        """Main execution function"""
        existing_results = self.file_manager.load_existing_results()
        self.processed_instances = self.file_manager.processed_instances
        os.makedirs(self.args.output_folder, exist_ok=True)
        
        with open(self.args.input_file, 'r', encoding='utf-8') as f:
            items = [json.loads(line) for line in f]

        random.shuffle(items)
        
        tasks_to_process = []
        for item in items:
            instance_id = item["instance_id"]
            current_valid_rollouts = self.processed_instances[instance_id]
            
            for rollout_idx in range(current_valid_rollouts, self.args.rollout_number):
                tasks_to_process.append((item, rollout_idx))
        
        total_expected = len(items) * self.args.rollout_number
        total_existing = sum(self.processed_instances.values())
        
        print(f"Total items: {len(items)}")
        print(f"Rollout number: {self.args.rollout_number}")
        print(f"Prompt strategy: {self.args.prompt_strategy}")
        print(f"Total expected tasks: {total_expected}")
        print(f"Valid completed tasks: {total_existing}")
        print(f"Tasks to process: {len(tasks_to_process)}")
        
        if not tasks_to_process:
            print("All rollouts have been completed successfully!")
            return
        
        completed_count = 0
        with ThreadPoolExecutor(max_workers=self.args.num_threads) as executor:
            future_to_task = {
                executor.submit(self.process_single_item, item, rollout_idx): (item, rollout_idx)
                for item, rollout_idx in tasks_to_process
            }
            
            for future in as_completed(future_to_task):
                item, rollout_idx = future_to_task[future]
                try:
                    result = future.result()
                    if result is not None:
                        completed_count += 1
                        print(f"===========================================================")
                        print(f"Progress: [{completed_count}/{len(tasks_to_process)}] Completed {item['instance_id']}")
                        print(f"===========================================================")
                except Exception as e:
                    print(f"Unexpected error processing {item['instance_id']} rollout {rollout_idx + 1}: {str(e)}")
        
        print(f"All processing completed! Results saved to: {self.args.output_folder}")
        print(f"Total processed in this run: {completed_count}")