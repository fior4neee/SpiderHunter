import base64
import json
import logging
import os
import re
import time
import uuid
from http import HTTPStatus
from io import BytesIO
from typing import Dict, List, Optional, Tuple, Any, TypedDict

from spider_agent.agent.prompts import BIGQUERY_SYSTEM, LOCAL_SYSTEM, DBT_SYSTEM, SNOWFLAKE_SYSTEM, REFERENCE_PLAN_SYSTEM
from spider_agent.agent.action import (
    Action, Bash, Terminate, CreateFile, EditFile, LOCAL_DB_SQL, BIGQUERY_EXEC_SQL, SNOWFLAKE_EXEC_SQL,
    BQ_GET_TABLES, BQ_GET_TABLE_INFO, BQ_SAMPLE_ROWS,
    Add_memory, Update_memory, Delete_memory, Retrieve_memory, Summary_context, Filter_context
)
from spider_agent.agent.memory import MemoryStore, ContextManager
from spider_agent.envs.spider_agent import Spider_Agent_Env
from spider_agent.agent.models import call_llm

logger = logging.getLogger("spider_agent")

MEMORY_ACTION_CLASSES = [
    Add_memory, Update_memory, Delete_memory, Retrieve_memory, Summary_context, Filter_context
]


class PromptAgent:
    def __init__(
        self,
        model="gpt-4",
        max_tokens=1500,
        top_p=0.9,
        temperature=0.5,
        max_memory_length=10,
        max_steps=15,
        use_plan=False
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.max_memory_length = max_memory_length
        self.max_steps = max_steps
        
        self.thoughts = []
        self.responses = []
        self.actions = []
        self.observations = []
        self.system_message = ""
        self.history_messages = []
        self.env = None
        self.codes = []
        self.work_dir = "/workspace"
        self.use_plan = use_plan

        # AgeMem Memory Store & Context Manager
        self.memory_store = MemoryStore()
        self.context_manager = ContextManager()
        
    def set_env_and_task(self, env: Spider_Agent_Env):
        self.env = env
        self.thoughts = []
        self.responses = []
        self.actions = []
        self.observations = []
        self.codes = []
        self.history_messages = []
        self.instruction = self.env.task_config['question']

        # Include base domain actions + memory actions
        base_actions = []
        if self.env.task_config['type'] == 'Bigquery':
            base_actions = [Bash, Terminate, BIGQUERY_EXEC_SQL, CreateFile, EditFile]
        elif self.env.task_config['type'] == 'Snowflake':
            base_actions = [Bash, Terminate, SNOWFLAKE_EXEC_SQL, CreateFile, EditFile]
        elif self.env.task_config['type'] in ['Local', 'DBT']:
            base_actions = [Bash, Terminate, CreateFile, EditFile, LOCAL_DB_SQL]
        else:
            base_actions = [Bash, Terminate, CreateFile, EditFile]

        self._AVAILABLE_ACTION_CLASSES = base_actions + MEMORY_ACTION_CLASSES
        action_space = "".join([action_cls.get_action_description() for action_cls in self._AVAILABLE_ACTION_CLASSES])

        if self.env.task_config['type'] == 'Bigquery':
            self.system_message = BIGQUERY_SYSTEM.format(work_dir=self.work_dir, action_space=action_space, task=self.instruction, max_steps=self.max_steps)
        elif self.env.task_config['type'] == 'Snowflake':
            self.system_message = SNOWFLAKE_SYSTEM.format(work_dir=self.work_dir, action_space=action_space, task=self.instruction, max_steps=self.max_steps)
        elif self.env.task_config['type'] == 'Local':
            self.system_message = LOCAL_SYSTEM.format(work_dir=self.work_dir, action_space=action_space, task=self.instruction, max_steps=self.max_steps)
        elif self.env.task_config['type'] == 'DBT':
            self.system_message = DBT_SYSTEM.format(work_dir=self.work_dir, action_space=action_space, task=self.instruction, max_steps=self.max_steps)
        else:
            self.system_message = LOCAL_SYSTEM.format(work_dir=self.work_dir, action_space=action_space, task=self.instruction, max_steps=self.max_steps)

        if self.use_plan:
            self.system_message += REFERENCE_PLAN_SYSTEM.format(plan=getattr(self, 'reference_plan', ''))

        self.history_messages.append({
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": self.system_message 
                },
            ]
        })

    def execute_memory_action(self, action: Action) -> Tuple[str, bool]:
        """
        Executes an AgeMem memory action (LTM or STM).
        Returns (observation, done).
        """
        done = False
        if isinstance(action, Add_memory):
            res = self.memory_store.add_memory(action.content, action.metadata)
            obs = f"Memory Added: {res}"
        elif isinstance(action, Update_memory):
            res = self.memory_store.update_memory(action.memory_id, action.content)
            obs = f"Memory Updated: {res}"
        elif isinstance(action, Delete_memory):
            res = self.memory_store.delete_memory(action.memory_id, action.confirmation)
            obs = f"Memory Deleted: {res}"
        elif isinstance(action, Retrieve_memory):
            mems = self.memory_store.retrieve_memory(action.query, action.top_k)
            if not mems:
                obs = "Memory Retrieval: No matching entries found in M_t."
            else:
                formatted = "\n".join([f"[{m['memory_id']}] (score: {m['similarity_score']}): {m['content']}" for m in mems])
                obs = f"Retrieved Memories from M_t:\n{formatted}"
        elif isinstance(action, Summary_context):
            self.history_messages = self.context_manager.summary_context(self.history_messages, action.span)
            obs = f"Context Summarized (span='{action.span}'). Tokens reclaimed."
        elif isinstance(action, Filter_context):
            self.history_messages, removed = self.context_manager.filter_context(self.history_messages, action.criteria)
            obs = f"Context Filtered for criteria '{action.criteria}'. Removed {removed} message(s)."
        else:
            obs = f"Unrecognized memory action: {action}"
        return obs, done
        
    def predict(self, obs: Any = None) -> Tuple[str, Optional[Action]]:
        """
        Predict the next action(s) based on the current observation.
        """    
        assert len(self.observations) == len(self.actions) and len(self.actions) == len(self.thoughts), \
            "The number of observations and actions should be the same."

        status = False
        response = ""
        while not status:
            messages = self.history_messages.copy()
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Observation: {}\n".format(str(obs))
                    }
                ]
            })  
            status, response = call_llm({
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "temperature": self.temperature
            })
            response = response.strip()
            if not status:
                if response in ["context_length_exceeded", "rate_limit_exceeded", "max_tokens", "unknown_error"]:
                    self.history_messages = [self.history_messages[0]] + self.history_messages[3:]
                else:
                    raise Exception(f"Failed to call LLM, response: {response}")

        try:
            action = self.parse_action(response)
            thought = re.search(r'Thought:(.*?)Action', response, flags=re.DOTALL)
            if thought:
                thought = thought.group(1).strip()
            else:
                thought = response
        except ValueError as e:
            logger.warning(f"Failed to parse action from response: {e}")
            action = None
        
        logger.info("Observation: %s", obs)
        logger.info("Response: %s", response)

        self._add_message(obs, thought, action)
        self.observations.append(obs)
        self.thoughts.append(thought)
        self.responses.append(response)
        self.actions.append(action)

        return response, action
    
    def _add_message(self, observations: str, thought: str, action: Action):
        self.history_messages.append({
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Observation: {}".format(observations)
                }
            ]
        })
        self.history_messages.append({
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Thought: {}\n\nAction: {}".format(thought, str(action))
                }
            ]
        })
        if len(self.history_messages) > self.max_memory_length * 2 + 1:
            self.history_messages = [self.history_messages[0]] + self.history_messages[-self.max_memory_length * 2:]
    
    def parse_action(self, output: str) -> Optional[Action]:
        """ Parse action from text """
        if output is None or len(output) == 0:
            return None
        action_string = ""
        patterns = [
            r'["\']?Action["\']?:? (.*?)Observation',
            r'["\']?Action["\']?:? (.*?)Thought',
            r'["\']?Action["\']?:? (.*?)$',
            r'^(.*?)Observation'
        ]

        for p in patterns:
            match = re.search(p, output, flags=re.DOTALL)
            if match:
                action_string = match.group(1).strip()
                break
        if action_string == "":
            action_string = output.strip()
        
        output_action = None
        for action_cls in self._AVAILABLE_ACTION_CLASSES:
            action = action_cls.parse_action_from_text(action_string)
            if action is not None:
                output_action = action
                break
        if output_action is None:
            action_string = action_string.replace("\_", "_").replace("'''", "```")
            for action_cls in self._AVAILABLE_ACTION_CLASSES:
                action = action_cls.parse_action_from_text(action_string)
                if action is not None:
                    output_action = action
                    break
        
        return output_action
    
    def run(self) -> Tuple[bool, str]:
        assert self.env is not None, "Environment is not set."
        result = ""
        done = False
        step_idx = 0
        obs = "You are in the folder now."
        retry_count = 0
        last_action = None
        repeat_action = False

        memory_action_types = (Add_memory, Update_memory, Delete_memory, Retrieve_memory, Summary_context, Filter_context)

        while not done and step_idx < self.max_steps:
            _, action = self.predict(obs)
            if action is None:
                logger.info("Failed to parse action from response, try again.")
                retry_count += 1
                if retry_count > 3:
                    logger.info("Failed to parse action from response, stop.")
                    break
                obs = "Failed to parse action from your response, make sure you provide a valid action."
            else:
                logger.info("Step %d: %s", step_idx + 1, action)
                if last_action is not None and last_action == action:
                    if repeat_action:
                        return False, "ERROR: Repeated action"
                    else:
                        obs = "The action is the same as the last one, you MUST provide a DIFFERENT action."
                        repeat_action = True
                else:
                    if isinstance(action, memory_action_types):
                        obs, done = self.execute_memory_action(action)
                    else:
                        obs, done = self.env.step(action)
                    last_action = action
                    repeat_action = False

            if done:
                if isinstance(action, Terminate):
                    result = action.output
                logger.info("The task is done.")
                break
            step_idx += 1

        return done, result

    def get_trajectory(self) -> Dict[str, Any]:
        trajectory = []
        for i in range(len(self.observations)):
            trajectory.append({
                "observation": self.observations[i],
                "thought": self.thoughts[i],
                "action": str(self.actions[i]),
                "response": self.responses[i]
            })
        trajectory_log = {
            "Task": getattr(self, 'instruction', ''),
            "system_message": self.system_message,
            "trajectory": trajectory,
            "memory_store": self.memory_store.get_all_memories()
        }
        return trajectory_log


# Alias for explicit clarity
AgeMemAgent = PromptAgent