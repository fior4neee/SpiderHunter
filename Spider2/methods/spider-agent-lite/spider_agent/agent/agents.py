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
    Add_memory, Update_memory, Delete_memory, Retrieve_memory, Summary_context, Filter_context,
    Submit_plan
)
from spider_agent.agent import result_check
from spider_agent.agent.memory import MemoryStore, ContextManager
from spider_agent.envs.spider_agent import Spider_Agent_Env
from spider_agent.agent.models import call_llm

logger = logging.getLogger("spider_agent")

# Retry limits for one agent step, so a request that can never succeed cannot loop forever
MAX_LLM_ATTEMPTS_PER_STEP = 30
MIN_OBS_CHARS = 2000

# Stage 3 answer-file check: one reminder if the agent terminates without result.csv
RESULT_REMINDER = "result.csv was not found in workspace folder, write your answer before terminating"
RESULT_REMINDER_EXTRA_STEPS = 2
# ... and the same for an agent that never terminates: a warning when few steps are left,
# then one reminder with RESULT_REMINDER_EXTRA_STEPS more steps when the budget runs out
RESULT_WARNING_STEPS_LEFT = 3
RESULT_WARNING = ("{left} steps are left in this stage and result.csv does not exist yet. Write your "
                  "best current answer to result.csv now; you can still improve it afterwards.")
RESULT_BUDGET_REMINDER = ("The steps of this stage are used up and result.csv was not found in the workspace "
                          "folder. You have {extra} more steps: write your best current answer to result.csv "
                          "now, then Terminate.")

# Stage 3 answer check: when the agent terminates, result.csv is checked by rules and the
# agent gets up to MAX_RESULT_REVISIONS chances to fix what was found
MAX_RESULT_REVISIONS = 2
RESULT_REVISION_EXTRA_STEPS = 4

MEMORY_ACTION_CLASSES = [
    Add_memory, Update_memory, Delete_memory, Retrieve_memory, Summary_context, Filter_context
]


class PromptAgent:
    def __init__(
        self,
        model="gpt-4",
        max_tokens=16384,
        top_p=0.9,
        temperature=0.5,
        max_memory_length=10,
        max_steps=15,
        use_plan=False,
        use_memory_tools=True,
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
        self.logprobs = []
        self.system_message = ""
        self.history_messages = []
        self.env = None
        self.codes = []
        self.work_dir = "/workspace"
        self.use_plan = use_plan
        # False gives the original Spider Agent action space (no memory tools), as used
        # by run.py for the plain Spider Agent baseline.
        self.use_memory_tools = use_memory_tools

        # AgeMem Memory Store & Context Manager
        self.memory_store = MemoryStore()
        self.context_manager = ContextManager(embedder=self.memory_store.embedder)

        # Training data: (flattened_messages, response) pairs for GRPO
        self.training_steps = []

        # Optional per-stage allow-list of action classes. None = every available action.
        # An action outside the list is not executed; the agent is told what it may use.
        self.allowed_action_classes = None

        # Plan tool (set by the pipeline): Submit_plan is offered only when use_plan_tool
        # is True. plan_validator(plan) -> (accepted, problems). While plan_ends_stage is
        # True an accepted plan ends the current run() call.
        self.use_plan_tool = False
        self.plan_validator = None
        self.plan_ends_stage = False
        self.accepted_plan = None
        self.plan_attempts = 0

        # Rule-based check of result.csv on Terminate (set by the pipeline for Stage 3)
        self.check_result_on_terminate = False
        self.result_revisions = 0
        self._flagged_result_hash = None

    def clear_trajectory(self):
        """Clear recorded trajectory data without touching history_messages or memory store.
        Used between stages so each stage's get_trajectory() returns only its own steps."""
        self.observations.clear()
        self.actions.clear()
        self.thoughts.clear()
        self.responses.clear()
        self.logprobs.clear()
        self.training_steps.clear()
        self.context_truncation_steps = []

    def reset_stm(self):
        """
        Hard-reset Short-Term Memory (STM) at Stage 1 -> Stage 2 boundary.
        Collapses C_t to only the system message. M_t is NOT touched.
        """
        self.history_messages = ContextManager.reset(self.history_messages)
        self.clear_trajectory()
        logger.info("reset_stm(): STM cleared. M_t persists across stage boundary.")
        
    def set_env_and_task(self, env: Spider_Agent_Env):
        self.env = env
        self.thoughts = []
        self.responses = []
        self.actions = []
        self.observations = []
        self.logprobs = []
        self.training_steps = []
        self.codes = []
        self.history_messages = []
        self.instruction = self.env.task_config['question']

        # Include base domain actions + memory actions
        base_actions = []
        if self.env.task_config['type'] == 'Bigquery':
            base_actions = [Bash, CreateFile, EditFile, BIGQUERY_EXEC_SQL, Terminate]
        elif self.env.task_config['type'] == 'Snowflake':
            base_actions = [Bash, CreateFile, EditFile, SNOWFLAKE_EXEC_SQL, Terminate]
        elif self.env.task_config['type'] in ['Local', 'DBT']:
            base_actions = [Bash, CreateFile, EditFile, LOCAL_DB_SQL, Terminate]
        else:
            base_actions = [Bash, CreateFile, EditFile, Terminate]

        self._AVAILABLE_ACTION_CLASSES = (base_actions
                                          + (MEMORY_ACTION_CLASSES if self.use_memory_tools else [])
                                          + ([Submit_plan] if getattr(self, "use_plan_tool", False) else []))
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

        For Add_memory:
          1. Runs duplicate_check() - rejects near-duplicates (cosine>=0.85 or Jaccard>=0.70).
          2. If unique, inserts into M_t.
          3. Fires introspective Retrieve_memory with the same content to show the agent
             what is already stored, reinforcing deduplication awareness.

        Returns (observation, done).
        """
        done = False
        if isinstance(action, Add_memory):
            res = self.memory_store.add_memory(action.content, action.metadata)
            if res["status"] == "duplicate":
                obs = (
                    f"[M_t DUPLICATE REJECTED] {res['message']}\n"
                    f"Tip: Update or refine the existing memory instead of re-adding identical content."
                )
            else:
                # Introspective feedback: show agent what is already in M_t near this content
                nearby = self.memory_store.retrieve_memory(action.content, top_k=3)
                nearby_formatted = ""
                if nearby:
                    nearby_lines = [
                        f"  [{m['memory_id']}] (cos={m['similarity_score']}): {m['content'][:100]}"
                        for m in nearby
                    ]
                    nearby_formatted = "\n[M_t Nearby Entries after insert]:\n" + "\n".join(nearby_lines)
                obs = f"Memory Added: {res}{nearby_formatted}"
        elif isinstance(action, Update_memory):
            res = self.memory_store.update_memory(action.memory_id, action.content)
            obs = f"Memory Updated: {res}"
        elif isinstance(action, Delete_memory):
            res = self.memory_store.delete_memory(action.memory_id, action.confirmation)
            obs = f"Memory Deleted: {res}"
        elif isinstance(action, Retrieve_memory):
            mems = self.memory_store.retrieve_memory(action.query, action.top_k)
            if not mems:
                obs = "Memory Retrieval: No matching entries found in M_t. Consider exploring workspace files and calling Add_memory first."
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
        
    def execute_plan_action(self, action: Submit_plan) -> Tuple[str, bool]:
        """Check a submitted plan. Returns (observation, done): done is True only when the
        plan is accepted during the plan stage."""
        self.plan_attempts = getattr(self, "plan_attempts", 0) + 1
        if action.parse_error:
            return f"Plan rejected: {action.parse_error}", False
        validator = getattr(self, "plan_validator", None)
        accepted, problems = validator(action.plan) if validator else (True, [])
        if not accepted:
            logger.info("Plan rejected (%d problem(s))", len(problems))
            return ("Plan rejected:\n" + "\n".join(f"- {p}" for p in problems)
                    + "\nFix these (run a query if you need to check something) and call Submit_plan again."), False
        self.accepted_plan = action.plan
        logger.info("Plan accepted: %s", action.plan)
        return "Plan accepted. Write the SQL that follows it.", bool(getattr(self, "plan_ends_stage", False))

    def _result_problems(self) -> List[str]:
        """Problems found in result.csv by the rule-based check ([] if it cannot be checked)."""
        mnt_dir = getattr(self.env, "mnt_dir", None)
        if not isinstance(mnt_dir, str):
            return []
        path = os.path.join(mnt_dir, "result.csv")
        if not os.path.exists(path):
            return []
        digest = result_check.file_hash(path)
        if digest is not None and digest == getattr(self, "_flagged_result_hash", None):
            return []          # same file as last time: the agent stands by it
        problems = result_check.check_result_file(path, getattr(self, "accepted_plan", None),
                                                  getattr(self, "instruction", ""))
        self._flagged_result_hash = digest if problems else None
        return problems

    def predict(self, obs: Any = None) -> Tuple[str, Optional[Action]]:
        """
        Predict the next action(s) based on the current observation.
        """    
        assert len(self.observations) == len(self.actions) and len(self.actions) == len(self.thoughts), \
            "The number of observations and actions should be the same."

        status = False
        response = ""
        step_logprob = None
        failed_attempts = 0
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
            llm_result = call_llm({
                "model": self.model,
                "messages": messages,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "temperature": self.temperature
            })
            if len(llm_result) == 3:
                status, response, step_logprob = llm_result
            else:
                status, response = llm_result
                step_logprob = None
            response = response.strip()
            if not status:
                failed_attempts += 1
                if failed_attempts > MAX_LLM_ATTEMPTS_PER_STEP:
                    raise Exception(
                        f"LLM call failed {failed_attempts} times in one step (last: {response}); giving up on this rollout"
                    )
                if response == "context_length_exceeded" and len(self.history_messages) <= 1:
                    # Only the system message is left, so the current observation itself is
                    # too long to fit. Shorten it (keep its start and end) instead of retrying
                    # the same request forever.
                    obs_text = str(obs)
                    if len(obs_text) <= MIN_OBS_CHARS:
                        raise Exception("Prompt does not fit in the context window even with history "
                                        "removed and the observation shortened; giving up on this rollout")
                    keep = max(MIN_OBS_CHARS, len(obs_text) // 2)
                    obs = (obs_text[:keep // 2]
                           + "\n[Observation too long for the context window and shortened; "
                             "use head, grep or a narrower query to see specific parts.]\n"
                           + obs_text[-(keep // 2):])
                    logger.warning(f"Observation too long for the context window; shortened from "
                                   f"{len(obs_text)} to {len(obs)} characters")
                elif response in ["context_length_exceeded", "rate_limit_exceeded", "max_tokens", "unknown_error"]:
                    if response == "context_length_exceeded":
                        # The harness is dropping old messages because the context is full.
                        # Recorded (once per step) so the reward can tell whether the agent
                        # had used Summary_context / Filter_context before this happened.
                        steps = getattr(self, "context_truncation_steps", None)
                        if steps is None:
                            steps = self.context_truncation_steps = []
                        if len(self.observations) not in steps:
                            steps.append(len(self.observations))
                    self.history_messages = [self.history_messages[0]] + self.history_messages[3:]
                else:
                    raise Exception(f"Failed to call LLM, response: {response}")

        # Save flattened (messages, response) for GRPO training on the server
        flat_train_msgs = []
        for m in messages:
            role = m["role"]
            content = m.get("content", "")
            if isinstance(content, list):
                text_parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                content = "\n".join(text_parts)
            flat_train_msgs.append({"role": role, "content": content})
        self.training_steps.append({
            "messages": flat_train_msgs,
            "response": response,
        })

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
        self.logprobs.append(step_logprob)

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
    
    def run(self, on_step=None) -> Tuple[bool, str]:
        assert self.env is not None, "Environment is not set."
        result = ""
        done = False
        step_idx = 0
        obs = "You are in the folder now."
        retry_count = 0
        last_action = None
        repeat_action = False

        memory_action_types = (Add_memory, Update_memory, Delete_memory, Retrieve_memory, Summary_context, Filter_context)

        step_limit = self.max_steps
        warned_low_budget = False
        while not done:
            needs_result = (getattr(self, "require_result_file", False)
                            and getattr(self, "result_reminder_step", None) is None)
            if step_idx >= step_limit:
                # Budget used up. In Stage 3, an agent that is still working and has left no
                # answer file gets one reminder and a few more steps (not counted towards
                # the Stage 3 step penalty), like one that terminates without the file.
                if not (needs_result and not self._result_file_exists()):
                    break
                self.result_reminder_step = len(self.observations)
                step_limit = step_idx + RESULT_REMINDER_EXTRA_STEPS
                obs = f"{obs}\n\n{RESULT_BUDGET_REMINDER.format(extra=RESULT_REMINDER_EXTRA_STEPS)}"
                logger.info("Step budget used up without result.csv: reminding the agent once "
                            "(%d extra step(s) allowed)", RESULT_REMINDER_EXTRA_STEPS)
            elif (needs_result and not warned_low_budget and step_idx > 0
                    and step_limit - step_idx == RESULT_WARNING_STEPS_LEFT):
                warned_low_budget = True
                if not self._result_file_exists():
                    obs = f"{obs}\n\n{RESULT_WARNING.format(left=RESULT_WARNING_STEPS_LEFT)}"
                    logger.info("%d steps left without result.csv: warning the agent", RESULT_WARNING_STEPS_LEFT)
            if on_step:
                on_step(step_idx, step_limit)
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
                if (isinstance(action, Terminate)
                        and getattr(self, "require_result_file", False)
                        and getattr(self, "result_reminder_step", None) is None
                        and not self._result_file_exists()):
                    # First Terminate without an answer file: remind once instead of ending.
                    # Steps from here on are not counted towards the Stage 3 step penalty,
                    # and at least RESULT_REMINDER_EXTRA_STEPS more steps are allowed even if
                    # the stage budget is used up.
                    self.result_reminder_step = len(self.observations)
                    step_limit = max(step_limit, step_idx + 1 + RESULT_REMINDER_EXTRA_STEPS)
                    obs = RESULT_REMINDER
                    last_action = None
                    repeat_action = False
                    logger.info("Terminate without result.csv: reminding the agent once "
                                "(%d extra step(s) allowed)", step_limit - step_idx - 1)
                    step_idx += 1
                    continue
                if (isinstance(action, Terminate)
                        and getattr(self, "check_result_on_terminate", False)
                        and getattr(self, "result_revisions", 0) < MAX_RESULT_REVISIONS):
                    problems = self._result_problems()
                    if problems:
                        # Terminate with a suspicious answer file: say what was found and
                        # let the agent revise. As with the missing-file reminder, steps
                        # from here on are not counted towards the Stage 3 step penalty.
                        self.result_revisions = getattr(self, "result_revisions", 0) + 1
                        if getattr(self, "result_reminder_step", None) is None:
                            self.result_reminder_step = len(self.observations)
                        step_limit = max(step_limit, step_idx + 1 + RESULT_REVISION_EXTRA_STEPS)
                        obs = result_check.format_problems(problems)
                        last_action = None
                        repeat_action = False
                        logger.info("Terminate with %d result.csv problem(s): revision %d/%d",
                                    len(problems), self.result_revisions, MAX_RESULT_REVISIONS)
                        step_idx += 1
                        continue
                allowed = getattr(self, "allowed_action_classes", None)
                if allowed is not None and not isinstance(action, tuple(allowed)):
                    names = ", ".join(cls.__name__ for cls in allowed)
                    obs = (f"{type(action).__name__} is not available in this stage and was not "
                           f"executed. Available actions: {names}.")
                    logger.info("Blocked %s: not in this stage's allowed actions", type(action).__name__)
                    step_idx += 1
                    continue
                if last_action is not None and last_action == action:
                    if repeat_action:
                        return False, "ERROR: Repeated action"
                    else:
                        obs = "The action is the same as the last one, you MUST provide a DIFFERENT action."
                        repeat_action = True
                else:
                    if isinstance(action, Submit_plan):
                        obs, done = self.execute_plan_action(action)
                    elif isinstance(action, memory_action_types):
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

    def _result_file_exists(self) -> bool:
        """Whether result.csv exists at the top of the workspace, where it is scored."""
        mnt_dir = getattr(self.env, "mnt_dir", None)
        if mnt_dir:
            return os.path.exists(os.path.join(mnt_dir, "result.csv"))
        controller = getattr(self.env, "controller", None)
        if controller is not None and hasattr(controller, "_file_exists"):
            work_dir = getattr(self.env, "work_dir", "/workspace")
            return controller._file_exists(f"{work_dir}/result.csv")
        return True   # cannot check: never block termination

    def get_trajectory(self) -> Dict[str, Any]:
        trajectory = []
        for i in range(len(self.observations)):
            step = {
                "observation": self.observations[i],
                "thought": self.thoughts[i],
                "action": str(self.actions[i]),
                "response": self.responses[i],
            }
            if i < len(self.logprobs) and self.logprobs[i] is not None:
                step["logprob"] = self.logprobs[i]
            if i < len(self.training_steps):
                step["training_messages"] = self.training_steps[i]["messages"]
                step["training_response"] = self.training_steps[i]["response"]
            trajectory.append(step)
        trajectory_log = {
            "Task": getattr(self, 'instruction', ''),
            "system_message": self.system_message,
            "trajectory": trajectory,
            "memory_store": self.memory_store.get_all_memories(),
            # Stage 3 step at which the missing-result.csv reminder fired (None if it didn't)
            "result_reminder_step": getattr(self, "result_reminder_step", None),
            # Step indexes at which the harness had to drop old messages to fit the context
            "context_truncation_steps": list(getattr(self, "context_truncation_steps", None) or []),
        }
        return trajectory_log


# Alias for explicit clarity
AgeMemAgent = PromptAgent