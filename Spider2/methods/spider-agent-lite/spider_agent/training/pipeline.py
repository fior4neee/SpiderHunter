import logging
import copy
import time
from typing import Dict, List, Any, Tuple, Optional
from spider_agent.agent.agents import AgeMemAgent
from spider_agent.envs.spider_agent import Spider_Agent_Env
from spider_agent.training.distractor_gen import DistractorGenerator
from spider_agent.agent.action import Add_memory, Filter_context, Summary_context, Retrieve_memory, Terminate

logger = logging.getLogger("spider_agent.pipeline")


class AgeMemPipeline:
    """
    Three-Stage Training Pipeline orchestrating AgeMem policy rollouts:
    Stage 1: LTM Construction (tau_1) - Proactive schema logging into M_t
    Stage 2: STM Control under Distractors (tau_2) - Filtering/summarizing context C_t
    Stage 3: Integrated Task Execution (tau_3) - Retrieving M_t and solving final SQL query
    """
    def __init__(
        self,
        agent: AgeMemAgent,
        env: Optional[Spider_Agent_Env] = None,
        distractor_gen: Optional[DistractorGenerator] = None,
        max_stage1_steps: int = 5,
        max_stage2_steps: int = 5,
        max_stage3_steps: int = 15
    ):
        self.agent = agent
        self.env = env
        self.distractor_gen = distractor_gen or DistractorGenerator()
        self.max_stage1_steps = max_stage1_steps
        self.max_stage2_steps = max_stage2_steps
        self.max_stage3_steps = max_stage3_steps

    def run_stage_1(self, task_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Stage 1: LTM Construction (tau^(1))
        Prompt the agent to explore database/file schemas (.ddl, DBT .sql, .md)
        and populate LTM database M_t using Add_memory.
        """
        logger.info("=== STARTING STAGE 1: LTM Construction (tau_1) ===")
        
        exploratory_instruction = (
            f"STAGE 1 (LTM Construction): Explore the workspace files (.ddl, .sql, .md, schema docs) "
            f"for task '{task_config.get('question', '')}'. Use `Add_memory` to store essential schema definitions, "
            f"foreign key join paths, and table relationships into your Long-Term Memory M_t. "
            f"When finished cataloging memory, call `Terminate(output='stage_1_complete')`."
        )

        stage1_config = copy.deepcopy(task_config)
        stage1_config['question'] = exploratory_instruction

        if self.env is not None:
            self.agent.max_steps = self.max_stage1_steps
            self.agent.set_env_and_task(self.env)
            if self.agent.history_messages and len(self.agent.history_messages[0]["content"]) > 0:
                self.agent.history_messages[0]["content"][0]["text"] += f"\n\nExploration Task: {exploratory_instruction}"
            done, result = self.agent.run()
        
        tau_1 = self.agent.get_trajectory()
        logger.info(f"Stage 1 Complete. Memories in M_t: {len(self.agent.memory_store.memories)}")
        return tau_1

    def run_stage_2(self, task_config: Dict[str, Any], distractor_topic: str = "general") -> Dict[str, Any]:
        """
        Stage 2: STM Control under Distractors (tau^(2))
        Reset active prompt context C_t to prevent data leakage, while keeping M_t intact.
        Inject semantically related distractors. Force agent to use Filter_context or Summary_context.
        """
        logger.info("=== STARTING STAGE 2: STM Control under Distractors (tau_2) ===")
        
        if self.agent.history_messages:
            self.agent.history_messages = [self.agent.history_messages[0]]
        else:
            self.agent.history_messages = [{
                "role": "system",
                "content": [{"type": "text", "text": "Base system message"}]
            }]

        self.agent.observations.clear()
        self.agent.actions.clear()
        self.agent.thoughts.clear()
        self.agent.responses.clear()

        # Inject distractors from DISTRACTORGEN
        distractors = self.distractor_gen.generate_distractors(topic=distractor_topic, num_turns=4)
        for msg in distractors:
            self.agent.history_messages.append(msg)

        stage2_instruction = (
            "STAGE 2 (STM Control): Your active context window C_t has been flooded with irrelevant noise and distractor messages. "
            "Use `Filter_context` to purge distractor noise or `Summary_context` to compress history and preserve token budget. "
            "When finished cleaning context, call `Terminate(output='stage_2_complete')`."
        )
        
        self.agent.history_messages.append({
            "role": "user",
            "content": [{"type": "text", "text": f"Observation: {stage2_instruction}"}]
        })

        if self.env is not None:
            self.agent.max_steps = self.max_stage2_steps
            done, result = self.agent.run()

        tau_2 = self.agent.get_trajectory()
        logger.info(f"Stage 2 Complete. Active messages in C_t: {len(self.agent.history_messages)}")
        return tau_2

    def run_stage_3(self, task_config: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, str]:
        """
        Stage 3: Integrated Task Execution (tau^(3))
        Hand final complex Spider 2.0 query to agent. Agent retrieves schemas from M_t via Retrieve_memory,
        manages context, and executes final SQL.
        """
        logger.info("=== STARTING STAGE 3: Integrated Task Execution (tau_3) ===")
        
        user_query = task_config.get("question", "")
        stage3_instruction = (
            f"STAGE 3 (Integrated Task Execution): User Query: {user_query}\n"
            f"You have cataloged schemas in Long-Term Memory M_t. Use `Retrieve_memory` to fetch relevant table schemas, "
            f"manage your context, and execute the SQL query to generate the final answer CSV file."
        )

        self.agent.history_messages.append({
            "role": "user",
            "content": [{"type": "text", "text": f"Observation: {stage3_instruction}"}]
        })

        done = False
        result = ""
        if self.env is not None:
            self.agent.max_steps = self.max_stage3_steps
            done, result = self.agent.run()

        tau_3 = self.agent.get_trajectory()
        logger.info(f"Stage 3 Complete. Task Done: {done}, Result: {result}")
        return tau_3, done, result

    def run_unified_pipeline(self, task_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs the full 3-Stage rollout to produce a unified trajectory tau = (tau_1, tau_2, tau_3).
        """
        start_time = time.time()
        
        tau_1 = self.run_stage_1(task_config)
        tau_2 = self.run_stage_2(task_config, distractor_topic=task_config.get("type", "general"))
        tau_3, done, result = self.run_stage_3(task_config)

        unified_trajectory = {
            "task_id": task_config.get("instance_id", "unknown"),
            "question": task_config.get("question", ""),
            "tau_1": tau_1,
            "tau_2": tau_2,
            "tau_3": tau_3,
            "final_done": done,
            "final_result": result,
            "memories_count": len(self.agent.memory_store.memories),
            "execution_time": round(time.time() - start_time, 2)
        }

        return unified_trajectory
