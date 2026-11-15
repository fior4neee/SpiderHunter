import logging
import copy
import shlex
import time
from typing import Dict, List, Any, Tuple, Optional
from spider_agent.agent.agents import AgeMemAgent
from spider_agent.envs.spider_agent import Spider_Agent_Env
from spider_agent.training.distractor_gen import DistractorGenerator
from spider_agent.agent.action import (
    Add_memory, Update_memory, Delete_memory, Filter_context, Summary_context, Retrieve_memory, Terminate,
    LOCAL_DB_SQL, BIGQUERY_EXEC_SQL, SNOWFLAKE_EXEC_SQL, Submit_plan,
)
from spider_agent.training.plan import validate_plan, format_plan
from spider_agent.training.schema import load_task_schema

logger = logging.getLogger("spider_agent.pipeline")

# Stage 2 is for short-term context control only: no Bash, SQL or file tools, so the
# task cannot be solved (or explored further) before Stage 3.
STAGE2_ALLOWED_ACTIONS = (Filter_context, Summary_context, Retrieve_memory, Terminate)

# The plan stage is for planning: SQL (to confirm a column or a value), memory and context
# tools, and Submit_plan. Bash and file actions are blocked, so no script can produce the
# answer file here.
PLAN_STAGE_ALLOWED_ACTIONS = (
    Submit_plan, LOCAL_DB_SQL, BIGQUERY_EXEC_SQL, SNOWFLAKE_EXEC_SQL,
    Add_memory, Update_memory, Delete_memory, Retrieve_memory, Summary_context, Filter_context,
    Terminate,
)

# Keywords indicating procedural/methodological memory (high-value for cross-task transfer)
PROCEDURAL_SIGNAL_KEYWORDS = [
    "unnest", "window", "partition", "lag", "lead", "datediff", "timestamp_diff",
    "st_dwithin", "st_distance", "st_geogpoint", "retention", "cohort", "sessionize",
    "interval", "extract", "date_trunc", "array_agg", "struct", "regexp_extract",
    "pivot", "cross join lateral", "safe_divide", "format_date", "parse_date",
    "rollup", "grouping sets", "qualify", "json_extract", "approx_count_distinct",
    "farm_fingerprint", "information_schema", "datetime_diff", "timestamp_trunc"
]

STAGE1_EXPLORATION_SYSTEM_ADDENDUM = """
=== STAGE 1: ACTIVE LTM CONSTRUCTION ===

Your ONLY goal in this stage is to BUILD your Long-Term Memory (M_t) with REUSABLE, PROCEDURAL knowledge.

RULES:
1. USE `ls`, `grep`, `head`, `python`, or targeted SQL (e.g. INFORMATION_SCHEMA, LIMIT 1 samples)
   to discover schema structure — do NOT `cat` entire files.
2. STORE procedural patterns in M_t via Add_memory:
   - Correct: "In GA4 BigQuery, to extract event parameters use:
     UNNEST(event_params) AS p WHERE p.key = 'param_name' then p.value.int_value"
   - Correct: "Timestamp conversion for GA4: event_timestamp / 1000000 gives Unix seconds;
     TIMESTAMP_MICROS(event_timestamp) gives TIMESTAMP type"
   - WRONG: "Table events has columns user_pseudo_id, event_name, event_timestamp, ..."
3. DO NOT store raw column list dumps or full DDL blocks > 400 characters without
   any procedural explanation.
4. After each Add_memory call, review [M_t Nearby Entries] shown in the observation
   to avoid storing near-duplicate content.
5. The FINAL TASK QUESTION is withheld in this stage — focus exclusively on
   cataloging reusable workspace knowledge.
6. When you have finished building M_t, call: Terminate(output='stage_1_complete')
"""


# Last sentence of Stage 1 rule 5, and what replaces it when the conversation is cleared
# before Stage 3 (clear_before_solve)
STAGE1_CARRY_OVER_KEPT = "You will produce the answer in the next stage, with everything you saw here still in context."
STAGE1_CARRY_OVER_CLEARED = (
    "You will produce the answer in a later stage. Before it, this conversation is cleared and\n"
    "   the files you created here are deleted: only Long-Term Memory and your plan carry over,\n"
    "   so store everything you will need to write the query.")

STAGE1_QUESTION_AWARE_SYSTEM_ADDENDUM = """
=== STAGE 1: EXPLORE THE DATABASE AND BUILD LONG-TERM MEMORY ===

The task question above is the one you will answer in the next stage. In this stage, explore
the database for THIS question and store what you verify in Long-Term Memory (M_t) with Add_memory.

RULES:
1. USE `ls`, `grep`, `head`, `python`, or targeted SQL (e.g. INFORMATION_SCHEMA, LIMIT samples,
   DISTINCT values) to find the tables and columns the question needs — do NOT `cat` entire files.
2. STORE facts about this database that the question depends on, using the exact identifiers:
   - which table holds what, with the exact names and types of the columns the question needs
   - the join keys between those tables
   - real values you observed in filter columns (spelling, case, format, units)
   - quirks you confirmed by running a query (dates stored as STRING, nested fields, NULLs,
     table name suffixes)
3. Keep each memory short and specific. Store only what is relevant to the question, not
   full column lists or DDL dumps.
4. After each Add_memory call, review [M_t Nearby Entries] shown in the observation
   to avoid storing near-duplicate content.
5. Do NOT write the final answer file (result.csv) in this stage: it would be deleted.
   You will produce the answer in the next stage, with everything you saw here still in context.
6. When you have finished exploring, call: Terminate(output='stage_1_complete')
"""


class AgeMemPipeline:
    """
    Training pipeline orchestrating AgeMem V2 policy rollouts.

    Default (use_stage2=False), with the question visible throughout:

    Stage 1: Question-aware exploration (tau_1)
      - The agent sees the task question, explores the database for it and stores
        verified, database-specific facts in M_t.
    Stage 2: Plan (tau_2, only with use_plan=True, the default)
      - Same context. The agent may run SQL (Bash and file actions are blocked), and must call Submit_plan with
        tables, join keys, filters, output columns and grain. The plan is checked
        against the task's schema and the data the agent has seen; the stage ends
        when a plan is accepted or the step budget runs out. A result.csv written
        before Stage 3 is deleted.
    Stage 3: Task execution (tau_3)
      - Starts from a cleared context (clear_before_solve, the default; with False it
        continues in the same context), retrieves from M_t and writes
        the answer. Summary_context / Filter_context are available if the context
        grows long. With check_result=True, result.csv is checked by rules when the
        agent terminates and it can revise up to twice.

    Legacy (use_stage2=True), the original three stages:

    Stage 1: LTM Construction (tau_1)
      - M_t starts as empty-set (clean-slate per rollout).
      - Agent actively explores workspace and stores PROCEDURAL knowledge in M_t.
      - SQL tools available for structural profiling (INFORMATION_SCHEMA, LIMIT sampling).
      - Final task question is deliberately withheld.
      - Introspective deduplication enforced by execute_memory_action.

    Stage 2: STM Control under Distractors (tau_2)
      - Hard STM reset (C_t collapses to system message only via reset_stm()).
      - Untagged distractors injected — agent must contextually identify noise.
      - Agent uses Filter_context / Summary_context to manage C_t.
      - Only STAGE2_ALLOWED_ACTIONS run; Bash, SQL and file actions are blocked.

    Stage 3: Integrated Task Execution (tau_3)
      - M_t persists from Stage 1 (not reset).
      - Agent retrieves from M_t and uses procedural knowledge to solve final SQL.
    """
    def __init__(
        self,
        agent: AgeMemAgent,
        env: Optional[Spider_Agent_Env] = None,
        distractor_gen: Optional[DistractorGenerator] = None,
        max_stage1_steps: int = 5,
        max_stage2_steps: int = 5,
        max_stage3_steps: int = 15,
        on_progress=None,
        use_stage2: bool = False,
        use_plan: bool = True,
        max_plan_steps: int = 8,
        check_result: bool = True,
        clear_before_solve: bool = True,
    ):
        self.agent = agent
        self.env = env
        self.distractor_gen = distractor_gen or DistractorGenerator()
        self.max_stage1_steps = max_stage1_steps
        self.max_stage2_steps = max_stage2_steps
        self.max_stage3_steps = max_stage3_steps
        self.on_progress = on_progress
        self.use_stage2 = use_stage2
        # The plan stage and the answer check belong to the question-aware pipeline
        self.use_plan = use_plan and not use_stage2
        self.max_plan_steps = max_plan_steps
        self.check_result = check_result and not use_stage2
        # Stage 3 starts from the system message alone: memories and the plan are the only
        # things carried over from the earlier stages (the legacy pipeline resets before Stage 2)
        self.clear_before_solve = clear_before_solve and not use_stage2
        self._workspace_files = None
        self._base_system_text = None

    def run_stage_1(self, task_config: Dict[str, Any], preserve_initial_memory: bool = False) -> Dict[str, Any]:
        """
        Stage 1: LTM Construction (tau^(1))

        Explores workspace and stores procedural knowledge using Add_memory.
        If preserve_initial_memory is True, pre-loaded memories in M_t are retained.
        """
        logger.info("=== STARTING STAGE 1: LTM Construction (tau_1) ===")

        if not preserve_initial_memory:
            self.agent.memory_store.reset()

        exploratory_instruction = (
            "STAGE 1 (LTM Construction): Explore the workspace to build reusable procedural "
            "knowledge into Long-Term Memory M_t. "
            "Use targeted file inspection (ls, grep, head) and INFORMATION_SCHEMA queries "
            "to understand schemas and data access patterns. "
            "Store concise, reusable techniques (e.g., how to unnest nested STRUCT columns, "
            "timestamp conversion idioms, join key patterns) using `Add_memory`. "
            "Do NOT store raw DDL column lists. "
            "When finished cataloging, call `Terminate(output='stage_1_complete')`."
        )

        if self.env is not None:
            self.agent.max_steps = self.max_stage1_steps
            self.agent.use_plan_tool = bool(getattr(self, "use_plan", False))
            self.agent.accepted_plan = None
            self.agent.plan_attempts = 0
            self.agent.set_env_and_task(self.env)

            # Save the clean system message (with real task question, no addendum)
            self._base_system_text = self.agent.history_messages[0]["content"][0]["text"]

            if self.use_stage2:
                # Legacy: replace the task question in the system message with the exploratory instruction
                real_question = task_config.get("question", "")
                if real_question and real_question in self._base_system_text:
                    stage1_sys = self._base_system_text.replace(real_question, exploratory_instruction)
                else:
                    stage1_sys = self._base_system_text
                stage1_sys += STAGE1_EXPLORATION_SYSTEM_ADDENDUM
            else:
                # The question stays visible: exploration is aimed at it
                addendum = STAGE1_QUESTION_AWARE_SYSTEM_ADDENDUM
                if getattr(self, "clear_before_solve", False):
                    addendum = addendum.replace(STAGE1_CARRY_OVER_KEPT, STAGE1_CARRY_OVER_CLEARED)
                stage1_sys = self._base_system_text + addendum
            self.agent.history_messages[0]["content"][0]["text"] = stage1_sys

            def _s1_step(step, total):
                if self.on_progress:
                    self.on_progress("LTM", step, total)
            done, result = self.agent.run(on_step=_s1_step)

        tau_1 = self.agent.get_trajectory()
        logger.info(f"Stage 1 Complete. Memories in M_t: {len(self.agent.memory_store.memories)}")
        return tau_1

    def run_stage_2(
        self,
        task_config: Dict[str, Any],
        distractor_topic: str = "general",
        distractors: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Stage 2: STM Control under Distractors (tau^(2))

        Hard STM reset via reset_stm() collapses C_t to system message only.
        M_t is untouched. Untagged distractors are injected. Agent must use
        semantic reasoning (not keyword tags) to identify and purge noise.

        If `distractors` is provided, those messages are used directly (for
        reproducibility across K rollouts). Otherwise they are generated fresh.
        """
        logger.info("=== STARTING STAGE 2: STM Control under Distractors (tau_2) ===")

        self.agent.reset_stm()

        # Restore clean system message (no Stage 1 addendum, real task question)
        if self._base_system_text and self.agent.history_messages:
            self.agent.history_messages[0]["content"][0]["text"] = self._base_system_text

        if distractors is None:
            distractors = self.distractor_gen.generate_distractors(
                target_query=task_config.get("question", ""),
                num_distractors=4,
                topic=distractor_topic,
            )
        for msg in distractors:
            self.agent.history_messages.append(msg)

        stage2_instruction = (
            "STAGE 2 (STM Control): Your active context window C_t has been populated with "
            "several conversational turns. Some are relevant to your task, some are not. "
            "Use your judgment to identify irrelevant turns and call `Filter_context` "
            "to purge them, or `Summary_context` to compress history and preserve token budget. "
            "Do NOT rely on keyword tags — identify noise by semantic content and topic relevance. "
            "When context is clean, call `Terminate(output='stage_2_complete')`. "
            "Only `Filter_context`, `Summary_context`, `Retrieve_memory` and `Terminate` are "
            "available in this stage. Bash, SQL and file actions are disabled and will not be "
            "executed. Do NOT try to solve the task here. "
            "Do NOT write the final answer file (result.csv) in this stage: any result.csv "
            "left at the end of Stage 2 is deleted. You will produce the answer in Stage 3."
        )

        self.agent.history_messages.append({
            "role": "user",
            "content": [{"type": "text", "text": f"Observation: {stage2_instruction}"}]
        })

        if self.env is not None:
            self.agent.max_steps = self.max_stage2_steps
            def _s2_step(step, total):
                if self.on_progress:
                    self.on_progress("STM", step, total)
            self.agent.allowed_action_classes = STAGE2_ALLOWED_ACTIONS
            try:
                done, result = self.agent.run(on_step=_s2_step)
            finally:
                self.agent.allowed_action_classes = None

        tau_2 = self.agent.get_trajectory()
        logger.info(f"Stage 2 Complete. Active messages in C_t: {len(self.agent.history_messages)}")
        return tau_2

    def run_plan_stage(self, task_config: Dict[str, Any], seen_text: str = "") -> Dict[str, Any]:
        """
        Stage 2 of the question-aware pipeline: plan before solving (tau^(2)).

        Runs in Stage 1's context. Only PLAN_STAGE_ALLOWED_ACTIONS run: the agent can
        still query the database, but Bash and file actions are blocked. The stage ends
        early when Submit_plan is accepted. `seen_text`
        is what the agent observed in Stage 1; filter values in the plan must appear in
        it or in this stage's observations.
        """
        logger.info("=== STARTING STAGE 2: Plan (tau_2) ===")
        self.agent.clear_trajectory()
        if self._base_system_text and self.agent.history_messages:
            self.agent.history_messages[0]["content"][0]["text"] = self._base_system_text

        mnt_dir = getattr(self.env, "mnt_dir", None)
        schema = load_task_schema(mnt_dir) if isinstance(mnt_dir, str) else {"tables": [], "columns": []}

        def _validate(plan):
            seen = seen_text + "\n" + "\n".join(str(o) for o in getattr(self.agent, "observations", []) or [])
            return validate_plan(plan, schema, seen)
        self.agent.plan_validator = _validate

        user_query = task_config.get("question", "")
        plan_instruction = (
            f"STAGE 2 (Plan): Before writing the answer for: {user_query}\n"
            f"Call `Submit_plan` with the tables you will read, how they join, the filters with the "
            f"exact values you saw in the data, the output columns and what one row of the answer is. "
            f"The plan is checked against the database; if it is rejected you are told why. "
            f"You may run SQL queries first if you need to confirm a column or a value. "
            f"Bash and file actions are disabled in this stage and will not be executed. "
            f"Do NOT write result.csv in this stage: it would be deleted."
        )
        if getattr(self, "clear_before_solve", False):
            plan_instruction += (
                " After this stage the conversation is cleared: the answer stage sees only your "
                "accepted plan and Long-Term Memory, so put the exact table names, join keys and "
                "filter values in the plan, and store anything else you need with `Add_memory`.")
        self.agent.history_messages.append({
            "role": "user",
            "content": [{"type": "text", "text": f"Observation: {plan_instruction}"}]
        })

        if self.env is not None:
            self.agent.max_steps = self.max_plan_steps
            def _plan_step(step, total):
                if self.on_progress:
                    self.on_progress("PLAN", step, total)
            self.agent.plan_ends_stage = True
            self.agent.allowed_action_classes = PLAN_STAGE_ALLOWED_ACTIONS
            try:
                self.agent.run(on_step=_plan_step)
            finally:
                self.agent.plan_ends_stage = False
                self.agent.allowed_action_classes = None

        tau_2 = self.agent.get_trajectory()
        logger.info(f"Stage 2 (Plan) Complete. Plan accepted: "
                    f"{isinstance(getattr(self.agent, 'accepted_plan', None), dict)}")
        return tau_2

    def run_stage_3(self, task_config: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, str]:
        """
        Stage 3: Integrated Task Execution (tau^(3))

        M_t persists from Stage 1. Agent must call Retrieve_memory before SQL generation.
        Conversation context persists from the previous stage (Stage 2 in the legacy
        pipeline, otherwise Stage 1); only the trajectory lists are cleared so that
        tau_3 is disjoint from the earlier stages.
        """
        logger.info("=== STARTING STAGE 3: Integrated Task Execution (tau_3) ===")

        cleared = bool(getattr(self, "clear_before_solve", False))
        if cleared:
            # Start from the system message alone, without the files made so far
            self.agent.reset_stm()
            self._remove_new_workspace_files()
        else:
            # Clear trajectory lists so tau_3 contains only Stage 3 steps
            self.agent.clear_trajectory()

        # Drop the Stage 1 addendum from the system message (Stage 2 already did this
        # in the legacy pipeline)
        if self._base_system_text and self.agent.history_messages:
            self.agent.history_messages[0]["content"][0]["text"] = self._base_system_text

        user_query = task_config.get("question", "")
        stage3_instruction = (
            f"STAGE 3 (Integrated Task Execution): Final User Query: {user_query}\n"
            + ("The earlier conversation has been cleared and the files you created were removed. "
               if cleared else "")
            + f"Your Long-Term Memory M_t contains the knowledge built in Stage 1. "
            f"First call `Retrieve_memory` with keywords from the task to fetch relevant "
            f"techniques and schema access patterns. Then use those patterns to write and "
            f"execute the final SQL query to generate the answer CSV file. "
            f"If the conversation grows long, call `Summary_context` or `Filter_context` "
            f"to shrink it before older messages are truncated."
        )
        if getattr(self, "use_plan", False):
            plan = getattr(self.agent, "accepted_plan", None)
            if isinstance(plan, dict):
                stage3_instruction += ("\nYour accepted plan:\n" + format_plan(plan)
                                       + "\nFollow it. If it turns out to be wrong, call `Submit_plan` "
                                         "with the corrected plan before changing the query.")
            else:
                stage3_instruction += ("\nNo plan was accepted. Call `Submit_plan` once you know the "
                                       "tables, joins, filters and output columns, then write the query.")

        self.agent.history_messages.append({
            "role": "user",
            "content": [{"type": "text", "text": f"Observation: {stage3_instruction}"}]
        })

        done = False
        result = ""
        if self.env is not None:
            self.agent.max_steps = self.max_stage3_steps
            def _s3_step(step, total):
                if self.on_progress:
                    self.on_progress("IRMC", step, total)
            # Stage 3 must leave result.csv: the first Terminate without it gets one reminder
            self.agent.require_result_file = True
            self.agent.result_reminder_step = None
            # ... and when it terminates, the file is checked by rules (see result_check)
            self.agent.check_result_on_terminate = bool(getattr(self, "check_result", False))
            self.agent.result_revisions = 0
            self.agent._flagged_result_hash = None
            try:
                done, result = self.agent.run(on_step=_s3_step)
            finally:
                self.agent.require_result_file = False
                self.agent.check_result_on_terminate = False

        tau_3 = self.agent.get_trajectory()
        logger.info(f"Stage 3 Complete. Task Done: {done}, Result: {result}")
        return tau_3, done, result

    def _list_workspace_files(self) -> Optional[set]:
        """Paths of the files in the work directory, or None if they cannot be listed."""
        if self.env is None or getattr(self.env, "controller", None) is None:
            return None
        work_dir = getattr(self.env, "work_dir", "/workspace")
        try:
            out = self.env.controller.execute_command(f"find {work_dir} -type f 2>/dev/null")
        except Exception as e:
            logger.warning(f"Could not list the work directory: {e}")
            return None
        if not isinstance(out, str):
            return None
        return {line.strip() for line in out.splitlines() if line.strip().startswith(work_dir)}

    def _remove_new_workspace_files(self) -> int:
        """Delete the files created since the rollout started (scripts, saved queries,
        result files), so Stage 3 cannot reuse them. Returns how many were removed."""
        before = self._workspace_files
        now = self._list_workspace_files()
        if before is None or now is None:
            return 0
        new = sorted(now - before)
        for i in range(0, len(new), 50):
            try:
                self.env.controller.execute_command(
                    "rm -f -- " + " ".join(shlex.quote(f) for f in new[i:i + 50]))
            except Exception as e:
                logger.warning(f"Could not remove files created before Stage 3: {e}")
                return i
        if new:
            logger.info(f"Removed {len(new)} file(s) created before Stage 3: "
                        + ", ".join(f.rsplit('/', 1)[-1] for f in new[:10]))
        return len(new)

    def _discard_early_result(self, stage: str) -> bool:
        """Delete /workspace/result.csv if a stage before Stage 3 wrote it, so the
        scored answer always comes from Stage 3. Returns True if a file was removed."""
        if self.env is None or getattr(self.env, "controller", None) is None:
            return False
        work_dir = getattr(self.env, "work_dir", "/workspace")
        try:
            out = self.env.controller.execute_command(
                f"if [ -f {work_dir}/result.csv ]; then rm -f {work_dir}/result.csv && echo removed; else echo none; fi"
            )
        except Exception as e:
            logger.warning(f"Could not check for an early result.csv after {stage}: {e}")
            return False
        removed = "removed" in str(out)
        if removed:
            logger.info(f"Discarded result.csv written during {stage}; the answer must come from Stage 3.")
        return removed

    def run_unified_pipeline(
        self,
        task_config: Dict[str, Any],
        preserve_initial_memory: bool = False,
        distractors: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Runs the full rollout to produce unified trajectory tau = (tau_1, tau_2, tau_3).
        M_t is reset at Stage 1 start unless preserve_initial_memory is True.
        Trajectory lists are cleared between stages so each tau is disjoint.

        With use_stage2=False (default) the distractor stage is skipped and Stage 3
        starts from a cleared context (or continues in Stage 1's with clear_before_solve=False); tau_2 holds the plan stage (empty with use_plan=False). With use_stage2=True the STM is hard-reset
        between Stage 1 and Stage 2, and if `distractors` is provided the same messages
        are injected in Stage 2 (for reproducibility across K rollouts of the same task).
        """
        start_time = time.time()

        self._workspace_files = (self._list_workspace_files()
                                 if getattr(self, "clear_before_solve", False) else None)
        tau_1 = self.run_stage_1(task_config, preserve_initial_memory=preserve_initial_memory)

        early_result_stage1 = self._discard_early_result("Stage 1")
        if self.use_stage2:
            tau_2 = self.run_stage_2(
                task_config,
                distractor_topic=task_config.get("type", "general"),
                distractors=distractors,
            )
            early_result_stage2 = self._discard_early_result("Stage 2")
        elif getattr(self, "use_plan", False):
            seen_text = "\n".join(str(s.get("observation", ""))
                                  for s in (tau_1 or {}).get("trajectory", []) or [])
            tau_2 = self.run_plan_stage(task_config, seen_text=seen_text)
            early_result_stage2 = self._discard_early_result("Stage 2")
        else:
            tau_2 = {"trajectory": []}
            early_result_stage2 = False
        tau_3, done, result = self.run_stage_3(task_config)
        plan = getattr(self.agent, "accepted_plan", None)
        plan_attempts = getattr(self.agent, "plan_attempts", 0)
        result_revisions = getattr(self.agent, "result_revisions", 0)

        unified_trajectory = {
            "task_id": task_config.get("instance_id", "unknown"),
            "question": task_config.get("question", ""),
            "tau_1": tau_1,
            "tau_2": tau_2,
            "tau_3": tau_3,
            "final_done": done,
            "final_result": result,
            "plan": plan if isinstance(plan, dict) else None,
            "plan_attempts": plan_attempts if isinstance(plan_attempts, int) else 0,
            "result_revisions": result_revisions if isinstance(result_revisions, int) else 0,
            "memories_count": len(self.agent.memory_store.memories),
            "execution_time": round(time.time() - start_time, 2),
            "early_result_discarded": {"stage_1": early_result_stage1, "stage_2": early_result_stage2},
            "context_cleared_before_stage_3": bool(getattr(self, "clear_before_solve", False)),
        }

        return unified_trajectory
