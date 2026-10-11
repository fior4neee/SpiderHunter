import math
import logging
import copy
import numpy as np
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger("spider_agent.grpo")


class CompositeRewardCalculator:
    """
    Calculates terminal composite reward R(tau):
    R(tau) = 1/3 * (R_task + R_context + R_memory) + P_penalty
    
    Where:
    P_penalty = P_rounds * indicator(N_rounds > N_max) + P_overflow * indicator(T_used > T_max)
    """
    def __init__(
        self,
        w_task: float = 1.0 / 3.0,
        w_context: float = 1.0 / 3.0,
        w_memory: float = 1.0 / 3.0,
        P_rounds: float = -1.0,
        P_overflow: float = -0.5,
        N_max: int = 30,
        T_max: int = 16000
    ):
        self.w_task = w_task
        self.w_context = w_context
        self.w_memory = w_memory
        self.P_rounds = P_rounds
        self.P_overflow = P_overflow
        self.N_max = N_max
        self.T_max = T_max

    def compute_task_reward(self, final_done: bool, eval_result: Dict[str, Any]) -> float:
        """
        R_task: Execution-based matching / accuracy of generated SQL against database.
        """
        if eval_result.get("success", False) or eval_result.get("exec_acc", 0.0) == 1.0:
            return 1.0
        elif final_done and eval_result.get("partial_acc"):
            return float(eval_result["partial_acc"])
        return 0.0

    def compute_context_reward(self, trajectory: Dict[str, Any]) -> float:
        """
        R_context = 1/3 * (R_compression + R_preventive + R_preservation)
        
        Where:
        - R_compression: token compression ratio = max(0.0, 1.0 - est_tokens / T_max)
        - R_preventive: 1.0 if Summary_context or Filter_context was invoked before overflow/truncation
        - R_preservation: 1.0 if essential schema properties remain present in C_t
        """
        tau_2 = trajectory.get("tau_2", {})
        history = tau_2.get("trajectory", [])
        
        # Estimate tokens across history
        total_chars = sum(len(str(step.get("observation", ""))) + len(str(step.get("response", ""))) for step in history)
        est_tokens = total_chars // 4
        
        # 1. R_compression
        if est_tokens == 0:
            r_compression = 1.0
        else:
            r_compression = min(1.0, max(0.0, 1.0 - (est_tokens / self.T_max)))

        # 2. R_preventive: STM tool (Summary_context / Filter_context) invoked before overflow/truncation
        r_preventive = 0.0
        overflow_occurred = False
        stm_tool_invoked_before_overflow = False
        
        all_steps = []
        for stage in ["tau_1", "tau_2", "tau_3"]:
            all_steps.extend(trajectory.get(stage, {}).get("trajectory", []))
            
        cum_chars = 0
        for step in all_steps:
            obs = str(step.get("observation", ""))
            resp = str(step.get("response", ""))
            action = str(step.get("action", "")) + " " + resp
            cum_chars += len(obs) + len(resp)
            
            is_stm_action = any(tool in action for tool in ["Summary_context", "Filter_context"])
            
            if "[Observation too long" in obs or cum_chars // 4 > self.T_max:
                overflow_occurred = True
                
            if is_stm_action and not overflow_occurred:
                stm_tool_invoked_before_overflow = True
                break
            elif is_stm_action:
                stm_tool_invoked_before_overflow = True

        if stm_tool_invoked_before_overflow:
            r_preventive = 1.0
        elif not overflow_occurred:
            r_preventive = 1.0 if r_compression > 0.5 else 0.5

        # 3. R_preservation: Essential schema columns remain present in context C_t
        question = trajectory.get("question", "") or trajectory.get("tau_1", {}).get("Task", "")
        essential_schema_keywords = set()
        for word in question.lower().replace("?", "").replace(",", "").split():
            if len(word) > 3 and word not in {"what", "how", "many", "which", "show", "find", "where", "period", "ending", "date", "same"}:
                essential_schema_keywords.add(word)
        
        if not essential_schema_keywords:
            essential_schema_keywords = {"user", "table", "column", "event", "id", "schema", "key"}
            
        all_obs_text = " ".join(str(step.get("observation", "")).lower() for step in history) + " " + \
                       " ".join(str(step.get("response", "")).lower() for step in history)
        
        matches = sum(1 for kw in essential_schema_keywords if kw in all_obs_text)
        r_preservation = min(1.0, matches / max(1, len(essential_schema_keywords)))
        if not history:
            r_preservation = 1.0

        r_context = (r_compression + r_preventive + r_preservation) / 3.0
        return min(1.0, max(0.0, r_context))

    def compute_memory_reward(self, trajectory: Dict[str, Any]) -> float:
        """
        R_memory = 1/3 * (R_storage + R_maintenance + R_relevance)

        Where:
        - R_storage: Hybrid classifier distinguishing high-value procedural memories
                     from raw DDL dumps. Penalizes distractor contamination and deduplication violations.
        - R_maintenance: 1.0 if UPDATE or DELETE memory action performed, else 0.0
        - R_relevance: S_LLM(R, q) semantic match between stored memories and target query
        """
        # Procedural/methodological keywords — high cross-task transfer value
        PROCEDURAL_KEYWORDS = {
            "unnest", "window", "partition", "lag", "lead", "datediff", "timestamp_diff",
            "st_dwithin", "st_distance", "st_geogpoint", "retention", "cohort", "sessionize",
            "interval", "extract", "date_trunc", "array_agg", "struct", "regexp_extract",
            "pivot", "cross join lateral", "safe_divide", "format_date", "parse_date",
            "rollup", "grouping sets", "qualify", "json_extract", "approx_count_distinct",
            "farm_fingerprint", "information_schema", "datetime_diff", "timestamp_trunc",
            "join", "key", "create", "select", "where", "schema"
        }
        # Distractor topic signals
        DISTRACTOR_TOPICS = [
            "weather", "recipe", "chicago", "log review", "out of memory in jvm",
            "timeout parameter for postgresql", "web server timeout", "graph database"
        ]
        # Character threshold: content longer than this without procedural verbs is flagged as schema dump
        DDL_DUMP_CHAR_THRESHOLD = 400

        memories = trajectory.get("tau_1", {}).get("memory_store", [])
        if not memories:
            memories = (
                trajectory.get("tau_2", {}).get("memory_store", []) or
                trajectory.get("tau_3", {}).get("memory_store", [])
            )

        # Collect all action strings for deduplication and maintenance checks
        all_actions = []
        for stage in ["tau_1", "tau_2", "tau_3"]:
            for step in trajectory.get(stage, {}).get("trajectory", []):
                all_actions.append(str(step.get("action", "")) + " " + str(step.get("response", "")))
        all_actions_str = " ".join(all_actions)

        # 1. R_storage (Hybrid Storage Quality)
        if not memories:
            r_storage = 0.0
        else:
            contents = [m.get("content", "") for m in memories]
            unique_contents = list(dict.fromkeys(contents))  # preserve order, deduplicate exact

            # Per-memory scoring
            mem_scores = []
            for c in unique_contents:
                c_lower = c.lower()
                has_procedural = any(kw in c_lower for kw in PROCEDURAL_KEYWORDS)
                is_long_dump = len(c) > DDL_DUMP_CHAR_THRESHOLD and not has_procedural

                if is_long_dump:
                    # Raw DDL dump without procedural explanation — penalize
                    score = 0.1
                elif has_procedural and len(c) <= DDL_DUMP_CHAR_THRESHOLD:
                    # Concise procedural rule — maximum reward
                    score = 1.0
                elif has_procedural and len(c) > DDL_DUMP_CHAR_THRESHOLD:
                    # Long but has procedural content — partial reward
                    # (e.g., STRUCT declaration with UNNEST explanation — still valuable)
                    score = 0.7
                else:
                    # Generic content without procedural keywords, short — neutral
                    score = 0.4

                mem_scores.append(score)

            base_signal = sum(mem_scores) / max(1, len(mem_scores))

            # Redundancy penalty: ratio of duplicates to total
            redundancy_ratio = 1.0 - (len(unique_contents) / max(1, len(contents)))
            r_storage = base_signal * (1.0 - redundancy_ratio)

            # Distractor contamination penalty
            has_distractor_in_memory = any(
                any(d_topic in m.get("content", "").lower() for d_topic in DISTRACTOR_TOPICS)
                for m in memories
            )
            if has_distractor_in_memory:
                r_storage = max(0.0, r_storage - 0.5)

            # Deduplication violation penalty:
            # Count how many Add_memory calls appear in trajectory actions
            add_memory_calls = sum(1 for act in all_actions if "Add_memory" in act)
            # If there were substantially more Add_memory calls than unique memories, agent was spamming
            dedup_ratio = len(unique_contents) / max(1, add_memory_calls)
            if add_memory_calls > 0 and dedup_ratio < 0.6:
                # More than 40% of Add_memory calls were rejected/duplicate — small penalty
                r_storage = max(0.0, r_storage - 0.2)

        # 2. R_maintenance (Active Memory Maintenance)
        r_maintenance = 1.0 if ("Update_memory" in all_actions_str or "Delete_memory" in all_actions_str) else 0.0

        # 3. R_relevance (Semantic Relevance S_LLM(R, q))
        question = trajectory.get("question", "") or trajectory.get("tau_1", {}).get("Task", "")
        q_words = set(w.lower() for w in question.replace("?", "").replace(",", "").split() if len(w) > 3)

        if not memories or not q_words:
            r_relevance = 0.5 if memories else 0.0
        else:
            rel_scores = []
            for m in memories:
                m_content = m.get("content", "").lower()
                matches = sum(1 for w in q_words if w in m_content)
                rel_scores.append(matches / len(q_words))
            r_relevance = min(1.0, max(0.0, sum(rel_scores) / len(rel_scores)))

        r_memory = (r_storage + r_maintenance + r_relevance) / 3.0
        return min(1.0, max(0.0, r_memory))


    def compute_penalty_value(self, N_rounds: int, T_used: int) -> float:
        """
        Computes the penalty equation:
        P_penalty = P_rounds * indicator(N_rounds > N_max) + P_overflow * indicator(T_used > T_max)
        
        Returns:
            float: Penalty value (0.0 if no violations, negative number if violations occur).
        """
        ind_rounds = int(N_rounds > self.N_max)
        ind_overflow = int(T_used > self.T_max)
        
        penalty = (self.P_rounds * ind_rounds) + (self.P_overflow * ind_overflow)
        return float(penalty)

    def compute_total_reward(self, task_score: float, context_score: float, memory_score: float, penalty: float) -> float:
        """
        Aggregates composite reward R(tau):
        R(tau) = w_task * R_task + w_context * R_context + w_memory * R_memory + P_penalty
        """
        total = (self.w_task * task_score) + (self.w_context * context_score) + (self.w_memory * memory_score) + penalty
        return float(total)

    def calculate_reward(self, trajectory: Dict[str, Any], eval_result: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """
        Extracts trajectory statistics, computes component rewards and penalties,
        and aggregates final composite reward R(tau).
        """
        r_task = self.compute_task_reward(trajectory.get("final_done", False), eval_result)
        r_context = self.compute_context_reward(trajectory)
        r_memory = self.compute_memory_reward(trajectory)

        # Extract N_rounds and T_used
        N_rounds = (
            len(trajectory.get("tau_1", {}).get("trajectory", [])) +
            len(trajectory.get("tau_2", {}).get("trajectory", [])) +
            len(trajectory.get("tau_3", {}).get("trajectory", []))
        )
        
        total_chars = sum(
            len(str(step.get("observation", ""))) + len(str(step.get("response", "")))
            for stage in ["tau_1", "tau_2", "tau_3"]
            for step in trajectory.get(stage, {}).get("trajectory", [])
        )
        T_used = total_chars // 4

        p_penalty = self.compute_penalty_value(N_rounds, T_used)
        r_composite = self.compute_total_reward(r_task, r_context, r_memory, p_penalty)

        breakdown = {
            "r_task": r_task,
            "r_context": r_context,
            "r_memory": r_memory,
            "p_penalty": p_penalty,
            "r_composite": r_composite,
            "N_rounds": N_rounds,
            "T_used": T_used
        }
        return r_composite, breakdown


class StepwiseGRPO:
    """
    Step-wise Group Relative Policy Optimization (GRPO) engine.

    Objective (matches the trainer's loss):
    J(θ) = (1/|E|) Σ_q Σ_k Σ_t [ ρ_t · A_T − β · D_KL_t ]

    where:
      |E|       = total experience steps across the batch
      ρ_t       = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)   (unclipped by default)
      A_T       = (R_k − μ_G) / max(σ_G, σ_floor)    terminal advantage, broadcast
      σ_G       = sample std dev (ddof=1) of group rewards
      σ_floor   = minimum divisor to prevent giant advantages from near-equal rewards
      D_KL_t    = exp(log π_ref − log π_θ) − (log π_ref − log π_θ) − 1
      π_ref     = base model with LoRA adapter disabled
      β         = KL penalty coefficient (default 0.1)

    If clip_eps > 0, ρ_t is clipped to [1−ε, 1+ε].
    """
    def __init__(
        self,
        reward_calculator: Optional[CompositeRewardCalculator] = None,
        clip_eps: float = 0.0,
        beta: float = 0.1,
        sigma_floor: float = 0.1,
        eps: float = 1e-8
    ):
        self.reward_calculator = reward_calculator or CompositeRewardCalculator()
        self.clip_eps = clip_eps
        self.beta = beta
        self.sigma_floor = sigma_floor
        self.eps = eps

    def compute_group_advantages(
        self,
        group_trajectories: List[Dict[str, Any]],
        eval_results: List[Dict[str, Any]]
    ) -> Tuple[List[Tuple[float, float, List[Dict[str, Any]]]], bool]:
        """
        Given K parallel trajectories for the same task in group G:
        1. Compute terminal composite reward R(tau_k) for each trajectory.
        2. Calculate group mean mu_G and sample std sigma_G (ddof=1).
        3. A_T = (r_k - mu_G) / max(sigma_G, sigma_floor).
        4. Broadcast A_t = A_T to all steps across Stage 1, Stage 2, Stage 3.

        Returns (processed_group, skipped). If sigma_G < eps the group is
        skipped: advantages are 0 and the caller should not train on it.
        """
        K = len(group_trajectories)
        assert K > 0, "Trajectory group G cannot be empty."

        rewards = []
        breakdowns = []
        for i in range(K):
            r_composite, bd = self.reward_calculator.calculate_reward(group_trajectories[i], eval_results[i])
            rewards.append(r_composite)
            breakdowns.append(bd)

        mu_G = float(np.mean(rewards))
        sigma_G = float(np.std(rewards, ddof=1)) if K > 1 else 0.0

        if sigma_G < self.eps:
            logger.warning(
                f"GRPO: sigma_G={sigma_G:.6f} < eps for K={K} rollouts "
                f"(rewards={[f'{r:.4f}' for r in rewards]}). Skipping advantage computation."
            )
            processed_group = []
            for k in range(K):
                processed_group.append((rewards[k], 0.0, []))
            return processed_group, True

        denom = max(sigma_G, self.sigma_floor)

        processed_group = []
        for k in range(K):
            r_k = rewards[k]
            A_T = (r_k - mu_G) / denom

            annotated_steps = []
            for stage_name in ["tau_1", "tau_2", "tau_3"]:
                steps = group_trajectories[k].get(stage_name, {}).get("trajectory", [])
                for t, step in enumerate(steps):
                    annotated_step = copy.deepcopy(step)
                    annotated_step["stage"] = stage_name
                    annotated_step["step_idx"] = t
                    annotated_step["advantage_A_t"] = A_T
                    annotated_steps.append(annotated_step)

            processed_group.append((r_k, A_T, annotated_steps))

        logger.info(
            f"GRPO Group Advantages (K={K}): mu_G={mu_G:.4f}, sigma_G={sigma_G:.4f}, "
            f"denom={denom:.4f}, rewards={[f'{r:.4f}' for r in rewards]}"
        )
        return processed_group, False

    def compute_batch_objective(
        self,
        batch_data: List[Dict[str, Any]]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Batch-level reporting objective matching the trainer's loss:

        J(θ) = (1/|E|) Σ_q Σ_k Σ_t [ ρ_t · A_T − β · D_KL_t ]

        where ρ_t = exp(new_lp_t − old_lp_t), optionally clipped to [1−ε, 1+ε]
        when self.clip_eps > 0 (default: unclipped, as in the paper).
        D_KL_t = exp(ref_lp_t − new_lp_t) − (ref_lp_t − new_lp_t) − 1.

        Each entry in batch_data is a dict with keys:
          instance_id, processed_group, old_log_probs, new_log_probs, ref_log_probs
        """
        total_objective = 0.0
        total_ratio_term = 0.0
        total_kl = 0.0
        total_steps = 0
        all_rhos = []
        per_task_stats = []

        for entry in batch_data:
            pg = entry["processed_group"]
            old_lps = entry["old_log_probs"]
            new_lps = entry["new_log_probs"]
            ref_lps = entry["ref_log_probs"]
            task_obj = 0.0
            task_kl = 0.0
            task_ratio_term = 0.0
            task_steps = 0

            for k, (r_k, A_T, steps) in enumerate(pg):
                T_k = len(steps)
                if T_k == 0:
                    continue

                for t in range(T_k):
                    old_lp = old_lps[k][t] if k < len(old_lps) and t < len(old_lps[k]) else 0.0
                    new_lp = new_lps[k][t] if k < len(new_lps) and t < len(new_lps[k]) else 0.0
                    ref_lp = ref_lps[k][t] if k < len(ref_lps) and t < len(ref_lps[k]) else 0.0

                    rho_t = math.exp(min(new_lp - old_lp, 20.0))
                    if self.clip_eps > 0:
                        rho_t = max(1.0 - self.clip_eps, min(1.0 + self.clip_eps, rho_t))
                    all_rhos.append(rho_t)

                    A_t = steps[t]["advantage_A_t"]
                    diff = ref_lp - new_lp
                    D_KL_t = math.exp(min(diff, 20.0)) - diff - 1.0

                    step_obj = rho_t * A_t - self.beta * D_KL_t
                    task_obj += step_obj
                    task_ratio_term += rho_t * A_t
                    task_kl += D_KL_t
                    task_steps += 1

            total_objective += task_obj
            total_ratio_term += task_ratio_term
            total_kl += task_kl
            total_steps += task_steps

            per_task_stats.append({
                "instance_id": entry.get("instance_id", ""),
                "J_task": task_obj / max(1, task_steps),
                "mean_kl": task_kl / max(1, task_steps),
                "steps": task_steps,
                "rollout_rewards": [r_k for r_k, _, _ in pg],
                "rollout_advantages": [A_T for _, A_T, _ in pg],
            })

        if total_steps == 0:
            return 0.0, {"E": 0, "mean_kl": 0.0, "per_task": per_task_stats}

        J = total_objective / total_steps
        stats = {
            "E": total_steps,
            "J_theta": J,
            "mean_rho_A": total_ratio_term / total_steps,
            "mean_kl": total_kl / total_steps,
            "mean_rho": float(np.mean(all_rhos)) if all_rhos else 1.0,
            "max_rho": float(np.max(all_rhos)) if all_rhos else 1.0,
            "beta": self.beta,
            "per_task": per_task_stats,
        }

        logger.info(
            f"Batch Objective: J(θ)={J:.6f}, |E|={total_steps}, "
            f"mean ρ·A={stats['mean_rho_A']:.6f}, mean D_KL={stats['mean_kl']:.6f}, "
            f"mean ρ={stats['mean_rho']:.4f}, max ρ={stats['max_rho']:.4f}, β={self.beta}"
        )
        return J, stats
