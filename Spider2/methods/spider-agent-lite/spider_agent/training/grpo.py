import math
import logging
import copy
import numpy as np
from typing import List, Dict, Any, Tuple, Optional, Callable

from spider_agent.training import memory_reward as mr

logger = logging.getLogger("spider_agent.grpo")


class CompositeRewardCalculator:
    """
    Calculates terminal composite reward R(tau):
    R(tau) = w_task * R_task + w_context * R_context + w_memory * R_memory + P_penalty

    R_context is off by default (w_context = 0): it scored the Stage 2 distractor
    exercise, which the pipeline no longer runs unless asked to. R_memory is
    R_relevance by default (w_storage = w_maintenance = 0), see compute_memory_reward.

    Where:
    P_penalty = P_rounds * indicator(N_stage3 > N_max) + P_overflow * indicator(T_memory > T_max_memory)
                + P_truncation * indicator(context truncated with no context tool used first)

    The truncation term fires when the harness had to drop old messages to fit the
    context window and the agent had not called Summary_context or Filter_context
    before that point. Managing the context is otherwise neither rewarded nor penalised.

    N_stage3 counts Stage 3 (task execution) steps only; Stages 1 and 2 are not
    penalised for length. N_max defaults to 15.
    T_memory is the size (in estimated tokens) of the text this rollout stored to
    long-term memory; reading large files or long transcripts is not penalised.
    """
    def __init__(
        self,
        # Weights and penalties are chosen so a correct rollout always outranks an
        # incorrect one: the correctness gap (2 * w_task = 1.2) exceeds everything
        # else that can differ (w_context + w_memory + |P_rounds| + |P_overflow|
        # + |P_truncation| = 0.8).
        w_task: float = 0.6,
        w_context: float = 0.0,
        w_memory: float = 0.2,
        P_rounds: float = -0.3,
        P_overflow: float = -0.2,
        P_truncation: float = -0.1,
        N_max: int = 15,
        T_max: int = 16000,
        T_max_memory: int = 2000,
        w_storage: float = 0.0,
        w_maintenance: float = 0.0,
        w_relevance: float = 1.0,
        judge_fn: Optional[Callable[[str], Optional[str]]] = None,
    ):
        self.w_task = w_task
        self.w_context = w_context
        self.w_memory = w_memory
        self.P_rounds = P_rounds
        self.P_overflow = P_overflow
        self.P_truncation = P_truncation
        self.N_max = N_max
        self.T_max = T_max
        self.T_max_memory = T_max_memory
        self.w_storage = w_storage
        self.w_maintenance = w_maintenance
        self.w_relevance = w_relevance
        self.judge_fn = judge_fn
        self.last_memory_breakdown: Dict[str, Any] = {}

    def compute_task_reward(self, final_done: bool, eval_result: Dict[str, Any]) -> float:
        """
        R_task: Execution-based matching / accuracy of generated SQL against database.
        """
        if eval_result.get("success", False) or eval_result.get("exec_acc", 0.0) == 1.0:
            return 1.0
        elif final_done and eval_result.get("partial_acc"):
            return float(eval_result["partial_acc"])
        return -1.0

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
        R_memory = w_storage * R_storage + w_maintenance * R_maintenance + w_relevance * R_relevance
        (defaults 0 / 0 / 1, so R_memory = R_relevance). All parts score only what this
        rollout did:

        - R_relevance: share of the gold SQL's tables / columns / functions brought in
          by the rollout's Add_memory and Retrieve_memory steps. Each step is credited
          with the gold terms it adds that earlier steps had not covered, so the step
          scores sum to a value in [0, 1] (see memory_reward.step_relevance).
        - R_storage: LLM judge (Memory Quality prompt, gpt-4o-mini) comparing the
          memories this rollout ADDED against facts derived from the gold SQL. The
          judge is only called when w_storage > 0.
        - R_maintenance: 1.0 only if an Update_memory / Delete_memory call was
          effective (materially changed content, or removed a near-duplicate).

        Tasks without a gold SQL are scored against ``reference_sql``: the answer SQL of
        the group's rollouts whose result matched the gold answer. If no rollout passed
        (or none wrote its answer with a SQL action) storage and relevance are a neutral
        constant (0.5, not 0) for every rollout, so they do not move the group advantage.
        Sub-scores are kept in ``self.last_memory_breakdown``.
        """
        question = trajectory.get("question", "") or trajectory.get("tau_1", {}).get("Task", "")
        # Gold SQL if the task has one; otherwise the answer SQL of the group's rollouts
        # that matched the gold result (set by StepwiseGRPO.compute_group_advantages)
        gold_sql = trajectory.get("gold_sql") or ""
        source = "gold_sql" if gold_sql.strip() else None
        if not source and (trajectory.get("reference_sql") or "").strip():
            gold_sql, source = trajectory["reference_sql"], "passing_rollouts"
        added = mr.new_memories(trajectory)

        r_maintenance, maint_stats = mr.effective_maintenance(trajectory)

        judged = False
        rel_info: Dict[str, Any] = {}
        if not gold_sql.strip():
            r_storage = mr.NEUTRAL_SCORE
            r_relevance = mr.NEUTRAL_SCORE
        else:
            r_relevance, rel_info = mr.step_relevance(
                trajectory, gold_sql, schema_columns=trajectory.get("schema_columns"))
            if not added:
                r_storage = 0.0
            elif self.w_storage > 0:
                score, judged = mr.judge_memory_quality(question, gold_sql, added, self.judge_fn)
                r_storage = score if judged else mr.NEUTRAL_SCORE
            else:
                r_storage = mr.NEUTRAL_SCORE

        r_memory = (self.w_storage * r_storage
                    + self.w_maintenance * r_maintenance
                    + self.w_relevance * r_relevance)
        r_memory = min(1.0, max(0.0, r_memory))

        self.last_memory_breakdown = {
            "r_storage": r_storage,
            "r_maintenance": r_maintenance,
            "r_relevance": r_relevance,
            "r_relevance_add": rel_info.get("add_score"),
            "r_relevance_retrieve": rel_info.get("retrieve_score"),
            "relevance_steps": rel_info.get("steps", []),
            "relevance_source": source,
            "gold_coverage": rel_info.get("coverage"),
            "new_memories": len(added),
            "has_gold_sql": bool(gold_sql.strip()),
            "storage_judged": judged,
            "gold_terms": rel_info.get("gold_terms"),
            "gold_terms_matched": len(rel_info.get("matched", [])) if rel_info else None,
            **maint_stats,
        }
        return r_memory


    @staticmethod
    def unmanaged_truncation(trajectory: Dict[str, Any]) -> Tuple[bool, int]:
        """(fired, truncations): fired is True when the harness truncated the context at
        a point before which the rollout had not called Summary_context or Filter_context."""
        tool_used = False
        fired = False
        total = 0
        for stage in ("tau_1", "tau_2", "tau_3"):
            data = trajectory.get(stage, {}) or {}
            cuts = sorted(int(c) for c in (data.get("context_truncation_steps") or []))
            total += len(cuts)
            for i, step in enumerate(data.get("trajectory", []) or []):
                # a truncation recorded at index i happened while predicting step i
                if any(c == i for c in cuts) and not tool_used:
                    fired = True
                if str(step.get("action", "")).startswith(("Summary_context", "Filter_context")):
                    tool_used = True
        return fired, total

    def compute_penalty_value(self, N_stage3: int, T_memory: int) -> float:
        """
        Computes the penalty equation:
        P_penalty = P_rounds * indicator(N_stage3 > N_max) + P_overflow * indicator(T_memory > T_max_memory)

        N_stage3 is the number of Stage 3 steps only. T_memory is the estimated
        token count of the memories this rollout added to long-term memory.

        Returns:
            float: Penalty value (0.0 if no violations, negative number if violations occur).
        """
        ind_rounds = int(N_stage3 > self.N_max)
        ind_overflow = int(T_memory > self.T_max_memory)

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
        # R_context scores the Stage 2 exercise; skipped unless it carries weight
        r_context = self.compute_context_reward(trajectory) if self.w_context else 0.0
        r_memory = self.compute_memory_reward(trajectory)

        # Extract step counts and T_used. Only Stage 3 length is penalised.
        N_stage3 = len(trajectory.get("tau_3", {}).get("trajectory", []))
        # Steps after the missing-result.csv reminder do not count towards the penalty
        reminder_step = trajectory.get("tau_3", {}).get("result_reminder_step")
        if reminder_step is not None:
            N_stage3 = min(N_stage3, int(reminder_step))
        N_rounds = (
            len(trajectory.get("tau_1", {}).get("trajectory", [])) +
            len(trajectory.get("tau_2", {}).get("trajectory", [])) +
            N_stage3
        )
        
        total_chars = sum(
            len(str(step.get("observation", ""))) + len(str(step.get("response", "")))
            for stage in ["tau_1", "tau_2", "tau_3"]
            for step in trajectory.get(stage, {}).get("trajectory", [])
        )
        T_used = total_chars // 4

        # Overflow penalty looks only at what this rollout wrote to long-term memory
        T_memory = sum(len(str(m.get("content", ""))) for m in mr.new_memories(trajectory)) // 4

        truncation_fired, truncations = self.unmanaged_truncation(trajectory)
        p_penalty = self.compute_penalty_value(N_stage3, T_memory)
        if truncation_fired:
            p_penalty += self.P_truncation
        r_composite = self.compute_total_reward(r_task, r_context, r_memory, p_penalty)

        breakdown = {
            "r_task": r_task,
            "r_context": r_context,
            "r_memory": r_memory,
            "p_penalty": p_penalty,
            "r_composite": r_composite,
            "N_rounds": N_rounds,
            "N_stage3": N_stage3,
            "result_reminder_fired": reminder_step is not None,
            "context_truncations": truncations,
            "unmanaged_truncation": truncation_fired,
            "memory": dict(self.last_memory_breakdown),
            "T_used": T_used,
            "T_memory": T_memory,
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
      A_T       = R_k − μ_G                          terminal advantage, broadcast
                  (adv_norm="none", Dr. GRPO default). With adv_norm="std":
                  A_T = (R_k − μ_G) / max(σ_G, σ_floor), which inflates
                  low-variance (all-right / all-wrong) groups.
      σ_G       = sample std dev (ddof=1) of group rewards
      σ_floor   = minimum divisor when adv_norm="std"
      D_KL_t    = exp(log π_ref − log π_θ) − (log π_ref − log π_θ) − 1
      π_ref     = base model with LoRA adapter disabled
      β         = KL penalty coefficient

    If clip_eps > 0 the ratio term is the PPO surrogate
    min(ρ_t · A_T, clip(ρ_t, 1−ε, 1+ε) · A_T).
    """
    def __init__(
        self,
        reward_calculator: Optional[CompositeRewardCalculator] = None,
        clip_eps: float = 0.0,
        beta: float = 0.1,
        sigma_floor: float = 0.1,
        eps: float = 1e-8,
        adv_norm: str = "none",
    ):
        if adv_norm not in ("none", "std"):
            raise ValueError(f"adv_norm must be 'none' or 'std', got {adv_norm!r}")
        self.reward_calculator = reward_calculator or CompositeRewardCalculator()
        self.clip_eps = clip_eps
        self.beta = beta
        self.sigma_floor = sigma_floor
        self.eps = eps
        self.adv_norm = adv_norm

    def compute_group_advantages(
        self,
        group_trajectories: List[Dict[str, Any]],
        eval_results: List[Dict[str, Any]]
    ) -> Tuple[List[Tuple[float, float, List[Dict[str, Any]]]], bool]:
        """
        Given K parallel trajectories for the same task in group G:
        1. Compute terminal composite reward R(tau_k) for each trajectory.
        2. Calculate group mean mu_G and sample std sigma_G (ddof=1).
        3. A_T = r_k - mu_G, or (r_k - mu_G) / max(sigma_G, sigma_floor) with adv_norm="std".
        4. Broadcast A_t = A_T to all steps across Stage 1, Stage 2, Stage 3.

        Returns (processed_group, skipped). If sigma_G < eps the group is
        skipped: advantages are 0 and the caller should not train on it.
        """
        K = len(group_trajectories)
        assert K > 0, "Trajectory group G cannot be empty."

        # Tasks without a gold SQL: use the answer SQL of the rollouts that passed as the
        # reference for the memory reward. With no passing rollout it stays neutral.
        if not any((t.get("gold_sql") or "").strip() for t in group_trajectories):
            ref = mr.reference_sql_from_group(group_trajectories, eval_results)
            for t in group_trajectories:
                t["reference_sql"] = ref or None

        rewards = []
        breakdowns = []
        for i in range(K):
            r_composite, bd = self.reward_calculator.calculate_reward(group_trajectories[i], eval_results[i])
            rewards.append(r_composite)
            breakdowns.append(bd)
        self.last_breakdowns = breakdowns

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

        denom = max(sigma_G, self.sigma_floor) if self.adv_norm == "std" else 1.0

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
            f"GRPO Group Advantages (K={K}, norm={self.adv_norm}): mu_G={mu_G:.4f}, "
            f"sigma_G={sigma_G:.4f}, denom={denom:.4f}, rewards={[f'{r:.4f}' for r in rewards]}"
        )
        return processed_group, False

    def compute_batch_objective(
        self,
        batch_data: List[Dict[str, Any]]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Batch-level reporting objective matching the trainer's loss:

        J(θ) = (1/|E|) Σ_q Σ_k Σ_t [ ρ_t · A_T − β · D_KL_t ]

        where ρ_t = exp(new_lp_t − old_lp_t). When self.clip_eps > 0 the ratio
        term is the PPO surrogate min(ρ_t·A_t, clip(ρ_t, 1−ε, 1+ε)·A_t).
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
                    all_rhos.append(rho_t)

                    A_t = steps[t]["advantage_A_t"]
                    ratio_term = rho_t * A_t
                    if self.clip_eps > 0:
                        clipped = max(1.0 - self.clip_eps, min(1.0 + self.clip_eps, rho_t))
                        ratio_term = min(ratio_term, clipped * A_t)
                    diff = ref_lp - new_lp
                    D_KL_t = math.exp(min(diff, 20.0)) - diff - 1.0

                    step_obj = ratio_term - self.beta * D_KL_t
                    task_obj += step_obj
                    task_ratio_term += ratio_term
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
