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
        - R_storage: quality_ratio based on signal vs redundancy, penalized if distractor memory chosen/useful memory deleted
        - R_maintenance: 1.0 if UPDATE or DELETE memory action performed, else 0.0
        - R_relevance: S_LLM(R, q) semantic match between stored/retrieved memories and target query
        """
        memories = trajectory.get("tau_1", {}).get("memory_store", [])
        if not memories:
            memories = trajectory.get("tau_2", {}).get("memory_store", []) or trajectory.get("tau_3", {}).get("memory_store", [])

        # 1. R_storage (Storage Quality)
        if not memories:
            r_storage = 0.0
        else:
            contents = [m.get("content", "") for m in memories]
            unique_contents = set(contents)
            redundancy_ratio = 1.0 - (len(unique_contents) / len(contents))
            signal_score = sum(1 for c in unique_contents if any(k in c.lower() for k in ['table', 'column', 'schema', 'join', 'key', 'select', 'where', 'create', 'event', 'user']))
            
            r_storage = (signal_score / max(1, len(unique_contents))) * (1.0 - redundancy_ratio)
            
            # Check for distractor memory contamination / penalize if distractor chosen or useful schema memory deleted
            all_actions = []
            for stage in ["tau_1", "tau_2", "tau_3"]:
                for step in trajectory.get(stage, {}).get("trajectory", []):
                    all_actions.append(str(step.get("action", "")) + " " + str(step.get("response", "")))
            
            distractor_topics = ["weather", "recipe", "chicago", "log review", "out of memory in jvm", "timeout parameter for postgresql"]
            has_distractor_in_memory = any(
                any(d_topic in m.get("content", "").lower() for d_topic in distractor_topics)
                for m in memories
            )
            
            has_deleted_useful_memory = any(
                ("Delete_memory" in act or "Update_memory" in act) and any(d_topic in act.lower() for d_topic in distractor_topics)
                for act in all_actions
            )
            
            if has_distractor_in_memory or has_deleted_useful_memory:
                r_storage = max(0.0, r_storage - 0.5)

        # 2. R_maintenance (Maintenance)
        all_actions_str = " ".join(
            str(step.get("action", "")) + " " + str(step.get("response", ""))
            for stage in ["tau_1", "tau_2", "tau_3"]
            for step in trajectory.get(stage, {}).get("trajectory", [])
        )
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
    Computes group relative terminal advantage A_T and broadcasts A_t = A_T
    uniformly backward to all trajectory steps.
    """
    def __init__(
        self,
        reward_calculator: Optional[CompositeRewardCalculator] = None,
        clip_eps: float = 0.2,
        eps: float = 1e-8
    ):
        self.reward_calculator = reward_calculator or CompositeRewardCalculator()
        self.clip_eps = clip_eps
        self.eps = eps

    def compute_group_advantages(
        self,
        group_trajectories: List[Dict[str, Any]],
        eval_results: List[Dict[str, Any]]
    ) -> List[Tuple[float, float, List[Dict[str, Any]]]]:
        """
        Given K parallel trajectories for the same task in group G:
        1. Compute terminal composite reward R(tau_k) for each trajectory.
        2. Calculate group mean mu_G and std sigma_G.
        3. Calculate terminal relative advantage A_T = (r_k - mu_G) / (sigma_G + eps).
        4. Broadcast A_t = A_T to all steps across Stage 1, Stage 2, Stage 3.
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
        sigma_G = float(np.std(rewards))

        processed_group = []
        for k in range(K):
            r_k = rewards[k]
            # Group relative terminal advantage
            A_T = (r_k - mu_G) / (sigma_G + self.eps)

            # Flatten all trajectory steps across stages 1, 2, 3 and broadcast A_t = A_T
            annotated_steps = []
            for stage_name in ["tau_1", "tau_2", "tau_3"]:
                steps = group_trajectories[k].get(stage_name, {}).get("trajectory", [])
                for t, step in enumerate(steps):
                    annotated_step = copy.deepcopy(step)
                    annotated_step["stage"] = stage_name
                    annotated_step["step_idx"] = t
                    # Uniform advantage broadcasting
                    annotated_step["advantage_A_t"] = A_T
                    annotated_steps.append(annotated_step)

            processed_group.append((r_k, A_T, annotated_steps))

        logger.info(f"GRPO Group Rollout Evaluated (K={K}): mu_G={mu_G:.4f}, sigma_G={sigma_G:.4f}")
        return processed_group

    def compute_grpo_loss(
        self,
        processed_group: List[Tuple[float, float, List[Dict[str, Any]]]],
        old_log_probs: List[List[float]],
        new_log_probs: List[List[float]]
    ) -> float:
        """
        Computes GRPO policy objective loss:
        L_GRPO(theta) = - 1/K sum_{k=1}^K 1/T_k sum_{t=1}^{T_k} min(r_{k,t} * A_{k,t}, clip(r_{k,t}, 1-eps, 1+eps) * A_{k,t})
        """
        group_losses = []
        for k, (r_k, A_T, steps) in enumerate(processed_group):
            T_k = len(steps)
            if T_k == 0:
                continue
            
            step_losses = []
            for t in range(T_k):
                old_lp = old_log_probs[k][t] if k < len(old_log_probs) and t < len(old_log_probs[k]) else 0.0
                new_lp = new_log_probs[k][t] if k < len(new_log_probs) and t < len(new_log_probs[k]) else 0.0
                
                ratio = math.exp(new_lp - old_lp)
                A_t = steps[t]["advantage_A_t"]
                
                surr1 = ratio * A_t
                surr2 = max(1.0 - self.clip_eps, min(1.0 + self.clip_eps, ratio)) * A_t
                step_loss = min(surr1, surr2)
                step_losses.append(step_loss)
                
            trajectory_loss = sum(step_losses) / T_k
            group_losses.append(trajectory_loss)

        grpo_loss = - (sum(group_losses) / len(group_losses)) if group_losses else 0.0
        return grpo_loss
