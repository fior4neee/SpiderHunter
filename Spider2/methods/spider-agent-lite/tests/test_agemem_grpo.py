"""
Tests for the AgeMem GRPO training rework.

All tests run on the laptop without a GPU.

    python -m pytest tests/test_agemem_grpo.py -v
"""
import copy
import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest

import numpy as np
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spider_agent.training.grpo import StepwiseGRPO, CompositeRewardCalculator


# ---------------------------------------------------------------------------
# 1. Adapter key patching round-trip
# ---------------------------------------------------------------------------

class TestAdapterKeyPatching(unittest.TestCase):
    """Item 3: adapter keys must be rewritten for vLLM multimodal wrapper."""

    def test_patch_round_trip(self):
        """PEFT keys → vLLM keys and back are consistent."""
        peft_keys = [
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.model.layers.31.mlp.gate_proj.lora_B.weight",
            "base_model.model.model.embed_tokens.weight",
        ]
        expected_vllm = [
            "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight",
            "base_model.model.language_model.model.layers.31.mlp.gate_proj.lora_B.weight",
            "base_model.model.language_model.model.embed_tokens.weight",
        ]

        # Forward: PEFT → vLLM
        vllm_keys = [
            k.replace("base_model.model.model.", "base_model.model.language_model.model.")
            for k in peft_keys
        ]
        self.assertEqual(vllm_keys, expected_vllm)

        # Reverse: vLLM → PEFT
        recovered = [
            k.replace("base_model.model.language_model.model.", "base_model.model.model.")
            for k in vllm_keys
        ]
        self.assertEqual(recovered, peft_keys)

    def test_idempotent(self):
        """Patching an already-patched key must not double-patch."""
        already_patched = "base_model.model.language_model.model.layers.0.q_proj.lora_A.weight"
        result = already_patched.replace(
            "base_model.model.model.", "base_model.model.language_model.model."
        )
        self.assertEqual(result, already_patched)

    def test_safetensors_file_round_trip(self):
        """Full file-level round trip with patch_adapter_keys_for_vllm."""
        try:
            import safetensors.torch as st
            import torch
        except ImportError:
            self.skipTest("safetensors or torch not installed")

        from run_agemem_training import patch_adapter_keys_for_vllm

        with tempfile.TemporaryDirectory() as src_dir, \
             tempfile.TemporaryDirectory() as dst_dir:
            # Create fake adapter
            tensors = {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":
                    torch.randn(16, 3584),
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight":
                    torch.randn(3584, 16),
            }
            st.save_file(tensors, os.path.join(src_dir, "adapter_model.safetensors"))
            config = {"r": 16, "lora_alpha": 32, "target_modules": ["q_proj"]}
            with open(os.path.join(src_dir, "adapter_config.json"), "w") as f:
                json.dump(config, f)

            result_dir = patch_adapter_keys_for_vllm(src_dir, dst_dir)
            self.assertEqual(result_dir, dst_dir)

            patched = st.load_file(os.path.join(dst_dir, "adapter_model.safetensors"))
            for key in patched:
                self.assertIn("language_model.model.layers", key)
                self.assertNotIn(".model.model.layers", key.replace("language_model.model.", ""))


# ---------------------------------------------------------------------------
# 2. Advantage computation: floor & zero-spread skip
# ---------------------------------------------------------------------------

class TestAdvantageComputation(unittest.TestCase):
    """Items 8 & 12: sigma_floor, ddof=1, zero-spread skip."""

    def _make_trajectory(self, success: bool):
        return {
            "tau_1": {"trajectory": [{"observation": "ok", "response": "resp", "action": "Bash(code='ls')"}]},
            "tau_2": {"trajectory": []},
            "tau_3": {"trajectory": []},
            "final_done": True,
            "final_result": "result",
            "question": "test query",
        }

    def test_sigma_floor_applied(self):
        """When sigma_G < sigma_floor, denominator = sigma_floor, not sigma_G."""
        grpo = StepwiseGRPO(sigma_floor=0.1)
        trajectories = [self._make_trajectory(True), self._make_trajectory(True)]
        evals = [
            {"success": True, "exec_acc": 1.0},
            {"success": True, "exec_acc": 1.0},
        ]
        processed, skipped = grpo.compute_group_advantages(trajectories, evals)
        if not skipped:
            rewards = [r for r, _, _ in processed]
            sigma = float(__import__("numpy").std(rewards, ddof=1))
            if sigma < 0.1:
                # Verify advantage uses sigma_floor
                for _, A_T, _ in processed:
                    if abs(A_T) > 1e-8:
                        # The advantage should be bounded by using sigma_floor
                        self.assertLessEqual(abs(A_T), max(rewards) / 0.1 + 1.0)

    def test_zero_spread_skip(self):
        """Identical rewards ⇒ sigma_G ~ 0 ⇒ group skipped, advantages = 0."""
        grpo = StepwiseGRPO(sigma_floor=0.1)
        traj = self._make_trajectory(True)
        trajectories = [copy.deepcopy(traj) for _ in range(3)]
        evals = [{"success": True, "exec_acc": 1.0}] * 3

        processed, skipped = grpo.compute_group_advantages(trajectories, evals)
        self.assertTrue(skipped, "Identical rewards must mark group as skipped")
        for r_k, A_T, steps in processed:
            self.assertAlmostEqual(A_T, 0.0)

    def test_ddof1_used(self):
        """With adv_norm="std", the standard deviation must use ddof=1 (sample std)."""
        import numpy as np
        grpo = StepwiseGRPO(sigma_floor=0.0001, adv_norm="std")
        t1 = self._make_trajectory(True)
        t2 = self._make_trajectory(False)
        trajectories = [t1, t2]
        evals = [
            {"success": True, "exec_acc": 1.0},
            {"success": False, "exec_acc": 0.0},
        ]
        processed, skipped = grpo.compute_group_advantages(trajectories, evals)
        self.assertFalse(skipped)
        rewards = [r for r, _, _ in processed]
        expected_sigma = float(np.std(rewards, ddof=1))
        # Verify advantage magnitude is consistent with ddof=1
        mu = float(np.mean(rewards))
        denom = max(expected_sigma, 0.0001)
        for r, A_T, _ in processed:
            expected_A = (r - mu) / denom
            self.assertAlmostEqual(A_T, expected_A, places=5)

    def test_return_type_is_tuple_with_skip_flag(self):
        """compute_group_advantages returns (processed_group, skipped_bool)."""
        grpo = StepwiseGRPO()
        t = self._make_trajectory(True)
        result = grpo.compute_group_advantages([t], [{"success": True, "exec_acc": 1.0}])
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], list)
        self.assertIsInstance(result[1], bool)


# ---------------------------------------------------------------------------
# 3. KL divergence estimator (grpo.py batch objective)
# ---------------------------------------------------------------------------

class TestKLEstimator(unittest.TestCase):
    """Item 12: KL = exp(ref - new) - (ref - new) - 1."""

    def test_kl_formula(self):
        """Verify the KL estimator in compute_batch_objective."""
        grpo = StepwiseGRPO(beta=0.1, clip_eps=0.0)
        ref_lp, new_lp = -1.0, -1.5
        diff = ref_lp - new_lp  # 0.5
        expected_kl = math.exp(diff) - diff - 1.0

        batch_data = [{
            "instance_id": "test",
            "processed_group": [(0.5, 1.0, [{"advantage_A_t": 1.0, "stage": "tau_1", "step_idx": 0}])],
            "old_log_probs": [[0.0]],
            "new_log_probs": [[new_lp]],
            "ref_log_probs": [[ref_lp]],
        }]
        _, stats = grpo.compute_batch_objective(batch_data)
        self.assertAlmostEqual(stats["mean_kl"], expected_kl, places=5)

    def test_kl_zero_when_ref_equals_new(self):
        """When ref == new, KL = exp(0) - 0 - 1 = 0."""
        grpo = StepwiseGRPO(beta=0.1)
        batch_data = [{
            "instance_id": "test",
            "processed_group": [(0.5, 1.0, [{"advantage_A_t": 1.0, "stage": "tau_1", "step_idx": 0}])],
            "old_log_probs": [[0.0]],
            "new_log_probs": [[-1.0]],
            "ref_log_probs": [[-1.0]],
        }]
        _, stats = grpo.compute_batch_objective(batch_data)
        self.assertAlmostEqual(stats["mean_kl"], 0.0, places=5)


# ---------------------------------------------------------------------------
# 4. Stage system messages: no Stage 1 text in Stages 2/3
# ---------------------------------------------------------------------------

class TestStagePromptLeak(unittest.TestCase):
    """Item 9: Stage 1 addendum must not appear in Stages 2/3."""

    def test_stage1_addendum_removed_in_stage2(self):
        """After run_stage_1, the Stage 1 addendum must not be in Stage 2/3 system message."""
        from spider_agent.training.pipeline import AgeMemPipeline, STAGE1_EXPLORATION_SYSTEM_ADDENDUM

        agent = MagicMock()
        agent.history_messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are an agent. Question: What is X?"}]}
        ]
        agent.memory_store = MagicMock()
        agent.memory_store.memories = []
        agent.get_trajectory.return_value = {"trajectory": []}
        agent.run.return_value = (False, "")

        pipeline = AgeMemPipeline(agent=agent, env=MagicMock(), max_stage1_steps=1, max_stage2_steps=1)

        task_config = {"question": "What is X?", "instance_id": "test"}
        pipeline.run_stage_1(task_config)

        # After Stage 1, the addendum is in the system message
        sys_text_after_s1 = agent.history_messages[0]["content"][0]["text"]
        self.assertIn("STAGE 1", sys_text_after_s1)

        # Run Stage 2 — should restore clean text
        pipeline.run_stage_2(task_config, distractors=[])
        sys_text_after_s2 = agent.history_messages[0]["content"][0]["text"]
        self.assertNotIn("STAGE 1: ACTIVE LTM CONSTRUCTION", sys_text_after_s2)
        self.assertNotIn(STAGE1_EXPLORATION_SYSTEM_ADDENDUM.strip()[:40], sys_text_after_s2)

    def test_stage3_has_real_question(self):
        """Stage 3 must carry the real task question."""
        from spider_agent.training.pipeline import AgeMemPipeline

        agent = MagicMock()
        agent.history_messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are an agent. Question: What is X?"}]}
        ]
        agent.memory_store = MagicMock()
        agent.memory_store.memories = []
        agent.get_trajectory.return_value = {"trajectory": []}
        agent.run.return_value = (False, "")

        pipeline = AgeMemPipeline(agent=agent, env=MagicMock(),
                                  max_stage1_steps=1, max_stage2_steps=1, max_stage3_steps=1)

        task_config = {"question": "What is X?", "instance_id": "test"}
        pipeline.run_stage_1(task_config)
        pipeline.run_stage_2(task_config, distractors=[])
        pipeline.run_stage_3(task_config)

        # Stage 3 instruction should contain the real question
        s3_messages = [m for m in agent.history_messages if m["role"] == "user"]
        s3_text = " ".join(
            m["content"][0]["text"] if isinstance(m["content"], list)
            else m["content"]
            for m in s3_messages
        )
        self.assertIn("What is X?", s3_text)


# ---------------------------------------------------------------------------
# 5. Truncation rule: system message preserved
# ---------------------------------------------------------------------------

class TestTruncation(unittest.TestCase):
    """Item 5: message-level truncation preserving system message."""

    def test_system_message_preserved(self):
        """_truncate_messages must keep messages[0] (system) even when context is huge."""
        # Import the function from local_server (it's pure Python, no GPU needed)
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        # We inline the function to avoid importing torch dependencies
        def _truncate_messages(messages, response_text, max_seq_len):
            if len(messages) <= 1:
                return messages
            sys_msg = messages[0]
            sys_est = len(sys_msg.get("content", "")) // 3
            resp_est = len(response_text) // 3
            overhead = 200
            budget = max_seq_len - sys_est - resp_est - overhead
            turns = list(messages[1:])
            total_turn_est = sum(len(t.get("content", "")) // 3 for t in turns)
            while turns and total_turn_est > budget:
                dropped = turns.pop(0)
                total_turn_est -= len(dropped.get("content", "")) // 3
            return [sys_msg] + turns

        sys_msg = {"role": "system", "content": "System prompt " * 100}
        user_msgs = [
            {"role": "user", "content": f"Turn {i} " * 500}
            for i in range(20)
        ]
        messages = [sys_msg] + user_msgs
        response = "The answer is 42 " * 50

        result = _truncate_messages(messages, response, max_seq_len=4096)

        # System message must be first
        self.assertEqual(result[0]["role"], "system")
        self.assertIn("System prompt", result[0]["content"])

        # Some user messages should have been dropped
        self.assertLess(len(result), len(messages))
        # But at least the system message remains
        self.assertGreaterEqual(len(result), 1)

    def test_short_context_not_truncated(self):
        """Short context should not be truncated."""
        def _truncate_messages(messages, response_text, max_seq_len):
            if len(messages) <= 1:
                return messages
            sys_msg = messages[0]
            sys_est = len(sys_msg.get("content", "")) // 3
            resp_est = len(response_text) // 3
            overhead = 200
            budget = max_seq_len - sys_est - resp_est - overhead
            turns = list(messages[1:])
            total_turn_est = sum(len(t.get("content", "")) // 3 for t in turns)
            while turns and total_turn_est > budget:
                dropped = turns.pop(0)
                total_turn_est -= len(dropped.get("content", "")) // 3
            return [sys_msg] + turns

        messages = [
            {"role": "system", "content": "Short system prompt"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        result = _truncate_messages(messages, "response", max_seq_len=32768)
        self.assertEqual(len(result), 3)


# ---------------------------------------------------------------------------
# 6. Remote command strings: detached, no self-matching kill patterns
# ---------------------------------------------------------------------------

class TestServerManagerCommands(unittest.TestCase):
    """Item 1: setsid/nohup launch, no self-matching kill, PID-file-based stop."""

    def test_detached_launch_command(self):
        """Launch commands must use setsid + nohup + redirect all streams."""
        from run_agemem_training import ServerManager

        mgr = ServerManager(ssh_host="1.2.3.4")

        # Capture the command that _ssh_detached would build
        commands_sent = []
        original_ssh = mgr._ssh
        def capture_ssh(cmd, timeout=30):
            commands_sent.append(cmd)
            return MagicMock(returncode=0, stdout="", stderr="")
        mgr._ssh = capture_ssh

        mgr._ssh_detached(
            "vllm serve model --port 8000",
            "/workspace/.vllm.pid",
            "/root/vllm.log",
        )

        self.assertEqual(len(commands_sent), 1)
        cmd = commands_sent[0]
        self.assertIn("setsid", cmd)
        self.assertIn("nohup", cmd)
        self.assertIn("< /dev/null", cmd)
        self.assertIn("> /root/vllm.log 2>&1", cmd)
        self.assertIn("echo $!", cmd)
        self.assertIn("/workspace/.vllm.pid", cmd)

    def test_stop_uses_pid_file_not_pkill(self):
        """stop() must read PID file and kill -9 that PID — never pkill."""
        from run_agemem_training import ServerManager

        mgr = ServerManager(ssh_host="1.2.3.4")
        commands_sent = []
        def capture_ssh(cmd, timeout=30):
            commands_sent.append(cmd)
            if "cat" in cmd:
                return MagicMock(returncode=0, stdout="12345", stderr="")
            return MagicMock(returncode=0, stdout="", stderr="")
        mgr._ssh = capture_ssh

        mgr.stop()

        full = " ".join(commands_sent)
        self.assertNotIn("pkill", full, "Must not use pkill — it can match its own SSH shell")
        self.assertNotIn("killall", full)
        self.assertIn("kill -9 12345", full)

    def test_no_cd_before_background(self):
        """No 'cd X &&' in front of the backgrounded command."""
        from run_agemem_training import ServerManager

        mgr = ServerManager(ssh_host="1.2.3.4")
        commands_sent = []
        mgr._ssh = lambda cmd, timeout=30: (commands_sent.append(cmd) or
                                             MagicMock(returncode=0, stdout="", stderr=""))
        mgr._ssh_detached("python3 server.py", "/tmp/pid", "/tmp/log")

        cmd = commands_sent[0]
        self.assertNotRegex(cmd, r'cd\s+\S+\s*&&\s*setsid',
                            "'cd X && setsid' breaks detached launch")


# ---------------------------------------------------------------------------
# 7. Disjoint stage trajectories
# ---------------------------------------------------------------------------

class TestDisjointTrajectories(unittest.TestCase):
    """Item 13: tau_1, tau_2, tau_3 must be disjoint."""

    def test_clear_trajectory_makes_disjoint(self):
        """After clear_trajectory(), get_trajectory() returns empty lists."""
        from spider_agent.agent.agents import AgeMemAgent

        agent = AgeMemAgent.__new__(AgeMemAgent)
        agent.observations = ["obs1", "obs2"]
        agent.actions = ["act1"]
        agent.thoughts = ["t1"]
        agent.responses = ["r1"]
        agent.logprobs = [-0.5]
        agent.training_steps = [{"step": 1}]
        agent.history_messages = [{"role": "system", "content": "sys"}]
        agent.memory_store = MagicMock()

        agent.clear_trajectory()

        self.assertEqual(agent.observations, [])
        self.assertEqual(agent.actions, [])
        self.assertEqual(agent.thoughts, [])
        self.assertEqual(agent.responses, [])
        self.assertEqual(agent.logprobs, [])
        self.assertEqual(agent.training_steps, [])
        # history_messages must persist
        self.assertEqual(len(agent.history_messages), 1)

    def test_pipeline_produces_disjoint_stages(self):
        """The pipeline must produce tau_1, tau_2, tau_3 with no shared steps."""
        from spider_agent.training.pipeline import AgeMemPipeline

        step_counter = [0]

        class FakeAgent:
            def __init__(self):
                self.history_messages = [
                    {"role": "system", "content": [{"type": "text", "text": "You are an agent. Q: What?"}]}
                ]
                self.memory_store = MagicMock()
                self.memory_store.memories = []
                self.max_steps = 1
                self._trajectories = []

            def set_env_and_task(self, env):
                pass

            def run(self, on_step=None):
                step_counter[0] += 1
                self._trajectories.append({"step": step_counter[0], "observation": "obs"})
                return False, ""

            def get_trajectory(self):
                result = {"trajectory": list(self._trajectories)}
                return result

            def reset_stm(self):
                from spider_agent.agent.memory import ContextManager
                self.history_messages = [self.history_messages[0]]
                self.clear_trajectory()

            def clear_trajectory(self):
                self._trajectories.clear()

        agent = FakeAgent()
        pipeline = AgeMemPipeline(agent=agent, env=MagicMock(),
                                  max_stage1_steps=1, max_stage2_steps=1, max_stage3_steps=1)

        task = {"question": "What?", "instance_id": "test"}
        result = pipeline.run_unified_pipeline(task, distractors=[])

        tau1_steps = result["tau_1"]["trajectory"]
        tau2_steps = result["tau_2"]["trajectory"]
        tau3_steps = result["tau_3"]["trajectory"]

        # Steps across stages must be unique
        all_step_ids = (
            [s["step"] for s in tau1_steps] +
            [s["step"] for s in tau2_steps] +
            [s["step"] for s in tau3_steps]
        )
        self.assertEqual(len(all_step_ids), len(set(all_step_ids)),
                         "Trajectory steps must not repeat across stages")


# ---------------------------------------------------------------------------
# 8. Clipping default off
# ---------------------------------------------------------------------------

class TestClippingDefault(unittest.TestCase):
    """Item 12: clip_eps defaults to 0.0 (unclipped)."""

    def test_default_clip_eps_is_zero(self):
        grpo = StepwiseGRPO()
        self.assertEqual(grpo.clip_eps, 0.0)

    def test_unclipped_ratio(self):
        """With clip_eps=0, ratio is not clamped."""
        grpo = StepwiseGRPO(clip_eps=0.0, beta=0.0)
        batch_data = [{
            "instance_id": "test",
            "processed_group": [(0.5, 1.0, [{"advantage_A_t": 1.0, "stage": "tau_1", "step_idx": 0}])],
            "old_log_probs": [[-5.0]],  # old
            "new_log_probs": [[-1.0]],  # new >> old → large rho
            "ref_log_probs": [[-1.0]],
        }]
        _, stats = grpo.compute_batch_objective(batch_data)
        rho = math.exp(-1.0 - (-5.0))  # exp(4) ≈ 54.6
        self.assertAlmostEqual(stats["mean_rho"], rho, places=1)

    def _batch(self, adv):
        return [{
            "instance_id": "test",
            "processed_group": [(0.5, adv, [{"advantage_A_t": adv, "stage": "tau_1", "step_idx": 0}])],
            "old_log_probs": [[-5.0]],
            "new_log_probs": [[-1.0]],  # rho = exp(4) ≈ 54.6
            "ref_log_probs": [[-1.0]],
        }]

    def test_clipped_ratio_positive_advantage(self):
        """PPO surrogate: with A > 0 a ratio above 1+eps is capped at (1+eps)·A."""
        grpo = StepwiseGRPO(clip_eps=0.2, beta=0.0)
        J, _ = grpo.compute_batch_objective(self._batch(1.0))
        self.assertAlmostEqual(J, 1.2, places=4)

    def test_clipped_ratio_negative_advantage_keeps_pull_back(self):
        """PPO surrogate: with A < 0 the unclipped (worse) term is kept, so the
        objective still pushes an over-grown ratio back down."""
        grpo = StepwiseGRPO(clip_eps=0.2, beta=0.0)
        J, _ = grpo.compute_batch_objective(self._batch(-1.0))
        self.assertAlmostEqual(J, -math.exp(4.0), places=2)


# ---------------------------------------------------------------------------
# 9. Defaults match specification
# ---------------------------------------------------------------------------

class TestDefaults(unittest.TestCase):
    """Item 10: learning_rate=1e-5, max_seq_len=32768, max_tokens=16384."""

    def test_grpo_defaults(self):
        grpo = StepwiseGRPO()
        self.assertEqual(grpo.beta, 0.1)
        self.assertEqual(grpo.clip_eps, 0.0)
        self.assertEqual(grpo.sigma_floor, 0.1)

    def test_argparse_defaults(self):
        """Main argparser defaults must match spec."""
        import argparse
        # Import just main to inspect defaults without running
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "run_agemem_training",
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "run_agemem_training.py")
        )
        mod = importlib.util.module_from_spec(spec)
        # Don't exec — just parse defaults from the source
        with open(spec.origin) as f:
            source = f.read()

        self.assertIn('default=1e-5', source, "learning_rate default must be 1e-5")
        self.assertIn('default=32768', source, "max_seq_len default must be 32768")
        self.assertIn('default=0.1', source)  # beta
        self.assertIn('default=0.0', source)  # clip_eps


# ---------------------------------------------------------------------------
# 10. Separate model paths (review item 1)
# ---------------------------------------------------------------------------

class TestSeparateModelPaths(unittest.TestCase):
    """vLLM and trainer must use different model paths and a fixed served name."""

    def test_server_manager_defaults(self):
        from run_agemem_training import ServerManager
        mgr = ServerManager(ssh_host="1.2.3.4")
        self.assertEqual(mgr.vllm_model_path, "RedHatAI/Qwen3.8-27B-INT4")
        self.assertEqual(mgr.trainer_model_path, "Qwen/Qwen3.8-27B")
        self.assertEqual(mgr.served_model_name, "qwen-27b")
        self.assertFalse(hasattr(mgr, "model_path"))

    def test_vllm_start_uses_vllm_model_and_served_name(self):
        from run_agemem_training import ServerManager
        mgr = ServerManager(
            ssh_host="1.2.3.4",
            vllm_model_path="cyankiwi/Qwen3.8-27B-AWQ-INT4",
            served_model_name="qwen-27b",
        )
        commands = []
        mgr._ssh = lambda cmd, timeout=30: (commands.append(cmd) or
                                              MagicMock(returncode=0, stdout="", stderr=""))
        mgr._ssh_detached = lambda cmd, pid, log: commands.append(cmd)
        mgr._wait_healthy = lambda url, path, t: True

        mgr._start_vllm()
        cmd = commands[0]
        self.assertIn("cyankiwi/Qwen3.8-27B-AWQ-INT4", cmd)
        self.assertIn("--served-model-name qwen-27b", cmd)
        self.assertNotIn("Qwen/Qwen3.8-27B", cmd)

    def test_trainer_start_uses_trainer_model(self):
        from run_agemem_training import ServerManager
        mgr = ServerManager(
            ssh_host="1.2.3.4",
            trainer_model_path="Qwen/Qwen3.8-27B",
            vllm_model_path="RedHatAI/Qwen3.8-27B-INT4",
        )
        commands = []
        mgr._ssh_detached = lambda cmd, pid, log: commands.append(cmd)
        mgr._wait_healthy = lambda url, path, t: True

        mgr._start_trainer()
        cmd = commands[0]
        self.assertIn("Qwen/Qwen3.8-27B", cmd)
        self.assertNotIn("RedHatAI", cmd)
        self.assertNotIn("INT4", cmd)

    def test_verify_adapter_uses_served_name(self):
        """verify_adapter_active must query the served_model_name, not the repo path."""
        from run_agemem_training import ServerManager
        mgr = ServerManager(ssh_host="1.2.3.4", served_model_name="qwen-27b")

        posted = []

        def fake_post(url, json=None, timeout=30):
            posted.append(json)
            resp = MagicMock()
            lp_val = -0.5 if json["model"] == "step_1" else -1.0
            resp.json.return_value = {
                "choices": [{"message": {"content": "4"},
                             "logprobs": {"content": [{"logprob": lp_val}]}}]
            }
            return resp

        with patch("requests.post", side_effect=fake_post):
            result = mgr.verify_adapter_active("step_1")

        base_model_used = posted[0]["model"]
        self.assertEqual(base_model_used, "qwen-27b")
        self.assertTrue(result)


# ---------------------------------------------------------------------------
# 11. Fail-closed adapter hand-off (review item 2)
# ---------------------------------------------------------------------------

class TestFailClosedHandoff(unittest.TestCase):
    """Adapter hand-off must keep previous adapter on failure, abort after 2."""

    def test_patch_renames_keys(self):
        """_patch_adapter_for_vllm must rename PEFT keys and return the count."""
        try:
            import safetensors.torch as st
            import torch
        except ImportError:
            self.skipTest("safetensors or torch not installed")

        from local_server import _patch_adapter_for_vllm

        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            tensors = {
                "base_model.model.model.layers.0.q_proj.lora_A.weight": torch.randn(16, 64),
                "base_model.model.model.layers.0.q_proj.lora_B.weight": torch.randn(64, 16),
            }
            st.save_file(tensors, os.path.join(src, "adapter_model.safetensors"))
            with open(os.path.join(src, "adapter_config.json"), "w") as f:
                json.dump({"r": 16}, f)

            renamed = _patch_adapter_for_vllm(src, dst)
            self.assertEqual(renamed, 2)

            patched = st.load_file(os.path.join(dst, "adapter_model.safetensors"))
            for key in patched:
                self.assertIn("language_model.model.", key)
            self.assertTrue(os.path.exists(os.path.join(dst, "adapter_config.json")))

    def test_patch_zero_keys_raises(self):
        """_patch_adapter_for_vllm must raise ValueError when zero keys match."""
        try:
            import safetensors.torch as st
            import torch
        except ImportError:
            self.skipTest("safetensors or torch not installed")

        from local_server import _patch_adapter_for_vllm

        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            tensors = {
                "base_model.model.language_model.model.layers.0.q_proj.lora_A.weight":
                    torch.randn(16, 64),
            }
            st.save_file(tensors, os.path.join(src, "adapter_model.safetensors"))
            with open(os.path.join(src, "adapter_config.json"), "w") as f:
                json.dump({"r": 16}, f)

            with self.assertRaises(ValueError) as ctx:
                _patch_adapter_for_vllm(src, dst)
            self.assertIn("Zero keys renamed", str(ctx.exception))

    def test_consecutive_failure_counter_concept(self):
        """After 2 consecutive failures the loop should break."""
        consecutive = 0
        results = [False, False, True]
        broke = False
        for ok in results:
            if not ok:
                consecutive += 1
                if consecutive >= 2:
                    broke = True
                    break
            else:
                consecutive = 0
        self.assertTrue(broke, "Must break after 2 consecutive failures")

    def test_verify_called_for_first_adapter(self):
        """verify_adapter_active must be called for every adapter, including the first."""
        with open(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "run_agemem_training.py"
        )) as f:
            source = f.read()
        self.assertNotIn(
            "global_step\" > 0",
            source.replace("]", "\""),
            "Must not skip verification for the first adapter"
        )
        self.assertIn("verify_adapter_active", source)

    def test_abort_saves_before_break(self):
        """Source must save trajectory and checkpoint before breaking on 2 failures."""
        with open(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "run_agemem_training.py"
        )) as f:
            source = f.read()
        # The second check for consecutive_handoff_failures >= 2 is the
        # abort-after-save break. It must come after the checkpoint write.
        first_check = source.index("consecutive_handoff_failures >= 2")
        second_check = source.index("consecutive_handoff_failures >= 2",
                                     first_check + 1)
        # The checkpoint write uses checkpoint_file and must appear
        # between the two checks.
        save_idx = source.index("checkpoint_file", first_check)
        self.assertLess(first_check, save_idx,
                        "Checkpoint save must come after abort detection")
        self.assertLess(save_idx, second_check,
                        "Abort break must come after checkpoint save")

    def test_no_ssh_patch_command(self):
        """Patching must happen in the trainer server, not via SSH python3 -c."""
        with open(os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "run_agemem_training.py"
        )) as f:
            source = f.read()
        self.assertNotIn("python3 -c", source,
                         "Patching must not use inline python3 -c via SSH")


# ---------------------------------------------------------------------------
# 12. Hard-truncation drops oldest context after system (review item 5)
# ---------------------------------------------------------------------------

class TestHardTruncationDirection(unittest.TestCase):
    """Token-level truncation must drop oldest tokens after system message."""

    def test_system_tokens_preserved_after_hard_truncate(self):
        """The system message token boundary must not be breached."""
        sys_marker = "SYSTEM_MARKER_UNIQUE"
        old_marker = "OLD_CONTEXT_TURN"
        recent_marker = "RECENT_CONTEXT_TURN"

        sys_content = f"{sys_marker} " * 50
        messages = [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": f"{old_marker} " * 200},
            {"role": "assistant", "content": "ok " * 100},
            {"role": "user", "content": f"{recent_marker} " * 200},
        ]
        response_text = "The answer " * 100

        # Simulate the hard-truncation logic from local_server.py
        # We can't import (GPU deps), so inline the logic
        class FakeTokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(range(len(text.split())))
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return " ".join(m.get("content", "") for m in msgs)

        tok = FakeTokenizer()
        max_seq_len = 100

        context_text = tok.apply_chat_template(messages)
        full_text = context_text + " " + response_text
        context_ids = tok.encode(context_text)
        full_ids = tok.encode(full_text)

        if len(full_ids) > max_seq_len:
            resp_ids = tok.encode(response_text)
            excess = len(full_ids) - max_seq_len
            sys_content_str = messages[0].get("content", "")
            sys_tok_est = len(tok.encode(sys_content_str)) + 20
            drop_start = min(sys_tok_est, len(context_ids))
            drop_end = min(drop_start + excess, len(context_ids))
            context_ids = context_ids[:drop_start] + context_ids[drop_end:]
            full_ids = context_ids + resp_ids
            if len(full_ids) > max_seq_len:
                full_ids = full_ids[:max_seq_len]

        # System tokens are preserved (indices 0..drop_start-1 are kept)
        self.assertLessEqual(len(full_ids), max_seq_len)
        # The system tokens (first sys_tok_est) should be intact
        sys_tokens = list(range(sys_tok_est))
        for t in sys_tokens[:min(sys_tok_est, len(full_ids))]:
            self.assertIn(t, full_ids)


class TestTrainingStepCap(unittest.TestCase):
    """Which steps of a task are trained: Stage 3 solve steps, plan steps, memory steps with credit."""

    @staticmethod
    def _make(rollouts=4, s1=6, s2=3, s3=8):
        cands = []
        for r in range(rollouts):
            adv = 0.5 if r % 2 == 0 else -0.5
            def add(stage, t, action, **kw):
                cands.append(dict({"rollout": r, "stage": stage, "step_idx": t, "action": action,
                                   "advantage": adv, "prompt_chars": 1000}, **kw))
            for t in range(s1 - 1):
                if t % 2:
                    add("tau_1", t, "Add_memory(content='x')", memory_score=0.25 if t == 1 else 0.0)
                else:
                    add("tau_1", t, "LOCAL_DB_SQL(q)")
            add("tau_1", s1 - 1, "Terminate(output='stage_1_complete')")
            for t in range(s2):
                add("tau_2", t, "Submit_plan(plan={})" if t else "LOCAL_DB_SQL(q)")
            add("tau_3", 0, "Retrieve_memory(query='x')", memory_score=0.5)
            for t in range(1, s3 - 1):
                add("tau_3", t, "LOCAL_DB_SQL(q)")
            add("tau_3", s3 - 1, "Terminate(output='result.csv')")
        return cands

    def _select(self, cands=None, cap=20, **kw):
        from run_agemem_training import select_training_steps
        return select_training_steps(self._make() if cands is None else cands, cap, seed="t", **kw)

    def test_classes(self):
        from run_agemem_training import classify_training_step as cls
        c = lambda stage, action, idx=0, adv=0.5, score=0.0: {
            "stage": stage, "action": action, "step_idx": idx, "advantage": adv, "memory_score": score}
        self.assertEqual(cls(c("tau_3", "BIGQUERY_EXEC_SQL(q)"), 5), "solve")
        self.assertEqual(cls(c("tau_3", "Submit_plan(plan={})"), 5), "solve")
        self.assertEqual(cls(c("tau_3", "Bash(code='python solve.py')"), 5), "solve")
        self.assertEqual(cls(c("tau_3", "Terminate(output='r')", idx=5), 5), "finish")
        self.assertIsNone(cls(c("tau_3", "Terminate(output='r')", idx=2), 5))     # answer-check retry
        self.assertIsNone(cls(c("tau_1", "Terminate(output='s1')"), 5))
        self.assertEqual(cls(c("tau_2", "Submit_plan(plan={})"), 5), "plan")
        self.assertEqual(cls(c("tau_2", "LOCAL_DB_SQL(q)"), 5), "plan")
        self.assertEqual(cls(c("tau_1", "LOCAL_DB_SQL(q)"), 5), "other")
        self.assertEqual(cls(c("tau_3", "Summary_context(span='all')"), 5), "other")
        self.assertEqual(cls(c("tau_1", "Add_memory(content='x')", score=0.2), 5), "memory")
        self.assertEqual(cls(c("tau_3", "Retrieve_memory(query='x')", score=0.2), 5), "memory")
        self.assertIsNone(cls(c("tau_1", "Add_memory(content='x')", score=0.0), 5))
        self.assertIsNone(cls(c("tau_1", "Add_memory(content='x')", score=0.2, adv=-0.3), 5))
        for a in ("Update_memory(memory_id='m')", "Delete_memory(memory_id='m')", "None"):
            self.assertIsNone(cls(c("tau_1", a), 5))

    def test_no_cap_still_drops_untrained_steps(self):
        out = self._select(cap=0)
        self.assertTrue(all(c["select_class"] in ("solve", "plan", "memory", "other", "finish") for c in out))
        acts = [c["action"] for c in out]
        self.assertNotIn("Terminate(output='stage_1_complete')", acts)
        # memory steps: only credited ones, only from positive-advantage rollouts (r0, r2)
        mem = [c for c in out if c["select_class"] == "memory"]
        self.assertEqual({c["rollout"] for c in mem}, {0, 2})
        self.assertEqual(len(mem), 4)                       # one Add (0.25) + one Retrieve (0.5) each
        self.assertEqual(sum(a.startswith("Terminate") for a in acts), 4)   # one final Terminate per rollout

    def test_cap_shares_and_balance(self):
        out = self._select()
        self.assertEqual(len(out), 20)
        counts = {}
        for c in out:
            counts[c["select_class"]] = counts.get(c["select_class"], 0) + 1
        self.assertEqual(counts, {"solve": 12, "plan": 4, "memory": 4})
        for cls in ("solve", "plan"):
            per = [sum(1 for c in out if c["select_class"] == cls and c["rollout"] == r) for r in range(4)]
            self.assertEqual(max(per) - min(per), 0)
        self.assertEqual(out, sorted(out, key=lambda c: (c["rollout"], c["stage"], c["step_idx"])))

    def test_solve_order_is_latest_first_and_skips_the_final_terminate(self):
        out = self._select(cap=10)                          # 6 solve -> latest steps of each rollout
        solve = [c for c in out if c["select_class"] == "solve"]
        self.assertEqual(len(solve), 6)
        self.assertFalse(any(c["action"].startswith("Terminate") for c in out))
        self.assertEqual(sum(c["step_idx"] == 6 for c in solve), 4)     # last query of every rollout first
        self.assertTrue(all(c["step_idx"] in (5, 6) for c in solve))

    def test_file_look_bash_filter_keeps_commands_that_do_work(self):
        from run_agemem_training import is_file_look_bash as look
        for a in ('Bash(code="ls -la")', 'Bash(code="cat result.csv")', "Bash(code='head -5 x.csv')",
                  'Bash(code="cd /workspace && ls DB_schema")', 'Bash(code="wc -l result.csv && head -5 result.csv")',
                  'Bash(code="cat a.md | grep -i date")', 'Bash(code="ls missing 2>/dev/null")',
                  'Bash(code="ls x 2>&1")'):
            self.assertTrue(look(a), a)
        for a in ('Bash(code="cd /workspace && python3 solve.py 2>&1")', 'Bash(code="python solve.py")',
                  'Bash(code="cat part.csv > result.csv")', 'Bash(code="cd /workspace && cat a.csv >> result.csv")',
                  'Bash(code="ls && bq query --use_legacy_sql=false < q.sql")',
                  'BIGQUERY_EXEC_SQL(sql_query="select 1")', 'Terminate(output="result.csv")'):
            self.assertFalse(look(a), a)

    def test_final_terminate_only_fills_slots_nothing_else_can(self):
        everything = self._select(cap=0)
        n_finish = sum(c["select_class"] == "finish" for c in everything)
        self.assertEqual(n_finish, 4)
        one_short = self._select(cap=len(everything) - 1)
        self.assertEqual(sum(c["select_class"] == "finish" for c in one_short), n_finish - 1)
        self.assertEqual(sum(c["select_class"] != "finish" for c in one_short), len(everything) - n_finish)

    def test_unused_quota_flows_to_other_classes(self):
        cands = [c for c in self._make() if c["stage"] != "tau_2"]      # no plan steps
        out = self._select(cands)
        counts = {}
        for c in out:
            counts[c["select_class"]] = counts.get(c["select_class"], 0) + 1
        self.assertEqual(len(out), 20)
        self.assertEqual(counts, {"solve": 16, "memory": 4})

    def test_prompts_too_long_for_the_trainer_are_dropped(self):
        cands = self._make()
        for c in cands:
            if c["rollout"] == 0 and c["stage"] == "tau_3":
                c["prompt_chars"] = 90_000
        out = self._select(cands, cap=0, max_prompt_chars=72_000)
        self.assertFalse(any(c["rollout"] == 0 and c["stage"] == "tau_3" for c in out))
        self.assertTrue(any(c["select_class"] == "too_long" for c in cands))
        # no limit by default
        self.assertTrue(any(c["rollout"] == 0 for c in self._select(cands, cap=0) if c["stage"] == "tau_3"))

    def _counts(self, out):
        counts = {}
        for c in out:
            counts[c["select_class"]] = counts.get(c["select_class"], 0) + 1
        return counts

    def test_split_sets_counts_for_stage_1_2_3(self):
        cands = self._make(rollouts=8)                       # 8 credited memory steps available
        out = self._select(cands, cap=32, split=(8, 8, 16))
        self.assertEqual(self._counts(out), {"memory": 8, "plan": 8, "solve": 16})

    def test_split_remainder_goes_to_other_steps(self):
        out = self._select(self._make(rollouts=8), cap=32, split=(4, 8, 12))
        self.assertEqual(self._counts(out), {"memory": 4, "plan": 8, "solve": 12, "other": 8})

    def test_split_class_short_of_steps_passes_its_count_on(self):
        out = self._select(self._make(rollouts=4), cap=32, split=(8, 8, 16))   # only 4 memory steps exist
        counts = self._counts(out)
        self.assertEqual(len(out), 32)
        self.assertEqual(counts["memory"], 4)
        self.assertEqual(counts["solve"], 20)                # the 4 spare go to solve first

    def test_selection_is_deterministic(self):
        key = lambda out: [(c["rollout"], c["stage"], c["step_idx"]) for c in out]
        self.assertEqual(key(self._select(cap=14)), key(self._select(cap=14)))


class TestCheckpointPull(unittest.TestCase):
    """Background pull copies one adapter and only prunes validated step names."""

    def _mgr(self):
        from run_agemem_training import ServerManager
        return ServerManager(ssh_host="1.2.3.4", ssh_port=2222)

    def test_pull_copies_single_adapter_dir(self):
        mgr = self._mgr()
        with tempfile.TemporaryDirectory() as d, \
                patch("run_agemem_training.subprocess.run") as run:
            run.return_value = MagicMock(returncode=0, stderr="", stdout="")
            self.assertTrue(mgr._pull_one("step_3_local096", d, None))
            cmd = run.call_args_list[0][0][0]
            self.assertEqual(cmd[0], "scp")
            self.assertIn("root@1.2.3.4:/workspace/checkpoints/step_3_local096", cmd)
            self.assertNotIn("root@1.2.3.4:/workspace/checkpoints/", cmd)
            self.assertEqual(len(run.call_args_list), 1)   # nothing pruned

    def test_prune_only_after_successful_pull(self):
        mgr = self._mgr()
        with tempfile.TemporaryDirectory() as d, \
                patch("run_agemem_training.subprocess.run") as run:
            run.return_value = MagicMock(returncode=1, stderr="boom", stdout="")
            self.assertFalse(mgr._pull_one("step_3_local096", d, "step_2_local194"))
            self.assertEqual(len(run.call_args_list), 1)   # scp only, no rm

    def test_prune_targets_superseded_step_and_patched_copy(self):
        mgr = self._mgr()
        with tempfile.TemporaryDirectory() as d, \
                patch("run_agemem_training.subprocess.run") as run:
            run.return_value = MagicMock(returncode=0, stderr="", stdout="")
            mgr._pull_one("step_3_local096", d, "step_2_local194")
            rm_cmd = run.call_args_list[1][0][0][-1]
            self.assertEqual(
                rm_cmd,
                "rm -rf /workspace/checkpoints/step_2_local194 /workspace/checkpoints/step_2_local194_vllm",
            )

    def test_prune_refuses_unexpected_names(self):
        mgr = self._mgr()
        for bad in ["latest", "../x", "step_2_a; rm -rf /", "", "step_3_local096"]:
            with tempfile.TemporaryDirectory() as d, \
                    patch("run_agemem_training.subprocess.run") as run:
                run.return_value = MagicMock(returncode=0, stderr="", stdout="")
                mgr._pull_one("step_3_local096", d, bad)
                self.assertEqual(len(run.call_args_list), 1, bad)

    def test_async_pull_rejects_unexpected_names(self):
        mgr = self._mgr()
        with patch.object(mgr, "_pull_one") as p:
            mgr.pull_checkpoint_async("../etc")
            p.assert_not_called()



class TestStaleAdapters(unittest.TestCase):
    """Adapters left in vLLM by an earlier run must not block or leak into a new run."""

    def _mgr(self):
        from run_agemem_training import ServerManager
        return ServerManager(ssh_host="1.2.3.4", ssh_port=2222, served_model_name="qwen-27b")

    def test_load_replaces_adapter_with_same_name(self):
        mgr = self._mgr()
        already = MagicMock(status_code=400, text="The lora adapter 'step_2_x' has already been loaded.")
        ok = MagicMock(status_code=200, text="ok")
        with patch("run_agemem_training.requests.post", side_effect=[already, ok, ok]) as post:
            self.assertTrue(mgr.load_adapter_into_vllm("step_2_x", "/p"))
            urls = [c[0][0] for c in post.call_args_list]
            self.assertTrue(urls[0].endswith("/v1/load_lora_adapter"))
            self.assertTrue(urls[1].endswith("/v1/unload_lora_adapter"))
            self.assertTrue(urls[2].endswith("/v1/load_lora_adapter"))

    def test_other_load_errors_still_fail(self):
        mgr = self._mgr()
        with patch("run_agemem_training.requests.post",
                   return_value=MagicMock(status_code=500, text="boom")) as post:
            self.assertFalse(mgr.load_adapter_into_vllm("step_2_x", "/p"))
            self.assertEqual(len(post.call_args_list), 1)

    def test_startup_clears_only_adapters(self):
        mgr = self._mgr()
        models = {"data": [
            {"id": "qwen-27b", "parent": None},
            {"id": "step_2_local194", "parent": "qwen-27b"},
            {"id": "step_9_bq001", "parent": "qwen-27b"},
        ]}
        with patch("run_agemem_training.requests.get",
                   return_value=MagicMock(json=lambda: models)), \
                patch.object(mgr, "unload_adapter_from_vllm", return_value=True) as un:
            self.assertEqual(mgr.unload_stale_adapters(), 2)
            self.assertEqual([c[0][0] for c in un.call_args_list],
                             ["step_2_local194", "step_9_bq001"])



class TestStage3StepPenalty(unittest.TestCase):
    """The round penalty applies to Stage 3 length only, above 15 steps."""

    @staticmethod
    def _traj(s1, s2, s3):
        step = {"observation": "o", "response": "r", "action": "LOCAL_DB_SQL(q)"}
        return {"question": "q", "final_done": True,
                "tau_1": {"trajectory": [dict(step) for _ in range(s1)], "memory_store": []},
                "tau_2": {"trajectory": [dict(step) for _ in range(s2)]},
                "tau_3": {"trajectory": [dict(step) for _ in range(s3)]}}

    def _penalty(self, s1, s2, s3):
        rc = CompositeRewardCalculator()
        _, bd = rc.calculate_reward(self._traj(s1, s2, s3), {"exec_acc": 1.0, "success": True})
        return bd["p_penalty"], bd

    def test_long_stage1_and_stage2_are_not_penalised(self):
        p, bd = self._penalty(30, 30, 10)
        self.assertEqual(p, 0.0)
        self.assertEqual(bd["N_rounds"], 70)
        self.assertEqual(bd["N_stage3"], 10)

    def test_stage3_at_threshold_is_not_penalised(self):
        self.assertEqual(self._penalty(5, 5, 20)[0], 0.0)

    def test_stage3_over_threshold_is_penalised(self):
        self.assertEqual(self._penalty(5, 5, 21)[0], CompositeRewardCalculator().P_rounds)

    def test_short_rollout_no_longer_beats_long_exploration(self):
        # 28 total steps vs 60 total steps, same Stage 3 length: same penalty (none)
        self.assertEqual(self._penalty(13, 13, 2)[0], self._penalty(30, 28, 2)[0])



class TestMemoryReward(unittest.TestCase):
    """R_memory scores only what the rollout added / maintained, against the gold SQL."""

    GOLD = ("SELECT c.collision_date, STRFTIME('%Y', c.collision_date) AS yr "
            "FROM collisions c WHERE c.pcf_violation_category IS NOT NULL")

    @staticmethod
    def _mem(mid, content):
        return {"memory_id": mid, "content": content, "metadata": {}, "timestamp": 0}

    def _traj(self, initial, final, steps=None, gold=GOLD):
        return {
            "question": "Which year had the most collisions by violation category?",
            "final_done": True,
            "gold_sql": gold,
            "initial_memory_store": initial,
            "tau_1": {"trajectory": steps or [{"observation": "o", "response": "r", "action": "LOCAL_DB_SQL(q)"}],
                      "memory_store": final},
            "tau_2": {"trajectory": []},
            "tau_3": {"trajectory": []},
        }

    def _calc(self, judge_reply="0.8"):
        """Calculator with the judge-weighted memory reward (0.5 / 0.25 / 0.25)."""
        self.calls = []
        def judge(prompt):
            self.calls.append(prompt)
            return judge_reply
        return CompositeRewardCalculator(judge_fn=judge, w_storage=0.5, w_maintenance=0.25,
                                         w_relevance=0.25)

    def test_memory_reward_defaults_to_relevance_only(self):
        rc = CompositeRewardCalculator()
        self.assertEqual((rc.w_storage, rc.w_maintenance, rc.w_relevance), (0.0, 0.0, 1.0))

    def test_default_weights_never_call_the_judge(self):
        calls = []
        rc = CompositeRewardCalculator(judge_fn=lambda p: calls.append(p) or "0.9")
        rc.compute_memory_reward(self._traj([], [self._mem("m1", "STRFTIME for year")]))
        self.assertEqual(calls, [])
        self.assertFalse(rc.last_memory_breakdown["storage_judged"])

    def test_only_added_memories_are_scored(self):
        from spider_agent.training import memory_reward as mr
        inherited = [self._mem("mem_old", "collisions table has collision_date")]
        added = self._mem("mem_new", "Use STRFTIME('%Y', collision_date) to get the year")
        t = self._traj(inherited, inherited + [added])
        self.assertEqual([m["memory_id"] for m in mr.new_memories(t)], ["mem_new"])
        rc = self._calc()
        rc.compute_memory_reward(t)
        self.assertIn("STRFTIME", self.calls[0].split("Predicted Supporting Facts:")[1])
        self.assertNotIn("collisions table has", self.calls[0].split("Predicted Supporting Facts:")[1])

    def test_inherited_store_alone_earns_nothing(self):
        inherited = [self._mem("mem_old", "collisions table: collision_date, pcf_violation_category")]
        rc = self._calc()
        r = rc.compute_memory_reward(self._traj(inherited, inherited))
        self.assertEqual(r, 0.0)
        self.assertEqual(self.calls, [])            # nothing to judge, no API call
        self.assertEqual(rc.last_memory_breakdown["new_memories"], 0)

    def test_adding_a_useful_memory_beats_adding_nothing(self):
        inherited = [self._mem("mem_old", "x")]
        rc = self._calc("0.8")
        nothing = rc.compute_memory_reward(self._traj(inherited, inherited))
        added = rc.compute_memory_reward(self._traj(
            inherited, inherited + [self._mem("m2", "collisions.pcf_violation_category; STRFTIME on collision_date")]))
        self.assertGreater(added, nothing)

    def test_storage_uses_judge_score_and_prompt_template(self):
        rc = self._calc("0.85")
        rc.compute_memory_reward(self._traj([], [self._mem("m1", "STRFTIME for year")]))
        bd = rc.last_memory_breakdown
        self.assertEqual(bd["r_storage"], 0.85)
        self.assertTrue(bd["storage_judged"])
        prompt = self.calls[0]
        for needle in ["You are an expert judge evaluating the quality of supporting facts",
                       "Question: Which year", "Answer: SELECT", "Expected Supporting Facts:",
                       "`collisions`", "Predicted Supporting Facts:", "- STRFTIME for year",
                       'Respond with only a number between 0.0 and 1.0 (e.g., "0.85").']:
            self.assertIn(needle, prompt)

    def test_relevance_is_gold_schema_overlap(self):
        from spider_agent.training import memory_reward as mr
        terms = mr.extract_gold_terms(self.GOLD)
        self.assertEqual(terms["tables"], ["collisions"])
        self.assertEqual(terms["functions"], ["STRFTIME"])
        self.assertEqual(terms["columns"], ["collision_date", "pcf_violation_category"])
        score, info = mr.gold_schema_overlap([self._mem("m", "collisions has collision_date")], self.GOLD)
        self.assertAlmostEqual(score, 2 / 4)
        # whole-identifier match only
        score2, _ = mr.gold_schema_overlap([self._mem("m", "collision_dates and mycollisions")], self.GOLD)
        self.assertEqual(score2, 0.0)

    def test_no_gold_sql_is_neutral_and_makes_no_api_call(self):
        rc = self._calc()
        with_mem = self._traj([], [self._mem("m1", "anything")], gold=None)
        without = self._traj([], [], gold=None)
        self.assertEqual(rc.compute_memory_reward(with_mem), rc.compute_memory_reward(without))
        self.assertEqual(self.calls, [])
        self.assertFalse(rc.last_memory_breakdown["has_gold_sql"])

    def test_judge_failure_falls_back_to_neutral(self):
        rc = CompositeRewardCalculator(judge_fn=lambda p: None)
        rc.compute_memory_reward(self._traj([], [self._mem("m1", "unique text for failure case")]))
        self.assertEqual(rc.last_memory_breakdown["r_storage"], 0.5)
        self.assertFalse(rc.last_memory_breakdown["storage_judged"])

    def test_parse_judge_score(self):
        from spider_agent.training.memory_reward import parse_judge_score
        self.assertEqual(parse_judge_score("0.85"), 0.85)
        self.assertEqual(parse_judge_score('Score: "0.4"'), 0.4)
        self.assertEqual(parse_judge_score("1.0"), 1.0)
        self.assertEqual(parse_judge_score("1"), 1.0)
        self.assertIsNone(parse_judge_score("no idea"))

    # -- maintenance (effective calls only) --

    def _steps(self, action, result):
        return [{"observation": "start", "response": "r", "action": action},
                {"observation": result, "response": "r", "action": "Terminate(output='x')"}]

    def test_update_that_changes_content_counts(self):
        from spider_agent.training.memory_reward import effective_maintenance
        init = [self._mem("mem_a", "Year is stored as text")]
        steps = self._steps('Update_memory(memory_id="mem_a", content="Use STRFTIME to extract the year from collision_date")',
                            "Memory Updated: {'status': 'success', 'memory_id': 'mem_a'}")
        score, stats = effective_maintenance(self._traj(init, init, steps))
        self.assertEqual(score, 1.0)
        self.assertEqual(stats["effective_updates"], 1)

    def test_noop_update_and_failed_update_do_not_count(self):
        from spider_agent.training.memory_reward import effective_maintenance
        init = [self._mem("mem_a", "Year is stored as text")]
        same = self._steps('Update_memory(memory_id="mem_a", content="Year is stored as text")',
                           "Memory Updated: {'status': 'success', 'memory_id': 'mem_a'}")
        self.assertEqual(effective_maintenance(self._traj(init, init, same))[0], 0.0)
        missing = self._steps('Update_memory(memory_id="mem_zzz", content="brand new content here")',
                              "Memory Updated: {'status': 'error', 'memory_id': 'mem_zzz'}")
        self.assertEqual(effective_maintenance(self._traj(init, init, missing))[0], 0.0)

    def test_delete_counts_only_for_near_duplicates(self):
        from spider_agent.training.memory_reward import effective_maintenance
        dup = [self._mem("mem_a", "Join Movie and Person through M_Cast on MID and PID"),
               self._mem("mem_b", "Join Movie and Person through M_Cast on MID and PID columns")]
        ok = "Memory Deleted: {'status': 'success', 'memory_id': 'mem_b'}"
        steps = self._steps('Delete_memory(memory_id="mem_b")', ok)
        self.assertEqual(effective_maintenance(self._traj(dup, dup[:1], steps))[0], 1.0)

        distinct = [self._mem("mem_a", "Join Movie and Person through M_Cast"),
                    self._mem("mem_b", "Revenue is stored in cents; divide by 100")]
        steps = self._steps('Delete_memory(memory_id="mem_b")', ok)
        self.assertEqual(effective_maintenance(self._traj(distinct, distinct[:1], steps))[0], 0.0)

    def test_breakdown_is_exposed_for_the_results_file(self):
        rc = self._calc("0.6")
        _, bd = rc.calculate_reward(self._traj([], [self._mem("m1", "collisions STRFTIME")]),
                                    {"exec_acc": 1.0, "success": True})
        for key in ["r_storage", "r_maintenance", "r_relevance", "new_memories", "has_gold_sql"]:
            self.assertIn(key, bd["memory"])



class TestVllmContextOverflow(unittest.TestCase):
    """Over-length vLLM requests shrink max_tokens and retry at once."""

    OVERFLOW = ('{"error":{"message":"This model\'s maximum context length is 32768 tokens. However, you '
                'requested 16384 output tokens and your prompt contains at least 16385 input tokens",'
                '"type":"BadRequestError","param":null,"code":400}}')

    def _resp(self, status, text=None, content="Action: Terminate(output='x')"):
        r = MagicMock(status_code=status)
        r.text = text or ""
        if status == 200:
            r.json.return_value = {"choices": [{"message": {"content": content},
                                                "logprobs": {"content": [{"logprob": -0.5}]}}]}
            r.raise_for_status.return_value = None
        else:
            err = Exception("400 Client Error")
            err.response = r
            r.json.return_value = json.loads(text)
            r.raise_for_status.side_effect = err
        return r

    def _call(self, responses):
        from spider_agent.agent import models
        payload = {"model": "vllm/qwen-27b", "max_tokens": 16384, "temperature": 0.7, "top_p": 0.9,
                   "messages": [{"role": "user", "content": "hello"}]}
        # the request body is mutated between retries, so record max_tokens per call
        budgets, queue = [], list(responses)

        def fake_post(url, json=None, **kw):
            budgets.append(json["max_tokens"])
            return queue.pop(0)

        with patch.dict(os.environ, {"VLLM_API_BASE": "http://x", "VLLM_MAX_MODEL_LEN": "32768"}), \
                patch.object(models.requests, "post", side_effect=fake_post), \
                patch.object(models.time, "sleep") as sleep:
            out = models.call_llm(payload)
        return out, budgets, sleep

    def test_halves_budget_and_succeeds_without_sleeping(self):
        out, budgets, sleep = self._call([self._resp(400, self.OVERFLOW), self._resp(400, self.OVERFLOW),
                                          self._resp(200)])
        self.assertTrue(out[0])
        self.assertEqual(out[2], -0.5)
        self.assertEqual(budgets, [16384, 8192, 4096])
        sleep.assert_not_called()

    def test_reports_context_exceeded_when_prompt_alone_is_too_long(self):
        out, budgets, _ = self._call([self._resp(400, self.OVERFLOW)] * 6)
        self.assertEqual(out[:2], (False, "context_length_exceeded"))
        self.assertEqual(budgets, [16384, 8192, 4096, 2048, 1024])



class TestMemoryOverflowPenalty(unittest.TestCase):
    """The -0.5 overflow penalty depends only on text stored to long-term memory."""

    @staticmethod
    def _traj(obs_chars, new_memory_chars, inherited_chars=0):
        inherited = [{"memory_id": "old", "content": "y" * inherited_chars}] if inherited_chars else []
        added = [{"memory_id": "new", "content": "x" * new_memory_chars}] if new_memory_chars else []
        step = {"observation": "o" * obs_chars, "response": "r", "action": "LOCAL_DB_SQL(q)"}
        return {"question": "q", "final_done": True, "gold_sql": None,
                "initial_memory_store": inherited,
                "tau_1": {"trajectory": [step], "memory_store": inherited + added},
                "tau_2": {"trajectory": []}, "tau_3": {"trajectory": [dict(step)]}}

    def _bd(self, **kw):
        return CompositeRewardCalculator().calculate_reward(self._traj(**kw), {"exec_acc": 1.0, "success": True})[1]

    def test_long_transcript_is_not_penalised(self):
        bd = self._bd(obs_chars=400_000, new_memory_chars=400)     # ~100k tokens read
        self.assertEqual(bd["p_penalty"], 0.0)
        self.assertGreater(bd["T_used"], 16000)

    def test_oversized_memory_writes_are_penalised(self):
        bd = self._bd(obs_chars=100, new_memory_chars=8_004)       # 2,001 tokens stored
        self.assertEqual(bd["p_penalty"], CompositeRewardCalculator().P_overflow)
        self.assertEqual(bd["T_memory"], 2001)

    def test_at_threshold_is_not_penalised(self):
        self.assertEqual(self._bd(obs_chars=100, new_memory_chars=8_000)["p_penalty"], 0.0)

    def test_inherited_memories_do_not_count(self):
        bd = self._bd(obs_chars=100, new_memory_chars=400, inherited_chars=50_000)
        self.assertEqual(bd["p_penalty"], 0.0)
        self.assertEqual(bd["T_memory"], 100)



class TestLocalAdapterRetention(unittest.TestCase):
    """Laptop keeps every 10th adapter plus the newest; earlier runs are untouched."""

    def _run(self, names, keep_every=10, preexisting=()):
        from run_agemem_training import ServerManager
        mgr = ServerManager(ssh_host="1.2.3.4", ssh_port=2222, keep_local_every=keep_every)
        d = tempfile.mkdtemp()
        dest = os.path.join(d, "checkpoints")
        os.makedirs(dest)
        for n in preexisting:
            os.makedirs(os.path.join(dest, n))

        def fake_scp(cmd, **kw):
            if cmd[0] == "scp":
                os.makedirs(os.path.join(cmd[-1], os.path.basename(cmd[-2])), exist_ok=True)
            return MagicMock(returncode=0, stderr="", stdout="")

        with patch("run_agemem_training.subprocess.run", side_effect=fake_scp):
            for n in names:
                self.assertTrue(mgr._pull_one(n, d, None))
        return sorted(os.listdir(dest))

    def test_keeps_multiples_of_ten_and_newest(self):
        names = [f"step_{i}_t{i}" for i in range(1, 24)]
        self.assertEqual(self._run(names), ["step_10_t10", "step_20_t20", "step_23_t23"])

    def test_adapters_from_earlier_runs_are_never_deleted(self):
        kept = self._run(["step_1_a", "step_2_b", "step_3_c"],
                         preexisting=["step_11_bq310", "step_9_local070", "auto_latest"])
        self.assertEqual(kept, ["auto_latest", "step_11_bq310", "step_3_c", "step_9_local070"])

    def test_zero_keeps_everything(self):
        self.assertEqual(len(self._run([f"step_{i}_t" for i in range(1, 6)], keep_every=0)), 5)

    def test_failed_pull_prunes_nothing(self):
        from run_agemem_training import ServerManager
        mgr = ServerManager(ssh_host="1.2.3.4", ssh_port=2222)
        d = tempfile.mkdtemp()
        dest = os.path.join(d, "checkpoints")
        os.makedirs(os.path.join(dest, "step_1_a"))
        mgr._pulled_this_run = ["step_1_a"]
        with patch("run_agemem_training.subprocess.run",
                   return_value=MagicMock(returncode=1, stderr="boom", stdout="")):
            self.assertFalse(mgr._pull_one("step_2_b", d, None))
        self.assertEqual(os.listdir(dest), ["step_1_a"])


class TestTrainerTruncation(unittest.TestCase):
    """The trainer's context shortening must always leave a user turn."""

    @staticmethod
    def _load():
        import ast
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "local_server.py"), encoding="utf-8").read()
        tree = ast.parse(src)
        wanted = [n for n in tree.body
                  if (isinstance(n, ast.FunctionDef) and n.name == "_truncate_messages")
                  or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_TRUNCATION_MARK")]
        ns = {"List": list, "Dict": dict}
        exec(compile(ast.Module(body=wanted, type_ignores=[]), "local_server_excerpt", "exec"), ns)
        return ns["_truncate_messages"]

    def test_last_turn_survives_when_everything_is_too_long(self):
        trunc = self._load()
        msgs = [{"role": "system", "content": "s" * 3000},
                {"role": "user", "content": "old " * 20000},
                {"role": "assistant", "content": "a" * 3000},
                {"role": "user", "content": "HEAD" + "x" * 300000 + "TAIL"}]
        out = trunc(msgs, "response", 16384)
        self.assertEqual([m["role"] for m in out], ["system", "user"])
        self.assertTrue(out[-1]["content"].startswith("HEAD"))
        self.assertTrue(out[-1]["content"].endswith("TAIL"))
        self.assertIn("shortened for training", out[-1]["content"])
        self.assertLess(sum(len(m["content"]) for m in out) // 3, 16384)
        self.assertEqual(len(msgs[-1]["content"]), 300008)        # input not mutated

    def test_short_context_is_unchanged(self):
        trunc = self._load()
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "a"}, {"role": "user", "content": "obs"}]
        self.assertEqual(trunc(msgs, "r", 16384), msgs)

    def test_oldest_turns_go_first(self):
        trunc = self._load()
        msgs = [{"role": "system", "content": "sys"}] + \
               [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}:" + "y" * 9000} for i in range(9)]
        out = trunc(msgs, "r", 8000)
        self.assertEqual(out[0]["content"], "sys")
        self.assertTrue(out[-1]["content"].startswith("8:"))
        self.assertLess(len(out), len(msgs))



class TestCorrectnessDominatesReward(unittest.TestCase):
    """A correct rollout must always score above an incorrect one."""

    def test_defaults_satisfy_the_guarantee(self):
        rc = CompositeRewardCalculator()
        self.assertEqual((rc.w_task, rc.w_context, rc.w_memory), (0.6, 0.0, 0.2))
        self.assertEqual((rc.P_rounds, rc.P_overflow), (-0.3, -0.2))
        gap = 2 * rc.w_task                      # R_task is +1 or -1
        everything_else = (rc.w_context + rc.w_memory + abs(rc.P_rounds) + abs(rc.P_overflow)
                           + abs(rc.P_truncation))
        self.assertGreater(gap, everything_else)

    def test_worst_correct_beats_best_incorrect(self):
        rc = CompositeRewardCalculator()
        worst_correct = rc.compute_total_reward(1.0, 0.0, 0.0, rc.P_rounds + rc.P_overflow)
        best_incorrect = rc.compute_total_reward(-1.0, 1.0, 1.0, 0.0)
        self.assertGreater(worst_correct, best_incorrect)

    def test_ga032_case_now_ranks_the_correct_rollout_first(self):
        rc = CompositeRewardCalculator()
        correct_slow = rc.compute_total_reward(1.0, 0.60, 0.38, rc.P_rounds)
        wrong = [rc.compute_total_reward(-1.0, 0.67, 0.62, 0.0),
                 rc.compute_total_reward(-1.0, 0.61, 0.38, 0.0),
                 rc.compute_total_reward(-1.0, 0.63, 0.38, rc.P_rounds)]
        self.assertGreater(correct_slow, max(wrong))

    def test_slow_correct_still_scores_below_quick_correct(self):
        rc = CompositeRewardCalculator()
        self.assertLess(rc.compute_total_reward(1.0, 0.6, 0.4, rc.P_rounds),
                        rc.compute_total_reward(1.0, 0.6, 0.4, 0.0))



class TestCdCommandOutput(unittest.TestCase):
    """'cd DIR && cmd' must return cmd's output instead of a canned message."""

    def _ctl(self, output=b"col_a,col_b\n1,2"):
        from spider_agent.controllers.python import PythonController
        container = MagicMock()
        container.exec_run.return_value = (0, output)
        ctl = PythonController.__new__(PythonController)
        ctl.container = container
        ctl.work_dir = "/workspace"
        ctl.update_working_directory = lambda cur, target: target if target.startswith("/") else cur.rstrip("/") + "/" + target
        return ctl, container

    def test_cd_and_command_returns_output(self):
        ctl, container = self._ctl()
        out = ctl.execute_command("cd /workspace/sub && python3 query.py")
        self.assertEqual(out, "col_a,col_b\n1,2")
        self.assertEqual(ctl.work_dir, "/workspace/sub")
        self.assertEqual(container.exec_run.call_args[0][0], ["timeout", "-k", "10", "200", "bash", "-c", "cd /workspace/sub && python3 query.py"])

    def test_cd_semicolon_command_returns_output(self):
        ctl, _ = self._ctl(b"hello")
        self.assertEqual(ctl.execute_command("cd data; cat x.txt"), "hello")
        self.assertEqual(ctl.work_dir, "/workspace/data")

    def test_plain_cd_keeps_directory_message(self):
        ctl, _ = self._ctl(b"")
        out = ctl.execute_command("cd /tmp")
        self.assertIn("change directory to /tmp", out)
        self.assertEqual(ctl.work_dir, "/tmp")

    def test_non_cd_command_unchanged(self):
        ctl, _ = self._ctl(b"ok")
        self.assertEqual(ctl.execute_command("ls -la"), "ok")


class TestAnswerOnlyFromStage3(unittest.TestCase):
    """A result.csv written before Stage 3 is removed so Stage 3 must produce it."""

    def _pipeline(self, exists):
        from spider_agent.training.pipeline import AgeMemPipeline
        pl = AgeMemPipeline.__new__(AgeMemPipeline)
        env = MagicMock()
        env.work_dir = "/workspace"
        env.controller.execute_command.return_value = "removed" if exists else "none"
        pl.env = env
        return pl, env

    def test_early_result_is_removed(self):
        pl, env = self._pipeline(exists=True)
        self.assertTrue(pl._discard_early_result("Stage 2"))
        cmd = env.controller.execute_command.call_args[0][0]
        self.assertIn("rm -f /workspace/result.csv", cmd)
        self.assertFalse(cmd.strip().startswith("cd "))

    def test_no_file_reports_false(self):
        pl, _ = self._pipeline(exists=False)
        self.assertFalse(pl._discard_early_result("Stage 2"))

    def test_without_env_does_nothing(self):
        from spider_agent.training.pipeline import AgeMemPipeline
        pl = AgeMemPipeline.__new__(AgeMemPipeline)
        pl.env = None
        self.assertFalse(pl._discard_early_result("Stage 1"))

    def test_pipeline_discards_after_stage_1_and_2_but_not_3(self):
        from spider_agent.training.pipeline import AgeMemPipeline
        pl = AgeMemPipeline.__new__(AgeMemPipeline)
        order = []
        pl.env = MagicMock()
        pl.agent = MagicMock()
        pl.agent.memory_store.memories = {}
        pl.distractor_gen = MagicMock()
        pl.use_stage2 = True
        pl.run_stage_1 = lambda *a, **k: order.append("s1") or {}
        pl.run_stage_2 = lambda *a, **k: order.append("s2") or {}
        pl.run_stage_3 = lambda *a, **k: order.append("s3") or ({}, True, "result.csv")
        pl._discard_early_result = lambda stage: order.append("discard " + stage) or False
        out = pl.run_unified_pipeline({"instance_id": "t", "question": "q"})
        self.assertEqual(order, ["s1", "discard Stage 1", "s2", "discard Stage 2", "s3"])
        self.assertEqual(out["early_result_discarded"], {"stage_1": False, "stage_2": False})

    def test_pipeline_without_stage_2_discards_only_after_stage_1(self):
        from spider_agent.training.pipeline import AgeMemPipeline
        pl = AgeMemPipeline.__new__(AgeMemPipeline)
        order = []
        pl.env = MagicMock()
        pl.agent = MagicMock()
        pl.agent.memory_store.memories = {}
        pl.distractor_gen = MagicMock()
        pl.use_stage2 = False
        pl.run_stage_1 = lambda *a, **k: order.append("s1") or {}
        pl.run_stage_2 = lambda *a, **k: order.append("s2") or {}
        pl.run_stage_3 = lambda *a, **k: order.append("s3") or ({}, True, "result.csv")
        pl._discard_early_result = lambda stage: order.append("discard " + stage) or False
        out = pl.run_unified_pipeline({"instance_id": "t", "question": "q"})
        self.assertEqual(order, ["s1", "discard Stage 1", "s3"])
        self.assertEqual(out["tau_2"], {"trajectory": []})
        self.assertEqual(out["early_result_discarded"], {"stage_1": False, "stage_2": False})

    def test_stage2_prompt_tells_the_agent(self):
        src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "spider_agent", "training", "pipeline.py"), encoding="utf-8").read()
        self.assertIn("Do NOT write the final answer file (result.csv) in this stage", src)


class TestTemperatureFlag(unittest.TestCase):
    def test_default_is_0_9_and_reaches_the_agent(self):
        import inspect
        import run_agemem_training as rat
        self.assertEqual(inspect.signature(rat._run_single_rollout).parameters["temperature"].default, 0.9)
        self.assertEqual(inspect.signature(rat.run_grpo_training_loop).parameters["temperature"].default, 0.9)
        src = inspect.getsource(rat._run_single_rollout)
        self.assertIn("temperature=temperature", src)



class TestOversizedObservationDoesNotLoop(unittest.TestCase):
    """When the observation alone overflows the context, shorten it instead of retrying forever."""

    def _agent(self, history):
        from spider_agent.agent import agents
        a = agents.PromptAgent.__new__(agents.PromptAgent)
        a.history_messages = history
        a.model, a.max_tokens, a.top_p, a.temperature = "vllm/x", 16384, 0.9, 0.9
        a.observations, a.actions, a.thoughts, a.responses = [], [], [], []
        a.logprobs, a.training_steps = [], []
        a.parse_action = lambda text: MagicMock(name="action")
        a._add_message = lambda *args, **kw: None
        return agents, a

    def test_huge_observation_is_shortened_until_it_fits(self):
        sys_only = [{"role": "system", "content": [{"type": "text", "text": "sys"}]}]
        agents, a = self._agent(sys_only)
        seen = []

        def fake_llm(payload):
            obs_len = len(payload["messages"][-1]["content"][0]["text"])
            seen.append(obs_len)
            if obs_len > 20_000:
                return False, "context_length_exceeded", None
            return True, "Thought: ok\nAction: Terminate(output='x')", -1.0

        with patch.object(agents, "call_llm", side_effect=fake_llm):
            response, action = a.predict("HEAD" + "x" * 100_000 + "TAIL")
        self.assertIn("Terminate", response)
        self.assertGreater(len(seen), 1)
        self.assertLess(seen[-1], 20_000)
        self.assertTrue(all(b < a_ for a_, b in zip(seen, seen[1:])))   # strictly shrinking
        saved = a.training_steps[-1]["messages"][-1]["content"]
        self.assertIn("HEAD", saved)
        self.assertIn("TAIL", saved)
        self.assertIn("shortened", saved)

    def test_history_is_trimmed_before_the_observation(self):
        history = [{"role": "system", "content": [{"type": "text", "text": "sys"}]}] + \
                  [{"role": "user", "content": [{"type": "text", "text": f"turn {i}"}]} for i in range(6)]
        agents, a = self._agent(history)
        calls = {"n": 0}

        def fake_llm(payload):
            calls["n"] += 1
            if calls["n"] == 1:
                return False, "context_length_exceeded", None
            return True, "Action: Terminate(output='x')", None

        with patch.object(agents, "call_llm", side_effect=fake_llm):
            a.predict("short observation")
        self.assertEqual(len(a.history_messages), 5)   # dropped two old turns, kept obs whole
        self.assertIn("short observation", a.training_steps[-1]["messages"][-1]["content"])

    def test_gives_up_instead_of_looping_forever(self):
        sys_only = [{"role": "system", "content": [{"type": "text", "text": "sys"}]}]
        agents, a = self._agent(sys_only)
        with patch.object(agents, "call_llm", return_value=(False, "unknown_error", None)):
            with self.assertRaises(Exception) as ctx:
                a.predict("obs")
        self.assertIn("giving up", str(ctx.exception))

    def test_tiny_observation_that_still_does_not_fit_raises(self):
        sys_only = [{"role": "system", "content": [{"type": "text", "text": "sys"}]}]
        agents, a = self._agent(sys_only)
        with patch.object(agents, "call_llm", return_value=(False, "context_length_exceeded", None)):
            with self.assertRaises(Exception) as ctx:
                a.predict("x" * 50_000)
        self.assertIn("giving up", str(ctx.exception))



class TestStage3ResultReminder(unittest.TestCase):
    """First Terminate without result.csv gets one reminder; the second one ends the rollout."""

    WRITE = "write-result"

    def _agent(self, script, require=True, max_steps=30):
        from spider_agent.agent import agents
        from spider_agent.agent.action import Terminate
        a = agents.PromptAgent.__new__(agents.PromptAgent)
        a.max_steps = max_steps
        a.observations, a.actions, a.thoughts, a.responses, a.logprobs, a.training_steps = [], [], [], [], [], []
        a.require_result_file = require
        a.result_reminder_step = None
        mnt = tempfile.mkdtemp()
        env = MagicMock()
        env.mnt_dir = mnt
        seen_obs = []

        def step(action):
            if isinstance(action, Terminate):
                return "Terminate", True
            if action == self.WRITE:
                open(os.path.join(mnt, "result.csv"), "w").write("a\n1\n")
            return "ok", False

        env.step.side_effect = step
        a.env = env
        queue = list(script)

        def predict(obs):
            seen_obs.append(obs)
            a.observations.append(obs)
            item = queue.pop(0)
            act = Terminate(output="result.csv") if item == "T" else (self.WRITE if item == "W" else f"other-{len(seen_obs)}")
            return "response", act

        a.predict = predict
        return a, env, mnt, seen_obs

    def test_terminate_with_file_is_accepted_immediately(self):
        a, env, mnt, seen = self._agent(["W", "T"])
        done, result = a.run()
        self.assertTrue(done)
        self.assertIsNone(a.result_reminder_step)
        self.assertEqual(len(seen), 2)

    def test_first_terminate_without_file_gets_one_reminder(self):
        from spider_agent.agent.agents import RESULT_REMINDER
        a, env, mnt, seen = self._agent(["x", "T", "W", "T"])
        done, result = a.run()
        self.assertTrue(done)
        self.assertEqual(a.result_reminder_step, 2)
        self.assertEqual(seen[2], RESULT_REMINDER)
        self.assertTrue(os.path.exists(os.path.join(mnt, "result.csv")))
        self.assertEqual(RESULT_REMINDER,
                         "result.csv was not found in workspace folder, write your answer before terminating")

    def test_second_terminate_without_file_ends_the_rollout(self):
        a, env, mnt, seen = self._agent(["T", "T"])
        done, result = a.run()
        self.assertTrue(done)                         # ended, will be scored wrong (no file)
        self.assertEqual(len(seen), 2)
        self.assertFalse(os.path.exists(os.path.join(mnt, "result.csv")))
        self.assertEqual(a.result_reminder_step, 1)

    def test_reminder_on_last_budget_step_grants_two_more_steps(self):
        a, env, mnt, seen = self._agent(["x", "x", "T", "W", "T"], max_steps=3)
        done, _ = a.run()
        self.assertTrue(done)
        self.assertEqual(len(seen), 5)
        self.assertTrue(os.path.exists(os.path.join(mnt, "result.csv")))

    def test_extra_steps_are_capped_at_two(self):
        a, env, mnt, seen = self._agent(["x", "x", "T", "x", "x", "x", "x"], max_steps=3)
        done, _ = a.run()
        self.assertFalse(done)
        self.assertEqual(len(seen), 5)               # 3 budget steps + 2 extra

    def test_budget_running_out_without_file_warns_then_grants_two_steps(self):
        a, env, mnt, seen = self._agent(["x"] * 6 + ["W", "T"], max_steps=6)
        done, _ = a.run()
        self.assertTrue(done)
        self.assertEqual(len(seen), 8)                               # 6 budget steps + 2 extra
        self.assertIn("3 steps are left", seen[3])                   # before the 4th of 6 steps
        self.assertEqual(sum("steps are left" in str(o) for o in seen), 1)
        self.assertIn("steps of this stage are used up", seen[6])
        self.assertEqual(a.result_reminder_step, 6)                  # extra steps are not penalised
        self.assertTrue(os.path.exists(os.path.join(mnt, "result.csv")))

    def test_budget_reminder_extra_steps_are_capped(self):
        a, env, mnt, seen = self._agent(["x"] * 12, max_steps=6)
        done, _ = a.run()
        self.assertFalse(done)
        self.assertEqual(len(seen), 8)

    def test_no_warning_or_extra_steps_when_the_file_exists(self):
        a, env, mnt, seen = self._agent(["W"] + ["x"] * 9, max_steps=6)
        done, _ = a.run()
        self.assertFalse(done)
        self.assertEqual(len(seen), 6)
        self.assertFalse(any("result.csv" in str(o) for o in seen))
        self.assertIsNone(a.result_reminder_step)

    def test_no_budget_reminder_outside_stage_3(self):
        a, env, mnt, seen = self._agent(["x"] * 9, require=False, max_steps=6)
        done, _ = a.run()
        self.assertEqual(len(seen), 6)
        self.assertFalse(any("result.csv" in str(o) for o in seen))

    def test_reminder_only_in_stage_3(self):
        a, env, mnt, seen = self._agent(["T"], require=False)
        done, _ = a.run()
        self.assertTrue(done)
        self.assertIsNone(a.result_reminder_step)

    def test_steps_after_reminder_do_not_count_towards_penalty(self):
        rc = CompositeRewardCalculator()
        step = {"observation": "o", "response": "r", "action": "LOCAL_DB_SQL(q)"}
        def traj(n3, reminder):
            return {"question": "q", "final_done": True, "gold_sql": None,
                    "tau_1": {"trajectory": [dict(step)], "memory_store": []},
                    "tau_2": {"trajectory": []},
                    "tau_3": {"trajectory": [dict(step) for _ in range(n3)], "result_reminder_step": reminder}}
        ok = {"exec_acc": 1.0, "success": True}
        _, with_reminder = rc.calculate_reward(traj(22, 20), ok)    # 20 steps + 2 after the reminder
        self.assertEqual(with_reminder["N_stage3"], 20)
        self.assertEqual(with_reminder["p_penalty"], 0.0)
        self.assertTrue(with_reminder["result_reminder_fired"])
        _, without = rc.calculate_reward(traj(22, None), ok)
        self.assertEqual(without["N_stage3"], 22)
        self.assertEqual(without["p_penalty"], rc.P_rounds)




class TestAllRolloutsFailed(unittest.TestCase):
    def test_all_wrong_is_skipped(self):
        from run_agemem_training import all_rollouts_failed
        self.assertTrue(all_rollouts_failed([{"exec_acc": 0.0}] * 8))
        self.assertTrue(all_rollouts_failed([{"exec_acc": 0.0, "error": "no result.csv"}, None]))

    def test_one_correct_trains(self):
        from run_agemem_training import all_rollouts_failed
        self.assertFalse(all_rollouts_failed([{"exec_acc": 0.0}] * 7 + [{"exec_acc": 1.0}]))
        self.assertFalse(all_rollouts_failed([{"exec_acc": 1}] * 8))

    def test_no_results_is_not_a_failure(self):
        from run_agemem_training import all_rollouts_failed
        self.assertFalse(all_rollouts_failed([]))
        self.assertFalse(all_rollouts_failed([None, None]))


class TestDrGRPOAdvantages(unittest.TestCase):
    def _groups(self, accs):
        traj = {"tau_1": {"trajectory": []}, "tau_2": {"trajectory": []},
                "tau_3": {"trajectory": [{"action": "Terminate(output='result.csv')"}]}}
        return [copy.deepcopy(traj) for _ in accs], [{"exec_acc": a} for a in accs]

    def test_default_is_mean_centred_only(self):
        grpo = StepwiseGRPO()
        self.assertEqual(grpo.adv_norm, "none")
        trajs, evals = self._groups([1.0, 0.0, 0.0, 1.0])
        processed, skipped = grpo.compute_group_advantages(trajs, evals)
        self.assertFalse(skipped)
        rewards = [r for r, _, _ in processed]
        mu = sum(rewards) / len(rewards)
        for r, a, _ in processed:
            self.assertAlmostEqual(a, r - mu, places=6)

    def test_std_mode_divides(self):
        import numpy as np
        grpo = StepwiseGRPO(adv_norm="std", sigma_floor=0.0)
        trajs, evals = self._groups([1.0, 0.0, 0.0, 1.0])
        processed, _ = grpo.compute_group_advantages(trajs, evals)
        rewards = [r for r, _, _ in processed]
        mu, sd = float(np.mean(rewards)), float(np.std(rewards, ddof=1))
        for r, a, _ in processed:
            self.assertAlmostEqual(a, (r - mu) / sd, places=6)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            StepwiseGRPO(adv_norm="zscore")


class TestAllRolloutsCorrect(unittest.TestCase):
    def test_all_right(self):
        from run_agemem_training import all_rollouts_correct
        self.assertTrue(all_rollouts_correct([{"exec_acc": 1.0}] * 8))

    def test_one_wrong_or_missing(self):
        from run_agemem_training import all_rollouts_correct
        self.assertFalse(all_rollouts_correct([{"exec_acc": 1.0}] * 7 + [{"exec_acc": 0.0}]))
        self.assertFalse(all_rollouts_correct([{"exec_acc": 1.0}] * 7 + [None]))
        self.assertFalse(all_rollouts_correct([]))


class TestTokenPolicyLoss(unittest.TestCase):
    """Per-token PPO loss in local_server.token_policy_loss (CPU only)."""

    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
            import local_server
        except Exception as e:  # pragma: no cover - needs torch/transformers/peft
            raise unittest.SkipTest(f"local_server not importable: {e}")
        cls.torch = torch
        cls.ls = local_server

    def _loss(self, log_ratio, adv, clip_eps=0.2, dual=0.0):
        torch = self.torch
        old = torch.zeros(len(log_ratio))
        new = torch.tensor(log_ratio, dtype=torch.float32, requires_grad=True)
        loss, stats = self.ls.token_policy_loss(new, old, adv, clip_eps=clip_eps, dual_clip_c=dual)
        loss.backward()
        return loss.item(), new.grad.tolist(), stats

    def test_on_policy_is_plain_policy_gradient(self):
        # rho = 1 everywhere: loss = -A * n / NORM, gradient -A / NORM per token
        loss, grad, stats = self._loss([0.0, 0.0, 0.0], 0.5)
        norm = self.ls.LOSS_TOKEN_NORM
        self.assertAlmostEqual(loss, -1.5 / norm, places=6)
        for g in grad:
            self.assertAlmostEqual(g, -0.5 / norm, places=6)
        self.assertEqual(stats["clipped"], 0)

    def test_ratio_is_per_token_not_per_sequence(self):
        # 300 tokens each drifting by 0.01 nats: sequence ratio would be e^3 ~ 20,
        # per-token ratios stay ~1.01
        _, _, stats = self._loss([0.01] * 300, 1.0)
        self.assertLess(stats["ratio_max"], 1.02)

    def test_positive_adv_above_clip_has_no_gradient(self):
        _, grad, stats = self._loss([math.log(2.0)], 1.0)
        self.assertEqual(grad, [0.0])
        self.assertEqual(stats["clipped"], 1)

    def test_negative_adv_above_clip_pulls_back_without_dual_clip(self):
        _, grad, stats = self._loss([math.log(10.0)], -1.0)
        self.assertGreater(grad[0], 0.0)  # loss rises with log-ratio -> pushed down
        self.assertEqual(stats["dual_clipped"], 0)

    def test_dual_clip_caps_extreme_negative_tokens(self):
        loss, grad, stats = self._loss([math.log(10.0)], -1.0, dual=3.0)
        self.assertAlmostEqual(loss, 3.0 / self.ls.LOSS_TOKEN_NORM, places=6)
        self.assertEqual(grad, [0.0])
        self.assertEqual(stats["dual_clipped"], 1)

    def test_dual_clip_leaves_moderate_tokens_alone(self):
        # rho = 2 < c = 3: same as plain PPO
        a = self._loss([math.log(2.0)], -1.0, dual=0.0)
        b = self._loss([math.log(2.0)], -1.0, dual=3.0)
        self.assertAlmostEqual(a[0], b[0], places=7)
        self.assertEqual(b[2]["dual_clipped"], 0)

    def test_dual_clip_ignored_for_positive_advantage(self):
        a = self._loss([math.log(10.0)], 1.0, dual=0.0)
        b = self._loss([math.log(10.0)], 1.0, dual=3.0)
        self.assertAlmostEqual(a[0], b[0], places=7)


class TestFilterDoneTasks(unittest.TestCase):
    def test_skips_finished_keeps_rest_in_order(self):
        import tempfile
        from run_agemem_training import filter_done_tasks
        with tempfile.TemporaryDirectory() as d:
            for name in ("ga008_agemem_grpo.json", "local286_agemem_grpo.json",
                         "ga032_experience_buffer.json"):
                open(os.path.join(d, name), "w").close()
            os.mkdir(os.path.join(d, "ga032_r0"))
            tasks = [{"instance_id": i} for i in ("ga008", "ga032", "local286", "bq001")]
            kept = [t["instance_id"] for t in filter_done_tasks(tasks, [d])]
        self.assertEqual(kept, ["ga032", "bq001"])


class TestContinueFrom(unittest.TestCase):
    def _write(self, d, name, obj=None):
        with open(os.path.join(d, name), "w") as f:
            json.dump(obj if obj is not None else {}, f)

    def test_inherited_tasks_are_skipped(self):
        import tempfile
        from run_agemem_training import filter_done_tasks, INHERITED_DONE_FILE
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "bq001_agemem_grpo.json")
            self._write(d, INHERITED_DONE_FILE, ["ga008", "local286"])
            tasks = [{"instance_id": i} for i in ("ga008", "bq001", "local286", "bq002")]
            kept = [t["instance_id"] for t in filter_done_tasks(tasks, [d])]
        self.assertEqual(kept, ["bq002"])

    def test_latest_adapter_is_highest_step(self):
        import tempfile
        from run_agemem_training import latest_adapter_in
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "a_agemem_grpo.json", {"model_used": "vllm/resume_step_9_bq402"})
            self._write(d, "b_agemem_grpo.json", {"model_used": "vllm/step_23_local131"})
            self._write(d, "c_agemem_grpo.json", {"model_used": "vllm/step_32_local202"})
            self._write(d, "d_agemem_grpo.json", {"model_used": "vllm/qwen-27b"})
            self.assertEqual(latest_adapter_in(d), "step_32_local202")

    def test_resumed_but_untrained_run_points_to_resumed_adapter(self):
        import tempfile
        from run_agemem_training import latest_adapter_in
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "a_agemem_grpo.json", {"model_used": "vllm/resume_step_32_local202"})
            self.assertEqual(latest_adapter_in(d), "step_32_local202")
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(latest_adapter_in(d))


class TestFastMemoryLoad(unittest.TestCase):
    """load_memories_from_file must give the same store as add_memory() one by one."""

    def _embedder(self):
        from spider_agent.agent.memory import Embedder
        e = Embedder.__new__(Embedder)       # fallback (term-frequency) embedder, no model load
        e.model_name, e.model, e._encode_lock = "fallback-test", None, None
        return e

    def _slow_load(self, store, items):
        for it in items:
            if it.get("content"):
                store.add_memory(it["content"], it.get("metadata", {}), memory_id=it.get("memory_id"))

    def _check(self, items, preexisting=()):
        import tempfile
        from spider_agent.agent.memory import MemoryStore
        emb = self._embedder()
        slow, fast = MemoryStore(embedder=emb), MemoryStore(embedder=emb)
        for st in (slow, fast):
            for i, c in enumerate(preexisting):
                st.add_memory(c, memory_id=f"pre{i}")
        self._slow_load(slow, items)
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(items, f)
        try:
            fast.load_memories_from_file(f.name)
            fast2 = MemoryStore(embedder=emb)          # second load hits the cache
            for i, c in enumerate(preexisting):
                fast2.add_memory(c, memory_id=f"pre{i}")
            fast2.load_memories_from_file(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(list(slow.memories), list(fast.memories))   # same ids, same order
        self.assertEqual(set(slow.memories), set(fast.memories))
        self.assertEqual(set(fast.memories), set(fast2.memories))

    def test_duplicates_and_ids_match_slow_path(self):
        items = [
            {"memory_id": "m1", "content": "orders table has order_id customer_id amount"},
            {"memory_id": "m2", "content": "orders table has order_id customer_id amount"},   # exact dup
            {"memory_id": "m3", "content": "customers table joins orders on customer_id"},
            {"memory_id": "m1", "content": "different text but repeated id"},                # repeated id
            {"memory_id": "m4", "content": "use strftime for monthly grouping in sqlite"},
            {"content": ""},
        ]
        self._check(items)
        self._check(items, preexisting=["use strftime for monthly grouping in sqlite"])

    def test_real_store_file_if_present(self):
        path = "/data/agemem_training_results/20261029_2320_subset_agemem_training_results/agemem_store_latest.json"
        if not os.path.exists(path):
            self.skipTest("store file not present")
        with open(path) as f:
            items = json.load(f)
        self._check(items[:300])


class TestSharedMemoryBank(unittest.TestCase):
    """load_memory_files: same bank as two sequential loads, built once per task,
    each rollout gets an independent copy; encode_cached gives the same vectors."""

    def setUp(self):
        from spider_agent.agent.memory import MemoryStore, Embedder
        MemoryStore._bank_cache.clear()
        MemoryStore._file_cache.clear()
        Embedder._text_cache.clear()
        self.tmp = tempfile.mkdtemp()

    def _embedder(self):
        from spider_agent.agent.memory import Embedder
        e = Embedder.__new__(Embedder)
        e.model_name, e.model, e._encode_lock = "fallback-test", None, None
        return e

    def _write(self, name, items):
        p = os.path.join(self.tmp, name)
        with open(p, "w") as f:
            json.dump(items, f)
        return p

    def _old(self, emb, paths):
        from spider_agent.agent.memory import MemoryStore
        s = MemoryStore(embedder=emb)
        return s, [s.load_memories_from_file(p) for p in paths]

    def _same(self, a, b):
        self.assertEqual(list(a.memories), list(b.memories))
        for k in a.memories:
            self.assertEqual(a.memories[k].content, b.memories[k].content)
            self.assertEqual(a.memories[k].metadata, b.memories[k].metadata)
            np.testing.assert_array_equal(a.memories[k].embedding, b.memories[k].embedding)

    def _files(self):
        base = [{"memory_id": f"b{i}", "content": f"base tip {i} about joining table{i} on key{i}",
                 "metadata": {"tags": ["base", str(i)]}} for i in range(40)]
        base.append({"memory_id": "bdup", "content": "base tip 3 about joining table3 on key3"})
        run = base[:30] + [
            {"memory_id": "n1", "content": "new tip: use SAFE_CAST before dividing revenue columns"},
            {"memory_id": "n2", "content": "base tip 5 about joining table5 on key5"},  # dup of b5
            {"memory_id": "n3", "content": "new tip: dates in ga4 events_ are strings YYYYMMDD"},
        ]
        return self._write("base.json", base), self._write("run.json", run)

    def test_matches_two_sequential_loads(self):
        from spider_agent.agent.memory import MemoryStore
        emb = self._embedder()
        base, run = self._files()
        old, old_counts = self._old(emb, [base, run])
        for _ in range(3):                      # first builds, later ones reuse the shared bank
            new = MemoryStore(embedder=emb)
            self.assertEqual(new.load_memory_files([base, run]), old_counts)
            self._same(old, new)

    def test_run_file_changes_between_tasks(self):
        from spider_agent.agent.memory import MemoryStore
        emb = self._embedder()
        base, run = self._files()
        MemoryStore(embedder=emb).load_memory_files([base, run])
        with open(run) as f:
            items = json.load(f)
        items.append({"memory_id": "n4", "content": "new tip: QUALIFY ROW_NUMBER() for top-1 per group"})
        time.sleep(0.01)
        run = self._write("run.json", items)
        calls = []
        orig = MemoryStore.load_memories_from_file
        def counting(self_, p):
            calls.append(os.path.basename(p))
            return orig(self_, p)
        with patch.object(MemoryStore, "load_memories_from_file", counting):
            new = MemoryStore(embedder=emb)
            counts = new.load_memory_files([base, run])
        self.assertEqual(calls, ["run.json"])   # unchanged base bank is reused, not reloaded
        old, old_counts = self._old(emb, [base, run])
        self.assertEqual(counts, old_counts)
        self._same(old, new)

    def test_rollout_copies_are_independent(self):
        from spider_agent.agent.memory import MemoryStore
        emb = self._embedder()
        base, run = self._files()
        r1, r2 = MemoryStore(embedder=emb), MemoryStore(embedder=emb)
        r1.load_memory_files([base, run]); r2.load_memory_files([base, run])
        r1.update_memory("b0", "rewritten tip about table0")
        r1.delete_memory("b1")
        r1.memories["b2"].metadata["tags"].append("edited")
        self.assertEqual(r1.add_memory("rollout-only tip: cast timestamps to DATE first")["status"], "success")
        self.assertTrue(r2.memories["b0"].content.startswith("base tip 0"))
        self.assertIn("b1", r2.memories)
        self.assertNotIn("edited", r2.memories["b2"].metadata["tags"])
        self.assertEqual(len(r2.memories), len(r1.memories))   # r1: -1 deleted +1 added
        r3 = MemoryStore(embedder=emb)
        r3.load_memory_files([base, run])
        self._same(r2, r3)                       # the shared bank was not touched

    def test_memory_tools_work_on_loaded_bank(self):
        from spider_agent.agent.memory import MemoryStore
        emb = self._embedder()
        base, run = self._files()
        s = MemoryStore(embedder=emb)
        s.load_memory_files([base, run])
        self.assertEqual(s.add_memory("base tip 7 about joining table7 on key7")["status"], "duplicate")
        self.assertEqual(s.update_memory("b7", "tip 7 now says use LEFT JOIN")["status"], "success")
        self.assertEqual(s.memories["b7"].content, "tip 7 now says use LEFT JOIN")
        self.assertEqual(s.delete_memory("b7")["status"], "success")
        self.assertNotIn("b7", s.memories)
        hits = s.retrieve_memory("SAFE_CAST revenue", top_k=3)
        self.assertEqual(hits[0]["memory_id"], "n1")

    def test_missing_files_and_nonempty_store(self):
        from spider_agent.agent.memory import MemoryStore
        emb = self._embedder()
        base, run = self._files()
        self.assertEqual(MemoryStore(embedder=emb).load_memory_files([os.path.join(self.tmp, "none.json")]), [])
        s = MemoryStore(embedder=emb)
        s.add_memory("pre-existing tip", memory_id="pre")
        counts = s.load_memory_files([base, run])
        o = MemoryStore(embedder=emb); o.add_memory("pre-existing tip", memory_id="pre")
        self.assertEqual(counts, [o.load_memories_from_file(base), o.load_memories_from_file(run)])
        self._same(o, s)

    def test_encode_cached_same_vectors_and_saved_cache(self):
        from spider_agent.agent.memory import Embedder
        calls = []

        class FakeModel:
            def encode(self, texts, **kw):
                calls.append(list(texts))
                return np.array([[float(len(t)), float(sum(map(ord, t)) % 97), 1.0] for t in texts],
                                dtype=np.float32)

            def get_sentence_embedding_dimension(self):
                return 3

        e = Embedder.__new__(Embedder)
        e.model_name, e.model, e._encode_lock = "fake", FakeModel(), threading.Lock()
        texts = ["alpha", "beta", "alpha", "gamma"]
        v1 = e.encode_cached(texts)
        np.testing.assert_array_equal(v1, e.encode(texts))
        n_model_calls = len(calls)
        v2 = e.encode_cached(["gamma", "beta"])
        self.assertEqual(len(calls), n_model_calls)            # nothing re-embedded
        np.testing.assert_array_equal(v2, v1[[3, 1]])
        path = os.path.join(self.tmp, "cache.npz")
        self.assertEqual(Embedder.save_text_cache(path, "fake"), 3)
        Embedder._text_cache.clear()
        self.assertEqual(Embedder.load_text_cache(path, "fake"), 3)
        np.testing.assert_array_equal(e.encode_cached(texts), v1)
        self.assertEqual(len(calls), n_model_calls)            # served from the saved cache


class TestSlimBatchData(unittest.TestCase):
    """Trimming batch_data must not change the end-of-run J(theta) report."""

    def test_report_identical_after_slimming(self):
        from run_agemem_training import slim_processed_group
        import random
        rng = random.Random(0)
        pg, old, new = [], [], []
        for k in range(8):
            T = rng.randint(1, 6)
            steps = [{"advantage_A_t": rng.uniform(-1, 1), "prompt": "x" * 5000,
                      "response": "y" * 5000, "observation": "z" * 5000} for _ in range(T)]
            pg.append((rng.uniform(-1, 1), rng.uniform(-1, 1), steps))
            old.append([rng.uniform(-3, 0) for _ in range(T)])
            new.append([o + rng.uniform(-0.2, 0.2) for o in old[-1]])
        full = [{"instance_id": "t", "processed_group": pg, "old_log_probs": old,
                 "new_log_probs": new, "ref_log_probs": old}]
        slim = [dict(full[0], processed_group=slim_processed_group(pg))]
        eng = StepwiseGRPO(clip_eps=0.2)
        j1, s1 = eng.compute_batch_objective(full)
        j2, s2 = eng.compute_batch_objective(slim)
        self.assertEqual(j1, j2)
        self.assertEqual(json.dumps(s1, sort_keys=True), json.dumps(s2, sort_keys=True))
        self.assertLess(len(json.dumps(slim[0]["processed_group"])),
                        len(json.dumps(pg)) / 50)


# ---------------------------------------------------------------------------
# Stage 2 action allow-list: context tools only
# ---------------------------------------------------------------------------

class TestStage2ActionLimit(unittest.TestCase):
    """Stage 2 may only filter, summarise, retrieve and terminate."""

    def _agent(self, planned_actions):
        from spider_agent.agent.agents import AgeMemAgent

        agent = AgeMemAgent.__new__(AgeMemAgent)
        agent.env = MagicMock()
        agent.env.step.side_effect = lambda action: ("env output", type(action).__name__ == "Terminate")
        agent.max_steps = 10
        agent.observations = []
        agent.allowed_action_classes = None
        queue = list(planned_actions)
        agent.seen_obs = []

        def fake_predict(obs):
            agent.seen_obs.append(obs)
            return "", queue.pop(0)

        agent.predict = fake_predict
        agent.execute_memory_action = MagicMock(return_value=("memory output", False))
        return agent

    def test_blocked_action_is_not_executed(self):
        from spider_agent.agent.action import Bash, Filter_context, Terminate
        from spider_agent.training.pipeline import STAGE2_ALLOWED_ACTIONS

        agent = self._agent([Bash(code="cat DDL.csv"), Filter_context(criteria="weather"),
                             Terminate(output="stage_2_complete")])
        agent.allowed_action_classes = STAGE2_ALLOWED_ACTIONS
        done, result = agent.run()

        # Bash never reached the environment; only Terminate did
        stepped = [c.args[0] for c in agent.env.step.call_args_list]
        self.assertEqual([type(a).__name__ for a in stepped], ["Terminate"])
        agent.execute_memory_action.assert_called_once()
        # The agent was told Bash is unavailable and what it may use
        self.assertIn("Bash is not available in this stage", agent.seen_obs[1])
        self.assertIn("Filter_context", agent.seen_obs[1])

    def test_blocked_actions_use_up_the_step_budget(self):
        from spider_agent.agent.action import Bash
        from spider_agent.training.pipeline import STAGE2_ALLOWED_ACTIONS

        agent = self._agent([Bash(code=f"echo {i}") for i in range(10)])
        agent.max_steps = 3
        agent.allowed_action_classes = STAGE2_ALLOWED_ACTIONS
        done, _ = agent.run()
        self.assertFalse(done)
        self.assertEqual(len(agent.seen_obs), 3)
        agent.env.step.assert_not_called()

    def test_no_limit_by_default(self):
        from spider_agent.agent.action import Bash, Terminate

        agent = self._agent([Bash(code="ls"), Terminate(output="x")])
        agent.run()
        self.assertEqual(agent.env.step.call_count, 2)

    def test_pipeline_limits_stage2_only(self):
        from spider_agent.training.pipeline import AgeMemPipeline, STAGE2_ALLOWED_ACTIONS
        from spider_agent.agent.action import Bash, Filter_context, Summary_context, Retrieve_memory, Terminate

        self.assertEqual(set(STAGE2_ALLOWED_ACTIONS),
                         {Filter_context, Summary_context, Retrieve_memory, Terminate})
        self.assertNotIn(Bash, STAGE2_ALLOWED_ACTIONS)

        agent = MagicMock()
        agent.allowed_action_classes = None
        agent.history_messages = [
            {"role": "system", "content": [{"type": "text", "text": "You are an agent. Question: What is X?"}]}
        ]
        agent.memory_store.memories = []
        agent.get_trajectory.return_value = {"trajectory": []}
        during = []
        agent.run.side_effect = lambda on_step=None: (during.append(agent.allowed_action_classes), (False, ""))[1]

        pipeline = AgeMemPipeline(agent=agent, env=MagicMock(), max_stage1_steps=1,
                                  max_stage2_steps=1, max_stage3_steps=1)
        task_config = {"question": "What is X?", "instance_id": "test"}
        pipeline.run_stage_1(task_config)
        pipeline.run_stage_2(task_config, distractors=[])
        pipeline.run_stage_3(task_config)

        # Stage 1: no limit, Stage 2: limited, Stage 3: limit lifted again
        self.assertEqual(during, [None, STAGE2_ALLOWED_ACTIONS, None])


class TestStepRelevance(unittest.TestCase):
    """R_relevance credits each Add_memory / Retrieve_memory step with the gold-SQL
    terms it brings in for the first time."""

    GOLD = ("SELECT c.collision_date, STRFTIME('%Y', c.collision_date) AS yr "
            "FROM collisions c WHERE c.pcf_violation_category IS NOT NULL")
    # gold terms: collisions, STRFTIME, collision_date, pcf_violation_category

    @staticmethod
    def _mem(mid, content):
        return {"memory_id": mid, "content": content, "metadata": {}, "timestamp": 0}

    @staticmethod
    def _added(mid):
        return "Memory Added: {'status': 'success', 'memory_id': '%s', 'message': 'ok'}" % mid

    @staticmethod
    def _steps(pairs):
        """pairs: (action, result the agent saw). Results become the next step's observation."""
        steps, obs = [], "You are in the folder now."
        for action, result in pairs:
            steps.append({"observation": obs, "response": "r", "action": action})
            obs = result
        steps.append({"observation": obs, "response": "r", "action": "Terminate(output='x')"})
        return steps

    def _traj(self, initial, final, s1=(), s3=(), gold=GOLD):
        return {"question": "q", "final_done": True, "gold_sql": gold,
                "initial_memory_store": initial,
                "tau_1": {"trajectory": self._steps(s1), "memory_store": final},
                "tau_2": {"trajectory": []},
                "tau_3": {"trajectory": self._steps(s3), "memory_store": final}}

    def _score(self, traj):
        from spider_agent.training import memory_reward as mr
        return mr.step_relevance(traj, traj["gold_sql"])

    def test_gold_terms_of_the_fixture(self):
        from spider_agent.training import memory_reward as mr
        t = mr.extract_gold_terms(self.GOLD)
        self.assertEqual(sorted(x.lower() for x in t["tables"] + t["functions"] + t["columns"]),
                         ["collision_date", "collisions", "pcf_violation_category", "strftime"])

    def test_each_add_scores_only_the_terms_it_adds(self):
        m1 = self._mem("mem_1", "collisions has collision_date (TEXT)")
        m2 = self._mem("mem_2", "collisions.collision_date and pcf_violation_category")
        m3 = self._mem("mem_3", "collision_date again, nothing new")
        t = self._traj([], [m1, m2, m3], s1=[
            ('Add_memory(content="collisions has collision_date (TEXT)")', self._added("mem_1")),
            ('Add_memory(content="collisions.collision_date and pcf_violation_category")', self._added("mem_2")),
            ('Add_memory(content="collision_date again, nothing new")', self._added("mem_3")),
        ])
        score, info = self._score(t)
        self.assertEqual([s["score"] for s in info["steps"]], [0.5, 0.25, 0.0])
        self.assertEqual(score, 0.75)
        self.assertEqual(info["add_score"], 0.75)
        self.assertEqual(info["retrieve_score"], 0.0)
        self.assertEqual([(s["stage"], s["step_idx"], s["action"]) for s in info["steps"]],
                         [("tau_1", 0, "Add_memory"), ("tau_1", 1, "Add_memory"), ("tau_1", 2, "Add_memory")])

    def test_rejected_duplicate_scores_zero(self):
        t = self._traj([], [], s1=[
            ('Add_memory(content="collisions has collision_date")',
             "[M_t DUPLICATE REJECTED] too close to mem_old"),
        ])
        score, info = self._score(t)
        self.assertEqual(score, 0.0)
        self.assertEqual(info["steps"][0]["score"], 0.0)

    def test_memory_deleted_later_scores_zero(self):
        # mem_1 was added, then deleted: it is not in the final store
        t = self._traj([], [], s1=[
            ('Add_memory(content="collisions has collision_date")', self._added("mem_1")),
            ('Delete_memory(memory_id="mem_1", confirmation=True)', "Memory Deleted: {'status': 'success'}"),
        ])
        score, info = self._score(t)
        self.assertEqual(score, 0.0)
        self.assertEqual(len(info["steps"]), 1)             # Delete_memory is not scored

    def test_retrieve_scores_terms_from_the_returned_memories(self):
        bank = [self._mem("mem_old", "Use STRFTIME('%Y', collision_date) for the year")]
        m1 = self._mem("mem_1", "collisions has collision_date")
        t = self._traj(bank, bank + [m1],
                       s1=[('Add_memory(content="collisions has collision_date")', self._added("mem_1"))],
                       s3=[('Retrieve_memory(query="year of collision", top_k=3)',
                            "Retrieved Memories from M_t:\n[mem_old] (score: 0.7): Use STRFTIME('%Y', collision_date) "
                            "for the year\n[mem_1] (score: 0.6): collisions has collision_date")])
        score, info = self._score(t)
        # the add covered collisions + collision_date; the retrieval adds only STRFTIME
        self.assertEqual([(s["action"], s["new_terms"]) for s in info["steps"]],
                         [("Add_memory", ["collisions", "collision_date"]), ("Retrieve_memory", ["STRFTIME"])])
        self.assertEqual((info["add_score"], info["retrieve_score"], score), (0.5, 0.25, 0.75))

    def test_empty_retrieval_scores_zero(self):
        t = self._traj([], [], s3=[('Retrieve_memory(query="x", top_k=3)',
                                    "Memory Retrieval: No matching entries found in M_t.")])
        score, info = self._score(t)
        self.assertEqual((score, info["steps"][0]["score"]), (0.0, 0.0))

    def test_add_on_the_last_step_of_a_stage_is_matched_by_text(self):
        m1 = self._mem("mem_1", "collisions has collision_date")
        t = self._traj([], [m1])
        t["tau_1"]["trajectory"] = [{"observation": "o", "response": "r",
                                     "action": 'Add_memory(content="collisions has collision_date")'}]
        score, _ = self._score(t)
        self.assertEqual(score, 0.5)

    def test_total_never_exceeds_one(self):
        full = "collisions collision_date pcf_violation_category STRFTIME"
        m1, m2 = self._mem("mem_1", full), self._mem("mem_2", full + " again")
        t = self._traj([], [m1, m2],
                       s1=[('Add_memory(content="a")', self._added("mem_1")),
                           ('Add_memory(content="b")', self._added("mem_2"))],
                       s3=[('Retrieve_memory(query="x")', "Retrieved Memories from M_t:\n[mem_1] (score: 1): " + full)])
        score, info = self._score(t)
        self.assertEqual(score, 1.0)
        self.assertEqual([s["score"] for s in info["steps"]], [1.0, 0.0, 0.0])

    def test_reward_uses_step_relevance_and_exposes_the_steps(self):
        m1 = self._mem("mem_1", "collisions has collision_date")
        t = self._traj([], [m1], s1=[('Add_memory(content="collisions has collision_date")', self._added("mem_1"))])
        rc = CompositeRewardCalculator()
        self.assertEqual(rc.compute_memory_reward(t), 0.5)
        bd = rc.last_memory_breakdown
        self.assertEqual((bd["r_relevance"], bd["r_relevance_add"], bd["r_relevance_retrieve"]), (0.5, 0.5, 0.0))
        self.assertEqual(bd["relevance_steps"][0]["new_terms"], ["collisions", "collision_date"])
        self.assertEqual((bd["gold_terms"], bd["gold_terms_matched"]), (4, 2))

    def test_no_gold_sql_is_neutral(self):
        m1 = self._mem("mem_1", "collisions has collision_date")
        t = self._traj([], [m1], s1=[('Add_memory(content="x")', self._added("mem_1"))], gold="")
        rc = CompositeRewardCalculator()
        self.assertEqual(rc.compute_memory_reward(t), 0.5)
        self.assertEqual(rc.last_memory_breakdown["relevance_steps"], [])


class TestContextRewardOffByDefault(unittest.TestCase):
    def _traj(self):
        step = {"observation": "o" * 400, "response": "r", "action": "Filter_context(criteria='x')"}
        return {"question": "q", "final_done": True, "initial_memory_store": [],
                "tau_1": {"trajectory": [dict(step)]}, "tau_2": {"trajectory": [dict(step)]},
                "tau_3": {"trajectory": [dict(step)]}}

    def test_context_reward_is_not_computed_or_counted(self):
        rc = CompositeRewardCalculator()
        rc.compute_context_reward = MagicMock(side_effect=AssertionError("should not be called"))
        total, bd = rc.calculate_reward(self._traj(), {"exec_acc": 1.0, "success": True})
        self.assertEqual(bd["r_context"], 0.0)
        self.assertAlmostEqual(total, rc.w_task * 1.0 + rc.w_memory * bd["r_memory"] + bd["p_penalty"])

    def test_context_reward_still_available_with_a_weight(self):
        rc = CompositeRewardCalculator(w_context=0.2)
        _, bd = rc.calculate_reward(self._traj(), {"exec_acc": 1.0, "success": True})
        self.assertGreater(bd["r_context"], 0.0)

    def test_memory_overflow_penalty_is_kept(self):
        rc = CompositeRewardCalculator()
        big = [{"memory_id": "mem_big", "content": "x" * (rc.T_max_memory * 4 + 40), "metadata": {}}]
        t = self._traj()
        t["tau_1"]["memory_store"] = big
        _, bd = rc.calculate_reward(t, {"exec_acc": 1.0, "success": True})
        self.assertEqual(bd["p_penalty"], rc.P_overflow)


class TestPipelineWithoutStage2(unittest.TestCase):
    """Default pipeline: question visible in Stage 1, no Stage 2, no context reset."""

    BASE = "You are an agent. Question: What is X?"

    def _pipeline(self, **kw):
        from spider_agent.training.pipeline import AgeMemPipeline
        agent = MagicMock()
        agent.history_messages = [{"role": "system", "content": [{"type": "text", "text": self.BASE}]}]
        agent.memory_store = MagicMock()
        agent.memory_store.memories = []
        agent.get_trajectory.return_value = {"trajectory": []}
        agent.run.return_value = (False, "")
        pipeline = AgeMemPipeline(agent=agent, env=MagicMock(), max_stage1_steps=1,
                                  max_stage2_steps=1, max_stage3_steps=1, **kw)
        pipeline._discard_early_result = lambda stage: False
        return pipeline, agent

    TASK = {"question": "What is X?", "instance_id": "test"}

    def test_stage_2_is_off_by_default(self):
        pipeline, _ = self._pipeline()
        self.assertFalse(pipeline.use_stage2)

    def test_stage_1_keeps_the_question(self):
        from spider_agent.training.pipeline import STAGE1_QUESTION_AWARE_SYSTEM_ADDENDUM
        pipeline, agent = self._pipeline()
        seen = {}
        agent.run.side_effect = lambda on_step=None: seen.setdefault(
            "sys", agent.history_messages[0]["content"][0]["text"]) and (False, "")
        pipeline.run_stage_1(self.TASK)
        self.assertIn("What is X?", seen["sys"])
        self.assertIn(STAGE1_QUESTION_AWARE_SYSTEM_ADDENDUM.strip()[:60], seen["sys"])
        self.assertNotIn("withheld", seen["sys"])

    def test_legacy_stage_1_still_hides_the_question(self):
        pipeline, agent = self._pipeline(use_stage2=True)
        pipeline.run_stage_1(self.TASK)
        text = agent.history_messages[0]["content"][0]["text"]
        self.assertNotIn("What is X?", text)
        self.assertIn("STAGE 1: ACTIVE LTM CONSTRUCTION", text)

    def test_plan_stage_runs_between_stage_1_and_3(self):
        pipeline, agent = self._pipeline()
        agent.accepted_plan = None
        labels = []
        pipeline.on_progress = lambda stage, step, total: labels.append(stage)
        agent.run.side_effect = lambda on_step=None: (on_step(0, 1), (False, ""))[1]
        out = pipeline.run_unified_pipeline(self.TASK)
        self.assertEqual(labels, ["LTM", "PLAN", "IRMC"])
        agent.reset_stm.assert_called_once()                            # cleared before Stage 3
        self.assertTrue(agent.use_plan_tool)
        self.assertIsNone(out["plan"])
        texts = [m["content"][0]["text"] for m in agent.history_messages[1:]]
        self.assertIn("STAGE 2 (Plan)", texts[0])
        self.assertIn("No plan was accepted", texts[1])

    def test_accepted_plan_is_shown_in_stage_3_and_saved(self):
        pipeline, agent = self._pipeline()
        plan = {"tables": ["t"], "join_keys": [], "filters": [], "output_columns": ["a"], "grain": "one row"}
        agent.accepted_plan = None
        calls = []
        def run(on_step=None):
            calls.append(1)
            if len(calls) == 2:
                agent.accepted_plan = plan
            return (False, "")
        agent.run.side_effect = run
        out = pipeline.run_unified_pipeline(self.TASK)
        self.assertEqual(out["plan"], plan)
        s3 = agent.history_messages[-1]["content"][0]["text"]
        self.assertIn("Your accepted plan:", s3)
        self.assertIn("- output_columns: ['a']", s3)

    def test_plan_stage_blocks_bash_and_file_actions(self):
        from spider_agent.training.pipeline import PLAN_STAGE_ALLOWED_ACTIONS
        from spider_agent.agent.action import (Bash, CreateFile, EditFile, Submit_plan,
                                               BIGQUERY_EXEC_SQL, LOCAL_DB_SQL, Retrieve_memory)
        for blocked in (Bash, CreateFile, EditFile):
            self.assertNotIn(blocked, PLAN_STAGE_ALLOWED_ACTIONS)
        for allowed in (Submit_plan, BIGQUERY_EXEC_SQL, LOCAL_DB_SQL, Retrieve_memory):
            self.assertIn(allowed, PLAN_STAGE_ALLOWED_ACTIONS)
        pipeline, agent = self._pipeline()
        agent.accepted_plan = None
        during = []
        agent.run.side_effect = lambda on_step=None: during.append(agent.allowed_action_classes) or (False, "")
        agent.allowed_action_classes = None
        pipeline.run_plan_stage(self.TASK)
        self.assertEqual(during, [PLAN_STAGE_ALLOWED_ACTIONS])
        self.assertIsNone(agent.allowed_action_classes)
        self.assertIn("Bash and file actions are disabled", agent.history_messages[-1]["content"][0]["text"])

    def test_legacy_pipeline_has_no_plan_or_result_check(self):
        pipeline, _ = self._pipeline(use_stage2=True)
        self.assertFalse(pipeline.use_plan)
        self.assertFalse(pipeline.check_result)

    def test_stage_3_starts_from_a_cleared_context_by_default(self):
        pipeline, agent = self._pipeline()
        plan = {"tables": ["t"], "join_keys": [], "filters": [],
                "output_columns": ["a"], "grain": "one row"}
        calls = []
        agent.reset_stm.side_effect = lambda: calls.append("reset")
        def _run(on_step=None):
            calls.append("run")
            if len(calls) == 2:                                         # the plan stage accepts a plan
                agent.accepted_plan = plan
            return False, ""
        agent.run.side_effect = _run
        out = pipeline.run_unified_pipeline(self.TASK)
        self.assertEqual(calls, ["run", "run", "reset", "run"])         # Stage 1, plan, reset, Stage 3
        self.assertTrue(out["context_cleared_before_stage_3"])
        s3 = agent.history_messages[-1]["content"][0]["text"]
        self.assertIn("earlier conversation has been cleared", s3)
        self.assertIn("Your accepted plan", s3)

    def test_stage_1_and_plan_prompts_say_the_context_will_be_cleared(self):
        pipeline, agent = self._pipeline()
        agent.accepted_plan = None
        seen = []
        agent.run.side_effect = lambda on_step=None: (seen.append(
            (agent.history_messages[0]["content"][0]["text"],
             agent.history_messages[-1]["content"][0]["text"])), (False, ""))[1]
        pipeline.run_unified_pipeline(self.TASK)
        self.assertIn("only Long-Term Memory and your plan carry over", seen[0][0])
        self.assertNotIn("still in context", seen[0][0])
        self.assertIn("After this stage the conversation is cleared", seen[1][1])

    def test_keep_context_leaves_the_old_prompts(self):
        pipeline, agent = self._pipeline(clear_before_solve=False)
        agent.accepted_plan = None
        seen = []
        agent.run.side_effect = lambda on_step=None: (seen.append(
            (agent.history_messages[0]["content"][0]["text"],
             agent.history_messages[-1]["content"][0]["text"])), (False, ""))[1]
        out = pipeline.run_unified_pipeline(self.TASK)
        agent.reset_stm.assert_not_called()
        self.assertFalse(out["context_cleared_before_stage_3"])
        self.assertIn("still in context", seen[0][0])
        self.assertNotIn("conversation is cleared", seen[1][1])
        self.assertNotIn("has been cleared", seen[2][1])

    def test_files_made_before_stage_3_are_removed(self):
        pipeline, agent = self._pipeline()
        agent.accepted_plan = None
        env = pipeline.env
        env.work_dir = "/workspace"
        listings = iter(["/workspace/DDL.csv\n/workspace/db/x.sqlite\n",
                         "/workspace/DDL.csv\n/workspace/db/x.sqlite\n/workspace/q.sql\n/workspace/my file.py\n"])
        commands = []
        def _exec(cmd):
            commands.append(cmd)
            return next(listings) if cmd.startswith("find ") else ""
        env.controller.execute_command.side_effect = _exec
        pipeline.run_unified_pipeline(self.TASK)
        rm = [c for c in commands if c.startswith("rm -f -- ")]
        self.assertEqual(rm, ["rm -f -- '/workspace/my file.py' /workspace/q.sql"])

    def test_legacy_pipeline_does_not_clear_again_before_stage_3(self):
        pipeline, _ = self._pipeline(use_stage2=True)
        self.assertFalse(pipeline.clear_before_solve)

    def test_unified_run_skips_stage_2_and_keeps_the_context(self):
        pipeline, agent = self._pipeline(use_plan=False, clear_before_solve=False)
        pipeline.run_stage_2 = MagicMock(side_effect=AssertionError("Stage 2 must not run"))
        out = pipeline.run_unified_pipeline(self.TASK)
        agent.reset_stm.assert_not_called()
        self.assertEqual(agent.run.call_count, 2)                       # Stage 1 and Stage 3
        self.assertEqual(out["tau_2"], {"trajectory": []})
        # Stage 3 runs on the clean system message, with the question in its instruction
        self.assertEqual(agent.history_messages[0]["content"][0]["text"], self.BASE)
        s3 = agent.history_messages[-1]["content"][0]["text"]
        self.assertIn("Final User Query: What is X?", s3)
        self.assertIn("Summary_context", s3)
        self.assertIn("Filter_context", s3)

    def test_unified_run_with_stage_2_resets_the_context(self):
        pipeline, agent = self._pipeline(use_stage2=True)
        pipeline.run_unified_pipeline(self.TASK, distractors=[])
        agent.reset_stm.assert_called_once()
        self.assertEqual(agent.run.call_count, 3)


class TestTaskSchema(unittest.TestCase):
    def test_reads_ddl_csv_and_sqlite(self):
        import sqlite3
        from spider_agent.training.schema import load_task_schema
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "ds"))
        with open(os.path.join(d, "ds", "DDL.csv"), "w") as fh:
            fh.write('table_name,ddl\nevents,"CREATE TABLE `p.ds.events`\n(\n  event_date STRING,\n  mo STRING,\n'
                     '  event_params ARRAY<STRUCT<key STRING, int_value INT64>>\n)"\n')
        con = sqlite3.connect(os.path.join(d, "x.sqlite"))
        con.execute("CREATE TABLE Users (user_id INTEGER, Name TEXT)")
        con.commit(); con.close()
        s = load_task_schema(d)
        self.assertEqual(s["tables"], ["events", "users"])
        for c in ["event_date", "mo", "event_params", "key", "int_value", "user_id", "name"]:
            self.assertIn(c, s["columns"])

    def test_missing_folder_is_an_empty_schema(self):
        from spider_agent.training.schema import load_task_schema
        self.assertEqual(load_task_schema("/no/such/dir"), {"tables": [], "columns": []})


class TestPlanValidation(unittest.TestCase):
    SCHEMA = {"tables": ["covid19_open_data", "ga_sessions_20170801"],
              "columns": ["date", "country_name", "cumulative_confirmed", "event_params"]}
    GOOD = {"tables": ["bigquery-public-data.covid19_open_data.covid19_open_data"], "join_keys": [],
            "filters": [{"column": "country_name", "value": "United States of America"}],
            "output_columns": ["date", "growth_rate"], "grain": "one row per date"}

    def _check(self, plan, seen="... United States of America ...", schema=None):
        from spider_agent.training.plan import validate_plan
        return validate_plan(plan, self.SCHEMA if schema is None else schema, seen)

    def test_good_plan_is_accepted(self):
        self.assertEqual(self._check(self.GOOD), (True, []))

    def test_missing_parts_are_reported(self):
        ok, problems = self._check({"tables": []})
        self.assertFalse(ok)
        text = " ".join(problems)
        for needle in ["`tables`", "`output_columns`", "`grain`"]:
            self.assertIn(needle, text)

    def test_unknown_table_and_columns_are_rejected(self):
        plan = dict(self.GOOD, tables=["nope.cases", "covid19_open_data"],
                    join_keys=["a.location = b.date"],
                    filters=[{"column": "nation", "value": 5}])
        ok, problems = self._check(plan)
        text = " ".join(problems)
        self.assertFalse(ok)
        self.assertIn("Table `nope.cases`", text)
        self.assertIn("Join key `a.location`", text)
        self.assertNotIn("b.date", text)
        self.assertIn("Filter column `nation`", text)

    def test_filter_value_must_have_been_seen(self):
        ok, problems = self._check(self.GOOD, seen="country_name: USA")
        self.assertFalse(ok)
        self.assertIn("'United States of America'", problems[0])
        # numbers and dates are not checked against the data
        plan = dict(self.GOOD, filters=[{"column": "date", "value": "2020-03-01"}])
        self.assertTrue(self._check(plan, seen="")[0])

    def test_wildcard_table_and_nested_field_are_accepted(self):
        plan = dict(self.GOOD, tables=["ga.ga_sessions_*"], filters=[{"column": "event_params.key", "value": 1}])
        self.assertEqual(self._check(plan), (True, []))

    def test_date_shards_need_no_join_and_pseudo_columns_exist(self):
        plan = dict(self.GOOD, tables=["ga.ga_sessions_20170801", "ga.ga_sessions_20170802", "ga.ga_sessions_*"],
                    filters=[{"column": "_TABLE_SUFFIX", "value": "20170801"}])
        self.assertEqual(self._check(plan), (True, []))

    def test_several_tables_need_join_keys(self):
        plan = dict(self.GOOD, tables=["covid19_open_data", "ga_sessions_20170801"])
        self.assertIn("join_keys", " ".join(self._check(plan)[1]))

    def test_unknown_schema_skips_existence_checks(self):
        plan = dict(self.GOOD, tables=["whatever"], filters=[])
        self.assertTrue(self._check(plan, schema={"tables": [], "columns": []})[0])


class TestSubmitPlanAction(unittest.TestCase):
    def test_parse_and_repr_round_trip(self):
        from spider_agent.agent.action import Submit_plan
        text = ('Submit_plan(plan={"tables": ["a.b"], "join_keys": [], "filters": [{"column": "c", "value": "x (y)"}], '
                '"output_columns": ["c"], "grain": "one row per c"})')
        a = Submit_plan.parse_action_from_text(text)
        self.assertEqual(a.plan["filters"][0]["value"], "x (y)")
        self.assertEqual(Submit_plan.parse_action_from_text(repr(a)).plan, a.plan)
        self.assertIsNone(Submit_plan.parse_action_from_text("Terminate(output='x')"))

    def test_unreadable_plan_is_reported_not_dropped(self):
        from spider_agent.agent.action import Submit_plan
        a = Submit_plan.parse_action_from_text("Submit_plan(plan={tables: oops})")
        self.assertTrue(a.parse_error)

    def _agent(self):
        from spider_agent.agent import agents
        a = agents.PromptAgent.__new__(agents.PromptAgent)
        a.plan_attempts, a.accepted_plan, a.plan_ends_stage = 0, None, False
        a.plan_validator = lambda plan: (bool(plan.get("tables")), ["`tables` must list at least one table."])
        return a

    def test_agent_rejects_then_accepts(self):
        from spider_agent.agent.action import Submit_plan
        a = self._agent()
        obs, done = a.execute_plan_action(Submit_plan(plan={"tables": []}))
        self.assertIn("Plan rejected", obs)
        self.assertIn("`tables`", obs)
        self.assertFalse(done)
        self.assertIsNone(a.accepted_plan)
        obs, done = a.execute_plan_action(Submit_plan(plan={"tables": ["t"]}))
        self.assertIn("Plan accepted", obs)
        self.assertFalse(done)                         # outside the plan stage it does not end the run
        self.assertEqual((a.accepted_plan, a.plan_attempts), ({"tables": ["t"]}, 2))

    def test_accepted_plan_ends_the_plan_stage(self):
        from spider_agent.agent.action import Submit_plan
        a = self._agent()
        a.plan_ends_stage = True
        self.assertTrue(a.execute_plan_action(Submit_plan(plan={"tables": ["t"]}))[1])

    def test_plan_tool_is_offered_only_when_enabled(self):
        from spider_agent.agent import agents
        from spider_agent.agent.action import Submit_plan
        for enabled in (False, True):
            a = agents.PromptAgent.__new__(agents.PromptAgent)
            a.use_memory_tools, a.use_plan_tool, a.max_steps, a.work_dir = True, enabled, 5, "/workspace"
            a.use_plan = False                      # the unrelated reference-plan prompt option
            env = MagicMock()
            env.task_config = {"question": "q", "type": "Local"}
            env.work_dir = "/workspace"
            a.set_env_and_task(env)
            self.assertEqual(Submit_plan in a._AVAILABLE_ACTION_CLASSES, enabled)
            self.assertEqual("Submit_plan" in a.system_message, enabled)


class TestResultCheck(unittest.TestCase):
    def _csv(self, text):
        path = os.path.join(tempfile.mkdtemp(), "result.csv")
        open(path, "w").write(text)
        return path

    def _problems(self, text, plan=None, question=""):
        from spider_agent.agent.result_check import check_result_file
        return check_result_file(self._csv(text), plan, question)

    def test_clean_file_has_no_problems(self):
        self.assertEqual(self._problems("a,b\n1,2\n3,4\n", {"output_columns": ["a", "b"]}, "top 5 users"), [])

    def test_empty_and_header_only(self):
        self.assertIn("empty", self._problems("")[0])
        self.assertIn("no rows", self._problems("a,b\n")[0])

    def test_null_column_duplicates_missing_columns_and_top_n(self):
        text = " ".join(self._problems("a,b\n1,\n1,\n2,\n", {"output_columns": ["a", "b", "c"]},
                                       "Which are the top 2 users?"))
        for needle in ["entirely empty: b", "1 row(s) are exact duplicates",
                       "plan lists 3 output columns", "top 2 but result.csv has 3 rows"]:
            self.assertIn(needle, text)


class TestTerminateResultCheck(unittest.TestCase):
    """Terminate with a suspicious result.csv gets up to two revisions; an unchanged file is accepted."""

    def _run(self, script, files, check=True):
        from spider_agent.agent import agents
        from spider_agent.agent.action import Terminate
        a = agents.PromptAgent.__new__(agents.PromptAgent)
        a.max_steps = 3
        a.observations, a.actions, a.thoughts, a.responses, a.logprobs, a.training_steps = [], [], [], [], [], []
        a.require_result_file, a.result_reminder_step = True, None
        a.check_result_on_terminate, a.result_revisions, a._flagged_result_hash = check, 0, None
        a.accepted_plan, a.instruction = None, "q"
        mnt = tempfile.mkdtemp()
        env = MagicMock()
        env.mnt_dir = mnt
        files = list(files)
        seen = []

        def step(action):
            if isinstance(action, Terminate):
                return "Terminate", True
            open(os.path.join(mnt, "result.csv"), "w").write(files.pop(0))
            return "ok", False
        env.step.side_effect = step
        a.env = env
        queue = list(script)

        def predict(obs):
            seen.append(obs)
            a.observations.append(obs)
            item = queue.pop(0)
            return "", (Terminate(output="result.csv") if item == "T" else f"write-{len(seen)}")
        a.predict = predict
        done, _ = a.run()
        return a, done, seen

    def test_problem_is_reported_and_fix_is_accepted(self):
        a, done, seen = self._run(["W", "T", "W", "T"], ["a\n", "a\n1\n"])
        self.assertTrue(done)
        self.assertIn("A check of result.csv found", seen[2])
        self.assertIn("no rows", seen[2])
        self.assertEqual(a.result_revisions, 1)
        self.assertEqual(a.result_reminder_step, 2)          # later steps are not penalised

    def test_unchanged_file_is_accepted_on_the_second_terminate(self):
        a, done, seen = self._run(["W", "T", "T"], ["a\n"])
        self.assertTrue(done)
        self.assertEqual(a.result_revisions, 1)

    def test_at_most_two_revisions(self):
        a, done, seen = self._run(["W", "T", "W", "T", "W", "T"], ["a\n", "a,b\n", "a,b,c\n"])
        self.assertTrue(done)
        self.assertEqual(a.result_revisions, 2)

    def test_clean_file_and_disabled_check_terminate_at_once(self):
        for files, check in ((["a\n1\n"], True), (["a\n"], False)):
            a, done, seen = self._run(["W", "T"], files, check=check)
            self.assertTrue(done)
            self.assertEqual(a.result_revisions, 0)


class TestReferenceSqlAndDiscount(unittest.TestCase):
    @staticmethod
    def _mem(mid, content):
        return {"memory_id": mid, "content": content, "metadata": {}, "timestamp": 0}

    def _traj(self, sql_action, mem_text, gold=None):
        added = "Memory Added: {'status': 'success', 'memory_id': 'mem_1', 'message': 'ok'}"
        return {"question": "q", "final_done": True, "gold_sql": gold, "initial_memory_store": [],
                "tau_1": {"trajectory": [
                    {"observation": "start", "response": "r", "action": f'Add_memory(content="{mem_text}")'},
                    {"observation": added, "response": "r", "action": "Terminate(output='s1')"}],
                    "memory_store": [self._mem("mem_1", mem_text)]},
                "tau_2": {"trajectory": []},
                "tau_3": {"trajectory": [{"observation": "o", "response": "r", "action": sql_action}],
                          "memory_store": [self._mem("mem_1", mem_text)]}}

    BQ = ('BIGQUERY_EXEC_SQL(sql_query="SELECT order_id, SUM(amount) AS total FROM `p.d.orders` GROUP BY order_id", '
          'is_save=True, save_path="/workspace/result.csv")')

    def test_final_sql_prefers_the_query_saved_to_result_csv(self):
        from spider_agent.training import memory_reward as mr
        t = self._traj(self.BQ, "x")
        t["tau_3"]["trajectory"].append({"observation": "o", "response": "r",
                                         "action": 'BIGQUERY_EXEC_SQL(sql_query="SELECT 1", is_save=False)'})
        self.assertIn("FROM `p.d.orders`", mr.final_sql(t))
        local = self._traj('LOCAL_DB_SQL(file_path="db.sqlite", command="SELECT a FROM t", output="result.csv")', "x")
        self.assertEqual(mr.final_sql(local), "SELECT a FROM t")
        self.assertEqual(mr.final_sql(self._traj("Bash(code=\"python solve.py\")", "x")), "")

    def test_passing_rollouts_stand_in_for_a_missing_gold_sql(self):
        good = self._traj(self.BQ, "orders has order_id and amount")
        bad = self._traj('BIGQUERY_EXEC_SQL(sql_query="SELECT nope FROM `p.d.wrong`", is_save=True, '
                         'save_path="/workspace/result.csv")', "customers has city")
        engine = StepwiseGRPO()
        engine.compute_group_advantages([good, bad], [{"success": True, "exec_acc": 1.0},
                                                      {"success": False, "exec_acc": 0.0}])
        self.assertIn("FROM `p.d.orders`", good["reference_sql"])
        self.assertNotIn("wrong", bad["reference_sql"])
        mem_good, mem_bad = (b["memory"] for b in engine.last_breakdowns)
        self.assertEqual(mem_good["relevance_source"], "passing_rollouts")
        self.assertEqual(mem_good["r_relevance"], 1.0)        # orders, order_id, amount
        self.assertEqual(mem_bad["r_relevance"], 0.0)

    def test_no_gold_sql_and_no_passing_rollout_is_neutral_not_zero(self):
        a, b = self._traj(self.BQ, "orders has order_id"), self._traj(self.BQ, "nothing useful")
        engine = StepwiseGRPO()
        engine.compute_group_advantages([a, b], [{"success": False, "exec_acc": 0.0}] * 2)
        for bd in engine.last_breakdowns:
            self.assertEqual(bd["memory"]["r_relevance"], 0.5)
            self.assertIsNone(bd["memory"]["relevance_source"])

    def test_gold_sql_wins_over_passing_rollouts(self):
        t = self._traj(self.BQ, "orders has order_id", gold="SELECT order_id FROM orders")
        engine = StepwiseGRPO()
        engine.compute_group_advantages([t, copy.deepcopy(t)], [{"success": True, "exec_acc": 1.0}] * 2)
        self.assertNotIn("reference_sql", t)
        self.assertEqual(engine.last_breakdowns[0]["memory"]["relevance_source"], "gold_sql")

    def test_extra_columns_discount_the_memory_score_only(self):
        from spider_agent.training import memory_reward as mr
        gold = "SELECT order_id FROM orders"
        schema = ["order_id"] + [f"col{i}" for i in range(20)]
        lean = self._traj(self.BQ, "orders has order_id", gold=gold)
        dump = self._traj(self.BQ, "orders has order_id " + " ".join(schema[1:]), gold=gold)
        s_lean, i_lean = mr.step_relevance(lean, gold, schema_columns=schema)
        s_dump, i_dump = mr.step_relevance(dump, gold, schema_columns=schema)
        self.assertEqual(s_lean, 1.0)
        self.assertAlmostEqual(s_dump, (1 + 5) / 21)           # (gold + allowance) / mentioned
        self.assertEqual(i_dump["coverage"], 1.0)              # what was covered is still reported
        self.assertEqual(i_dump["steps"][0]["extra_columns"], 20)
        # a few extra columns are free, and without a schema nothing is discounted
        few = self._traj(self.BQ, "orders has order_id col1 col2 col3", gold=gold)
        self.assertEqual(mr.step_relevance(few, gold, schema_columns=schema)[0], 1.0)
        self.assertEqual(mr.step_relevance(dump, gold)[0], 1.0)
        # R_task is untouched by the discount
        rc = CompositeRewardCalculator()
        dump["schema_columns"] = schema
        _, bd = rc.calculate_reward(dump, {"success": True, "exec_acc": 1.0})
        self.assertEqual(bd["r_task"], 1.0)
        self.assertAlmostEqual(bd["memory"]["r_relevance"], 6 / 21)


class TestTruncationPenalty(unittest.TestCase):
    """Penalty when the harness truncated the context and no context tool had been used first."""

    def _traj(self, s1_actions, cuts1=(), s3_actions=("LOCAL_DB_SQL(x)",), cuts3=()):
        mk = lambda acts: [{"observation": "o", "response": "r", "action": a} for a in acts]
        return {"question": "q", "final_done": True, "initial_memory_store": [],
                "tau_1": {"trajectory": mk(s1_actions), "context_truncation_steps": list(cuts1)},
                "tau_2": {"trajectory": []},
                "tau_3": {"trajectory": mk(s3_actions), "context_truncation_steps": list(cuts3)}}

    def _bd(self, traj):
        return CompositeRewardCalculator().calculate_reward(traj, {"success": True, "exec_acc": 1.0})[1]

    def test_no_truncation_no_penalty_and_no_bonus_for_tools(self):
        plain = self._bd(self._traj(["Bash(ls)", "Bash(ls)"]))
        tools = self._bd(self._traj(["Summary_context(span='all')", "Bash(ls)"]))
        self.assertEqual(plain["p_penalty"], 0.0)
        self.assertEqual(plain["r_composite"], tools["r_composite"])

    def test_truncation_without_a_tool_is_penalised_once(self):
        bd = self._bd(self._traj(["Bash(a)", "Bash(b)", "Bash(c)"], cuts1=[1, 2]))
        self.assertEqual(bd["p_penalty"], CompositeRewardCalculator().P_truncation)
        self.assertEqual((bd["context_truncations"], bd["unmanaged_truncation"]), (2, True))

    def test_tool_before_truncation_avoids_the_penalty(self):
        bd = self._bd(self._traj(["Filter_context(criteria='x')", "Bash(b)", "Bash(c)"], cuts1=[2]))
        self.assertEqual(bd["p_penalty"], 0.0)
        self.assertEqual((bd["context_truncations"], bd["unmanaged_truncation"]), (1, False))
        # a tool used in Stage 1 also covers a truncation in Stage 3
        bd = self._bd(self._traj(["Summary_context(span='all')"], s3_actions=["Bash(a)", "Bash(b)"], cuts3=[1]))
        self.assertEqual(bd["p_penalty"], 0.0)

    def test_tool_only_after_truncation_is_still_penalised(self):
        bd = self._bd(self._traj(["Bash(a)", "Bash(b)", "Summary_context(span='all')"], cuts1=[1]))
        self.assertTrue(bd["unmanaged_truncation"])

    def test_agent_records_history_truncation(self):
        from spider_agent.agent import agents
        a = agents.PromptAgent.__new__(agents.PromptAgent)
        msg = lambda r: {"role": r, "content": [{"type": "text", "text": "x"}]}
        a.history_messages = [msg("system"), msg("user"), msg("assistant"), msg("user"), msg("assistant")]
        a.model, a.max_tokens, a.top_p, a.temperature = "vllm/x", 16384, 0.9, 0.9
        a.observations, a.actions, a.thoughts, a.responses = [], [], [], []
        a.logprobs, a.training_steps = [], []
        a.parse_action = lambda text: MagicMock(name="action")
        a._add_message = lambda *args, **kw: None
        replies = [(False, "context_length_exceeded", None), (False, "context_length_exceeded", None),
                   (True, "Thought: ok\nAction: Terminate(output='x')", -1.0)]
        with patch.object(agents, "call_llm", side_effect=replies):
            a.predict("obs")
        self.assertEqual(a.context_truncation_steps, [0])       # once per step
        a.system_message = "sys"
        a.memory_store = MagicMock()
        self.assertEqual(a.get_trajectory()["context_truncation_steps"], [0])
        a.clear_trajectory()
        self.assertEqual(a.context_truncation_steps, [])


class TestLogFile(unittest.TestCase):
    """Only a real run writes a log file; importing the run script does not."""

    def test_import_creates_no_log_file_and_start_creates_one(self):
        import logging
        import run_agemem_training as r
        self.assertIsNone(r.log_file_path)
        self.assertFalse(any(isinstance(h, logging.FileHandler) for h in logging.getLogger().handlers))
        d = tempfile.mkdtemp()
        try:
            path = r.start_log_file(d)
            self.assertEqual(r.start_log_file(d), path)                 # second call: same file
            self.assertEqual(len(os.listdir(d)), 1)
        finally:
            for h in [h for h in logging.getLogger().handlers if isinstance(h, logging.FileHandler)]:
                logging.getLogger().removeHandler(h)
                h.close()
            r.log_file_path = None


class TestModelCallSurvivesDroppedConnection(unittest.TestCase):
    """A dropped SSH tunnel must not use up a model call's attempts."""

    def test_waits_for_the_connection_to_return(self):
        import requests
        from spider_agent.agent import models
        ok = MagicMock()
        calls = [requests.exceptions.ConnectionError("refused")] * 5 + [ok]
        with patch.object(models.requests, "post", side_effect=calls) as post, \
                patch.object(models.time, "sleep") as sleep:
            self.assertIs(models._post_waiting_for_connection("http://x", {}), ok)
        self.assertEqual(post.call_count, 6)
        self.assertEqual(sleep.call_count, 5)

    def test_gives_up_after_the_wait_limit(self):
        import requests
        from spider_agent.agent import models
        clock = iter(range(0, 100000, 400))
        with patch.object(models.requests, "post", side_effect=requests.exceptions.ConnectionError("refused")), \
                patch.object(models.time, "sleep"), \
                patch.object(models.time, "time", side_effect=lambda: next(clock)), \
                patch.object(models, "VLLM_CONNECT_WAIT_SECONDS", 900.0):
            with self.assertRaises(requests.exceptions.ConnectionError):
                models._post_waiting_for_connection("http://x", {})

    def test_other_errors_are_raised_at_once(self):
        import requests
        from spider_agent.agent import models
        with patch.object(models.requests, "post", side_effect=requests.exceptions.ReadTimeout("slow")) as post, \
                patch.object(models.time, "sleep") as sleep:
            with self.assertRaises(requests.exceptions.ReadTimeout):
                models._post_waiting_for_connection("http://x", {})
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()


class TestRolloutInputCleanup(unittest.TestCase):
    """Database copies are removed from a rollout's folder after it is scored."""

    def _make(self):
        base = tempfile.mkdtemp()
        src, out = os.path.join(base, "src"), os.path.join(base, "out")
        os.makedirs(os.path.join(src, "schema")); os.makedirs(os.path.join(out, "schema"))
        for d in (src, out):
            with open(os.path.join(d, "db.sqlite"), "wb") as f:
                f.write(b"x" * 5000)
            with open(os.path.join(d, "schema", "t.json"), "w") as f:
                f.write("{}")
        with open(os.path.join(out, "result.csv"), "w") as f:
            f.write("a\n" * 3000)
        return base, src, out

    def test_large_copied_input_removed_and_agent_files_kept(self):
        import shutil
        import run_agemem_training as r
        base, src, out = self._make()
        try:
            freed = r.remove_copied_inputs(out, src, min_bytes=1000)
            self.assertEqual(freed, 5000)
            self.assertFalse(os.path.exists(os.path.join(out, "db.sqlite")))
            self.assertTrue(os.path.exists(os.path.join(out, "result.csv")))       # agent's file, large
            self.assertTrue(os.path.exists(os.path.join(out, "schema", "t.json")))  # small input
            self.assertTrue(os.path.exists(os.path.join(src, "db.sqlite")))        # source untouched
        finally:
            shutil.rmtree(base, ignore_errors=True)

    def test_zero_threshold_and_same_folder_remove_nothing(self):
        import shutil
        import run_agemem_training as r
        base, src, out = self._make()
        try:
            self.assertEqual(r.remove_copied_inputs(out, src, min_bytes=0), 0)
            self.assertEqual(r.remove_copied_inputs(src, src, min_bytes=1), 0)
            self.assertTrue(os.path.exists(os.path.join(out, "db.sqlite")))
            self.assertTrue(os.path.exists(os.path.join(src, "db.sqlite")))
        finally:
            shutil.rmtree(base, ignore_errors=True)


class TestTrainingRounds(unittest.TestCase):
    """--rounds / --eval_round repeat the task list; each round writes to its own folder."""

    def test_single_round_is_unchanged(self):
        import run_agemem_training as r
        tasks = [{"instance_id": "a"}, {"instance_id": "b"}]
        out = r.expand_rounds(tasks, 1, False)
        self.assertEqual(out, tasks)
        self.assertNotIn("_round", out[0])
        self.assertEqual(r.round_output_dir("/x", out[0]), "/x")

    def test_rounds_then_eval_round(self):
        import run_agemem_training as r
        tasks = [{"instance_id": "a"}, {"instance_id": "b"}]
        out = r.expand_rounds(tasks, 3, True)
        self.assertEqual([t["instance_id"] for t in out], ["a", "b"] * 4)
        self.assertEqual([t["_round"] for t in out], [1, 1, 2, 2, 3, 3, 4, 4])
        self.assertEqual([t["_train"] for t in out], [True] * 6 + [False] * 2)
        self.assertNotIn("_round", tasks[0])                       # input not modified
        self.assertEqual(r.round_output_dir("/x", out[5]), os.path.join("/x", "round3"))

    def test_eval_round_alone(self):
        import run_agemem_training as r
        out = r.expand_rounds([{"instance_id": "a"}], 1, True)
        self.assertEqual([(t["_round"], t["_train"]) for t in out], [(1, True), (2, False)])


if __name__ == "__main__":
    unittest.main()
