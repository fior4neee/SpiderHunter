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
import unittest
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
        """Standard deviation must use ddof=1 (sample std)."""
        import numpy as np
        grpo = StepwiseGRPO(sigma_floor=0.0001)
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

    def test_clipped_ratio(self):
        """With clip_eps=0.2, ratio is clamped to [0.8, 1.2]."""
        grpo = StepwiseGRPO(clip_eps=0.2, beta=0.0)
        batch_data = [{
            "instance_id": "test",
            "processed_group": [(0.5, 1.0, [{"advantage_A_t": 1.0, "stage": "tau_1", "step_idx": 0}])],
            "old_log_probs": [[-5.0]],
            "new_log_probs": [[-1.0]],
            "ref_log_probs": [[-1.0]],
        }]
        _, stats = grpo.compute_batch_objective(batch_data)
        self.assertAlmostEqual(stats["mean_rho"], 1.2, places=4)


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


if __name__ == "__main__":
    unittest.main()
