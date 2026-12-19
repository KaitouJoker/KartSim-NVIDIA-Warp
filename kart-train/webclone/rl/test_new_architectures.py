"""Unit tests for the 3 new policy architectures (`resmlp_82_silu`, `resmlp_82_twin`, `pro_137_gru_lite`)
and their benchmark registration in `gpu_matrix_benchmark.py`.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

import gpu_matrix_benchmark as bench

try:
    import torch
    import critic_viz
    import lora as lora_mod
    import model_registry as mr

    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False


class TestBenchmarkRegistration(unittest.TestCase):
    def test_benchmark_archs_include_three_new_models(self):
        self.assertEqual(len(bench.DEFAULT_ARCH_IDS), 9)
        self.assertEqual(
            bench.parse_arch_list("5-7"),
            ["pro_137_gru_lite", "resmlp_82_twin", "resmlp_82_silu"],
        )
        self.assertEqual(
            bench.parse_arch_list("pro_gru,resmlp_twin,resmlp"),
            ["pro_137_gru_lite", "resmlp_82_twin", "resmlp_82_silu"],
        )


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for model/LoRA/GRU tests")
class TestNewArchitectures(unittest.TestCase):
    NEW_ARCHS = ("resmlp_82_silu", "resmlp_82_twin", "pro_137_gru_lite")

    def test_build_shapes_checkpoint_and_critic_viz(self):
        torch.manual_seed(42)
        for arch in self.NEW_ARCHS:
            spec = mr.get_backbone(arch)
            pol = mr.build_policy(arch)
            n_params = sum(p.numel() for p in pol.parameters())
            self.assertGreater(n_params, 1_000_000, f"{arch} param count unexpectedly small: {n_params}")

            bsz = 4
            obs = torch.randn(bsz, spec.obs_dim)
            if spec.pro_obs:
                obs[:, 89:96] = 0.0
            act, logp, val = pol.act(obs, deterministic=False)
            self.assertEqual(tuple(act.shape), (bsz, 5))
            self.assertEqual(tuple(logp.shape), (bsz,))
            expected_vshape = (bsz, 2) if spec.twin_critic else (bsz,)
            self.assertEqual(tuple(val.shape), expected_vshape)

            lp2, ent, val2 = pol.evaluate(obs, act)
            self.assertEqual(tuple(lp2.shape), (bsz,))
            self.assertEqual(tuple(ent.shape), (bsz,))
            self.assertEqual(tuple(val2.shape), expected_vshape)
            self.assertTrue(torch.allclose(logp, lp2, atol=1e-5))

            with tempfile.TemporaryDirectory() as td:
                ckpt_path = Path(td) / f"{arch}.pt"
                torch.save({"policy": pol.state_dict()}, ckpt_path)
                loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                self.assertEqual(mr.infer_arch(loaded), arch)
                insp = mr.inspect_checkpoint(ckpt_path)
                self.assertEqual(insp["arch"], arch)
                self.assertEqual(insp["obsDim"], spec.obs_dim)

            cv = critic_viz.extract_critic_step(pol, obs[:1], None)
            self.assertIsInstance(cv["pred_value"], float)
            self.assertEqual(critic_viz.extract_policy_critic_meta(pol)["twin_critic"], spec.twin_critic)

    def test_lora_inject_and_merge_parity(self):
        torch.manual_seed(7)
        for arch in self.NEW_ARCHS:
            spec = mr.get_backbone(arch)
            base_pol = mr.build_policy(arch)
            obs = torch.randn(4, spec.obs_dim)
            if spec.pro_obs:
                obs[:, 89:96] = 0.0
            act, _, _ = base_pol.act(obs, deterministic=True)

            for scope in ("actor_only", "actor_and_heads"):
                p_lora = mr.build_policy(arch)
                p_lora.load_state_dict(base_pol.state_dict())
                cfg = lora_mod.LoRAConfig(rank=8, alpha=16.0, scope=scope)
                info = lora_mod.inject_lora(p_lora, cfg)
                self.assertGreater(len(info["adapted_modules"]), 0)

                with torch.no_grad():
                    lp_base, _, _ = base_pol.evaluate(obs, act)
                    lp_lora, _, _ = p_lora.evaluate(obs, act)
                    self.assertTrue(torch.allclose(lp_base, lp_lora, atol=1e-5))

                    for n, p in p_lora.named_parameters():
                        if "lora_B" in n:
                            p.fill_(0.02)
                    lp_mut, _, _ = p_lora.evaluate(obs, act)
                    merged_sd = lora_mod.export_merged_state_dict(p_lora)
                    p_merged = mr.build_policy(arch)
                    p_merged.load_state_dict(merged_sd)
                    lp_merged, _, _ = p_merged.evaluate(obs, act)
                    self.assertTrue(torch.allclose(lp_mut, lp_merged, atol=1e-5))

    def test_pro_137_gru_lite_done_reset_zero_leakage_and_cooldown(self):
        torch.manual_seed(123)
        gru_pol = mr.build_policy("pro_137_gru_lite")
        gru_pol.eval()
        bsz, seq_len = 3, 8
        obs_1 = torch.randn(bsz, seq_len, 137)
        obs_1[..., 89:96] = 0.0
        obs_2 = obs_1.clone()
        obs_2[1, :4, :] = torch.randn(4, 137) * 5.0
        obs_2[1, :4, 89:96] = 0.0

        h0_1 = torch.randn(2, bsz, 384)
        h0_2 = h0_1.clone()
        h0_2[:, 1, :] = torch.randn(2, 384) * 5.0

        act_seq = torch.zeros(bsz, seq_len, 5, dtype=torch.long)
        done_seq = torch.zeros(bsz, seq_len)
        done_seq[1, 3] = 1.0

        with torch.no_grad():
            lp1, ent1, val1 = gru_pol.evaluate_seq(obs_1, act_seq, h0_1, done_seq)
            lp2, ent2, val2 = gru_pol.evaluate_seq(obs_2, act_seq, h0_2, done_seq)

        self.assertEqual((lp1[1, 4:] - lp2[1, 4:]).abs().max().item(), 0.0)
        self.assertEqual((ent1[1, 4:] - ent2[1, 4:]).abs().max().item(), 0.0)
        self.assertEqual((val1[1, 4:] - val2[1, 4:]).abs().max().item(), 0.0)

        # Cooldown mask check: lock drift key (index 93 > 0)
        obs_cd = torch.zeros(4, 137)
        obs_cd[:, 93] = 0.5
        with torch.no_grad():
            h = gru_pol.init_hidden(4, "cpu")
            for _ in range(10):
                a_cd, _, _, h = gru_pol.act_step(obs_cd, h, deterministic=False)
                self.assertTrue((a_cd[:, 2] == 0).all())


if __name__ == "__main__":
    unittest.main()
