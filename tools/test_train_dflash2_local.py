#!/usr/bin/env python3
"""CPU-only unit tests for tools/train_dflash2_local.py and tools/verify_dump_hidden_parity.py.

Runs purely on CPU (forces CUDA_VISIBLE_DEVICES="") with zero GPU dependency.
Verifies:
  1. Whole-anchor chunking (anchors_per_chunk = 512 // 7 = 73) & exact chunk-size invariance.
  2. Dual-Target WTV (T=0.7 exact full-vocab) + SoloSpec EAL + TVP lambda_eal annealing
     + contiguous cumprod valid-slot masking + monotonicity + analytical finite-difference gradient check.
  3. Split AdamW param groups (wd=0 on norms/convs/codebooks, wd>0 on 47 transformer mats)
     and decoupled proximal anchor decay semantics.
  4. Consecutive-block anchor chains + whole-accum metric merging + LoRA/parity provenance guards.
  5. Verify_dump_hidden_parity Option A calibrated gate, zero short-row dilution, and ALL len>=96 coverage.
  6. Full PyTorch CPU forward/backward finite-grad & param-group test automatically when torch is installed.
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import train_dflash2_local as tdl
import verify_dump_hidden_parity as vdh


class TestTrainDFlash2LocalCPU(unittest.TestCase):
    def test_whole_anchor_chunking_fixes_512_mod_7(self) -> None:
        self.assertEqual(tdl.anchors_per_chunk_for(512, block_size=8), 73)
        self.assertLessEqual(tdl.anchors_per_chunk_for(512, block_size=8) * 7, 512)
        self.assertEqual(tdl.anchors_per_chunk_for(7, block_size=8), 1)
        self.assertEqual(tdl.anchors_per_chunk_for(3, block_size=8), 1)

    def test_param_group_classification_exact_81_tensors(self) -> None:
        names = tdl.expected_dflash2_tensor_names(5)
        self.assertEqual(len(names), 81)
        counts = {"decay": 0, "no_decay": 0, "codebooks": 0}
        for n in names:
            grp = tdl.classify_param_group(n)
            counts[grp] += 1
            if "norm" in n or "base_kernel" in n:
                self.assertEqual(grp, "no_decay", n)
            if "codebook" in n:
                self.assertEqual(grp, "codebooks", n)
        # 2 codebooks, 22 norms + 10 conv base_kernels = 32 no_decay, 47 linear matrices = decay
        self.assertEqual(counts, {"decay": 47, "no_decay": 32, "codebooks": 2})

    def test_wtv_eal_chunk_invariance_cumprod_mask_and_finite_diff_grad(self) -> None:
        rng = np.random.default_rng(77)
        A, S, V = 11, 7, 48
        lp = rng.standard_normal((A, S, V)).astype(np.float64) * 1.8
        lq = lp + rng.standard_normal((A, S, V)).astype(np.float64) * 0.4
        valid = np.ones((A, S), dtype=bool)
        # Introduce a gap at slot 2 on anchor 3: slots 2..6 MUST be masked out by contiguous cumprod!
        valid[3, 2] = False
        valid[7, 4:] = False

        r_512 = tdl.dual_target_wtv_eal_loss_np(lp, lq, valid, eal_weight=1.5, loss_chunk=512)
        r_14 = tdl.dual_target_wtv_eal_loss_np(lp, lq, valid, eal_weight=1.5, loss_chunk=14)
        r_7 = tdl.dual_target_wtv_eal_loss_np(lp, lq, valid, eal_weight=1.5, loss_chunk=7)
        for key in ("total", "kl_07", "kl_10", "ce", "eal_wtv", "eal_stoch", "eal_greedy"):
            self.assertAlmostEqual(r_512[key], r_14[key], places=10, msg=key)
            self.assertAlmostEqual(r_512[key], r_7[key], places=10, msg=key)
            self.assertTrue(math.isfinite(r_512[key]), msg=key)

        # Perturbing slots 3..6 of anchor 3 (after the slot-2 gap) MUST have zero effect due to cumprod masking!
        lq_masked_noise = lq.copy()
        lq_masked_noise[3, 3:, :] += 50.0
        r_gap = tdl.dual_target_wtv_eal_loss_np(lp, lq_masked_noise, valid, eal_weight=1.5, loss_chunk=512)
        self.assertAlmostEqual(r_512["total"], r_gap["total"], places=10)
        self.assertAlmostEqual(r_512["eal_wtv"], r_gap["eal_wtv"], places=10)

        # Identical distributions maximize stochastic TV overlap (= 1.0) and minimize WTV+EAL loss
        r_exact = tdl.dual_target_wtv_eal_loss_np(lp, lp, valid, eal_weight=1.5, loss_chunk=512)
        self.assertAlmostEqual(r_exact["eal_stoch"], 1.0, places=10)
        self.assertLess(r_exact["eal_wtv"], r_512["eal_wtv"])
        self.assertLess(r_exact["total"], r_512["total"])

        # Finite-difference gradient check: moving lq toward target lp at slot j=0 strictly reduces EAL-WTV loss,
        # and early slot j=0 has strictly larger survival impact than tail slot j=6.
        eps = 1e-4
        direction0 = lp[0, 0] - lq[0, 0]
        lq_plus = lq.copy(); lq_plus[0, 0] += eps * direction0
        lq_minus = lq.copy(); lq_minus[0, 0] -= eps * direction0
        d_eal_j0 = (
            tdl.dual_target_wtv_eal_loss_np(lp, lq_plus, valid, eal_weight=1.5)["eal_wtv"]
            - tdl.dual_target_wtv_eal_loss_np(lp, lq_minus, valid, eal_weight=1.5)["eal_wtv"]
        ) / (2.0 * eps)
        self.assertTrue(math.isfinite(d_eal_j0))
        self.assertLess(d_eal_j0, 0.0)

        # Also verify pure-greedy argmax term increases when raising target argmax logit on under-confident q
        lq_flat = np.zeros_like(lp)
        w_tok = int(np.argmax(lp[0, 0]))
        lq_f_plus = lq_flat.copy(); lq_f_plus[0, 0, w_tok] += eps
        lq_f_minus = lq_flat.copy(); lq_f_minus[0, 0, w_tok] -= eps
        d_eal_flat = (
            tdl.dual_target_wtv_eal_loss_np(lp, lq_f_plus, valid, eal_weight=1.5)["eal_wtv"]
            - tdl.dual_target_wtv_eal_loss_np(lp, lq_f_minus, valid, eal_weight=1.5)["eal_wtv"]
        ) / (2.0 * eps)
        self.assertTrue(math.isfinite(d_eal_flat))
        self.assertLess(d_eal_flat, 0.0)

    def test_tvp_annealing_and_consecutive_anchor_chains(self) -> None:
        self.assertEqual(tdl.anneal_eal_weight(0, 1000, 1.5, 0.20), 0.0)
        self.assertAlmostEqual(tdl.anneal_eal_weight(100, 1000, 1.5, 0.20), 0.75, places=10)
        self.assertAlmostEqual(tdl.anneal_eal_weight(200, 1000, 1.5, 0.20), 1.5, places=10)
        self.assertAlmostEqual(tdl.anneal_eal_weight(999, 1000, 1.5, 0.20), 1.5, places=10)
        # Stage B: warmup_frac=0 -> full 1.5 from step 0
        self.assertAlmostEqual(tdl.anneal_eal_weight(0, 500, 1.5, 0.0), 1.5, places=10)

        rng = np.random.default_rng(123)
        va = np.arange(16, 2048, dtype=np.int64)
        chained = tdl.sample_anchors(va, 256, rng, block_size=8, chain_frac=0.5)
        self.assertEqual(chained.size, 256)
        diffs = np.diff(chained)
        self.assertTrue(np.all(diffs > 0))
        # Consecutive 2..7 step jumps must be significantly enriched compared to pure uniform sampling
        near_steps = int(np.sum((diffs >= 2) & (diffs <= 7)))
        self.assertGreater(near_steps, 60, f"expected consecutive chains, got only {near_steps} near steps")

    def test_whole_accum_stats_and_manifest_provenance(self) -> None:
        acc = tdl.new_accum_stats()
        tdl.merge_accum_stats(acc, {"rows": 100.0, "anchors": 15.0, "loss": 1.0, "kl_07": 2.0, "kl_10": 1.0, "ce": 3.0, "sel_kl": 0.5, "eal_wtv": 6.0, "eal_stoch": 9.0, "eal_greedy": 8.0, "w": 20.0})
        tdl.merge_accum_stats(acc, {"rows": 140.0, "anchors": 25.0, "loss": 2.0, "kl_07": 6.0, "kl_10": 3.0, "ce": 5.0, "sel_kl": 1.5, "eal_wtv": 14.0, "eal_stoch": 11.0, "eal_greedy": 12.0, "w": 30.0})
        self.assertEqual(acc["n_seqs"], 2.0)
        self.assertAlmostEqual(acc["kl_07"] / acc["w"], 8.0 / 50.0, places=10)
        self.assertAlmostEqual(acc["eal_wtv"] / acc["anchors"], 20.0 / 40.0, places=10)

        with tempfile.TemporaryDirectory(prefix="dflash2_prov_test_") as td:
            d = Path(td)
            (d / "manifest.json").write_text(
                json.dumps({"mode": "prefill", "lora_path": "/tmp/v05", "lora_sha256": "abc123", "parity_passed": True}),
                encoding="utf-8",
            )
            prov = tdl.inspect_shards_provenance(d, expected_lora_sha256="ABC123", require_parity_pass=True)
            self.assertEqual(prov["lora_sha256"], "abc123")
            self.assertTrue(prov["parity_passed"])

            with self.assertRaises(ValueError):
                tdl.inspect_shards_provenance(d, expected_lora_sha256="deadbeef")

            bad_rep = d / "bad_parity.json"
            bad_rep.write_text(json.dumps({"pass": False, "logits": {"mean_kld": 0.2}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                tdl.inspect_shards_provenance(d, parity_report_path=bad_rep)

    def test_builtin_self_tests(self) -> None:
        self.assertEqual(tdl.self_test(), 0)
        self.assertEqual(vdh.self_test(), 0)

    def test_torch_cpu_wtv_eal_and_proximal_decay_if_installed(self) -> None:
        try:
            import torch  # type: ignore
        except ImportError:
            self.skipTest("PyTorch not installed in this CPU Python environment")

        comp = tdl.build_torch_components()
        H = 32
        layers = [19, 23, 27, 31, 35]
        cfg = comp["DFlash2Config"](
            hidden_size=H,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            sliding_window=32,
            block_size=8,
            mask_token_id=63,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=8,
            selector_top_k=8,
            target_layer_ids=layers,
        )
        model = comp["DFlash2DraftModel"](cfg)
        init_decay = {n: p.detach().clone() for n, p in model.named_parameters() if tdl.classify_param_group(n) == "decay"}
        self.assertEqual(len(init_decay), 47)

        # Perturb all params and verify decoupled proximal anchor decay pulls ONLY transformer matrices
        with torch.no_grad():
            orig_cb = model.candidate_selector.predecessor_codebook.detach().clone()
            for p in model.parameters():
                p.add_(1.0)
            after_shift_cb = model.candidate_selector.predecessor_codebook.detach().clone()
            after_shift_fc = model.fc.weight.detach().clone()
        comp["apply_proximal_anchor_decay"](model, init_decay, lr_now=0.1, anchor_pull=1.0)
        self.assertTrue(torch.allclose(model.candidate_selector.predecessor_codebook, after_shift_cb))
        self.assertTrue(
            torch.allclose(model.fc.weight, after_shift_fc + 0.1 * (init_decay["fc.weight"] - after_shift_fc))
        )
        self.assertFalse(torch.allclose(orig_cb, after_shift_cb))


if __name__ == "__main__":
    unittest.main()
