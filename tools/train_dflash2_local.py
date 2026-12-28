#!/usr/bin/env python3
"""Standalone Single-5090 B=8 DFlash2 NVFP4-QAT Trainer (Path B).

Loads contiguous sequential binary shards dumped by `extensa dump-hidden`
(W4A16 + deterministic NVFP4+Q6_32+LoRA taps & post-mixer final_hidden),
warm-starts from an existing drop-in B=8 DFlash2 checkpoint (`incoai` / `RadixArk`),
trains with Dual-Target WTV (T=0.7 exact full-vocab) + SoloSpec EAL + TVP annealing
+ soft selector KL (with 25% scheduled predecessor sampling) + consecutive-block anchor chains
+ split AdamW param groups + decoupled proximal anchor decay + BF16 autocast SDPA/linears
+ NVFP4 4/6 QAT STE + pre-QAT & QAT EMA + periodic/SIGTERM crash-save,
and exports drop-in 81-tensor BF16 `model.safetensors` + `config.json` checkpoints
(including an automatic pre-QAT EMA BF16 snapshot `ckpt-pre-qat` for live ABBA gating
and Stage B warm-start).

Loss (whole-anchor chunked, anchors_per_chunk = loss_chunk // 7 = 73 for B=8):
  L = sum_{j=0..6} w_j * [
      0.35 * (0.7^2) * KL(p_{T=0.7} || q_{T=0.7})
    + 0.15 * KL(p_{T=1.0} || q_{T=1.0})
    + 0.15 * CE(q_{T=1.0}, argmax p)
    + sel_weight * soft_selector_KL(S_j, p_{T=0.7}|top16)
  ] + lambda_eal(step) * L_EAL_WTV(p_{0.7}, q_{0.7}, q_{1.0})
  + decoupled proximal anchor decay on transformer matrices only (in torch.no_grad()).

Mixed-teacher runs (--allow-mixed-lora-base) weight each sequence's loss by its teacher's target share
(--lora-target-frac, default 0.70 LoRA / 0.30 base) normalized by the per-teacher train-split sequence
count (mean weight 1), so the realized gradient mix matches the target ratio instead of drifting with
per-teacher counts and mean lengths; realized per-teacher token/sequence/weighted-loss shares are logged
and stored in manifest.json. Optimizer/QAT step counters advance only when an optimizer step was actually
taken (skipped updates — zero contributing sequences or non-finite gradients — consume no step budget).

Usage:
  python3 tools/train_dflash2_local.py \\
      --shards-dir /path/to/dflash2-v05-cache \\
      --lm-head /path/to/dflash2-v05-cache/lm_head.bf16 \\
      --base-model /path/to/Qwen4-35B-A3B-NVFP4 \\
      --init-drafter /path/to/qwen4-35b-a3b-dflash2-incoai \\
      --out-dir /path/to/dflash2-v05-local

  # Self-test (runs full PyTorch STE/loss/81-tensor test if torch is installed,
  # or pure-NumPy shard + NVFP4 4/6 + WTV/EAL + param-group + provenance test otherwise):
  python3 tools/train_dflash2_local.py --self-test
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import shutil
import signal
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# ---------------------------------------------------------------------------
# EXTHID01 shard constants (must match include/extensa/models/qwen4_moe/hidden_dump.hpp)
# ---------------------------------------------------------------------------
SHARD_MAGIC = b"EXTHID01"
SHARD_VERSION = 1
SHARD_HEADER_FMT = "<8s4I8I3Q"
SHARD_HEADER_SIZE = struct.calcsize(SHARD_HEADER_FMT)
SEQ_HEADER_FMT = "<Q6I"
SEQ_HEADER_SIZE = struct.calcsize(SEQ_HEADER_FMT)
assert SHARD_HEADER_SIZE == 80 and SEQ_HEADER_SIZE == 32

FLAG_TAP_FP8 = 1 << 0
FLAG_PARITY_DECODE = 1 << 1
FLAG_FP4_TC = 1 << 2
FLAG_FP8_TC = 1 << 3
FLAG_DETERMINISTIC_PREFILL = 1 << 4

F64_ROPE_FROM = 262144  # dflash2_ops.cu: FP32 angles below 262144, FP64 from it on
FP8_E4M3_MAX = 448.0
NVFP4_ROW_DIV = 6.0 * 240.0  # src/ops/fp8_pack.cu:208 (rmax / 1440.0)


def _build_fp8_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = sign * (2.0 ** -6) * (mant / 8.0)
        elif exp == 15 and mant == 7:
            val = float("nan")
        else:
            val = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
        lut[b] = np.float32(val)
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()
# Sorted positive finite E4M3 grid (127 values: 0.0 .. 448.0) for exact NVFP4 group-scale rounding
FP8_E4M3_POS_GRID = np.unique(
    np.array([float(FP8_E4M3_LUT[b]) for b in range(127)], dtype=np.float32)
)  # 0x00..0x7E (0x7F is NaN)


def bf16_u16_to_f32_np(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16_np(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)


def expected_dflash2_tensor_names(num_layers: int = 5) -> list[str]:
    """Exact 81 tensor keys expected by Extensa's DFlash2Drafter::load (dflash2.cpp)."""
    names = [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ]
    for l in range(num_layers):
        p = f"layers.{l}."
        names.extend(
            [
                p + "input_layernorm.weight",
                p + "attention_conv.base_kernel",
                p + "attention_conv.kernel_projection.weight",
                p + "self_attn.q_proj.weight",
                p + "self_attn.k_proj.weight",
                p + "self_attn.v_proj.weight",
                p + "self_attn.o_proj.weight",
                p + "self_attn.q_norm.weight",
                p + "self_attn.k_norm.weight",
                p + "post_attention_layernorm.weight",
                p + "mlp_conv.base_kernel",
                p + "mlp_conv.kernel_projection.weight",
                p + "mlp.gate_proj.weight",
                p + "mlp.up_proj.weight",
                p + "mlp.down_proj.weight",
            ]
        )
    return names


def classify_param_group(name: str) -> str:
    """Split DFlash2 parameters into 3 optimizer groups to prevent codebook/norm decay tug-of-war.

    - "codebooks": selector predecessor/successor codebooks (127.1M params) -> weight_decay=0.0, scaled LR, no anchor pull.
    - "no_decay":  RMSNorm weights & conv base_kernels -> weight_decay=0.0, full LR, no anchor pull.
    - "decay":     47 transformer linear weight matrices -> weight_decay>0, full LR, decoupled proximal anchor decay.
    """
    if "predecessor_codebook" in name or "successor_codebook" in name:
        return "codebooks"
    if "norm" in name or "base_kernel" in name:
        return "no_decay"
    return "decay"


def anchors_per_chunk_for(loss_chunk: int, block_size: int = 8) -> int:
    """Whole-anchor chunk count so all (block_size - 1) slots of an anchor stay together.

    Fixes the 512 % 7 = 1 split-anchor bug: for B=8 and loss_chunk=512, returns 73 (<= 511 rows).
    """
    slots = max(1, int(block_size) - 1)
    return max(1, int(loss_chunk) // slots)


def anneal_eal_weight(step: int, total_steps: int, target_weight: float, warmup_frac: float = 0.20) -> float:
    """TVP linear annealing for lambda_eal: ramps 0.0 -> target_weight over first warmup_frac of steps."""
    if target_weight <= 0.0:
        return 0.0
    if warmup_frac <= 0.0:
        return float(target_weight)
    warmup_steps = max(1, int(round(max(1, total_steps) * warmup_frac)))
    return float(target_weight) * min(1.0, max(0.0, float(step)) / float(warmup_steps))


def sample_anchors(
    valid_anchors: np.ndarray,
    max_anchors: int,
    rng: np.random.Generator,
    block_size: int = 8,
    chain_frac: float = 0.5,
) -> np.ndarray:
    """Sample up to max_anchors valid anchors: chain_frac consecutive 2-4 step chains + uniform remainder.

    Consecutive chains [a, a+k1, a+k1+k2, ...] with stride k in [2, block_size - 1] simulate multi-round
    speculative advances without altering runtime MASK slot inputs (zero train-inference mismatch).
    """
    va = np.asarray(valid_anchors, dtype=np.int64)
    if va.size <= max_anchors:
        return np.sort(va)
    if chain_frac <= 0.0:
        return np.sort(rng.choice(va, size=max_anchors, replace=False))

    valid_set = set(int(x) for x in va.tolist())
    n_chain_target = min(max_anchors, max(0, int(round(max_anchors * min(1.0, chain_frac)))))
    selected: set[int] = set()
    max_step = max(2, int(block_size) - 1)
    attempts = 0
    max_attempts = max(64, n_chain_target * 6)
    while len(selected) < n_chain_target and attempts < max_attempts:
        attempts += 1
        cur = int(va[int(rng.integers(0, va.size))])
        if cur in selected:
            continue
        chain_len = int(rng.integers(2, 5))  # 2..4 step consecutive chain
        selected.add(cur)
        for _ in range(chain_len - 1):
            if len(selected) >= n_chain_target:
                break
            nxt = cur + int(rng.integers(2, max_step + 1))
            if nxt in valid_set and nxt not in selected:
                selected.add(nxt)
                cur = nxt
            else:
                break

    rem = max_anchors - len(selected)
    if rem > 0:
        pool = np.array([x for x in va.tolist() if x not in selected], dtype=np.int64)
        if pool.size > 0:
            take = min(rem, int(pool.size))
            extra = rng.choice(pool, size=take, replace=False)
            selected.update(int(x) for x in extra.tolist())
    return np.sort(np.fromiter(selected, dtype=np.int64, count=len(selected)))


def inspect_shards_provenance(
    shards_dir: Path,
    expected_lora_sha256: str | None = None,
    require_parity_pass: bool = False,
    parity_report_path: Path | None = None,
) -> dict[str, Any]:
    """Read and validate LoRA / Step-0 parity provenance from shard manifest.json and optional parity report."""
    manifest_path = shards_dir / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    lora_path = manifest.get("lora_path") or manifest.get("lora")
    lora_sha256 = manifest.get("lora_sha256")
    if expected_lora_sha256 is not None and lora_sha256 is None and manifest.get("lora_dir"):
        adapter = Path(manifest["lora_dir"]) / "adapter_model.safetensors"
        if adapter.is_file():
            digest = hashlib.sha256()
            with adapter.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    digest.update(chunk)
            lora_sha256 = digest.hexdigest()
    if expected_lora_sha256 is not None:
        if lora_sha256 is None:
            raise ValueError(
                f"{shards_dir}: --expect-lora-sha256={expected_lora_sha256} requested, "
                "but manifest.json has no lora_sha256 provenance field"
            )
        if str(lora_sha256).lower() != str(expected_lora_sha256).lower():
            raise ValueError(
                f"{shards_dir}: shard manifest lora_sha256={lora_sha256!r} != expected {expected_lora_sha256!r} "
                "(refusing to mix Stage A base and Stage B LoRA shards!)"
            )

    parity_report: dict[str, Any] | None = None
    parity_passed: bool | None = None
    if isinstance(manifest.get("parity_report"), dict):
        parity_report = manifest["parity_report"]
        if "pass" in parity_report:
            parity_passed = bool(parity_report["pass"])
    if "parity_passed" in manifest and parity_passed is None:
        parity_passed = bool(manifest["parity_passed"])

    if parity_report_path is not None:
        if not parity_report_path.is_file():
            raise FileNotFoundError(f"parity report not found: {parity_report_path}")
        ext_rep = json.loads(parity_report_path.read_text(encoding="utf-8"))
        if not isinstance(ext_rep, dict) or "pass" not in ext_rep:
            raise ValueError(f"{parity_report_path}: invalid parity report JSON (missing 'pass' field)")
        if not bool(ext_rep["pass"]):
            raise ValueError(f"{parity_report_path}: Step-0 parity report FAILED (pass=False); refusing to train")
        if expected_lora_sha256 is not None and isinstance(ext_rep.get("provenance"), dict):
            for side, prov in ext_rep["provenance"].items():
                got = (prov or {}).get("lora_sha256")
                if str(got).lower() != str(expected_lora_sha256).lower():
                    raise ValueError(f"{parity_report_path}: parity receipt {side} lora_sha256={got!r} != expected "
                                     f"{expected_lora_sha256!r} (receipt is for a different adapter)")
        parity_report = ext_rep
        parity_passed = True

    if require_parity_pass and parity_passed is not True:
        raise ValueError(
            f"{shards_dir}: --require-parity-receipt set, but no passing Step-0 parity receipt was found "
            "(embed in manifest.json or pass --parity-report FILE)"
        )

    return {
        "shards_manifest_path": str(manifest_path) if manifest_path.is_file() else None,
        "shards_mode": manifest.get("mode"),
        "lora_path": lora_path,
        "lora_sha256": lora_sha256,
        "parity_passed": parity_passed,
        "parity_report_path": str(parity_report_path) if parity_report_path is not None else None,
        "parity_kld_mean": (
            parity_report.get("logits", {}).get("mean_kld") if isinstance(parity_report, dict) else None
        ),
        "parity_gate_mode": parity_report.get("kld_gate_mode") if isinstance(parity_report, dict) else None,
    }


def new_accum_stats() -> dict[str, float]:
    return {
        "rows": 0.0,
        "anchors": 0.0,
        "loss": 0.0,
        "kl_07": 0.0,
        "kl_10": 0.0,
        "ce": 0.0,
        "sel_kl": 0.0,
        "eal_wtv": 0.0,
        "eal_stoch": 0.0,
        "eal_greedy": 0.0,
        "w": 0.0,
        "n_seqs": 0.0,
    }


def merge_accum_stats(acc: dict[str, float], st: dict[str, float]) -> None:
    for k in ("rows", "anchors", "loss", "kl_07", "kl_10", "ce", "sel_kl", "eal_wtv", "eal_stoch", "eal_greedy", "w"):
        acc[k] += float(st.get(k, 0.0))
    if st.get("rows", 0.0) > 0.0:
        acc["n_seqs"] += 1.0


# ---------------------------------------------------------------------------
# Pure-NumPy reference NVFP4 4/6 quantizer matching src/ops/fp8_pack.cu:153-259
# ---------------------------------------------------------------------------
def _round_pos_to_fp8_e4m3_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(np.asarray(x, dtype=np.float32), 0.0, FP8_E4M3_MAX)
    idx = np.searchsorted(FP8_E4M3_POS_GRID, x_c)
    idx_hi = np.minimum(idx, len(FP8_E4M3_POS_GRID) - 1)
    idx_lo = np.maximum(idx - 1, 0)
    d_hi = np.abs(FP8_E4M3_POS_GRID[idx_hi] - x_c)
    d_lo = np.abs(x_c - FP8_E4M3_POS_GRID[idx_lo])
    # Ties round to nearest even index (IEEE round-to-nearest-even)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    return np.where(choose_hi, FP8_E4M3_POS_GRID[idx_hi], FP8_E4M3_POS_GRID[idx_lo]).astype(np.float32)


def _quantize_e2m1_np(x: np.ndarray) -> np.ndarray:
    """Exact match to f32_to_e2m1_nibble in src/ops/fp8_pack.cu:154-169."""
    ax = np.abs(x)
    mag = np.where(
        ax < 0.25,
        0.0,
        np.where(
            ax < 0.75,
            0.5,
            np.where(
                ax < 1.25,
                1.0,
                np.where(
                    ax < 1.75,
                    1.5,
                    np.where(ax < 2.50, 2.0, np.where(ax < 3.50, 3.0, np.where(ax < 5.00, 4.0, 6.0))),
                ),
            ),
        ),
    ).astype(np.float32)
    return np.where(x < 0.0, -mag, mag).astype(np.float32)


def quantize_nvfp4_46_np(w_f32: np.ndarray) -> np.ndarray:
    """Exact NumPy dequantized output of Extensa's quantize_bf16_to_nvfp4_46(w)."""
    rows, cols = w_f32.shape
    assert cols % 16 == 0, f"NVFP4 requires cols % 16 == 0, got {cols}"
    w_bf16 = bf16_u16_to_f32_np(f32_to_bf16_u16_np(w_f32))
    rmax = np.max(np.abs(w_bf16), axis=-1, keepdims=True)
    rscale = np.where(rmax > 0.0, np.maximum(rmax / np.float32(NVFP4_ROW_DIV), np.float32(1e-30)), np.float32(1.0))
    inv_rscale = np.where(rmax > 0.0, np.float32(1.0) / rscale, np.float32(0.0))
    v = (w_bf16 * inv_rscale).reshape(rows, cols // 16, 16)
    gamax = np.max(np.abs(v), axis=-1, keepdims=True)

    s6 = _round_pos_to_fp8_e4m3_np(gamax / np.float32(6.0))
    s4 = _round_pos_to_fp8_e4m3_np(gamax / np.float32(4.0))
    inv6 = np.where(s6 > 0.0, np.float32(1.0) / np.where(s6 > 0.0, s6, np.float32(1.0)), np.float32(0.0))
    inv4 = np.where(s4 > 0.0, np.float32(1.0) / np.where(s4 > 0.0, s4, np.float32(1.0)), np.float32(0.0))

    q6 = _quantize_e2m1_np(v * inv6) * s6
    q4 = _quantize_e2m1_np(v * inv4) * s4
    mse6 = np.sum((q6 - v) ** 2, axis=-1, keepdims=True)
    mse4 = np.sum((q4 - v) ** 2, axis=-1, keepdims=True)
    use4 = (s4 > 0.0) & (mse4 < mse6)
    out = np.where(gamax == 0.0, np.float32(0.0), np.where(use4, q4, q6))
    return (out.reshape(rows, cols) * rscale).astype(np.float32)


# ---------------------------------------------------------------------------
# Sequential shard streaming reader (EXTHID01)
# ---------------------------------------------------------------------------
@dataclass
class ShardSequence:
    seq_id: int
    seq_len: int
    tap_span_start: int
    tap_span_len: int
    num_scored: int
    token_ids: np.ndarray        # [seq_len] int32
    scored_mask: np.ndarray      # [seq_len] uint8
    taps_f32: np.ndarray | None  # [tap_span_len, num_taps * hidden_size] float32 (None: raw taps below)
    final_hidden_f32: np.ndarray # [num_scored, hidden_size] float32
    tap_layers: list[int]
    # Raw on-disk taps, decoded on the training device (4x less host RAM / PCIe than float32):
    taps_raw: np.ndarray | None = None    # [tap_span_len, num_taps, hidden] uint8 (FP8 E4M3) or uint16 (BF16)
    tap_scales: np.ndarray | None = None  # [tap_span_len, num_taps] float32 row scales (FP8 only)
    tap_fp8: bool = False


def list_shard_files(shards_dir: Path) -> list[Path]:
    manifest = shards_dir / "manifest.json"
    if manifest.is_file():
        m = json.loads(manifest.read_text(encoding="utf-8"))
        return [shards_dir / s["file"] for s in m["shards"]]
    if shards_dir.is_file():
        return [shards_dir]
    files = sorted(shards_dir.glob("shard_*.bin"))
    if not files:
        raise FileNotFoundError(f"no shard_*.bin files found in {shards_dir}")
    return files


def validate_training_shard_header(
    shard_path: Path, flags: int, tap_layers: list[int], expected_layers: list[int] | None
) -> None:
    """Training shards must be deterministic GPU-prefill dumps whose taps match the drafter exactly."""
    if flags & FLAG_FP4_TC:
        raise ValueError(f"{shard_path}: refusing W4A4 FP4-TC shard (FLAG_FP4_TC=1)")
    if flags & FLAG_PARITY_DECODE:
        raise ValueError(f"{shard_path}: refusing --parity-decode reference shard for training")
    if not flags & FLAG_DETERMINISTIC_PREFILL:
        raise ValueError(f"{shard_path}: refusing nondeterministic prefill shard (FLAG_DETERMINISTIC_PREFILL=0)")
    if expected_layers is not None and list(tap_layers) != list(expected_layers):
        raise ValueError(
            f"{shard_path}: tap layers {list(tap_layers)} do not match drafter target_layer_ids {list(expected_layers)}"
        )


def iter_shard_sequences(shard_path: Path, expected_layers: list[int] | None = None) -> Iterator[ShardSequence]:
    with shard_path.open("rb") as fh:
        raw_hdr = fh.read(SHARD_HEADER_SIZE)
        if len(raw_hdr) != SHARD_HEADER_SIZE:
            raise ValueError(f"{shard_path}: truncated header")
        u = struct.unpack(SHARD_HEADER_FMT, raw_hdr)
        if u[0] != SHARD_MAGIC or u[1] != SHARD_VERSION:
            raise ValueError(f"{shard_path}: invalid magic/version {u[0]!r}/{u[1]}")
        flags, hidden_size, num_taps = u[2], u[3], u[4]
        tap_layers = list(u[5 : 5 + num_taps])
        validate_training_shard_header(shard_path, flags, tap_layers, expected_layers)
        num_sequences = u[13]
        tap_fp8 = bool(flags & FLAG_TAP_FP8)

        for _ in range(num_sequences):
            raw_sh = fh.read(SEQ_HEADER_SIZE)
            if len(raw_sh) != SEQ_HEADER_SIZE:
                raise ValueError(f"{shard_path}: truncated sequence header")
            seq_id, seq_len, tap_start, tap_len, num_scored, _, _ = struct.unpack(SEQ_HEADER_FMT, raw_sh)
            toks = np.frombuffer(fh.read(seq_len * 4), dtype="<i4").copy()
            mask = np.frombuffer(fh.read(seq_len), dtype=np.uint8).copy()
            if tap_fp8:
                q_fp8 = np.frombuffer(fh.read(tap_len * num_taps * hidden_size), dtype=np.uint8)
                sc = np.frombuffer(fh.read(tap_len * num_taps * 4), dtype="<f4")
                taps = (
                    FP8_E4M3_LUT[q_fp8].reshape(tap_len, num_taps, hidden_size) * sc.reshape(tap_len, num_taps, 1)
                ).reshape(tap_len, num_taps * hidden_size)
            else:
                raw_bf16 = np.frombuffer(fh.read(tap_len * num_taps * hidden_size * 2), dtype="<u2")
                taps = bf16_u16_to_f32_np(raw_bf16).reshape(tap_len, num_taps * hidden_size)
            raw_hid = np.frombuffer(fh.read(num_scored * hidden_size * 2), dtype="<u2")
            hid = bf16_u16_to_f32_np(raw_hid).reshape(num_scored, hidden_size)
            yield ShardSequence(
                seq_id=seq_id,
                seq_len=seq_len,
                tap_span_start=tap_start,
                tap_span_len=tap_len,
                num_scored=num_scored,
                token_ids=toks,
                scored_mask=mask,
                taps_f32=taps,
                final_hidden_f32=hid,
                tap_layers=tap_layers,
            )


# ---------------------------------------------------------------------------
# Pure-NumPy multi-temperature distillation loss helper (used for CPU self-test)
# ---------------------------------------------------------------------------
def multi_temp_distill_loss_np(
    logits_p: np.ndarray,
    logits_q: np.ndarray,
    sel_scores: np.ndarray,
    cand_indices: np.ndarray,
    sel_weight: float = 1.0,
) -> dict[str, float]:
    """Exact NumPy reference for:
    0.45 * 0.7^2 * KL(p_{0.7} || q_{0.7}) + 0.30 * KL(p_{1.0} || q_{1.0}) + 0.25 * CE(q, argmax p) + sel_w * soft_sel_KL
    """
    def log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        z = x - m
        return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))

    lp = logits_p.astype(np.float64)
    lq = logits_q.astype(np.float64)
    logp_10 = log_softmax(lp)
    p_10 = np.exp(logp_10)
    logq_10 = log_softmax(lq)
    logp_07 = log_softmax(lp / 0.7)
    p_07 = np.exp(logp_07)
    logq_07 = log_softmax(lq / 0.7)

    kl_07 = np.sum(p_07 * (logp_07 - logq_07), axis=-1) * (0.7 * 0.7)
    kl_10 = np.sum(p_10 * (logp_10 - logq_10), axis=-1)
    lab = np.argmax(lp, axis=-1)
    ce = -logq_10[np.arange(lp.shape[0]), lab]

    rows = np.arange(lp.shape[0])[:, None]
    p_cand_raw = p_07[rows, cand_indices]
    cand_mass = np.sum(p_cand_raw, axis=-1, keepdims=True)
    has_mass = (cand_mass[:, 0] > 1e-6).astype(np.float64)
    p_cand = p_cand_raw / np.maximum(cand_mass, 1e-12)
    log_sel = log_softmax(sel_scores.astype(np.float64) / 0.7)
    sel_kl = np.sum(p_cand * (np.log(np.maximum(p_cand, 1e-12)) - log_sel), axis=-1) * has_mass * (0.7 * 0.7)

    total = 0.45 * kl_07 + 0.30 * kl_10 + 0.25 * ce + sel_weight * sel_kl
    return {
        "total": float(np.mean(total)),
        "kl_07": float(np.mean(kl_07)),
        "kl_10": float(np.mean(kl_10)),
        "ce": float(np.mean(ce)),
        "sel_kl": float(np.mean(sel_kl)),
    }


def dual_target_wtv_eal_loss_np(
    logits_p: np.ndarray,
    logits_q: np.ndarray,
    valid_mask: np.ndarray,
    gamma: float = 7.0,
    eal_weight: float = 1.5,
    loss_chunk: int = 512,
) -> dict[str, float]:
    """Exact NumPy reference for whole-anchor-chunked Dual-Target WTV (T=0.7) + SoloSpec EAL + KL/CE.

    Inputs:
      logits_p:   [A, S, V] target logits (S = block_size - 1 = 7)
      logits_q:   [A, S, V] drafter logits
      valid_mask: [A, S] bool valid slots (enforced contiguous prefix via cumprod)
    """
    def log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        z = x - m
        return z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))

    A, S, _ = logits_p.shape
    cum_valid = np.cumprod(valid_mask.astype(np.int32), axis=1).astype(np.float64)
    valid_len = np.sum(cum_valid, axis=1)
    total_valid_anchors = max(1, int(np.sum(valid_len > 0.0)))
    slot_decay = np.exp(-np.arange(S, dtype=np.float64) / float(gamma))[None, :]
    weight = slot_decay * cum_valid
    total_w = max(1.0, float(np.sum(weight)))

    ap_chunk = anchors_per_chunk_for(loss_chunk, S + 1)
    kl_07_sum = kl_10_sum = ce_sum = eal_wtv_sum = eal_s_sum = eal_g_sum = 0.0
    for a0 in range(0, A, ap_chunk):
        a1 = min(A, a0 + ap_chunk)
        cv = cum_valid[a0:a1]
        vl = valid_len[a0:a1]
        has_v = (vl > 0.0).astype(np.float64)
        lp = logits_p[a0:a1].astype(np.float64)
        lq = logits_q[a0:a1].astype(np.float64)
        logp_10 = log_softmax(lp)
        p_10 = np.exp(logp_10)
        logp_07 = log_softmax(lp / 0.7)
        p_07 = np.exp(logp_07)
        logq_10 = log_softmax(lq)
        logq_07 = log_softmax(lq / 0.7)
        q_07 = np.exp(logq_07)

        kl_07 = np.sum(p_07 * (logp_07 - logq_07), axis=-1) * (0.7 * 0.7)
        kl_10 = np.sum(p_10 * (logp_10 - logq_10), axis=-1)
        lab = np.argmax(lp, axis=-1)
        a_idx = np.arange(a1 - a0)[:, None]
        s_idx = np.arange(S)[None, :]
        ce = -logq_10[a_idx, s_idx, lab]

        alpha_s = np.clip(np.sum(np.minimum(p_07, q_07), axis=-1), 0.0, 1.0)
        alpha_g = np.clip(np.exp(logq_10[a_idx, s_idx, lab]), 0.0, 1.0)

        a_s_safe = np.where(cv > 0.0, alpha_s, 1.0)
        a_g_safe = np.where(cv > 0.0, alpha_g, 1.0)
        surv_s = np.cumprod(a_s_safe, axis=1) * cv
        surv_g = np.cumprod(a_g_safe, axis=1) * cv
        eal_s = np.sum(surv_s, axis=1) / np.maximum(vl, 1.0)
        eal_g = np.sum(surv_g, axis=1) / np.maximum(vl, 1.0)
        eal_dual = 0.65 * eal_s + 0.35 * eal_g
        eal_wtv = (1.0 - eal_dual) * has_v

        wt = weight[a0:a1]
        kl_07_sum += float(np.sum(wt * kl_07))
        kl_10_sum += float(np.sum(wt * kl_10))
        ce_sum += float(np.sum(wt * ce))
        eal_wtv_sum += float(np.sum(eal_wtv))
        eal_s_sum += float(np.sum(eal_s * has_v))
        eal_g_sum += float(np.sum(eal_g * has_v))

    token_term = (0.35 * kl_07_sum + 0.15 * kl_10_sum + 0.15 * ce_sum) / total_w
    eal_term = eal_wtv_sum / float(total_valid_anchors)
    return {
        "total": float(token_term + eal_weight * eal_term),
        "kl_07": float(kl_07_sum / total_w),
        "kl_10": float(kl_10_sum / total_w),
        "ce": float(ce_sum / total_w),
        "eal_wtv": float(eal_term),
        "eal_stoch": float(eal_s_sum / float(total_valid_anchors)),
        "eal_greedy": float(eal_g_sum / float(total_valid_anchors)),
        "anchors_per_chunk": float(ap_chunk),
    }


# ---------------------------------------------------------------------------
# PyTorch DFlash2 Model + Exact NVFP4 4/6 QAT STE + EMA + Single-5090 Trainer
# ---------------------------------------------------------------------------
def _import_torch():
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    return torch, nn, F


def build_torch_components():
    torch, nn, F = _import_torch()

    _POS_GRID_CACHE: dict[torch.device, torch.Tensor] = {}

    def _pos_grid_on(device: torch.device) -> torch.Tensor:
        g = _POS_GRID_CACHE.get(device)
        if g is None:
            g = torch.from_numpy(FP8_E4M3_POS_GRID).to(device=device, dtype=torch.float32)
            _POS_GRID_CACHE[device] = g
        return g

    def round_pos_to_fp8_e4m3_torch(x: torch.Tensor) -> torch.Tensor:
        x_c = x.float().clamp(0.0, FP8_E4M3_MAX)
        # Prefer native torch.float8_e4m3fn when supported (exact IEEE/CUDA E4M3 round-to-nearest-even!)
        if hasattr(torch, "float8_e4m3fn"):
            try:
                return x_c.to(torch.float8_e4m3fn).float()
            except Exception:
                pass
        grid = _pos_grid_on(x_c.device)
        idx = torch.searchsorted(grid, x_c)
        idx_hi = idx.clamp(max=grid.numel() - 1)
        idx_lo = (idx - 1).clamp(min=0)
        d_hi = (grid[idx_hi] - x_c).abs()
        d_lo = (x_c - grid[idx_lo]).abs()
        choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
        return torch.where(choose_hi, grid[idx_hi], grid[idx_lo])

    def quantize_e2m1_torch(x: torch.Tensor) -> torch.Tensor:
        ax = x.abs()
        mag = torch.zeros_like(ax)
        mag = torch.where(ax >= 0.25, torch.full_like(ax, 0.5), mag)
        mag = torch.where(ax >= 0.75, torch.full_like(ax, 1.0), mag)
        mag = torch.where(ax >= 1.25, torch.full_like(ax, 1.5), mag)
        mag = torch.where(ax >= 1.75, torch.full_like(ax, 2.0), mag)
        mag = torch.where(ax >= 2.50, torch.full_like(ax, 3.0), mag)
        mag = torch.where(ax >= 3.50, torch.full_like(ax, 4.0), mag)
        mag = torch.where(ax >= 5.00, torch.full_like(ax, 6.0), mag)
        return torch.where(x < 0.0, -mag, mag)

    def nvfp4_46_fake_quant_ste(w: torch.Tensor) -> torch.Tensor:
        """Exact STE matching src/ops/fp8_pack.cu:bf16_to_nvfp4_46_kernel."""
        rows, cols = w.shape
        if (cols & 15) != 0:
            return w.float()
        with torch.no_grad():
            w_bf16 = w.to(torch.bfloat16).float()
            rmax = w_bf16.abs().amax(dim=-1, keepdim=True)
            rscale = torch.where(rmax > 0.0, (rmax / NVFP4_ROW_DIV).clamp(min=1e-30), torch.ones_like(rmax))
            inv_rscale = torch.where(rmax > 0.0, 1.0 / rscale, torch.zeros_like(rmax))
            v = (w_bf16 * inv_rscale).view(rows, cols // 16, 16)
            gamax = v.abs().amax(dim=-1, keepdim=True)

            s6 = round_pos_to_fp8_e4m3_torch(gamax / 6.0)
            s4 = round_pos_to_fp8_e4m3_torch(gamax / 4.0)
            inv6 = torch.where(s6 > 0.0, 1.0 / s6.clamp(min=1e-30), torch.zeros_like(s6))
            inv4 = torch.where(s4 > 0.0, 1.0 / s4.clamp(min=1e-30), torch.zeros_like(s4))

            q6 = quantize_e2m1_torch(v * inv6) * s6
            q4 = quantize_e2m1_torch(v * inv4) * s4
            mse6 = (q6 - v).square().sum(dim=-1, keepdim=True)
            mse4 = (q4 - v).square().sum(dim=-1, keepdim=True)
            use4 = (s4 > 0.0) & (mse4 < mse6)
            q_out = torch.where(gamax == 0.0, torch.zeros_like(q6), torch.where(use4, q4, q6))
            q_out = q_out.view(rows, cols) * rscale
        wf = w.float()
        return wf + (q_out - wf).detach()

    @dataclass
    class DFlash2Config:
        hidden_size: int = 2048
        intermediate_size: int = 6144
        num_hidden_layers: int = 5
        num_attention_heads: int = 16
        num_key_value_heads: int = 2
        head_dim: int = 128
        vocab_size: int = 248320
        rms_norm_eps: float = 1e-6
        rope_theta: float = 1e7
        sliding_window: int = 2048
        is_causal: bool = True
        block_size: int = 8
        mask_token_id: int = 248077
        conv_kernel_size: int = 2
        conv_group_size: int = 16
        selector_rank: int = 256
        selector_top_k: int = 16
        target_layer_ids: list[int] | None = None

        def __post_init__(self):
            if self.target_layer_ids is None:
                self.target_layer_ids = [19, 23, 27, 31, 35]
            assert self.block_size == 8, f"v1.0.0 trainer is strictly B=8 drop-in (got block_size={self.block_size})"
            assert self.conv_kernel_size == 2 and self.hidden_size % self.conv_group_size == 0

        @classmethod
        def from_dir(cls, path: Path) -> "DFlash2Config":
            c = json.loads((path / "config.json").read_text(encoding="utf-8"))
            d = c["dflash_config"]
            return cls(
                hidden_size=c["hidden_size"],
                intermediate_size=c["intermediate_size"],
                num_hidden_layers=c["num_hidden_layers"],
                num_attention_heads=c["num_attention_heads"],
                num_key_value_heads=c["num_key_value_heads"],
                head_dim=c["head_dim"],
                vocab_size=c["vocab_size"],
                rms_norm_eps=c["rms_norm_eps"],
                rope_theta=c["rope_theta"],
                sliding_window=c["sliding_window"],
                is_causal=c["is_causal"],
                block_size=d["block_size"],
                mask_token_id=d["mask_token_id"],
                conv_kernel_size=d["conv_kernel_size"],
                conv_group_size=d["conv_group_size"],
                selector_rank=d["selector_rank"],
                selector_top_k=d["selector_top_k"],
                target_layer_ids=list(d["target_layer_ids"]),
            )

    def _cuda_autocast_bf16_active(x: torch.Tensor) -> bool:
        if not x.is_cuda:
            return False
        try:
            return bool(torch.is_autocast_enabled("cuda"))
        except TypeError:
            return bool(torch.is_autocast_enabled())

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps) * self.weight.float()

    class QatLinear(nn.Linear):
        def __init__(self, in_features: int, out_features: int):
            super().__init__(in_features, out_features, bias=False)
            self.qat_enabled = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w = nvfp4_46_fake_quant_ste(self.weight) if self.qat_enabled else self.weight
            if _cuda_autocast_bf16_active(x):
                return F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16))
            return F.linear(x.float(), w.float())

    class DynamicConv(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.group = cfg.conv_group_size
            self.groups = cfg.hidden_size // cfg.conv_group_size
            self.base_kernel = nn.Parameter(torch.zeros(2, 2, cfg.hidden_size))
            self.kernel_projection = QatLinear(cfg.hidden_size, 4 * self.groups)

        def kernels(self, xn: torch.Tensor):
            dyn = self.kernel_projection(xn).float().unflatten(-1, (2, 2, self.groups))
            k = self.base_kernel.float() + dyn.repeat_interleave(self.group, dim=-1)
            return k[..., 0, :, :], k[..., 1, :, :]

        @staticmethod
        def apply_kernel(z: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
            zf = z.float()
            prev = F.pad(zf[..., :-1, :], (0, 0, 1, 0))
            return k[..., 0, :] * zf + k[..., 1, :] * prev

    def rope_cos_sin(pos: torch.Tensor, head_dim: int, theta: float):
        inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64, device=pos.device) / head_dim)
        ang = pos.float()[:, None] * inv.float()[None]
        c, s = ang.cos(), ang.sin()
        far = pos.abs() >= F64_ROPE_FROM
        if bool(far.any()):
            a64 = pos.double()[:, None] * inv[None]
            c = torch.where(far[:, None], a64.cos().float(), c)
            s = torch.where(far[:, None], a64.sin().float(), s)
        return c, s

    def apply_rope(x: torch.Tensor, cs):
        c, s = cs[0][:, None], cs[1][:, None]
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * c - b * s, a * s + b * c), dim=-1)

    class Attention(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            h, hd = cfg.hidden_size, cfg.head_dim
            self.nq, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, hd
            self.q_proj = QatLinear(h, self.nq * hd)
            self.k_proj = QatLinear(h, self.nkv * hd)
            self.v_proj = QatLinear(h, self.nkv * hd)
            self.o_proj = QatLinear(self.nq * hd, h)
            self.q_norm = RMSNorm(hd, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(hd, cfg.rms_norm_eps)

        def kv(self, x: torch.Tensor, cs):
            k = self.k_norm(self.k_proj(x).view(-1, self.nkv, self.hd))
            return apply_rope(k, cs), self.v_proj(x).float().view(-1, self.nkv, self.hd)

        def forward(self, h: torch.Tensor, cs, ctx_k: torch.Tensor, ctx_v: torch.Tensor, mask: torch.Tensor):
            q = apply_rope(self.q_norm(self.q_proj(h).view(-1, self.nq, self.hd)), cs)
            k, v = self.kv(h, cs)
            k, v = torch.cat((ctx_k, k), dim=0), torch.cat((ctx_v, v), dim=0)
            rep = self.nq // self.nkv
            q_t = q.transpose(0, 1)[None]
            k_e = k.transpose(0, 1).repeat_interleave(rep, dim=0)[None]
            v_e = v.transpose(0, 1).repeat_interleave(rep, dim=0)[None]
            if _cuda_autocast_bf16_active(q_t):
                q_t = q_t.to(torch.bfloat16)
                k_e = k_e.to(torch.bfloat16)
                v_e = v_e.to(torch.bfloat16)
            o = F.scaled_dot_product_attention(q_t, k_e, v_e, attn_mask=mask[None, None])
            return self.o_proj(o[0].transpose(0, 1).flatten(1))

    class MLP(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.gate_proj = QatLinear(cfg.hidden_size, cfg.intermediate_size)
            self.up_proj = QatLinear(cfg.hidden_size, cfg.intermediate_size)
            self.down_proj = QatLinear(cfg.intermediate_size, cfg.hidden_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class DecoderLayer(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.attention_conv = DynamicConv(cfg)
            self.self_attn = Attention(cfg)
            self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.mlp_conv = DynamicConv(cfg)
            self.mlp = MLP(cfg)

        def forward(self, x: torch.Tensor, cs, ctx_k: torch.Tensor, ctx_v: torch.Tensor, mask: torch.Tensor):
            xn = self.input_layernorm(x)
            pre, post = self.attention_conv.kernels(xn)
            h = DynamicConv.apply_kernel(xn, pre)
            h = self.self_attn(h.flatten(0, 1), cs, ctx_k, ctx_v, mask).view_as(x)
            x = x + DynamicConv.apply_kernel(h, post)
            xn = self.post_attention_layernorm(x)
            pre, post = self.mlp_conv.kernels(xn)
            return x + DynamicConv.apply_kernel(self.mlp(DynamicConv.apply_kernel(xn, pre)), post)

    class CandidateSelector(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.hidden_projection = QatLinear(cfg.hidden_size, cfg.selector_rank)
            self.predecessor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))
            self.successor_codebook = nn.Parameter(torch.zeros(cfg.vocab_size, cfg.selector_rank))

        def score(self, cand_ids: torch.Tensor, unary: torch.Tensor, hidden: torch.Tensor, prev_ids: torch.Tensor):
            ctx = F.embedding(prev_ids, self.predecessor_codebook).float() * self.hidden_projection(hidden).float()
            succ = F.embedding(cand_ids, self.successor_codebook).float()
            return unary.float() + torch.einsum("nr,nkr->nk", ctx, succ)

    class DFlash2DraftModel(nn.Module):
        def __init__(self, cfg: DFlash2Config):
            super().__init__()
            self.cfg = cfg
            self.fc = QatLinear(cfg.hidden_size * len(cfg.target_layer_ids), cfg.hidden_size)
            self.hidden_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
            self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
            self.candidate_selector = CandidateSelector(cfg)

        def set_nvfp4_qat(self, enabled: bool, skip_sensitive: bool = False) -> int:
            n = 0
            for name, mod in self.named_modules():
                if isinstance(mod, QatLinear):
                    if skip_sensitive and ("candidate_selector" in name or "kernel_projection" in name):
                        mod.qat_enabled = False
                    else:
                        mod.qat_enabled = enabled
                        if enabled:
                            n += 1
            return n

        def encode_context(self, taps: torch.Tensor, start: int = 0):
            ctx = self.hidden_norm(self.fc(taps))
            cs = rope_cos_sin(
                torch.arange(start, start + taps.shape[0], device=taps.device),
                self.cfg.head_dim,
                self.cfg.rope_theta,
            )
            return [layer.self_attn.kv(ctx, cs) for layer in self.layers]

        def draft_hidden(
            self,
            context,
            anchor_ids: torch.Tensor,
            anchor_pos: torch.Tensor,
            embed_weight: torch.Tensor,
            start: int = 0,
            chunk: int = 128,
        ) -> torch.Tensor:
            order = torch.argsort(anchor_pos)
            parts = [
                self._chunk(context, anchor_ids[i], anchor_pos[i], embed_weight, start) for i in order.split(chunk)
            ]
            return torch.cat(parts, dim=0)[torch.argsort(order)]

        def _chunk(self, context, ids: torch.Tensor, pos: torch.Tensor, embed_weight: torch.Tensor, start: int):
            cfg, dev, A, B = self.cfg, pos.device, ids.numel(), self.cfg.block_size
            tok = torch.full((A, B), cfg.mask_token_id, dtype=torch.long, device=dev)
            tok[:, 0] = ids
            x = F.embedding(tok.to(embed_weight.device), embed_weight).to(dev).float()
            rows = (pos[:, None] + torch.arange(B, device=dev)).flatten()
            owner = torch.arange(A, device=dev).repeat_interleave(B)
            lo = max(start, int(pos.min().item()) - cfg.sliding_window + 1)
            hi = max(lo, int(pos.max().item()))
            assert hi - start <= context[0][0].shape[0], "context shorter than last anchor position"
            cp = torch.arange(lo, hi, device=dev)
            vis_ctx = (cp[None] < pos.repeat_interleave(B)[:, None]) & (cp[None] > rows[:, None] - cfg.sliding_window)
            vis_blk = owner[:, None] == owner[None]
            if cfg.is_causal:
                vis_blk = vis_blk & (rows[None] <= rows[:, None])
            mask = torch.cat((vis_ctx, vis_blk), dim=1)
            cs = rope_cos_sin(rows, cfg.head_dim, cfg.rope_theta)
            for layer, (k, v) in zip(self.layers, context):
                x = layer(x, cs, k[lo - start : hi - start], v[lo - start : hi - start], mask)
            return self.norm(x[:, 1:])

    _LUT_CACHE: dict[torch.device, torch.Tensor] = {}

    def seq_taps_to_device(seq: ShardSequence, n: int, device: torch.device) -> torch.Tensor:
        """First n tap rows of seq as float32 [n, num_taps * hidden] on device (raw taps decoded on device)."""
        if seq.taps_f32 is not None:
            return torch.from_numpy(np.ascontiguousarray(seq.taps_f32[:n])).to(device=device, dtype=torch.float32)
        assert seq.taps_raw is not None, "sequence carries neither decoded nor raw taps"
        raw = torch.from_numpy(np.ascontiguousarray(seq.taps_raw[:n])).to(device)
        if not seq.tap_fp8:
            return raw.view(torch.bfloat16).float().reshape(n, -1)
        sc = torch.from_numpy(np.ascontiguousarray(seq.tap_scales[:n])).to(device=device, dtype=torch.float32)
        if hasattr(torch, "float8_e4m3fn"):
            vals = raw.view(torch.float8_e4m3fn).float()
        else:  # pragma: no cover - torch < 2.1
            lut = _LUT_CACHE.get(device)
            if lut is None:
                lut = torch.from_numpy(FP8_E4M3_LUT).to(device)
                _LUT_CACHE[device] = lut
            vals = lut[raw.long()]
        return (vals * sc[..., None]).reshape(n, -1)

    class ModelEMA:
        def __init__(self, model: nn.Module, decay: float = 0.995):
            self.decay = decay
            self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

        @torch.no_grad()
        def update(self, model: nn.Module) -> None:
            d = self.decay
            for k, v in model.state_dict().items():
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

        def export_state_dict_bf16(self) -> dict[str, torch.Tensor]:
            return {k: v.to("cpu", dtype=torch.bfloat16).contiguous() for k, v in self.shadow.items()}

    def build_adamw_param_groups(
        model: nn.Module,
        lr: float,
        weight_decay: float,
        codebook_lr_scale: float = 0.25,
    ) -> list[dict[str, Any]]:
        buckets: dict[str, list[nn.Parameter]] = {"decay": [], "no_decay": [], "codebooks": []}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            buckets[classify_param_group(name)].append(p)
        groups: list[dict[str, Any]] = []
        if buckets["decay"]:
            groups.append(
                {"group_name": "decay", "params": buckets["decay"], "weight_decay": float(weight_decay),
                 "lr": float(lr), "lr_scale": 1.0}
            )
        if buckets["no_decay"]:
            groups.append(
                {"group_name": "no_decay", "params": buckets["no_decay"], "weight_decay": 0.0,
                 "lr": float(lr), "lr_scale": 1.0}
            )
        if buckets["codebooks"]:
            groups.append(
                {"group_name": "codebooks", "params": buckets["codebooks"], "weight_decay": 0.0,
                 "lr": float(lr) * float(codebook_lr_scale), "lr_scale": float(codebook_lr_scale)}
            )
        return groups

    @torch.no_grad()
    def apply_proximal_anchor_decay(
        model: nn.Module,
        init_params: dict[str, torch.Tensor],
        lr_now: float,
        anchor_pull: float,
    ) -> None:
        """Decoupled proximal anchor decay on transformer matrices only (avoids Adam sign-step distortion)."""
        if anchor_pull <= 0.0 or not init_params:
            return
        alpha = min(0.5, max(0.0, float(lr_now) * float(anchor_pull)))
        if alpha <= 0.0:
            return
        for name, p in model.named_parameters():
            init_p = init_params.get(name)
            if init_p is not None:
                p.add_(init_p - p, alpha=alpha)

    def save_bf16_checkpoint(
        state_dict: dict[str, torch.Tensor],
        src_config_path: Path,
        out_dir: Path,
        num_layers: int = 5,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        from safetensors.torch import save_file  # type: ignore

        expected = set(expected_dflash2_tensor_names(num_layers))
        actual = set(state_dict.keys())
        assert actual == expected, f"tensor schema mismatch: missing={expected - actual}, extra={actual - expected}"
        sd_bf16 = {k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous() for k, v in state_dict.items()}
        bad = [k for k, v in sd_bf16.items() if not bool(torch.isfinite(v).all())]
        assert not bad, f"refusing to export non-finite tensors: {bad[:4]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        tmp_st = out_dir / f".model.safetensors.tmp.{pid}"
        tmp_cfg = out_dir / f".config.json.tmp.{pid}"
        save_file(sd_bf16, str(tmp_st))
        shutil.copyfile(src_config_path, tmp_cfg)
        os.replace(tmp_st, out_dir / "model.safetensors")
        os.replace(tmp_cfg, out_dir / "config.json")
        if metadata is not None:
            tmp_meta = out_dir / f".checkpoint_state.json.tmp.{pid}"
            tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_meta, out_dir / "checkpoint_state.json")

    def load_embed_tokens_from_base(base_model_dir: Path, vocab_size: int, hidden_size: int) -> torch.Tensor:
        from safetensors import safe_open  # type: ignore

        index_path = base_model_dir / "model.safetensors.index.json"
        candidates = ["model.language_model.embed_tokens.weight", "model.embed_tokens.weight"]
        if index_path.is_file():
            wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            for key in candidates:
                if key in wmap:
                    with safe_open(str(base_model_dir / wmap[key]), framework="pt", device="cpu") as sf:
                        t = sf.get_tensor(key)
                        assert tuple(t.shape) == (vocab_size, hidden_size), t.shape
                        return t.to(torch.bfloat16).contiguous()
        for sp in sorted(base_model_dir.glob("*.safetensors")):
            with safe_open(str(sp), framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                for key in candidates:
                    if key in keys:
                        t = sf.get_tensor(key)
                        assert tuple(t.shape) == (vocab_size, hidden_size), t.shape
                        return t.to(torch.bfloat16).contiguous()
        raise FileNotFoundError(f"embed_tokens not found in {base_model_dir}")

    def load_lm_head_bf16(lm_head_path: Path, vocab_size: int, hidden_size: int, device: torch.device) -> torch.Tensor:
        mm = np.memmap(lm_head_path, dtype="<u2", mode="r", shape=(vocab_size, hidden_size))
        return torch.from_numpy(np.array(mm, copy=True)).view(torch.bfloat16).to(device)

    def sequence_step_backward(
        draft: DFlash2DraftModel,
        seq: ShardSequence,
        embed_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        device: torch.device,
        max_anchors: int,
        gamma: float,
        sel_weight: float,
        loss_chunk: int,
        grad_accum_div: float,
        rng: np.random.Generator,
        *,
        eal_weight: float = 1.5,
        chain_anchor_frac: float = 0.5,
        pred_sample_prob: float = 0.25,
        bf16_amp: bool = True,
        torch_gen: "torch.Generator | None" = None,
        loss_weight: float = 1.0,
    ) -> dict[str, float]:
        B = draft.cfg.block_size
        S_slots = B - 1
        scored_pos = np.flatnonzero(seq.scored_mask)
        if scored_pos.size < 2:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}

        # Map sequence-global position -> dense index inside seq.final_hidden_f32
        pos_to_hid = np.full(seq.seq_len, -1, dtype=np.int32)
        pos_to_hid[scored_pos] = np.arange(scored_pos.size, dtype=np.int32)

        # Valid anchors a: position a >= max(1, tap_span_start) so context has >= 1 tap,
        # and at least position a has a scored final_hidden target (for predicting token a+1).
        min_a = max(1, seq.tap_span_start)
        valid_anchors = scored_pos[(scored_pos >= min_a) & (scored_pos + 1 < seq.seq_len)]
        if valid_anchors.size == 0:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}
        chosen = sample_anchors(valid_anchors, max_anchors, rng, block_size=B, chain_frac=chain_anchor_frac)

        A = int(chosen.size)
        j_off = np.arange(S_slots, dtype=np.int64)[None, :]  # 0..6 -> predicts pos a+1..a+7 using hid[a+0..a+6]
        hid_pos = chosen[:, None] + j_off                    # [A, 7]
        in_bounds = hid_pos < seq.seq_len - 1
        hid_pos_clamped = np.minimum(hid_pos, seq.seq_len - 1)
        hid_idx = np.where(in_bounds, pos_to_hid[hid_pos_clamped], -1)
        valid_slot = hid_idx >= 0
        # Enforce contiguous valid prefix per anchor (never train across unmasked gaps)
        valid_slot = np.cumprod(valid_slot.astype(np.int32), axis=1).astype(bool)

        if not np.any(valid_slot):
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}

        max_ctx_pos = int(chosen.max())
        ctx_len = max_ctx_pos - seq.tap_span_start
        if ctx_len <= 0 or ctx_len > seq.tap_span_len:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}

        taps_t = seq_taps_to_device(seq, ctx_len, device)
        ids_t = torch.from_numpy(seq.token_ids).to(device=device, dtype=torch.long)
        a_t = torch.from_numpy(chosen).to(device=device, dtype=torch.long)
        hid_t = torch.from_numpy(seq.final_hidden_f32).to(device=device, dtype=torch.float32)
        hid_idx_t = torch.from_numpy(np.maximum(hid_idx, 0)).to(device=device, dtype=torch.long)
        valid_t = torch.from_numpy(valid_slot).to(device=device)

        slot_decay = torch.exp(-torch.arange(S_slots, device=device, dtype=torch.float32) / gamma)[None, :]
        cum_valid_all = valid_t.float().cumprod(dim=1)
        weight = slot_decay * cum_valid_all
        den = weight.sum().clamp_min(1.0) * grad_accum_div
        total_valid_anchors = int((cum_valid_all.sum(dim=1) > 0.0).sum().item())
        if total_valid_anchors == 0:
            return {"rows": 0.0, "anchors": 0.0, "loss": 0.0}
        eal_den = float(total_valid_anchors) * grad_accum_div

        use_amp = bool(bf16_amp and device.type == "cuda")
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
        with amp_ctx:
            context = draft.encode_context(taps_t, start=seq.tap_span_start)
            h_all = draft.draft_hidden(context, ids_t[a_t], a_t, embed_w, start=seq.tap_span_start)

        # Whole-anchor chunking: anchors_per_chunk = max(1, loss_chunk // 7) = 73 (<= 511 rows).
        # Guarantees all 7 slots of every anchor stay in the same chunk for exact EAL/WTV survival products
        # AND for 25% scheduled predecessor sampling from slot j-1's own argmax prediction!
        anchors_per_chunk = anchors_per_chunk_for(loss_chunk, B)
        leaf_all = h_all.detach().requires_grad_()

        lm_f32 = lm_head_w.float() if lm_head_w.device.type == "cpu" else lm_head_w
        stats = {
            "rows": 0.0,
            "anchors": float(total_valid_anchors),
            "loss": 0.0,
            "kl_07": 0.0,
            "kl_10": 0.0,
            "ce": 0.0,
            "sel_kl": 0.0,
            "eal_wtv": 0.0,
            "eal_stoch": 0.0,
            "eal_greedy": 0.0,
            "w": 0.0,
        }

        for a0 in range(0, A, anchors_per_chunk):
            a1 = min(A, a0 + anchors_per_chunk)
            C_chunk = a1 - a0
            valid_c = valid_t[a0:a1]
            cum_valid_c = valid_c.float().cumprod(dim=1)
            valid_len_c = cum_valid_c.sum(dim=1)
            has_valid_c = valid_len_c > 0.0
            ci, ji = (cum_valid_c > 0.0).nonzero(as_tuple=True)
            if ci.numel() == 0:
                continue

            h_c = leaf_all[a0:a1]
            h = h_c[ci, ji]
            wt = weight[a0:a1][ci, ji]
            h_tgt = hid_t[hid_idx_t[a0:a1][ci, ji]]

            if lm_head_w.device.type == "cuda":
                logits_q = F.linear(h.to(torch.bfloat16), lm_head_w).float()
                with torch.no_grad():
                    logits_p = F.linear(h_tgt.to(torch.bfloat16), lm_head_w).float()
            else:
                logits_q = F.linear(h, lm_f32).float()
                with torch.no_grad():
                    logits_p = F.linear(h_tgt, lm_f32).float()

            with torch.no_grad():
                lab = logits_p.argmax(dim=-1)
                logp_10 = F.log_softmax(logits_p, dim=-1)
                p_10 = logp_10.exp()
                logp_07 = F.log_softmax(logits_p / 0.7, dim=-1)
                p_07 = logp_07.exp()

            logq_10 = F.log_softmax(logits_q, dim=-1)
            logq_07 = F.log_softmax(logits_q / 0.7, dim=-1)
            kl_07 = (p_07 * (logp_07 - logq_07)).sum(dim=-1) * (0.7 * 0.7)
            kl_10 = (p_10 * (logp_10 - logq_10)).sum(dim=-1)
            ce = -logq_10.gather(1, lab[:, None])[:, 0]

            # Dual-Target WTV (exact full-vocab T=0.7 overlap) + SoloSpec EAL (greedy argmax acceptance)
            alpha_stoch_flat = torch.minimum(p_07, logq_07.exp()).sum(dim=-1).clamp(0.0, 1.0)
            alpha_greedy_flat = logq_10.gather(1, lab[:, None])[:, 0].exp().clamp(0.0, 1.0)

            alpha_stoch = torch.zeros((C_chunk, S_slots), device=device, dtype=torch.float32)
            alpha_greedy = torch.zeros((C_chunk, S_slots), device=device, dtype=torch.float32)
            alpha_stoch[ci, ji] = alpha_stoch_flat
            alpha_greedy[ci, ji] = alpha_greedy_flat

            # Explicit S_slots-step survival product (avoids cumprod 0/0 backward edge cases)
            surv_s_terms = []
            surv_g_terms = []
            run_s = torch.ones((C_chunk,), device=device, dtype=torch.float32)
            run_g = torch.ones((C_chunk,), device=device, dtype=torch.float32)
            for k in range(S_slots):
                m_k = cum_valid_c[:, k]
                run_s = run_s * torch.where(m_k > 0.0, alpha_stoch[:, k], torch.ones_like(run_s))
                run_g = run_g * torch.where(m_k > 0.0, alpha_greedy[:, k], torch.ones_like(run_g))
                surv_s_terms.append(run_s * m_k)
                surv_g_terms.append(run_g * m_k)
            surv_s = torch.stack(surv_s_terms, dim=1)
            surv_g = torch.stack(surv_g_terms, dim=1)
            eal_s_per_anchor = surv_s.sum(dim=1) / valid_len_c.clamp_min(1.0)
            eal_g_per_anchor = surv_g.sum(dim=1) / valid_len_c.clamp_min(1.0)
            eal_dual_per_anchor = 0.65 * eal_s_per_anchor + 0.35 * eal_g_per_anchor
            eal_wtv_per_anchor = (1.0 - eal_dual_per_anchor) * has_valid_c.float()

            # Soft top-16 target-mass-weighted selector KL with 25% scheduled predecessor sampling (ji >= 1)
            with torch.no_grad():
                gt_prev_ids = ids_t[a_t[a0:a1][ci] + ji]
                if pred_sample_prob > 0.0:
                    pred_tok_grid = torch.full((C_chunk, S_slots), -1, device=device, dtype=torch.long)
                    pred_tok_grid[ci, ji] = logits_q.argmax(dim=-1)
                    prev_j_clamped = (ji - 1).clamp_min(0)
                    draft_prev_ids = pred_tok_grid[ci, prev_j_clamped]
                    use_draft = (
                        (ji > 0)
                        & (draft_prev_ids >= 0)
                        & (torch.rand(ji.shape, device=device, generator=torch_gen) < float(pred_sample_prob))
                    )
                    prev_ids_chunk = torch.where(use_draft, draft_prev_ids, gt_prev_ids)
                else:
                    prev_ids_chunk = gt_prev_ids

            unary, cand = logits_q.topk(draft.cfg.selector_top_k, dim=-1)
            score = draft.candidate_selector.score(cand, unary, h, prev_ids_chunk)
            with torch.no_grad():
                p_cand_raw = p_07.gather(1, cand)
                cand_mass = p_cand_raw.sum(dim=-1, keepdim=True)
                has_mass = (cand_mass[:, 0] > 1e-6).float()
                p_cand = p_cand_raw / cand_mass.clamp_min(1e-12)
            log_sel = F.log_softmax(score / 0.7, dim=-1)
            sel_kl = (p_cand * (p_cand.clamp_min(1e-12).log() - log_sel)).sum(dim=-1) * has_mass * (0.7 * 0.7)

            token_loss = (wt * (0.35 * kl_07 + 0.15 * kl_10 + 0.15 * ce + sel_weight * sel_kl)).sum() / den
            eal_loss = eal_wtv_per_anchor.sum() / eal_den
            chunk_loss = token_loss + (float(eal_weight) * eal_loss if eal_weight > 0.0 else 0.0)
            # loss_weight scales this sequence's whole gradient contribution (mixed-teacher 70/30
            # weighting); the reported stats stay unweighted so per-teacher shares can be computed.
            (chunk_loss * loss_weight).backward()

            with torch.no_grad():
                stats["rows"] += float(ci.numel())
                stats["loss"] += float(chunk_loss.item())
                stats["kl_07"] += float((wt * kl_07).sum().item())
                stats["kl_10"] += float((wt * kl_10).sum().item())
                stats["ce"] += float((wt * ce).sum().item())
                stats["sel_kl"] += float((wt * sel_kl).sum().item())
                stats["eal_wtv"] += float(eal_wtv_per_anchor.sum().item())
                stats["eal_stoch"] += float((eal_s_per_anchor * has_valid_c.float()).sum().item())
                stats["eal_greedy"] += float((eal_g_per_anchor * has_valid_c.float()).sum().item())
                stats["w"] += float(wt.sum().item())

        if leaf_all.grad is not None:
            h_all.backward(leaf_all.grad)
        return stats

    return {
        "nvfp4_46_fake_quant_ste": nvfp4_46_fake_quant_ste,
        "DFlash2Config": DFlash2Config,
        "DFlash2DraftModel": DFlash2DraftModel,
        "ModelEMA": ModelEMA,
        "build_adamw_param_groups": build_adamw_param_groups,
        "apply_proximal_anchor_decay": apply_proximal_anchor_decay,
        "save_bf16_checkpoint": save_bf16_checkpoint,
        "load_embed_tokens_from_base": load_embed_tokens_from_base,
        "load_lm_head_bf16": load_lm_head_bf16,
        "sequence_step_backward": sequence_step_backward,
        "seq_taps_to_device": seq_taps_to_device,
    }


def cosine_lr(progress: float, lr_start: float, lr_end: float) -> float:
    p = max(0.0, min(1.0, progress))
    return lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * p))


def lr_at_step(step: int, *, total_steps: int, warmup_steps: int, qat_start_step: int, lr: float,
               qat_lr_start: float, qat_lr_end: float) -> float:
    """Two-phase schedule: linear warmup -> cosine lr -> qat_lr_start over the BF16 phase, then cosine
    qat_lr_start -> qat_lr_end over the QAT phase (qat_start_step == total_steps disables QAT)."""
    if step < qat_start_step:
        if step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, qat_start_step - warmup_steps)
        end = qat_lr_start if qat_start_step < total_steps else qat_lr_end
        return cosine_lr(prog, lr, end)
    prog = (step - qat_start_step) / max(1, total_steps - qat_start_step)
    return cosine_lr(prog, qat_lr_start, qat_lr_end)


# ---------------------------------------------------------------------------
# Sequence-level index across every shard of every dump directory
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SeqIndexEntry:
    shard: int        # index into ShardIndex.shards
    offset: int       # byte offset of the 32-byte sequence header
    seq_id: int
    seq_len: int
    num_scored: int


@dataclass
class ShardInfo:
    path: Path
    flags: int
    hidden_size: int
    num_taps: int
    tap_layers: list[int]

    @property
    def tap_fp8(self) -> bool:
        return bool(self.flags & FLAG_TAP_FP8)


@dataclass
class ShardIndex:
    shards: list[ShardInfo]
    entries: list[SeqIndexEntry]


def _seq_payload_bytes(info: ShardInfo, seq_len: int, tap_len: int, num_scored: int) -> int:
    taps = tap_len * info.num_taps * info.hidden_size * (1 if info.tap_fp8 else 2)
    scales = tap_len * info.num_taps * 4 if info.tap_fp8 else 0
    return seq_len * 4 + seq_len + taps + scales + num_scored * info.hidden_size * 2


def index_shard_file(path: Path, expected_layers: list[int] | None, hidden_size: int | None) -> tuple[ShardInfo, list[tuple[int, int, int, int]]]:
    """Validate an EXTHID01 shard and return (info, [(offset, seq_id, seq_len, num_scored), ...]).

    Only headers are read (payloads are skipped with seek), and the walk must land exactly on EOF,
    so truncated or corrupt shards are rejected before training starts.
    """
    size = path.stat().st_size
    with path.open("rb") as fh:
        raw = fh.read(SHARD_HEADER_SIZE)
        if len(raw) != SHARD_HEADER_SIZE:
            raise ValueError(f"{path}: truncated header")
        u = struct.unpack(SHARD_HEADER_FMT, raw)
        if u[0] != SHARD_MAGIC or u[1] != SHARD_VERSION:
            raise ValueError(f"{path}: invalid magic/version {u[0]!r}/{u[1]}")
        flags, h, num_taps = int(u[2]), int(u[3]), int(u[4])
        tap_layers = list(u[5:5 + num_taps])
        validate_training_shard_header(path, flags, tap_layers, expected_layers)
        if hidden_size is not None and h != hidden_size:
            raise ValueError(f"{path}: hidden_size {h} != drafter hidden_size {hidden_size}")
        info = ShardInfo(path=path, flags=flags, hidden_size=h, num_taps=num_taps, tap_layers=tap_layers)
        out: list[tuple[int, int, int, int]] = []
        off = SHARD_HEADER_SIZE
        for i in range(int(u[13])):
            fh.seek(off)
            rs = fh.read(SEQ_HEADER_SIZE)
            if len(rs) != SEQ_HEADER_SIZE:
                raise ValueError(f"{path}: truncated sequence header #{i}")
            seq_id, seq_len, tap_start, tap_len, num_scored, _, _ = struct.unpack(SEQ_HEADER_FMT, rs)
            if tap_start + tap_len > seq_len or num_scored > seq_len:
                raise ValueError(f"{path}: inconsistent sequence header #{i} (seq_id={seq_id})")
            out.append((off, int(seq_id), int(seq_len), int(num_scored)))
            off += SEQ_HEADER_SIZE + _seq_payload_bytes(info, seq_len, tap_len, num_scored)
        if off != size:
            raise ValueError(f"{path}: walked {off} bytes but file has {size} (truncated or trailing data)")
    return info, out


def build_sequence_index(shard_dirs: list[Path], expected_layers: list[int] | None,
                         hidden_size: int | None) -> ShardIndex:
    shards: list[ShardInfo] = []
    entries: list[SeqIndexEntry] = []
    seen: dict[int, str] = {}
    for d in shard_dirs:
        for sp in list_shard_files(d):
            info, rows = index_shard_file(sp, expected_layers, hidden_size)
            if shards and (info.flags != shards[0].flags or info.tap_layers != shards[0].tap_layers):
                raise ValueError(f"{sp}: flags/tap layers differ from {shards[0].path} (mixed dump settings)")
            si = len(shards)
            shards.append(info)
            for off, sid, slen, nsc in rows:
                if sid in seen:
                    raise ValueError(f"duplicate seq_id {sid} in {sp} and {seen[sid]} "
                                     "(same record dumped twice, or ids not globally unique)")
                seen[sid] = str(sp)
                entries.append(SeqIndexEntry(si, off, sid, slen, nsc))
    if not entries:
        raise ValueError("0 sequences in shards")
    return ShardIndex(shards, entries)


def read_indexed_sequence(index: ShardIndex, e: SeqIndexEntry) -> ShardSequence:
    """Random-access read of one sequence; taps stay raw (decoded on the training device)."""
    info = index.shards[e.shard]
    H, T = info.hidden_size, info.num_taps
    with info.path.open("rb") as fh:
        fh.seek(e.offset)
        seq_id, seq_len, tap_start, tap_len, num_scored, _, _ = struct.unpack(SEQ_HEADER_FMT, fh.read(SEQ_HEADER_SIZE))
        if seq_id != e.seq_id or seq_len != e.seq_len:
            raise ValueError(f"{info.path}@{e.offset}: index mismatch (shard changed since indexing?)")
        def _arr(n: int, dtype: Any) -> np.ndarray:
            # readinto a fresh writable array (np.frombuffer(bytes) is read-only -> torch warns).
            out = np.empty(n, dtype=dtype)
            if fh.readinto(memoryview(out).cast("B")) != out.nbytes:
                raise ValueError(f"{info.path}@{e.offset}: truncated sequence record")
            return out

        toks = _arr(seq_len, "<i4")
        mask = _arr(seq_len, np.uint8)
        if info.tap_fp8:
            raw = _arr(tap_len * T * H, np.uint8).reshape(tap_len, T, H)
            sc = _arr(tap_len * T, "<f4").reshape(tap_len, T)
        else:
            raw = _arr(tap_len * T * H, "<u2").reshape(tap_len, T, H)
            sc = None
        hid = bf16_u16_to_f32_np(_arr(num_scored * H, "<u2")).reshape(num_scored, H)
    return ShardSequence(seq_id=seq_id, seq_len=seq_len, tap_span_start=tap_start, tap_span_len=tap_len,
                         num_scored=num_scored, token_ids=toks, scored_mask=mask, taps_f32=None,
                         final_hidden_f32=hid, tap_layers=info.tap_layers, taps_raw=raw, tap_scales=sc,
                         tap_fp8=info.tap_fp8)


def is_val_sequence(seq_id: int, val_frac: float, salt: str = "dflash2-val-v1") -> bool:
    """Deterministic held-out split by sequence id (one id per source conversation / task)."""
    if val_frac <= 0.0:
        return False
    h = int.from_bytes(hashlib.sha256(f"{salt}:{int(seq_id)}".encode()).digest()[:8], "little")
    return h < int(val_frac * float(1 << 64))


def split_train_val(entries: list[SeqIndexEntry], val_frac: float, val_max_seqs: int,
                    groups: dict[int, int] | None = None) -> tuple[list[SeqIndexEntry], list[SeqIndexEntry]]:
    """Held-out split by task group (seq_id when no groups): every sequence of a held-out group is out of
    train, even when the val cap drops it from evaluation, so no teacher variant of a val prompt leaks."""
    def gid(e: SeqIndexEntry) -> int:
        if groups is None:
            return e.seq_id
        if e.seq_id not in groups:
            raise ValueError(f"seq_id {e.seq_id} has no task group in task_groups.json")
        return groups[e.seq_id]

    val = [e for e in entries if e.num_scored >= 2 and is_val_sequence(gid(e), val_frac)]
    val.sort(key=lambda e: hashlib.sha256(f"order:{e.seq_id}".encode()).digest())
    val = val[:val_max_seqs] if val_max_seqs > 0 else val
    val_ids = {e.seq_id for e in val}
    train = [e for e in entries if e.num_scored >= 2 and e.seq_id not in val_ids
             and not is_val_sequence(gid(e), val_frac)]
    return train, val


def mixed_teacher_loss_weights(counts: dict[str, int], lora_target_frac: float) -> dict[str, float]:
    """Per-SEQUENCE loss weight for each teacher in --allow-mixed-lora-base mode.

    Plain sequence-level averaging lets a teacher dominate the gradient whenever its sequences are more
    numerous or longer on average. Weighting each sequence by target_share / teacher_sequence_count
    (renormalized so the mean weight over all train sequences is 1, keeping the overall loss scale and
    the LR schedule semantics unchanged) makes the realized gradient contribution match the target ratio
    (default 70% LoRA / 30% base) regardless of count or length skew between the teachers.

    counts: train-split sequence count per teacher. Returns teacher -> per-sequence loss weight."""
    if not 0.0 <= lora_target_frac <= 1.0:
        raise ValueError(f"--lora-target-frac must be in [0, 1], got {lora_target_frac}")
    targets = {"lora": lora_target_frac, "base": 1.0 - lora_target_frac}
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("no train sequences to weight")
    weights: dict[str, float] = {}
    for t, n in counts.items():
        if t not in targets:
            raise ValueError(f"unknown teacher {t!r} in the mixed dump (expected lora/base)")
        if n <= 0:
            if targets[t] > 0.0:
                raise ValueError(f"teacher {t!r} has target share {targets[t]:.0%} but 0 train sequences "
                                 "(the group-disjoint held-out split removed all of them)")
            continue
        weights[t] = targets[t] * total / n
    return weights


def collect_shard_provenance(shard_dirs: list[Path], *, expect_lora_sha256: str | None, allow_no_lora: bool,
                             expect_kv_mode: str | None, allow_mixed_lora_base: bool = False) -> dict[str, Any]:
    """Hard guard against null/mixed LoRA dumps: every dump dir needs a manifest.json naming the same
    adapter SHA-256, KV mode, LoRA scale and base model; a null LoRA is refused unless allow_no_lora.

    allow_mixed_lora_base: the one sanctioned mix. Every dir must be EITHER the expected adapter
    (--expect-lora-sha256, required) OR no adapter (base NVFP4), both teachers must be present, and any
    other adapter SHA is refused. KV mode and base model must still agree across all dirs."""
    if allow_mixed_lora_base and not expect_lora_sha256:
        raise ValueError("--allow-mixed-lora-base requires --expect-lora-sha256 (the only adapter allowed in the mix)")
    per_dir: list[dict[str, Any]] = []
    for d in shard_dirs:
        mp = d / "manifest.json"
        if not mp.is_file():
            raise ValueError(f"{d}: manifest.json missing (refusing shards without LoRA/KV provenance)")
        m = json.loads(mp.read_text(encoding="utf-8"))
        if m.get("mode") != "prefill":
            raise ValueError(f"{d}: manifest mode={m.get('mode')!r}; only prefill dumps are trainable")
        sha = m.get("lora_sha256")
        if sha is None and "lora_sha256" not in m:
            raise ValueError(f"{d}: manifest has no lora_sha256 field (dumped by a pre-provenance extensa build)")
        row = {"dir": str(d), "lora_sha256": sha, "lora_path": m.get("lora_path"), "lora_scale": m.get("lora_scale"),
               "lora_merged_pairs": m.get("lora_merged_pairs"), "kv_mode": m.get("kv_mode"),
               "model_dir": m.get("model_dir"), "ctx": m.get("ctx"), "max_seq_len": m.get("max_seq_len"),
               "total_sequences": m.get("total_sequences"), "total_tokens": m.get("total_tokens")}
        print(f"[dflash2-local] shard dir {d}: lora_sha256={sha} kv_mode={row['kv_mode']} "
              f"lora_scale={row['lora_scale']} merged_pairs={row['lora_merged_pairs']} "
              f"seqs={row['total_sequences']} tokens={row['total_tokens']}", flush=True)
        if allow_mixed_lora_base:
            if sha is not None and sha.lower() != expect_lora_sha256.lower():
                raise ValueError(f"{d}: lora_sha256={sha!r} is neither the expected adapter {expect_lora_sha256!r} "
                                 "nor null (base); --allow-mixed-lora-base admits exactly {expected, null}")
            row["teacher"] = "base" if sha is None else "lora"
        else:
            if sha is None and not allow_no_lora:
                raise ValueError(f"{d}: dump has NO LoRA (lora_sha256=null). Refusing to train a drafter for the "
                                 "base model; pass --allow-no-lora only if that is really intended.")
            if expect_lora_sha256 is not None and (sha is None or sha.lower() != expect_lora_sha256.lower()):
                raise ValueError(f"{d}: lora_sha256={sha!r} != --expect-lora-sha256 {expect_lora_sha256!r}")
            row["teacher"] = "base" if sha is None else "lora"
        if expect_kv_mode is not None and row["kv_mode"] != expect_kv_mode:
            raise ValueError(f"{d}: kv_mode={row['kv_mode']!r} != --expect-kv-mode {expect_kv_mode!r}")
        per_dir.append(row)
    teachers = sorted({r["teacher"] for r in per_dir})
    if allow_mixed_lora_base and teachers != ["base", "lora"]:
        raise ValueError(f"--allow-mixed-lora-base needs both LoRA and base dumps; found only {teachers}")
    if not allow_mixed_lora_base and len(teachers) > 1:
        raise ValueError("shard dirs disagree on lora_sha256 (LoRA and base dumps mixed); refusing to mix dumps "
                         "unless --allow-mixed-lora-base is set")
    # Within each teacher everything must agree; across teachers only kv_mode and the base model.
    for t in teachers:
        grp = [r for r in per_dir if r["teacher"] == t]
        for key in ("lora_sha256", "kv_mode", "lora_scale"):
            vals = {json.dumps(r[key]) for r in grp}
            if len(vals) > 1:
                raise ValueError(f"{t} shard dirs disagree on {key}: {sorted(vals)} (refusing to mix dumps)")
    kvs = {json.dumps(r["kv_mode"]) for r in per_dir}
    if len(kvs) > 1:
        raise ValueError(f"shard dirs disagree on kv_mode: {sorted(kvs)} (refusing to mix dumps)")
    models = {Path(str(r["model_dir"])).name for r in per_dir}
    if len(models) > 1:
        raise ValueError(f"shard dirs come from different base models: {sorted(models)}")
    lora_rows = [r for r in per_dir if r["teacher"] == "lora"]
    return {"lora_sha256": lora_rows[0]["lora_sha256"] if lora_rows else None, "kv_mode": per_dir[0]["kv_mode"],
            "lora_scale": lora_rows[0]["lora_scale"] if lora_rows else per_dir[0]["lora_scale"],
            "mixed_lora_base": bool(allow_mixed_lora_base), "teachers": teachers, "dirs": per_dir}


def verify_parity_receipts(reports: list[Path], teachers: list[str], *, expect_lora_sha256: str | None,
                           expect_kv_mode: str | None) -> list[dict[str, Any]]:
    """Every teacher present in the shards needs its own passing Step-0 parity receipt whose manifests name
    that teacher's adapter (the expected SHA for 'lora', null for 'base') and KV mode."""
    have: dict[str, dict[str, Any]] = {}
    for rp in reports:
        if not rp.is_file():
            raise FileNotFoundError(f"parity report not found: {rp}")
        rep_j = json.loads(rp.read_text(encoding="utf-8"))
        if not isinstance(rep_j, dict) or not rep_j.get("pass"):
            raise ValueError(f"{rp}: Step-0 parity report is not a pass; refusing to train")
        prov = rep_j.get("provenance")
        if not isinstance(prov, dict) or not prov:
            raise ValueError(f"{rp}: parity report has no manifest provenance")
        shas = {(v or {}).get("lora_sha256") for v in prov.values()}
        kvs = {(v or {}).get("kv_mode") for v in prov.values()}
        if len(shas) != 1 or len(kvs) != 1:
            raise ValueError(f"{rp}: parity sides disagree on adapter/kv ({shas}, {kvs})")
        sha, kv = shas.pop(), kvs.pop()
        if expect_kv_mode is not None and kv != expect_kv_mode:
            raise ValueError(f"{rp}: parity kv_mode={kv!r} != expected {expect_kv_mode!r}")
        if sha is None:
            teacher = "base"
        elif expect_lora_sha256 is not None and str(sha).lower() == expect_lora_sha256.lower():
            teacher = "lora"
        else:
            raise ValueError(f"{rp}: parity receipt is for adapter {sha!r}, not the expected {expect_lora_sha256!r}")
        if teacher in have:
            raise ValueError(f"{rp}: second parity receipt for teacher {teacher!r}")
        have[teacher] = {"teacher": teacher, "path": str(rp), "kld_mean": rep_j.get("logits", {}).get("mean_kld"),
                         "gate_mode": rep_j.get("kld_gate_mode")}
    missing = [t for t in teachers if t not in have]
    if missing:
        raise ValueError(f"no passing parity receipt for teacher(s) {missing} (pass one --parity-report per teacher)")
    extra = [t for t in have if t not in teachers]
    if extra:
        raise ValueError(f"parity receipt(s) for teacher(s) {extra} that have no shards")
    return [have[t] for t in teachers]


def load_task_groups(shard_dirs: list[Path], require: bool) -> dict[int, int] | None:
    """seq_id -> task_group_id from each dump dir's task_groups.json (written by 02_dump_hidden_parallel.sh).
    Teacher variants of one prompt share a group, so the held-out split is group-disjoint."""
    groups: dict[int, int] = {}
    seen = 0
    for d in shard_dirs:
        gp = d / "task_groups.json"
        if not gp.is_file():
            continue
        seen += 1
        g = json.loads(gp.read_text(encoding="utf-8"))
        if g.get("format") != "extensa_task_groups_v1":
            raise ValueError(f"{gp}: unknown format {g.get('format')!r}")
        for k, v in g["groups"].items():
            sid = int(k)
            if sid in groups and groups[sid] != int(v):
                raise ValueError(f"{gp}: seq_id {sid} mapped to two task groups")
            groups[sid] = int(v)
    if seen == 0:
        if require:
            raise ValueError("mixed-teacher training needs task_groups.json in every dump dir (group-disjoint split)")
        return None
    if seen != len(shard_dirs):
        raise ValueError(f"task_groups.json present in {seen}/{len(shard_dirs)} dump dirs; all or none")
    return groups


# ---------------------------------------------------------------------------
# Runtime-faithful verify-window simulation (mirrors dflash2.cpp / spec_tree.cpp, greedy T=0)
# ---------------------------------------------------------------------------
SIM_COST_DEFAULTS = {"verify_fixed_ms": 11.5, "draft_overhead_ms": 1.2, "verify_var_ms": 0.85}  # reset_all()


def sim_predict_step_ms(W: int, cost: dict[str, float]) -> float:
    """SpecCostModel::predict_step_ms, legacy (mode 0) basis."""
    if W <= 1:
        return max(0.1, cost["verify_fixed_ms"])
    n_tiles = float((W + 7) // 8)
    gpu_fixed = cost["verify_fixed_ms"] * (1.0 + 0.65 * (n_tiles - 1.0))
    gpu_linear = 0.015 * cost["verify_fixed_ms"] * float(W - 2)
    cpu_var = cost["verify_var_ms"] * float(W) ** 0.75
    return max(0.1, cost["draft_overhead_ms"] + gpu_fixed + gpu_linear + cpu_var)


def sim_choose_verify_window_mode0(draft_probs: list[float], cost: dict[str, float], max_V: int = 8,
                                   min_V: int = 3) -> int:
    """SpecCostModel::choose_verify_window (greedy, no ladder, cold calibration: raw probs clamped)."""
    if max_V <= 1:
        return max_V
    eff_min = min(max(min_V, 2), max_V)
    if max_V <= eff_min:
        return max_V
    cum, exp_tok, best_W, best_rate = 1.0, 1.0, eff_min, -1.0
    for W in range(2, max_V + 1):
        j = W - 2
        q = min(max(float(draft_probs[j]), 0.01), 0.99) if j < len(draft_probs) else 0.35
        cum *= q
        exp_tok += cum
        if W < eff_min:
            continue
        rate = exp_tok / sim_predict_step_ms(W, cost)
        if rate > best_rate:
            best_rate, best_W = rate, W
    return best_W


def sim_quantize_all_vram_width(V: int, max_V: int) -> int:
    q = 3 if V <= 3 else (5 if V <= 5 else 8)
    if q <= max_V:
        return q
    for rung in (8, 5, 3):
        if rung <= max_V:
            return rung
    return max_V


def sim_causal_trim_mode2(conf: list[float], max_V: int = 8, tau: float = 0.22, kmin: int = 2) -> int:
    """compute_causal_trim_window(conf, conf, ...) snapped by quantize_all_vram_verify_width (greedy tau 0.22)."""
    if max_V <= 2:
        return max_V
    max_drafts = max_V - 1
    run, k = 1.0, 0
    while k < max_drafts and run * float(conf[k]) >= tau:
        run *= float(conf[k])
        k += 1
    keep = min(max_drafts, max(k, kmin))
    return sim_quantize_all_vram_width(keep + 1, max_V)


VAL_SLOTS = 7
VAL_BINS = 10


def new_val_sums() -> dict[str, np.ndarray]:
    return {
        "cond_den": np.zeros(VAL_SLOTS), "cond_num": np.zeros(VAL_SLOTS), "cond_p": np.zeros(VAL_SLOTS),
        "cond_conf": np.zeros(VAL_SLOTS),
        "bin_n": np.zeros((VAL_SLOTS, VAL_BINS)), "bin_p": np.zeros((VAL_SLOTS, VAL_BINS)),
        "bin_hit": np.zeros((VAL_SLOTS, VAL_BINS)),
        "full": np.zeros(1), "tok_b8": np.zeros(1), "tok_m0": np.zeros(1), "tok_m2": np.zeros(1),
        "v_m0": np.zeros(1), "v_m2": np.zeros(1), "ms_b8": np.zeros(1), "ms_m0": np.zeros(1), "ms_m2": np.zeros(1),
        "accept_hist": np.zeros(VAL_SLOTS + 1), "seqs": np.zeros(1), "anchors": np.zeros(1),
    }


def accumulate_val_block(sums: dict[str, np.ndarray], drafted: np.ndarray, target: np.ndarray, block_tokens: np.ndarray,
                         probs: np.ndarray, conf: np.ndarray, cost: dict[str, float], trim_tau: float) -> None:
    """Score one batch of anchors.

    drafted/target: [A, 7] drafted ids and target argmax ids for slots 0..6 (slot j predicts token a+j+1).
    block_tokens:   [A, 7] true tokens a+1..a+7. Slot j is evaluable only while the true prefix equals the
                    target's own greedy continuation (tokens a+1..a+j == target[0..j-1]), which is exactly when
                    the dumped final_hidden matches what greedy verification would compute.
    probs:          [A, 7] drafter softmax prob of each drafted token (dflash2 out_probs -> mode 0).
    conf:           [A, 7] selector top-k max prob (dflash2 out_conf -> mode 2 causal trim).
    """
    A = drafted.shape[0]
    match = drafted == target
    consistent = np.ones((A, VAL_SLOTS), dtype=bool)
    if VAL_SLOTS > 1:
        consistent[:, 1:] = np.cumprod(block_tokens[:, :-1] == target[:, :-1], axis=1).astype(bool)
    prefix_ok = np.ones((A, VAL_SLOTS), dtype=bool)
    prefix_ok[:, 1:] = np.cumprod(match[:, :-1], axis=1).astype(bool)
    cond = prefix_ok & consistent
    sums["cond_den"] += cond.sum(axis=0)
    sums["cond_num"] += (cond & match).sum(axis=0)
    sums["cond_p"] += np.where(cond, probs, 0.0).sum(axis=0)
    sums["cond_conf"] += np.where(cond, conf, 0.0).sum(axis=0)
    bins = np.clip((probs * VAL_BINS).astype(np.int64), 0, VAL_BINS - 1)
    for j in range(VAL_SLOTS):
        cj = cond[:, j]
        np.add.at(sums["bin_n"][j], bins[cj, j], 1.0)
        np.add.at(sums["bin_p"][j], bins[cj, j], probs[cj, j])
        np.add.at(sums["bin_hit"][j], bins[cj, j], match[cj, j].astype(np.float64))
    full = consistent[:, -1]
    lead = np.cumprod(match, axis=1).sum(axis=1)
    for a in np.flatnonzero(full):
        L = int(lead[a])
        v0 = sim_choose_verify_window_mode0(probs[a].tolist(), cost)
        v2 = sim_causal_trim_mode2(conf[a].tolist(), tau=trim_tau)
        sums["full"] += 1.0
        sums["accept_hist"][L] += 1.0
        sums["tok_b8"] += 1.0 + min(L, 7)
        sums["tok_m0"] += 1.0 + min(L, v0 - 1)
        sums["tok_m2"] += 1.0 + min(L, v2 - 1)
        sums["v_m0"] += v0
        sums["v_m2"] += v2
        sums["ms_b8"] += sim_predict_step_ms(8, cost)
        sums["ms_m0"] += sim_predict_step_ms(v0, cost)
        sums["ms_m2"] += sim_predict_step_ms(v2, cost)
    sums["anchors"] += float(A)


def finalize_val_sums(s: dict[str, np.ndarray]) -> dict[str, Any]:
    den = np.maximum(s["cond_den"], 1.0)
    acc = (s["cond_num"] / den).tolist()
    mean_p = (s["cond_p"] / den).tolist()
    ece = []
    for j in range(VAL_SLOTS):
        n = s["bin_n"][j]
        tot = max(1.0, float(n.sum()))
        gap = np.abs(s["bin_p"][j] - s["bin_hit"][j])  # |sum p - sum hit| per bin = n * |mean p - acc|
        ece.append(float(gap.sum() / tot))
    f = max(1.0, float(s["full"][0]))
    out = {
        "slot_cond_greedy_acc": [round(x, 5) for x in acc],
        "slot_cond_events": [int(x) for x in s["cond_den"]],
        "slot_mean_draft_prob": [round(x, 5) for x in mean_p],
        "slot_mean_selector_conf": [round(x, 5) for x in (s["cond_conf"] / den).tolist()],
        "slot_calibration_gap": [round(p - a, 5) for p, a in zip(mean_p, acc)],
        "slot_ece": [round(x, 5) for x in ece],
        "deep_slots_5_7_acc": round(float(np.mean(acc[4:7])), 5),
        "full_window_anchors": int(s["full"][0]),
        "tok_per_round_b8": round(float(s["tok_b8"][0]) / f, 5),
        "tok_per_round_mode0": round(float(s["tok_m0"][0]) / f, 5),
        "tok_per_round_mode2": round(float(s["tok_m2"][0]) / f, 5),
        "mean_verify_window_mode0": round(float(s["v_m0"][0]) / f, 4),
        "mean_verify_window_mode2": round(float(s["v_m2"][0]) / f, 4),
        "est_tok_per_ms_b8": round(float(s["tok_b8"][0]) / max(1e-9, float(s["ms_b8"][0])), 6),
        "est_tok_per_ms_mode0": round(float(s["tok_m0"][0]) / max(1e-9, float(s["ms_m0"][0])), 6),
        "est_tok_per_ms_mode2": round(float(s["tok_m2"][0]) / max(1e-9, float(s["ms_m2"][0])), 6),
        "accept_len_hist": [int(x) for x in s["accept_hist"]],
        "sequences": int(s["seqs"][0]),
        "anchors": int(s["anchors"][0]),
    }
    out["score"] = round((out["tok_per_round_b8"] + out["tok_per_round_mode0"] + out["tok_per_round_mode2"]) / 3.0, 5)
    return out


# ---------------------------------------------------------------------------
# Distributed helpers (torchrun). Gradients are all-reduced explicitly: the chunked-vocab loss runs
# several backward passes per sequence (detached-leaf replay), which DDP's reducer does not support.
# ---------------------------------------------------------------------------
@dataclass
class DistCtx:
    rank: int = 0
    world: int = 1
    local_rank: int = 0
    device: Any = None

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def enabled(self) -> bool:
        return self.world > 1


def init_distributed(args: argparse.Namespace) -> DistCtx:
    import datetime

    torch, _, _ = _import_torch()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    want_cpu = bool(args.device) and args.device.startswith("cpu")
    if world <= 1:
        dev = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
        return DistCtx(0, 1, 0, dev)
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available() and not want_cpu:
        torch.cuda.set_device(local_rank)
        dev = torch.device("cuda", local_rank)
        backend = "nccl"
    else:
        dev = torch.device("cpu")
        backend = "gloo"
    dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=args.dist_timeout_min))
    # Fail fast on a broken interconnect instead of hanging inside the first gradient all-reduce.
    probe = torch.ones(1, device=dev)
    dist.all_reduce(probe)
    if int(probe.item()) != world:
        raise RuntimeError(f"all_reduce probe returned {probe.item()} != world_size {world}")
    return DistCtx(rank, world, local_rank, dev)


def run_validation(comp: dict[str, Any], model: Any, val_entries: list[SeqIndexEntry], index: ShardIndex,
                   embed_w: Any, lm_head_w: Any, ctx: DistCtx, args: argparse.Namespace, *, nvfp4: bool) -> dict[str, Any]:
    """Held-out greedy validation of `model` (an eval copy; NVFP4 4/6 fake-quant when nvfp4=True).

    Each rank scores val_entries[rank::world]; the sums are all-reduced so every rank returns the same dict.
    """
    torch, _, F = _import_torch()
    device = ctx.device
    cost = {"verify_fixed_ms": args.sim_verify_fixed_ms, "draft_overhead_ms": args.sim_draft_overhead_ms,
            "verify_var_ms": args.sim_verify_var_ms}
    model.eval()
    model.set_nvfp4_qat(bool(nvfp4), skip_sensitive=False)  # the runtime packs every drafter linear to NVFP4
    sums = new_val_sums()
    k = model.cfg.selector_top_k
    use_amp = device.type == "cuda" and not args.no_bf16_amp
    amp_ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_amp else contextlib.nullcontext
    with torch.no_grad():
        for e in val_entries[ctx.rank::ctx.world]:
            seq = read_indexed_sequence(index, e)
            scored = np.flatnonzero(seq.scored_mask)
            pos_to_hid = np.full(seq.seq_len, -1, dtype=np.int64)
            pos_to_hid[scored] = np.arange(scored.size)
            min_a = max(1, seq.tap_span_start)
            cand_a = scored[(scored >= min_a) & (scored + VAL_SLOTS < seq.seq_len)]
            if cand_a.size == 0:
                continue
            win = cand_a[:, None] + np.arange(VAL_SLOTS)[None, :]
            cand_a = cand_a[np.all(pos_to_hid[win] >= 0, axis=1)]
            if cand_a.size == 0:
                continue
            rng = np.random.default_rng([int(args.seed), 7, int(seq.seq_id)])
            if cand_a.size > args.val_anchors:
                cand_a = np.sort(rng.choice(cand_a, size=args.val_anchors, replace=False))
            ctx_len = int(cand_a.max()) - seq.tap_span_start
            if ctx_len <= 0 or ctx_len > seq.tap_span_len:
                continue
            taps_t = comp["seq_taps_to_device"](seq, ctx_len, device)
            ids_t = torch.from_numpy(seq.token_ids).to(device=device, dtype=torch.long)
            a_t = torch.from_numpy(cand_a).to(device=device, dtype=torch.long)
            with amp_ctx():
                context = model.encode_context(taps_t, start=seq.tap_span_start)
                h_all = model.draft_hidden(context, ids_t[a_t], a_t, embed_w, start=seq.tap_span_start).float()
            hid_idx = torch.from_numpy(pos_to_hid[cand_a[:, None] + np.arange(VAL_SLOTS)[None, :]]).to(device)
            hid_t = torch.from_numpy(seq.final_hidden_f32).to(device=device, dtype=torch.float32)
            A = int(cand_a.size)
            drafted = np.zeros((A, VAL_SLOTS), dtype=np.int64)
            target = np.zeros((A, VAL_SLOTS), dtype=np.int64)
            probs = np.zeros((A, VAL_SLOTS), dtype=np.float64)
            conf = np.zeros((A, VAL_SLOTS), dtype=np.float64)
            lm = lm_head_w if lm_head_w.device.type == "cuda" else lm_head_w.float()
            for a0 in range(0, A, 64):
                a1 = min(A, a0 + 64)
                prev = ids_t[a_t[a0:a1]]
                for j in range(VAL_SLOTS):
                    h = h_all[a0:a1, j]
                    tgt_h = hid_t[hid_idx[a0:a1, j]]
                    if lm.device.type == "cuda":
                        lq = F.linear(h.to(torch.bfloat16), lm).float()
                        lp = F.linear(tgt_h.to(torch.bfloat16), lm).float()
                    else:
                        lq = F.linear(h, lm)
                        lp = F.linear(tgt_h, lm)
                    logq = F.log_softmax(lq, dim=-1)
                    cand_lp, cand = logq.topk(k, dim=-1)
                    score = model.candidate_selector.score(cand, cand_lp, h, prev)
                    best = score.argmax(dim=-1)
                    tok = cand.gather(1, best[:, None])[:, 0]
                    drafted[a0:a1, j] = tok.cpu().numpy()
                    target[a0:a1, j] = lp.argmax(dim=-1).cpu().numpy()
                    probs[a0:a1, j] = cand_lp.gather(1, best[:, None])[:, 0].exp().cpu().numpy()
                    conf[a0:a1, j] = F.softmax(score.float(), dim=-1).max(dim=-1).values.cpu().numpy()
                    prev = tok
            block_tokens = seq.token_ids[cand_a[:, None] + 1 + np.arange(VAL_SLOTS)[None, :]].astype(np.int64)
            accumulate_val_block(sums, drafted, target, block_tokens, probs, conf, cost, args.sim_trim_tau)
            sums["seqs"] += 1.0
    model.set_nvfp4_qat(False)
    if ctx.enabled:
        import torch.distributed as dist

        keys = sorted(sums)
        flat = torch.from_numpy(np.concatenate([sums[kk].ravel() for kk in keys]).astype(np.float64)).to(device)
        dist.all_reduce(flat)
        flat_np = flat.cpu().numpy()
        off = 0
        for kk in keys:
            n = sums[kk].size
            sums[kk] = flat_np[off:off + n].reshape(sums[kk].shape)
            off += n
    out = finalize_val_sums(sums)
    out["nvfp4_fake_quant"] = bool(nvfp4)
    return out


def synthetic_preflight_sequence(seq_len: int, n_scored: int, layers: list[int], hidden: int, vocab: int,
                                 seed: int = 0) -> ShardSequence:
    """Worst-case-shaped sequence for the memory preflight: taps over the whole sequence (tap_span_start 0),
    the last n_scored positions scored, FP8 taps with unit scales."""
    rng = np.random.default_rng(seed)
    toks = rng.integers(100, min(vocab, 200000), size=seq_len, dtype=np.int32)
    mask = np.zeros(seq_len, dtype=np.uint8)
    mask[seq_len - n_scored - 1: seq_len - 1] = 1
    T = len(layers)
    raw = rng.integers(0, 0x40, size=(seq_len, T, hidden), dtype=np.uint8) | \
        (rng.integers(0, 2, size=(seq_len, T, hidden), dtype=np.uint8) << 7)
    return ShardSequence(seq_id=1, seq_len=seq_len, tap_span_start=0, tap_span_len=seq_len, num_scored=int(mask.sum()),
                         token_ids=toks, scored_mask=mask, taps_f32=None,
                         final_hidden_f32=rng.standard_normal((int(mask.sum()), hidden)).astype(np.float32) * 0.5,
                         tap_layers=list(layers), taps_raw=raw, tap_scales=np.ones((seq_len, T), dtype=np.float32),
                         tap_fp8=True)


def run_preflight(comp: dict[str, Any], model: Any, opt: Any, embed_w: Any, lm_head_w: Any, device: Any, cfg: Any,
                  args: argparse.Namespace, ctx: Any) -> int:
    """--preflight-32k: one BF16 step (incl. AdamW state allocation) and one NVFP4-QAT step on a synthetic
    --preflight-seq-len sequence with the run's exact --max-anchors / --loss-chunk, reporting peak memory, so a
    32K OOM surfaces in seconds instead of hours in. Writes nothing."""
    import torch  # type: ignore

    seq = synthetic_preflight_sequence(args.preflight_seq_len, min(args.preflight_seq_len - 2, 8192),
                                       cfg.target_layer_ids, cfg.hidden_size, cfg.vocab_size, seed=args.seed)
    step = comp["sequence_step_backward"]
    out: dict[str, Any] = {"seq_len": seq.seq_len, "max_anchors": args.max_anchors, "loss_chunk": args.loss_chunk}
    cuda = device.type == "cuda"
    for phase in ("bf16", "qat"):
        if phase == "qat":
            out["qat_linears"] = model.set_nvfp4_qat(True, skip_sensitive=args.qat_skip_sensitive)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.time()
        rng = np.random.default_rng([int(args.seed), 0, 1])
        gen = torch.Generator(device=device)
        gen.manual_seed(int(args.seed))
        st = step(model, seq, embed_w, lm_head_w, device, args.max_anchors, args.slot_gamma, args.selector_weight,
                  args.loss_chunk, 1.0, rng, eal_weight=args.eal_weight, chain_anchor_frac=args.chain_anchor_frac,
                  pred_sample_prob=args.pred_sample_prob, bf16_amp=not args.no_bf16_amp, torch_gen=gen)
        if st["rows"] <= 0:
            raise RuntimeError(f"preflight {phase}: no loss rows")
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
            raise RuntimeError(f"preflight {phase}: missing or non-finite gradients")
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = {"rows": int(st["rows"]), "sec": round(time.time() - t0, 2)}
        if cuda:
            torch.cuda.synchronize(device)
            total = torch.cuda.get_device_properties(device).total_memory
            peak = torch.cuda.max_memory_reserved(device)
            rec.update({"peak_reserved_gib": round(peak / 2**30, 2), "device_gib": round(total / 2**30, 2),
                        "headroom_frac": round(1.0 - peak / total, 3)})
            if peak > args.preflight_max_frac * total:
                print(f"[preflight] FAIL {phase}: peak {peak / 2**30:.2f} GiB > {args.preflight_max_frac:.0%} of "
                      f"{total / 2**30:.2f} GiB; lower --max-anchors / --loss-chunk", flush=True)
                return 3
        out[phase] = rec
    print(f"[preflight] PASS {json.dumps(out)}", flush=True)
    if ctx.enabled:
        import torch.distributed as dist  # type: ignore
        dist.destroy_process_group()
    return 0


def train_main(args: argparse.Namespace) -> int:
    torch, nn, _ = _import_torch()
    from safetensors.torch import load_file  # type: ignore

    ctx = init_distributed(args)
    device = ctx.device
    if ctx.enabled:
        import torch.distributed as dist
    else:
        dist = None

    def log(msg: str) -> None:
        if ctx.is_main:
            print(f"[dflash2-local] {msg}", flush=True)

    comp = build_torch_components()
    DFlash2Config = comp["DFlash2Config"]
    DFlash2DraftModel = comp["DFlash2DraftModel"]
    ModelEMA = comp["ModelEMA"]
    save_bf16_checkpoint = comp["save_bf16_checkpoint"]
    sequence_step_backward = comp["sequence_step_backward"]

    shard_dirs: list[Path] = list(args.shards_dir)
    provenance = collect_shard_provenance(shard_dirs, expect_lora_sha256=args.expect_lora_sha256,
                                          allow_no_lora=args.allow_no_lora, expect_kv_mode=args.expect_kv_mode,
                                          allow_mixed_lora_base=args.allow_mixed_lora_base)
    for row in provenance["dirs"]:
        # Per dir, with that dir's expected adapter (None for base dumps) so nothing is left unchecked.
        inspect_shards_provenance(Path(row["dir"]),
                                  expected_lora_sha256=args.expect_lora_sha256 if row["teacher"] == "lora" else None)
    reports = list(args.parity_report or [])
    if args.require_parity_receipt and not reports:
        raise ValueError("--require-parity-receipt set but no --parity-report given")
    provenance["parity"] = verify_parity_receipts(reports, provenance["teachers"],
                                                  expect_lora_sha256=args.expect_lora_sha256,
                                                  expect_kv_mode=args.expect_kv_mode) if reports else []
    task_groups = load_task_groups(shard_dirs, require=args.allow_mixed_lora_base)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cfg = DFlash2Config.from_dir(args.init_drafter)
    index = build_sequence_index(shard_dirs, cfg.target_layer_ids, cfg.hidden_size)
    train_entries, val_entries = split_train_val(index.entries, args.val_frac, args.val_max_seqs, task_groups)
    if not train_entries:
        raise ValueError("no trainable sequences after the held-out split")

    if args.global_batch % ctx.world != 0:
        raise ValueError(f"--global-batch {args.global_batch} must be a multiple of world_size {ctx.world}")
    accum = args.global_batch // ctx.world
    from torch.utils.data.distributed import DistributedSampler  # type: ignore

    sampler = DistributedSampler(range(len(train_entries)), num_replicas=ctx.world, rank=ctx.rank,
                                 shuffle=True, seed=args.seed, drop_last=True)
    per_rank = len(sampler)
    steps_per_epoch = per_rank // accum
    if steps_per_epoch < 1:
        raise ValueError(f"{len(train_entries)} train sequences < one global batch of {args.global_batch}")
    total_steps = max(1, int(round(steps_per_epoch * args.epochs)))
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    qat_steps_planned = int(round(total_steps * args.qat_frac)) if args.qat_frac > 0.0 else 0
    if args.qat_frac > 0.0 and qat_steps_planned < 1:
        qat_steps_planned = 1
    qat_start_step = total_steps - qat_steps_planned
    warmup_steps = max(1, int(round(total_steps * args.warmup_frac)))
    val_every = max(1, int(round(total_steps * args.val_every_frac))) if args.val_every_frac > 0.0 else 0
    if task_groups is not None:
        tg_val = {task_groups[e.seq_id] for e in val_entries}
        tg_train = {task_groups[e.seq_id] for e in train_entries}
        if tg_val & tg_train:
            raise AssertionError(f"{len(tg_val & tg_train)} task groups in both train and val (split leak)")
    # Mixed-teacher (--allow-mixed-lora-base) loss weighting: map every shard file to its teacher, then
    # weight each train sequence so the realized gradient share matches --lora-target-frac (70/30 by
    # default) instead of drifting with the per-teacher sequence counts and mean sequence lengths.
    shard_teacher: dict[Path, str] = {}
    for row in provenance["dirs"]:
        for sp in list_shard_files(Path(row["dir"])):
            shard_teacher[sp] = row["teacher"]
    teacher_by_seq = {e.seq_id: shard_teacher[index.shards[e.shard].path] for e in index.entries}
    teacher_weights: dict[str, float] = {}
    if args.allow_mixed_lora_base:
        counts: dict[str, int] = {}
        for e in train_entries:
            t = teacher_by_seq[e.seq_id]
            counts[t] = counts.get(t, 0) + 1
        teacher_weights = mixed_teacher_loss_weights(counts, args.lora_target_frac)
        log(f"mixed-teacher loss weights (target LoRA share {args.lora_target_frac:.0%}, train counts "
            f"{counts}): " + json.dumps({t: round(w, 4) for t, w in sorted(teacher_weights.items())}))
    if args.dry_run:
        # Validation only: provenance, receipts, index and split are checked; nothing is loaded or written.
        if ctx.is_main:
            plan = {"world": ctx.world, "train_sequences": len(train_entries), "val_sequences": len(val_entries),
                    "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "qat_start_step": qat_start_step,
                    "teachers": provenance["teachers"], "mixed_lora_base": provenance["mixed_lora_base"],
                    "task_groups": task_groups is not None, "parity_receipts": provenance["parity"],
                    "lora_target_frac": args.lora_target_frac, "teacher_loss_weights": teacher_weights}
            print(f"[dflash2-local] DRY-RUN OK {json.dumps(plan)}", flush=True)
        if ctx.enabled:
            dist.destroy_process_group()
        return 0

    model = DFlash2DraftModel(cfg).to(device=device, dtype=torch.float32)
    init_sd = load_file(str(args.init_drafter / "model.safetensors"))
    model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in init_sd.items()}, strict=True)
    if ctx.enabled:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
    eval_model = DFlash2DraftModel(cfg).to(device=device, dtype=torch.float32)
    init_params = (
        {n: p.detach().clone() for n, p in model.named_parameters() if classify_param_group(n) == "decay"}
        if args.anchor_pull > 0.0 else {}
    )
    embed_w = comp["load_embed_tokens_from_base"](args.base_model, cfg.vocab_size, cfg.hidden_size).to(device)
    expect_lm_bytes = cfg.vocab_size * cfg.hidden_size * 2
    if args.lm_head.stat().st_size != expect_lm_bytes:
        raise ValueError(f"{args.lm_head}: {args.lm_head.stat().st_size} bytes != vocab*hidden*2 = {expect_lm_bytes}")
    lm_head_w = comp["load_lm_head_bf16"](args.lm_head, cfg.vocab_size, cfg.hidden_size, device)

    param_groups = comp["build_adamw_param_groups"](model, lr=args.lr, weight_decay=args.weight_decay,
                                                    codebook_lr_scale=args.codebook_lr_scale)
    opt = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    params = [p for p in model.parameters()]
    if args.preflight_32k:
        return run_preflight(comp, model, opt, embed_w, lm_head_w, device, cfg, args, ctx)
    if ctx.is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if ctx.enabled:
        dist.barrier()
    metrics_path = args.out_dir / "metrics.jsonl"
    cfg_path = args.init_drafter / "config.json"

    ema = ModelEMA(model, decay=args.ema_decay)
    qat_active = False
    global_step = 0
    qat_steps = 0
    exported: list[str] = []
    val_history: list[dict[str, Any]] = []
    val_named: dict[str, dict[str, Any]] = {}
    stop_sig = [0]
    # Realized per-teacher mix counters (filled during training when teacher_weights is non-empty).
    mix_seqs: dict[str, int] = {}
    mix_tokens: dict[str, int] = {}
    mix_wloss: dict[str, float] = {}
    mix_shares: dict[str, Any] = {}

    def _on_signal(signum, _frame):
        stop_sig[0] = int(signum)

    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    prev_sigint = signal.signal(signal.SIGINT, _on_signal)

    run_cfg = {
        "world_size": ctx.world, "global_batch": args.global_batch, "grad_accum_per_rank": accum,
        "train_sequences": len(train_entries), "val_sequences": len(val_entries),
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps, "warmup_steps": warmup_steps,
        "qat_start_step": qat_start_step, "qat_steps_planned": qat_steps_planned, "val_every": val_every,
        "lr": args.lr, "qat_lr_start": args.qat_lr_start, "qat_lr_end": args.qat_lr_end,
        "slot_gamma": args.slot_gamma, "eal_weight": args.eal_weight, "eal_warmup_frac": args.eal_warmup_frac,
        "selector_weight": args.selector_weight, "anchor_pull": args.anchor_pull, "ema_decay": args.ema_decay,
        "anchors_per_chunk": anchors_per_chunk_for(args.loss_chunk, cfg.block_size),
        "max_anchors": args.max_anchors, "chain_anchor_frac": args.chain_anchor_frac,
        "pred_sample_prob": args.pred_sample_prob, "bf16_amp": not args.no_bf16_amp, "seed": args.seed,
        "lora_target_frac": args.lora_target_frac, "teacher_loss_weights": teacher_weights,
    }
    log(f"device={device} world={ctx.world} run={json.dumps(run_cfg)}")

    def validate(label: str, state: dict[str, Any] | None, *, nvfp4: bool = True) -> dict[str, Any]:
        if not val_entries:
            return {}
        src = state if state is not None else model.state_dict()
        eval_model.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in src.items()}, strict=True)
        t0 = time.time()
        res = run_validation(comp, eval_model, val_entries, index, embed_w, lm_head_w, ctx, args, nvfp4=nvfp4)
        res.update({"label": label, "step": global_step, "qat_active": qat_active, "sec": round(time.time() - t0, 1)})
        if ctx.is_main:
            print(f"[dflash2-local][val] {label} step={global_step} score={res['score']} "
                  f"b8={res['tok_per_round_b8']} m0={res['tok_per_round_mode0']} m2={res['tok_per_round_mode2']} "
                  f"slot_acc={res['slot_cond_greedy_acc']} deep5-7={res['deep_slots_5_7_acc']} "
                  f"cal_gap={res['slot_calibration_gap']}", flush=True)
            with (args.out_dir / "val_history.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res) + "\n")
        return res

    def save(state: dict[str, Any], name: str, meta: dict[str, Any]) -> None:
        if ctx.is_main:
            meta = {**meta, "step": global_step, "qat_active": qat_active, "qat_steps": qat_steps,
                    "lora_sha256": provenance["lora_sha256"], "kv_mode": provenance["kv_mode"]}
            save_bf16_checkpoint(state, cfg_path, args.out_dir / name, cfg.num_hidden_layers, metadata=meta)
            print(f"[dflash2-local] saved {name} (step {global_step})", flush=True)
        exported.append(name)
        if ctx.enabled:
            dist.barrier()

    def write_manifest(*, interrupted: bool) -> None:
        if not ctx.is_main:
            return
        payload = {
            "format": "extensa_dflash2_train_manifest_v3",
            "shards_dirs": [str(d) for d in shard_dirs], "lm_head": str(args.lm_head),
            "base_model": str(args.base_model), "init_drafter": str(args.init_drafter),
            "provenance": provenance, "run": run_cfg, "optimizer_steps": global_step, "qat_steps": qat_steps,
            "qat_active": qat_active, "interrupted": interrupted, "checkpoints": sorted(set(exported)),
            "teacher_mix_realized": mix_shares,
        }
        tmp_p = args.out_dir / f".manifest.json.tmp.{os.getpid()}"
        tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_p, args.out_dir / "manifest.json")

    def all_reduce_step(stats: dict[str, float], contrib: int, stop: int) -> tuple[dict[str, float], int, int]:
        keys = sorted(stats)
        vec = torch.tensor([stats[k] for k in keys] + [float(contrib), float(stop)], dtype=torch.float64, device=device)
        # Materialize missing grads on every rank (and in single-process runs) so AdamW treats params
        # identically regardless of world size, then sum gradients across ranks.
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        if ctx.enabled:
            dist.all_reduce(vec)
            for p in params:
                dist.all_reduce(p.grad)
        vals = vec.tolist()
        return dict(zip(keys, vals[:-2])), int(round(vals[-2])), int(round(vals[-1]))

    def do_optimizer_step(n_contrib: int) -> tuple[float, float, bool]:
        """One optimizer update. Returns (lr, grad_norm, stepped); stepped=False when the update was
        skipped (non-finite gradients). Gradients are all-reduced across ranks before this runs, so
        every rank computes the same norm and makes the same skip/step decision."""
        lr_now = lr_at_step(global_step, total_steps=total_steps, warmup_steps=warmup_steps,
                            qat_start_step=qat_start_step, lr=args.lr, qat_lr_start=args.qat_lr_start,
                            qat_lr_end=args.qat_lr_end)
        for pg in opt.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_scale", 1.0))
        for p in params:
            if p.grad is not None:
                p.grad.div_(float(n_contrib))
        grad_norm = float(nn.utils.clip_grad_norm_(params, args.grad_clip).item())
        if not math.isfinite(grad_norm):
            # Non-finite gradients would poison the AdamW state; skip the update entirely.
            opt.zero_grad(set_to_none=True)
            return 0.0, grad_norm, False
        opt.step()
        comp["apply_proximal_anchor_decay"](model, init_params, lr_now, args.anchor_pull)
        opt.zero_grad(set_to_none=True)
        ema.update(model)
        return lr_now, grad_norm, True

    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=max(1, args.prefetch))
    exit_code = 0
    finished = False  # only a clean finish may enter the final collective barrier
    try:
        val_named["step0_init"] = validate("step0_init", None)
        step_t0 = time.time()
        done = False
        epoch = 0
        while not done:
            sampler.set_epoch(epoch)
            order = list(sampler)[: steps_per_epoch * accum]
            # Per-position teacher + loss weight (mixed mode); futures[j] always reads order[j].
            order_teacher = [teacher_by_seq[train_entries[i].seq_id] for i in order]
            order_weight = [teacher_weights.get(t, 1.0) for t in order_teacher]
            futures = [pool.submit(read_indexed_sequence, index, train_entries[i]) for i in order[: args.prefetch * 2]]
            nxt = len(futures)
            for local_step in range(steps_per_epoch):
                if global_step >= total_steps:
                    done = True
                    break
                if not qat_active and qat_steps_planned > 0 and global_step >= qat_start_step:
                    save(ema.export_state_dict_bf16(), "ckpt-pre-qat", {"reason": "pre_qat_ema"})
                    val_named["bf16_pre_qat_ema"] = validate("bf16_pre_qat_ema", ema.shadow)
                    n_qat = model.set_nvfp4_qat(True, skip_sensitive=args.qat_skip_sensitive)
                    ema = ModelEMA(model, decay=args.ema_decay)
                    qat_active = True
                    log(f"enabled NVFP4 4/6 QAT STE on {n_qat} linears at step {global_step} (fresh QAT EMA)")
                if args.test_fail_rank == ctx.rank and global_step == 1:
                    raise RuntimeError(f"injected failure on rank {ctx.rank} (--test-fail-rank)")
                acc = new_accum_stats()
                contrib = 0
                for m in range(accum):
                    seq = futures[local_step * accum + m].result()
                    futures[local_step * accum + m] = None
                    if nxt < len(order):
                        futures.append(pool.submit(read_indexed_sequence, index, train_entries[order[nxt]]))
                        nxt += 1
                    rng = np.random.default_rng([int(args.seed), int(epoch), int(seq.seq_id)])
                    gen = torch.Generator(device=device)
                    gen.manual_seed(int(rng.integers(0, 2**62)))
                    eal_w = anneal_eal_weight(global_step, total_steps, args.eal_weight, args.eal_warmup_frac)
                    w_seq = order_weight[local_step * accum + m]
                    st = sequence_step_backward(
                        model, seq, embed_w, lm_head_w, device, args.max_anchors, args.slot_gamma,
                        args.selector_weight, args.loss_chunk, 1.0, rng, eal_weight=eal_w,
                        chain_anchor_frac=args.chain_anchor_frac, pred_sample_prob=args.pred_sample_prob,
                        bf16_amp=not args.no_bf16_amp, torch_gen=gen, loss_weight=w_seq,
                    )
                    if st["rows"] > 0:
                        contrib += 1
                        merge_accum_stats(acc, st)
                        if teacher_weights:
                            tchr = order_teacher[local_step * accum + m]
                            mix_seqs[tchr] = mix_seqs.get(tchr, 0) + 1
                            mix_tokens[tchr] = mix_tokens.get(tchr, 0) + int(seq.num_scored)
                            mix_wloss[tchr] = mix_wloss.get(tchr, 0.0) + float(st["loss"]) * w_seq
                acc_g, n_contrib, n_stop = all_reduce_step(acc, contrib, stop_sig[0])
                stepped = False
                if n_contrib > 0:
                    lr_now, grad_norm, stepped = do_optimizer_step(n_contrib)
                    if not stepped:
                        log(f"step {global_step}: non-finite gradient norm ({grad_norm}); update skipped")
                else:
                    opt.zero_grad(set_to_none=True)
                    lr_now, grad_norm = 0.0, 0.0
                    log(f"step {global_step}: no sequence produced loss rows on any rank; skipped update")
                if stepped:
                    # Step counters advance ONLY on a real optimizer step: a skipped update (zero
                    # contributing sequences or non-finite grads) must not consume step budget, the LR
                    # schedule or the planned QAT steps.
                    global_step += 1
                    if qat_active:
                        qat_steps += 1
                    if ctx.is_main and (global_step % args.log_every == 0 or global_step == total_steps):
                        w_den = max(1e-6, acc_g["w"])
                        a_den = max(1.0, acc_g["anchors"])
                        rec = {"step": global_step, "epoch": round(global_step / steps_per_epoch, 4), "qat": int(qat_active),
                               "lr": lr_now, "grad_norm": grad_norm, "seqs": n_contrib, "rows": int(acc_g["rows"]),
                               "kl_07": acc_g["kl_07"] / w_den, "kl_10": acc_g["kl_10"] / w_den, "ce": acc_g["ce"] / w_den,
                               "sel_kl": acc_g["sel_kl"] / w_den, "eal_wtv": acc_g["eal_wtv"] / a_den,
                               "eal_greedy": acc_g["eal_greedy"] / a_den, "sec": round(time.time() - step_t0, 2)}
                        step_t0 = time.time()
                        with metrics_path.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(rec) + "\n")
                        print(f"[step {global_step}/{total_steps}] {json.dumps(rec)}", flush=True)
                if n_stop:
                    raise KeyboardInterrupt
                if stepped and args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save(ema.export_state_dict_bf16(), "ckpt-latest", {"reason": "periodic_ema"})
                if stepped and val_every and global_step % val_every == 0 and global_step < total_steps:
                    val_history.append(validate(f"ema@{global_step}", ema.shadow))
            epoch += 1
            if global_step >= total_steps or epoch >= math.ceil(args.epochs) + 1:
                done = True

        if teacher_weights:
            # Realized per-teacher token / sequence / weighted-loss shares (all-reduced so the logged
            # picture is global, not rank-0's slice). Every rank reaches this point together on the
            # clean path; the interrupt path raises inside the loop and skips it on all ranks alike.
            if ctx.enabled:
                keys = sorted(teacher_weights)
                vec = torch.tensor([float(mix_seqs.get(t, 0)) for t in keys]
                                   + [float(mix_tokens.get(t, 0)) for t in keys]
                                   + [mix_wloss.get(t, 0.0) for t in keys],
                                   dtype=torch.float64, device=device)
                dist.all_reduce(vec)
                vals = vec.tolist()
                k = len(keys)
                for i, t in enumerate(keys):
                    mix_seqs[t] = int(round(vals[i]))
                    mix_tokens[t] = int(round(vals[k + i]))
                    mix_wloss[t] = vals[2 * k + i]
            tot_seq = max(1, sum(mix_seqs.values()))
            tot_tok = max(1, sum(mix_tokens.values()))
            tot_wl = max(1e-12, sum(mix_wloss.values()))
            mix_shares.update({t: {"seqs": mix_seqs.get(t, 0),
                                   "seq_share": round(mix_seqs.get(t, 0) / tot_seq, 4),
                                   "scored_tokens": mix_tokens.get(t, 0),
                                   "token_share": round(mix_tokens.get(t, 0) / tot_tok, 4),
                                   "weighted_loss": round(mix_wloss.get(t, 0.0), 6),
                                   "weighted_loss_share": round(mix_wloss.get(t, 0.0) / tot_wl, 4)}
                               for t in sorted(teacher_weights)})
            log(f"mixed-teacher realized shares (target LoRA {args.lora_target_frac:.0%}): "
                f"{json.dumps(mix_shares)}")

        if global_step == 0:
            raise RuntimeError("training made zero optimizer updates; refusing to export unchanged weights")
        if qat_steps_planned > 0 and qat_steps == 0:
            raise RuntimeError("QAT was planned but made zero QAT updates; refusing to export")
        save(model.state_dict(), "ckpt-final", {"reason": "final"})
        save(ema.export_state_dict_bf16(), "ckpt-ema", {"reason": "final_ema"})
        final_label = "qat_final" if qat_active else "bf16_final"
        val_named[final_label] = validate(final_label, model.state_dict())
        val_named[final_label + "_ema"] = validate(final_label + "_ema", ema.shadow)
        if ctx.is_main:
            ckpt_of = {"step0_init": str(args.init_drafter), "bf16_pre_qat_ema": str(args.out_dir / "ckpt-pre-qat"),
                       final_label: str(args.out_dir / "ckpt-final"),
                       final_label + "_ema": str(args.out_dir / "ckpt-ema")}
            # The IncoAI init competes too: a trained checkpoint only wins by beating it on held-out.
            cands = {k: v for k, v in val_named.items() if v}
            winner = max(cands, key=lambda k: (cands[k]["score"], k == "step0_init")) if cands else None
            base = val_named.get("step0_init") or {}
            summary = {
                "format": "extensa_dflash2_val_summary_v1",
                "metric_note": "greedy T=0 held-out simulation under NVFP4 4/6 fake quant; score = mean of "
                               "tok/round at fixed B=8, mode 0 (cost-model window) and mode 2 (causal trim)",
                "lora_sha256": provenance["lora_sha256"], "kv_mode": provenance["kv_mode"],
                "val_sequences": len(val_entries), "results": val_named, "checkpoints": ckpt_of,
                "winner": winner, "winner_checkpoint": ckpt_of.get(winner) if winner else None,
                "winner_is_init": winner == "step0_init",
                "winner_delta_vs_step0": (
                    {k: round(cands[winner][k] - base[k], 5) for k in
                     ("score", "tok_per_round_b8", "tok_per_round_mode0", "tok_per_round_mode2", "deep_slots_5_7_acc")}
                    if winner and base else None),
                "qat_helped": (
                    None if "bf16_pre_qat_ema" not in cands or "qat_final_ema" not in cands
                    else bool(cands["qat_final_ema"]["score"] > cands["bf16_pre_qat_ema"]["score"])),
                "history": val_history,
            }
            tmp_p = args.out_dir / f".val_summary.json.tmp.{os.getpid()}"
            tmp_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_p, args.out_dir / "val_summary.json")
            print(f"[dflash2-local] val_summary.json: winner={winner} -> {summary['winner_checkpoint']} "
                  f"delta={summary['winner_delta_vs_step0']} qat_helped={summary['qat_helped']}", flush=True)
        write_manifest(interrupted=False)
        finished = True
    except KeyboardInterrupt:
        save(ema.export_state_dict_bf16(), "ckpt-interrupt", {"reason": "signal_interrupt", "signal": stop_sig[0]})
        write_manifest(interrupted=True)
        log(f"stopped by signal {stop_sig[0]} at step {global_step}; EMA saved to ckpt-interrupt")
        exit_code = 128 + (stop_sig[0] or signal.SIGINT)
        finished = True  # every rank saw the same all-reduced stop flag, so all ranks reach this point together
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)
        # On an exception the peers may be blocked in a collective: never barrier here; main() hard-exits
        # the failing rank so torchrun tears the whole job down instead of hanging.
        if ctx.enabled and finished and exit_code == 0:
            dist.barrier()
            dist.destroy_process_group()
    return exit_code


def _write_test_shard(path: Path, H: int, layers: list[int], tap_fp8: bool, rng: np.random.Generator) -> ShardSequence:
    seq_len = 24
    toks = rng.integers(5, 60, size=seq_len, dtype=np.int32)
    mask = np.zeros(seq_len, dtype=np.uint8)
    mask[8:] = 1
    num_scored = int(mask.sum())
    taps = rng.standard_normal((seq_len, len(layers), H)).astype(np.float32) * 0.5
    hid = rng.standard_normal((num_scored, H)).astype(np.float32) * 0.5
    flags = (FLAG_TAP_FP8 if tap_fp8 else 0) | FLAG_FP8_TC | FLAG_DETERMINISTIC_PREFILL
    layers_pad = layers + [0] * (8 - len(layers))
    with path.open("wb") as fh:
        fh.write(
            struct.pack(
                SHARD_HEADER_FMT,
                SHARD_MAGIC,
                SHARD_VERSION,
                flags,
                H,
                len(layers),
                *layers_pad,
                1,
                seq_len,
                num_scored,
            )
        )
        fh.write(struct.pack(SEQ_HEADER_FMT, 7, seq_len, 0, seq_len, num_scored, 0, 0))
        fh.write(toks.astype("<i4").tobytes())
        fh.write(mask.astype(np.uint8).tobytes())
        if tap_fp8:
            # Simple rowwise E4M3 quantization matching C++
            rmax = np.max(np.abs(taps), axis=-1)
            sc = np.where(rmax > 0, np.maximum(rmax / FP8_E4M3_MAX, 1e-30), 1.0).astype(np.float32)
            inv = np.where(rmax > 0, 1.0 / sc, 0.0).astype(np.float32)
            scaled = np.clip(taps * inv[..., None], -FP8_E4M3_MAX, FP8_E4M3_MAX)
            finite_codes = np.array([i for i in range(256) if not math.isnan(float(FP8_E4M3_LUT[i]))], dtype=np.uint8)
            finite_vals = FP8_E4M3_LUT[finite_codes]
            order = np.argsort(finite_vals)
            sv, scodes = finite_vals[order], finite_codes[order]
            flat = scaled.reshape(-1)
            idx = np.searchsorted(sv, flat)
            hi = np.minimum(idx, len(sv) - 1)
            lo = np.maximum(idx - 1, 0)
            q = np.where(np.abs(sv[hi] - flat) < np.abs(flat - sv[lo]), scodes[hi], scodes[lo]).astype(np.uint8)
            fh.write(q.tobytes())
            fh.write(sc.astype("<f4").tobytes())
        else:
            fh.write(f32_to_bf16_u16_np(taps).tobytes())
        fh.write(f32_to_bf16_u16_np(hid).tobytes())
    return ShardSequence(
        seq_id=7,
        seq_len=seq_len,
        tap_span_start=0,
        tap_span_len=seq_len,
        num_scored=num_scored,
        token_ids=toks,
        scored_mask=mask,
        taps_f32=taps.reshape(seq_len, len(layers) * H),
        final_hidden_f32=hid,
        tap_layers=layers,
    )


def self_test() -> int:
    rng = np.random.default_rng(2026)
    H = 64
    layers = [19, 23, 27, 31, 35]

    # 0. Training shard guards: decode-reference, nondeterministic and wrong-tap shards are rejected.
    ok_flags = FLAG_FP8_TC | FLAG_DETERMINISTIC_PREFILL
    validate_training_shard_header(Path("ok.bin"), ok_flags, layers, layers)
    for bad_flags, bad_layers, needle in (
        (ok_flags | FLAG_PARITY_DECODE, layers, "parity-decode"),
        (FLAG_FP8_TC, layers, "nondeterministic"),
        (ok_flags | FLAG_FP4_TC, layers, "W4A4"),
        (ok_flags, [19, 23, 27, 35, 31], "target_layer_ids"),
        (ok_flags, [18, 23, 27, 31, 35], "target_layer_ids"),
    ):
        try:
            validate_training_shard_header(Path("bad.bin"), bad_flags, bad_layers, layers)
            raise AssertionError(f"shard guard should have rejected {needle}")
        except ValueError as e:
            assert needle in str(e), str(e)

    # 1. Exact 81-tensor schema count check
    names_81 = expected_dflash2_tensor_names(5)
    assert len(names_81) == 81 and len(set(names_81)) == 81, f"expected 81 unique tensors, got {len(names_81)}"

    # 2. Shard format round-trip (both BF16 & FP8) + W4A4 rejection
    with tempfile.TemporaryDirectory(prefix="train_dflash2_selftest_") as td:
        tmp = Path(td)
        for fp8 in (False, True):
            sp = tmp / f"shard_{'fp8' if fp8 else 'bf16'}.bin"
            ref = _write_test_shard(sp, H, layers, fp8, rng)
            got = list(iter_shard_sequences(sp))
            assert len(got) == 1
            s = got[0]
            assert s.seq_id == ref.seq_id and s.seq_len == ref.seq_len and s.num_scored == ref.num_scored
            assert np.array_equal(s.token_ids, ref.token_ids)
            assert np.array_equal(s.scored_mask, ref.scored_mask)
            rel_err = np.linalg.norm(s.taps_f32 - ref.taps_f32) / max(1e-6, np.linalg.norm(ref.taps_f32))
            tol = 0.05 if fp8 else 0.01
            assert rel_err < tol, f"tap round-trip rel_err={rel_err} > {tol}"
            hid_err = np.linalg.norm(s.final_hidden_f32 - ref.final_hidden_f32) / max(
                1e-6, np.linalg.norm(ref.final_hidden_f32)
            )
            assert hid_err < 0.01, f"final_hidden round-trip rel_err={hid_err}"

        # 3. Reference NVFP4 4/6 quantization invariants
        w_np = rng.standard_normal((16, 64)).astype(np.float32) * 0.4
        w_np[0, :] = 0.0  # all-zero row safety
        w_q = quantize_nvfp4_46_np(w_np)
        assert np.all(w_q[0] == 0.0), "zero row must stay zero"
        assert np.isfinite(w_q).all()
        q_rel = np.linalg.norm(w_q[1:] - w_np[1:]) / np.linalg.norm(w_np[1:])
        assert q_rel < 0.12, f"NVFP4 4/6 relative error too high: {q_rel}"

        # 4. Multi-temperature distillation + Dual-Target WTV/EAL + whole-anchor chunking + param groups check
        logits_p = rng.standard_normal((8, 128)).astype(np.float32) * 2.0
        cand = np.argsort(-logits_p, axis=-1)[:, :16]
        rows_i = np.arange(8)[:, None]
        exact_zero = multi_temp_distill_loss_np(logits_p, logits_p, logits_p[rows_i, cand], cand)
        assert exact_zero["kl_07"] < 1e-10 and exact_zero["kl_10"] < 1e-10 and exact_zero["sel_kl"] < 1e-10, exact_zero
        assert exact_zero["ce"] > 0.0
        shifted = multi_temp_distill_loss_np(logits_p, logits_p + rng.standard_normal(logits_p.shape) * 0.5, logits_p[rows_i, cand], cand)
        assert shifted["kl_07"] > 0.0 and shifted["kl_10"] > 0.0 and shifted["total"] > exact_zero["total"], shifted

        # Whole-anchor chunking (512 // 7 == 73), WTV+EAL exactness & chunk-invariance, contiguous cumprod masking
        assert anchors_per_chunk_for(512, 8) == 73
        lp_blk = rng.standard_normal((10, 7, 64)).astype(np.float32) * 2.0
        lq_blk = lp_blk + rng.standard_normal((10, 7, 64)).astype(np.float32) * 0.35
        vm_blk = np.ones((10, 7), dtype=bool)
        vm_blk[2, 3] = False  # gap at slot 3 -> cumprod must mask slots 3..6!
        vm_blk[5, 5:] = False
        r_c512 = dual_target_wtv_eal_loss_np(lp_blk, lq_blk, vm_blk, loss_chunk=512)
        r_c14 = dual_target_wtv_eal_loss_np(lp_blk, lq_blk, vm_blk, loss_chunk=14)
        assert abs(r_c512["total"] - r_c14["total"]) < 1e-10, (r_c512, r_c14)
        assert abs(r_c512["eal_wtv"] - r_c14["eal_wtv"]) < 1e-10, (r_c512, r_c14)
        r_id = dual_target_wtv_eal_loss_np(lp_blk, lp_blk, vm_blk, loss_chunk=512)
        assert abs(r_id["eal_stoch"] - 1.0) < 1e-10 and r_id["eal_wtv"] < r_c512["eal_wtv"], (r_id, r_c512)

        # Param group split check across all 81 tensor names
        grp_counts = {"decay": 0, "no_decay": 0, "codebooks": 0}
        for n in names_81:
            grp_counts[classify_param_group(n)] += 1
        assert grp_counts == {"decay": 47, "no_decay": 32, "codebooks": 2}, grp_counts

        # TVP lambda_eal annealing & consecutive-block anchor chains
        assert anneal_eal_weight(0, 100, 1.5, 0.2) == 0.0
        assert abs(anneal_eal_weight(10, 100, 1.5, 0.2) - 0.75) < 1e-12
        assert abs(anneal_eal_weight(20, 100, 1.5, 0.2) - 1.5) < 1e-12
        assert abs(anneal_eal_weight(0, 100, 1.5, 0.0) - 1.5) < 1e-12
        va = np.arange(10, 400, dtype=np.int64)
        ch = sample_anchors(va, 64, rng, block_size=8, chain_frac=0.5)
        assert ch.size == 64 and np.all(np.diff(ch) > 0)

        # 4b. Mixed-teacher loss weighting: the realized gradient share matches the target ratio even
        # when the per-teacher sequence counts are skewed, and the mean weight stays 1.
        w7030 = mixed_teacher_loss_weights({"lora": 70, "base": 30}, 0.7)
        assert abs(w7030["lora"] - 1.0) < 1e-12 and abs(w7030["base"] - 1.0) < 1e-12, w7030
        w_skew = mixed_teacher_loss_weights({"lora": 90, "base": 10}, 0.7)
        tot_w = 90 * w_skew["lora"] + 10 * w_skew["base"]
        assert abs(tot_w / 100 - 1.0) < 1e-12, "mean weight over all sequences must stay 1"
        assert abs(90 * w_skew["lora"] / tot_w - 0.7) < 1e-12, "realized LoRA share must be exactly 70%"
        assert w_skew["base"] > w_skew["lora"], "the rarer teacher must be weighted UP to hit its 30% share"
        for bad_counts, bad_frac, needle in (
            ({"lora": 10, "base": 0}, 0.7, "0 train sequences"),
            ({"lora": 5, "base": 5}, 1.5, "lora-target-frac"),
            ({"lora": 0, "base": 0}, 0.7, "no train sequences"),
        ):
            try:
                mixed_teacher_loss_weights(bad_counts, bad_frac)
                raise AssertionError(f"weighting guard should fail: {needle}")
            except ValueError as e:
                assert needle in str(e), str(e)

        # 5. Full PyTorch STE + DFlash2 model + WTV/EAL + param groups + 81-tensor export check (when torch is installed)
        try:
            torch, _, _ = _import_torch()
        except ImportError:
            print(
                "PASS: train_dflash2_local --self-test (NumPy mode: 81-tensor schema, param groups, EXTHID01 BF16/FP8 round-trip, "
                "NVFP4 4/6 quantizer, whole-anchor WTV+EAL+TVP loss, anchor chains; PyTorch not installed in this Python env)"
            )
            return 0

        comp = build_torch_components()
        ste_fn = comp["nvfp4_46_fake_quant_ste"]
        wt = torch.from_numpy(w_np).requires_grad_(True)
        wq_t = ste_fn(wt)
        max_diff = float(np.max(np.abs(wq_t.detach().numpy() - w_q)))
        assert max_diff < 1e-5, f"Torch vs NumPy NVFP4 4/6 parity mismatch: {max_diff}"
        wq_t.sum().backward()
        assert torch.allclose(wt.grad, torch.ones_like(wt)), "STE backward must pass unity gradient"

        # Tiny 5-layer B=8 DFlash2 model must have EXACTLY 81 tensors matching dflash2.cpp!
        tiny_cfg = comp["DFlash2Config"](
            hidden_size=H,
            intermediate_size=128,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            sliding_window=64,
            block_size=8,
            mask_token_id=127,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=16,
            selector_top_k=8,
            target_layer_ids=layers,
        )
        model = comp["DFlash2DraftModel"](tiny_cfg)
        sd_keys = set(model.state_dict().keys())
        assert len(sd_keys) == 81 and sd_keys == set(names_81), f"model keys mismatch: {len(sd_keys)}"
        pgs = comp["build_adamw_param_groups"](model, lr=4e-5, weight_decay=0.01, codebook_lr_scale=0.25)
        pg_map = {g["group_name"]: g for g in pgs}
        assert len(pg_map["decay"]["params"]) == 47 and pg_map["decay"]["weight_decay"] == 0.01
        assert len(pg_map["no_decay"]["params"]) == 32 and pg_map["no_decay"]["weight_decay"] == 0.0
        assert len(pg_map["codebooks"]["params"]) == 2 and pg_map["codebooks"]["weight_decay"] == 0.0
        assert abs(pg_map["codebooks"]["lr_scale"] - 0.25) < 1e-12

        n_qat = model.set_nvfp4_qat(True)
        assert n_qat == 47, f"expected 47 NVFP4 linear matrices (fc + sel_h + 5*9), got {n_qat}"

        embed_w = torch.randn(128, H, dtype=torch.bfloat16)
        lm_head_w = torch.randn(128, H, dtype=torch.bfloat16)
        seq = list(iter_shard_sequences(tmp / "shard_fp8.bin"))[0]
        ema = comp["ModelEMA"](model, decay=0.99)
        st = comp["sequence_step_backward"](
            model, seq, embed_w, lm_head_w, torch.device("cpu"), 8, 7.0, 1.0, 14, 1.0, rng,
            eal_weight=1.5, chain_anchor_frac=0.5, pred_sample_prob=0.25, bf16_amp=False,
        )
        assert st["rows"] > 0 and math.isfinite(st["loss"]) and st["loss"] > 0.0 and math.isfinite(st["eal_wtv"]), st
        assert any(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        ema.update(model)
        ema_bf16 = ema.export_state_dict_bf16()
        assert len(ema_bf16) == 81 and all(v.dtype == torch.bfloat16 for v in ema_bf16.values())

        # Optional safetensors round-trip if installed
        try:
            import safetensors.torch  # type: ignore

            cfg_json = tmp / "config.json"
            cfg_json.write_text(json.dumps({"dflash_config": {"block_size": 8}}), encoding="utf-8")
            export_dir = tmp / "export_ckpt"
            comp["save_bf16_checkpoint"](ema_bf16, cfg_json, export_dir, 5)
            reloaded = safetensors.torch.load_file(str(export_dir / "model.safetensors"))
            assert len(reloaded) == 81 and set(reloaded.keys()) == set(names_81)
        except ImportError:
            pass

    print("PASS: train_dflash2_local --self-test (full PyTorch: 81-tensor schema, EXTHID01 round-trip, NVFP4 4/6 STE parity, loss+EMA+export)")
    return 0


def _write_smoke_shard(path: Path, seqs: list[dict[str, Any]], H: int, layers: list[int]) -> None:
    """EXTHID01 writer for tests: seqs carry seq_id, token_ids, scored_mask, taps [L,T,H] f32, hid [S,H] f32."""
    flags = FLAG_TAP_FP8 | FLAG_DETERMINISTIC_PREFILL
    layers_pad = layers + [0] * (8 - len(layers))
    finite_codes = np.array([i for i in range(256) if not math.isnan(float(FP8_E4M3_LUT[i]))], dtype=np.uint8)
    finite_vals = FP8_E4M3_LUT[finite_codes]
    order = np.argsort(finite_vals)
    sv, scodes = finite_vals[order], finite_codes[order]
    with path.open("wb") as fh:
        fh.write(struct.pack(SHARD_HEADER_FMT, SHARD_MAGIC, SHARD_VERSION, flags, H, len(layers), *layers_pad,
                             len(seqs), sum(len(s["token_ids"]) for s in seqs),
                             sum(int(np.sum(s["scored_mask"])) for s in seqs)))
        for s in seqs:
            toks = np.asarray(s["token_ids"], dtype="<i4")
            mask = np.asarray(s["scored_mask"], dtype=np.uint8)
            taps = s["taps"]
            n = toks.size
            fh.write(struct.pack(SEQ_HEADER_FMT, s["seq_id"], n, 0, n, int(mask.sum()), 0, 0))
            fh.write(toks.tobytes())
            fh.write(mask.tobytes())
            rmax = np.max(np.abs(taps), axis=-1)
            sc = np.where(rmax > 0, np.maximum(rmax / FP8_E4M3_MAX, 1e-30), 1.0).astype(np.float32)
            scaled = np.clip(taps / sc[..., None], -FP8_E4M3_MAX, FP8_E4M3_MAX).reshape(-1)
            idx = np.searchsorted(sv, scaled)
            hi = np.minimum(idx, len(sv) - 1)
            lo = np.maximum(idx - 1, 0)
            q = np.where(np.abs(sv[hi] - scaled) < np.abs(scaled - sv[lo]), scodes[hi], scodes[lo]).astype(np.uint8)
            fh.write(q.tobytes())
            fh.write(sc.astype("<f4").tobytes())
            fh.write(f32_to_bf16_u16_np(s["hid"]).tobytes())


def build_smoke_fixture(root: Path, *, lora_sha: str | None = "ab" * 32, sid0: int = 1000,
                        task_groups: bool = False) -> dict[str, Any]:
    """Tiny but complete trainer fixture: drafter dir, base-model embeds, lm_head, 2 dump dirs + manifests."""
    torch, _, _ = _import_torch()
    from safetensors.torch import save_file  # type: ignore

    rng = np.random.default_rng(99)
    H, V, layers = 64, 128, [19, 23, 27, 31, 35]
    cfg_json = {
        "hidden_size": H, "intermediate_size": 128, "num_hidden_layers": 5, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "vocab_size": V, "rms_norm_eps": 1e-6, "rope_theta": 1e7,
        "sliding_window": 64, "is_causal": True,
        "dflash_config": {"block_size": 8, "mask_token_id": V - 1, "conv_kernel_size": 2, "conv_group_size": 16,
                          "selector_rank": 16, "selector_top_k": 8, "target_layer_ids": layers},
    }
    drafter = root / "init_drafter"
    drafter.mkdir(parents=True)
    (drafter / "config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    comp = build_torch_components()
    cfg = comp["DFlash2Config"].from_dir(drafter)
    torch.manual_seed(5)
    m = comp["DFlash2DraftModel"](cfg)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "codebook" in n or "base_kernel" in n:
                p.normal_(0.0, 0.05)
    save_file({k: v.detach().to(torch.bfloat16).contiguous() for k, v in m.state_dict().items()},
              str(drafter / "model.safetensors"))
    base = root / "base"
    base.mkdir()
    embed = torch.randn(V, H, dtype=torch.float32) * 0.5
    save_file({"model.language_model.embed_tokens.weight": embed.to(torch.bfloat16)}, str(base / "model-00001.safetensors"))
    (base / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"model.language_model.embed_tokens.weight": "model-00001.safetensors"}}), encoding="utf-8")
    lm_head = (rng.standard_normal((V, H)) * 0.3).astype(np.float32)
    lm_path = root / "lm_head.bf16"
    f32_to_bf16_u16_np(lm_head).tofile(lm_path)
    lm_rt = bf16_u16_to_f32_np(f32_to_bf16_u16_np(lm_head))
    dirs = []
    sid = sid0
    for d in range(2):
        dd = root / f"dump_gpu{d}"
        dd.mkdir()
        seqs = []
        for _ in range(14):
            n = int(rng.integers(40, 96))
            prompt = int(rng.integers(8, 16))
            mask = np.zeros(n, dtype=np.uint8)
            mask[prompt - 1:n - 1] = 1
            hid = (rng.standard_normal((int(mask.sum()), H)) * 0.6).astype(np.float32)
            hid_rt = bf16_u16_to_f32_np(f32_to_bf16_u16_np(hid))
            toks = rng.integers(1, V - 2, size=n).astype(np.int32)
            # On-policy greedy: each next token is the target argmax of the previous scored position.
            sc_pos = np.flatnonzero(mask)
            toks[sc_pos + 1] = np.argmax(hid_rt @ lm_rt.T, axis=-1)
            taps = (rng.standard_normal((n, len(layers), H)) * 0.5).astype(np.float32)
            seqs.append({"seq_id": sid, "token_ids": toks, "scored_mask": mask, "taps": taps, "hid": hid})
            sid += 1
        _write_smoke_shard(dd / "shard_00000.bin", seqs, H, layers)
        (dd / "manifest.json").write_text(json.dumps({
            "format": "extensa_hidden_shard_v1", "mode": "prefill", "model_dir": "/models/qwen4-35b-a3b-nvfp4",
            "lora_dir": "/models/lora", "lora_path": "/models/lora/adapter_model.safetensors", "lora_sha256": lora_sha,
            "lora_scale": 1.0, "lora_merged_pairs": 160, "kv_mode": "int4", "ctx": 32768, "max_seq_len": 32768,
            "total_sequences": len(seqs), "total_tokens": int(sum(len(s["token_ids"]) for s in seqs)),
            "shards": [{"file": "shard_00000.bin"}]}), encoding="utf-8")
        if task_groups:
            # Teacher variants of prompt k share task group k (same scheme as 02_dump_hidden_parallel.sh).
            (dd / "task_groups.json").write_text(json.dumps({"format": "extensa_task_groups_v1", "groups": {
                str(x["seq_id"]): 500 + (x["seq_id"] - sid0) for x in seqs}}), encoding="utf-8")
        dirs.append(dd)
    return {"drafter": drafter, "base": base, "lm_head": lm_path, "dirs": dirs}


def smoke_train_argv(fx: dict[str, Any], out_dir: Path, global_batch: int) -> list[str]:
    argv = []
    for d in fx["dirs"]:
        argv += ["--shards-dir", str(d)]
    return argv + [
        "--lm-head", str(fx["lm_head"]), "--base-model", str(fx["base"]), "--init-drafter", str(fx["drafter"]),
        "--out-dir", str(out_dir), "--device", "cpu", "--no-bf16-amp", "--epochs", "2", "--global-batch",
        str(global_batch), "--qat-frac", "0.25", "--val-frac", "0.2", "--val-every-frac", "0.5", "--max-anchors", "16",
        "--loss-chunk", "14", "--val-anchors", "16", "--save-every-steps", "0", "--log-every", "5",
        "--expect-lora-sha256", "ab" * 32, "--expect-kv-mode", "int4", "--lr", "2e-3", "--qat-lr-start", "1e-3",
    ]


def smoke_test(world: int) -> int:
    """End-to-end CPU smoke test of the real train_main (no GPU, no real shards)."""
    torch, _, _ = _import_torch()
    from safetensors.torch import load_file  # type: ignore

    with tempfile.TemporaryDirectory(prefix="dflash2_smoke_") as td:
        root = Path(td)
        fx = build_smoke_fixture(root)

        # Guards: null LoRA, mismatched LoRA / KV mode, missing manifest, duplicate ids, truncated shard.
        null_root = root / "null"
        null_root.mkdir()
        fx_null = build_smoke_fixture(null_root, lora_sha=None)
        for kwargs, needle in (
            ({"expect_lora_sha256": None, "allow_no_lora": False, "expect_kv_mode": None}, "NO LoRA"),
        ):
            try:
                collect_shard_provenance(fx_null["dirs"], **kwargs)
                raise AssertionError("null LoRA must be refused")
            except ValueError as e:
                assert needle in str(e), str(e)
        assert collect_shard_provenance(fx_null["dirs"], expect_lora_sha256=None, allow_no_lora=True,
                                        expect_kv_mode=None)["lora_sha256"] is None
        for kwargs, needle in (
            ({"expect_lora_sha256": "cd" * 32, "allow_no_lora": False, "expect_kv_mode": None}, "expect-lora-sha256"),
            ({"expect_lora_sha256": None, "allow_no_lora": False, "expect_kv_mode": "int8"}, "expect-kv-mode"),
        ):
            try:
                collect_shard_provenance(fx["dirs"], **kwargs)
                raise AssertionError(f"provenance guard should fail: {needle}")
            except ValueError as e:
                assert needle in str(e), str(e)
        try:
            collect_shard_provenance([fx["dirs"][0], fx_null["dirs"][0]], expect_lora_sha256=None,
                                     allow_no_lora=True, expect_kv_mode=None)
            raise AssertionError("mixed LoRA dumps must be refused")
        except ValueError as e:
            assert "disagree on lora_sha256" in str(e), str(e)
        try:
            build_sequence_index([fx["dirs"][0], fx["dirs"][0]], None, 64)
            raise AssertionError("duplicate seq ids must be refused")
        except ValueError as e:
            assert "duplicate seq_id" in str(e), str(e)
        trunc = root / "trunc"
        trunc.mkdir()
        raw = (fx["dirs"][0] / "shard_00000.bin").read_bytes()
        (trunc / "shard_00000.bin").write_bytes(raw[:-7])
        try:
            build_sequence_index([trunc], None, 64)
            raise AssertionError("truncated shard must be refused")
        except ValueError as e:
            assert "truncated" in str(e) or "walked" in str(e), str(e)

        # Index + random access round-trip and deterministic split.
        idx = build_sequence_index(fx["dirs"], [19, 23, 27, 31, 35], 64)
        assert len(idx.entries) == 28
        seq_a = read_indexed_sequence(idx, idx.entries[17])
        seq_b = [s for s in iter_shard_sequences(fx["dirs"][1] / "shard_00000.bin")][3]
        assert seq_a.seq_id == seq_b.seq_id and np.array_equal(seq_a.token_ids, seq_b.token_ids)
        comp = build_torch_components()
        dec = comp["seq_taps_to_device"](seq_a, seq_a.tap_span_len, torch.device("cpu")).numpy()
        assert np.allclose(dec, seq_b.taps_f32, atol=1e-6), "device FP8 tap decode must match the NumPy LUT"
        tr, va = split_train_val(idx.entries, 0.2, 0)
        tr2, va2 = split_train_val(list(reversed(idx.entries)), 0.2, 0)
        assert {e.seq_id for e in va} == {e.seq_id for e in va2} and va and tr
        assert not ({e.seq_id for e in tr} & {e.seq_id for e in va})

        # Verify-window simulators against hand-computed cases.
        assert sim_quantize_all_vram_width(2, 8) == 3 and sim_quantize_all_vram_width(6, 8) == 8
        assert sim_causal_trim_mode2([0.99] * 7) == 8
        assert sim_causal_trim_mode2([0.1] * 7) == 3  # kmin=2 drafts -> V=3
        assert sim_choose_verify_window_mode0([0.99] * 7, SIM_COST_DEFAULTS) == 8
        assert sim_choose_verify_window_mode0([0.02] * 7, SIM_COST_DEFAULTS) == 3
        s = new_val_sums()
        tgt = np.array([[1, 2, 3, 4, 5, 6, 7]])
        accumulate_val_block(s, np.array([[1, 2, 3, 9, 5, 6, 7]]), tgt, tgt, np.full((1, 7), 0.9),
                             np.full((1, 7), 0.9), SIM_COST_DEFAULTS, 0.22)
        f = finalize_val_sums(s)
        assert f["tok_per_round_b8"] == 4.0 and f["slot_cond_greedy_acc"][:4] == [1.0, 1.0, 1.0, 0.0], f
        assert f["slot_cond_events"] == [1, 1, 1, 1, 0, 0, 0], f

        # LR schedule: warmup, BF16 cosine to qat_lr_start, QAT cosine to qat_lr_end.
        kw = dict(total_steps=100, warmup_steps=4, qat_start_step=82, lr=4.5e-5, qat_lr_start=1e-5, qat_lr_end=1e-6)
        assert abs(lr_at_step(0, **kw) - 4.5e-5 / 4) < 1e-12 and abs(lr_at_step(4, **kw) - 4.5e-5) < 1e-12
        assert abs(lr_at_step(82, **kw) - 1e-5) < 1e-12 and abs(lr_at_step(100, **kw) - 1e-6) < 1e-9
        assert lr_at_step(81, **kw) > 1e-5

        # Full single-process run through the real CLI entry point.
        out1 = root / "out_w1"
        rc = main(smoke_train_argv(fx, out1, 2))
        assert rc == 0, rc
        summ = json.loads((out1 / "val_summary.json").read_text())
        for key in ("step0_init", "bf16_pre_qat_ema", "qat_final", "qat_final_ema"):
            assert key in summ["results"] and summ["results"][key]["full_window_anchors"] > 0, (key, summ)
        assert summ["winner"] in ("step0_init", "bf16_pre_qat_ema", "qat_final", "qat_final_ema"), summ["winner"]
        best = max(v["score"] for v in summ["results"].values() if v)
        assert summ["results"][summ["winner"]]["score"] == best, "winner must be the best held-out score, init included"
        assert summ["winner_is_init"] == (summ["winner"] == "step0_init")
        assert summ["lora_sha256"] == "ab" * 32 and len(summ["history"]) >= 1
        names = set(expected_dflash2_tensor_names(5))
        for ck in ("ckpt-final", "ckpt-ema", "ckpt-pre-qat"):
            sd = load_file(str(out1 / ck / "model.safetensors"))
            assert set(sd) == names and all(v.dtype == torch.bfloat16 for v in sd.values()), ck
            meta = json.loads((out1 / ck / "checkpoint_state.json").read_text())
            assert meta["lora_sha256"] == "ab" * 32
        init_sd = load_file(str(fx["drafter"] / "model.safetensors"))
        fin_sd = load_file(str(out1 / "ckpt-final" / "model.safetensors"))
        assert any(not torch.equal(init_sd[k], fin_sd[k]) for k in names), "training must change the weights"
        man = json.loads((out1 / "manifest.json").read_text())
        assert man["qat_steps"] >= 1 and man["run"]["grad_accum_per_rank"] == 2

        # --dry-run validates everything and writes nothing; --preflight-32k (short here) writes nothing.
        out_dry = root / "out_dry"
        assert main(smoke_train_argv(fx, out_dry, 2) + ["--dry-run"]) == 0 and not out_dry.exists()
        out_pf = root / "out_pf"
        assert main(smoke_train_argv(fx, out_pf, 2) + ["--preflight-32k", "--preflight-seq-len", "80"]) == 0
        assert not out_pf.exists(), "preflight must not write"

        # Mixed LoRA v071 + base teachers: exactly {expected, null}, both receipts, group-disjoint split.
        mix_root = root / "mix"
        mix_root.mkdir()
        fxl = build_smoke_fixture(mix_root / "lora", sid0=1000, task_groups=True)
        fxb = build_smoke_fixture(mix_root / "base", lora_sha=None, sid0=5000, task_groups=True)
        fxo = build_smoke_fixture(mix_root / "other", lora_sha="cd" * 32, sid0=9000, task_groups=True)
        mixed_dirs = fxl["dirs"] + fxb["dirs"]
        prov = collect_shard_provenance(mixed_dirs, expect_lora_sha256="ab" * 32, allow_no_lora=False,
                                        expect_kv_mode="int4", allow_mixed_lora_base=True)
        assert prov["teachers"] == ["base", "lora"] and prov["lora_sha256"] == "ab" * 32
        for dirs_, kw, needle in (
            (fxl["dirs"] + fxo["dirs"], {"expect_lora_sha256": "ab" * 32}, "neither the expected adapter"),
            (mixed_dirs, {"expect_lora_sha256": None}, "requires --expect-lora-sha256"),
            (fxl["dirs"], {"expect_lora_sha256": "ab" * 32}, "needs both LoRA and base"),
        ):
            try:
                collect_shard_provenance(dirs_, allow_no_lora=False, expect_kv_mode=None, allow_mixed_lora_base=True, **kw)
                raise AssertionError(f"mixed guard should fail: {needle}")
            except ValueError as e:
                assert needle in str(e), str(e)

        def receipt(path: Path, sha: str | None, ok: bool = True) -> Path:
            side = {"lora_sha256": sha, "kv_mode": "int4"}
            path.write_text(json.dumps({"pass": ok, "provenance": {"prefill": side, "decode": side},
                                        "logits": {"mean_kld": 0.01}, "kld_gate_mode": "paired_noise_floor"}))
            return path
        r_l, r_b = receipt(mix_root / "r_lora.json", "ab" * 32), receipt(mix_root / "r_base.json", None)
        assert len(verify_parity_receipts([r_l, r_b], ["base", "lora"], expect_lora_sha256="ab" * 32,
                                          expect_kv_mode="int4")) == 2
        for reps_, needle in (([r_l], "teacher(s) ['base']"),
                              ([r_l, receipt(mix_root / "r_bad.json", "cd" * 32)], "not the expected"),
                              ([r_l, receipt(mix_root / "r_fail.json", None, ok=False)], "not a pass")):
            try:
                verify_parity_receipts(reps_, ["base", "lora"], expect_lora_sha256="ab" * 32, expect_kv_mode="int4")
                raise AssertionError(f"receipt guard should fail: {needle}")
            except ValueError as e:
                assert needle in str(e), str(e)
        groups = load_task_groups(mixed_dirs, require=True)
        midx = build_sequence_index(mixed_dirs, [19, 23, 27, 31, 35], 64)
        mtr, mva = split_train_val(midx.entries, 0.25, 0, groups)
        g_tr, g_va = {groups[e.seq_id] for e in mtr}, {groups[e.seq_id] for e in mva}
        assert mva and mtr and not (g_tr & g_va), "task groups must not straddle train/val"
        assert {e.seq_id for e in mva} == {e.seq_id for e in midx.entries if groups[e.seq_id] in g_va
                                          and e.num_scored >= 2}, "both teacher variants of a val group are val"
        try:
            load_task_groups(mixed_dirs[:1] + [fx["dirs"][0]], require=True)
            raise AssertionError("partial task_groups.json must be refused")
        except ValueError as e:
            assert "all or none" in str(e), str(e)
        mix_argv = [a for a in smoke_train_argv(fx, root / "out_mix", 2) if a not in ("--shards-dir",)]
        mix_argv = [a for a in mix_argv if not a.startswith(str(root / "dump_gpu"))]
        for d in mixed_dirs:
            mix_argv += ["--shards-dir", str(d)]
        mix_argv += ["--allow-mixed-lora-base", "--parity-report", str(r_l), "--parity-report", str(r_b),
                     "--require-parity-receipt", "--epochs", "1"]
        assert main(mix_argv) == 0
        msum = json.loads((root / "out_mix" / "val_summary.json").read_text())
        mman = json.loads((root / "out_mix" / "manifest.json").read_text())
        assert mman["provenance"]["mixed_lora_base"] and len(mman["provenance"]["parity"]) == 2, mman["provenance"]
        # 70/30 teacher weighting: per-teacher loss weights in the run config + realized shares logged.
        tw = mman["run"]["teacher_loss_weights"]
        assert set(tw) == {"lora", "base"} and mman["run"]["lora_target_frac"] == 0.7, mman["run"]
        mix_real = mman["teacher_mix_realized"]
        assert set(mix_real) == {"lora", "base"}, mix_real
        assert all(v["seqs"] > 0 and v["scored_tokens"] > 0 for v in mix_real.values()), mix_real
        wl = {t: mix_real[t]["weighted_loss"] for t in mix_real}
        lora_wl_share = wl["lora"] / (wl["lora"] + wl["base"])
        raw_seq_share = mix_real["lora"]["seqs"] / sum(v["seqs"] for v in mix_real.values())
        # The fixture's two teachers have equal train counts (raw share 0.5); the loss weighting must
        # pull the realized weighted-loss share to the 70/30 target, not leave it at the count ratio.
        assert abs(lora_wl_share - 0.7) < 0.15, (lora_wl_share, mix_real)
        assert abs(lora_wl_share - 0.7) < abs(raw_seq_share - 0.7), (lora_wl_share, raw_seq_share)
        try:
            main([a for a in mix_argv if a != "--allow-mixed-lora-base"] + ["--out-dir", str(root / "out_mix2")])
            raise AssertionError("mixed dumps without --allow-mixed-lora-base must be refused")
        except ValueError as e:
            assert "NO LoRA" in str(e) or "disagree on lora_sha256" in str(e), str(e)
        try:  # even with --allow-no-lora, an unsanctioned LoRA+base mix is refused
            main([a for a in mix_argv if a != "--allow-mixed-lora-base"] + ["--allow-no-lora", "--out-dir",
                                                                             str(root / "out_mix3")])
            raise AssertionError("LoRA+base mix without --allow-mixed-lora-base must be refused")
        except ValueError as e:
            assert "expect-lora-sha256" in str(e) or "disagree on lora_sha256" in str(e), str(e)
        try:  # and without any expected SHA the teachers still may not mix
            collect_shard_provenance(mixed_dirs, expect_lora_sha256=None, allow_no_lora=True, expect_kv_mode=None)
            raise AssertionError("LoRA+base mix must be refused")
        except ValueError as e:
            assert "disagree on lora_sha256" in str(e), str(e)
        assert msum["winner"] is not None

        if world > 1:
            import subprocess

            try:
                import torch.distributed as _dist  # noqa: F401
                has_dist = _dist.is_available()
            except ImportError:
                has_dist = False
            if not has_dist:
                print("[smoke] torch.distributed unavailable; skipping multi-process check")
            else:
                out2 = root / "out_w2"
                cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
                       str(Path(__file__).resolve())] + smoke_train_argv(fx, out2, 2)
                env = dict(os.environ, OMP_NUM_THREADS="1")
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
                if proc.returncode != 0:
                    print(proc.stdout[-4000:], proc.stderr[-4000:])
                    raise AssertionError(f"torchrun world={world} exited {proc.returncode}")
                summ2 = json.loads((out2 / "val_summary.json").read_text())
                man2 = json.loads((out2 / "manifest.json").read_text())
                assert man2["run"]["world_size"] == world and man2["run"]["grad_accum_per_rank"] == 2 // world
                assert man2["optimizer_steps"] == man["optimizer_steps"], (man2["optimizer_steps"], man["optimizer_steps"])
                # Same global batch => same sequences per step and per-sequence RNG => same training.
                assert summ2["results"]["step0_init"] == {**summ["results"]["step0_init"],
                                                          "sec": summ2["results"]["step0_init"]["sec"]}
                sd1 = load_file(str(out1 / "ckpt-final" / "model.safetensors"))
                sd2 = load_file(str(out2 / "ckpt-final" / "model.safetensors"))
                worst = max(float((sd1[k].float() - sd2[k].float()).abs().max()) for k in names)
                assert worst < 5e-3, f"world={world} weights diverge from world=1 (max abs diff {worst})"
                print(f"[smoke] torchrun world={world} matches world=1 (max abs weight diff {worst:.2e})")
                # A rank that raises mid-step must take the whole job down, not hang its peer in all_reduce.
                t_f = time.time()
                cmd_f = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
                         str(Path(__file__).resolve())] + smoke_train_argv(fx, root / "out_fail", 2) + [
                         "--test-fail-rank", "1", "--dist-timeout-min", "10"]
                pf = subprocess.run(cmd_f, env=env, capture_output=True, text=True, timeout=300)
                assert pf.returncode != 0 and "injected failure on rank 1" in pf.stderr, (pf.returncode, pf.stderr[-2000:])
                assert not (root / "out_fail" / "val_summary.json").exists()
                print(f"[smoke] injected rank-1 failure aborted the job in {time.time() - t_f:.0f}s (no hang)")
    print("PASS: train_dflash2_local --smoke-test (guards, index/split, simulators, LR schedule, dry-run + "
          "preflight write nothing, rank-failure abort, mixed LoRA/base guard + receipts + group-disjoint split + mixed run "
          "with 70/30 teacher loss weighting + realized shares, "
          f"train+QAT+val+export{', multi-process equivalence' if world > 1 else ''})")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards-dir", type=Path, action="append", default=None,
                    help="dump-hidden output dir with manifest.json (repeat once per parallel dump)")
    ap.add_argument("--lm-head", type=Path, default=None, help="Q6_32-dequantized lm_head.bf16 exported by dump-hidden")
    ap.add_argument("--base-model", type=Path, default=None, help="Base Qwen4-35B-A3B model dir (for embed_tokens.weight)")
    ap.add_argument("--init-drafter", type=Path, default=None, help="Warm-start B=8 DFlash2 dir (incoai / RadixArk)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for checkpoints & metrics")
    ap.add_argument("--device", default="", help="Torch device for single-process runs (torchrun uses cuda:LOCAL_RANK)")
    ap.add_argument("--epochs", type=float, default=1.0, help="Training epochs over the train split (default 1.0)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on optimizer steps (0 = no cap)")
    ap.add_argument("--global-batch", type=int, default=32,
                    help="Sequences per optimizer step across ALL ranks (default 32; per-rank accum = global / world)")
    ap.add_argument("--qat-frac", type=float, default=0.18,
                    help="Final fraction of steps trained with NVFP4 4/6 QAT STE (default 0.18; 0 disables)")
    ap.add_argument("--qat-skip-sensitive", action="store_true", help="Exclude sel_h and conv kernel_projection from QAT")
    ap.add_argument("--lr", type=float, default=4.5e-5, help="Peak BF16-phase learning rate (default 4.5e-5)")
    ap.add_argument("--qat-lr-start", type=float, default=1e-5, help="LR at QAT start (default 1e-5)")
    ap.add_argument("--qat-lr-end", type=float, default=1e-6, help="Final QAT LR (default 1e-6)")
    ap.add_argument("--warmup-frac", type=float, default=0.04, help="Linear warmup fraction of all steps (default 0.04)")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay on linear matrices (default 0.01)")
    ap.add_argument("--codebook-lr-scale", type=float, default=0.25, help="LR multiplier for selector codebooks (default 0.25)")
    ap.add_argument("--anchor-pull", type=float, default=0.0, help="Proximal pull toward init weights (default 0.0 = off)")
    ap.add_argument("--ema-decay", type=float, default=0.995, help="EMA decay (default 0.995)")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-anchors", type=int, default=512, help="Max anchors sampled per sequence (default 512)")
    ap.add_argument("--slot-gamma", "--gamma", dest="slot_gamma", type=float, default=12.0,
                    help="Slot weight decay exp(-j/gamma); larger keeps deep slots 5-7 trained (default 12)")
    ap.add_argument("--selector-weight", type=float, default=1.0, help="Weight on soft selector KL (default 1.0)")
    ap.add_argument("--eal-weight", type=float, default=0.45, help="Light WTV+EAL weight (default 0.45; 0 disables)")
    ap.add_argument("--eal-warmup-frac", type=float, default=0.20, help="Linear ramp of the EAL weight (default 0.20)")
    ap.add_argument("--chain-anchor-frac", type=float, default=0.50, help="Fraction of anchors in consecutive chains")
    ap.add_argument("--pred-sample-prob", type=float, default=0.25, help="Scheduled predecessor sampling prob (default 0.25)")
    ap.add_argument("--loss-chunk", type=int, default=512, help="Vocab loss chunk rows, whole anchors (default 512)")
    ap.add_argument("--no-bf16-amp", action="store_true", help="Disable CUDA BF16 autocast")
    ap.add_argument("--save-every-steps", type=int, default=250, help="Periodic EMA crash-save interval (0 disables)")
    ap.add_argument("--expect-lora-sha256", type=str, default=None, help="Require every manifest lora_sha256 to match")
    ap.add_argument("--allow-no-lora", action="store_true", help="Permit dumps made WITHOUT a LoRA (base-model drafter)")
    ap.add_argument("--expect-kv-mode", choices=["int8", "int4"], default=None, help="Require every manifest kv_mode")
    ap.add_argument("--parity-report", type=Path, action="append", default=None,
                    help="Passing verify_dump_hidden_parity.py JSON report; one per teacher (repeatable)")
    ap.add_argument("--allow-mixed-lora-base", action="store_true",
                    help="Admit exactly {--expect-lora-sha256 adapter, base/null} dumps (both required, each with its "
                         "own parity receipt and task_groups.json for a group-disjoint split)")
    ap.add_argument("--lora-target-frac", type=float, default=0.70,
                    help="Target LoRA share of the gradient in --allow-mixed-lora-base mode (default 0.70 = "
                         "70/30 LoRA/base). Each sequence's loss is weighted by target-share/teacher-count "
                         "(mean weight 1) so the realized gradient mix matches this ratio instead of "
                         "drifting with per-teacher sequence counts and lengths")
    ap.add_argument("--preflight-32k", action="store_true",
                    help="One synthetic BF16 + NVFP4-QAT step at --preflight-seq-len, report peak memory, exit")
    ap.add_argument("--preflight-seq-len", type=int, default=32768)
    ap.add_argument("--preflight-max-frac", type=float, default=0.92,
                    help="Fail the preflight when peak reserved memory exceeds this fraction of the device")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate provenance, receipts, index and split; load no weights and write nothing")
    ap.add_argument("--require-parity-receipt", action="store_true", help="Refuse to train without a passing parity report")
    ap.add_argument("--val-frac", type=float, default=0.025, help="Held-out fraction by sequence id (default 0.025)")
    ap.add_argument("--val-max-seqs", type=int, default=384, help="Cap on held-out sequences evaluated (default 384)")
    ap.add_argument("--val-anchors", type=int, default=64, help="Anchors per held-out sequence (default 64)")
    ap.add_argument("--val-every-frac", type=float, default=0.2, help="Validate the EMA every this fraction (default 0.2)")
    ap.add_argument("--sim-verify-fixed-ms", type=float, default=SIM_COST_DEFAULTS["verify_fixed_ms"])
    ap.add_argument("--sim-draft-overhead-ms", type=float, default=SIM_COST_DEFAULTS["draft_overhead_ms"])
    ap.add_argument("--sim-verify-var-ms", type=float, default=SIM_COST_DEFAULTS["verify_var_ms"])
    ap.add_argument("--sim-trim-tau", type=float, default=0.22, help="Mode-2 greedy causal trim tau (default 0.22)")
    ap.add_argument("--prefetch", type=int, default=2, help="Background sequence reader threads (default 2)")
    ap.add_argument("--dist-timeout-min", type=int, default=30, help="torch.distributed collective timeout (minutes)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-fail-rank", type=int, default=-1, help=argparse.SUPPRESS)  # smoke test: abort path
    ap.add_argument("--self-test", action="store_true", help="Run the built-in unit self-test")
    ap.add_argument("--smoke-test", action="store_true", help="Run the end-to-end CPU smoke test (needs torch)")
    ap.add_argument("--smoke-world", type=int, default=2, help="Processes for the smoke test torchrun check (1 skips)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.smoke_test:
        return smoke_test(args.smoke_world)
    missing = [flag for flag, val in (("--shards-dir", args.shards_dir), ("--lm-head", args.lm_head),
                                      ("--base-model", args.base_model), ("--init-drafter", args.init_drafter),
                                      ("--out-dir", args.out_dir)) if not val]
    if missing:
        ap.error("missing required arguments: " + ", ".join(missing))
    if not 0.0 <= args.qat_frac < 1.0:
        ap.error("--qat-frac must be in [0, 1)")
    if not 0.0 <= args.lora_target_frac <= 1.0:
        ap.error("--lora-target-frac must be in [0, 1]")
    if args.prefetch < 1 or args.global_batch < 1:
        ap.error("--prefetch and --global-batch must be >= 1")
    try:
        return train_main(args)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, SystemExit):
            raise
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            # A raising rank must not unwind into collectives its peers will never join; hard-exit so torchrun
            # sees the failure and terminates every worker (no hang until the NCCL timeout).
            import traceback
            traceback.print_exc()
            print(f"[dflash2-local] rank {os.environ.get('RANK', '?')} FAILED: {exc!r}; aborting the job",
                  file=sys.stderr, flush=True)
            sys.stderr.flush()
            sys.stdout.flush()
            os._exit(1)
        raise


if __name__ == "__main__":
    sys.exit(main())
