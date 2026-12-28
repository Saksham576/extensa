#!/usr/bin/env python3
"""Step-0 Decode-Parity Verification Gate for `extensa dump-hidden`.

Compares `extensa dump-hidden` prefill taps `[19, 23, 27, 31, 35]` and post-mixer
`final_hidden` logits (computed against Q6_32-dequantized `lm_head.bf16`) against live
`forward_chunk(B=8)` decode (`--parity-decode`) on short + 2K-token prompts.

Option A Calibrated Step-0 Gate (default; exits non-zero on failure):
  - Evaluates KLD and tap cosine strictly on GPU-prefill sequences (no short-row dilution)
    plus a full per-sequence breakdown.
  - Calibrated KLD limit: BF16-dense prefill passes when GPU-prefill mean KLD matches or
    beats the engine's own `decode B=1 vs B=8` noise floor (floored at 0.005) AND stays
    <= 0.025 (`--kld-cap`, matching STABILITY.md BF16-gold KLD). Pass `--strict` for the
    hard 0.005 diagnostic ceiling.
  - Mean tap cosine similarity >= 0.999 (--cos-limit) across ALL tap layers.
  - Coverage gate: ALL sequences with len >= 96 MUST execute GPU prefill (`gpu_prefill_rows > 0`).
  - Mandatory header invariants: prefill shard MUST have fp4_tc=0 & deterministic_prefill=1.

Usage:
  # 1. Compare pre-dumped prefill vs --parity-decode directories:
  python3 tools/verify_dump_hidden_parity.py \\
      --prefill-dir /tmp/dh_prefill --decode-dir /tmp/dh_decode \\
      [--lm-head /tmp/dh_prefill/lm_head.bf16] [--noise-floor-dir /tmp/dh_decode_b1]

  # 2. End-to-end live run (short + 112 + 2K prompts) invoking ./build/extensa:
  python3 tools/verify_dump_hidden_parity.py \\
      --extensa ./build/extensa --model /path/to/Qwen4-35B-A3B-NVFP4 \\
      [--lora /path/to/lora] [--fp8-tc 0] [--tap-dtype fp8] [--strict]

  # 3. Built-in CPU self-test (zero GPU/torch required):
  python3 tools/verify_dump_hidden_parity.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

SHARD_MAGIC = b"EXTHID01"
SHARD_VERSION = 1
SHARD_HEADER_FMT = "<8s4I8I3Q"
SHARD_HEADER_SIZE = struct.calcsize(SHARD_HEADER_FMT)
assert SHARD_HEADER_SIZE == 80

SEQ_HEADER_FMT = "<Q6I"
SEQ_HEADER_SIZE = struct.calcsize(SEQ_HEADER_FMT)
assert SEQ_HEADER_SIZE == 32

FLAG_TAP_FP8 = 1 << 0
FLAG_PARITY_DECODE = 1 << 1
FLAG_FP4_TC = 1 << 2
FLAG_FP8_TC = 1 << 3
FLAG_DETERMINISTIC_PREFILL = 1 << 4

GPU_PREFILL_MIN_TOKENS = 96

STRICT_KLD_LIMIT = 0.005
DEFAULT_KLD_CAP = 0.025
DEFAULT_KLD_LIMIT = STRICT_KLD_LIMIT
DEFAULT_COS_LIMIT = 0.999


def compute_calibrated_kld_limit(
    *,
    strict: bool = False,
    kld_limit: float | None = None,
    kld_cap: float = DEFAULT_KLD_CAP,
    noise_floor_kld: float | None = None,
    noise_floor_margin: float = 1.0,
) -> tuple[float, str]:
    """Option A calibrated KLD ceiling.

    - strict=True: enforce hard diagnostic limit (default 0.005).
    - explicit kld_limit: honor caller-specified ceiling directly.
    - Option A (noise_floor_kld provided): allow prefill KLD up to the engine's own
      decode B=1 vs B=8 noise floor (floored at 0.005), strictly capped by kld_cap (0.025).
    - Fallback without noise floor (non-strict): enforce kld_cap (0.025).
    """
    if strict:
        return (STRICT_KLD_LIMIT if kld_limit is None else float(kld_limit)), "strict"
    if kld_limit is not None:
        return float(kld_limit), "explicit"
    if noise_floor_kld is not None:
        calibrated = min(float(kld_cap), max(STRICT_KLD_LIMIT, float(noise_floor_kld) * float(noise_floor_margin)))
        return calibrated, "calibrated_option_a"
    return float(kld_cap), "calibrated_cap"


def _build_fp8_e4m3_lut() -> np.ndarray:
    """Exact OCP / CUDA __nv_fp8_e4m3 byte -> float32 lookup table (bias=7, max=448.0)."""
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


def bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even matching CUDA __float2bfloat16_rn
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def quantize_f32_to_fp8_e4m3_rowwise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rowwise FP8 E4M3 quantization matching BlasContext::quantize_f32_to_fp8_rowwise."""
    x32 = np.asarray(x, dtype=np.float32)
    rmax = np.max(np.abs(x32), axis=-1)
    scales = np.where(rmax > 0.0, np.maximum(rmax / np.float32(448.0), np.float32(1e-30)), np.float32(1.0)).astype(np.float32)
    inv = np.where(rmax > 0.0, np.float32(1.0) / scales, np.float32(0.0)).astype(np.float32)
    scaled = np.clip(x32 * inv[..., None], -448.0, 448.0)
    # Nearest finite E4M3 code (exclude 0x7F/0xFF NaN codes)
    finite_codes = np.array([i for i in range(256) if not math.isnan(float(FP8_E4M3_LUT[i]))], dtype=np.uint8)
    finite_vals = FP8_E4M3_LUT[finite_codes]
    order = np.argsort(finite_vals)
    sorted_vals = finite_vals[order]
    sorted_codes = finite_codes[order]
    flat = scaled.reshape(-1)
    idx = np.searchsorted(sorted_vals, flat)
    idx_hi = np.minimum(idx, len(sorted_vals) - 1)
    idx_lo = np.maximum(idx - 1, 0)
    use_hi = np.abs(sorted_vals[idx_hi] - flat) < np.abs(flat - sorted_vals[idx_lo])
    best = np.where(use_hi, sorted_codes[idx_hi], sorted_codes[idx_lo])
    return best.reshape(x32.shape).astype(np.uint8), scales


@dataclass
class ShardHeader:
    version: int
    flags: int
    hidden_size: int
    num_taps: int
    tap_layers: list[int]
    num_sequences: int
    total_tokens: int
    total_scored: int

    @property
    def tap_fp8(self) -> bool:
        return bool(self.flags & FLAG_TAP_FP8)

    @property
    def parity_decode(self) -> bool:
        return bool(self.flags & FLAG_PARITY_DECODE)

    @property
    def fp4_tc(self) -> bool:
        return bool(self.flags & FLAG_FP4_TC)

    @property
    def fp8_tc(self) -> bool:
        return bool(self.flags & FLAG_FP8_TC)

    @property
    def deterministic_prefill(self) -> bool:
        return bool(self.flags & FLAG_DETERMINISTIC_PREFILL)


@dataclass
class SeqRecord:
    seq_id: int
    seq_len: int
    tap_span_start: int
    tap_span_len: int
    num_scored: int
    token_ids: np.ndarray        # [seq_len] int32
    scored_mask: np.ndarray      # [seq_len] uint8
    taps_f32: np.ndarray         # [tap_span_len, num_taps, hidden_size] float32
    final_hidden_f32: np.ndarray # [num_scored, hidden_size] float32


def read_shard_header(fh) -> ShardHeader:
    raw = fh.read(SHARD_HEADER_SIZE)
    if len(raw) != SHARD_HEADER_SIZE:
        raise ValueError(f"truncated shard header ({len(raw)} < {SHARD_HEADER_SIZE})")
    unpacked = struct.unpack(SHARD_HEADER_FMT, raw)
    magic = unpacked[0]
    if magic != SHARD_MAGIC:
        raise ValueError(f"invalid shard magic: {magic!r}")
    version, flags, hidden_size, num_taps = unpacked[1:5]
    if version != SHARD_VERSION:
        raise ValueError(f"unsupported shard version: {version}")
    if num_taps == 0 or num_taps > 8:
        raise ValueError(f"invalid num_taps: {num_taps}")
    tap_layers = list(unpacked[5 : 5 + num_taps])
    num_sequences, total_tokens, total_scored = unpacked[13:16]
    if flags & FLAG_FP4_TC:
        raise ValueError("INVALID SHARD: kHiddenFlagFp4Tc is set (W4A4 prefill is forbidden!)")
    return ShardHeader(
        version=version,
        flags=flags,
        hidden_size=hidden_size,
        num_taps=num_taps,
        tap_layers=tap_layers,
        num_sequences=num_sequences,
        total_tokens=total_tokens,
        total_scored=total_scored,
    )


def iter_shard_records(path: Path) -> tuple[ShardHeader, list[SeqRecord]]:
    with path.open("rb") as fh:
        hdr = read_shard_header(fh)
        recs: list[SeqRecord] = []
        for _ in range(hdr.num_sequences):
            raw_sh = fh.read(SEQ_HEADER_SIZE)
            if len(raw_sh) != SEQ_HEADER_SIZE:
                raise ValueError(f"{path}: truncated sequence header")
            seq_id, seq_len, tap_start, tap_len, num_scored, _, _ = struct.unpack(SEQ_HEADER_FMT, raw_sh)
            toks = np.frombuffer(fh.read(seq_len * 4), dtype="<i4").copy()
            mask = np.frombuffer(fh.read(seq_len), dtype=np.uint8).copy()
            if toks.size != seq_len or mask.size != seq_len:
                raise ValueError(f"{path}: truncated token_ids or scored_mask")
            if hdr.tap_fp8:
                raw_fp8 = np.frombuffer(fh.read(tap_len * hdr.num_taps * hdr.hidden_size), dtype=np.uint8)
                scales = np.frombuffer(fh.read(tap_len * hdr.num_taps * 4), dtype="<f4")
                if raw_fp8.size != tap_len * hdr.num_taps * hdr.hidden_size or scales.size != tap_len * hdr.num_taps:
                    raise ValueError(f"{path}: truncated FP8 taps")
                taps_f32 = FP8_E4M3_LUT[raw_fp8].reshape(tap_len, hdr.num_taps, hdr.hidden_size) * scales.reshape(
                    tap_len, hdr.num_taps, 1
                )
            else:
                raw_bf16 = np.frombuffer(fh.read(tap_len * hdr.num_taps * hdr.hidden_size * 2), dtype="<u2")
                if raw_bf16.size != tap_len * hdr.num_taps * hdr.hidden_size:
                    raise ValueError(f"{path}: truncated BF16 taps")
                taps_f32 = bf16_u16_to_f32(raw_bf16).reshape(tap_len, hdr.num_taps, hdr.hidden_size)
            raw_hid = np.frombuffer(fh.read(num_scored * hdr.hidden_size * 2), dtype="<u2")
            if raw_hid.size != num_scored * hdr.hidden_size:
                raise ValueError(f"{path}: truncated final_hidden")
            hid_f32 = bf16_u16_to_f32(raw_hid).reshape(num_scored, hdr.hidden_size)
            recs.append(
                SeqRecord(
                    seq_id=seq_id,
                    seq_len=seq_len,
                    tap_span_start=tap_start,
                    tap_span_len=tap_len,
                    num_scored=num_scored,
                    token_ids=toks,
                    scored_mask=mask,
                    taps_f32=taps_f32,
                    final_hidden_f32=hid_f32,
                )
            )
        return hdr, recs


def load_dump_dir(path: Path) -> tuple[list[ShardHeader], list[SeqRecord], dict | None]:
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if manifest is not None:
        shard_paths = [path / s["file"] for s in manifest["shards"]]
    elif path.is_file():
        shard_paths = [path]
    else:
        shard_paths = sorted(path.glob("shard_*.bin"))
    if not shard_paths:
        raise ValueError(f"no shard_*.bin files found in {path}")
    headers: list[ShardHeader] = []
    all_recs: list[SeqRecord] = []
    for sp in shard_paths:
        hdr, recs = iter_shard_records(sp)
        headers.append(hdr)
        all_recs.extend(recs)
    return headers, all_recs, manifest


def write_synthetic_shard(
    path: Path,
    flags: int,
    hidden_size: int,
    tap_layers: list[int],
    records: list[tuple[int, np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]],
) -> None:
    """Helper for tests: write EXTHID01 shard from (seq_id, token_ids, scored_mask, tap_start, taps_f32, hid_f32)."""
    tap_fp8 = bool(flags & FLAG_TAP_FP8)
    layers_padded = list(tap_layers) + [0] * (8 - len(tap_layers))
    total_tokens = sum(int(r[1].size) for r in records)
    total_scored = sum(int(r[5].shape[0]) for r in records)
    with path.open("wb") as fh:
        fh.write(
            struct.pack(
                SHARD_HEADER_FMT,
                SHARD_MAGIC,
                SHARD_VERSION,
                flags,
                hidden_size,
                len(tap_layers),
                *layers_padded,
                len(records),
                total_tokens,
                total_scored,
            )
        )
        for seq_id, toks, mask, tap_start, taps_f32, hid_f32 in records:
            seq_len = int(toks.size)
            tap_len = int(taps_f32.shape[0])
            num_scored = int(hid_f32.shape[0])
            fh.write(struct.pack(SEQ_HEADER_FMT, seq_id, seq_len, tap_start, tap_len, num_scored, 0, 0))
            fh.write(np.ascontiguousarray(toks, dtype="<i4").tobytes())
            fh.write(np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
            if tap_fp8:
                q_fp8, scales = quantize_f32_to_fp8_e4m3_rowwise(taps_f32)
                fh.write(np.ascontiguousarray(q_fp8, dtype=np.uint8).tobytes())
                fh.write(np.ascontiguousarray(scales, dtype="<f4").tobytes())
            else:
                fh.write(np.ascontiguousarray(f32_to_bf16_u16(taps_f32), dtype="<u2").tobytes())
            fh.write(np.ascontiguousarray(f32_to_bf16_u16(hid_f32), dtype="<u2").tobytes())


def rowwise_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    dot = np.sum(a64 * b64, axis=-1)
    na = np.linalg.norm(a64, axis=-1)
    nb = np.linalg.norm(b64, axis=-1)
    denom = na * nb
    return np.where(denom > 0.0, dot / np.maximum(denom, 1e-30), np.where((na == 0.0) & (nb == 0.0), 1.0, 0.0))


def kl_and_topk_per_row(gold_logits: np.ndarray, cand_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-row exact forward KL(p_gold || p_cand) and top-1 / top-5 hit masks."""
    g = gold_logits.astype(np.float64, copy=False)
    c = cand_logits.astype(np.float64, copy=False)
    if not (np.isfinite(g).all() and np.isfinite(c).all()):
        raise ValueError("non-finite logits encountered")
    winners = np.argmax(g, axis=-1)
    row_idx = np.arange(g.shape[0])
    cand_win_val = c[row_idx, winners][:, None]
    greater = np.sum(c > cand_win_val, axis=-1)
    # Deterministic tie-break by smaller vocab index (matches tools/eval_kld.py)
    equal_before = np.zeros(g.shape[0], dtype=np.int64)
    for i in range(g.shape[0]):
        w = int(winners[i])
        equal_before[i] = int(np.count_nonzero(c[i, :w] == c[i, w]))
    ranks = greater + equal_before
    is_top1 = ranks == 0
    is_top5 = ranks < 5

    g_shift = g - np.max(g, axis=-1, keepdims=True)
    c_shift = c - np.max(c, axis=-1, keepdims=True)
    exp_g = np.exp(g_shift)
    zg = np.sum(exp_g, axis=-1)
    zc = np.sum(np.exp(c_shift), axis=-1)
    prob = exp_g / zg[:, None]
    kls = np.sum(prob * (g_shift - c_shift), axis=-1) + (np.log(zc) - np.log(zg))
    kls = np.maximum(0.0, kls)
    return kls, is_top1, is_top5


def kl_and_topk_from_logits(gold_logits: np.ndarray, cand_logits: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Compute per-row exact forward KL(p_gold || p_cand) and top-1 / top-5 agreement counts."""
    kls, is_top1, is_top5 = kl_and_topk_per_row(gold_logits, cand_logits)
    return kls, int(np.sum(is_top1)), int(np.sum(is_top5))


def compute_logits_kld_streaming_detailed(
    gold_hidden: np.ndarray,
    cand_hidden: np.ndarray,
    lm_head_bf16_path: Path,
    hidden_size: int,
    row_chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute exact full-vocab per-row KLD(decode || prefill) and top-1/top-5 masks streaming over scored rows."""
    file_bytes = lm_head_bf16_path.stat().st_size
    row_bytes = hidden_size * 2
    if file_bytes == 0 or file_bytes % row_bytes != 0:
        raise ValueError(f"lm_head file size {file_bytes} not a positive multiple of {row_bytes}")
    vocab_size = file_bytes // row_bytes
    mm = np.memmap(lm_head_bf16_path, dtype="<u2", mode="r", shape=(vocab_size, hidden_size))

    # Fast PyTorch path if torch is available (uses GPU if present, else multi-threaded BLAS)
    try:
        import torch  # type: ignore

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        w_t = torch.from_numpy(np.array(mm, copy=True)).view(torch.bfloat16).to(dev)
        kls_all: list[np.ndarray] = []
        t1_all: list[np.ndarray] = []
        t5_all: list[np.ndarray] = []
        n = gold_hidden.shape[0]
        with torch.no_grad():
            for i in range(0, n, row_chunk):
                g_h = torch.from_numpy(gold_hidden[i : i + row_chunk]).to(dev, dtype=torch.float32)
                c_h = torch.from_numpy(cand_hidden[i : i + row_chunk]).to(dev, dtype=torch.float32)
                w_f = w_t.float() if dev.type == "cpu" else w_t
                if dev.type == "cuda":
                    g_log = torch.nn.functional.linear(g_h.to(torch.bfloat16), w_f).float().cpu().numpy()
                    c_log = torch.nn.functional.linear(c_h.to(torch.bfloat16), w_f).float().cpu().numpy()
                else:
                    g_log = torch.nn.functional.linear(g_h, w_f).numpy()
                    c_log = torch.nn.functional.linear(c_h, w_f).numpy()
                kls, t1, t5 = kl_and_topk_per_row(g_log, c_log)
                kls_all.append(kls)
                t1_all.append(t1)
                t5_all.append(t5)
        return np.concatenate(kls_all), np.concatenate(t1_all), np.concatenate(t5_all), vocab_size
    except ImportError:
        pass

    # Pure-NumPy chunked-vocab matmul (keeps peak RAM tiny even at 248,320 vocab!)
    n = gold_hidden.shape[0]
    kls_all_np: list[np.ndarray] = []
    t1_all_np: list[np.ndarray] = []
    t5_all_np: list[np.ndarray] = []
    vocab_tile = 16384
    for i in range(0, n, row_chunk):
        gh = np.ascontiguousarray(gold_hidden[i : i + row_chunk], dtype=np.float32)
        ch = np.ascontiguousarray(cand_hidden[i : i + row_chunk], dtype=np.float32)
        b = gh.shape[0]
        g_log = np.empty((b, vocab_size), dtype=np.float32)
        c_log = np.empty((b, vocab_size), dtype=np.float32)
        for v0 in range(0, vocab_size, vocab_tile):
            v1 = min(vocab_size, v0 + vocab_tile)
            w_tile = bf16_u16_to_f32(np.asarray(mm[v0:v1]))
            g_log[:, v0:v1] = gh @ w_tile.T
            c_log[:, v0:v1] = ch @ w_tile.T
        kls, t1, t5 = kl_and_topk_per_row(g_log, c_log)
        kls_all_np.append(kls)
        t1_all_np.append(t1)
        t5_all_np.append(t5)
    return np.concatenate(kls_all_np), np.concatenate(t1_all_np), np.concatenate(t5_all_np), vocab_size


def compute_logits_kld_streaming(
    gold_hidden: np.ndarray,
    cand_hidden: np.ndarray,
    lm_head_bf16_path: Path,
    hidden_size: int,
    row_chunk: int = 32,
) -> tuple[np.ndarray, int, int, int]:
    """Compute exact full-vocab KLD(decode || prefill) streaming over scored rows."""
    kls, t1, t5, vocab_size = compute_logits_kld_streaming_detailed(
        gold_hidden, cand_hidden, lm_head_bf16_path, hidden_size, row_chunk=row_chunk
    )
    return kls, int(np.sum(t1)), int(np.sum(t5)), vocab_size


def verify_parity(
    prefill_dir: Path,
    decode_dir: Path,
    lm_head_path: Path | None,
    kld_limit: float | None = None,
    cos_limit: float = DEFAULT_COS_LIMIT,
    expected_layers: list[int] | None = None,
    require_prefill_coverage: bool = True,
    *,
    strict: bool = False,
    kld_cap: float = DEFAULT_KLD_CAP,
    noise_floor_kld: float | None = None,
    noise_floor_margin: float = 1.0,
    min_top1_pct: float | None = None,
    expect_lora_sha256: str | None = None,
    expect_kv_mode: str | None = None,
    noise_floor: dict | None = None,
    expect_no_lora: bool = False,
    catastrophic_cos: float = 0.85,
    norm_ratio_range: tuple[float, float] = (0.8, 1.25),
) -> tuple[bool, dict]:
    pf_hdrs, pf_recs, pf_man = load_dump_dir(prefill_dir)
    dec_hdrs, dec_recs, dec_man = load_dump_dir(decode_dir)
    provenance = check_manifest_provenance(
        {"prefill": pf_man, "decode": dec_man}, expect_lora_sha256=expect_lora_sha256, expect_kv_mode=expect_kv_mode,
        expect_no_lora=expect_no_lora,
    )

    # Every shard on both sides must carry the same ordered tap layers and hidden size.
    ref_layers = list(expected_layers) if expected_layers is not None else pf_hdrs[0].tap_layers
    ref_hidden = pf_hdrs[0].hidden_size
    for side, hdrs in (("prefill", pf_hdrs), ("decode", dec_hdrs)):
        for i, h in enumerate(hdrs):
            if h.tap_layers != ref_layers:
                raise ValueError(f"{side} shard #{i} tap_layers {h.tap_layers} != expected {ref_layers}")
            if h.hidden_size != ref_hidden:
                raise ValueError(f"{side} shard #{i} hidden_size {h.hidden_size} != {ref_hidden}")

    for h in pf_hdrs:
        if h.fp4_tc:
            raise ValueError("prefill shard has FLAG_FP4_TC set (W4A4 forbidden!)")
        if h.parity_decode:
            raise ValueError("prefill shard unexpectedly has FLAG_PARITY_DECODE set")
        if not h.deterministic_prefill:
            raise ValueError("prefill shard missing FLAG_DETERMINISTIC_PREFILL")
    for h in dec_hdrs:
        if not h.parity_decode:
            raise ValueError("decode reference shard missing FLAG_PARITY_DECODE")

    tap_layers = pf_hdrs[0].tap_layers
    hidden_size = pf_hdrs[0].hidden_size
    if dec_hdrs[0].tap_layers != tap_layers or dec_hdrs[0].hidden_size != hidden_size:
        raise ValueError(
            f"tap_layers / hidden_size mismatch: prefill={tap_layers}/{hidden_size} "
            f"vs decode={dec_hdrs[0].tap_layers}/{dec_hdrs[0].hidden_size}"
        )
    if len(pf_recs) != len(dec_recs) or not pf_recs:
        raise ValueError(f"sequence count mismatch: prefill={len(pf_recs)} vs decode={len(dec_recs)}")

    # Prefill coverage: count the rows that really ran through GPU prefill, per sequence.
    # Require EVERY sequence with len >= 96 to execute GPU prefill (not just the single longest!).
    coverage: list[dict] = []
    if pf_man is not None and isinstance(pf_man.get("sequences"), list):
        if pf_man.get("mode") != "prefill":
            raise ValueError(f"prefill manifest mode is {pf_man.get('mode')!r}, expected 'prefill'")
        if dec_man is not None and dec_man.get("mode") not in (None, "parity_decode"):
            raise ValueError(f"decode manifest mode is {dec_man.get('mode')!r}, expected 'parity_decode'")
        coverage = [
            {
                "seq_id": int(c["seq_id"]),
                "seq_len": int(c["seq_len"]),
                "gpu_prefill_rows": int(c["gpu_prefill_rows"]),
                "chunk_rows": int(c["chunk_rows"]),
            }
            for c in pf_man["sequences"]
        ]
        if len(coverage) != len(pf_recs):
            raise ValueError(f"manifest lists {len(coverage)} sequences but shards hold {len(pf_recs)}")
        for c, rec in zip(coverage, pf_recs):
            if c["seq_id"] != rec.seq_id or c["seq_len"] != rec.seq_len:
                raise ValueError(f"manifest coverage does not match shard order at seq_id={rec.seq_id}")
            if c["gpu_prefill_rows"] + c["chunk_rows"] != c["seq_len"]:
                raise ValueError(f"coverage rows do not sum to seq_len on seq_id={rec.seq_id}")
    elif require_prefill_coverage:
        raise ValueError("prefill manifest has no per-sequence coverage; re-dump with a current extensa build")

    long_recs = [c for c in coverage if c["seq_len"] >= GPU_PREFILL_MIN_TOKENS]
    missing_gpu_prefill_seq_ids = [c["seq_id"] for c in long_recs if c["gpu_prefill_rows"] <= 0]
    longest = max(coverage, key=lambda c: c["seq_len"]) if coverage else None
    coverage_pass = True
    if require_prefill_coverage:
        if long_recs:
            coverage_pass = len(missing_gpu_prefill_seq_ids) == 0
        else:
            coverage_pass = longest is not None and longest["gpu_prefill_rows"] > 0
    coverage_summary = {
        "gpu_prefill_rows": sum(c["gpu_prefill_rows"] for c in coverage),
        "fallback_chunk_rows": sum(c["chunk_rows"] for c in coverage),
        "long_sequences": len(long_recs),
        "long_sequences_with_gpu_prefill": sum(1 for c in long_recs if c["gpu_prefill_rows"] > 0),
        "missing_gpu_prefill_seq_ids": missing_gpu_prefill_seq_ids,
        "all_long_sequences_covered": len(missing_gpu_prefill_seq_ids) == 0,
        "longest_seq_len": longest["seq_len"] if longest else 0,
        "longest_gpu_prefill_rows": longest["gpu_prefill_rows"] if longest else 0,
        "per_sequence": coverage,
        "pass": coverage_pass,
    }

    if lm_head_path is None:
        for man, base in ((pf_man, prefill_dir), (dec_man, decode_dir)):
            if man and man.get("lm_head_bf16"):
                cand = Path(man["lm_head_bf16"])
                if not cand.is_absolute() and not cand.is_file():
                    cand = base / cand
                if cand.is_file():
                    lm_head_path = cand
                    break

    per_layer_cos_all: dict[int, list[np.ndarray]] = {lid: [] for lid in tap_layers}
    per_layer_cos_gpu: dict[int, list[np.ndarray]] = {lid: [] for lid in tap_layers}
    hid_cos_all_list: list[np.ndarray] = []
    hid_cos_gpu_list: list[np.ndarray] = []
    gold_hids: list[np.ndarray] = []
    cand_hids: list[np.ndarray] = []
    seq_lengths: list[int] = []
    seq_meta: list[dict] = []
    seq_tap_cos: dict[int, dict[int, np.ndarray]] = {}
    norm_ratio_all: dict[int, list[np.ndarray]] = {lid: [] for lid in tap_layers}
    bad_tap_rows: dict[int, int] = {lid: 0 for lid in tap_layers}
    row_offset = 0

    for idx, (pf, dec) in enumerate(zip(pf_recs, dec_recs)):
        if pf.seq_len != dec.seq_len or not np.array_equal(pf.token_ids, dec.token_ids):
            raise ValueError(f"token_ids mismatch on seq_id={pf.seq_id}")
        if not np.array_equal(pf.scored_mask, dec.scored_mask):
            raise ValueError(f"scored_mask mismatch on seq_id={pf.seq_id}")
        if pf.tap_span_start != dec.tap_span_start or pf.tap_span_len != dec.tap_span_len:
            raise ValueError(f"tap span mismatch on seq_id={pf.seq_id}")
        seq_lengths.append(pf.seq_len)
        cov_entry = coverage[idx] if idx < len(coverage) else None
        gpu_pf_rows = cov_entry["gpu_prefill_rows"] if cov_entry is not None else (
            pf.seq_len if pf.seq_len >= GPU_PREFILL_MIN_TOKENS else 0
        )
        chunk_rows = cov_entry["chunk_rows"] if cov_entry is not None else (pf.seq_len - gpu_pf_rows)
        used_gpu_prefill = gpu_pf_rows > 0

        seq_taps_mean: dict[str, float] = {}
        for slot, lid in enumerate(tap_layers):
            cos = rowwise_cosine(dec.taps_f32[:, slot, :], pf.taps_f32[:, slot, :])
            per_layer_cos_all[lid].append(cos)
            if used_gpu_prefill:
                per_layer_cos_gpu[lid].append(cos)
            seq_taps_mean[str(lid)] = float(np.mean(cos)) if cos.size > 0 else 1.0
            seq_tap_cos.setdefault(pf.seq_id, {})[lid] = cos
            pf_t = pf.taps_f32[:, slot, :]
            n_pf = np.linalg.norm(pf_t, axis=-1)
            n_dec = np.linalg.norm(dec.taps_f32[:, slot, :], axis=-1)
            bad_tap_rows[lid] += int(np.sum(~np.isfinite(pf_t).all(axis=-1) | (n_pf == 0.0)))
            norm_ratio_all[lid].append(n_pf / np.maximum(n_dec, 1e-30))

        seq_start = row_offset
        if pf.num_scored > 0:
            h_cos = rowwise_cosine(dec.final_hidden_f32, pf.final_hidden_f32)
            hid_cos_all_list.append(h_cos)
            if used_gpu_prefill:
                hid_cos_gpu_list.append(h_cos)
            gold_hids.append(dec.final_hidden_f32)
            cand_hids.append(pf.final_hidden_f32)
            row_offset += pf.num_scored
        seq_meta.append(
            {
                "seq_id": pf.seq_id,
                "seq_len": pf.seq_len,
                "gpu_prefill_rows": gpu_pf_rows,
                "chunk_rows": chunk_rows,
                "used_gpu_prefill": used_gpu_prefill,
                "scored_rows": pf.num_scored,
                "row_start": seq_start,
                "row_end": row_offset,
                "taps_mean_cos": seq_taps_mean,
            }
        )

    has_gpu_taps = any(bool(per_layer_cos_gpu[lid]) for lid in tap_layers)
    layer_summary: dict[str, dict[str, float | bool]] = {}
    taps_pass = True
    for lid in tap_layers:
        c_all = np.concatenate(per_layer_cos_all[lid]) if per_layer_cos_all[lid] else np.array([1.0])
        c_gate = np.concatenate(per_layer_cos_gpu[lid]) if has_gpu_taps and per_layer_cos_gpu[lid] else c_all
        mean_c = float(np.mean(c_gate))
        p05_c = float(np.percentile(c_gate, 5))
        min_c = float(np.min(c_gate))
        ok_l = mean_c >= cos_limit
        if not ok_l:
            taps_pass = False
        layer_summary[str(lid)] = {
            "mean_cos": mean_c,
            "p05_cos": p05_c,
            "min_cos": min_c,
            "all_sequences_mean_cos": float(np.mean(c_all)),
            "pass": ok_l,
        }

    hid_cos_all = np.concatenate(hid_cos_all_list) if hid_cos_all_list else np.array([1.0])
    hid_cos_gate = np.concatenate(hid_cos_gpu_list) if hid_cos_gpu_list else hid_cos_all
    final_hidden_summary = {
        "scope": "gpu_prefill_only" if hid_cos_gpu_list else "all_sequences",
        "scored_rows": int(hid_cos_gate.size),
        "mean_cos": float(np.mean(hid_cos_gate)),
        "p05_cos": float(np.percentile(hid_cos_gate, 5)),
        "min_cos": float(np.min(hid_cos_gate)),
        "all_sequences_scored_rows": int(hid_cos_all.size),
        "all_sequences_mean_cos": float(np.mean(hid_cos_all)),
    }

    if lm_head_path is None or not lm_head_path.is_file():
        raise ValueError("missing --lm-head FILE.bf16 (pass --dump-lm-head when running dump-hidden)")

    gold_mat = np.concatenate(gold_hids, axis=0)
    cand_mat = np.concatenate(cand_hids, axis=0)
    kls_all, t1_all, t5_all, vocab_size = compute_logits_kld_streaming_detailed(
        gold_mat, cand_mat, lm_head_path, hidden_size
    )

    gpu_row_mask = np.zeros(kls_all.size, dtype=bool)
    per_sequence_report: list[dict] = []
    for sm in seq_meta:
        s0, s1 = sm["row_start"], sm["row_end"]
        n_sc = s1 - s0
        if sm["used_gpu_prefill"] and n_sc > 0:
            gpu_row_mask[s0:s1] = True
        seq_entry: dict = {
            "seq_id": sm["seq_id"],
            "seq_len": sm["seq_len"],
            "gpu_prefill_rows": sm["gpu_prefill_rows"],
            "chunk_rows": sm["chunk_rows"],
            "used_gpu_prefill": sm["used_gpu_prefill"],
            "scored_rows": n_sc,
            "taps_mean_cos": sm["taps_mean_cos"],
        }
        if n_sc > 0:
            sk = kls_all[s0:s1]
            seq_entry.update(
                {
                    "mean_kld": float(np.mean(sk)),
                    "p95_kld": float(np.percentile(sk, 95)),
                    "max_kld": float(np.max(sk)),
                    "top1_pct": 100.0 * float(np.sum(t1_all[s0:s1])) / float(n_sc),
                    "top5_pct": 100.0 * float(np.sum(t5_all[s0:s1])) / float(n_sc),
                }
            )
        per_sequence_report.append(seq_entry)

    has_gpu_rows = bool(np.any(gpu_row_mask))
    if has_gpu_rows:
        gated_kls = kls_all[gpu_row_mask]
        gated_t1 = t1_all[gpu_row_mask]
        gated_t5 = t5_all[gpu_row_mask]
        gated_scope = "gpu_prefill_only"
    else:
        gated_kls = kls_all
        gated_t1 = t1_all
        gated_t5 = t5_all
        gated_scope = "all_sequences"

    effective_kld_limit, kld_gate_mode = compute_calibrated_kld_limit(
        strict=strict,
        kld_limit=kld_limit,
        kld_cap=kld_cap,
        noise_floor_kld=noise_floor_kld,
        noise_floor_margin=noise_floor_margin,
    )
    mean_kld = float(np.mean(gated_kls))
    p95_kld = float(np.percentile(gated_kls, 95))
    max_kld = float(np.max(gated_kls))
    kld_pass = mean_kld <= effective_kld_limit
    top1_pct = 100.0 * float(np.sum(gated_t1)) / max(1, int(gated_kls.size))
    top1_pass = min_top1_pct is None or top1_pct >= float(min_top1_pct)

    # Paired noise-floor gate (real-corpus mode). With int4 KV and top-8 routing, two valid decode batch
    # shapes (B=8 vs B=1) already drift apart with context length (18K tokens: tap cos ~0.91-0.95, KLD
    # ~0.027 on a 5060), so a fixed 0.999 tap-cos bar is unreachable and a floor measured on *other*
    # sequences is not comparable. Gate like for like: on exactly the floor sequences, prefill-vs-B8 must
    # not drift further than B1-vs-B8 (times margin), per tap layer and in KLD; the whole subset must
    # still meet the absolute kld_cap and the top-1 gate.
    # Global sanity over ALL sequences (never replaced by the floor-subset verdict): finite, non-zero prefill
    # taps, prefill/decode norm ratio near 1, and an absolute catastrophic per-layer cosine floor.
    global_layers: dict[str, dict] = {}
    global_ok = True
    for lid in tap_layers:
        c_all = np.concatenate(per_layer_cos_all[lid]) if per_layer_cos_all[lid] else np.array([1.0])
        nr = np.concatenate(norm_ratio_all[lid]) if norm_ratio_all[lid] else np.array([1.0])
        nr = nr[np.isfinite(nr)] if np.isfinite(nr).any() else np.array([np.inf])
        mean_c = float(np.mean(c_all)) if np.isfinite(c_all).all() else float("nan")
        mean_nr = float(np.mean(nr))
        ok = (bad_tap_rows[lid] == 0 and np.isfinite(mean_c) and mean_c >= catastrophic_cos
              and norm_ratio_range[0] <= mean_nr <= norm_ratio_range[1])
        global_ok = global_ok and ok
        global_layers[str(lid)] = {"all_sequences_mean_cos": mean_c, "mean_norm_ratio": mean_nr,
                                   "bad_rows": bad_tap_rows[lid], "pass": bool(ok)}
    global_report = {"catastrophic_cos": catastrophic_cos, "norm_ratio_range": list(norm_ratio_range),
                     "layers": global_layers, "pass": bool(global_ok)}

    paired_report = None
    if noise_floor is not None and not strict and kld_limit is None:
        floor_ids = {int(x["seq_id"]) for x in noise_floor.get("per_sequence", [])}
        missing_f = floor_ids - set(seq_tap_cos)
        if floor_ids and missing_f and len(missing_f) < len(floor_ids):
            raise ValueError(f"noise-floor sequences {sorted(missing_f)} are not in the parity subset")
        f_rows = np.zeros(kls_all.size, dtype=bool)
        for sm in seq_meta:
            if sm["seq_id"] in floor_ids and sm["row_end"] > sm["row_start"]:
                f_rows[sm["row_start"]:sm["row_end"]] = True
        if not floor_ids or not np.any(f_rows):
            raise ValueError("noise-floor sequences are not part of the parity subset")
        f_kld = float(np.mean(kls_all[f_rows]))
        floor_kld_v = float(noise_floor["gpu_prefill_mean_kld"])
        f_kld_limit = max(STRICT_KLD_LIMIT, floor_kld_v * float(noise_floor_margin))
        paired_layers: dict[str, dict] = {}
        paired_taps_ok = True
        for lid in tap_layers:
            cos_f = np.concatenate([seq_tap_cos[sid][lid] for sid in floor_ids if sid in seq_tap_cos])
            mean_f = float(np.mean(cos_f))
            floor_c = float(noise_floor["taps_mean_cos"][str(lid)])
            lim = min(cos_limit, 1.0 - float(noise_floor_margin) * (1.0 - floor_c))
            ok = mean_f >= lim
            paired_taps_ok = paired_taps_ok and ok
            paired_layers[str(lid)] = {"prefill_vs_b8_cos": mean_f, "b1_vs_b8_cos": floor_c, "limit": lim, "pass": ok}
        kld_cap_ok = mean_kld <= float(kld_cap)
        paired_report = {
            "sequences": sorted(floor_ids),
            "scored_rows": int(np.sum(f_rows)),
            "prefill_vs_b8_kld": f_kld,
            "b1_vs_b8_kld": floor_kld_v,
            "kld_limit": f_kld_limit,
            "kld_pass": f_kld <= f_kld_limit,
            "taps": paired_layers,
            "taps_pass": paired_taps_ok,
            "global_kld_cap_pass": kld_cap_ok,
        }
        taps_pass = paired_taps_ok
        kld_pass = paired_report["kld_pass"] and kld_cap_ok
        effective_kld_limit, kld_gate_mode = f_kld_limit, "paired_noise_floor"

    passed = taps_pass and kld_pass and coverage_pass and top1_pass and global_ok
    report = {
        "pass": passed,
        "sequences": len(pf_recs),
        "seq_lengths": seq_lengths,
        "tap_layers": tap_layers,
        "tap_dtype": "fp8" if pf_hdrs[0].tap_fp8 else "bf16",
        "prefill_fp4_tc": 0,
        "prefill_fp8_tc": int(pf_hdrs[0].fp8_tc),
        "deterministic_prefill": int(pf_hdrs[0].deterministic_prefill),
        "kld_gate_mode": kld_gate_mode,
        "kld_limit": effective_kld_limit,
        "kld_cap": float(kld_cap),
        "strict": bool(strict),
        "noise_floor_kld": None if noise_floor_kld is None else float(noise_floor_kld),
        "noise_floor_margin": float(noise_floor_margin),
        "cos_limit": cos_limit,
        "min_top1_pct": None if min_top1_pct is None else float(min_top1_pct),
        "argmax_parity_pass": top1_pass,
        "paired_noise_floor": paired_report,
        "global_taps": global_report,
        "provenance": provenance,
        "logits": {
            "scope": gated_scope,
            "vocab_size": vocab_size,
            "scored_rows": int(gated_kls.size),
            "mean_kld": mean_kld,
            "p95_kld": p95_kld,
            "max_kld": max_kld,
            "top1_pct": 100.0 * float(np.sum(gated_t1)) / max(1, int(gated_kls.size)),
            "top5_pct": 100.0 * float(np.sum(gated_t5)) / max(1, int(gated_kls.size)),
            "all_sequences_scored_rows": int(kls_all.size),
            "all_sequences_mean_kld": float(np.mean(kls_all)),
            "all_sequences_p95_kld": float(np.percentile(kls_all, 95)),
            "all_sequences_max_kld": float(np.max(kls_all)),
            "pass": kld_pass,
        },
        "final_hidden": final_hidden_summary,
        "taps": layer_summary,
        "per_sequence": per_sequence_report,
        "prefill_coverage": coverage_summary,
    }
    if not passed and pf_hdrs[0].fp8_tc:
        report["hint"] = (
            "Step-0 gate failed with --fp8-tc 1. Re-run `extensa dump-hidden` with `--fp8-tc 0` "
            "(BF16 dense prefill) and re-check parity."
        )
    return passed, report


def measure_noise_floor(
    ref_dir: Path,
    alt_dir: Path,
    lm_head_path: Path,
    gpu_prefill_seq_ids: set[int] | None = None,
) -> dict:
    """Decode-vs-decode floor: forward_chunk(B=8) vs forward_chunk(B=1) on the same tokens.

    Top-8 routing turns any rounding difference into occasional expert swaps that compound over 40 layers, so
    two valid decode batch shapes already disagree. Under Option A, BF16-dense prefill is calibrated against
    this floor (on the exact same GPU-prefill sequences, without short-row dilution) and capped at <= 0.025.
    """
    ref_hdrs, ref_recs, _ = load_dump_dir(ref_dir)
    alt_hdrs, alt_recs, _ = load_dump_dir(alt_dir)
    if ref_hdrs[0].tap_layers != alt_hdrs[0].tap_layers or len(ref_recs) != len(alt_recs):
        raise ValueError("noise-floor dumps do not match the parity reference")
    tap_layers = ref_hdrs[0].tap_layers
    per_layer_all: dict[int, list[np.ndarray]] = {lid: [] for lid in tap_layers}
    per_layer_gpu: dict[int, list[np.ndarray]] = {lid: [] for lid in tap_layers}
    gold: list[np.ndarray] = []
    cand: list[np.ndarray] = []
    seq_slices: list[tuple[int, int, int, int, bool]] = []
    off = 0
    for a, b in zip(ref_recs, alt_recs):
        if not np.array_equal(a.token_ids, b.token_ids):
            raise ValueError(f"noise-floor token_ids mismatch on seq_id={a.seq_id}")
        is_gpu_seq = (
            (a.seq_id in gpu_prefill_seq_ids)
            if gpu_prefill_seq_ids is not None
            else (a.seq_len >= GPU_PREFILL_MIN_TOKENS)
        )
        for slot, lid in enumerate(tap_layers):
            cos = rowwise_cosine(a.taps_f32[:, slot, :], b.taps_f32[:, slot, :])
            per_layer_all[lid].append(cos)
            if is_gpu_seq:
                per_layer_gpu[lid].append(cos)
        s0 = off
        if a.num_scored > 0:
            gold.append(a.final_hidden_f32)
            cand.append(b.final_hidden_f32)
            off += a.num_scored
        seq_slices.append((a.seq_id, a.seq_len, s0, off, is_gpu_seq))

    kls_all, t1_all, _, _ = compute_logits_kld_streaming_detailed(
        np.concatenate(gold), np.concatenate(cand), lm_head_path, ref_hdrs[0].hidden_size
    )
    gpu_mask = np.zeros(kls_all.size, dtype=bool)
    per_seq: list[dict] = []
    for sid, slen, s0, s1, is_gpu_seq in seq_slices:
        if is_gpu_seq and s1 > s0:
            gpu_mask[s0:s1] = True
        if s1 > s0:
            per_seq.append(
                {
                    "seq_id": sid,
                    "seq_len": slen,
                    "used_gpu_prefill": is_gpu_seq,
                    "mean_kld": float(np.mean(kls_all[s0:s1])),
                    "top1_pct": 100.0 * float(np.sum(t1_all[s0:s1])) / float(s1 - s0),
                }
            )
    use_gpu = bool(np.any(gpu_mask))
    kls_eff = kls_all[gpu_mask] if use_gpu else kls_all
    t1_eff = t1_all[gpu_mask] if use_gpu else t1_all
    return {
        "reference": "forward_chunk(B=8) vs forward_chunk(B=1)",
        "scope": "gpu_prefill_only" if use_gpu else "all_sequences",
        "mean_kld": float(np.mean(kls_eff)),
        "gpu_prefill_mean_kld": float(np.mean(kls_eff)),
        "all_sequences_mean_kld": float(np.mean(kls_all)),
        "top1_pct": 100.0 * float(np.sum(t1_eff)) / max(1, int(kls_eff.size)),
        "taps_mean_cos": {
            str(lid): float(
                np.mean(np.concatenate(per_layer_gpu[lid] if use_gpu and per_layer_gpu[lid] else per_layer_all[lid]))
            )
            for lid in tap_layers
        },
        "per_sequence": per_seq,
    }


def run_live_parity(args: argparse.Namespace) -> int:
    import contextlib

    gpus = [g.strip() for g in (args.gpus or "").split(",") if g.strip()]
    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        ctx_mgr = contextlib.nullcontext(str(args.work_dir))
    else:
        ctx_mgr = tempfile.TemporaryDirectory(prefix="extensa_step0_parity_")
    with ctx_mgr as td:
        tmp = Path(td)
        jsonl_path = tmp / "parity_prompts.jsonl"
        floor_jsonl = tmp / "parity_floor_prompts.jsonl"
        pf_dir = tmp / "prefill"
        dec_dir = tmp / "decode"
        lm_head_path = tmp / "lm_head.bf16"
        subset_info = None

        if args.input_jsonl:
            # Real-corpus mode: the exact records (and LoRA / KV mode) the training dump will use.
            subset_info = build_parity_jsonl_from_corpus(
                args.input_jsonl, jsonl_path, token_budget=args.parity_tokens, max_seq_len=args.max_seq_len,
                max_scored_per_seq=args.max_scored_per_seq,
            )
            print(f"[step0] parity subset: {json.dumps(subset_info)}", file=sys.stderr, flush=True)
            # Noise floor (decode B=8 vs B=1) on part of the subset (B=1 decode is slow). Always include the
            # longest record: decode drift grows with context, so a short-only floor would be unfair.
            recs = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines(keepends=True)
                    if len(json.loads(ln)["input_ids"]) >= GPU_PREFILL_MIN_TOKENS]
            recs.sort(key=lambda ln: -len(json.loads(ln)["input_ids"]))
            chosen = recs[:1]
            floor_budget = len(json.loads(recs[0])["input_ids"]) if recs else 0
            for ln in reversed(recs[1:]):  # then shortest-first up to the budget
                n = len(json.loads(ln)["input_ids"])
                if floor_budget + n > args.noise_floor_tokens:
                    break
                chosen.append(ln)
                floor_budget += n
            floor_jsonl.write_text("".join(chosen), encoding="utf-8")
            if floor_budget == 0:
                raise ValueError("parity subset has no record with >= 96 tokens; cannot measure the noise floor")
            # Same ctx / max-seq-len as the training dump (02_dump_hidden_parallel.sh), not a shrunken one.
            ctx = args.ctx if args.ctx else args.max_seq_len
            if subset_info["longest"] > min(ctx, args.max_seq_len):
                raise ValueError(f"parity record of {subset_info['longest']} tokens exceeds ctx/max-seq-len")
        else:
            # Deterministic synthetic prompts covering:
            #   1. Short (< 96 tok, exercises chunk path directly)
            #   2. Tail-crossing (112 tok = GPU prefill >= 96)
            #   3. Long 2K + tail (e.g., 2048 + 13 = 2061 tok, tests multi-chunk + QSA dense/sparse boundary)
            rng = np.random.default_rng(20261225)
            lengths = [args.short_len, 112, args.long_len]
            with jsonl_path.open("w", encoding="utf-8") as fh:
                for sid, n in enumerate(lengths):
                    # Safe non-special token IDs in [100, 30000)
                    ids = rng.integers(100, 30000, size=n, dtype=np.int32).tolist()
                    # Score last min(64, n) tokens so KLD checks end-of-sequence + tail positions
                    n_sc = min(64, n)
                    mask = [0] * (n - n_sc) + [1] * n_sc
                    fh.write(json.dumps({"id": sid, "input_ids": ids, "scored_mask": mask}) + "\n")
            floor_jsonl = jsonl_path
            ctx = args.ctx if args.ctx else max(4096, args.long_len + 256)

        def dump_cmd(inp: Path) -> list[str]:
            cmd = [
                str(args.extensa), "dump-hidden", str(args.model),
                "--input", str(inp),
                "--ctx", str(ctx),
                "--kv-mode", args.kv_mode,
                "--layers", args.layers,
                "--tap-dtype", args.tap_dtype,
                "--fp8-tc", str(args.fp8_tc),
            ]
            if args.input_jsonl:
                cmd += ["--max-seq-len", str(min(args.max_seq_len, ctx))]
            if args.lora:
                cmd += ["--lora", str(args.lora)]
                if args.lora_scale is not None:
                    cmd += ["--lora-scale", str(args.lora_scale)]
            return cmd

        pf_cmd = dump_cmd(jsonl_path) + ["--output", str(pf_dir), "--dump-lm-head", str(lm_head_path)]
        dec_cmd = dump_cmd(jsonl_path) + ["--output", str(dec_dir), "--parity-decode"]
        runs = [("prefill", pf_cmd), ("parity-decode", dec_cmd)]
        floor_dir = tmp / "decode_b1"
        floor_ref_dir = dec_dir if floor_jsonl == jsonl_path else tmp / "decode_b8_floor"
        run_floor = args.noise_floor or (not args.strict and args.kld_limit is None and not args.no_noise_floor)
        if run_floor:
            if floor_ref_dir != dec_dir:
                runs.append(("parity-decode B=8 (noise-floor subset)",
                             dump_cmd(floor_jsonl) + ["--output", str(floor_ref_dir), "--parity-decode"]))
            runs.append(("parity-decode B=1", dump_cmd(floor_jsonl) + ["--output", str(floor_dir), "--parity-decode",
                                                                     "--parity-chunk", "1"]))

        rc = run_commands(runs, gpus)
        if rc != 0:
            return rc

        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        floor_report = None
        floor_kld = None
        if run_floor:
            _, _, pf_man = load_dump_dir(pf_dir)
            gpu_seq_ids = (
                {int(c["seq_id"]) for c in pf_man["sequences"] if int(c["gpu_prefill_rows"]) > 0}
                if pf_man and isinstance(pf_man.get("sequences"), list)
                else None
            )
            floor_report = measure_noise_floor(floor_ref_dir, floor_dir, lm_head_path, gpu_prefill_seq_ids=gpu_seq_ids)
            floor_kld = floor_report["gpu_prefill_mean_kld"]
            # The floor dumps must be the same adapter / KV mode as the gated dumps, over records of the subset.
            _, fr_recs, fr_man = load_dump_dir(floor_ref_dir)
            _, _, f1_man = load_dump_dir(floor_dir)
            _, pf_recs_all, _ = load_dump_dir(pf_dir)
            floor_report["provenance"] = check_manifest_provenance(
                {"prefill": pf_man, "floor_b8": fr_man, "floor_b1": f1_man}, expect_lora_sha256=args.expect_lora_sha256,
                expect_kv_mode=args.expect_kv_mode, expect_no_lora=args.expect_no_lora)
            pf_tok = {r.seq_id: r.token_ids for r in pf_recs_all}
            for r in fr_recs:
                if r.seq_id not in pf_tok or not np.array_equal(pf_tok[r.seq_id], r.token_ids):
                    raise ValueError(f"noise-floor seq_id={r.seq_id} is not an identical record of the parity subset")
        passed, report = verify_parity(
            pf_dir,
            dec_dir,
            lm_head_path,
            args.kld_limit,
            args.cos_limit,
            expected_layers=layers,
            strict=args.strict,
            kld_cap=args.kld_cap,
            noise_floor_kld=floor_kld,
            noise_floor_margin=args.noise_floor_margin,
            min_top1_pct=args.min_top1_pct,
            noise_floor=floor_report if args.input_jsonl else None,
            expect_lora_sha256=args.expect_lora_sha256,
            expect_kv_mode=args.expect_kv_mode,
            expect_no_lora=args.expect_no_lora,
            catastrophic_cos=args.catastrophic_cos,
        )
        if floor_report is not None:
            report["noise_floor"] = floor_report
        if subset_info is not None:
            report["corpus_subset"] = subset_info
        if args.json_out:
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        summary = {k: report[k] for k in ("pass", "kld_gate_mode", "kld_limit", "argmax_parity_pass", "provenance",
                                          "global_taps", "paired_noise_floor")}
        summary["logits"] = {k: report["logits"][k] for k in ("mean_kld", "p95_kld", "top1_pct", "scored_rows")}
        summary["taps_mean_cos"] = {k: v["mean_cos"] for k, v in report["taps"].items()}
        summary["prefill_coverage_pass"] = report["prefill_coverage"]["pass"]
        print(json.dumps(summary if args.input_jsonl else report, indent=2))
        return 0 if passed else 1


def check_manifest_provenance(
    manifests: dict[str, dict | None],
    *,
    expect_lora_sha256: str | None = None,
    expect_kv_mode: str | None = None,
    expect_no_lora: bool = False,
) -> dict:
    """Every dump in a parity comparison must come from the same LoRA (by SHA-256) and KV mode.
    expect_no_lora: base-teacher receipt; every manifest must record lora_sha256 = null.

    Raises ValueError on any mismatch, or when an expectation is set but a manifest lacks the field
    (dumps from builds before the provenance fields existed cannot prove which adapter they used).
    """
    seen: dict[str, dict] = {}
    for label, man in manifests.items():
        if expect_no_lora and expect_lora_sha256 is not None:
            raise ValueError("expect_no_lora contradicts expect_lora_sha256")
        if man is None:
            if expect_lora_sha256 is not None or expect_kv_mode is not None or expect_no_lora:
                raise ValueError(f"{label}: manifest.json missing; cannot verify LoRA / KV-mode provenance")
            continue
        sha = man.get("lora_sha256")
        kv = man.get("kv_mode")
        if expect_lora_sha256 is not None:
            if not isinstance(sha, str) or sha.lower() != expect_lora_sha256.lower():
                raise ValueError(f"{label}: manifest lora_sha256={sha!r} != expected {expect_lora_sha256!r}")
        if expect_no_lora and ("lora_sha256" not in man or sha is not None):
            raise ValueError(f"{label}: manifest lora_sha256={sha!r}; the base-teacher receipt requires null (no LoRA)")
        if expect_kv_mode is not None and kv != expect_kv_mode:
            raise ValueError(f"{label}: manifest kv_mode={kv!r} != expected {expect_kv_mode!r}")
        seen[label] = {"lora_sha256": sha, "kv_mode": kv, "lora_scale": man.get("lora_scale"),
                       "model_dir": man.get("model_dir"), "ctx": man.get("ctx")}
    shas = {v["lora_sha256"] for v in seen.values()}
    kvs = {v["kv_mode"] for v in seen.values()}
    scales = {v["lora_scale"] for v in seen.values()}
    if len(shas) > 1 or len(kvs) > 1 or len(scales) > 1:
        raise ValueError(f"parity dumps disagree on LoRA / KV-mode provenance: {seen}")
    return seen


def build_parity_jsonl_from_corpus(
    inputs: list[Path],
    out_path: Path,
    *,
    token_budget: int,
    max_seq_len: int,
    max_scored_per_seq: int,
    long_threshold: int = 16384,
    max_scan: int = 20000,
) -> dict:
    """Write a dump-hidden JSONL subset of real corpus records (same ids, ids <= max_seq_len).

    Keeps records in file order until token_budget is reached, plus (when present within the first
    max_scan records) one record >= long_threshold tokens so long-context prefill is exercised.
    Each record's scored positions are thinned to <= max_scored_per_seq evenly spaced ones so the
    full-vocab KLD stays cheap; taps are still compared on every token. tap_span_start is preserved (and
    one cropped-tap record is pulled in when present) so the cropped-tap dump path is parity-tested too.
    """
    chosen: list[dict] = []
    tokens = 0
    have_long = False
    have_cropped = False
    scanned = 0
    for path in inputs:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                scanned += 1
                rec = json.loads(line)
                ids = rec.get("input_ids")
                mask = rec.get("scored_mask")
                if not isinstance(ids, list) or not isinstance(mask, list) or len(ids) != len(mask) or not ids:
                    raise ValueError(f"{path}: record {scanned} lacks input_ids/scored_mask of equal length")
                n = len(ids)
                if n > max_seq_len:
                    raise ValueError(f"{path}: record id={rec.get('id')} has {n} tokens > --max-seq-len {max_seq_len}")
                is_long = n >= long_threshold
                span = int(rec.get("tap_span_start", 0) or 0)
                if not 0 <= span < n:
                    raise ValueError(f"{path}: record id={rec.get('id')} tap_span_start={span} outside [0, {n})")
                is_cropped = span > 0
                want = tokens < token_budget or (is_long and not have_long) or (is_cropped and not have_cropped)
                if want:
                    pos = [i for i, v in enumerate(mask) if v]
                    if pos and pos[0] < span:
                        raise ValueError(f"{path}: record id={rec.get('id')} scores position {pos[0]} before "
                                         f"tap_span_start {span}")
                    if len(pos) > max_scored_per_seq:
                        idx = np.linspace(0, len(pos) - 1, num=max_scored_per_seq).round().astype(int)
                        pos = [pos[i] for i in sorted(set(idx.tolist()))]
                    if pos:
                        keep = set(pos)
                        row = {"id": int(rec.get("id", scanned)), "input_ids": ids,
                               "scored_mask": [1 if i in keep else 0 for i in range(n)]}
                        if span:
                            row["tap_span_start"] = span
                        chosen.append(row)
                        tokens += n
                        have_long = have_long or is_long
                        have_cropped = have_cropped or is_cropped
                if tokens >= token_budget and ((have_long and have_cropped) or scanned >= max_scan):
                    break
        if tokens >= token_budget and ((have_long and have_cropped) or scanned >= max_scan):
            break
    if not chosen:
        raise ValueError("no usable parity records found in --input-jsonl")
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in chosen:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return {"sequences": len(chosen), "tokens": tokens, "longest": max(len(r["input_ids"]) for r in chosen),
            "has_long_context": have_long, "has_cropped_taps": have_cropped,
            "cropped_records": sum(1 for r in chosen if r.get("tap_span_start")), "scanned": scanned}


def run_commands(runs: list[tuple[str, list[str]]], gpus: list[str]) -> int:
    """Run dump commands; concurrently (one per GPU, round-robin) when more than one GPU is given."""
    import os

    if len(gpus) <= 1:
        for label, cmd in runs:
            env = dict(os.environ)
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = gpus[0]
            print(f"[step0] running {label}: {' '.join(cmd)}", file=sys.stderr, flush=True)
            proc = subprocess.run(cmd, check=False, env=env)
            if proc.returncode != 0:
                print(f"[step0] FAIL: {label} command exited with {proc.returncode}", file=sys.stderr)
                return proc.returncode or 1
        return 0
    pending = list(runs)
    rc_all = 0
    while pending:
        wave, pending = pending[: len(gpus)], pending[len(gpus):]
        procs = []
        for (label, cmd), gpu in zip(wave, gpus):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gpu
            print(f"[step0] running {label} on GPU {gpu}: {' '.join(cmd)}", file=sys.stderr, flush=True)
            procs.append((label, subprocess.Popen(cmd, env=env)))
        for label, proc in procs:
            rc = proc.wait()
            if rc != 0:
                print(f"[step0] FAIL: {label} command exited with {rc}", file=sys.stderr)
                rc_all = rc_all or rc
        if rc_all:
            return rc_all
    return 0


def write_synthetic_manifest(dir_path: Path, mode: str, seqs: list[tuple[int, int, int, int]]) -> None:
    """seqs: (seq_id, seq_len, gpu_prefill_rows, chunk_rows) per sequence, in shard order."""
    man = {
        "format": "extensa_hidden_shard_v1",
        "mode": mode,
        "lm_head_bf16": None,
        "sequences": [
            {"seq_id": a, "seq_len": b, "gpu_prefill_rows": c, "chunk_rows": d} for a, b, c, d in seqs
        ],
        "shards": [{"file": "shard_00000.bin"}],
    }
    (dir_path / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def self_test() -> int:
    rng = np.random.default_rng(12345)
    H = 64
    V = 256
    layers = [19, 23, 27, 31, 35]
    with tempfile.TemporaryDirectory(prefix="verify_dump_hidden_selftest_") as td:
        tmp = Path(td)
        lm_head = (rng.standard_normal((V, H)) * 0.25).astype(np.float32)
        lm_path = tmp / "lm_head.bf16"
        f32_to_bf16_u16(lm_head).tofile(lm_path)

        toks = np.arange(10, 42, dtype=np.int32)
        mask = np.zeros(32, dtype=np.uint8)
        mask[16:] = 1
        taps = rng.standard_normal((32, len(layers), H)).astype(np.float32)
        hid = rng.standard_normal((16, H)).astype(np.float32)

        for tap_flag, name in ((0, "bf16"), (FLAG_TAP_FP8, "fp8")):
            pf_dir = tmp / f"pf_{name}"
            dec_dir = tmp / f"dec_{name}"
            pf_dir.mkdir()
            dec_dir.mkdir()
            pf_flags = tap_flag | FLAG_FP8_TC | FLAG_DETERMINISTIC_PREFILL
            dec_flags = tap_flag | FLAG_PARITY_DECODE | FLAG_DETERMINISTIC_PREFILL
            write_synthetic_shard(pf_dir / "shard_00000.bin", pf_flags, H, layers, [(0, toks, mask, 0, taps, hid)])
            write_synthetic_shard(dec_dir / "shard_00000.bin", dec_flags, H, layers, [(0, toks, mask, 0, taps, hid)])
            write_synthetic_manifest(pf_dir, "prefill", [(0, 32, 32, 0)])
            write_synthetic_manifest(dec_dir, "parity_decode", [(0, 32, 0, 32)])
            ok, rep = verify_parity(pf_dir, dec_dir, lm_path, DEFAULT_KLD_LIMIT, DEFAULT_COS_LIMIT,
                                    expected_layers=layers)
            assert ok, f"identical {name} should pass: {rep}"
            assert rep["logits"]["mean_kld"] < 1e-6, rep
            for lid in layers:
                assert rep["taps"][str(lid)]["mean_cos"] > 0.99999, rep

            # Identical data but every row fell back to the decode path -> coverage gate must FAIL
            write_synthetic_manifest(pf_dir, "prefill", [(0, 32, 0, 32)])
            ok_cov, rep_cov = verify_parity(pf_dir, dec_dir, lm_path, DEFAULT_KLD_LIMIT, DEFAULT_COS_LIMIT)
            assert not ok_cov and not rep_cov["prefill_coverage"]["pass"], f"zero coverage must fail: {rep_cov}"
            assert rep_cov["prefill_coverage"]["fallback_chunk_rows"] == 32, rep_cov
            write_synthetic_manifest(pf_dir, "prefill", [(0, 32, 32, 0)])

            # Wrong tap order must be rejected
            try:
                verify_parity(pf_dir, dec_dir, lm_path, DEFAULT_KLD_LIMIT, DEFAULT_COS_LIMIT,
                              expected_layers=list(reversed(layers)))
                raise AssertionError("wrong tap order should have been rejected!")
            except ValueError as e:
                assert "tap_layers" in str(e), str(e)

            # Corrupted final_hidden -> KLD > 0.005 must FAIL
            bad_pf_dir = tmp / f"pf_bad_kld_{name}"
            bad_pf_dir.mkdir()
            bad_hid = hid + rng.standard_normal(hid.shape).astype(np.float32) * 0.45
            write_synthetic_shard(bad_pf_dir / "shard_00000.bin", pf_flags, H, layers, [(0, toks, mask, 0, taps, bad_hid)])
            write_synthetic_manifest(bad_pf_dir, "prefill", [(0, 32, 32, 0)])
            ok_bad, rep_bad = verify_parity(bad_pf_dir, dec_dir, lm_path, DEFAULT_KLD_LIMIT, DEFAULT_COS_LIMIT)
            assert not ok_bad and not rep_bad["logits"]["pass"], f"bad KLD must fail: {rep_bad}"

            # Corrupted layer 35 tap -> cos < 0.999 must FAIL
            bad_tap_dir = tmp / f"pf_bad_tap_{name}"
            bad_tap_dir.mkdir()
            bad_taps = taps.copy()
            bad_taps[:, 4, :] += rng.standard_normal(bad_taps[:, 4, :].shape).astype(np.float32) * 0.25
            write_synthetic_shard(bad_tap_dir / "shard_00000.bin", pf_flags, H, layers, [(0, toks, mask, 0, bad_taps, hid)])
            write_synthetic_manifest(bad_tap_dir, "prefill", [(0, 32, 32, 0)])
            ok_tap, rep_tap = verify_parity(bad_tap_dir, dec_dir, lm_path, DEFAULT_KLD_LIMIT, DEFAULT_COS_LIMIT)
            assert not ok_tap and not rep_tap["taps"]["35"]["pass"], f"bad tap cos must fail: {rep_tap}"

        # Multi-sequence Option A calibrated gate, short-row anti-dilution, & ALL len >= 96 coverage check:
        s0_len, s1_len, s2_len = 64, 112, 160
        s0_toks = np.arange(100, 100 + s0_len, dtype=np.int32)
        s1_toks = np.arange(300, 300 + s1_len, dtype=np.int32)
        s2_toks = np.arange(600, 600 + s2_len, dtype=np.int32)
        s0_mask = np.zeros(s0_len, dtype=np.uint8); s0_mask[-32:] = 1
        s1_mask = np.zeros(s1_len, dtype=np.uint8); s1_mask[-32:] = 1
        s2_mask = np.zeros(s2_len, dtype=np.uint8); s2_mask[-32:] = 1
        s0_taps = rng.standard_normal((s0_len, len(layers), H)).astype(np.float32)
        s1_taps = rng.standard_normal((s1_len, len(layers), H)).astype(np.float32)
        s2_taps = rng.standard_normal((s2_len, len(layers), H)).astype(np.float32)
        s0_hid = rng.standard_normal((32, H)).astype(np.float32)
        s1_hid = rng.standard_normal((32, H)).astype(np.float32)
        s2_hid = rng.standard_normal((32, H)).astype(np.float32)

        # Calibrate perturbation on s1 & s2 so GPU-prefill KLD sits around ~0.010-0.015 (between 0.005 and 0.025),
        # while s0 (short chunk-only <96) has exact 0.0 KLD.
        eps_s1 = rng.standard_normal(s1_hid.shape).astype(np.float32) * 0.075
        eps_s2 = rng.standard_normal(s2_hid.shape).astype(np.float32) * 0.075
        pf_m_dir = tmp / "pf_multi"
        dec_m_dir = tmp / "dec_multi"
        pf_m_dir.mkdir(); dec_m_dir.mkdir()
        pf_m_flags = FLAG_DETERMINISTIC_PREFILL
        dec_m_flags = FLAG_PARITY_DECODE | FLAG_DETERMINISTIC_PREFILL
        write_synthetic_shard(
            pf_m_dir / "shard_00000.bin", pf_m_flags, H, layers,
            [
                (0, s0_toks, s0_mask, 0, s0_taps, s0_hid),
                (1, s1_toks, s1_mask, 0, s1_taps, s1_hid + eps_s1),
                (2, s2_toks, s2_mask, 0, s2_taps, s2_hid + eps_s2),
            ],
        )
        write_synthetic_shard(
            dec_m_dir / "shard_00000.bin", dec_m_flags, H, layers,
            [
                (0, s0_toks, s0_mask, 0, s0_taps, s0_hid),
                (1, s1_toks, s1_mask, 0, s1_taps, s1_hid),
                (2, s2_toks, s2_mask, 0, s2_taps, s2_hid),
            ],
        )
        # 1) Coverage bug check: seq 1 (len=112 >= 96) fell back to chunk path while seq 2 (len=160) ran GPU prefill -> MUST FAIL!
        write_synthetic_manifest(pf_m_dir, "prefill", [(0, s0_len, 0, s0_len), (1, s1_len, 0, s1_len), (2, s2_len, s2_len, 0)])
        write_synthetic_manifest(dec_m_dir, "parity_decode", [(0, s0_len, 0, s0_len), (1, s1_len, 0, s1_len), (2, s2_len, 0, s2_len)])
        ok_partial_cov, rep_partial_cov = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT, noise_floor_kld=0.020)
        assert not ok_partial_cov and not rep_partial_cov["prefill_coverage"]["pass"], rep_partial_cov
        assert rep_partial_cov["prefill_coverage"]["missing_gpu_prefill_seq_ids"] == [1], rep_partial_cov

        # 2) All len >= 96 covered: verify zero short-row KLD dilution & Option A calibration!
        write_synthetic_manifest(pf_m_dir, "prefill", [(0, s0_len, 0, s0_len), (1, s1_len, s1_len, 0), (2, s2_len, s2_len, 0)])
        ok_cal, rep_cal = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT, noise_floor_kld=0.020)
        gpu_kld = rep_cal["logits"]["mean_kld"]
        all_kld = rep_cal["logits"]["all_sequences_mean_kld"]
        assert rep_cal["logits"]["scope"] == "gpu_prefill_only"
        assert rep_cal["logits"]["scored_rows"] == 64 and rep_cal["logits"]["all_sequences_scored_rows"] == 96
        assert rep_cal["per_sequence"][0]["mean_kld"] < 1e-6 and not rep_cal["per_sequence"][0]["used_gpu_prefill"]
        # GPU-prefill-only KLD must be ~1.5x higher than diluted all-sequences KLD (64 vs 96 rows)
        assert gpu_kld > all_kld * 1.4, f"short-row dilution detected: gpu_kld={gpu_kld} vs all_kld={all_kld}"
        assert 0.005 < gpu_kld < 0.020, f"expected calibrated mid-range KLD, got {gpu_kld}"
        assert ok_cal and rep_cal["kld_gate_mode"] == "calibrated_option_a", rep_cal

        # Same dump MUST FAIL under --strict (0.005 ceiling)
        ok_strict, rep_strict = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT, strict=True)
        assert not ok_strict and not rep_strict["logits"]["pass"] and rep_strict["kld_gate_mode"] == "strict"

        # Same dump MUST FAIL if noise floor is tighter than GPU-prefill KLD
        ok_tight, rep_tight = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT, noise_floor_kld=gpu_kld * 0.5)
        assert not ok_tight and not rep_tight["logits"]["pass"]

        # Hard 0.025 cap MUST hold even if noise_floor_kld > 0.025
        lim_capped, mode_capped = compute_calibrated_kld_limit(strict=False, kld_limit=None, kld_cap=0.025, noise_floor_kld=0.050)
        assert abs(lim_capped - 0.025) < 1e-12 and mode_capped == "calibrated_option_a"

        # Forbidden W4A4 FLAG_FP4_TC must be rejected with ValueError
        w4a4_dir = tmp / "pf_w4a4"
        w4a4_dir.mkdir()
        write_synthetic_shard(
            w4a4_dir / "shard_00000.bin",
            FLAG_FP4_TC | FLAG_DETERMINISTIC_PREFILL,
            H,
            layers,
            [(0, toks, mask, 0, taps, hid)],
        )
        try:
            verify_parity(w4a4_dir, tmp / "dec_bf16", lm_path, DEFAULT_KLD_LIMIT, DEFAULT_COS_LIMIT)
            raise AssertionError("W4A4 shard should have been rejected!")
        except ValueError as e:
            assert "W4A4" in str(e) or "Fp4Tc" in str(e), str(e)

        # Provenance: LoRA SHA-256 / KV-mode expectations and cross-dump agreement.
        man_ok = {"lora_sha256": "ab" * 32, "kv_mode": "int4", "lora_scale": 1.0}
        prov = check_manifest_provenance({"a": man_ok, "b": dict(man_ok)}, expect_lora_sha256="AB" * 32,
                                         expect_kv_mode="int4")
        assert prov["a"]["kv_mode"] == "int4"
        for bad, kw in (
            ({"a": man_ok, "b": {**man_ok, "lora_sha256": None}}, {"expect_lora_sha256": "ab" * 32}),
            ({"a": man_ok, "b": {**man_ok, "kv_mode": "int8"}}, {}),
            ({"a": man_ok, "b": None}, {"expect_kv_mode": "int4"}),
            ({"a": {**man_ok, "kv_mode": "int8"}}, {"expect_kv_mode": "int4"}),
        ):
            try:
                check_manifest_provenance(bad, **kw)
                raise AssertionError(f"provenance mismatch should fail: {bad}")
            except ValueError:
                pass

        # Argmax parity gate: identical dumps pass any threshold; the calibrated perturbed dump fails 99.9%.
        write_synthetic_manifest(pf_m_dir, "prefill", [(0, s0_len, 0, s0_len), (1, s1_len, s1_len, 0), (2, s2_len, s2_len, 0)])
        ok_t1, rep_t1 = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT,
                                      noise_floor_kld=0.020, min_top1_pct=99.9)
        assert rep_t1["logits"]["top1_pct"] < 99.9 and not rep_t1["argmax_parity_pass"] and not ok_t1, rep_t1["logits"]

        # Paired noise-floor gate: like-for-like on the floor sequences, per tap layer and KLD.
        _, rep_m = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT, noise_floor_kld=0.020)
        seqs = [x for x in rep_m["per_sequence"] if x.get("scored_rows", 0) > 0]
        f_ids = [x["seq_id"] for x in seqs]
        f_kld = float(np.mean([x["mean_kld"] for x in seqs]))
        loose = {"per_sequence": [{"seq_id": i} for i in f_ids], "gpu_prefill_mean_kld": 10.0,
                 "taps_mean_cos": {str(l): 0.0 for l in rep_m["tap_layers"]}}
        ok_pl, rep_pl = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT,
                                      noise_floor=loose, noise_floor_margin=1.5, kld_cap=10.0)
        assert ok_pl and rep_pl["kld_gate_mode"] == "paired_noise_floor", rep_pl["paired_noise_floor"]
        # Perturbed taps vs a perfect (cos 1.0) floor must fail the per-layer paired tap gate.
        _, rep_bt = verify_parity(bad_tap_dir, dec_dir, lm_path, DEFAULT_KLD_LIMIT, DEFAULT_COS_LIMIT)
        bt_ids = [x["seq_id"] for x in rep_bt["per_sequence"] if x.get("scored_rows", 0) > 0]
        tight = {"per_sequence": [{"seq_id": i} for i in bt_ids], "gpu_prefill_mean_kld": 10.0,
                 "taps_mean_cos": {str(l): 1.0 for l in rep_bt["tap_layers"]}}
        ok_pt, rep_pt = verify_parity(bad_tap_dir, dec_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT,
                                      noise_floor=tight, noise_floor_margin=1.5, kld_cap=10.0)
        assert not ok_pt and not rep_pt["paired_noise_floor"]["taps_pass"], rep_pt["paired_noise_floor"]
        tight_k = dict(loose, gpu_prefill_mean_kld=f_kld / 100.0)
        if f_kld > STRICT_KLD_LIMIT * 1.6:
            ok_pk, rep_pk = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT,
                                          noise_floor=tight_k, noise_floor_margin=1.5, kld_cap=10.0)
            assert not ok_pk and not rep_pk["paired_noise_floor"]["kld_pass"], rep_pk["paired_noise_floor"]
        ok_pc, rep_pc = verify_parity(pf_m_dir, dec_m_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT,
                                      noise_floor=loose, noise_floor_margin=1.5, kld_cap=f_kld / 100.0)
        assert not ok_pc and not rep_pc["paired_noise_floor"]["global_kld_cap_pass"], rep_pc["paired_noise_floor"]
        try:
            verify_parity(pf_m_dir, dec_m_dir, lm_path, noise_floor=dict(loose, per_sequence=[{"seq_id": -7}]))
            raise AssertionError("disjoint noise floor must be rejected")
        except ValueError:
            pass

        # Real-corpus subset builder: budget, long-context inclusion, scored thinning, max-seq-len guard.
        corpus = tmp / "corpus.jsonl"
        with corpus.open("w", encoding="utf-8") as fh:
            for i, n in enumerate((300, 400, 500, 20000, 600)):
                fh.write(json.dumps({"id": 100 + i, "input_ids": [5] * n, "scored_mask": [0] * 10 + [1] * (n - 10)}) + "\n")
        sub = tmp / "subset.jsonl"
        info = build_parity_jsonl_from_corpus([corpus], sub, token_budget=600, max_seq_len=32768, max_scored_per_seq=16)
        recs = [json.loads(x) for x in sub.read_text().splitlines()]
        assert [r["id"] for r in recs] == [100, 101, 103], recs and info
        assert info["has_long_context"] and all(sum(r["scored_mask"]) <= 16 for r in recs)
        try:
            build_parity_jsonl_from_corpus([corpus], sub, token_budget=10**9, max_seq_len=1000, max_scored_per_seq=16)
            raise AssertionError("record > --max-seq-len must be rejected")
        except ValueError as e:
            assert "max-seq-len" in str(e)
        # tap_span_start is preserved and a cropped-tap record is pulled in even past the budget.
        with corpus.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": 200, "input_ids": [5] * 700, "scored_mask": [0] * 300 + [1] * 400,
                                 "tap_span_start": 120}) + "\n")
        info_c = build_parity_jsonl_from_corpus([corpus], sub, token_budget=600, max_seq_len=32768, max_scored_per_seq=16)
        recs_c = {json.loads(x)["id"]: json.loads(x) for x in sub.read_text().splitlines()}
        assert info_c["has_cropped_taps"] and recs_c[200]["tap_span_start"] == 120, info_c
        assert "tap_span_start" not in recs_c[100]
        bad_span = tmp / "bad_span.jsonl"
        bad_span.write_text(json.dumps({"id": 1, "input_ids": [5] * 50, "scored_mask": [1] * 50, "tap_span_start": 10}))
        try:
            build_parity_jsonl_from_corpus([bad_span], sub, token_budget=10, max_seq_len=100, max_scored_per_seq=4)
            raise AssertionError("scored positions before tap_span_start must be rejected")
        except ValueError as e:
            assert "before tap_span_start" in str(e)
        # Base-teacher receipts: expect_no_lora demands lora_sha256 = null on every manifest.
        man_base = {"lora_sha256": None, "kv_mode": "int4", "lora_scale": 1.0}
        check_manifest_provenance({"a": man_base, "b": dict(man_base)}, expect_kv_mode="int4", expect_no_lora=True)
        try:
            check_manifest_provenance({"a": man_base, "b": dict(man_base, lora_sha256="ab" * 32)}, expect_no_lora=True)
            raise AssertionError("expect_no_lora must reject an adapter")
        except ValueError as e:
            assert "requires null" in str(e)
        # Global catastrophic gate: always reported, and fails on perturbed taps even with a loose paired floor.
        assert rep_m["global_taps"]["pass"], rep_m["global_taps"]
        _, rep_g = verify_parity(bad_tap_dir, dec_dir, lm_path, cos_limit=DEFAULT_COS_LIMIT, noise_floor={
            "per_sequence": [{"seq_id": i} for i in bt_ids], "gpu_prefill_mean_kld": 10.0,
            "taps_mean_cos": {str(l): 0.0 for l in rep_bt["tap_layers"]}}, noise_floor_margin=1.5, kld_cap=10.0,
            catastrophic_cos=0.9999)
        assert not rep_g["global_taps"]["pass"] and not rep_g["pass"], (rep_g["global_taps"], rep_g["pass"],
                                                                          rep_g["paired_noise_floor"])

    print("PASS: verify_dump_hidden_parity self-test (BF16/FP8 exact match, Option A calibrated gate, "
          "LoRA/KV provenance, base no-LoRA receipts, argmax gate, paired noise floor + global catastrophic gate, "
          "real-corpus subset with cropped taps, "
          "per-seq GPU-prefill-only anti-dilution, all len>=96 coverage check, strict mode, W4A4 reject)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefill-dir", type=Path, help="Directory (or shard file) dumped in prefill mode")
    ap.add_argument("--decode-dir", type=Path, help="Directory (or shard file) dumped in --parity-decode mode")
    ap.add_argument("--lm-head", type=Path, default=None, help="Q6_32-dequantized lm_head.bf16 path")
    ap.add_argument("--extensa", type=Path, default=None, help="Path to extensa binary for live Step-0 parity run")
    ap.add_argument("--model", type=Path, default=None, help="Model directory for live Step-0 parity run")
    ap.add_argument("--lora", type=Path, default=None, help="Optional LoRA directory for live Step-0 parity run")
    ap.add_argument("--lora-scale", type=float, default=None, help="Optional --lora-scale passed to dump-hidden")
    ap.add_argument("--input-jsonl", type=Path, action="append", default=None,
                    help="Live mode on REAL corpus records (dump-hidden JSONL with input_ids/scored_mask); repeatable")
    ap.add_argument("--parity-tokens", type=int, default=250000,
                    help="Token budget of the real-corpus parity subset (default 250000)")
    ap.add_argument("--max-scored-per-seq", type=int, default=64,
                    help="Scored rows kept per parity record for full-vocab KLD (default 64; taps use all rows)")
    ap.add_argument("--noise-floor-tokens", type=int, default=49152,
                    help="Token budget of the decode B=1 noise-floor subset in real-corpus mode; the longest parity "
                         "record is always included (default 49152)")
    ap.add_argument("--max-seq-len", type=int, default=32768, help="--max-seq-len for dump-hidden (default 32768)")
    ap.add_argument("--ctx", type=int, default=0,
                    help="--ctx for dump-hidden (default: --max-seq-len with --input-jsonl, else long-len + 256)")
    ap.add_argument("--gpus", default="", help="CSV of CUDA device ids; >1 runs the dumps concurrently (e.g. 0,1,2,3)")
    ap.add_argument("--work-dir", type=Path, default=None, help="Keep live-run dumps here instead of a temp dir")
    ap.add_argument("--noise-floor-margin", type=float, default=1.0,
                    help="Option A: allow prefill KLD up to margin x the B8-vs-B1 decode floor (still capped by --kld-cap). "
                         "The floor is a few-sequence estimate; 1.5 absorbs its sampling noise.")
    ap.add_argument("--min-top1-pct", type=float, default=None,
                    help="Argmax parity gate: minimum %% of scored GPU-prefill rows whose prefill argmax == decode argmax")
    ap.add_argument("--expect-lora-sha256", default=None,
                    help="Require every compared manifest to record this adapter_model.safetensors SHA-256")
    ap.add_argument("--expect-kv-mode", choices=["int8", "int4"], default=None,
                    help="Require every compared manifest to record this kv_mode")
    ap.add_argument("--expect-no-lora", action="store_true",
                    help="Base-teacher receipt: every compared manifest must record lora_sha256 = null")
    ap.add_argument("--catastrophic-cos", type=float, default=0.85,
                    help="Absolute per-layer floor on the all-sequence mean tap cosine (default 0.85)")
    ap.add_argument("--short-len", type=int, default=64, help="Short prompt token length for live run (default 64)")
    ap.add_argument("--long-len", type=int, default=2048, help="Long prompt token length for live run (default 2048)")
    ap.add_argument("--kv-mode", choices=["auto", "int8", "int4"], default="int8")
    ap.add_argument("--layers", default="19,23,27,31,35", help="Tap layers CSV")
    ap.add_argument("--tap-dtype", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--fp8-tc", type=int, choices=[0, 1], default=0,
                    help="Pass --fp8-tc 0|1 to dump-hidden (default 0, BF16 dense prefill)")
    ap.add_argument("--noise-floor", action="store_true",
                    help="Also dump a forward_chunk(B=1) reference (default ON in live Option A mode)")
    ap.add_argument("--no-noise-floor", action="store_true",
                    help="Skip the decode B=1 noise-floor run in live mode")
    ap.add_argument("--noise-floor-dir", type=Path, default=None,
                    help="Optional offline decode B=1 dump directory for Option A calibration")
    ap.add_argument("--noise-floor-kld", type=float, default=None,
                    help="Optional pre-measured decode B=1 vs B=8 KLD for offline Option A calibration")
    ap.add_argument("--strict", action="store_true",
                    help="Enforce strict 0.005 diagnostic KLD ceiling instead of Option A noise-floor calibration")
    ap.add_argument("--kld-cap", type=float, default=DEFAULT_KLD_CAP,
                    help="Hard Option A KLD ceiling matching BF16 gold (default 0.025)")
    ap.add_argument("--kld-limit", type=float, default=None,
                    help="Explicit KLD ceiling override (default: Option A calibrated <= 0.025, or 0.005 with --strict)")
    ap.add_argument("--cos-limit", type=float, default=DEFAULT_COS_LIMIT, help="Hard tap cosine floor (default 0.999)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    ap.add_argument("--self-test", action="store_true", help="Run built-in CPU self-test")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.expect_no_lora and (args.lora is not None or args.expect_lora_sha256):
        ap.error("--expect-no-lora contradicts --lora / --expect-lora-sha256")
    if args.extensa is not None or args.model is not None:
        if args.extensa is None or args.model is None:
            ap.error("live mode requires both --extensa and --model")
        return run_live_parity(args)
    if args.prefill_dir is None or args.decode_dir is None:
        ap.error("provide either (--prefill-dir and --decode-dir), (--extensa and --model), or --self-test")

    floor_report = None
    floor_kld = args.noise_floor_kld
    if args.noise_floor_dir is not None:
        _, _, pf_man = load_dump_dir(args.prefill_dir)
        lm_path = args.lm_head
        if lm_path is None and pf_man and pf_man.get("lm_head_bf16"):
            cand = Path(pf_man["lm_head_bf16"])
            lm_path = cand if cand.is_file() else (args.prefill_dir / cand)
        if lm_path is None or not lm_path.is_file():
            ap.error("--noise-floor-dir requires --lm-head (or lm_head_bf16 in manifest.json)")
        gpu_seq_ids = (
            {int(c["seq_id"]) for c in pf_man["sequences"] if int(c["gpu_prefill_rows"]) > 0}
            if pf_man and isinstance(pf_man.get("sequences"), list)
            else None
        )
        floor_report = measure_noise_floor(args.decode_dir, args.noise_floor_dir, lm_path, gpu_prefill_seq_ids=gpu_seq_ids)
        floor_kld = floor_report["gpu_prefill_mean_kld"]

    passed, report = verify_parity(
        args.prefill_dir,
        args.decode_dir,
        args.lm_head,
        args.kld_limit,
        args.cos_limit,
        strict=args.strict,
        kld_cap=args.kld_cap,
        noise_floor_kld=floor_kld,
        noise_floor_margin=args.noise_floor_margin,
        min_top1_pct=args.min_top1_pct,
        expect_lora_sha256=args.expect_lora_sha256,
        expect_kv_mode=args.expect_kv_mode,
        expect_no_lora=args.expect_no_lora,
        catastrophic_cos=args.catastrophic_cos,
    )
    if floor_report is not None:
        report["noise_floor"] = floor_report
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
