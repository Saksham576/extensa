#!/usr/bin/env python3
"""Step-0 Decode-Parity Verification Gate for `extensa dump-hidden`.

Compares `extensa dump-hidden` prefill taps `[19, 23, 27, 31, 35]` and post-mixer
`final_hidden` logits (computed against Q6_32-dequantized `lm_head.bf16`) against live
`forward_chunk(B=8)` decode (`--parity-decode`) on short + 2K-token prompts.

Hard Step-0 Gate (exits non-zero on failure):
  - Mean logit KLD(decode || prefill) <= 0.005  (--kld-limit)
  - Mean tap cosine similarity        >= 0.999  (--cos-limit) across ALL tap layers
  - Mandatory header invariants: prefill shard MUST have fp4_tc=0 & deterministic_prefill=1

Usage:
  # 1. Compare pre-dumped prefill vs --parity-decode directories:
  python3 tools/verify_dump_hidden_parity.py \\
      --prefill-dir /tmp/dh_prefill --decode-dir /tmp/dh_decode \\
      [--lm-head /tmp/dh_prefill/lm_head.bf16]

  # 2. End-to-end live run (short + 2K prompts) invoking ./build/extensa:
  python3 tools/verify_dump_hidden_parity.py \\
      --extensa ./build/extensa --model /path/to/Qwen4-35B-A3B-NVFP4 \\
      [--lora /path/to/lora] [--fp8-tc 0] [--tap-dtype fp8] [--noise-floor]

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

DEFAULT_KLD_LIMIT = 0.005
DEFAULT_COS_LIMIT = 0.999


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


def kl_and_topk_from_logits(gold_logits: np.ndarray, cand_logits: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Compute per-row exact forward KL(p_gold || p_cand) and top-1 / top-5 agreement counts."""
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
    top1 = int(np.sum(ranks == 0))
    top5 = int(np.sum(ranks < 5))

    g_shift = g - np.max(g, axis=-1, keepdims=True)
    c_shift = c - np.max(c, axis=-1, keepdims=True)
    exp_g = np.exp(g_shift)
    zg = np.sum(exp_g, axis=-1)
    zc = np.sum(np.exp(c_shift), axis=-1)
    prob = exp_g / zg[:, None]
    kls = np.sum(prob * (g_shift - c_shift), axis=-1) + (np.log(zc) - np.log(zg))
    kls = np.maximum(0.0, kls)
    return kls, top1, top5


def compute_logits_kld_streaming(
    gold_hidden: np.ndarray,
    cand_hidden: np.ndarray,
    lm_head_bf16_path: Path,
    hidden_size: int,
    row_chunk: int = 32,
) -> tuple[np.ndarray, int, int, int]:
    """Compute exact full-vocab KLD(decode || prefill) streaming over scored rows."""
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
        top1_tot = top5_tot = 0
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
                kls, t1, t5 = kl_and_topk_from_logits(g_log, c_log)
                kls_all.append(kls)
                top1_tot += t1
                top5_tot += t5
        return np.concatenate(kls_all), top1_tot, top5_tot, vocab_size
    except ImportError:
        pass

    # Pure-NumPy chunked-vocab matmul (keeps peak RAM tiny even at 248,320 vocab!)
    n = gold_hidden.shape[0]
    kls_all_np: list[np.ndarray] = []
    top1_tot = top5_tot = 0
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
        kls, t1, t5 = kl_and_topk_from_logits(g_log, c_log)
        kls_all_np.append(kls)
        top1_tot += t1
        top5_tot += t5
    return np.concatenate(kls_all_np), top1_tot, top5_tot, vocab_size


def verify_parity(
    prefill_dir: Path,
    decode_dir: Path,
    lm_head_path: Path | None,
    kld_limit: float,
    cos_limit: float,
    expected_layers: list[int] | None = None,
    require_prefill_coverage: bool = True,
) -> tuple[bool, dict]:
    pf_hdrs, pf_recs, pf_man = load_dump_dir(prefill_dir)
    dec_hdrs, dec_recs, dec_man = load_dump_dir(decode_dir)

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

    # Prefill coverage: count the rows that really ran through GPU prefill, per sequence. Without this
    # the gate can pass while every candidate row silently fell back to the decode path.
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
    longest = max(coverage, key=lambda c: c["seq_len"]) if coverage else None
    coverage_pass = True
    if require_prefill_coverage:
        coverage_pass = longest is not None and longest["gpu_prefill_rows"] > 0
    coverage_summary = {
        "gpu_prefill_rows": sum(c["gpu_prefill_rows"] for c in coverage),
        "fallback_chunk_rows": sum(c["chunk_rows"] for c in coverage),
        "long_sequences": len(long_recs),
        "long_sequences_with_gpu_prefill": sum(1 for c in long_recs if c["gpu_prefill_rows"] > 0),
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

    per_layer_cos: dict[int, list[np.ndarray]] = {lid: [] for lid in tap_layers}
    hid_cos_list: list[np.ndarray] = []
    gold_hids: list[np.ndarray] = []
    cand_hids: list[np.ndarray] = []
    seq_lengths: list[int] = []

    for pf, dec in zip(pf_recs, dec_recs):
        if pf.seq_len != dec.seq_len or not np.array_equal(pf.token_ids, dec.token_ids):
            raise ValueError(f"token_ids mismatch on seq_id={pf.seq_id}")
        if not np.array_equal(pf.scored_mask, dec.scored_mask):
            raise ValueError(f"scored_mask mismatch on seq_id={pf.seq_id}")
        if pf.tap_span_start != dec.tap_span_start or pf.tap_span_len != dec.tap_span_len:
            raise ValueError(f"tap span mismatch on seq_id={pf.seq_id}")
        seq_lengths.append(pf.seq_len)
        for slot, lid in enumerate(tap_layers):
            cos = rowwise_cosine(dec.taps_f32[:, slot, :], pf.taps_f32[:, slot, :])
            per_layer_cos[lid].append(cos)
        if pf.num_scored > 0:
            hid_cos_list.append(rowwise_cosine(dec.final_hidden_f32, pf.final_hidden_f32))
            gold_hids.append(dec.final_hidden_f32)
            cand_hids.append(pf.final_hidden_f32)

    layer_summary: dict[str, dict[str, float]] = {}
    taps_pass = True
    for lid in tap_layers:
        c = np.concatenate(per_layer_cos[lid]) if per_layer_cos[lid] else np.array([1.0])
        mean_c = float(np.mean(c))
        p05_c = float(np.percentile(c, 5))
        min_c = float(np.min(c))
        ok_l = mean_c >= cos_limit
        if not ok_l:
            taps_pass = False
        layer_summary[str(lid)] = {
            "mean_cos": mean_c,
            "p05_cos": p05_c,
            "min_cos": min_c,
            "pass": ok_l,
        }

    hid_cos_all = np.concatenate(hid_cos_list) if hid_cos_list else np.array([1.0])
    final_hidden_summary = {
        "scored_rows": int(hid_cos_all.size),
        "mean_cos": float(np.mean(hid_cos_all)),
        "p05_cos": float(np.percentile(hid_cos_all, 5)),
        "min_cos": float(np.min(hid_cos_all)),
    }

    if lm_head_path is None or not lm_head_path.is_file():
        raise ValueError("missing --lm-head FILE.bf16 (pass --dump-lm-head when running dump-hidden)")

    gold_mat = np.concatenate(gold_hids, axis=0)
    cand_mat = np.concatenate(cand_hids, axis=0)
    kls, top1, top5, vocab_size = compute_logits_kld_streaming(gold_mat, cand_mat, lm_head_path, hidden_size)
    mean_kld = float(np.mean(kls))
    p95_kld = float(np.percentile(kls, 95))
    max_kld = float(np.max(kls))
    kld_pass = mean_kld <= kld_limit

    passed = taps_pass and kld_pass and coverage_pass
    report = {
        "pass": passed,
        "sequences": len(pf_recs),
        "seq_lengths": seq_lengths,
        "tap_layers": tap_layers,
        "tap_dtype": "fp8" if pf_hdrs[0].tap_fp8 else "bf16",
        "prefill_fp4_tc": 0,
        "prefill_fp8_tc": int(pf_hdrs[0].fp8_tc),
        "deterministic_prefill": int(pf_hdrs[0].deterministic_prefill),
        "kld_limit": kld_limit,
        "cos_limit": cos_limit,
        "logits": {
            "vocab_size": vocab_size,
            "scored_rows": int(kls.size),
            "mean_kld": mean_kld,
            "p95_kld": p95_kld,
            "max_kld": max_kld,
            "top1_pct": 100.0 * top1 / max(1, int(kls.size)),
            "top5_pct": 100.0 * top5 / max(1, int(kls.size)),
            "pass": kld_pass,
        },
        "final_hidden": final_hidden_summary,
        "taps": layer_summary,
        "prefill_coverage": coverage_summary,
    }
    if not passed and pf_hdrs[0].fp8_tc:
        report["hint"] = (
            "Step-0 gate failed with --fp8-tc 1. Re-run `extensa dump-hidden` with `--fp8-tc 0` "
            "(BF16 dense prefill) and re-check parity."
        )
    return passed, report


def measure_noise_floor(ref_dir: Path, alt_dir: Path, lm_head_path: Path) -> dict:
    """Decode-vs-decode floor: forward_chunk(B=8) vs forward_chunk(B=1) on the same tokens.

    Top-8 routing turns any rounding difference into occasional expert swaps that compound over 40 layers, so
    two valid decode batch shapes already disagree. The gate limits are only meaningful against this floor.
    """
    ref_hdrs, ref_recs, _ = load_dump_dir(ref_dir)
    alt_hdrs, alt_recs, _ = load_dump_dir(alt_dir)
    if ref_hdrs[0].tap_layers != alt_hdrs[0].tap_layers or len(ref_recs) != len(alt_recs):
        raise ValueError("noise-floor dumps do not match the parity reference")
    tap_layers = ref_hdrs[0].tap_layers
    per_layer: dict[int, list[np.ndarray]] = {lid: [] for lid in tap_layers}
    gold, cand = [], []
    for a, b in zip(ref_recs, alt_recs):
        if not np.array_equal(a.token_ids, b.token_ids):
            raise ValueError(f"noise-floor token_ids mismatch on seq_id={a.seq_id}")
        for slot, lid in enumerate(tap_layers):
            per_layer[lid].append(rowwise_cosine(a.taps_f32[:, slot, :], b.taps_f32[:, slot, :]))
        if a.num_scored > 0:
            gold.append(a.final_hidden_f32)
            cand.append(b.final_hidden_f32)
    kls, top1, _, _ = compute_logits_kld_streaming(np.concatenate(gold), np.concatenate(cand), lm_head_path,
                                                   ref_hdrs[0].hidden_size)
    return {
        "reference": "forward_chunk(B=8) vs forward_chunk(B=1)",
        "mean_kld": float(np.mean(kls)),
        "top1_pct": 100.0 * top1 / max(1, int(kls.size)),
        "taps_mean_cos": {str(lid): float(np.mean(np.concatenate(per_layer[lid]))) for lid in tap_layers},
    }


def run_live_parity(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="extensa_step0_parity_") as td:
        tmp = Path(td)
        jsonl_path = tmp / "parity_prompts.jsonl"
        pf_dir = tmp / "prefill"
        dec_dir = tmp / "decode"
        lm_head_path = tmp / "lm_head.bf16"

        # Deterministic prompts covering:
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

        base_cmd = [
            str(args.extensa),
            "dump-hidden",
            str(args.model),
            "--input",
            str(jsonl_path),
            "--ctx",
            str(max(4096, args.long_len + 256)),
            "--kv-mode",
            args.kv_mode,
            "--layers",
            args.layers,
            "--tap-dtype",
            args.tap_dtype,
            "--fp8-tc",
            str(args.fp8_tc),
        ]
        if args.lora:
            base_cmd += ["--lora", str(args.lora)]

        pf_cmd = base_cmd + ["--output", str(pf_dir), "--dump-lm-head", str(lm_head_path)]
        dec_cmd = base_cmd + ["--output", str(dec_dir), "--parity-decode"]
        runs = [("prefill", pf_cmd), ("parity-decode", dec_cmd)]
        floor_dir = tmp / "decode_b1"
        if args.noise_floor:
            runs.append(("parity-decode B=1", base_cmd + ["--output", str(floor_dir), "--parity-decode",
                                                          "--parity-chunk", "1"]))

        for label, cmd in runs:
            print(f"[step0] running {label}: {' '.join(cmd)}", file=sys.stderr)
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                print(f"[step0] FAIL: {label} command exited with {proc.returncode}", file=sys.stderr)
                return proc.returncode

        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        passed, report = verify_parity(pf_dir, dec_dir, lm_head_path, args.kld_limit, args.cos_limit,
                                       expected_layers=layers)
        if args.noise_floor:
            # Informational only: the hard gate above is unchanged.
            report["noise_floor"] = measure_noise_floor(dec_dir, floor_dir, lm_head_path)
        if args.json_out:
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0 if passed else 1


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

    print("PASS: verify_dump_hidden_parity self-test (BF16/FP8 exact match, KLD gate fail, tap cos gate fail, "
          "zero-coverage fail, tap-order reject, W4A4 reject)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefill-dir", type=Path, help="Directory (or shard file) dumped in prefill mode")
    ap.add_argument("--decode-dir", type=Path, help="Directory (or shard file) dumped in --parity-decode mode")
    ap.add_argument("--lm-head", type=Path, default=None, help="Q6_32-dequantized lm_head.bf16 path")
    ap.add_argument("--extensa", type=Path, default=None, help="Path to extensa binary for live Step-0 parity run")
    ap.add_argument("--model", type=Path, default=None, help="Model directory for live Step-0 parity run")
    ap.add_argument("--lora", type=Path, default=None, help="Optional LoRA directory for live Step-0 parity run")
    ap.add_argument("--short-len", type=int, default=64, help="Short prompt token length for live run (default 64)")
    ap.add_argument("--long-len", type=int, default=2048, help="Long prompt token length for live run (default 2048)")
    ap.add_argument("--kv-mode", choices=["auto", "int8", "int4"], default="int8")
    ap.add_argument("--layers", default="19,23,27,31,35", help="Tap layers CSV")
    ap.add_argument("--tap-dtype", choices=["fp8", "bf16"], default="fp8")
    ap.add_argument("--fp8-tc", type=int, choices=[0, 1], default=0,
                    help="Pass --fp8-tc 0|1 to dump-hidden (default 0, BF16 dense prefill)")
    ap.add_argument("--noise-floor", action="store_true",
                    help="Also dump a forward_chunk(B=1) reference and report the decode B=1 vs B=8 floor")
    ap.add_argument("--kld-limit", type=float, default=DEFAULT_KLD_LIMIT, help="Hard mean KLD ceiling (default 0.005)")
    ap.add_argument("--cos-limit", type=float, default=DEFAULT_COS_LIMIT, help="Hard tap cosine floor (default 0.999)")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    ap.add_argument("--self-test", action="store_true", help="Run built-in CPU self-test")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if args.extensa is not None or args.model is not None:
        if args.extensa is None or args.model is None:
            ap.error("live mode requires both --extensa and --model")
        return run_live_parity(args)
    if args.prefill_dir is None or args.decode_dir is None:
        ap.error("provide either (--prefill-dir and --decode-dir), (--extensa and --model), or --self-test")

    passed, report = verify_parity(args.prefill_dir, args.decode_dir, args.lm_head, args.kld_limit, args.cos_limit)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
