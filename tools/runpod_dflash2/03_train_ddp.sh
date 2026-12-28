#!/usr/bin/env bash
# Stage 03: multi-GPU torchrun training of the DFlash2 drafter, warm-started from IncoAI.
# The trainer runs step-0 held-out validation of the IncoAI init, validates the EMA every ~20%, switches to
# NVFP4 QAT for the last 18% (validating before and after) and writes val_summary.json; the IncoAI init
# competes in the winner selection, so a worse checkpoint is never crowned.
# Teachers: with both lora and base dumps (default 70/30) it runs --allow-mixed-lora-base, which admits
# exactly {v071 SHA, null}, needs one passing parity receipt per teacher, splits held-out by task group,
# and weights each sequence's loss (--lora-target-frac = LORA_FRAC) so the realized gradient mix matches
# the 70/30 target instead of drifting with per-teacher sequence counts and lengths.
# 32K memory: --loss-chunk 256 and --max-anchors 128 (pilot) / 256 (full) are pinned, and a one-step synthetic
# 32K BF16 + QAT preflight on GPU 0 runs first so an OOM shows up in seconds.
# Extra trainer flags: TRAIN_ARGS="--epochs 1.5" bash 03_train_ddp.sh
STAGE=03-train
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

while [[ $# -gt 0 ]]; do
    parse_common_flag "$1" && { shift; continue; }
    die "unknown flag $1"
done

N=$(detect_gpus)
name=$(gpu_name)
shopt -s nullglob
shard_args=()
receipt_args=()
for t in "${TEACHERS[@]}"; do
    dirs=("$DUMP_DIR/$t"/gpu_*)
    [[ ${#dirs[@]} -gt 0 || "$DRY_RUN" == "1" ]] || die "no $t dumps under $DUMP_DIR/$t (run stage 02)"
    for d in "${dirs[@]}"; do
        [[ -s "$d/.ok" ]] || die "$d has no .ok marker (stage 02 incomplete)"
        shard_args+=(--shards-dir "$d")
    done
    [[ -s "$DUMP_DIR/$t/parity_report.json" || "$DRY_RUN" == "1" ]] || die "missing $t parity receipt"
    receipt_args+=(--parity-report "$DUMP_DIR/$t/parity_report.json")
done
teacher_args=(--expect-kv-mode "$KV_MODE" --require-parity-receipt "${receipt_args[@]}")
case "${TEACHERS[*]}" in
    "lora base") teacher_args+=(--allow-mixed-lora-base --expect-lora-sha256 "$LORA_SHA256" --lora-target-frac "$LORA_FRAC") ;;
    "lora") teacher_args+=(--expect-lora-sha256 "$LORA_SHA256") ;;
    "base") teacher_args+=(--allow-no-lora) ;;
esac

# Consumer RTX cards (5090 etc.) have no NVLink and P2P over PCIe is often broken or disabled on cloud hosts:
# NCCL then hangs on the first all_reduce. Datacenter parts (B200/H100) keep NVLink P2P.
if [[ "$name" == *RTX* || "$name" == *GeForce* ]]; then
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
fi
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"   # single node
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1        # a dead rank aborts the job instead of hanging the rest
log "GPUs: $N x $name; teachers: ${TEACHERS[*]}; NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-unset}"

if [[ -f "$TRAIN_DIR/val_summary.json" && "${FORCE:-0}" != "1" ]]; then
    die "$TRAIN_DIR already holds a finished run (set FORCE=1 or RUN_TAG=... for a new one)"
fi
mkd "$TRAIN_DIR"
# shellcheck disable=SC2206
extra=( ${TRAIN_ARGS:-} )
common=(
    "${shard_args[@]}"
    --lm-head "$DUMP_DIR/lm_head.bf16" --base-model "$MODEL_DIR" --init-drafter "$INCOAI_DIR"
    --out-dir "$TRAIN_DIR" "${teacher_args[@]}"
    --loss-chunk "$LOSS_CHUNK" --max-anchors "$MAX_ANCHORS"
)

# 1. One synthetic 32K step (BF16 + AdamW state, then NVFP4 QAT) on GPU 0 at the run's exact memory knobs.
if ! CUDA_VISIBLE_DEVICES=0 run "$PY" "$REPO_ROOT/tools/train_dflash2_local.py" "${common[@]}" "${extra[@]}" \
    --device cuda --preflight-32k --preflight-seq-len "$MAX_SEQ_LEN" >> "$(logf 03_preflight.log)" 2>&1; then
    [[ "$DRY_RUN" == "1" ]] || tail -20 "$LOG_DIR/03_preflight.log" >&2
    die "32K memory preflight failed (lower MAX_ANCHORS / LOSS_CHUNK)"
fi
[[ "$DRY_RUN" == "1" ]] || grep '^\[preflight\]' "$LOG_DIR/03_preflight.log" | tail -1 >&2

# 2. The real run.
if ! run torchrun --standalone --nnodes 1 --nproc_per_node "$N" "$REPO_ROOT/tools/train_dflash2_local.py" \
    "${common[@]}" "${extra[@]}" >> "$(logf 03_train.log)" 2>&1; then
    die "training failed (see $LOG_DIR/03_train.log)"
fi

if [[ "$DRY_RUN" != "1" ]]; then
    "$PY" - "$TRAIN_DIR/val_summary.json" <<'EOF' || die "val_summary.json check failed"
import json, sys
s = json.load(open(sys.argv[1]))
r = s["results"]
print("[03] held-out (greedy, NVFP4 4/6 fake quant):", file=sys.stderr)
for k in ("step0_init", "bf16_pre_qat_ema", "qat_final", "qat_final_ema"):
    v = r.get(k)
    if v:
        print(f"  {k:18s} score={v['score']:.4f} b8={v['tok_per_round_b8']:.3f} m0={v['tok_per_round_mode0']:.3f} "
              f"m2={v['tok_per_round_mode2']:.3f} deep5-7={v['deep_slots_5_7_acc']:.4f}", file=sys.stderr)
print(f"[03] winner={s['winner']} -> {s['winner_checkpoint']} delta={s['winner_delta_vs_step0']} "
      f"qat_helped={s['qat_helped']}", file=sys.stderr)
if s.get("winner_is_init"):
    print("[03] WARNING: no trained checkpoint beats the IncoAI init on held-out; stage 04 will refuse to run",
          file=sys.stderr)
EOF
fi
mark_done 03
log "stage 03 done"
