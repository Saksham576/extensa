#!/usr/bin/env bash
# Stage 03: multi-GPU torchrun training of the DFlash2 drafter, warm-started from IncoAI.
# The trainer itself runs step-0 held-out validation of the IncoAI init, validates the EMA every ~20%,
# switches to NVFP4 QAT for the last 18% (validating before and after) and writes val_summary.json.
# Refuses to start without a passing parity receipt, the v071 LoRA SHA and int4 KV in every manifest.
# Extra trainer flags: TRAIN_ARGS="--max-steps 400 --epochs 1.5" bash 03_train_ddp.sh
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
for d in "$DUMP_DIR"/gpu_*; do
    [[ -d "$d" ]] || continue
    [[ -f "$d/.ok" || "$DRY_RUN" == "1" ]] || die "$d has no .ok marker (stage 02 incomplete)"
    shard_args+=(--shards-dir "$d")
done
[[ ${#shard_args[@]} -gt 0 || "$DRY_RUN" == "1" ]] || die "no dumps under $DUMP_DIR (run stage 02)"
[[ -s "$DUMP_DIR/parity_report.json" || "$DRY_RUN" == "1" ]] || die "missing parity receipt $DUMP_DIR/parity_report.json"

# Consumer RTX cards (5090 etc.) have no NVLink and P2P over PCIe is often broken or disabled on cloud hosts:
# NCCL then hangs on the first all_reduce. Datacenter parts (B200/H100) keep NVLink P2P.
if [[ "$name" == *RTX* || "$name" == *GeForce* ]]; then
    export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
fi
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"   # single node
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1        # a dead rank aborts the job instead of hanging the rest
log "GPUs: $N x $name; NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-unset}"

mkdir -p "$TRAIN_DIR"
if [[ -f "$TRAIN_DIR/val_summary.json" && "${FORCE:-0}" != "1" ]]; then
    die "$TRAIN_DIR already holds a finished run (set FORCE=1 or TRAIN_DIR=... for a new one)"
fi
# shellcheck disable=SC2206
extra=( ${TRAIN_ARGS:-} )
if ! run torchrun --standalone --nnodes 1 --nproc_per_node "$N" "$REPO_ROOT/tools/train_dflash2_local.py" \
    "${shard_args[@]}" \
    --lm-head "$DUMP_DIR/lm_head.bf16" --base-model "$MODEL_DIR" --init-drafter "$INCOAI_DIR" \
    --out-dir "$TRAIN_DIR" \
    --expect-lora-sha256 "$LORA_SHA256" --expect-kv-mode "$KV_MODE" \
    --parity-report "$DUMP_DIR/parity_report.json" --require-parity-receipt \
    "${extra[@]}" 2>&1 | tee "$LOG_DIR/03_train.log"; then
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
d = s["winner_delta_vs_step0"] or {}
if d.get("score", 0.0) <= 0.0:
    print("[03] WARNING: no checkpoint beats the IncoAI init on held-out; stage 04 will likely keep IncoAI",
          file=sys.stderr)
EOF
fi
mark_done 03
log "stage 03 done"
