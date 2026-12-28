#!/usr/bin/env bash
# Run stages 00 -> 04 with timestamps, stop on the first failure, resume with --from-stage N.
#   bash tools/runpod_dflash2/run_all.sh                 # everything
#   bash tools/runpod_dflash2/run_all.sh --from-stage 2  # after a fixed stage-02 failure
#   bash tools/runpod_dflash2/run_all.sh --dry-run       # print every command, touch nothing
# Knobs (env): WORK, NUM_GPUS, TARGET_TOKENS (25M), GEN_TIME_BUDGET_MIN (0 = none), ALLOW_PARTIAL_GEN,
#              PARITY_TOKENS, TRAIN_ARGS, PAIRS, MAX_TOKENS. See README.md.
STAGE=run-all
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

FROM=0; TO=4
while [[ $# -gt 0 ]]; do
    parse_common_flag "$1" && { shift; continue; }
    case "$1" in
        --from-stage) FROM="$2"; shift ;;
        --to-stage) TO="$2"; shift ;;
        *) die "unknown flag $1" ;;
    esac
    shift
done
[[ "$FROM" =~ ^[0-4]$ && "$TO" =~ ^[0-4]$ && "$FROM" -le "$TO" ]] || die "--from-stage/--to-stage must be 0..4"
dry=(); [[ "$DRY_RUN" == "1" ]] && dry=(--dry-run)

stage_01() {
    local n; n=$(detect_gpus)
    [[ -s "$PROMPTS" || "$DRY_RUN" == "1" ]] || die "missing $PROMPTS (stage 00)"
    local rc=0
    "$PY" "$STAGE_DIR/01_generate_onpolicy.py" --prompts "$PROMPTS" --out-dir "$GEN_DIR" \
        --work-dir "$WORK/gen_work" --extensa "$EXTENSA" --model "$MODEL_DIR" --lora "$LORA_DIR" \
        --dflash "$INCOAI_DIR" --gpus "$(gpu_csv "$n")" --ctx "$CTX" --max-seq-len "$MAX_SEQ_LEN" \
        --kv-mode "$KV_MODE" --spec-window 8 \
        --target-assistant-tokens "${TARGET_TOKENS:-25000000}" \
        --time-budget-min "${GEN_TIME_BUDGET_MIN:-0}" "${dry[@]}" 2>&1 | tee -a "$LOG_DIR/01_gen.log" || rc=$?
    if [[ "$rc" == "4" && "${ALLOW_PARTIAL_GEN:-0}" == "1" ]]; then
        log "generation stopped below 90% of target; continuing because ALLOW_PARTIAL_GEN=1"
        rc=0
    fi
    [[ "$rc" == "0" ]] || die "stage 01 failed (exit $rc; 3=template mismatch, 4=below 90% of target)"
    mark_done 01
}

t_all=$(date +%s)
for s in $(seq "$FROM" "$TO"); do
    t0=$(date +%s)
    log "===== stage 0$s start ====="
    case "$s" in
        0) bash "$STAGE_DIR/00_setup_pod.sh" "${dry[@]}" ;;
        1) stage_01 ;;
        2) bash "$STAGE_DIR/02_dump_hidden_parallel.sh" "${dry[@]}" ;;
        3) bash "$STAGE_DIR/03_train_ddp.sh" "${dry[@]}" ;;
        4) bash "$STAGE_DIR/04_eval_pod_ab.sh" "${dry[@]}" ;;
    esac || die "stage 0$s FAILED after $(( $(date +%s) - t0 ))s; fix and rerun with --from-stage $s"
    log "===== stage 0$s done in $(( ($(date +%s) - t0) / 60 )) min ====="
done
log "all stages done in $(( ($(date +%s) - t_all) / 60 )) min"
