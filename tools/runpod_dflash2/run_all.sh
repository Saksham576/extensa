#!/usr/bin/env bash
# Run stages 00 -> 04 with timestamps, stop on the first failure, resume with --from-stage N.
#   bash tools/runpod_dflash2/run_all.sh --pilot          # 5M-token pilot in runs/pilot5m
#   bash tools/runpod_dflash2/run_all.sh                  # full 25M-token run in runs/full25m
#   bash tools/runpod_dflash2/run_all.sh --from-stage 2   # after a fixed stage-02 failure
#   bash tools/runpod_dflash2/run_all.sh --dry-run        # print every command; creates/deletes nothing
# Knobs (env): WORK_ROOT, RUN_TAG, NUM_GPUS, TARGET_TOKENS, LORA_FRAC (0.7 = 70% LoRA v071 / 30% base NVFP4),
#              GEN_TIME_BUDGET_MIN (0 = none; caps TOTAL generation across both teachers via one shared
#              deadline, GEN_DEADLINE_EPOCH pins it on resume), ALLOW_PARTIAL_GEN, LOAD_WAVE_SIZE (2),
#              PARITY_TOKENS, TRAIN_ARGS, MAX_ANCHORS, LOSS_CHUNK, PAIRS, MAX_TOKENS, BASE_TOL_PCT,
#              MIN_LORA_GAIN_PCT, MIN_FREE_GB (stage-00 disk guard, default 700). See README.md.
for a in "$@"; do [[ "$a" == "--pilot" ]] && export PILOT=1; done
STAGE=run-all
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

FROM=0; TO=4
while [[ $# -gt 0 ]]; do
    parse_common_flag "$1" && { shift; continue; }
    case "$1" in
        --pilot) ;;
        --from-stage) FROM="$2"; shift ;;
        --to-stage) TO="$2"; shift ;;
        *) die "unknown flag $1" ;;
    esac
    shift
done
[[ "$FROM" =~ ^[0-4]$ && "$TO" =~ ^[0-4]$ && "$FROM" -le "$TO" ]] || die "--from-stage/--to-stage must be 0..4"
dry=(); [[ "$DRY_RUN" == "1" ]] && dry=(--dry-run)
log "run $RUN_TAG: target ${TARGET_TOKENS} scored tokens, teachers ${TEACHERS[*]} (LoRA share $LORA_FRAC), dir $RUN_DIR"

stage_01() {
    local n t rc tgt
    n=$(detect_gpus)
    [[ -s "$PROMPTS" || "$DRY_RUN" == "1" ]] || die "missing $PROMPTS (stage 00)"
    local deadline_args=()
    if awk -v m="${GEN_TIME_BUDGET_MIN:-0}" 'BEGIN { exit !(m > 0) }'; then
        # ONE absolute deadline shared by BOTH teachers: GEN_TIME_BUDGET_MIN caps TOTAL generation time
        # (120 min total, not 120 min per teacher). GEN_DEADLINE_EPOCH pins it for a resumed run.
        if [[ -z "${GEN_DEADLINE_EPOCH:-}" ]]; then
            GEN_DEADLINE_EPOCH=$(awk -v m="$GEN_TIME_BUDGET_MIN" -v now="$(date +%s)" 'BEGIN { printf "%d", now + m * 60 }')
        fi
        deadline_args=(--deadline-epoch "$GEN_DEADLINE_EPOCH")
        log "stage 01: shared generation deadline epoch $GEN_DEADLINE_EPOCH (budget ${GEN_TIME_BUDGET_MIN} min total across teachers)"
    fi
    for t in "${TEACHERS[@]}"; do
        tgt=$(teacher_target "$t")
        local lora_args=() partial=()
        [[ "$t" == "lora" ]] && lora_args=(--lora "$LORA_DIR")
        [[ "${ALLOW_PARTIAL_GEN:-0}" == "1" ]] && partial=(--allow-partial)
        log "stage 01 teacher $t: target $tgt scored tokens"
        rc=0
        # The python stage honours --dry-run itself (validates inputs, writes nothing), so it always runs;
        # in dry-run its output goes to /dev/null and a failure still stops here with its exit code.
        "$PY" "$STAGE_DIR/01_generate_onpolicy.py" --prompts "$PROMPTS" --out-dir "$GEN_DIR/$t" \
            --work-dir "$RUN_DIR/gen_work/$t" --extensa "$EXTENSA" --model "$MODEL_DIR" "${lora_args[@]}" \
            --teacher "$t" --dflash "$INCOAI_DIR" --gpus "$(gpu_csv "$n")" --ctx "$CTX" --max-seq-len "$MAX_SEQ_LEN" \
            --kv-mode "$KV_MODE" --spec-window 8 --load-wave-size "$LOAD_WAVE_SIZE" \
            --target-assistant-tokens "$tgt" "${deadline_args[@]}" \
            "${partial[@]}" "${dry[@]}" >> "$(logf "01_gen_$t.log")" 2>&1 || rc=$?
        if [[ "$DRY_RUN" == "1" && "$rc" == "0" ]]; then log "stage 01 teacher $t: dry-run OK (inputs valid, encoder loads)"; fi
        [[ "$rc" == "0" ]] || die "stage 01 ($t) failed (exit $rc; 3=template mismatch, 4=below target; ALLOW_PARTIAL_GEN=1 to accept)"
    done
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
