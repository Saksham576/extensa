# Shared helpers for the RunPod DFlash2 retrain stages. Source, do not execute.
# shellcheck shell=bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE_DIR="$REPO_ROOT/tools/runpod_dflash2"

# ---- shared, run-independent inputs (weights, corpus, prompts) ----
WORK_ROOT="${WORK_ROOT:-/workspace/dflash2}"
MODELS="${MODELS:-$WORK_ROOT/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS/qwen4-35b-a3b-nvfp4}"
LORA_DIR="${LORA_DIR:-$MODELS/qwen4-35b-a3b-extensa-lora-v071}"
INCOAI_DIR="${INCOAI_DIR:-$MODELS/qwen4-35b-a3b-dflash2-incoai}"
INPUTS_DIR="${INPUTS_DIR:-$WORK_ROOT/inputs}"          # Electra prepare_inputs.py message-format JSONL
PROMPTS="${PROMPTS:-$WORK_ROOT/prompts/prompts.jsonl}" # prepare_prompts.py output
EXTENSA="${EXTENSA:-$REPO_ROOT/build/extensa}"
PY="${PY:-python3}"

# ---- run namespace: pilot and full runs never share an output directory ----
PILOT="${PILOT:-0}"
if [[ "$PILOT" == "1" ]]; then
    RUN_TAG="${RUN_TAG:-pilot5m}"
    TARGET_TOKENS="${TARGET_TOKENS:-5000000}"
    MAX_ANCHORS="${MAX_ANCHORS:-128}"
else
    RUN_TAG="${RUN_TAG:-full25m}"
    TARGET_TOKENS="${TARGET_TOKENS:-25000000}"
    MAX_ANCHORS="${MAX_ANCHORS:-256}"
fi
[[ "$RUN_TAG" =~ ^[a-z0-9][a-z0-9._-]*$ ]] || { echo "bad RUN_TAG '$RUN_TAG'" >&2; exit 2; }
RUN_DIR="${RUN_DIR:-$WORK_ROOT/runs/$RUN_TAG}"
GEN_DIR="$RUN_DIR/gen"      # $GEN_DIR/<teacher>/onpolicy_w*.jsonl
DUMP_DIR="$RUN_DIR/dump"    # $DUMP_DIR/<teacher>/{parts,gpu_*,parity,parity_report.json}, $DUMP_DIR/lm_head.bf16
TRAIN_DIR="$RUN_DIR/train"
EVAL_DIR="$RUN_DIR/eval"
LOG_DIR="$RUN_DIR/logs"

# ---- teachers: share of scored tokens from NVFP4 + LoRA v071 (rest from base NVFP4, no LoRA) ----
LORA_FRAC="${LORA_FRAC:-0.7}"
TEACHERS=()
awk -v f="$LORA_FRAC" 'BEGIN { exit !(f > 0) }' && TEACHERS+=(lora)
awk -v f="$LORA_FRAC" 'BEGIN { exit !(f < 1) }' && TEACHERS+=(base)
awk -v f="$LORA_FRAC" 'BEGIN { exit !(f >= 0 && f <= 1) }' || { echo "LORA_FRAC must be in [0, 1]" >&2; exit 2; }
teacher_target() {  # teacher_target lora|base -> scored-token target
    awk -v t="$TARGET_TOKENS" -v f="$LORA_FRAC" -v k="$1" 'BEGIN { printf "%d", (k == "lora" ? f : 1 - f) * t + 0.5 }'
}

# Pinned artifacts (verified against the HF LFS SHA-256 and the local release copies).
LORA_SHA256="a9f25ac2cf45e1fe15d7f8674a9cbfcfe6dfff2df719bd79080ecaa353764002"
INCOAI_SHA256="9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"
KV_MODE="int4"
CTX="${CTX:-32768}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
TAP_LAYERS="19,23,27,31,35"
LOSS_CHUNK="${LOSS_CHUNK:-256}"
# Processes loading weights at once: each extensa process holds ~18 GiB of private host arenas until its
# weights are on the GPU, so 8 simultaneous loads (~143 GiB) OOM a 128 GB pod.
LOAD_WAVE_SIZE="${LOAD_WAVE_SIZE:-2}"

DRY_RUN="${DRY_RUN:-0}"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
# fd 9 = the stage's original stderr. Dry-run messages always go there, even from inside a step whose
# output is redirected (in dry-run those step logs are /dev/null, so nothing is ever written to disk).
exec 9>&2
log() {
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[%s] [%s] [%s] %s\n' "$(ts)" "$RUN_TAG" "${STAGE:-runpod}" "$*" >&9
    else
        printf '[%s] [%s] [%s] %s\n' "$(ts)" "$RUN_TAG" "${STAGE:-runpod}" "$*" >&2
    fi
}
die() { log "FATAL: $*"; exit 1; }

# run CMD...: print, then execute unless DRY_RUN=1.
run() {
    log "+ $*"
    if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
    "$@"
}

# Log target for a stage sub-step: a file under $LOG_DIR (always appended, so a re-run never truncates an
# earlier log), or /dev/null in dry-run (dry-run writes nothing; its messages go to fd 9 via log()).
logf() {
    if [[ "$DRY_RUN" == "1" ]]; then echo /dev/null; else mkdir -p "$LOG_DIR"; echo "$LOG_DIR/$1"; fi
}
# mkdir that is a no-op in dry-run.
mkd() { [[ "$DRY_RUN" == "1" ]] || mkdir -p "$@"; }

need_cmd() { command -v "$1" >/dev/null 2>&1 || die "missing command: $1"; }

# GPU count: NUM_GPUS override, else nvidia-smi -L | wc -l. Dry runs without GPUs pretend 8.
detect_gpus() {
    if [[ -n "${NUM_GPUS:-}" ]]; then echo "$NUM_GPUS"; return; fi
    local n=0
    if command -v nvidia-smi >/dev/null 2>&1; then n=$(nvidia-smi -L 2>/dev/null | wc -l); fi
    if [[ "$n" -eq 0 && "$DRY_RUN" == "1" ]]; then n=8; fi
    [[ "$n" -gt 0 ]] || die "no GPUs visible (nvidia-smi -L is empty)"
    echo "$n"
}

gpu_csv() { local n="$1"; seq -s, 0 $((n - 1)); }

gpu_name() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1
    else
        echo "unknown"
    fi
}

sha256_of() { sha256sum "$1" | awk '{print $1}'; }
sha256_str() { printf '%s' "$1" | sha256sum | awk '{print $1}'; }

verify_sha() {  # verify_sha FILE EXPECTED LABEL
    local f="$1" want="$2" label="$3" got
    if [[ "$DRY_RUN" == "1" ]]; then log "$label: (dry-run) would verify sha256 of $f"; return 0; fi
    [[ -f "$f" ]] || die "$label: missing $f"
    got=$(sha256_of "$f")
    [[ "$got" == "$want" ]] || die "$label: sha256 mismatch for $f: got $got want $want"
    log "$label: sha256 OK ($got)"
}

free_gb() {  # nearest existing ancestor (the target may not exist yet)
    local d="$1"
    while [[ ! -d "$d" ]]; do d="$(dirname "$d")"; done
    df -P -B1G "$d" | awk 'NR==2 {print $4}'
}

require_free_gb() {  # require_free_gb DIR GB LABEL
    local dir="$1" need="$2" label="$3" have
    have=$(free_gb "$dir")
    log "$label: ${have} GB free for $dir, need ~${need} GB"
    if [[ "$have" -lt "$need" ]]; then
        if [[ "$DRY_RUN" == "1" ]]; then log "$label: (dry-run) would abort: not enough disk"; return 0; fi
        die "$label: not enough disk (${have} GB < ${need} GB)"
    fi
}

# Stage outcome markers (informational; the real reuse guards are the digest-bound .ok files).
mark_done() { [[ "$DRY_RUN" == "1" ]] || { mkdir -p "$RUN_DIR/.done"; ts > "$RUN_DIR/.done/$1"; }; }

# The binary is part of every artifact digest: a rebuilt extensa never reuses older dumps or A/B cells.
extensa_digest() {
    if [[ -f "$EXTENSA" ]]; then sha256_of "$EXTENSA"; else echo "missing-binary"; fi
}

# wait_ready LABEL TIMEOUT_S PATTERN PID:LOG...: block until each process logged PATTERN or exited.
# Used to stagger weight loading (exited processes are judged later by their exit status).
# CALLER CONTRACT: each attempt must log to a FRESH file (truncate/rotate before launch, as stage 02
# does); an appended log lets a stale PATTERN line from a failed previous attempt release the wave early.
wait_ready() {
    local label="$1" timeout="$2" pattern="$3"; shift 3
    local t0 pending pl pid lf
    t0=$(date +%s)
    while :; do
        pending=0
        for pl in "$@"; do
            pid="${pl%%:*}"; lf="${pl#*:}"
            if kill -0 "$pid" 2>/dev/null && ! grep -q "$pattern" "$lf" 2>/dev/null; then pending=$((pending + 1)); fi
        done
        [[ "$pending" == "0" ]] && return 0
        (( $(date +%s) - t0 < timeout )) || die "$label: $pending process(es) not ready after ${timeout}s"
        sleep 5
    done
}

parse_common_flag() {  # returns 0 if consumed
    case "$1" in
        --dry-run) DRY_RUN=1; export DRY_RUN; return 0 ;;
        *) return 1 ;;
    esac
}
