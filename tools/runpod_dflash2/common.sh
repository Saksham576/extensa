# Shared helpers for the RunPod DFlash2 retrain stages. Source, do not execute.
# shellcheck shell=bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STAGE_DIR="$REPO_ROOT/tools/runpod_dflash2"

# Everything large lives on the RunPod network volume (override with WORK=...).
WORK="${WORK:-/workspace/dflash2}"
MODELS="${MODELS:-$WORK/models}"
MODEL_DIR="${MODEL_DIR:-$MODELS/qwen4-35b-a3b-nvfp4}"
LORA_DIR="${LORA_DIR:-$MODELS/qwen4-35b-a3b-extensa-lora-v071}"
INCOAI_DIR="${INCOAI_DIR:-$MODELS/qwen4-35b-a3b-dflash2-incoai}"
INPUTS_DIR="${INPUTS_DIR:-$WORK/inputs}"          # Electra prepare_inputs.py message-format JSONL
PROMPTS="${PROMPTS:-$WORK/prompts/prompts.jsonl}" # prepare_prompts.py output
GEN_DIR="${GEN_DIR:-$WORK/gen}"
DUMP_DIR="${DUMP_DIR:-$WORK/dump}"
TRAIN_DIR="${TRAIN_DIR:-$WORK/train}"
EVAL_DIR="${EVAL_DIR:-$WORK/eval}"
LOG_DIR="${LOG_DIR:-$WORK/logs}"
EXTENSA="${EXTENSA:-$REPO_ROOT/build/extensa}"
PY="${PY:-python3}"

# Pinned artifacts (verified against the HF LFS SHA-256 and the local release copies).
LORA_SHA256="a9f25ac2cf45e1fe15d7f8674a9cbfcfe6dfff2df719bd79080ecaa353764002"
INCOAI_SHA256="9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1"
KV_MODE="int4"
CTX="${CTX:-32768}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-32768}"
TAP_LAYERS="19,23,27,31,35"

DRY_RUN="${DRY_RUN:-0}"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { printf '[%s] [%s] %s\n' "$(ts)" "${STAGE:-runpod}" "$*" >&2; }
die() { log "FATAL: $*"; exit 1; }

# run CMD...: print, then execute unless DRY_RUN=1.
run() {
    log "+ $*"
    if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
    "$@"
}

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

verify_sha() {  # verify_sha FILE EXPECTED LABEL
    local f="$1" want="$2" label="$3" got
    if [[ "$DRY_RUN" == "1" ]]; then log "$label: (dry-run) would verify sha256 of $f"; return 0; fi
    [[ -f "$f" ]] || die "$label: missing $f"
    got=$(sha256_of "$f")
    [[ "$got" == "$want" ]] || die "$label: sha256 mismatch for $f: got $got want $want"
    log "$label: sha256 OK ($got)"
}

free_gb() { df -P -B1G "$1" | awk 'NR==2 {print $4}'; }

require_free_gb() {  # require_free_gb DIR GB LABEL
    local dir="$1" need="$2" label="$3" have
    mkdir -p "$dir"
    have=$(free_gb "$dir")
    log "$label: ${have} GB free on $(df -P "$dir" | awk 'NR==2 {print $6}'), need ~${need} GB"
    if [[ "$have" -lt "$need" ]]; then
        if [[ "$DRY_RUN" == "1" ]]; then log "$label: (dry-run) would abort: not enough disk"; return 0; fi
        die "$label: not enough disk (${have} GB < ${need} GB)"
    fi
}

# Stage outcome markers so run_all.sh --from-stage can resume and we never reuse a half-written stage.
mark_done() { [[ "$DRY_RUN" == "1" ]] || { mkdir -p "$WORK/.done"; ts > "$WORK/.done/$1"; }; }
is_done() { [[ -f "$WORK/.done/$1" ]]; }

parse_common_flag() {  # returns 0 if consumed
    case "$1" in
        --dry-run) DRY_RUN=1; export DRY_RUN; return 0 ;;
        *) return 1 ;;
    esac
}

mkdir -p "$LOG_DIR" 2>/dev/null || true
