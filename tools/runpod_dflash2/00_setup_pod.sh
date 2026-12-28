#!/usr/bin/env bash
# Stage 00: install deps, build Extensa for this pod's GPU arch, download + SHA-verify all weights,
# and build prompts.jsonl from the Electra corpus inputs (concurrently with the downloads).
#
# Inputs (one of):
#   $PROMPTS already present (upload the prepared prompts.jsonl; skips the ~8 min prepare step), or
#   $INPUTS_DIR/{of10k_coding,of10k_reasoning,swesmith_agentic,swe-bench,showdown}.jsonl
#     (Electra: /srv/datasets/dflash_corpus_30m/inputs/, produced by its prepare_inputs.py).
# LoRA v071: HF_TOKEN with read access to dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA, or upload
#   adapter_config.json + adapter_model.safetensors into $LORA_DIR beforehand. Either way the
#   adapter SHA-256 must equal $LORA_SHA256.
STAGE=00-setup
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SKIP_APT=0; SKIP_BUILD=0; SKIP_DOWNLOAD=0
while [[ $# -gt 0 ]]; do
    parse_common_flag "$1" && { shift; continue; }
    case "$1" in
        --skip-apt) SKIP_APT=1 ;;
        --skip-build) SKIP_BUILD=1 ;;
        --skip-download) SKIP_DOWNLOAD=1 ;;
        *) die "unknown flag $1" ;;
    esac
    shift
done

# Disk guard for this stage. The 700 GB default sizes the full 25M run (weights ~30 GB + gen ~5 GB +
# dumps ~500 GB + ckpts); a smaller pod disk running the 5M pilot (~120 GB total) can lower it via
# MIN_FREE_GB. Stage 02 still enforces its own exact per-teacher dump estimate before dumping, so
# lowering this never risks a mid-dump disk exhaustion.
MIN_FREE_GB="${MIN_FREE_GB:-700}"
N=$(detect_gpus)
log "GPUs: $N x $(gpu_name); WORK_ROOT=$WORK_ROOT RUN_DIR=$RUN_DIR"
mkd "$MODELS" "$(dirname "$PROMPTS")"
require_free_gb "$WORK_ROOT" "$MIN_FREE_GB" "setup (MIN_FREE_GB=$MIN_FREE_GB; weights ~30 GB + gen ~5 GB + dumps + ckpts)"

# ---------- deps ----------
if [[ "$SKIP_APT" == "0" ]]; then
    SUDO=""; [[ "$(id -u)" == "0" ]] || SUDO="sudo"
    run $SUDO apt-get update -y
    run $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ninja-build liburing-dev libpcre2-dev pkg-config rsync jq git
fi
need_cmd nvcc || [[ "$DRY_RUN" == "1" ]] || die "nvcc not found: use a RunPod *devel* CUDA >= 12.8 image"
if [[ "$DRY_RUN" != "1" ]]; then
    cuda_ver=$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
    log "nvcc $cuda_ver"
    awk -v v="$cuda_ver" 'BEGIN { split(v, a, "."); exit !(a[1] > 12 || (a[1] == 12 && a[2] >= 8)) }' \
        || die "CUDA $cuda_ver < 12.8 cannot build sm_100a/sm_120a"
fi
run "$PY" -m pip install --upgrade --quiet "huggingface_hub[hf_transfer]>=0.34" hf_transfer safetensors numpy \
    "transformers==4.57.6" tiktoken blobfile
# torch must support this GPU's arch (sm_100 / sm_120 need a cu128+ wheel).
if [[ "$DRY_RUN" != "1" ]]; then
    if ! "$PY" - <<'EOF'
import sys, torch
cap = torch.cuda.get_device_capability(0)
arch = f"sm_{cap[0]}{cap[1]}"
ok = torch.cuda.is_available() and arch in torch.cuda.get_arch_list()
print(f"[setup] torch {torch.__version__} cuda={torch.version.cuda} arch={arch} supported={ok}", file=sys.stderr)
sys.exit(0 if ok else 1)
EOF
    then
        run "$PY" -m pip install --upgrade --quiet torch --index-url https://download.pytorch.org/whl/cu128
    fi
fi

# ---------- build (runs while downloads proceed) ----------
build_pid=""
if [[ "$SKIP_BUILD" == "0" ]]; then
    (
        cd "$REPO_ROOT"
        run "$PY" configure.py --models=qwen4_moe
        run ninja
        run ./build/extensa-test --cpu-only
    ) >> "$(logf 00_build.log)" 2>&1 &
    build_pid=$!
    log "build started (pid $build_pid)"
fi

# ---------- prompts (CPU-bound, concurrent) ----------
prompts_pid=""
if [[ -s "$PROMPTS" ]]; then
    log "prompts present: $PROMPTS ($(wc -l < "$PROMPTS") rows); skipping prepare_prompts"
else
    for f in of10k_coding of10k_reasoning swesmith_agentic swe-bench showdown; do
        [[ -s "$INPUTS_DIR/$f.jsonl" || "$DRY_RUN" == "1" ]] || die "missing corpus input $INPUTS_DIR/$f.jsonl (rsync from Electra, see README)"
    done
    (
        run "$PY" "$STAGE_DIR/prepare_prompts.py" \
            --input "coding=$INPUTS_DIR/of10k_coding.jsonl" \
            --input "agentic=$INPUTS_DIR/swesmith_agentic.jsonl" \
            --input "general=$INPUTS_DIR/of10k_reasoning.jsonl" \
            --swe-bench "$INPUTS_DIR/swe-bench.jsonl" --showdown "$INPUTS_DIR/showdown.jsonl" \
            --output "$PROMPTS"
    ) >> "$(logf 00_prompts.log)" 2>&1 &
    prompts_pid=$!
    log "prepare_prompts started (pid $prompts_pid)"
fi

# ---------- downloads (parallel, hf_transfer) ----------
export HF_HUB_ENABLE_HF_TRANSFER=1
hf_get() {  # hf_get REPO DEST [allow-pattern...]
    local repo="$1" dest="$2"; shift 2
    run "$PY" - "$repo" "$dest" "$@" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, dest, *pats = sys.argv[1:]
snapshot_download(repo_id=repo, local_dir=dest, allow_patterns=pats or None, max_workers=16)
print(f"[setup] downloaded {repo} -> {dest}", file=sys.stderr)
EOF
}

dl_pids=()
if [[ "$SKIP_DOWNLOAD" == "0" ]]; then
    hf_get RadixArk/Qwen4-35B-A3B-NVFP4 "$MODEL_DIR" >> "$(logf 00_dl_model.log)" 2>&1 & dl_pids+=($!)
    hf_get incoai/Qwen4-35B-A3B-DFlash2 "$INCOAI_DIR" >> "$(logf 00_dl_incoai.log)" 2>&1 & dl_pids+=($!)
    if [[ -s "$LORA_DIR/adapter_model.safetensors" ]]; then
        log "LoRA present in $LORA_DIR (uploaded); not downloading"
    else
        [[ -n "${HF_TOKEN:-}" || "$DRY_RUN" == "1" ]] || die "LoRA repo is private: export HF_TOKEN (read) or upload the adapter into $LORA_DIR"
        hf_get dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA "$MODELS/lora-repo" >> "$(logf 00_dl_lora.log)" 2>&1 & dl_pids+=($!)
    fi
fi
fail=0
for p in "${dl_pids[@]}"; do wait "$p" || fail=1; done
[[ "$fail" == "0" ]] || die "a download failed (see $LOG_DIR/00_dl_*.log)"

# LoRA: pick the adapter whose SHA matches v071 (the repo may hold several versions).
if [[ "$DRY_RUN" != "1" && ! -s "$LORA_DIR/adapter_model.safetensors" ]]; then
    found=""
    while IFS= read -r f; do
        if [[ "$(sha256_of "$f")" == "$LORA_SHA256" ]]; then found="$(dirname "$f")"; break; fi
    done < <(find "$MODELS/lora-repo" -name adapter_model.safetensors)
    [[ -n "$found" ]] || die "no adapter_model.safetensors with sha256 $LORA_SHA256 in dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA"
    mkdir -p "$LORA_DIR"
    cp "$found/adapter_model.safetensors" "$found/adapter_config.json" "$LORA_DIR/"
    log "LoRA v071 found at ${found#"$MODELS/lora-repo"} -> $LORA_DIR"
fi
verify_sha "$LORA_DIR/adapter_model.safetensors" "$LORA_SHA256" "LoRA v071"
[[ -f "$LORA_DIR/adapter_config.json" || "$DRY_RUN" == "1" ]] || die "missing $LORA_DIR/adapter_config.json"
verify_sha "$INCOAI_DIR/model.safetensors" "$INCOAI_SHA256" "IncoAI DFlash2"

# NVFP4 target: every safetensors shard must match the HF LFS SHA-256; the reference chat encoder must exist.
if [[ "$DRY_RUN" != "1" ]]; then
    "$PY" - "$MODEL_DIR" <<'EOF' || die "NVFP4 model verification failed"
import hashlib, sys
from pathlib import Path
from huggingface_hub import HfApi
d = Path(sys.argv[1])
info = HfApi().model_info("RadixArk/Qwen4-35B-A3B-NVFP4", files_metadata=True)
want = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs is not None and s.rfilename.endswith(".safetensors")}
assert want, "no LFS safetensors metadata"
for name, sha in sorted(want.items()):
    h = hashlib.sha256()
    with (d / name).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != sha:
        sys.exit(f"[setup] sha mismatch {name}: {h.hexdigest()} != {sha}")
for need in ("encoding_qwen4.py", "tokenizer_config.json", "config.json"):
    if not (d / need).is_file():
        sys.exit(f"[setup] model dir missing {need}")
print(f"[setup] NVFP4 model: {len(want)} shards sha256 OK, encoder present", file=sys.stderr)
EOF
fi

if [[ -n "$build_pid" ]]; then
    wait "$build_pid" || { [[ "$DRY_RUN" == "1" ]] || tail -30 "$LOG_DIR/00_build.log" >&2; die "build or --cpu-only tests failed"; }
    log "build + extensa-test --cpu-only OK"
fi
if [[ "$DRY_RUN" != "1" ]]; then
    run "$EXTENSA" inspect "$MODEL_DIR" >> "$(logf 00_inspect.log)" 2>&1 || die "extensa inspect failed"
fi
if [[ -n "$prompts_pid" ]]; then
    wait "$prompts_pid" || { [[ "$DRY_RUN" == "1" ]] || tail -30 "$LOG_DIR/00_prompts.log" >&2; die "prepare_prompts failed"; }
    log "prompts: $(wc -l < "$PROMPTS") rows"
fi
# Pure-Python self-tests of the later stages (seconds).
run "$PY" "$STAGE_DIR/01_generate_onpolicy.py" --self-test
run "$PY" "$REPO_ROOT/tools/verify_dump_hidden_parity.py" --self-test
run "$PY" "$REPO_ROOT/tools/train_dflash2_local.py" --self-test
mark_done 00
log "stage 00 done"
