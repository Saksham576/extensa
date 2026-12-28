#!/usr/bin/env bash
# Stage 02: fail-fast Step-0 parity gate on 200K-500K real on-policy tokens (LoRA v071 + int4 KV),
# disk check from exact per-row shard sizes, then N parallel dump-hidden runs (one JSONL part per GPU,
# balanced by token count). Finishes by indexing every shard with the trainer's own reader and checking
# LoRA / kv_mode provenance, so stage 03 cannot start on a corrupt or mixed dump.
STAGE=02-dump
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PARITY_TOKENS="${PARITY_TOKENS:-250000}"
MIN_TOP1_PCT="${MIN_TOP1_PCT:-95}"
NOISE_FLOOR_MARGIN="${NOISE_FLOOR_MARGIN:-1.5}"
SKIP_PARITY=0
while [[ $# -gt 0 ]]; do
    parse_common_flag "$1" && { shift; continue; }
    case "$1" in
        --parity-tokens) PARITY_TOKENS="$2"; shift ;;
        --skip-parity) SKIP_PARITY=1 ;;  # only for re-running dumps after a parity pass already on disk
        *) die "unknown flag $1" ;;
    esac
    shift
done

N=$(detect_gpus)
GPUS=$(gpu_csv "$N")
PARTS="$DUMP_DIR/parts"
PARITY_DIR="$DUMP_DIR/parity"
PARITY_REPORT="$DUMP_DIR/parity_report.json"
mkdir -p "$PARTS" "$LOG_DIR"
shopt -s nullglob
gen_files=("$GEN_DIR"/onpolicy_*.jsonl)
[[ ${#gen_files[@]} -gt 0 || "$DRY_RUN" == "1" ]] || die "no $GEN_DIR/onpolicy_*.jsonl (run stage 01)"
[[ -x "$EXTENSA" || "$DRY_RUN" == "1" ]] || die "missing $EXTENSA (run stage 00)"

# ---------- 1. parity gate (fail fast, before hours of dumping) ----------
if [[ "$SKIP_PARITY" == "1" ]]; then
    [[ -s "$PARITY_REPORT" ]] || die "--skip-parity needs an existing $PARITY_REPORT"
    "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$PARITY_REPORT" \
        || die "existing parity report is not a pass"
    log "reusing passing parity report $PARITY_REPORT"
else
    rm -f "$PARITY_REPORT"   # never let a stale receipt from an earlier run pass the gate
    parity_args=()
    for f in "${gen_files[@]}"; do parity_args+=(--input-jsonl "$f"); done
    run "$PY" "$REPO_ROOT/tools/verify_dump_hidden_parity.py" \
        --extensa "$EXTENSA" --model "$MODEL_DIR" --lora "$LORA_DIR" --kv-mode "$KV_MODE" \
        "${parity_args[@]}" --parity-tokens "$PARITY_TOKENS" \
        --max-seq-len "$MAX_SEQ_LEN" --ctx "$CTX" --gpus "$GPUS" \
        --min-top1-pct "$MIN_TOP1_PCT" --noise-floor-margin "$NOISE_FLOOR_MARGIN" \
        --expect-lora-sha256 "$LORA_SHA256" --expect-kv-mode "$KV_MODE" \
        --work-dir "$PARITY_DIR" --json-out "$PARITY_REPORT" 2>&1 | tee "$LOG_DIR/02_parity.log" \
        | grep -v '^\[extensa\]' || true
    if [[ "$DRY_RUN" != "1" ]]; then
        "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$PARITY_REPORT" \
            || die "PARITY GATE FAILED: see $PARITY_REPORT (do not train on these dumps)"
        log "parity gate PASS ($PARITY_REPORT)"
    fi
fi

# ---------- 2. split by tokens across GPUs + exact disk estimate ----------
if [[ "$DRY_RUN" != "1" ]]; then
    "$PY" - "$PARTS" "$N" "$MAX_SEQ_LEN" "${gen_files[@]}" <<'EOF' || die "part split failed"
import json, sys
from pathlib import Path
parts_dir, n, max_len, files = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
H, T = 2048, 5                       # hidden size, tap layers
rows, seen, dup = [], set(), 0
for f in files:
    for line in open(f):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] in seen:
            dup += 1
            continue
        seen.add(r["id"])
        L = len(r["input_ids"])
        if L > max_len:
            sys.exit(f"row {r['id']} has {L} tokens > --max-seq-len {max_len}")
        span = int(r.get("tap_span_start", 0))
        scored = sum(r["scored_mask"][:L])
        nbytes = 32 + 5 * L + (L - span) * T * (H + 4) + scored * H * 2
        rows.append((L, nbytes, json.dumps({"id": r["id"], "input_ids": r["input_ids"],
                                            "scored_mask": r["scored_mask"], "tap_span_start": span},
                                           separators=(",", ":"))))
rows.sort(key=lambda x: -x[0])       # LPT: longest first onto the least-loaded GPU
load = [0] * n
bins = [[] for _ in range(n)]
for L, nb, line in rows:
    i = min(range(n), key=load.__getitem__)
    load[i] += L
    bins[i].append(line)
for i, b in enumerate(bins):
    tmp = parts_dir / f"part_{i}.jsonl.tmp"
    tmp.write_text("".join(x + "\n" for x in b))
    tmp.rename(parts_dir / f"part_{i}.jsonl")
total_gb = sum(r[1] for r in rows) / 1e9
json.dump({"rows": len(rows), "duplicates_dropped": dup, "tokens": sum(load), "per_gpu_tokens": load,
           "est_dump_gb": round(total_gb, 1)}, open(parts_dir / "split.json", "w"), indent=1)
print(f"[02] {len(rows)} rows ({dup} dup ids dropped), {sum(load)} tokens, est dump {total_gb:.1f} GB, "
      f"per-GPU tokens {min(load)}..{max(load)}", file=sys.stderr)
EOF
    est_gb=$("$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["est_dump_gb"]) + 1)' "$PARTS/split.json")
    require_free_gb "$DUMP_DIR" $(( est_gb + est_gb / 10 + 20 )) "dump"
fi

# ---------- 3. N parallel dumps (resumable per part) ----------
pids=()
for ((i = 0; i < N; i++)); do
    out="$DUMP_DIR/gpu_$i"
    if [[ -f "$out/.ok" ]]; then log "part $i already dumped; skipping"; continue; fi
    extra=()
    [[ "$i" == "0" ]] && extra=(--dump-lm-head "$DUMP_DIR/lm_head.bf16")
    rm -rf "$out"
    (
        export CUDA_VISIBLE_DEVICES="$i"
        # Each dump gets its own cache root so concurrent processes never share warm-profile files.
        export XDG_CACHE_HOME="$DUMP_DIR/cache_gpu_$i"
        run "$EXTENSA" dump-hidden "$MODEL_DIR" --input "$PARTS/part_$i.jsonl" --output "$out" \
            --lora "$LORA_DIR" --kv-mode "$KV_MODE" --ctx "$CTX" --max-seq-len "$MAX_SEQ_LEN" \
            --layers "$TAP_LAYERS" --tap-dtype fp8 --fp8-tc 0 "${extra[@]}"
        [[ "$DRY_RUN" == "1" ]] || touch "$out/.ok"
    ) > "$LOG_DIR/02_dump_gpu$i.log" 2>&1 &
    pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
if [[ "$fail" != "0" ]]; then
    for ((i = 0; i < N; i++)); do
        [[ -f "$DUMP_DIR/gpu_$i/.ok" ]] || { log "part $i FAILED:"; tail -5 "$LOG_DIR/02_dump_gpu$i.log" >&2; }
    done
    die "dump-hidden failed on some GPUs; rerun this stage with --skip-parity to redo only the failed parts"
fi

# ---------- 4. index every shard with the trainer's reader + provenance guard ----------
if [[ "$DRY_RUN" != "1" ]]; then
    "$PY" - "$REPO_ROOT/tools" "$DUMP_DIR" "$N" "$LORA_SHA256" "$KV_MODE" <<'EOF' || die "dump validation failed"
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import train_dflash2_local as tdl
dump, n, sha, kv = Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
dirs = [dump / f"gpu_{i}" for i in range(n)]
prov = tdl.collect_shard_provenance(dirs, expect_lora_sha256=sha, allow_no_lora=False, expect_kv_mode=kv)
index = tdl.build_sequence_index(dirs, [19, 23, 27, 31, 35], None)
split = json.load(open(dump / "parts" / "split.json"))
n_idx = len(index.entries)
if n_idx != split["rows"]:
    sys.exit(f"[02] indexed {n_idx} sequences but split.json has {split['rows']}")
lm = dump / "lm_head.bf16"
if not lm.is_file() or lm.stat().st_size != 248320 * 2048 * 2:
    sys.exit(f"[02] bad lm_head.bf16 ({lm.stat().st_size if lm.is_file() else 'missing'} bytes)")
scored = sum(e.num_scored for e in index.entries)
print(f"[02] dumps OK: {n_idx} sequences, {scored} scored tokens, lora {prov.get('lora_sha256')}, kv {kv}",
      file=sys.stderr)
EOF
fi
mark_done 02
log "stage 02 done"
