#!/usr/bin/env bash
# Stage 02, per teacher (lora = NVFP4 + LoRA v071, base = NVFP4 without LoRA):
#   1. fail-fast Step-0 parity gate on 200K-500K real on-policy tokens of that teacher (int4 KV), with its own
#      receipt $DUMP_DIR/<teacher>/parity_report.json (lora: adapter SHA pinned; base: lora_sha256 must be null);
#   2. split rows across N GPUs by tokens and check disk against the exact shard size;
#   3. N dump-hidden runs, started in waves of LOAD_WAVE_SIZE (a wave must finish loading before the next one
#      starts: each process holds ~18 GiB private host RAM until its weights are on the GPU). Each part's .ok
#      holds a digest of its input rows + binary + adapter + config, so stale (e.g. pilot) dumps are never reused;
#   4. index every shard with the trainer's own reader, check provenance, write task_groups.json.
STAGE=02-dump
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PARITY_TOKENS="${PARITY_TOKENS:-250000}"
MIN_TOP1_PCT="${MIN_TOP1_PCT:-95}"
NOISE_FLOOR_MARGIN="${NOISE_FLOOR_MARGIN:-1.5}"
LOAD_TIMEOUT_S="${LOAD_TIMEOUT_S:-1800}"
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
[[ -x "$EXTENSA" || "$DRY_RUN" == "1" ]] || die "missing $EXTENSA (run stage 00)"
BIN_DIGEST=$(extensa_digest)
shopt -s nullglob

dump_teacher() {
    local teacher="$1"
    local gdir="$GEN_DIR/$teacher" tdir="$DUMP_DIR/$teacher"
    local parts="$tdir/parts" report="$tdir/parity_report.json"
    local gen_files=("$gdir"/onpolicy_*.jsonl)
    [[ ${#gen_files[@]} -gt 0 || "$DRY_RUN" == "1" ]] || die "$teacher: no $gdir/onpolicy_*.jsonl (run stage 01)"
    local lora_args=() expect_args=()
    if [[ "$teacher" == "lora" ]]; then
        lora_args=(--lora "$LORA_DIR")
        expect_args=(--expect-lora-sha256 "$LORA_SHA256")
    else
        expect_args=(--expect-no-lora)
    fi
    mkd "$parts"

    # ---------- 1. parity gate (fail fast, before hours of dumping) ----------
    if [[ "$SKIP_PARITY" == "1" ]]; then
        [[ -s "$report" ]] || die "$teacher: --skip-parity needs an existing $report"
        "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$report" \
            || die "$teacher: existing parity report is not a pass"
        log "$teacher: reusing passing parity report $report"
    else
        [[ "$DRY_RUN" == "1" ]] || rm -f "$report"   # never let a stale receipt pass the gate
        local parity_args=() f
        for f in "${gen_files[@]}"; do parity_args+=(--input-jsonl "$f"); done
        if ! run "$PY" "$REPO_ROOT/tools/verify_dump_hidden_parity.py" \
            --extensa "$EXTENSA" --model "$MODEL_DIR" "${lora_args[@]}" --kv-mode "$KV_MODE" \
            "${parity_args[@]}" --parity-tokens "$PARITY_TOKENS" \
            --max-seq-len "$MAX_SEQ_LEN" --ctx "$CTX" --gpus "$GPUS" \
            --min-top1-pct "$MIN_TOP1_PCT" --noise-floor-margin "$NOISE_FLOOR_MARGIN" \
            "${expect_args[@]}" --expect-kv-mode "$KV_MODE" \
            --work-dir "$tdir/parity" --json-out "$report" >> "$(logf "02_parity_$teacher.log")" 2>&1; then
            [[ "$DRY_RUN" == "1" ]] || { tail -40 "$LOG_DIR/02_parity_$teacher.log" >&2; \
                die "$teacher: PARITY GATE FAILED: see $report (do not train on these dumps)"; }
        fi
        if [[ "$DRY_RUN" != "1" ]]; then
            "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] else 1)' "$report" \
                || die "$teacher: PARITY GATE FAILED: see $report"
            log "$teacher: parity gate PASS ($report)"
        fi
    fi

    # ---------- 2. split by tokens across GPUs + exact disk estimate ----------
    if [[ "$DRY_RUN" == "1" ]]; then
        log "$teacher: (dry-run) would split ${#gen_files[@]} gen file(s) into $N parts under $parts"
    else
        "$PY" - "$parts" "$N" "$MAX_SEQ_LEN" "$teacher" "${gen_files[@]}" <<'EOF' || die "$teacher: part split failed"
import hashlib, json, sys
from pathlib import Path
parts_dir, n, max_len, teacher, files = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:]
H, T = 2048, 5                       # hidden size, tap layers
rows, seen, dup = [], set(), 0
for f in files:
    for line in open(f):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("teacher", "lora") != teacher:
            sys.exit(f"{f}: row {r['id']} teacher={r.get('teacher')!r} in the {teacher} generation dir")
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
        rows.append((L, nbytes, int(r.get("task_group_id", r["id"])), r["id"],
                     json.dumps({"id": r["id"], "input_ids": r["input_ids"], "scored_mask": r["scored_mask"],
                                 "tap_span_start": span}, separators=(",", ":"))))
rows.sort(key=lambda x: (-x[0], x[3]))  # LPT: longest first onto the least-loaded GPU (deterministic ties)
load = [0] * n
bins = [[] for _ in range(n)]
for row in rows:
    i = min(range(n), key=load.__getitem__)
    load[i] += row[0]
    bins[i].append(row)
for i, b in enumerate(bins):
    text = "".join(x[4] + "\n" for x in b)
    tmp = parts_dir / f"part_{i}.jsonl.tmp"
    tmp.write_text(text)
    tmp.rename(parts_dir / f"part_{i}.jsonl")
    groups = {str(x[3]): x[2] for x in b}
    (parts_dir / f"part_{i}.groups.json").write_text(json.dumps(
        {"format": "extensa_task_groups_v1", "teacher": teacher, "groups": groups}))
    (parts_dir / f"part_{i}.sha256").write_text(hashlib.sha256(text.encode()).hexdigest())
total_gb = sum(r[1] for r in rows) / 1e9
json.dump({"teacher": teacher, "rows": len(rows), "duplicates_dropped": dup, "tokens": sum(load),
           "per_gpu_tokens": load, "est_dump_gb": round(total_gb, 1)}, open(parts_dir / "split.json", "w"), indent=1)
print(f"[02] {teacher}: {len(rows)} rows ({dup} dup ids dropped), {sum(load)} tokens, est dump {total_gb:.1f} GB, "
      f"per-GPU tokens {min(load)}..{max(load)}", file=sys.stderr)
EOF
        local est_gb
        est_gb=$("$PY" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["est_dump_gb"]) + 1)' "$parts/split.json")
        require_free_gb "$DUMP_DIR" $(( est_gb + est_gb / 10 + ${DUMP_HEADROOM_GB:-20} )) "$teacher dump"
    fi

    # ---------- 3. N parallel dumps, loaded in waves, resumable per part (digest-bound .ok) ----------
    local i out digest extra pids=() wave=() lf
    local cfg="teacher=$teacher bin=$BIN_DIGEST model=$(basename "$MODEL_DIR") kv=$KV_MODE ctx=$CTX"
    cfg+=" max_seq_len=$MAX_SEQ_LEN layers=$TAP_LAYERS tap=fp8 fp8_tc=0"
    [[ "$teacher" == "lora" ]] && cfg+=" lora=$LORA_SHA256"
    for ((i = 0; i < N; i++)); do
        out="$tdir/gpu_$i"
        digest="dry-run"
        if [[ "$DRY_RUN" != "1" ]]; then
            digest=$(sha256_str "$cfg part=$(cat "$parts/part_$i.sha256")")
            if [[ -f "$out/.ok" && "$(cat "$out/.ok")" == "$digest" ]]; then
                log "$teacher: part $i already dumped for this exact input+config; skipping"
                continue
            fi
            [[ -e "$out" ]] && log "$teacher: part $i has no matching .ok (stale or partial); re-dumping"
            rm -rf "$out"
        fi
        extra=()
        [[ "$teacher" == "${TEACHERS[0]}" && "$i" == "0" ]] && extra=(--dump-lm-head "$DUMP_DIR/lm_head.bf16")
        lf=$(logf "02_dump_${teacher}_gpu$i.log")
        # Fresh log per attempt: wait_ready() greps this file for the readiness line, so a retried part
        # must never see a stale "dump-hidden: engine ready" appended by a failed previous attempt.
        [[ "$DRY_RUN" == "1" ]] || : > "$lf"
        (
            export CUDA_VISIBLE_DEVICES="$i"
            # Own cache root per process so concurrent dumps never share warm-profile files.
            export XDG_CACHE_HOME="$tdir/cache_gpu_$i"
            run "$EXTENSA" dump-hidden "$MODEL_DIR" --input "$parts/part_$i.jsonl" --output "$out" \
                "${lora_args[@]}" --kv-mode "$KV_MODE" --ctx "$CTX" --max-seq-len "$MAX_SEQ_LEN" \
                --layers "$TAP_LAYERS" --tap-dtype fp8 --fp8-tc 0 "${extra[@]}"
            if [[ "$DRY_RUN" != "1" ]]; then
                cp "$parts/part_$i.groups.json" "$out/task_groups.json"
                printf '%s' "$digest" > "$out/.ok"
            fi
        ) >> "$lf" 2>&1 &
        pids+=($!)
        wave+=("$!:$lf")
        if [[ ${#wave[@]} -ge "$LOAD_WAVE_SIZE" || "$i" == "$((N - 1))" ]]; then
            if [[ "$DRY_RUN" != "1" ]]; then
                log "$teacher: waiting for load wave (${#wave[@]} process(es)) before starting more"
                wait_ready "$teacher load wave" "$LOAD_TIMEOUT_S" "dump-hidden: engine ready" "${wave[@]}"
            fi
            wave=()
        fi
    done
    local fail=0 p
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    if [[ "$fail" != "0" ]]; then
        for ((i = 0; i < N; i++)); do
            [[ -f "$tdir/gpu_$i/.ok" ]] || { log "$teacher part $i FAILED:"; tail -5 "$LOG_DIR/02_dump_${teacher}_gpu$i.log" >&2; }
        done
        die "$teacher: dump-hidden failed on some GPUs; rerun with --skip-parity to redo only the failed parts"
    fi

    # ---------- 4. index every shard with the trainer's reader + provenance guard ----------
    if [[ "$DRY_RUN" != "1" ]]; then
        "$PY" - "$REPO_ROOT/tools" "$tdir" "$N" "$LORA_SHA256" "$KV_MODE" "$teacher" <<'EOF' || die "$teacher: dump validation failed"
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import train_dflash2_local as tdl
tdir, n, sha, kv, teacher = Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
dirs = [tdir / f"gpu_{i}" for i in range(n)]
prov = tdl.collect_shard_provenance(dirs, expect_lora_sha256=sha if teacher == "lora" else None,
                                    allow_no_lora=teacher == "base", expect_kv_mode=kv)
if prov["teachers"] != [teacher]:
    sys.exit(f"[02] {teacher} dumps report teachers {prov['teachers']}")
index = tdl.build_sequence_index(dirs, [19, 23, 27, 31, 35], None)
groups = tdl.load_task_groups(dirs, require=True)
missing = [e.seq_id for e in index.entries if e.seq_id not in groups]
if missing:
    sys.exit(f"[02] {len(missing)} sequences without a task group")
split = json.load(open(tdir / "parts" / "split.json"))
if len(index.entries) != split["rows"]:
    sys.exit(f"[02] indexed {len(index.entries)} sequences but split.json has {split['rows']}")
scored = sum(e.num_scored for e in index.entries)
print(f"[02] {teacher} dumps OK: {len(index.entries)} sequences, {scored} scored tokens, "
      f"lora {prov['lora_sha256']}, kv {kv}", file=sys.stderr)
EOF
    fi
}

for t in "${TEACHERS[@]}"; do
    log "===== teacher $t ====="
    dump_teacher "$t"
done
if [[ "$DRY_RUN" != "1" ]]; then
    lm="$DUMP_DIR/lm_head.bf16"
    [[ -f "$lm" && "$(stat -c %s "$lm")" == "$((248320 * 2048 * 2))" ]] || die "bad or missing $lm"
fi
mark_done 02
log "stage 02 done"
