#!/usr/bin/env bash
# Stage 04: paired interleaved A/B/B/A on GPU 0: IncoAI DFlash2 (A) vs the held-out winner (B), both
# with NVFP4 target + LoRA v071 + int4 KV. Grid: verify-window mode 0 (cost model, the default) and
# mode 2 (causal trim) x T=0.0 and T=0.7 x a fixed prompt set. The runtime has no fixed-B=8 switch;
# fixed B=8 tok/round comes from the trainer's held-out simulation (val_summary.json, tok_per_round_b8).
# Mode 2 only engages when every routed expert is VRAM-resident (true on 5090 32 GB / B200).
# Writes $EVAL_DIR/eval_summary.json with per-cell and overall tok/round + decode tok/s deltas.
STAGE=04-eval
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PAIRS="${PAIRS:-1}"              # ABBA quads per cell
MAX_TOKENS="${MAX_TOKENS:-512}"
CANDIDATE="${CANDIDATE:-}"       # override the drafter under test (default: val_summary winner)
while [[ $# -gt 0 ]]; do
    parse_common_flag "$1" && { shift; continue; }
    case "$1" in
        --candidate) CANDIDATE="$2"; shift ;;
        --pairs) PAIRS="$2"; shift ;;
        *) die "unknown flag $1" ;;
    esac
    shift
done

if [[ -z "$CANDIDATE" ]]; then
    if [[ "$DRY_RUN" == "1" && ! -f "$TRAIN_DIR/val_summary.json" ]]; then
        CANDIDATE="$TRAIN_DIR/ckpt-ema"
    else
        CANDIDATE=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["winner_checkpoint"] or "")' \
            "$TRAIN_DIR/val_summary.json") || die "cannot read $TRAIN_DIR/val_summary.json"
    fi
fi
[[ -n "$CANDIDATE" ]] || die "val_summary.json has no winner checkpoint"
[[ -f "$CANDIDATE/model.safetensors" || "$DRY_RUN" == "1" ]] || die "candidate $CANDIDATE has no model.safetensors"
log "A = IncoAI ($INCOAI_DIR)  B = $CANDIDATE"
mkdir -p "$EVAL_DIR/prompts"
export CUDA_VISIBLE_DEVICES=0

# Prompt set: the repo's fixed 6-prompt chat suite (coding, tech QA, reasoning, creative).
"$PY" - "$REPO_ROOT/tools/suites/chat_6prompt.json" "$EVAL_DIR/prompts" <<'EOF'
import json, sys
from pathlib import Path
suite, out = json.load(open(sys.argv[1])), Path(sys.argv[2])
for p in suite["prompts"]:
    (out / f"{p['id']}.txt").write_text(p["prompt"], encoding="utf-8")
EOF

fails=0
for mode in 0 2; do
    for temp in 0.0 0.7; do
        for pf in "$EVAL_DIR"/prompts/*.txt; do
            pid=$(basename "$pf" .txt)
            out="$EVAL_DIR/ab_m${mode}_t${temp}_${pid}.json"
            [[ -s "$out" ]] && { log "have $out"; continue; }
            if ! run "$PY" "$REPO_ROOT/tools/bench_ab.py" --bin-a "$EXTENSA" --bin-b "$EXTENSA" \
                --model "$MODEL_DIR" --dflash-a "$INCOAI_DIR" --dflash-b "$CANDIDATE" \
                --extra-args "--lora $LORA_DIR" --kv-mode "$KV_MODE" --ctx "$CTX" \
                --temp "$temp" --max-tokens "$MAX_TOKENS" --effort low --seed 42 \
                --env-a "EXTENSA_ALL_VRAM_ADAPTIVE_V=$mode" --env-b "EXTENSA_ALL_VRAM_ADAPTIVE_V=$mode" \
                --prompt-file "$pf" --pairs "$PAIRS" --warmup --no-profile --allow-busy-gpu \
                --cuda-lib-dir "${CUDA_HOME:-/usr/local/cuda}/lib64" \
                --json-out "$out" > "$LOG_DIR/04_ab_m${mode}_t${temp}_${pid}.log" 2>&1; then
                # bench_ab exits 1 on a missed kill line too; only a missing JSON is a real failure.
                [[ -s "$out" || "$DRY_RUN" == "1" ]] || { log "A/B run failed: $pid mode=$mode T=$temp"; fails=$((fails + 1)); }
            fi
        done
    done
done
[[ "$fails" == "0" ]] || die "$fails A/B cells failed (see $LOG_DIR/04_ab_*.log)"
[[ "$DRY_RUN" == "1" ]] && { log "dry-run: skipping aggregation"; exit 0; }

"$PY" - "$EVAL_DIR" "$CANDIDATE" "$TRAIN_DIR/val_summary.json" <<'EOF'
import glob, json, os, statistics as st, sys
eval_dir, cand, vs_path = sys.argv[1:4]
cells, rows = {}, []
for f in sorted(glob.glob(os.path.join(eval_dir, "ab_m*_t*_*.json"))):
    d = json.load(open(f))
    key = os.path.basename(f)[3:-5]                 # m0_t0.0_coding_1
    mode, temp = key.split("_")[0], key.split("_")[1]
    by = {"A": [], "B": []}
    for r in d["runs"]:
        if r["label"] in by and r["exit_code"] == 0:
            by[r["label"]].append(r)
    def med(side, k):
        v = [r[k] for r in by[side] if r.get(k) is not None]
        return st.median(v) if v else None
    row = {"cell": key, "mode": mode, "temp": temp}
    for k in ("al_tok_per_round", "decode_tok_s", "spec_accept_pct"):
        a, b = med("A", k), med("B", k)
        row[k] = {"A": a, "B": b, "delta": (b - a) if a is not None and b is not None else None}
    rows.append(row)
    cells.setdefault(f"{mode}_{temp}", []).append(row)
def agg(rs, k):
    a = [r[k]["A"] for r in rs if r[k]["A"] is not None]
    b = [r[k]["B"] for r in rs if r[k]["B"] is not None]
    return {"A": st.mean(a) if a else None, "B": st.mean(b) if b else None,
            "gain_pct": (100.0 * (st.mean(b) / st.mean(a) - 1.0)) if a and b else None}
groups = {g: {k: agg(rs, k) for k in ("al_tok_per_round", "decode_tok_s")} for g, rs in sorted(cells.items())}
overall = {k: agg(rows, k) for k in ("al_tok_per_round", "decode_tok_s")}
wins = sum(1 for g in groups.values() if (g["decode_tok_s"]["gain_pct"] or 0) > 0)
vs = json.load(open(vs_path)) if os.path.isfile(vs_path) else {}
summary = {"A": "incoai", "B": cand, "groups": groups, "overall": overall, "cells": rows,
           "groups_won_by_B": f"{wins}/{len(groups)}",
           "heldout_tok_per_round_b8": {k: (vs.get("results", {}).get(k) or {}).get("tok_per_round_b8")
                                         for k in ("step0_init", vs.get("winner"))} if vs else None,
           "verdict": "ship B" if wins == len(groups) and (overall["decode_tok_s"]["gain_pct"] or 0) > 0
                      else ("mixed: inspect per-cell deltas" if wins else "keep IncoAI")}
json.dump(summary, open(os.path.join(eval_dir, "eval_summary.json"), "w"), indent=2)
def f(x, spec):
    return "n/a" if x is None else format(x, spec)
for g, v in groups.items():
    t, d = v["al_tok_per_round"], v["decode_tok_s"]
    print(f"[04] {g:10s} tok/round A={f(t['A'], '.3f')} B={f(t['B'], '.3f')} ({f(t['gain_pct'], '+.1f')}%)  "
          f"decode tok/s A={f(d['A'], '.1f')} B={f(d['B'], '.1f')} ({f(d['gain_pct'], '+.1f')}%)", file=sys.stderr)
print(f"[04] verdict: {summary['verdict']} (groups won {summary['groups_won_by_B']})", file=sys.stderr)
EOF
mark_done 04
log "stage 04 done: $EVAL_DIR/eval_summary.json"
