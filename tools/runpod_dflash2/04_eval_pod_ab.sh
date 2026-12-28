#!/usr/bin/env bash
# Stage 04: paired interleaved A/B/B/A on GPU 0, IncoAI DFlash2 (A) vs the held-out winner (B).
# Grid: target {lora = NVFP4 + LoRA v071, base = NVFP4 without LoRA}
#     x verify mode {m0 = adaptive cost model (EXTENSA_ALL_VRAM_ADAPTIVE_V=0),
#                    m2 = adaptive causal trim (=2),
#                    b8 = fixed B=8 (=2 with EXTENSA_ALL_VRAM_TRIM_TAU=1e-30: nothing is ever trimmed)}
#     x T in {0.0, 0.7} x the fixed 6-prompt chat suite, --spec-window 8, int4 KV.
# Mode 2 / fixed B=8 engage only when every routed expert is VRAM-resident (5090 32 GB / B200).
# Gate (non-zero exit): any run without speculation (no DFlash2 rounds), unequal A/B sample counts,
# B not faster than IncoAI on the LoRA target, or B more than BASE_TOL_PCT (2%) slower on base NVFP4.
# Cells are reused only when their digest (binary, both drafters, adapter, cell config) matches.
STAGE=04-eval
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PAIRS="${PAIRS:-1}"              # ABBA quads per cell
MAX_TOKENS="${MAX_TOKENS:-512}"
BASE_TOL_PCT="${BASE_TOL_PCT:-2}"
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
        read -r CANDIDATE IS_INIT < <("$PY" -c 'import json,sys; s=json.load(open(sys.argv[1]));
print(s["winner_checkpoint"] or "-", int(bool(s.get("winner_is_init"))))' "$TRAIN_DIR/val_summary.json") \
            || die "cannot read $TRAIN_DIR/val_summary.json"
        [[ "$IS_INIT" == "0" ]] || die "held-out winner is the IncoAI init itself: nothing to ship (exit before A/B)"
    fi
fi
[[ -n "$CANDIDATE" && "$CANDIDATE" != "-" ]] || die "val_summary.json has no winner checkpoint"
[[ -f "$CANDIDATE/model.safetensors" || "$DRY_RUN" == "1" ]] || die "candidate $CANDIDATE has no model.safetensors"
log "A = IncoAI ($INCOAI_DIR)  B = $CANDIDATE"
mkd "$EVAL_DIR/prompts"
export CUDA_VISIBLE_DEVICES=0

if [[ "$DRY_RUN" == "1" ]]; then
    cand_sha="dry-run"
    mapfile -t PIDS < <("$PY" -c 'import json,sys; [print(p["id"]) for p in json.load(open(sys.argv[1]))["prompts"]]' \
        "$REPO_ROOT/tools/suites/chat_6prompt.json")
else
    cand_sha=$(sha256_of "$CANDIDATE/model.safetensors")
    "$PY" - "$REPO_ROOT/tools/suites/chat_6prompt.json" "$EVAL_DIR/prompts" <<'EOF'
import json, sys
from pathlib import Path
suite, out = json.load(open(sys.argv[1])), Path(sys.argv[2])
for p in suite["prompts"]:
    (out / f"{p['id']}.txt").write_text(p["prompt"], encoding="utf-8")
EOF
    mapfile -t PIDS < <(cd "$EVAL_DIR/prompts" && ls -- *.txt | sed 's/\.txt$//')
fi
BIN_DIGEST=$(extensa_digest)

fails=0
for target in lora base; do
    targs="--spec-window 8"
    [[ "$target" == "lora" ]] && targs+=" --lora $LORA_DIR"
    for mode in m0 m2 b8; do
        case "$mode" in
            m0) envs=(EXTENSA_ALL_VRAM_ADAPTIVE_V=0) ;;
            m2) envs=(EXTENSA_ALL_VRAM_ADAPTIVE_V=2) ;;
            b8) envs=(EXTENSA_ALL_VRAM_ADAPTIVE_V=2 EXTENSA_ALL_VRAM_TRIM_TAU=1e-30) ;;
        esac
        env_args=()
        for e in "${envs[@]}"; do env_args+=(--env-a "$e" --env-b "$e"); done
        for temp in 0.0 0.7; do
            for pid in "${PIDS[@]}"; do
                cell="${target}_${mode}_t${temp}_${pid}"
                out="$EVAL_DIR/ab_${cell}.json"
                digest=$(sha256_str "bin=$BIN_DIGEST a=$INCOAI_SHA256 b=$cand_sha lora=$LORA_SHA256 cell=$cell \
pairs=$PAIRS max_tokens=$MAX_TOKENS ctx=$CTX kv=$KV_MODE envs=${envs[*]}")
                if [[ -s "$out" && -f "$out.digest" && "$(cat "$out.digest")" == "$digest" ]]; then
                    log "have $cell"; continue
                fi
                [[ "$DRY_RUN" == "1" ]] || rm -f "$out" "$out.digest"
                if ! run "$PY" "$REPO_ROOT/tools/bench_ab.py" --bin-a "$EXTENSA" --bin-b "$EXTENSA" \
                    --model "$MODEL_DIR" --dflash-a "$INCOAI_DIR" --dflash-b "$CANDIDATE" \
                    --extra-args "$targs" --kv-mode "$KV_MODE" --ctx "$CTX" \
                    --temp "$temp" --max-tokens "$MAX_TOKENS" --effort low --seed 42 "${env_args[@]}" \
                    --prompt-file "$EVAL_DIR/prompts/$pid.txt" --pairs "$PAIRS" --warmup --no-profile --allow-busy-gpu \
                    --cuda-lib-dir "${CUDA_HOME:-/usr/local/cuda}/lib64" \
                    --json-out "$out" >> "$(logf "04_ab_$cell.log")" 2>&1; then
                    # bench_ab exits 1 on a missed kill line too; only a missing JSON is a real failure.
                    [[ -s "$out" || "$DRY_RUN" == "1" ]] || { log "A/B run failed: $cell"; fails=$((fails + 1)); continue; }
                fi
                [[ "$DRY_RUN" == "1" ]] || printf '%s' "$digest" > "$out.digest"
            done
        done
    done
done
[[ "$fails" == "0" ]] || die "$fails A/B cells failed (see $LOG_DIR/04_ab_*.log)"
[[ "$DRY_RUN" == "1" ]] && { log "dry-run: skipping aggregation"; exit 0; }

"$PY" - "$EVAL_DIR" "$CANDIDATE" "$TRAIN_DIR/val_summary.json" "$BASE_TOL_PCT" <<'EOF' || die "eval gate failed: see $EVAL_DIR/eval_summary.json"
import glob, json, os, statistics as st, sys
eval_dir, cand, vs_path, base_tol = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
problems, cells = [], []
for f in sorted(glob.glob(os.path.join(eval_dir, "ab_*_*_t*_*.json"))):
    if not os.path.isfile(f + ".digest"):
        problems.append(f"{os.path.basename(f)}: no digest (stale cell)")
        continue
    d = json.load(open(f))
    key = os.path.basename(f)[3:-5]                 # lora_m0_t0.0_coding_1
    target, mode, temp = key.split("_")[:3]
    by = {"A": [], "B": []}
    for r in d["runs"]:
        if r["label"] in by:
            if r["exit_code"] != 0:
                problems.append(f"{key}: {r['label']} run exited {r['exit_code']}")
                continue
            if not r.get("spec_rounds") or r.get("al_tok_per_round") is None:
                problems.append(f"{key}: {r['label']} run shows no DFlash2 speculation (drafter inactive)")
                continue
            by[r["label"]].append(r)
    if not by["A"] or len(by["A"]) != len(by["B"]):
        problems.append(f"{key}: unequal paired samples A={len(by['A'])} B={len(by['B'])}")
        continue
    cell = {"cell": key, "target": target, "mode": mode, "temp": temp, "n": len(by["A"])}
    for k in ("decode_tok_s", "al_tok_per_round", "spec_accept_pct"):
        a = [r[k] for r in by["A"] if r.get(k) is not None]
        b = [r[k] for r in by["B"] if r.get(k) is not None]
        cell[k] = {"A": st.mean(a) if a else None, "B": st.mean(b) if b else None}
    cells.append(cell)

def gain(rs, k):
    rs = [c for c in rs if c[k]["A"] is not None and c[k]["B"] is not None]
    if not rs:
        return None
    return 100.0 * (sum(c[k]["B"] for c in rs) / sum(c[k]["A"] for c in rs) - 1.0)  # paired ratio of sums

groups = {}
for c in cells:
    groups.setdefault(f"{c['target']}_{c['mode']}_t{c['temp']}", []).append(c)
summary_groups = {g: {"cells": len(v), "decode_tok_s_gain_pct": gain(v, "decode_tok_s"),
                      "tok_per_round_gain_pct": gain(v, "al_tok_per_round")} for g, v in sorted(groups.items())}
per_target = {t: {"decode_tok_s_gain_pct": gain([c for c in cells if c["target"] == t], "decode_tok_s"),
                  "tok_per_round_gain_pct": gain([c for c in cells if c["target"] == t], "al_tok_per_round"),
                  "cells": sum(1 for c in cells if c["target"] == t)} for t in ("lora", "base")}
expected = 2 * 3 * 2
for t in ("lora", "base"):
    have = {g for g in groups if g.startswith(t + "_")}
    if len(have) != expected // 2:
        problems.append(f"{t}: {len(have)}/{expected // 2} (mode, T) groups evaluated")
lg, bg = per_target["lora"]["decode_tok_s_gain_pct"], per_target["base"]["decode_tok_s_gain_pct"]
if lg is None or lg <= 0.0:
    problems.append(f"LoRA target: candidate does not beat IncoAI (decode tok/s {lg})")
if bg is None or bg < -base_tol:
    problems.append(f"base NVFP4: candidate regresses decode tok/s by more than {base_tol}% ({bg})")
vs = json.load(open(vs_path)) if os.path.isfile(vs_path) else {}
summary = {"A": "incoai", "B": cand, "per_target": per_target, "groups": summary_groups, "cells": cells,
           "base_tolerance_pct": base_tol, "problems": problems, "pass": not problems,
           "heldout_winner": vs.get("winner"), "heldout_delta_vs_step0": vs.get("winner_delta_vs_step0")}
json.dump(summary, open(os.path.join(eval_dir, "eval_summary.json"), "w"), indent=2)
fmt = lambda x: "n/a" if x is None else f"{x:+.2f}%"
for g, v in summary_groups.items():
    print(f"[04] {g:16s} decode tok/s {fmt(v['decode_tok_s_gain_pct'])}  tok/round {fmt(v['tok_per_round_gain_pct'])}",
          file=sys.stderr)
for t, v in per_target.items():
    print(f"[04] {t.upper():5s} overall decode tok/s {fmt(v['decode_tok_s_gain_pct'])} over {v['cells']} cells",
          file=sys.stderr)
for p in problems:
    print(f"[04] GATE: {p}", file=sys.stderr)
print(f"[04] verdict: {'SHIP candidate' if not problems else 'KEEP IncoAI'}", file=sys.stderr)
sys.exit(0 if not problems else 1)
EOF
mark_done 04
log "stage 04 done: $EVAL_DIR/eval_summary.json"
