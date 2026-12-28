#!/usr/bin/env bash
# Stage 04: paired interleaved A/B/B/A on GPU 0, IncoAI DFlash2 (A) vs the held-out winner (B).
# Grid: target {lora = NVFP4 + LoRA v071, base = NVFP4 without LoRA}
#     x verify mode {m0 = adaptive cost model (EXTENSA_ALL_VRAM_ADAPTIVE_V=0),
#                    m2 = adaptive causal trim (=2),
#                    b8 = fixed B=8 (=2 with EXTENSA_ALL_VRAM_TRIM_TAU=1e-30: nothing is ever trimmed)}
#     x T in {0.0, 0.7} x the fixed 6-prompt chat suite, --spec-window 8, int4 KV.
# Mode 2 / fixed B=8 engage only when every routed expert is VRAM-resident (5090 32 GB / B200).
# Gate (non-zero exit): any run without speculation (no DFlash2 rounds), unequal A/B sample counts,
# LoRA-target gain below MIN_LORA_GAIN_PCT (default +1.0%, i.e. a real improvement, not >0% noise),
# or B more than BASE_TOL_PCT (2%) slower on base NVFP4. Aggregation covers ONLY the exact expected
# cell list (2 targets x 3 modes x 2 temps x 6 prompts = 72 cells) written to expected_cells.tsv, and
# each cell's digest — recomputed every run from the binary, both drafters, adapter, cell config AND
# the prompt file's content hash — must match, so a pre-existing digest file never blesses a stale cell.
# Cells are reused only when their digest matches.
STAGE=04-eval
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PAIRS="${PAIRS:-1}"              # ABBA quads per cell
MAX_TOKENS="${MAX_TOKENS:-512}"
BASE_TOL_PCT="${BASE_TOL_PCT:-2}"
MIN_LORA_GAIN_PCT="${MIN_LORA_GAIN_PCT:-1.0}"   # required LoRA-target decode tok/s gain (meaningful, not noise)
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
# The expected-cell manifest is rebuilt from scratch every run: the aggregation below trusts ONLY
# this list (and re-verifies each cell's digest against it), never a pre-existing .digest file alone.
[[ "$DRY_RUN" == "1" ]] || : > "$EVAL_DIR/expected_cells.tsv"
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
                # The prompt file's content hash is part of the digest: changed prompts invalidate the cell.
                prompt_sha="dry-run"
                [[ "$DRY_RUN" == "1" ]] || prompt_sha=$(sha256_of "$EVAL_DIR/prompts/$pid.txt")
                digest=$(sha256_str "bin=$BIN_DIGEST a=$INCOAI_SHA256 b=$cand_sha lora=$LORA_SHA256 cell=$cell \
pairs=$PAIRS max_tokens=$MAX_TOKENS ctx=$CTX kv=$KV_MODE envs=${envs[*]} prompt=$prompt_sha")
                [[ "$DRY_RUN" == "1" ]] || printf '%s\t%s\n' "$cell" "$digest" >> "$EVAL_DIR/expected_cells.tsv"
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

EXPECTED_CELLS=$(( 2 * 3 * 2 * ${#PIDS[@]} ))   # targets x modes x temps x prompts (72 for the 6-prompt suite)
"$PY" - "$EVAL_DIR" "$CANDIDATE" "$TRAIN_DIR/val_summary.json" "$BASE_TOL_PCT" "$MIN_LORA_GAIN_PCT" "$EXPECTED_CELLS" <<'EOF' || die "eval gate failed: see $EVAL_DIR/eval_summary.json"
import glob, json, os, statistics as st, sys
eval_dir, cand, vs_path = sys.argv[1], sys.argv[2], sys.argv[3]
base_tol, min_gain, expected_total = float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
problems, cells = [], []

# Aggregate ONLY the exact expected cell list. The manifest is rebuilt every run by the cell loop from
# the current binary / both drafters / adapter / cell config / prompt-file content hash, and each cell's
# on-disk .digest must equal the manifest's recomputed digest -- a pre-existing digest file alone never
# blesses a stale cell.
expected = {}
manifest = os.path.join(eval_dir, "expected_cells.tsv")
if not os.path.isfile(manifest):
    problems.append("expected_cells.tsv missing (the stage-04 cell loop did not run)")
else:
    with open(manifest) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line:
                cell, _, digest = line.partition("\t")
                expected[cell] = digest
if len(expected) != expected_total:
    problems.append(f"expected-cell manifest holds {len(expected)} cells, expected {expected_total} "
                    f"(2 targets x 3 modes x 2 temps x {expected_total // 12} prompts)")
for cell, digest in sorted(expected.items()):
    f = os.path.join(eval_dir, f"ab_{cell}.json")
    if not os.path.isfile(f):
        problems.append(f"{cell}: missing A/B result (expected cell was not run)")
        continue
    if not os.path.isfile(f + ".digest") or open(f + ".digest").read() != digest:
        problems.append(f"{cell}: digest mismatch (stale cell: binary, drafter, adapter, prompts or config changed)")
        continue
    d = json.load(open(f))
    target, mode, temp = cell.split("_")[:3]
    temp = temp[1:] if temp.startswith("t") else temp   # cell names carry a 't' prefix (t0.0 / t0.7)
    by = {"A": [], "B": []}
    for r in d["runs"]:
        if r["label"] in by:
            if r["exit_code"] != 0:
                problems.append(f"{cell}: {r['label']} run exited {r['exit_code']}")
                continue
            if not r.get("spec_rounds") or r.get("al_tok_per_round") is None:
                problems.append(f"{cell}: {r['label']} run shows no DFlash2 speculation (drafter inactive)")
                continue
            by[r["label"]].append(r)
    if not by["A"] or len(by["A"]) != len(by["B"]):
        problems.append(f"{cell}: unequal paired samples A={len(by['A'])} B={len(by['B'])}")
        continue
    rec = {"cell": cell, "target": target, "mode": mode, "temp": temp, "n": len(by["A"])}
    for k in ("decode_tok_s", "al_tok_per_round", "spec_accept_pct"):
        a = [r[k] for r in by["A"] if r.get(k) is not None]
        b = [r[k] for r in by["B"] if r.get(k) is not None]
        rec[k] = {"A": st.mean(a) if a else None, "B": st.mean(b) if b else None}
    cells.append(rec)

# Any A/B output outside the expected manifest is a stale cell from another config: fail, never aggregate it.
for f in sorted(glob.glob(os.path.join(eval_dir, "ab_*.json"))):
    key = os.path.basename(f)[3:-5]
    if key not in expected:
        problems.append(f"{key}: unexpected cell file outside the expected {expected_total}-cell manifest")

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
groups_per_target = 3 * 2  # modes x temps
for t in ("lora", "base"):
    have = {g for g in groups if g.startswith(t + "_")}
    if len(have) != groups_per_target:
        problems.append(f"{t}: {len(have)}/{groups_per_target} (mode, T) groups evaluated")
lg, bg = per_target["lora"]["decode_tok_s_gain_pct"], per_target["base"]["decode_tok_s_gain_pct"]
if lg is None or lg < min_gain:
    problems.append(f"LoRA target: candidate decode tok/s gain "
                    f"{'n/a' if lg is None else format(lg, '+.2f') + '%'} is below the required +{min_gain}% "
                    f"(MIN_LORA_GAIN_PCT; a >0% noise-level edge does not ship)")
if bg is None or bg < -base_tol:
    problems.append(f"base NVFP4: candidate regresses decode tok/s by more than {base_tol}% ({bg})")
vs = json.load(open(vs_path)) if os.path.isfile(vs_path) else {}
summary = {"A": "incoai", "B": cand, "per_target": per_target, "groups": summary_groups, "cells": cells,
           "base_tolerance_pct": base_tol, "min_lora_gain_pct": min_gain, "expected_cells": expected_total,
           "problems": problems, "pass": not problems,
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
