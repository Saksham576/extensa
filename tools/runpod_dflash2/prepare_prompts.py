#!/usr/bin/env python3
"""Build the on-policy prompt corpus for 01_generate_onpolicy.py (CPU only, no tokenizer needed).

Input: the message-format JSONL files that also fed Electra's 30M dump corpus
(/srv/datasets/dflash_corpus_30m/inputs/*.jsonl, built by its prepare_inputs.py), each tagged
with a mix bucket:

    --input coding=inputs/of10k_coding.jsonl
    --input agentic=inputs/swesmith_agentic.jsonl
    --input general=inputs/of10k_reasoning.jsonl
    --swe-bench inputs/swe-bench.jsonl --showdown inputs/showdown.jsonl

Why not agentic_30m.jsonl itself: it is pre-tokenized (input_ids + scored_mask only, so turns
cannot be regenerated reliably) and was built with --max-seq-len 16384, which dropped every
16K-32K conversation (build_30m.log: over_limit=5605).

Per row this keeps only licensed rows (same SPDX allowlist as tools/dflash_corpus), drops held-out
SWE-bench / Showdown tasks with the corpus builder's ID + 13-gram filter, removes near-duplicates
(MinHash + exact Jaccard >= 0.85), and attaches the harness system prompt and tool schemas
(tools/lora_v05/schemas.py) exactly as build_agentic_corpus.py does. Output rows:

    {"id": <48-bit stable int>, "kind": "coding|agentic|general", "source", "license", "harness",
     "messages": [...], "tools": [...], "n_assistant_turns": k, "approx_chars": c}

The id is a hash of (kind, source, first user message), so the held-out validation split in the
trainer (by sequence id) is a split by task, and re-running this script is deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dflash_corpus"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_agentic_corpus import LICENSES, Dedup, HeldOut, canonical, conversation, rows, text_values, words  # noqa: E402

KINDS = ("coding", "agentic", "general")


def stable_id(kind: str, source: str, messages: list[dict]) -> int:
    first_user = next((m.get("content") for m in messages if m.get("role") == "user"), "")
    key = canonical([kind, source, first_user])
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:6], "big")


def prepare(inputs: list[tuple[str, Path]], swe_bench: Path, showdown: Path, out: Path, seed: int) -> dict:
    held = HeldOut(swe_bench, showdown)
    dedup = Dedup()
    stats: Counter = Counter()
    kept: list[dict] = []
    ids: dict[int, str] = {}
    for kind, path in inputs:
        for row in rows(path):
            stats[f"{kind}_rows"] += 1
            license_id = row.get("license")
            if license_id not in LICENSES or not row.get("source"):
                stats["unlicensed"] += 1
                continue
            try:
                harness, messages, tools = conversation(row, False)
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                stats["invalid"] += 1
                continue
            if not any(m["role"] == "assistant" for m in messages):
                stats["no_assistant"] += 1
                continue
            if held.matches(row, words(" ".join(text_values(messages)))):
                stats["held_out"] += 1
                continue
            content = [m for m in messages if m["role"] != "system"]
            pieces = re.findall(r"\w+|[^\w\s]", " ".join(text_values(content)))
            digest = hashlib.sha256(canonical(content).encode()).hexdigest()
            if dedup.duplicate(digest, pieces):
                stats["duplicates"] += 1
                continue
            rid = stable_id(kind, row["source"], messages)
            if rid in ids:
                stats["id_collisions"] += 1
                continue
            ids[rid] = kind
            kept.append({
                "id": rid, "kind": kind, "source": row["source"], "license": license_id, "harness": harness,
                "messages": messages, "tools": tools,
                "n_assistant_turns": sum(1 for m in messages if m["role"] == "assistant"),
                "approx_chars": sum(len(t) for t in text_values(messages)),
            })
            stats[kind] += 1
    random.Random(seed).shuffle(kept)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=out.parent, encoding="utf-8", delete=False) as fh:
        tmp = Path(fh.name)
        for rec in kept:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(out)
    stats["kept"] = len(kept)
    return dict(stats)


def parse_input(spec: str) -> tuple[str, Path]:
    kind, sep, path = spec.partition("=")
    if not sep or kind not in KINDS:
        raise argparse.ArgumentTypeError(f"--input must be KIND=PATH with KIND in {KINDS}, got {spec!r}")
    p = Path(path)
    if not p.is_file():
        raise argparse.ArgumentTypeError(f"--input file not found: {p}")
    return kind, p


def self_test() -> int:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        def write(name, data):
            p = root / name
            p.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
            return p

        problem = "Repair this particular sorting bug where repeated elements disappear from the final output list"
        coding = [
            {"source": "s", "license": "MIT", "messages": [{"role": "user", "content": f"Write function number {i} please"},
                                                           {"role": "assistant", "content": "ok"}]}
            for i in range(5)
        ]
        coding.append(dict(coding[0]))  # exact duplicate
        coding.append({"source": "s", "license": "GPL-3.0", "messages": coding[1]["messages"]})  # unlicensed
        coding.append({"source": "s", "license": "MIT", "messages": [{"role": "user", "content": "Prefix " + problem},
                                                                     {"role": "assistant", "content": "leak"}]})
        call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.py"}}}
        agentic = [{"source": "swe", "license": "MIT", "harness": "pi", "messages": [
            {"role": "user", "content": "Fix the bug in a.py"},
            {"role": "assistant", "content": "", "reasoning_content": "look", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "def f(): pass"},
            {"role": "assistant", "content": "Done."}]}]
        out = root / "prompts.jsonl"
        st = prepare([("coding", write("c.jsonl", coding)), ("agentic", write("a.jsonl", agentic))],
                     write("swe.jsonl", [{"instance_id": "x-1", "problem_statement": problem}]),
                     write("show.jsonl", [{"prompt": f"held out task {i}"} for i in range(60)]), out, 1)
        recs = [json.loads(x) for x in out.read_text().splitlines()]
        assert st["kept"] == 6 and st["duplicates"] == 1 and st["unlicensed"] == 1 and st["held_out"] == 1, st
        ag = [r for r in recs if r["kind"] == "agentic"][0]
        assert ag["messages"][0]["role"] == "system" and ag["tools"] and ag["n_assistant_turns"] == 2
        assert len({r["id"] for r in recs}) == 6 and all(r["id"] < 2**48 for r in recs)
        out2 = root / "prompts2.jsonl"
        prepare([("coding", write("c.jsonl", coding)), ("agentic", write("a.jsonl", agentic))],
                root / "swe.jsonl", root / "show.jsonl", out2, 1)
        assert out.read_bytes() == out2.read_bytes(), "prepare must be deterministic"
    print("PASS: prepare_prompts self-test (license, held-out, dedup, harness tools, stable ids, determinism)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=parse_input, action="append", default=[], help="KIND=PATH (repeatable)")
    ap.add_argument("--swe-bench", type=Path, help="Held-out SWE-bench manifest (instance_id, problem_statement)")
    ap.add_argument("--showdown", type=Path, help="Held-out Showdown manifest (task_id, prompt; >= 60 rows)")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not (args.input and args.swe_bench and args.showdown and args.output):
        ap.error("need --input KIND=PATH (>=1), --swe-bench, --showdown and --output")
    stats = prepare(args.input, args.swe_bench, args.showdown, args.output, args.seed)
    print(json.dumps(stats, sort_keys=True))
    return 0 if stats.get("kept") else 1


if __name__ == "__main__":
    sys.exit(main())
