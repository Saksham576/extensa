#!/usr/bin/env python3
"""Build Qwen4 dump-hidden JSONL from licensed trajectories. See README.md."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lora_v05.schemas import SYSTEM_PROMPTS, get_tool_schemas, normalize_tool_call

LICENSES = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "ISC", "CC0-1.0", "0BSD"}


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: expected JSON object")
                yield row


def words(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def grams(tokens, size):
    for i in range(len(tokens) - size + 1):
        yield " ".join(tokens[i:i+size])


def identifiers(row):
    return {str(row[k]).strip().casefold() for k in ("instance_id", "task_id", "id")
            if row.get(k) is not None and str(row[k]).strip()}


class HeldOut:
    """Reject IDs, normalized embedded prompts and matching 13-word excerpts."""
    def __init__(self, swe, showdown):
        self.ids, self.excerpts = set(), set()
        self.short = defaultdict(set)
        for path, minimum in ((swe, 1), (showdown, 60)):
            prompts = set()
            for row in rows(path):
                prompt = row.get("problem_statement") or row.get("prompt") or row.get("question")
                tokens = words(prompt or "")
                if not tokens:
                    raise ValueError(f"{path}: missing held-out prompt")
                prompts.add(" ".join(tokens))
                self.ids.update(identifiers(row))
                if len(tokens) < 13:
                    self.short[len(tokens)].add(" ".join(tokens))
                else:
                    self.excerpts.update(grams(tokens, 13))
            if len(prompts) < minimum:
                raise ValueError(f"{path}: need at least {minimum} distinct held-out prompts")

    def matches(self, row, tokens):
        return (bool(identifiers(row) & self.ids)
                or not self.excerpts.isdisjoint(grams(tokens, 13))
                or any(not values.isdisjoint(grams(tokens, n)) for n, values in self.short.items()))


class Dedup:
    """Bottom-k MinHash candidates, then exact Jaccard on five-word shingles."""
    def __init__(self):
        self.seen = set()
        self.index = defaultdict(list)
        self.shingles = []

    def duplicate(self, digest, tokens):
        if digest in self.seen:
            return True
        self.seen.add(digest)
        # One permutation. At Jaccard >= 17/20, at most 3/20 of either
        # set can be absent from the other. The first shared hash must
        # therefore be in both prefixes, even for an unlucky permutation.
        features = {sha256(s.encode()).digest()[:16] for s in grams(tokens, 5)}
        if not features:
            return False
        sketch = sorted(features)[:1 + 3 * len(features) // 20]
        candidates = {i for key in sketch for i in self.index.get(key, ())}
        for i in candidates:
            other = self.shingles[i]
            if 20 * min(len(features), len(other)) < 17 * max(len(features), len(other)):
                continue
            overlap = len(features & other)
            if 20 * overlap >= 17 * (len(features) + len(other) - overlap):
                return True
        for key in sketch:
            self.index[key].append(len(self.shingles))
        self.shingles.append(features)
        return False


def load_encoder(model):
    # Import the two trusted local reference modules directly. AutoTokenizer's
    # dependency scanner otherwise requires the unrelated xgrammar backend.
    package = types.ModuleType("local_qwen4")
    package.__path__ = [str(model.resolve())]
    sys.modules[package.__name__] = package
    from local_qwen4.tokenization_qwen4 import Qwen4Tokenizer
    from local_qwen4.encoding_qwen4 import Qwen4ChatEncoder
    tokenizer = Qwen4Tokenizer.from_pretrained(str(model.resolve()), local_files_only=True)
    return Qwen4ChatEncoder(tokenizer)


def conversation(row, rollout):
    harness = row.get("harness", "plain").replace("-", "_")
    tools = get_tool_schemas(harness)
    messages = row.get("chosen" if rollout else "messages")
    if not messages and not rollout and row.get("prompt"):
        answer = row.get("patch") or row.get("review") or row.get("response")
        if answer:
            messages = [{"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": answer, "reasoning_content": row.get("think", "")}]
    if not messages or not any(m["role"] == "user" for m in messages):
        raise ValueError("expected user and assistant messages")
    if messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPTS[harness]})
    for msg in messages:
        if msg["role"] != "assistant":
            continue
        match = re.fullmatch(r"\s*<think>(.*?)</think>(.*)", msg.get("content") or "", re.S)
        if match and not msg.get("reasoning_content"):
            msg["reasoning_content"], msg["content"] = match.groups()
        for call in msg.get("tool_calls") or []:
            function = call["function"]
            args = function["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict) or not normalize_tool_call(harness, function["name"], args)["valid"]:
                raise ValueError(f"invalid {harness} tool call")
            function["arguments"] = args
    return harness, messages, tools


def text_values(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from text_values(v)
    elif isinstance(value, list):
        for v in value:
            yield from text_values(v)
    elif isinstance(value, str):
        yield value


def winners(path):
    """Accept DPO chosen turns or the highest-reward verified pass per raw task."""
    best = {}
    for row in rows(path):
        if "chosen" in row:
            yield row
        elif (row.get("verified") and row.get("v_exec") == 1 and not row.get("bad_schema")
              and not row.get("pi_leak") and not row.get("loop_detected")):
            key = row["task_id"]
            if key not in best or row["reward"] > best[key]["reward"]:
                best[key] = row
    for row in best.values():
        row["chosen"] = row["messages"]
        yield row


def mixed_sources(args):
    streams = [(rows(path), False) for path in args.input]
    if args.include_v05_rollouts:
        streams.append((winners(args.include_v05_rollouts), True))
    for batch in itertools.zip_longest(*(stream for stream, _ in streams)):
        for row, (_, rollout) in zip(batch, streams):
            if row is not None:
                yield row, rollout


def build(args, encoder):
    held = HeldOut(args.swe_bench, args.showdown)
    dedup = Dedup()
    stats = Counter(tokens=0, sequences=0)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8", delete=False) as out:
        temp = Path(out.name)
        try:
            for row, rollout in mixed_sources(args):
                license_id = row.get("license") or (args.v05_license if rollout else None)
                if license_id not in LICENSES or not row.get("source"):
                    stats["unlicensed"] += 1
                    continue
                harness, messages, tools = conversation(row, rollout)
                tokens = words(" ".join(text_values(messages)))
                if held.matches(row, tokens):
                    stats["held_out"] += 1
                    continue
                ids, labels = encoder.render_tokens_and_labels(
                    messages, tools=tools, preserve_thinking=True, add_generation_prompt=False,
                    reasoning_effort=row.get("effort"))
                if len(ids) != len(labels) or any(t < 0 or t >= 248320 for t in ids):
                    raise ValueError("invalid Qwen4 token stream")
                if len(ids) > min(args.max_seq_len, args.tokens - stats["tokens"]):
                    stats["over_limit"] += 1
                    continue
                # Hidden state at position i predicts token i+1.
                mask = [int(label >= 0) for label in labels[1:]] + [0]
                if sum(mask) < 2:
                    stats["no_targets"] += 1
                    continue
                digest = sha256(canonical(ids).encode()).hexdigest()
                content = [m for m in messages if m["role"] != "system"]
                # Keep operators and punctuation distinct in code and diffs.
                pieces = re.findall(r"\w+|[^\w\s]", " ".join(text_values(content)))
                if dedup.duplicate(digest, pieces):
                    stats["duplicates"] += 1
                    continue
                record = dict(id=stats["sequences"], input_ids=ids, scored_mask=mask,
                              source=row["source"], license=license_id, harness=harness, sha256=digest)
                out.write(canonical(record) + "\n")
                stats["tokens"] += len(ids)
                stats["sequences"] += 1
                stats[harness] += 1
                if rollout:
                    stats["v05"] += 1
                if stats["tokens"] == args.tokens:
                    break
            if args.include_v05_rollouts and not stats["v05"] and stats["tokens"] < args.tokens:
                raise ValueError(f"no eligible v05 winners, check licenses and filters: {stats}")
            if not stats["sequences"]:
                raise ValueError(f"no usable sequences: {stats}")
            out.close()
            temp.replace(args.output)
        finally:
            temp.unlink(missing_ok=True)
    stats["remaining"] = args.tokens - stats["tokens"]
    return stats


def self_test(model):
    class FixtureEncoder:
        def render_tokens_and_labels(self, messages, **kwargs):
            ids = list(canonical([messages, kwargs]).encode())
            return ids, [-100] * 2 + ids[2:]

    encoder = load_encoder(model) if model else FixtureEncoder()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def write(name, data):
            path = root / name
            path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")
            return path

        source = dict(license="MIT", source="fixture")
        data = []
        patch = "*** Begin Patch\n*** Add File: sample.py\n+pass\n*** End Patch"
        for harness, tool, args in [("pi", "read", {"path": "core.py"}),
                                    ("claude-code", "Bash", {"command": "make test"}),
                                    ("codex", "apply_patch", {"patch": patch})]:
            call = dict(type="function", id="a", function=dict(name=tool, arguments=json.dumps(args)))
            data.append(dict(**source, harness=harness, messages=[
                dict(role="user", content=f"Review the {harness} integration"),
                dict(role="assistant", content="<think>Check output</think>", tool_calls=[call]),
                dict(role="tool", tool_call_id="a", content="ok"),
                dict(role="assistant", content=f"Checked {tool}.")]))
        winner = data.pop()
        v05 = dict(source="local", harness="codex", chosen=winner["messages"],
                   rejected=[dict(role="assistant", content="rejected")])
        problem = "Repair this particular sorting bug where repeated elements disappear from the final output list"
        long = " ".join(f"identifier{i}" for i in range(100))
        data.extend([data[0], dict(**source, prompt="Review code", review=long),
                     dict(**source, prompt="Review code", review=long + " added"),
                     dict(**source, prompt="Prefix " + problem.upper(), patch=patch),
                     dict(**source, prompt="held out task 35", response="leak"),
                     dict(**source, task_id="swe-42", prompt="other", response="leak"),
                     dict(license="unknown", source="x", prompt="foo", response="bar")])
        raw = dict(winner, verified=True, task_id="example", v_exec=1)
        selected = list(winners(write("raw", [dict(raw, reward=1), dict(raw, reward=2),
                                              dict(raw, reward=3, v_exec=0)])))
        assert len(selected) == 1 and selected[0]["reward"] == 2
        args = argparse.Namespace(input=[write("input", data)], output=root / "output",
                                  swe_bench=write("swe", [dict(instance_id="swe-42", problem_statement=problem)]),
                                  showdown=write("show", [dict(prompt=f"held out task {i}") for i in range(60)]),
                                  include_v05_rollouts=write("v05", [v05]), v05_license="MIT",
                                  tokens=30000000, max_seq_len=16384)
        stats = build(args, encoder)
        assert stats["sequences"] == 4 and stats["v05"] == 1, stats
        assert stats["held_out"] == 3 and stats["duplicates"] == 2 and stats["unlicensed"] == 1, stats
        output = list(rows(args.output))
        assert stats["tokens"] == sum(len(r["input_ids"]) for r in output)
        for record in output:
            mask = record["scored_mask"]
            assert len(mask) == len(record["input_ids"]) and mask[-1] == 0 and 0 < sum(mask) < len(mask)
        if model:
            for record, row in zip(output, [data[0], winner, data[1]]):
                _, messages, tools = conversation(row, False)
                ref = encoder.tok.apply_chat_template(messages, tools=tools, tokenize=True,
                                                      add_generation_prompt=False, preserve_thinking=True)
                assert record["input_ids"] == ref
                assert ref[record["scored_mask"].index(1) + 1] == encoder.tok.special_tokens["<think>"]
        original = args.output.read_bytes()
        assert build(args, encoder) == stats and args.output.read_bytes() == original
        args.tokens = len(output[0]["input_ids"])
        assert build(args, encoder)["sequences"] == 1
        args.showdown.write_text("")
        try:
            build(args, encoder)
        except ValueError as exc:
            assert "60" in str(exc)
        else:
            raise AssertionError("incomplete Showdown manifest accepted")
    print("PASS", "Qwen4 template parity" if model else "fixture encoder (use --model-dir for parity)", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--model-dir", type=Path, help="trusted local Qwen4 reference tokenizer")
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--include-v05-rollouts", type=Path, metavar="WINNERS_JSONL")
    parser.add_argument("--v05-license", choices=sorted(LICENSES))
    parser.add_argument("--swe-bench", type=Path)
    parser.add_argument("--showdown", type=Path)
    parser.add_argument("--tokens", type=int, default=30_000_000)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        return self_test(args.model_dir)
    if not (args.model_dir and args.output and args.swe_bench and args.showdown
            and (args.input or args.include_v05_rollouts)):
        parser.error("provide a model, input, output and both held-out manifests")
    if min(args.tokens, args.max_seq_len) <= 0:
        parser.error("token limits must be positive")
    if args.output.resolve() in {p.resolve() for p in [*args.input, args.include_v05_rollouts,
                                                        args.swe_bench, args.showdown] if p}:
        parser.error("output overlaps an input")
    print(canonical(build(args, load_encoder(args.model_dir))))


if __name__ == "__main__":
    main()
