# Agentic corpus for DFlash2

Build once on CPU for both B=8 and B=16. The output contains full conversations. The trainer chooses the block size. The builder never runs commands from a conversation.

## Inputs

Use UTF-8 JSONL, one object per line. Supply cleared, sanitized data with a stable `source` identifier and a per-record SPDX `license`. The allowlist is MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, 0BSD and CC0-1.0. Rows missing either field or outside the allowlist are counted and skipped. The builder trusts these declarations. Verify rights to embedded code, preserve upstream notices separately and remove sensitive content before use.

```jsonl
{"source":"example-v1","license":"MIT","harness":"pi","messages":[{"role":"user","content":"Inspect sum.py"},{"role":"assistant","content":"<think>Read the implementation.</think>","tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":{"path":"sum.py"}}}]},{"role":"tool","tool_call_id":"c1","content":"def add(a,b): return a-b"},{"role":"assistant","content":"Change a-b to a+b."}]}
{"source":"example-v1","license":"MIT","prompt":"Fix the sign","patch":"@@ -1 +1 @@\n-return a-b\n+return a+b"}
{"source":"example-v1","license":"MIT","prompt":"Review this diff for zero input","think":"Check the denominator.","review":"Guard division by zero before computing the ratio."}
```

- Use `pi`, `claude-code` (or `claude_code`), `codex` or `plain` (default). Use OpenAI-style text messages, `reasoning_content` or leading `<think>…</think>`, and JSON string or object arguments. The builder uses the repository's v05 schemas and tool validator. Short records accept `prompt` with `response`, `patch` or `review`.
- Pass the full SWE-bench eval export with `instance_id` and `problem_statement`, plus all 60 Showdown tasks with `task_id` and `prompt`. Both files are required. The builder rejects empty manifests and fewer than 60 distinct Showdown prompts. Verify split completeness before use. Filtering checks IDs, case-folded Unicode-normalized 13-word excerpts and shorter whole prompts across messages, tool arguments and results. Paraphrases can escape this filter.
- Optionally add `--include-v05-rollouts dpo_pairs.jsonl` for chosen conversations or supply `trajectories.jsonl` to select the highest-reward verified pass per task. Exclude evaluation tasks from these inputs too. For legacy rollouts without license metadata, pass `--v05-license` only after verifying a common license. Never assign a blanket license to mixed-provenance data.

## CPU build

Use a trusted local Qwen4 checkpoint. The script imports its reference Python tokenizer and chat encoder directly. Keep the model revision and input ordering fixed. The offline fixture test uses only the standard library. The second test checks token-for-token parity with the real template for all three harnesses.

```bash
builder=tools/dflash_corpus/build_agentic_corpus.py
model="${EXTENSA_MODEL_DIR:-$HOME/.local/share/extensa}/base"
python3 -B "$builder" --self-test
run_builder() {
  uv run --no-project --with transformers==4.57.6 --with tiktoken --with blobfile \
    python -B "$builder" --model-dir "$model" "$@"
}
run_builder --self-test
run_builder --input coding.jsonl --input reviews.jsonl --input tools.jsonl \
  --swe-bench swe-bench.jsonl --showdown showdown.jsonl \
  --tokens 30000000 --max-seq-len 16384 --output agentic.jsonl
```

Sources are interleaved round-robin in argument order. SHA-256 removes identical token streams. Bottom-k MinHash indexes sorted prefixes of five-token text shingles outside system messages. An exact Jaccard check removes candidates at or above 0.85. The prefix length covers the maximum number of unmatched shingles at that threshold. The index stays in RAM and grows with unique content.

The default 30M-token budget counts the full template, including tool definitions. Whole sequences that exceed the remaining budget or context are skipped. Check `tokens`, `remaining`, harness counts and rejection counts on stdout for shortfalls. A successful build atomically replaces the requested output. Each row has an integer `id`, `input_ids`, `scored_mask`, provenance, harness and token digest. Position i is scored if token i+1 is a trainable assistant token.

## Hidden-state export

On the target machine with GPU access and enough disk for hidden states, use the same v05 adapter as serving. Keep `--ctx` at least as large as the longest sequence.

```bash
extensa dump-hidden "$model" --lora "$(dirname "$model")/lora" \
  --input agentic.jsonl --ctx 16384 --layers 19,23,27,31,35 \
  --output hidden --dump-lm-head lm_head.bf16
```
