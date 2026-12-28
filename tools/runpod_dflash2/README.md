# RunPod DFlash2 retrain (NVFP4 target + Coding LoRA v071, mixed with base NVFP4)

This pipeline retrains the `Qwen4-35B-A3B` DFlash2 drafter, warm-started from IncoAI. It trains on on-policy
traffic from the exact serving stack: NVFP4 target, int4 KV at 32K context and `--spec-window 8`.

By default 70% of scored tokens come from **NVFP4 + Coding LoRA v071** and 30% from **base NVFP4 without a
LoRA**. Set `LORA_FRAC=1` for LoRA only. Every script auto-detects the GPU count with `nvidia-smi -L | wc -l`
(override with `NUM_GPUS`). Every script accepts `--dry-run`, which prints each command and creates,
truncates or deletes nothing.

## Runs are namespaced

| | `--pilot` (`PILOT=1`) | default |
|---|---|---|
| `RUN_TAG` | `pilot5m` | `full25m` |
| Scored-token target | 5M (3.5M LoRA + 1.5M base) | 25M (17.5M + 7.5M) |
| `--max-anchors` | 128 | 256 |

Each run lives in `$WORK_ROOT/runs/$RUN_TAG/{gen,dump,train,eval,logs}/<teacher>/...`, so a pilot and a full
run can never read each other's artifacts. Weights, corpus inputs and `prompts.jsonl` are shared under
`$WORK_ROOT`. Stage 02 `.ok` markers and stage 04 A/B cells store a digest of their exact inputs, binary,
adapter and config, and are only reused when that digest matches.

## Stages

| Stage | Script | What it does | Fails fast on |
|---|---|---|---|
| 00 | `00_setup_pod.sh` | Installs deps, builds for the pod's arch and runs `extensa-test --cpu-only`. Downloads and SHA-verifies the model, IncoAI and the LoRA (also hashing `adapter_config.json` into dumps). Builds `prompts.jsonl` concurrently. | CUDA < 12.8, any SHA mismatch, build or test failure |
| 01 | `01_generate_onpolicy.py`, once per teacher (via `run_all.sh`) | Starts N `extensa serve` instances (lora: `--lora`; base: none) **in load waves of `LOAD_WAVE_SIZE=2`** (each wave gets its own startup timeout). Regenerates assistant turns 85% at T=0 and 15% at T=0.7. Coding/general turns are chained. **Agentic prompts are sampled as independent branches:** each branch keeps the authentic original prefix as unscored context, scores only its one regenerated turn, and never attaches an unrelated tool result. Rows get per-teacher ids (`<id>__lora`, `<id>__base`) and a shared `task_group_id`. | Template mismatch (exit 3). Total **or any kind** below 90% of target, for any reason (exit 4) unless `ALLOW_PARTIAL_GEN=1`; without it, a kind whose prompt pool runs dry below its minimum **fails fast** instead of reallocating its budget and failing at the end |
| 02 | `02_dump_hidden_parallel.sh` | Per teacher: parity gate with its own receipt. Then a token-balanced split, an exact disk check, N `dump-hidden` jobs started in load waves (each attempt logs to a **fresh** file, so a retry's readiness wait never matches a stale log line), and an index of every shard with the trainer's reader, plus `task_groups.json`. | Parity fail, not enough disk, a GPU dump failure, wrong or mixed provenance |
| 03 | `03_train_ddp.sh` | One synthetic **32K BF16 + QAT memory preflight** on GPU 0. Then torchrun on N GPUs with `--allow-mixed-lora-base`, one receipt per teacher, a group-disjoint split, `--loss-chunk 256` and `--max-anchors 128/256`. **Each sequence's loss is weighted so the realized gradient mix matches `LORA_FRAC` (70/30)** instead of drifting with per-teacher sequence counts/lengths; realized per-teacher token/sequence/weighted-loss shares are logged. Step counters advance only on real optimizer steps (skipped updates — no contributing sequences or non-finite grads — consume no step budget). Runs step-0 validation, BF16 to 82% of steps, then NVFP4 QAT. The IncoAI init competes for winner. | Preflight OOM, missing receipt, foreign adapter SHA, a rank exception (the whole job aborts, no hang) |
| 04 | `04_eval_pod_ab.sh` | Paired A/B/B/A on GPU 0, IncoAI vs the winner. Targets: **LoRA v071 and base NVFP4**. Modes: **m0, m2 and fixed B=8** (`EXTENSA_ALL_VRAM_ADAPTIVE_V=2 EXTENSA_ALL_VRAM_TRIM_TAU=1e-30`). Temperatures: T=0.0 and T=0.7. Prompts: the 6-prompt suite. Aggregation covers **only the exact 72-cell expected manifest** (`expected_cells.tsv`, rebuilt every run); each cell's digest — binary, both drafters, adapter, config **and prompt-file content hash** — must match, so stale cells never count. | Any run without DFlash2 speculation, unequal pairs, LoRA gain below `MIN_LORA_GAIN_PCT=1.0`%, a base regression over `BASE_TOL_PCT=2`%, a stale/missing/unexpected cell, or the init winning held-out |

`run_all.sh` chains the stages with timestamps and stops on the first failure. To resume, pass
`--from-stage N`. Stage 01 resumes on its own (finished prompts are skipped); stage 02 redoes only parts
without a matching `.ok`.

## Pod spec

- **GPUs:** 8× RTX 5090 (32 GB). 4× or 8× B200 also work; the build detects `sm_100a` or `sm_120a` itself.
- **Host RAM: ≥ 256 GB for 8× RTX 5090.** Each `extensa` process holds about 17.8 GiB of private host
  expert/embedding arenas until its weights are on the GPU. Eight concurrent loads are about 143 GiB on top of
  the shared page cache and OOM a 128 GB pod. Loads are staggered in waves of `LOAD_WAVE_SIZE=2`. Only lower
  that to 1 if RAM is tight; never raise it on 128 GB.
- **Image:** a CUDA ≥ 12.8 **devel** image with a modern userland: **GCC ≥ 13** (C++20
  `std::atomic<shared_ptr>`) and **liburing ≥ 2.5** (`io_uring_sqe_set_data64` & friends). Ubuntu 24.04-based
  images satisfy this. The older `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` image does
  **not** (GCC 11, liburing 2.1): on it, install `g++-13` (e.g. from `ppa:ubuntu-toolchain-r/test`), build
  liburing from source (`github.com/axboe/liburing`), and check that `/usr/local/cuda` points at the installed
  toolkit (the image's alternatives symlink can dangle).
- **seccomp / io_uring:** container runtimes may block the `io_uring_setup` syscall (Docker's default seccomp
  profile returns EPERM; the kernel itself may allow it). Extensa detects this at init, logs
  `io_uring blocked (seccomp); using pread fallback`, and serves every store read via pread() — MtPool workers
  included — so the pipeline still runs end to end. Prefill/PLE-heavy performance will not match an io_uring
  host, though; for representative numbers use a pod whose runtime allows io_uring (seccomp unconfined) if the
  provider offers it. `EXTENSA_IOURING_DISABLE=1` forces the pread path on any host for A/B comparison.
- **Volume:** ≥ **1 TB** at `/workspace`. Stage 02 prints the exact dump estimate and refuses to start without the
  space. Container disk: 50 GB.

## Launch

From the laptop (`POD` = `root@<ip>`, `-p <port>` from the RunPod "Connect" panel):

```bash
# 1. Code: until the branch is pushed (after the audit), copy the worktree.
rsync -az --exclude build --exclude .git -e "ssh -p <port>" \
  ~/orca/workspaces/extensa/drafter-v1-retrain/ $POD:/workspace/extensa/
# 2. Corpus inputs (308 MB) from Electra, read-only, relayed through the laptop:
rsync -az electra:/srv/datasets/dflash_corpus_30m/inputs/ /tmp/electra-inputs/
rsync -az -e "ssh -p <port>" /tmp/electra-inputs/ $POD:/workspace/dflash2/inputs/
# 3. LoRA v071 (45 MB). The HF repo is private, so upload it instead of setting HF_TOKEN:
rsync -az -e "ssh -p <port>" ~/.local/share/models/qwen4-35b-a3b-v071-lora/{adapter_config.json,adapter_model.safetensors} \
  $POD:/workspace/dflash2/models/qwen4-35b-a3b-extensa-lora-v071/
```

On the pod:

```bash
cd /workspace/extensa
bash tools/runpod_dflash2/run_all.sh --pilot --dry-run      # check paths and commands (writes nothing)
tmux new -s pilot 'bash tools/runpod_dflash2/run_all.sh --pilot'
# after reviewing runs/pilot5m/{train/val_summary.json,eval/eval_summary.json}:
tmux new -s full 'bash tools/runpod_dflash2/run_all.sh --from-stage 1'
```

Useful knobs:

- `GEN_TIME_BUDGET_MIN=120 ALLOW_PARTIAL_GEN=1` caps **total** generation wall time across both teachers
  (one shared absolute deadline, not 120 min each) and accepts a shortfall.
- `LORA_FRAC=0.7` sets the LoRA share of scored tokens **and** the trainer's target gradient mix
  (`--lora-target-frac`).
- `PARITY_TOKENS=250000` sets the parity-gate size.
- `TRAIN_ARGS="--epochs 1.5"` passes extra flags to the trainer.
- `MAX_ANCHORS` / `LOSS_CHUNK` set the memory knobs.
- `PAIRS=2` sets the number of A/B quads per cell.
- `MIN_FREE_GB=700` sets the stage-00 free-disk requirement; lower it on smaller pod disks (e.g. `400`
  for a 600 GB disk running the 5M pilot). Stage 02 still enforces its own exact per-teacher dump
  estimate, so this never risks a mid-dump disk exhaustion.
- `BASE_TOL_PCT=2` sets the allowed base regression; `MIN_LORA_GAIN_PCT=1.0` sets the required LoRA-target
  gain (a >0% noise-level edge does not ship).

Electra's corpus lives in `/srv/datasets/dflash_corpus_30m/`. Its `agentic_30m.jsonl` is pre-tokenized and
capped at 16K tokens, so it cannot be regenerated. This pipeline uses the message-format files in `inputs/`
(`of10k_coding`, `of10k_reasoning`, `swesmith_agentic`, plus the `swe-bench` and `showdown` held-out
manifests).

## Gates and what they mean

- **Parity (stage 02, per teacher).**
  - Paired check: on the B=1 floor sequences (which always include the longest record), prefill taps and
    logits must not drift from B=8 decode by more than 1.5× the B=8-vs-B=1 drift, per tap layer and in KLD.
  - Global check over **all** sequences: finite, non-zero taps, prefill/decode norm ratio within [0.8, 1.25],
    and mean tap cosine ≥ 0.85 per layer.
  - Absolute checks: mean KLD ≤ 0.025 and top-1 agreement ≥ 95%.
  - Provenance: every manifest, including both floor dumps, must name the teacher's adapter (v071 SHA, or
    null for base) and int4. Cropped-tap records (`tap_span_start` > 0) are included.
- **Held-out (stage 03).**
  - 2.5% of task groups are held out, and all teacher variants of a held-out prompt stay out of training.
  - The trainer reports per-slot greedy accuracy, calibration, and simulated tok/round at fixed B=8, mode 0
    and mode 2, all under NVFP4 4/6 fake quantization.
  - The winner is the best held-out score; the IncoAI init is a candidate and wins ties.
- **A/B (stage 04).** This is the real-runtime check, as in the stage table: ship only if B beats IncoAI on
  the LoRA target by at least `MIN_LORA_GAIN_PCT` (default +1.0%) and stays within `BASE_TOL_PCT` (2%) on
  base NVFP4, over exactly the expected 72 cells with matching recomputed digests and equal A/B sample counts.
