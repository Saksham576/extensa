# RunPod DFlash2 retrain (NVFP4 target + Coding LoRA v071)

This pipeline retrains the `Qwen4-35B-A3B` DFlash2 drafter, warm-started from IncoAI. It trains on on-policy
traffic from the exact serving stack: NVFP4 target, LoRA v071 and int4 KV at 32K context. Every script
auto-detects the GPU count with `nvidia-smi -L | wc -l` (override with `NUM_GPUS`). Every script also
accepts `--dry-run`, which prints each command and changes nothing.

| Stage | Script | What it does | Fails fast on |
|---|---|---|---|
| 00 | `00_setup_pod.sh` | Installs apt/pip deps, builds for the pod's arch and runs `extensa-test --cpu-only`. Downloads the model, IncoAI and the LoRA in parallel with `hf_transfer` and SHA-verifies them. Builds `prompts.jsonl` concurrently. | CUDA < 12.8, any SHA mismatch, missing `encoding_qwen4.py`, build or test failure |
| 01 | `01_generate_onpolicy.py` (via `run_all.sh`) | Starts N `extensa serve` instances (port 18080+i): NVFP4 + LoRA v071 + IncoAI DFlash2, `--kv-mode int4 --ctx 32768 --spec-window 8`. Regenerates assistant turns 85% at T=0 and 15% at T=0.7, splicing them into the original prompts and tool results. Output is resumable sharded JSONL. | Template mismatch above 2% (exit 3), below 90% of target (exit 4) |
| 02 | `02_dump_hidden_parallel.sh` | Runs the Step-0 parity gate on 250K real tokens. Then checks the disk against an exact size estimate and runs N parallel `dump-hidden` jobs (`--lora --kv-mode int4 --ctx 32768 --max-seq-len 32768`). Finally indexes every shard with the trainer's reader. | Parity fail, not enough disk, a GPU dump failure, mixed LoRA or kv_mode provenance |
| 03 | `03_train_ddp.sh` | torchrun on N GPUs, warm-started from IncoAI. Runs step-0 held-out validation, BF16 to 82% of steps, then NVFP4 QAT. Exports `ckpt-final`, `ckpt-ema` and `val_summary.json`. | No parity receipt, wrong LoRA SHA or kv_mode, zero updates |
| 04 | `04_eval_pod_ab.sh` | Paired A/B/B/A on GPU 0: IncoAI vs the held-out winner, verify modes 0 and 2, at T=0.0 and T=0.7. Writes `eval_summary.json`. | A/B run crashes |

`run_all.sh` chains the stages with timestamps and stops on the first failure. To resume, pass
`--from-stage N`. Stage 01 resumes on its own: completed ids are skipped.

## Pod spec

- **GPUs:** 8× RTX 5090 (32 GB). 4× or 8× B200 also work; the build detects `sm_100a` or `sm_120a` itself.
- **Image:** a CUDA ≥ 12.8 **devel** image (it needs `nvcc`), e.g.
  `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`. If the bundled torch lacks the GPU's
  arch, stage 00 installs a cu128 wheel.
- **Volume:** ≥ **1 TB** at `/workspace`. Expect ~30 GB of weights, a few GB of on-policy JSONL and
  ~10.3 KB per tap row plus 4 KB per scored token for the dumps (~550 GB for 25M scored / 45M total tokens).
  Stage 02 prints the exact estimate and refuses to start if the space is not there. Container disk: 50 GB.
- **RAM:** ≥ 128 GB. The eight serve instances share the page cache of one 21 GB model.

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
bash tools/runpod_dflash2/run_all.sh --dry-run        # check paths and commands
tmux new -s dflash2 'bash tools/runpod_dflash2/run_all.sh 2>&1 | tee /workspace/dflash2/logs/run_all.log'
```

Useful knobs:

- `GEN_TIME_BUDGET_MIN=120 ALLOW_PARTIAL_GEN=1` caps on-policy generation by wall time.
- `TARGET_TOKENS=25000000` sets the assistant-token target.
- `PARITY_TOKENS=250000` sets the parity-gate size (200K–500K).
- `TRAIN_ARGS="--epochs 1.5"` passes extra flags to the trainer.
- `PAIRS=2` sets the number of A/B quads per cell.

Electra's corpus lives in `/srv/datasets/dflash_corpus_30m/`. Its `agentic_30m.jsonl` is pre-tokenized and
capped at 16K tokens, so it cannot be regenerated. This pipeline uses the message-format files in `inputs/`
(`of10k_coding`, `of10k_reasoning`, `swesmith_agentic`, plus the `swe-bench` and `showdown` held-out
manifests), which Electra's `prepare_inputs.py` produced.

## Gates and what they mean

- **Parity (stage 02).** On the same sequences, prefill taps and logits must not drift from B=8 decode by
  more than 1.5× the drift between B=8 and B=1 decode. This is checked per tap layer and in KLD. The
  B=1 floor set always includes the longest record, because decode drift grows with context. On top of
  that, the whole subset must stay at mean KLD ≤ 0.025 with top-1 agreement ≥ 95%. Each manifest must
  record the v071 SHA and int4.
- **Held-out (stage 03).** 2.5% of conversations are held out by a hash of the id. The trainer reports
  per-slot conditional greedy accuracy, draft-probability calibration (the input to the mode-0 verify
  window) and simulated tok/round at fixed B=8, mode 0 and mode 2. All of it runs under NVFP4 4/6 fake
  quantization of every linear, as the runtime packs them. The winner is the checkpoint with the best mean
  of the three tok/round figures. It may be `ckpt-pre-qat`, `ckpt-final` or `ckpt-ema`.
- **A/B (stage 04).** This is the real-runtime check. Ship only if B wins decode tok/s in every
  (mode, T) group.
