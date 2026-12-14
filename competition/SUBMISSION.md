# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category: `async-rl`
- Reference row: none (custom single-node async-RL benchmark; no Gemma-4 RL row exists in `rows.yaml`)
- Best-use tracks: none
- Team lead: `@vsourirajan`
- Branch of the public fork that holds the final code: `opt-gemma-async-rl`

## What changed and why

We optimized Gemma-4 26B-A4B asynchronous RL on 8× H100 while preserving bf16 training numerics. On the trainer side, we enabled multi-tensor fused Triton `AdamWBF16` launches on SM90 and SM120 (`halo/optimizers/adamw_bf16.py`) and added a bit-exact fused Triton rotary kernel for Gemma-4 text attention (`halo/kernels/rotary.py`, `halo/models/families/gemma4.py`). We also updated async GRPO prefetch to submit the next rollout round before waiting on the oldest one (`halo/trainers/grpo/environmental/async_rollouts.py`).

On weight sync, we coalesced `Shard(0)` dense all-gathers (`halo/trainers/grpo/rollout/weight_push.py`), overlapped vLLM chunk landing with the next gather and per-server background sends (`halo/weight_sync/`), and added in-place XOR delta weight sync (`halo/weight_sync/delta.py`, `HALO_WEIGHT_SYNC_DELTA=1`). On vLLM, zero-rebuild runtime patches under `docker/vllm/runtime_patches/` load fused 3D expert banks in one call, reload unquantized layers in place, and memoize tied-embedding scans. They also compute sampled token log-probs and ranks in a single split-vocabulary Triton pass.

## Result

Across a 6-point single-node 8× H100 paired A/B sweep in bf16 on `google/gemma-4-26B-A4B-it` at `seed: 42` and 1 repeat per side, geometric-mean throughput rises from 0.2834 to 0.5236 trained samples per second per GPU (1.85× speedup, zero slowdowns). Weight sync drops from 1.864–1.886 s to 0.662–0.673 s across all six points (2.81× faster sync).

| Point (gen tokens × rollouts/step) | Base (`2e91de0e`) samples/s/GPU | Final samples/s/GPU | Speedup | Weight sync (s), base → final |
|---|---:|---:|---:|---:|
| 1k × 32 | 0.4126 | 0.6713 | 1.63× | 1.875 → 0.666 |
| 1k × 64 | 0.6627 | 0.7488 | 1.13× | 1.873 → 0.665 |
| 2k × 32 | 0.2255 | 0.5445 | 2.41× | 1.886 → 0.664 |
| 2k × 64 | 0.3795 | 0.7301 | 1.92× | 1.879 → 0.667 |
| 4k × 32 | 0.1155 | 0.2689 | 2.33× | 1.871 → 0.662 |
| 4k × 64 | 0.1916 | 0.3836 | 2.00× | 1.864 → 0.673 |
| Geometric mean | 0.2834 | 0.5236 | 1.85× | 2.81× faster sync |

## How to reproduce

```bash
BENCH_ROOT=/tmp/opt-gemma-bench POINTS=1024x32 bash scripts/benchmarks/gemma4_async_rl/sweep.sh
```

- Hardware: 8× H100 (single node; GPUs 0–3 EP4 trainer, GPUs 4–7 vLLM 0.32.0)
- Runtime: about 25 minutes for `POINTS=1024x32` plus the ~50 GB model download. Omit `POINTS` to run all six points (`1024/2048/4096 × 32/64`). `sweep.sh` auto-detects `RUNNER=direct` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` and `RUNNER=docker` on a host. Output table is written to `$BENCH_ROOT/sweeps/<UTC>/summary.md`.

## What it builds on

Nothing beyond Halo (`base_commit` `2e91de0e3aab1387d608845ecc3ec119c7924775`).

## Limits

`HALO_WEIGHT_SYNC_DELTA=1` keeps one extra copy of local parameter shards per rank and applies to bf16 vLLM rollouts without LoRA. The vLLM runtime patches require `docker/vllm/runtime_patches` first on `PYTHONPATH`, as configured in `docker-compose.vllm.yml`. Opt-in `rollout_weight_precision: online` (per-channel FP8 experts) slightly perturbs served log-probs compared to bf16 and stays off by default.

## Acknowledgment

- Rules read and accepted by: @vsourirajan, 2026-12-05
