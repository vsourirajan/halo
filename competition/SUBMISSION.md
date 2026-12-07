# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

- **Avalon M1**: the CEO/specialist agent-organization harness (plan mode, hiring, channels, reports, shared archive) that RLCR trains.
- **RLCR**, reinforcement learning from collective rewards ([arXiv:2611.32539](https://arxiv.org/abs/2611.32539)), which builds on Avalon M1: one organization-level reward and advantage for every agent's turn, the derived-latency deadline, PLR task sampling.
- **An existing Halo port of RLCR** (`environment_type: organization`, `task_sampling: plr`), replayed unchanged as this submission's first four commits.
- **NVIDIA NeMo Gym.** The litmus_agent environment's grader, ported as `halo/environments/tasks/litmus_grader.py` (the `litmus` environment the organization plays), and the `nvidia/Nemotron-RL-litmus-bench-v0.1` dataset (train/test splits).
- **R3, Rollout Routing Replay** (*Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers*). Replays the rollout engine's routed experts in the trainer; extended here to Gemma 4's sibling router on vLLM.
- **Score centering**, [arXiv:2609.20807](https://arxiv.org/abs/2609.20807), Appendix A. Centers each token's score over the sampler's top-K candidates; the candidates are served from vLLM here.
- **Beam technical report** (Reflection AI). A linear token cost on final-answer length alongside an effort-scaled reasoning budget; the reasoning-length cost arm follows it for efficient reasoning.
- **DeepSeek-V3.2 technical report.** Keep Sampling Mask: replay the rollout sampler's top-k/top-p truncation in the trainer, which the sampler-cut replay implements.
- **MaxRL**, [arXiv:2602.02710](https://arxiv.org/abs/2602.02710). The advantage `(r − mean) / mean`, which weighs hard prompts up; used through Halo's `use_maxrl` in a Litmus arm.
- **Sampler Replay**, [arXiv:2611.41862](https://arxiv.org/abs/2611.41862) ([chandar-lab/Sampler-Replay](https://github.com/chandar-lab/Sampler-Replay)). Replays the sampler's BF16 layer inputs (`layers`), final norm output (`final`, exact full-vocabulary score centering for an unquantized BF16 LM head), and logits via Straight-Through Estimator, plus Activation Trust Weighting (ATW) and clipped `k3` sampler KL regularization; integrated into Halo's async environmental GRPO trainer and vLLM runtime patches.

What this submission adds on top: `merge_prefix_turn_rows` (fold an agent's prefix-extending turns into one training row) and `checkpoint_dense_rows` (recompute each dense row's backbone forward in the backward), which bound an organization's training memory by its longest row instead of its turn count.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @vsourirajan, 2026-12-05
