# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Best-use tracks: `nebius`, `modal`
- Team lead: `@vsourirajan`
- Branch of the public fork that holds the final code: `ft-gemma-main`

## What changed and why

We full-fine-tuned `google/gemma-4-26B-A4B-it` for 100 steps of two-node asynchronous CISPO GRPO with `examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-mixture-grpo.yaml`. The training mixture combines three environments: LitmusBench single-turn chemical reasoning, a five-family multi-turn drug-discovery workbench over real ChEMBL SMILES and RDKit descriptors, and Nemotron-3-Ultra general-reasoning anchors.

In Halo, we added per-row `MixtureEnvironment` routing, the closed-world `drug_discovery` environment, and IFEval, JSON-schema, and Litmus graders. We also added Gemma-4 vLLM Rollout Routing Replay, vLLM top-K score centering, `rollout_token_carry`, `carry_reasoning_scope`, `HALO_WEIGHT_SYNC_DELTA`, `merge_prefix_turn_rows`, `checkpoint_dense_rows`, and the full-suite evaluation runner `scripts/environments/inference/eval_fullsuite.py`. Together these keep multi-turn MoE RL stable inside single-node EP8 memory while improving general-reasoning anchors alongside chemistry.

- Checkpoint: https://huggingface.co/vsourirajan03/gemma-4-26B-A4B-it-halo-mixrl
- Dataset: https://huggingface.co/datasets/vsourirajan03/halo-mixrl-litmus-drug-discovery (`scripts/environments/preparation/build_mixrl_dataset.py`)

## Result

The 3-seed full-suite solve rate (`mean@3`) across 842 held-out test rows rises from 0.639 on `google/gemma-4-26B-A4B-it` to 0.754 (+0.116) after 100 RL steps with `seed: 43`. Evaluation reads `vsourirajan03/halo-mixrl-litmus-drug-discovery` on config `test` and split `test` over seeds 42, 43, and 44 on 4× H100. Sampling uses `temperature=1.0`, `top_p=0.95`, `top_k=64`, `max_thinking_tokens=7168`, `max_answer_tokens=2048`, `max_episode_tokens=32768`, `preserve_thinking=true`, and `rollout_token_carry=true`, served through `scripts/environments/inference/serve_vllm_eval.sh` with `DATA_PARALLEL=4`, `TP=1`, `SERVED_NAME=policy`, and `MAX_MODEL_LEN=65536`. The trained checkpoint's summary is saved at `competition/artifacts/summary_mean3.json`.

| Slice | Baseline (`mean@3`) | Trained (`mean@3`) |
|---|---:|---:|
| ALL (842 rows) | 0.639 | 0.754 |
| Litmus (482 rows) | 0.638 | 0.752 |
| Drug discovery (200 rows) | 0.673 | 0.802 |
| Anchors (160 rows) | 0.598 | 0.702 |

## How to reproduce

Serve `google/gemma-4-26B-A4B-it` for the baseline or `vsourirajan03/gemma-4-26B-A4B-it-halo-mixrl` for the trained policy in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`:

```bash
bash scripts/environments/inference/serve_vllm_eval.sh <model> 8000
```

Then run the 3-seed evaluation in the Halo image on 4× H100, which takes about 55 minutes. Pass `--base_model vsourirajan03/gemma-4-26B-A4B-it-halo-mixrl` when evaluating the trained checkpoint:

```bash
VLLM_SERVER_URL=http://localhost:8000/v1 PYTHONPATH=. python3 scripts/environments/inference/eval_fullsuite.py --dataset vsourirajan03/halo-mixrl-litmus-drug-discovery --dataset_config test --split test --model policy --base_model google/gemma-4-26B-A4B-it --seeds 42 43 44 --output_dir /tmp/mixrl-eval
```

Training runs on two 8× H100 nodes in the Halo training image. Both nodes need `HF_TOKEN` with access to gated `google/gemma-4-26B-A4B-it`, TCP reachability from trainer to server on ports 8000–8007 and NCCL ports, and about 70 GB free disk per node plus about 50 GB per saved checkpoint:

```bash
# Server node (builds vLLM 0.32.0 in a venv at start)
NODE_RANK=1 SERVER_ADDR=<server node address> bash competition/train_mixrl.sh
# Training node
NODE_RANK=0 SERVER_ADDR=<server node address> bash competition/train_mixrl.sh
```

## What it builds on

- Avalon M1: CEO/specialist agent-organization harness with plan mode, hiring, channels, reports, and shared archive.
- RLCR, [arXiv:2611.32539](https://arxiv.org/abs/2611.32539): collective reward and advantage, derived-latency deadline and horizon curriculum, and PLR task sampling on Avalon M1.
- An existing Halo port of RLCR using `environment_type: organization` and `task_sampling: plr`, replayed unchanged as this branch's first four commits.
- NVIDIA NeMo Gym: the `litmus_agent` grader ported as `halo/environments/tasks/litmus_grader.py`, and the `nvidia/Nemotron-RL-litmus-bench-v0.1` and `v0.2` datasets.
- NVIDIA Nemotron-3-Ultra RLVR rows for math, science MC, instruction following, and JSON schema anchors.
- DrugDiscoveryBench and SMDD-Bench: task-axis inspiration for the five closed-world drug-discovery workbench families.
- ChEMBL (`antoinebcx/smiles-molecules-chembl`) and RDKit: drug-like SMILES, 2D molecular descriptors, functional-group flags, and Bemis-Murcko scaffolds.
- CISPO from the MiniMax-M1 technical report: clipped importance-sampling policy optimization objective.
- Rollout Routing Replay: replaying rollout routed experts in the trainer, extended here to Gemma 4's sibling router on vLLM.
- Score centering, [arXiv:2609.20807](https://arxiv.org/abs/2609.20807) Appendix A: centering each token's score over top-K candidates served from vLLM.
- Beam technical report by Reflection AI: linear token cost on final-answer length beside an effort-scaled reasoning budget.
- DeepSeek-V3.2 technical report: Keep Sampling Mask replaying the rollout sampler's top-k and top-p truncation in the trainer.
- MaxRL, [arXiv:2602.02710](https://arxiv.org/abs/2602.02710): advantage `(r - mean) / mean` via Halo's `use_maxrl`.

## Limits

Training requires two 8-GPU nodes: one 8-GPU server node running 8 single-GPU vLLM replicas and one 8-GPU EP8 training node. The multi-turn drug-discovery tasks are closed-world in-process proxy benchmarks over real ChEMBL SMILES and RDKit descriptors with synthetic assay panels rather than wet-lab or external database execution.

## Acknowledgment

- Rules read and accepted by: @vsourirajan, 2026-12-05
