#!/bin/bash
# vLLM server for scripts/environments/inference/eval_fullsuite.py: one OpenAI-compatible endpoint over DATA_PARALLEL
# tensor-parallel-1 replicas of MODEL (a hub id or a local checkpoint), with Halo's runtime patches
# (docker/vllm/runtime_patches) loaded so a multi-turn request can carry the previous turn's prompt and sampled ids.
# The chat template is the checkpoint's own unless CHAT_TEMPLATE names another file.
# Usage: serve_vllm_eval.sh <model> [port]
#   env: DATA_PARALLEL (4) SERVED_NAME (policy) MAX_MODEL_LEN (65536) GPU_MEMORY_UTILIZATION (0.90) CHAT_TEMPLATE
set -euo pipefail
MODEL=${1:?hub id or checkpoint directory}
PORT=${2:-8000}
REPO_ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$REPO_ROOT/docker/vllm/runtime_patches${PYTHONPATH:+:$PYTHONPATH}"
template=()
[ -z "${CHAT_TEMPLATE:-}" ] || template=(--chat-template "$CHAT_TEMPLATE")
exec vllm serve "$MODEL" --served-model-name "${SERVED_NAME:-policy}" --host 0.0.0.0 --port "$PORT" \
  --data-parallel-size "${DATA_PARALLEL:-4}" --tensor-parallel-size 1 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" --max-model-len "${MAX_MODEL_LEN:-65536}" \
  --dtype auto --moe-backend triton --return-tokens-as-token-ids --enable-prefix-caching \
  --reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4 \
  --limit-mm-per-prompt '{"image":0,"audio":0}' "${template[@]}"
