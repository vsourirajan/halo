#!/bin/bash
# Scores one model with one seed on the Litmus, drug-discovery and anchor test rows against a running vLLM server.
# Serve the model first, in the vLLM image, with:
#   bash scripts/environments/inference/serve_vllm_eval.sh <model> [port]
# Usage: VLLM_SERVER_URL=http://<host>:<port>/v1 bash competition/eval.sh <model> <seed> [dataset] [output_dir]
set -euo pipefail
MODEL=${1:?hub id or checkpoint directory the server serves}
SEED=${2:?seed}
DATASET=${3:-/data/eval_fullsuite_v36_official.jsonl}
OUT=${4:-eval-out}
: "${VLLM_SERVER_URL:?set VLLM_SERVER_URL to the vLLM endpoint ending in /v1}"
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
PYTHONPATH="$REPO_ROOT" python3 "$REPO_ROOT/scripts/environments/inference/eval_fullsuite.py" \
  --dataset "$DATASET" --model policy --base_url "$VLLM_SERVER_URL" --base_model "$MODEL" \
  --seeds "$SEED" --output_dir "$OUT"
