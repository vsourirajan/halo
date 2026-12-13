#!/bin/bash
# Two-node MixRL environmental GRPO run of a recipe (default: the Gemma-4 26B-A4B mixture recipe). The same command
# runs on both nodes: NODE_RANK=1 serves one single-GPU vLLM rollout server per rollout_server_configs entry, in the
# vLLM image or in the training image, where it first builds the vLLM image's stack in a venv under OUTPUT_DIR;
# NODE_RANK=0 waits for them, points the config's server URLs at SERVER_ADDR and trains on all eight GPUs,
# in the training image. Stop the servers once the trainer exits.
# Usage: NODE_RANK=<0|1> SERVER_ADDR=<node 1 address> bash competition/train_mixrl.sh [config] [--trainer_flag=value ...]
#   env: OUTPUT_DIR (./mixrl-out), CHAT_TEMPLATE (the checkpoint's own), NCCL_* (the socket recipe of
#        docker-compose.vllm.yml unless set)
set -euo pipefail
REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
CONFIG=$REPO_ROOT/examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-mixture-grpo.yaml
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then
  CONFIG=$(readlink -f "$1")
  shift
fi
NODE_RANK=${NODE_RANK:?set NODE_RANK to 1 on the server node and 0 on the training node}
SERVER_ADDR=${SERVER_ADDR:?set SERVER_ADDR to the server node address the training node reaches}
mkdir -p "${OUTPUT_DIR:-mixrl-out}/logs"
OUT=$(readlink -f "${OUTPUT_DIR:-mixrl-out}")
MODEL=$(sed -n 's/^model_name_or_path: *//p' "$CONFIG" | tr -d '"')
read -r -a PORTS <<< "$(grep -oE 'url: *"?http://[^:/"]+:[0-9]+' "$CONFIG" | grep -oE '[0-9]+$' | tr '\n' ' ')"
[ -n "$MODEL" ] && [ ${#PORTS[@]} -gt 0 ] || { echo "$CONFIG names no model_name_or_path or no rollout server url"; exit 1; }
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1} NCCL_NET=${NCCL_NET:-Socket} NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-NVL}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-^docker,lo,veth}

serve() {
  local gpus pids=() template=()
  gpus=$(nvidia-smi -L | wc -l)
  [ "${#PORTS[@]}" -le "$gpus" ] || { echo "${#PORTS[@]} rollout servers need as many GPUs; this node has $gpus"; exit 1; }
  [ -z "${CHAT_TEMPLATE:-}" ] || template=(--chat-template "$CHAT_TEMPLATE")
  # The toolkit image's PYTHONPATH layers (docker-compose.vllm.yml), so a stock vLLM 0.32.0 image serves as it does.
  local compat=$OUT/nccl_compat/halo/weight_sync/transport
  mkdir -p "$compat"
  touch "$OUT/nccl_compat/halo/__init__.py" "$OUT/nccl_compat/halo/weight_sync/__init__.py" "$compat/__init__.py"
  echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' > "$compat/nccl_library.py"
  local nccl_v vpy
  nccl_v=$(python3 "$REPO_ROOT/docker/nccl_pin.py" "$REPO_ROOT/uv.lock")
  # A node without vLLM (the training image) builds the toolkit vLLM image's stack in a venv, as Dockerfile.vllm does.
  if ! command -v vllm > /dev/null; then
    local venv=$OUT/vllm-venv
    if [ ! -x "$venv/bin/vllm" ]; then
      export UV_CACHE_DIR=$OUT/uv-cache
      uv venv --python 3.12 "$venv"
      uv pip install --python "$venv/bin/python" "vllm==0.32.0"
      uv pip install --python "$venv/bin/python" --no-deps "nvidia-nccl-cu13==$nccl_v"
      PYTHONPATH="$REPO_ROOT/docker" "$venv/bin/python" "$REPO_ROOT/docker/vllm/patches/patch_vllm_source.py"
    fi
    export PATH=$venv/bin:$PATH VLLM_NCCL_SO_PATH=$venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2
  fi
  read -r -a vpy <<< "$(sed -n '1s/^#! *//p' "$(command -v vllm)")"
  # The weight-sync group needs both ends on uv.lock's NCCL; a skew fails or hangs ncclCommInitRank.
  if [ "$("${vpy[@]}" -c 'from importlib.metadata import version; print(version("nvidia-nccl-cu13"))' 2> /dev/null)" != "$nccl_v" ]; then
    "${vpy[@]}" -m pip install --quiet --no-cache-dir --no-deps --upgrade --target "$OUT/nccl" "nvidia-nccl-cu13==$nccl_v"
    export VLLM_NCCL_SO_PATH=$OUT/nccl/nvidia/nccl/lib/libnccl.so.2
  fi
  export PYTHONPATH="$REPO_ROOT/docker/vllm/runtime_patches:$REPO_ROOT/docker/vllm/patches:$OUT/nccl_compat${PYTHONPATH:+:$PYTHONPATH}"
  export VLLM_SERVER_DEV_MODE=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_USE_V2_MODEL_RUNNER=1
  export HALO_VLLM_LAYERWISE_IN_PLACE=1
  unset CUDA_DEVICE_MAX_CONNECTIONS
  for i in "${!PORTS[@]}"; do
    # One compile cache per server: eight engines compiling into one directory race on its files.
    CUDA_VISIBLE_DEVICES=$i VLLM_CACHE_ROOT=$OUT/vllm-cache/$i TRITON_CACHE_DIR=$OUT/triton-cache/$i \
      vllm serve "$MODEL" --served-model-name "$MODEL" --host 0.0.0.0 --port "${PORTS[$i]}" \
      --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 65536 --dtype auto \
      --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids \
      --logprobs-mode processed_logprobs --max-logprobs 64 --enable-prefix-caching --enable-return-routed-experts \
      --reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4 \
      --limit-mm-per-prompt '{"image":0,"audio":0}' "${template[@]}" > "$OUT/logs/server$i.log" 2>&1 &
    pids+=($!)
  done
  trap 'kill "${pids[@]}" 2> /dev/null || true' EXIT
  echo "[train_mixrl] ${#PORTS[@]} servers of $MODEL starting on ports ${PORTS[*]}; logs in $OUT/logs"
  wait -n "${pids[@]}"
  echo "[train_mixrl] a rollout server exited; see $OUT/logs/server*.log"
  exit 1
}

train() {
  for port in "${PORTS[@]}"; do
    until curl -sf --noproxy '*' -m 5 "http://$SERVER_ADDR:$port/health" > /dev/null; do sleep 15; done
  done
  echo "[train_mixrl] ${#PORTS[@]} rollout servers ready at $SERVER_ADDR"
  sed -E "s#(url: *\"?http://)[^:/\"]+(:[0-9]+)#\1$SERVER_ADDR\2#" "$CONFIG" > "$OUT/config.yaml"
  echo "[train_mixrl] commit $(git -C "$REPO_ROOT" rev-parse HEAD 2> /dev/null || echo unknown)," \
    "config $CONFIG sha256 $(sha256sum "$CONFIG" | cut -c1-16), run config $OUT/config.yaml"
  export HALO_WEIGHT_SYNC_DELTA=1
  export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export DIST_NCCL_TIMEOUT_MINUTES=${DIST_NCCL_TIMEOUT_MINUTES:-120}
  export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
  cd "$REPO_ROOT"
  exec torchrun --standalone --nproc_per_node=8 scripts/training/grpo/environmental.py "$OUT/config.yaml" \
    --output_dir="$OUT/output" "$@"
}

case "$NODE_RANK" in
  0) train "$@" ;;
  1) serve ;;
  *) echo "NODE_RANK must be 0 (trainer) or 1 (servers), got $NODE_RANK"; exit 1 ;;
esac
