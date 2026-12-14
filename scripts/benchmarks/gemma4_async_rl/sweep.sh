#!/usr/bin/env bash
# Async GRPO on Gemma 4 26B-A4B at forced rollout lengths, base_commit against this checkout, on one 8x H100 node.
#
# Usage: BENCH_ROOT=<large dir> [POINTS="1024x32 ..."] [RUNNER=docker|direct] bash scripts/benchmarks/gemma4_async_rl/sweep.sh
#   POINTS     <generated tokens>x<rollouts per step>, default 1k, 2k and 4k tokens at 32 and 64 rollouts.
#   RUNNER     docker or direct; default auto-detects (direct inside a container or without docker, else docker).
#   BASE_TREE  a checkout of base_commit; default: exported from this clone's history.
#   MODEL_DIR  a local snapshot of the model at prepare.py's revision; default: downloaded under BENCH_ROOT.
#
# Per point and side: fresh vLLM 0.32.0 servers on GPUs 4-7 (pip-installed under BENCH_ROOT from base_commit's image
# files; this checkout's side adds its runtime patches), every rollout forced to the point's length, the trainer on
# GPUs 0-3 at micro-batch 1 for 10 steps (8 from 4k), scored by base_commit's rl_metrics.py. This checkout's side
# syncs by delta push with 4 GiB chunk and packed buffers. Results: $BENCH_ROOT/sweeps/<UTC time>/summary.md, and
# per point gen<tokens>-r<rollouts>/{base,head}.{log,metrics.txt,json} with each server's log.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HEAD_TREE=$(cd "$HERE/../../.." && pwd)
: "${BENCH_ROOT:?set BENCH_ROOT to a directory on a large disk}"
if [ -z "${RUNNER:-}" ]; then
  if [ -f /.dockerenv ] || ! command -v docker > /dev/null 2>&1; then RUNNER=direct; else RUNNER=docker; fi
fi
HALO_IMAGE=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
POINTS=${POINTS:-1024x32 1024x64 2048x32 2048x64 4096x32 4096x64}
BASE_COMMIT=$(sed -nE 's/^base_commit: "([0-9a-f]{40})".*/\1/p' "$HEAD_TREE/competition/submission.yaml")
BASE_TREE=${BASE_TREE:-$BENCH_ROOT/trees/base-${BASE_COMMIT:0:8}}
MODEL_DIR=${MODEL_DIR:-$BENCH_ROOT/model}
mkdir -p "$BENCH_ROOT"

if [ ! -f "$BASE_TREE/scripts/benchmarks/reference/rl_metrics.py" ]; then
  mkdir -p "$BASE_TREE"
  git -C "$HEAD_TREE" archive "$BASE_COMMIT" | tar -x -C "$BASE_TREE" ||
    { echo "base_commit $BASE_COMMIT is not in this clone: fetch it, or set BASE_TREE to its checkout" >&2; exit 1; }
fi

if [ "$RUNNER" = docker ]; then
  mkdir -p "$MODEL_DIR"
  exec docker run --rm --gpus all --ipc=host --network host --ulimit memlock=-1 --ulimit stack=67108864 \
    --shm-size=128g -e RUNNER=direct -e BENCH_ROOT -e POINTS -e BASE_TREE="$BASE_TREE" -e MODEL_DIR="$MODEL_DIR" \
    -e HF_TOKEN -e HF_ENDPOINT -e UV_INDEX_URL -e DATASET_SOURCE \
    -v "$HEAD_TREE:$HEAD_TREE" -v "$BENCH_ROOT:$BENCH_ROOT" -v "$BASE_TREE:$BASE_TREE" -v "$MODEL_DIR:$MODEL_DIR" \
    -w "$HEAD_TREE" --entrypoint "" "$HALO_IMAGE" bash "$HERE/sweep.sh"
fi

PROMPTS=$BENCH_ROOT/data/dapo_math_en.jsonl
V=$BENCH_ROOT/vllm-0.32.0
P=$BENCH_ROOT/vllm-halo
SWEEP=$BENCH_ROOT/sweeps/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$SWEEP" "$BENCH_ROOT/runs" "$BENCH_ROOT/tmp"
SERVER_PIDS=()
ARM_ENV=()

state() { echo "[sweep] $(date -u +%H:%M:%S) $*" | tee -a "$SWEEP/sweep.log"; }
gpus_busy() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 1000' | wc -l; }

# build_vllm: Halo's vllm-0.32.0 image (Dockerfile.vllm) as a venv, from base_commit's files, so both sides serve the
# same engine.
build_vllm() {
  [ -f "$P/verified" ] && return 0
  command -v uv > /dev/null || python3 -m pip install --quiet uv || return 1
  export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=$BENCH_ROOT/cache/uv
  local nccl site
  nccl=$(python3 "$BASE_TREE/docker/nccl_pin.py" "$BASE_TREE/uv.lock") || return 1
  [ -x "$V/bin/python" ] || uv venv --python 3.12 "$V" || return 1
  uv pip install --python "$V/bin/python" "vllm==0.32.0" pip || return 1
  uv pip install --python "$V/bin/python" --no-deps "nvidia-nccl-cu13==$nccl" || return 1
  site=$("$V/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  mkdir -p "$P/src" "$P/patches" "$P/nccl_compat/halo/weight_sync/transport"
  cp "$BASE_TREE/docker/engine_source_patch.py" "$BASE_TREE/docker/vllm/patches/patch_vllm_source.py" "$P/src/"
  (cd "$P/src" && "$V/bin/python" patch_vllm_source.py && "$V/bin/python" patch_vllm_source.py --verify) || return 1
  local patch
  for patch in vllm_topp_split_guard_patch vllm_layerwise_reload_patch vllm_weight_transfer_reinit_patch \
    vllm_reasoning_forced_end_patch vllm_thinking_budget_completion_patch vllm_image_identity_patch sitecustomize; do
    cp "$BASE_TREE/docker/vllm/patches/$patch.py" "$P/patches/" || return 1
  done
  touch "$P/nccl_compat/halo/__init__.py" "$P/nccl_compat/halo/weight_sync/__init__.py" \
    "$P/nccl_compat/halo/weight_sync/transport/__init__.py"
  echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' \
    > "$P/nccl_compat/halo/weight_sync/transport/nccl_library.py"
  cat > "$P/env.sh" <<EOF
export PATH=$V/bin:\$PATH
export PYTHONPATH=$P/patches:$P/nccl_compat
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export VLLM_SERVER_DEV_MODE=1
export VLLM_NCCL_SO_PATH=$site/nvidia/nccl/lib/libnccl.so.2
EOF
  (
    source "$P/env.sh"
    test -f "$VLLM_NCCL_SO_PATH" && python "$BASE_TREE/docker/nccl_pin.py" "$BASE_TREE/uv.lock" --verify &&
      CUDA_VISIBLE_DEVICES= python "$BASE_TREE/docker/vllm/verify_image.py" release 0.32.0
  ) || return 1
  touch "$P/verified"
}

# serve <gpus> <tp> <port> <log> <PYTHONPATH prefix> [vllm args...]: one server in its own process group.
serve() {
  local gpus=$1 tp=$2 port=$3 log=$4 prefix=$5
  shift 5
  (
    source "$P/env.sh"
    unset CUDA_DEVICE_MAX_CONNECTIONS
    # /server_info runs `$CONDA_EXE list`; an image that names a missing conda turns the trainer's image check into a 500.
    export CONDA_EXE=/usr/bin/true
    export PYTHONPATH=$prefix:$PYTHONPATH CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1
    export NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_P2P_LEVEL=NVL NCCL_SOCKET_IFNAME=^docker,veth NCCL_DEBUG=WARN
    export TRITON_CACHE_DIR=$BENCH_ROOT/cache/triton-vllm-$port VLLM_CACHE_ROOT=$BENCH_ROOT/cache/vllm-$port
    exec setsid vllm serve "$MODEL_DIR" --served-model-name "$MODEL_DIR" --port "$port" --tensor-parallel-size "$tp" \
      --gpu-memory-utilization 0.85 --dtype auto --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton \
      --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
      --limit-mm-per-prompt '{"image":0,"audio":0}' "$@"
  ) < /dev/null > "$log" 2>&1 &
  SERVER_PIDS+=($!)
}

# wait_healthy <port...>: each server healthy and answering /server_info, which the trainer's image check reads.
wait_healthy() {
  python3 - "$@" <<'EOF'
import sys, time, urllib.request
deadline = time.time() + 1500
for port in sys.argv[1:]:
    for route in ("health", "server_info?config_format=json"):
        while True:
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/{route}", timeout=30).status == 200:
                    break
            except Exception:
                pass
            if time.time() > deadline:
                raise SystemExit(f"server {port} never answered /{route}")
            time.sleep(5)
EOF
}

stop_servers() {
  local pid i
  for pid in "${SERVER_PIDS[@]}"; do kill -TERM -- "-$pid" 2> /dev/null; done
  for i in $(seq 1 60); do [ "$(gpus_busy)" -eq 0 ] && break; sleep 5; done
  for pid in "${SERVER_PIDS[@]}"; do kill -KILL -- "-$pid" 2> /dev/null; done
  wait 2> /dev/null
  SERVER_PIDS=()
}
trap stop_servers EXIT

# train <tree> <config> <output dir> <log> [overrides...]
train() {
  local tree=$1 cfg=$2 out=$3 log=$4
  shift 4
  (cd "$tree" && env CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH="$tree" VLLM_GROUP_HOST=127.0.0.1 NCCL_IB_DISABLE=1 \
    NCCL_NET=Socket NCCL_P2P_LEVEL=NVL NCCL_SOCKET_IFNAME=^docker,veth NCCL_DEBUG=WARN HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 DIST_NCCL_TIMEOUT_MINUTES=30 HF_HOME="$BENCH_ROOT/hf" HALO_DATA_ROOT="$BENCH_ROOT/halo-data" \
    TRITON_CACHE_DIR="$BENCH_ROOT/cache/triton-train" TORCHINDUCTOR_CACHE_DIR="$BENCH_ROOT/cache/inductor" \
    TMPDIR="$BENCH_ROOT/tmp" ${ARM_ENV[@]+"${ARM_ENV[@]}"} timeout 1800 torchrun --nproc_per_node=4 \
    --master_port=29512 scripts/training/grpo/environmental.py "$cfg" --output_dir="$out" "$@") > "$log" 2>&1
}

# run_arm <base|head> <generated tokens> <rollouts per step>
run_arm() {
  local arm=$1 len=$2 rollouts=$3 tree prefix steps=10 rc=99 spec gpus tp port
  local dir=$SWEEP/gen$len-r$rollouts ports=() servers=()
  [ "$len" -ge 4096 ] && steps=8
  mkdir -p "$dir"
  if [ "$arm" = base ]; then
    tree=$BASE_TREE
    prefix=$HERE/force_length
    servers=("4,5:2:8000" "6,7:2:8001")
    ARM_ENV=()
  else
    tree=$HEAD_TREE
    prefix=$HERE/force_length:$HEAD_TREE/docker/vllm/runtime_patches
    servers=("4,5,6,7:4:8000")
    ARM_ENV=(HALO_WEIGHT_SYNC_DELTA=1 HALO_WEIGHT_SYNC_CHUNK_MB=4096 HALO_WEIGHT_SYNC_PACKED_MB=4096)
  fi
  state "start gen$len-r$rollouts $arm"
  for spec in "${servers[@]}"; do
    IFS=: read -r gpus tp port <<< "$spec"
    serve "$gpus" "$tp" "$port" "$dir/$arm.server$port.log" "$prefix" --max-model-len $((len + 1536))
    ports+=("$port")
  done
  local out=$BENCH_ROOT/runs/${SWEEP##*/}-gen$len-r$rollouts-$arm
  if wait_healthy "${ports[@]}"; then
    train "$tree" "$SWEEP/$arm.yaml" "$out" "$dir/$arm.log" --max_steps="$steps" --rollout_max_tokens="$len" \
      --per_device_train_batch_size=1 --gradient_accumulation_steps=$((rollouts / 4))
    rc=$?
  fi
  python3 "$BASE_TREE/scripts/benchmarks/reference/rl_metrics.py" grpo-environmental "$out" --config "$SWEEP/$arm.yaml" \
    --gpus 8 --out "$dir/$arm.json" --log "$dir/$arm.log" --sync --tree "$tree" > "$dir/$arm.metrics.txt" 2>&1
  stop_servers
  state "done gen$len-r$rollouts $arm exit=$rc $(grep -o 'RESULT.*' "$dir/$arm.metrics.txt")"
}

[ "$(gpus_busy)" -eq 0 ] || { echo "a GPU is in use: the sweep needs an idle node" >&2; exit 1; }
python3 "$HERE/prepare.py" "$MODEL_DIR" "$PROMPTS" || exit 1
build_vllm > "$BENCH_ROOT/vllm-build.log" 2>&1 || { echo "vLLM build failed: $BENCH_ROOT/vllm-build.log" >&2; exit 1; }
for arm in base head; do
  sed -e "s|@MODEL@|$MODEL_DIR|" -e "s|@PROMPTS@|$PROMPTS|" "$HERE/configs/$arm.yaml" > "$SWEEP/$arm.yaml"
done
{
  echo "base_commit $BASE_COMMIT at $BASE_TREE"
  echo "head $(git -C "$HEAD_TREE" rev-parse HEAD 2> /dev/null || echo unknown) at $HEAD_TREE"
  nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c
} > "$SWEEP/meta.txt"
state "points: $POINTS"
for point in $POINTS; do
  for arm in base head; do run_arm "$arm" "${point%x*}" "${point#*x}"; done
done
python3 "$HERE/summarize.py" "$SWEEP" | tee "$SWEEP/summary.md"
