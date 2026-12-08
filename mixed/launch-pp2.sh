#!/usr/bin/env bash
# Qwen4-35B-A3B AutoRound INT4 + MTP, pipeline parallel: 2080 Ti = stage 0, 3090 = stage 1.
# usage: mixed/launch-pp2.sh MODEL_DIR [extra launcher args...]
#   MODEL_DIR   self-contained checkpoint dir with the MTP head (no symlinks pointing outside it)
#   GPUS        CUDA indexes, 2080 Ti FIRST (default "1,0")
#   PART        layers per stage "<2080Ti>,<3090>" (default 12,28; more on the 3090 = faster prefill, smaller KV pool)
#   PROFILE     default 4 requests x 256K sharing one KV pool (~540K tokens)
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=${1:?model dir}; shift
export VLLM_SM75_SPOOF=1
export VLLM_DOCKER_IMAGE=${MIXED_IMAGE:-vllm-3090-2080ti:latest}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_PP_LAYER_PARTITION=${PART:-12,28}
export SKIP_KV_CONCURRENCY_CHECK=1   # requests share the pool; vLLM queues/preempts when it is full
exec "$ROOT/launcher.sh" --model-dir "$MODEL" \
  --profile "${PROFILE:-3090-2080Ti/qwen4-35b-a3b-int4-mtp-fp8kv-pp2-4x256k.env}" \
  --gpu-devices "${GPUS:-1,0}" --tp-size 1 --pp-size 2 --port "${PORT:-8000}" \
  --start-timeout 1800 --set REASONING_PARSER=qwen4 --set ENABLE_AUTO_TOOL_CHOICE=1 --set TOOL_CALL_PARSER=qwen4 "$@"
