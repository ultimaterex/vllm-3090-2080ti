#!/usr/bin/env bash
# Qwen4-35B-A3B AutoRound INT4 + DFlash2, tensor parallel across an RTX 2080 Ti and an RTX 3090.
# usage: mixed/launch-tp2.sh MODEL_DIR DFLASH2_DIR [extra launcher args...]
#   MODEL_DIR   self-contained checkpoint dir (no symlinks pointing outside it: only this dir is mounted)
#   GPUS        CUDA indexes, 2080 Ti FIRST (default "1,0"); the DFlash2 route checks rank 0 is sm75
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
MODEL=${1:?model dir}; DRAFT=${2:?DFlash2 dir}; shift 2
export VLLM_SM75_SPOOF=1
export VLLM_DOCKER_IMAGE=${MIXED_IMAGE:-vllm-3090-2080ti:latest}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec "$ROOT/launcher.sh" --model-dir "$MODEL" --speculative-model "$DRAFT" \
  --profile 3090-2080Ti/qwen4-35b-a3b-int4-dflash2-fp8kv-tp2-128k.env \
  --gpu-devices "${GPUS:-1,0}" --tp-size 2 --pp-size 1 --port "${PORT:-8000}" \
  --start-timeout 1800 --set REASONING_PARSER=qwen4 --set ENABLE_AUTO_TOOL_CHOICE=1 --set TOOL_CALL_PARSER=qwen4 "$@"
