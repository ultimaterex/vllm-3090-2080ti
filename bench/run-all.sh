#!/usr/bin/env bash
# Boot each profile on 2080Ti+3090 TP2, run bench.py, stop. llama-swap must be stopped by the caller.
cd "$(dirname "$0")/.."
OUT=bench/results-$(date +%m%d-%H%M).jsonl
export VLLM_SM75_SPOOF=1 VLLM_DOCKER_IMAGE=${MIXED_IMAGE:-vllm-3090-2080ti:latest} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for prof in "$@"; do
  docker ps -q --filter ancestor=$VLLM_DOCKER_IMAGE | xargs -r docker stop -t 30 >/dev/null
  extra=(); [[ $prof == *dflash* ]] && extra=(--speculative-model ${DRAFT:?DFlash2 dir})
  timeout 1500 ./launcher.sh --model-dir ${MODEL:?model dir} "${extra[@]}" --profile 3090-2080Ti/$prof.env \
    --gpu-devices 1,0 --tp-size 2 --pp-size 1 --port 8019 --start-timeout 1400 --set REASONING_PARSER=none > bench/boot-$prof.log 2>&1 &
  for i in $(seq 280); do curl -sf localhost:8019/v1/models >/dev/null && break; sleep 5; done
  if curl -sf localhost:8019/v1/models >/dev/null; then
    kv=$(docker logs $(docker ps -q --filter ancestor=$VLLM_DOCKER_IMAGE) 2>&1 | grep -o "GPU KV cache size: [0-9,]*" | tail -1)
    python3 bench/bench.py 8019 "$prof" | sed "s/}$/, \"kv\": \"${kv##*: }\"}/" | tee -a $OUT
  else
    echo "{\"tag\": \"$prof\", \"error\": \"boot failed\"}" | tee -a $OUT
  fi
  docker ps -q --filter ancestor=$VLLM_DOCKER_IMAGE | xargs -r docker stop -t 30 >/dev/null; wait; sleep 5
done
echo DONE $OUT
