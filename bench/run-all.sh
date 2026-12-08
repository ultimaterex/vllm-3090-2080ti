#!/usr/bin/env bash
# usage: MODEL=... [DRAFT=...] [TP=2 PP=1 | TP=1 PP=2 PART=12,28] [CONC=1 | QUALITY=1] bench/run-all.sh PROFILE...
# Profiles come from profiles/3090-2080Ti/. CONC runs conc.py (1/4/8 parallel), QUALITY runs quality.py
# (needs bench/ppl-text.txt: any ~50 KB plain text of your own), otherwise bench.py.
cd "$(dirname "$0")/.."
export VLLM_SM75_SPOOF=1 VLLM_DOCKER_IMAGE=${MIXED_IMAGE:-vllm-3090-2080ti:latest} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -n "${PART:-}" ] && export VLLM_PP_LAYER_PARTITION=$PART
[ "${PP:-1}" -gt 1 ] && export SKIP_KV_CONCURRENCY_CHECK=1
OUT=bench/results-$(date +%m%d-%H%M).jsonl
for prof in "$@"; do
  docker ps -q --filter ancestor=$VLLM_DOCKER_IMAGE | xargs -r docker stop -t 30 >/dev/null
  extra=(); [[ $prof == *dflash* ]] && extra=(--speculative-model ${DRAFT:?DFlash2 dir})
  timeout 1500 ./launcher.sh --model-dir ${MODEL:?model dir} "${extra[@]}" --profile 3090-2080Ti/$prof.env \
    --gpu-devices ${GPUS:-1,0} --tp-size ${TP:-2} --pp-size ${PP:-1} --port 8019 --start-timeout 1400 --set REASONING_PARSER=none > bench/boot-$prof.log 2>&1 &
  for i in $(seq 280); do curl -sf localhost:8019/v1/models >/dev/null && break; sleep 5; done
  if curl -sf localhost:8019/v1/models >/dev/null; then
    kv=$(docker logs $(docker ps -q --filter ancestor=$VLLM_DOCKER_IMAGE) 2>&1 | grep -o "GPU KV cache size: [0-9,]*" | tail -1)
    if [ -n "${CONC:-}" ]; then python3 bench/conc.py 8019 "$prof${TAGX:-}"; elif [ -n "${QUALITY:-}" ]; then python3 bench/quality.py http://127.0.0.1:8019 "$prof${TAGX:-}"; else python3 bench/bench.py 8019 "$prof${TAGX:-}"; fi | sed "s/}$/, \"kv\": \"${kv##*: }\"}/" | tee -a $OUT
  else
    echo "{\"tag\": \"$prof\", \"error\": \"boot failed\"}" | tee -a $OUT
  fi
  docker ps -q --filter ancestor=$VLLM_DOCKER_IMAGE | xargs -r docker stop -t 30 >/dev/null; wait; sleep 5
done
echo DONE $OUT
