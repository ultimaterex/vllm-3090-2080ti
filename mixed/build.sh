#!/usr/bin/env bash
# Build the mixed RTX 3090 + RTX 2080 Ti image in two steps:
#   1. the upstream sm75 runtime (../build.sh), with sm75 extensions compiled for sm75 AND sm86
#   2. a thin layer (mixed/Dockerfile) that keeps both tensor-parallel ranks on identical code paths
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BASE=${BASE_IMAGE:-vllm-3090-2080ti:base}
IMAGE=${MIXED_IMAGE:-vllm-3090-2080ti:latest}
VLLM_DOCKER_IMAGE=$BASE MAX_JOBS=${MAX_JOBS:-4} "$ROOT/build.sh"
docker build --build-arg "BASE_IMAGE=$BASE" -t "$IMAGE" -f "$ROOT/mixed/Dockerfile" "$ROOT/mixed"
echo "Built $IMAGE. Start with mixed/launch-tp2.sh"
