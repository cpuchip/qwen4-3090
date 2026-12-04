#!/usr/bin/env bash
# H66: vLLM PR #71659 image, one container, --network none, uid 1000, the 3090 only. The server listens on 127.0.0.1:18060
# inside the container; clients run in the same container (docker exec), so nothing needs a network.
# Usage: vllm-serve.sh LABEL MODEL_DIR [vllm serve args...]
set -euo pipefail
label=$1; model=$2; shift 2
IMG=${VLLM_IMAGE:?set VLLM_IMAGE}
W=${RUN_DIR:-$PWD}
docker rm -f h66-vllm >/dev/null 2>&1 || true
echo "$(date -u +%FT%TZ) vllm start $label: model=$model $*" | tee -a "$W/runs.log"
docker run -d --name h66-vllm --gpus device=0 --network none --user 1000:1000 --shm-size 16g \
  -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
  ${VLLM_ENV:+-e "$VLLM_ENV"} -e VLLM_CACHE_ROOT=/tmp/vllm-cache -e TRITON_CACHE_DIR=/tmp/triton -e XDG_CACHE_HOME=/tmp/xdg \
  -v "$model":/model:ro -v "$W":/w -w /w \
  --entrypoint vllm "$IMG" serve /model --served-model-name qwen4 --host 127.0.0.1 --port 18060 "$@" >/dev/null
docker logs -f h66-vllm > "$W/server-$label.log" 2>&1 &
