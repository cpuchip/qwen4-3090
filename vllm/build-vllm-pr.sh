#!/usr/bin/env bash
# H66: build vLLM PR #71659 (gau-nernst:qwen4-moe) at the fetched commit, vLLM's own docker/Dockerfile, target vllm-openai,
# sm86 + sm89 only (vllm's ask #19736: one image for the 3090 and the 4090s). No wheel-size check (two arches).
set -euo pipefail
S=${VLLM_SRC:?set VLLM_SRC to a vllm checkout of the PR head (git fetch --depth 1 https://github.com/vllm-project/vllm pull/71659/head)}
cd "$S"
SHA=$(git rev-parse HEAD)
TAG="qwen4-vllm:pr71659-${SHA:0:10}-sm86-89"
echo "$(date -u +%FT%TZ) building $TAG from $SHA"
rc=0
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile --target vllm-openai \
  --build-arg torch_cuda_arch_list='8.6 8.9' \
  --build-arg max_jobs=32 --build-arg nvcc_threads=2 \
  --build-arg RUN_WHEEL_CHECK=false \
  -t "$TAG" . > "${RUN_DIR:-$PWD}/build-vllm-pr.log" 2>&1 || rc=$?
echo "$(date -u +%FT%TZ) build rc=$rc tag=$TAG"
docker image inspect -f '{{.Id}} {{.Size}}' "$TAG"
