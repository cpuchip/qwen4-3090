#!/usr/bin/env bash
# llama-server for Qwen4-35B-A3B on 127.0.0.1:18060. Usage: serve.sh LABEL [llama-server args...]
# LLAMA_DIR: a llama.cpp build folder holding llama-server and its .so files (b12973 or later).
# MODEL: the GGUF to serve (default: the Q4_K_M under $MODELS). Logs go to server-LABEL.log in RUN_DIR.
set -euo pipefail
label=$1; shift
B=${LLAMA_DIR:?set LLAMA_DIR to your llama.cpp build folder}
M=${MODEL:-${MODELS:-./models}/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf}
mkdir -p "${RUN_DIR:-.}"; cd "${RUN_DIR:-.}"
echo "$(date -u +%FT%TZ) start $label: model=$M $*" | tee -a runs.log
exec env LD_LIBRARY_PATH=$B $B/llama-server -m $M --host 127.0.0.1 --port 18060 -np 1 --metrics "$@" > "server-$label.log" 2>&1
