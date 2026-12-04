#!/usr/bin/env bash
# Wait for this H66 server: /health must answer; fail early if its log shows an error or exit. Usage: waitready.sh LABEL
log=server-$1.log
for i in $(seq 1 150); do
  if curl -sf http://127.0.0.1:18060/health >/dev/null 2>&1; then echo "ready after ~$((i*2))s"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; exit 0; fi
  if [ -f "$log" ] && command grep -q -i -E 'out of memory|Segmentation fault|exiting due to|cudaMalloc failed' "$log"; then echo "log shows a failure:"; command grep -i -E ' E |error|failed|abort|out of memory' "$log" | head -8; exit 1; fi
  sleep 2
done
echo "timeout"; exit 1
