#!/bin/bash
# Stop vLLM servers left running by KEEP_VLLM=1 (all of them, or only the given port).
#   bash scripts/cluster/stop_vllm.sh [port]
cd "$(dirname "$0")/../.."
shopt -s nullglob
found=0
for pid_file in logs/vllm-${1:-*}.pid; do
    found=1
    pid=$(cat "$pid_file")
    if kill -TERM -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null; then
        echo "stopped vLLM pid $pid ($pid_file)"
    else
        echo "vLLM pid $pid was not running ($pid_file)"
    fi
    rm -f "$pid_file" "${pid_file%.pid}.gpus"
done
[ "$found" -eq 1 ] || echo "no vLLM pid files in logs/"
