#!/bin/bash
# Run the pipeline on a GPU node, directly in the terminal (no scheduler needed).
#
#   bash scripts/run_job.sh asqa --limit 200            # start vLLM, run, stop vLLM
#
# Debugging loop - load the model once and reuse it for every following run:
#   KEEP_VLLM=1 bash scripts/run_job.sh asqa --limit 200   # prints the port it used
#   PORT=8000   bash scripts/run_job.sh eli5 --limit 200   # reuses that server, starts in seconds
#   bash scripts/stop_vllm.sh                              # when finished
#
# Run it inside the environment that has vllm / torch / transformers.
# GPUs are picked automatically (the ones with the most free memory), which
# matters on a shared node. Override with environment variables if needed:
#   VLLM_GPUS=4 NLI_GPU=5 GPU_UTIL=0.80 bash scripts/run_job.sh asqa
# Long runs: bash scripts/submit_pbs.sh asqa ...      vLLM log: logs/vllm-<port>.log

set -euo pipefail
DATASET=${1:?usage: run_job.sh <asqa|eli5|qampari> [atomic.run args]}
shift

MODEL=${MODEL:-/data/t_2014041/models/Qwen2.5-32B-Instruct}
SERVED_NAME=qwen2.5-32b-instruct
KEEP_VLLM=${KEEP_VLLM:-0}
if [ -z "${PORT:-}" ]; then   # first port from 8000 that nothing is listening on
    PORT=$(python -c '
import socket
for port in range(8000, 8100):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) != 0:
            print(port)
            break')
fi
VLLM_MIN_FREE_MIB=${VLLM_MIN_FREE_MIB:-90000}   # Qwen2.5-32B bf16: ~65 GB weights + KV cache
NLI_MIN_FREE_MIB=${NLI_MIN_FREE_MIB:-32000}     # T5-xxl bf16 (~23 GB) + DeBERTa + activations
HEADROOM_MIB=8000                                # left free on the vLLM GPU

cd "$(dirname "$0")/.."
mkdir -p logs
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # make CUDA indices match nvidia-smi

command -v vllm > /dev/null || { echo "ERROR: 'vllm' not on PATH - activate the environment first"; exit 1; }
# An explicitly given PORT that already serves our model is reused instead of started.
REUSE=0
if curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
    if curl -s --noproxy '*' "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$SERVED_NAME\""; then
        REUSE=1
    else
        echo "ERROR: port $PORT is in use by something that is not our vLLM. Set PORT=<free port>."; exit 1
    fi
fi

# "index free_mib total_mib", most free first
gpu_table() {
    nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits \
        | tr -d ' ' | tr ',' ' ' | sort -k2,2 -nr
}
gpu_field() {  # gpu_field <index> <column>
    gpu_table | awk -v gpu="$1" -v col="$2" '$1 == gpu {print $col}'
}

if [ "$REUSE" -eq 1 ]; then
    # the running server's GPU already shows as busy, so "most free" avoids it
    VLLM_GPUS=${VLLM_GPUS:-}
else
    VLLM_GPUS=${VLLM_GPUS:-$(gpu_table | awk 'NR == 1 {print $1}')}
fi
NLI_GPU=${NLI_GPU:-$(gpu_table | awk -v used="$VLLM_GPUS" 'BEGIN {split(used, u, ","); for (i in u) skip[u[i]] = 1}
                                   !($1 in skip) {print $1; exit}')}
TP_SIZE=$(awk -F, '{print NF}' <<< "$VLLM_GPUS")

echo "GPU free memory (MiB):"; gpu_table | awk '{printf "  gpu %s: %s / %s\n", $1, $2, $3}'
for gpu in $([ "$REUSE" -eq 1 ] || echo "${VLLM_GPUS//,/ }"); do
    free=$(gpu_field "$gpu" 2)
    if [ "$free" -lt "$VLLM_MIN_FREE_MIB" ] && [ "$TP_SIZE" -eq 1 ]; then
        echo "ERROR: GPU $gpu has only $free MiB free; vLLM needs about $VLLM_MIN_FREE_MIB MiB."
        echo "       Wait for a free GPU, or spread the model: VLLM_GPUS=a,b (two GPUs)."
        exit 1
    fi
done
nli_free=$(gpu_field "$NLI_GPU" 2)
if [ "$nli_free" -lt "$NLI_MIN_FREE_MIB" ]; then
    echo "ERROR: GPU $NLI_GPU has only $nli_free MiB free; the NLI models need about $NLI_MIN_FREE_MIB MiB."
    exit 1
fi

VLLM_LOG="logs/vllm-$PORT.log"
PID_FILE="logs/vllm-$PORT.pid"
if [ "$REUSE" -eq 1 ]; then
    echo "host=$(hostname) reusing vLLM on port $PORT, nli_gpu=$NLI_GPU"
else
    # vLLM reserves GPU_UTIL x total memory and refuses to start if that is not free,
    # so derive it from the least-free GPU it will use.
    if [ -z "${GPU_UTIL:-}" ]; then
        GPU_UTIL=$(for gpu in ${VLLM_GPUS//,/ }; do
                       echo "$(gpu_field "$gpu" 2) $(gpu_field "$gpu" 3)"
                   done | awk -v headroom="$HEADROOM_MIB" '
                       {u = ($1 - headroom) / $2; if (NR == 1 || u < min) min = u}
                       END {if (min > 0.90) min = 0.90; printf "%.2f", min - 0.005}')
    fi
    echo "host=$(hostname) vllm_gpus=$VLLM_GPUS (tp=$TP_SIZE, util=$GPU_UTIL) nli_gpu=$NLI_GPU port=$PORT log=$VLLM_LOG"

    # setsid: the server must not die with this script when KEEP_VLLM=1
    CUDA_VISIBLE_DEVICES=$VLLM_GPUS setsid vllm serve "$MODEL" \
        --served-model-name "$SERVED_NAME" \
        --port "$PORT" \
        --tensor-parallel-size "$TP_SIZE" \
        --max-model-len 8192 \
        --gpu-memory-utilization "$GPU_UTIL" \
        --enable-prefix-caching \
        > "$VLLM_LOG" 2>&1 < /dev/null &
    VLLM_PID=$!
    echo "$VLLM_PID" > "$PID_FILE"
    stop_vllm() { kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill "$VLLM_PID" 2>/dev/null || true; rm -f "$PID_FILE"; }
    if [ "$KEEP_VLLM" -eq 1 ]; then
        trap 'echo; echo "vLLM left running. Reuse it:  PORT='"$PORT"' bash scripts/run_job.sh <dataset> ...   Stop it:  bash scripts/stop_vllm.sh"' EXIT
    else
        trap stop_vllm EXIT
    fi

    echo "waiting for vLLM (pid $VLLM_PID) ..."
    until curl -sf --noproxy '*' "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
        if ! kill -0 $VLLM_PID 2>/dev/null; then
            echo "ERROR: vLLM exited during startup. Last errors from $VLLM_LOG:"
            grep -E "Error|ERROR" "$VLLM_LOG" | tail -n 5 | cut -c1-400
            trap - EXIT; rm -f "$PID_FILE"
            exit 1
        fi
        sleep 10
    done
    echo "vLLM is ready"
fi

CUDA_VISIBLE_DEVICES=$NLI_GPU python -m atomic.run --dataset "$DATASET" \
    --set llm.base_url="http://127.0.0.1:$PORT/v1" "$@"
