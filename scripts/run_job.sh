#!/bin/bash
# Start vLLM, wait until it is ready, run the pipeline, stop vLLM.
#
#   bash scripts/run_job.sh asqa [extra args for atomic.run, e.g. --limit 200]
#   nohup bash scripts/run_job.sh asqa > logs/asqa.out 2>&1 &      # long runs
#
# Run it inside the environment that has vllm / torch / transformers.
# GPUs are picked automatically (the ones with the most free memory), which
# matters on a shared node. Override with environment variables if needed:
#   VLLM_GPUS=4 NLI_GPU=5 GPU_UTIL=0.80 PORT=8000 bash scripts/run_job.sh asqa
# As a PBS batch job: bash scripts/submit_pbs.sh asqa ...
# vLLM log: logs/vllm-<dataset>-<port>.log

set -euo pipefail
DATASET=${1:?usage: run_job.sh <asqa|eli5|qampari> [atomic.run args]}
shift

MODEL=${MODEL:-/data/t_2014041/models/Qwen2.5-32B-Instruct}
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
if curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
    echo "ERROR: port $PORT is already in use (another vLLM?). Set PORT=<free port>."; exit 1
fi

# "index free_mib total_mib", most free first
gpu_table() {
    nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits \
        | tr -d ' ' | tr ',' ' ' | sort -k2,2 -nr
}
gpu_field() {  # gpu_field <index> <column>
    gpu_table | awk -v gpu="$1" -v col="$2" '$1 == gpu {print $col}'
}

VLLM_GPUS=${VLLM_GPUS:-$(gpu_table | awk 'NR == 1 {print $1}')}
NLI_GPU=${NLI_GPU:-$(gpu_table | awk -v used="$VLLM_GPUS" 'BEGIN {split(used, u, ","); for (i in u) skip[u[i]] = 1}
                                   !($1 in skip) {print $1; exit}')}
TP_SIZE=$(awk -F, '{print NF}' <<< "$VLLM_GPUS")

echo "GPU free memory (MiB):"; gpu_table | awk '{printf "  gpu %s: %s / %s\n", $1, $2, $3}'
for gpu in ${VLLM_GPUS//,/ }; do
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

# vLLM reserves GPU_UTIL x total memory and refuses to start if that is not free,
# so derive it from the least-free GPU it will use.
if [ -z "${GPU_UTIL:-}" ]; then
    GPU_UTIL=$(for gpu in ${VLLM_GPUS//,/ }; do
                   echo "$(gpu_field "$gpu" 2) $(gpu_field "$gpu" 3)"
               done | awk -v headroom="$HEADROOM_MIB" '
                   {u = ($1 - headroom) / $2; if (NR == 1 || u < min) min = u}
                   END {if (min > 0.90) min = 0.90; printf "%.2f", min - 0.005}')
fi
VLLM_LOG="logs/vllm-$DATASET-$PORT.log"
echo "host=$(hostname) vllm_gpus=$VLLM_GPUS (tp=$TP_SIZE, util=$GPU_UTIL) nli_gpu=$NLI_GPU port=$PORT log=$VLLM_LOG"

CUDA_VISIBLE_DEVICES=$VLLM_GPUS vllm serve "$MODEL" \
    --served-model-name qwen2.5-32b-instruct \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --max-model-len 8192 \
    --gpu-memory-utilization "$GPU_UTIL" \
    --enable-prefix-caching \
    > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM (pid $VLLM_PID) ..."
until curl -sf --noproxy '*' "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    if ! kill -0 $VLLM_PID 2>/dev/null; then
        echo "ERROR: vLLM exited during startup. Last errors from $VLLM_LOG:"
        grep -E "Error|ERROR" "$VLLM_LOG" | tail -n 5 | cut -c1-400
        exit 1
    fi
    sleep 10
done
echo "vLLM is ready"

CUDA_VISIBLE_DEVICES=$NLI_GPU python -m atomic.run --dataset "$DATASET" \
    --set llm.base_url="http://127.0.0.1:$PORT/v1" "$@"
