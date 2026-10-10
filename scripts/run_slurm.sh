#!/bin/bash
# Start vLLM, wait until it is ready, run the pipeline, stop vLLM.
#   sbatch scripts/run_slurm.sh asqa [extra args for atomic.run, e.g. --limit 200]
# Without a scheduler, on a node that has the GPUs:  bash scripts/run_slurm.sh asqa ...
# Job log: atomic-claims-<jobid>.out in the submit directory; vLLM log: logs/vllm-<jobid>.log
#
# ASSUMPTIONS TO ADAPT: Slurm scheduler, 3 GPUs per job (2 for Qwen, 1 for NLI),
# and the partition / environment lines marked TODO.
#SBATCH --job-name=atomic-claims
#SBATCH --nodes=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=%x-%j.out
##SBATCH --partition=TODO

set -euo pipefail
DATASET=${1:?usage: run_slurm.sh <asqa|eli5|qampari> [atomic.run args]}
shift

# TODO: activate the environment that has vllm / torch / transformers, e.g.
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate vllm
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} python=$(command -v python) vllm=$(command -v vllm || echo MISSING)"
command -v vllm > /dev/null || { echo "ERROR: 'vllm' not on PATH - activate the environment above"; exit 1; }

MODEL=${MODEL:-/data/t_2014041/models/Qwen2.5-32B-Instruct}
VLLM_GPUS=${VLLM_GPUS:-0,1}     # GPUs for Qwen (bf16 weights are ~65 GB)
NLI_GPU=${NLI_GPU:-2}           # GPU for the two NLI models (~25 GB)
PORT=${PORT:-8000}
TP_SIZE=$(awk -F, '{print NF}' <<< "$VLLM_GPUS")

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CUDA_VISIBLE_DEVICES=$VLLM_GPUS vllm serve "$MODEL" \
    --served-model-name qwen2.5-32b-instruct \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    > "logs/vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

echo "waiting for vLLM (pid $VLLM_PID) ..."
until curl -sf --noproxy '*' "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited, see logs/vllm-*.log"; exit 1; }
    sleep 10
done
echo "vLLM is ready"

CUDA_VISIBLE_DEVICES=$NLI_GPU python -m atomic.run --dataset "$DATASET" \
    --set llm.base_url="http://127.0.0.1:$PORT/v1" "$@"
