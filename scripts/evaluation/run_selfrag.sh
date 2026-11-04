#!/bin/bash
# Self-RAG's comparison row on the GPU node (C3-H200) without PBS: scripts/evaluation/selfrag.py run in the
# background, detached from the terminal, the chunks of a stage shared out over N GPUs (one run per GPU at a
# time), its output in logs/selfrag-<stage>-<timestamp>.out and each chunk's in outputs_selfrag/<stage>/logs/.
#
#   bash scripts/evaluation/run_selfrag.sh trial          # the first selfrag.trial questions of each set, 4 GPUs
#   python scripts/evaluation/selfrag.py estimate          # afterwards: card-days, and which stage the rule picks
#   bash scripts/evaluation/run_selfrag.sh full 6          # or: partial 4
#
# Two environments, both found as scripts/common/find_env.sh finds them (nothing needs to be activated): the
# runner in CONDA_ENV_RUNNER (default trust_eval; it needs PyYAML) and Self-RAG's script in SELFRAG_ENV (default
# selfrag, vLLM 0.2.6: scripts/evaluation/requirements-selfrag.txt).
# GPUs: SELFRAG_GPUS=2,5 names them. Without it, the N with the most free memory, each with at least
# MIN_FREE_MIB free (default 36000: a run takes selfrag.gpu_memory_gib = 30 GiB, and selfrag_shim.py stops one
# on a card with less free when it starts), are picked here at once (scripts/common/pick_gpus.sh).
# A run stopped half-way goes on where it left off: chunks already done are skipped.
# Follow a run: tail -f <its output>   Stop it: kill -- -<pid>

set -euo pipefail
[ $# -ge 1 ] || { echo "usage: run_selfrag.sh <trial|full|partial> [number of GPUs, default 4]"; exit 1; }
STAGE=$1
N=${2:-4}
case "$STAGE" in trial|full|partial) ;;
    *) echo "ERROR: the first argument is trial, full or partial, not $STAGE"; exit 1;; esac
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
unset ENV_BIN                                     # two environments: each looked up by name
CONDA_ENV=${SELFRAG_ENV:-selfrag}
source scripts/common/find_env.sh
SELFRAG_BIN=$ENV_BIN
"$SELFRAG_BIN/python" -c "import vllm, sys; sys.exit(vllm.__version__ != '0.2.6')" 2> /dev/null \
    || { echo "ERROR: no vLLM 0.2.6 in $SELFRAG_BIN on $(hostname) - set SELFRAG_ENV (scripts/evaluation/requirements-selfrag.txt)"; exit 1; }
unset ENV_BIN
CONDA_ENV=${CONDA_ENV_RUNNER:-trust_eval}
source scripts/common/find_env.sh
"$ENV_BIN/python" -c "import yaml" 2> /dev/null \
    || { echo "ERROR: no PyYAML in $ENV_BIN on $(hostname) - set CONDA_ENV_RUNNER"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # make CUDA indices match nvidia-smi
MIN_FREE_MIB=${MIN_FREE_MIB:-36000}
source scripts/common/pick_gpus.sh
if [ -n "${SELFRAG_GPUS:-}" ]; then
    GPUS=$(tr -d ' ' <<< "$SELFRAG_GPUS")
else
    GPUS=$(gpus_now | pick_gpus "$N")
fi
if [ "$(tr ',' '\n' <<< "$GPUS" | grep -c .)" -ne "$N" ]; then
    echo "ERROR: need $N GPUs with $MIN_FREE_MIB MiB free; got '$GPUS'"
    nvidia-smi
    exit 1
fi

mkdir -p logs
OUT="logs/selfrag-$STAGE-$(date +%Y%m%d-%H%M%S).out"
echo "run on $(hostname) at $(date), GPUs $GPUS, runner $ENV_BIN, Self-RAG $SELFRAG_BIN," \
     "atomic_claims $(git rev-parse --short HEAD 2> /dev/null || echo '?')" > "$OUT"
# setsid: a session of its own, so logging out does not stop it and kill -- -<pid> stops all of it
setsid "$ENV_BIN/python" scripts/evaluation/selfrag.py run --stage "$STAGE" --gpus "$GPUS" \
    --python "$SELFRAG_BIN/python" >> "$OUT" 2>&1 < /dev/null &
echo "Self-RAG $STAGE: pid $!, GPUs $GPUS, output $OUT"
echo "follow: tail -f $OUT"
