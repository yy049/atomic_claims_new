#!/bin/bash
# Step 14b on the GPU node (C3-H200) without PBS: scripts/evaluation/select_checkpoint.py generate for every
# version in the background, detached from the terminal (it goes on after you log out), one GPU
# per version, with its output in logs/select-<version>-<timestamp>.out.
#
#   bash scripts/evaluation/run_select.sh evidence align
#   python scripts/evaluation/select_checkpoint.py score evidence align     # afterwards (or meanwhile), in
#                                                                # trust_eval: fuzzywuzzy as Trust-Score
#
# The environment must have vLLM: CONDA_ENV (default trust_eval, the environment Trust-Score's
# evaluation runs in, with the vLLM it pins: 0.6.6.post1) or ENV_BIN=/path/to/env/bin, found as
# scripts/common/find_env.sh finds it: nothing needs to be activated. Step 15 generates there too, so the
# checkpoint is picked on what the same vLLM makes of the same kind of prompt.
# GPUs: SELECT_GPUS=4,5 names one per version, in the order of the versions. Without it, the GPUs
# with the most free memory, each with at least MIN_FREE_MIB free (default 80000: vLLM takes
# select.gpu_memory_utilization = 0.5 of an H200), are picked here at once (scripts/common/pick_gpus.sh).
# A run stopped half-way goes on where it left off: generated checkpoints are skipped.
# SELECT_ARGS: more options for select_checkpoint.py generate, e.g. the DPO checkpoints (step 18):
#   SELECT_ARGS="--prefix dpo --out-dir outputs_select_dpo" bash scripts/evaluation/run_select.sh evidence-s42 align-s42
# Follow a run: tail -f <its output>   Stop it: kill -- -<pid>

set -euo pipefail
[ $# -ge 1 ] || { echo "usage: run_select.sh <evidence|align|...> [more versions]"; exit 1; }
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
CONDA_ENV=${CONDA_ENV:-trust_eval}
source scripts/common/find_env.sh
"$ENV_BIN/python" -c "import vllm" 2> /dev/null \
    || { echo "ERROR: no vllm in $ENV_BIN on $(hostname) - set CONDA_ENV or ENV_BIN=/path/to/env/bin"; exit 1; }
export PATH="$ENV_BIN:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # make CUDA indices match nvidia-smi
MIN_FREE_MIB=${MIN_FREE_MIB:-80000}
source scripts/common/pick_gpus.sh
if [ -n "${SELECT_GPUS:-}" ]; then
    GPUS=$(tr -d ' ' <<< "$SELECT_GPUS")
else
    GPUS=$(gpus_now | pick_gpus "$#")
fi
if [ "$(tr ',' '\n' <<< "$GPUS" | grep -c .)" -ne "$#" ]; then
    echo "ERROR: need $# GPUs with $MIN_FREE_MIB MiB free, one for each of: $*; got '$GPUS'"
    nvidia-smi
    exit 1
fi

mkdir -p logs
STAMP=$(date +%Y%m%d-%H%M%S)
i=0
for VERSION in "$@"; do
    i=$((i + 1))
    GPU=$(cut -d, -f"$i" <<< "$GPUS")
    OUT="logs/select-$VERSION-$STAMP.out"
    echo "run on $(hostname) at $(date), GPU $GPU, environment $ENV_BIN," \
         "atomic_claims $(git rev-parse --short HEAD 2> /dev/null || echo '?')${SELECT_ARGS:+, options $SELECT_ARGS}" > "$OUT"
    # setsid: a session of its own, so logging out does not stop it and kill -- -<pid> stops all of it
    CUDA_VISIBLE_DEVICES=$GPU setsid python scripts/evaluation/select_checkpoint.py generate "$VERSION" ${SELECT_ARGS:-} >> "$OUT" 2>&1 < /dev/null &
    echo "$VERSION: pid $!, GPU $GPU, output $OUT"
done
echo "follow: tail -f logs/select-*-$STAMP.out"
