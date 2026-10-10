#!/bin/bash
# Submit scripts/run_job.sh as a PBS batch job (survives logout, unlike an interactive shell).
#
#   bash scripts/submit_pbs.sh asqa --limit 200 --set datasets.asqa.split=dev
#
# The job runs with the conda environment that has vllm: the activated one, else
# ~/.conda/envs/$CONDA_ENV (default data-labeling), else ENV_BIN=/path/to/env/bin.
# Settings are taken from environment variables:
#   QUEUE=gllgdx NODE=C3-H200 PPN=8 MEM=64GB WALLTIME=200:00:00
#   VLLM_GPUS / NLI_GPU / GPU_UTIL / PORT / MODEL are passed on to run_job.sh
# Job output: logs/job-<dataset>-<timestamp>.out     Monitor: qstat -u $USER
#
# When submitting several jobs at once (shards), give each its own GPUs with
# VLLM_GPUS / NLI_GPU, or wait until the previous job's vLLM has loaded: two
# jobs that start together would otherwise pick the same "most free" GPU.

set -euo pipefail
DATASET=${1:?usage: submit_pbs.sh <asqa|eli5|qampari> [atomic.run args]}

QUEUE=${QUEUE:-gllgdx}
NODE=${NODE:-C3-H200}
PPN=${PPN:-8}
MEM=${MEM:-64GB}
WALLTIME=${WALLTIME:-200:00:00}

REPO=$(cd "$(dirname "$0")/.." && pwd)
# Directory holding the environment's python / vllm. It only has to exist on the
# compute node's filesystem, so the environment need not be activated here.
CONDA_ENV=${CONDA_ENV:-data-labeling}
if [ -z "${ENV_BIN:-}" ]; then
    if command -v vllm > /dev/null; then
        ENV_BIN=$(dirname "$(command -v vllm)")
    elif [ -x "$HOME/.conda/envs/$CONDA_ENV/bin/vllm" ]; then
        ENV_BIN="$HOME/.conda/envs/$CONDA_ENV/bin"
    else
        echo "ERROR: cannot find vllm. Either 'conda activate <env>' first, or pass the"
        echo "       environment explicitly:  CONDA_ENV=<name> or ENV_BIN=/path/to/env/bin"
        exit 1
    fi
fi
[ -x "$ENV_BIN/vllm" ] && [ -x "$ENV_BIN/python" ] || { echo "ERROR: no vllm/python in $ENV_BIN"; exit 1; }
echo "environment: $ENV_BIN"
mkdir -p "$REPO/logs"
STAMP=$(date +%Y%m%d-%H%M%S)
JOB="$REPO/logs/job-$DATASET-$STAMP.sh"
OUT="$REPO/logs/job-$DATASET-$STAMP.out"

{
    echo '#!/bin/bash'
    printf 'export PATH=%q:"$PATH"\n' "$ENV_BIN"
    for name in VLLM_GPUS NLI_GPU GPU_UTIL PORT MODEL; do
        if [ -n "${!name:-}" ]; then printf 'export %s=%q\n' "$name" "${!name}"; fi
    done
    printf 'cd %q\n' "$REPO"
    printf 'exec bash scripts/run_job.sh'
    printf ' %q' "$@"
    echo
} > "$JOB"

qsub -N "atomic-$DATASET" -q "$QUEUE" \
    -l "nodes=$NODE:ppn=$PPN" -l "mem=$MEM" -l "walltime=$WALLTIME" \
    -j oe -o "$OUT" "$JOB"
echo "job script: $JOB"
echo "job output: $OUT    (tail -f it once the job starts; check with: qstat -u \$USER)"
