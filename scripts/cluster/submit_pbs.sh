#!/bin/bash
# Submit scripts/cluster/run_job.sh as a PBS batch job (survives logout, unlike an interactive shell).
#
#   bash scripts/cluster/submit_pbs.sh asqa --limit 200 --set datasets.asqa.split=dev
#
# The job runs with the conda environment that has vllm: the activated one, else
# ~/.conda/envs/$CONDA_ENV (default data-labeling), else ENV_BIN=/path/to/env/bin.
# Settings are taken from environment variables:
#   QUEUE=gllgdx NODE=C3-H200 PPN=8 MEM=64GB WALLTIME=200:00:00   (PPN and MEM are per shard)
#   SHARDS=2      run two vLLM + NLI pairs in this one job (see run_job.sh)
#   AFTER=<id>    start only after that job has ended
#   VLLM_GPUS / NLI_GPUS / NLI_GPU_COUNT / GPU_UTIL / PORT / MODEL are passed on to run_job.sh,
#   and so are VLLM_MIN_FREE_MIB / NLI_MIN_FREE_MIB (free memory a GPU needs to be picked)
# Job output: logs/job-<dataset>-<timestamp>.out     Monitor: qstat -u $USER
#
# When submitting several jobs at once (shards), give each its own GPUs with
# VLLM_GPUS / NLI_GPU, or wait until the previous job's vLLM has loaded: two
# jobs that start together would otherwise pick the same "most free" GPU.

set -euo pipefail
DATASET=${1:?usage: submit_pbs.sh <asqa|eli5|qampari|expertqa|label> [atomic.run args]}

QUEUE=${QUEUE:-gllgdx}
NODE=${NODE:-C3-H200}
SHARDS=${SHARDS:-1}
PPN=${PPN:-$((8 * SHARDS))}           # per shard: vLLM (2-3 busy cores) + pipeline + NLI
MEM=${MEM:-$((64 * SHARDS))GB}
WALLTIME=${WALLTIME:-200:00:00}

REPO=$(cd "$(dirname "$0")/../.." && pwd)
# Directory holding the environment's python / vllm ON THE COMPUTE NODE. The login
# node may not see it (node-local home or conda), so it is not required to exist here;
# the job itself stops with a clear message if it is missing there.
CONDA_ENV=${CONDA_ENV:-data-labeling}
if [ -z "${ENV_BIN:-}" ]; then
    if command -v vllm > /dev/null; then
        ENV_BIN=$(dirname "$(command -v vllm)")
    else
        ENV_BIN="$HOME/.conda/envs/$CONDA_ENV/bin"
    fi
fi
if [ -x "$ENV_BIN/vllm" ]; then
    echo "environment: $ENV_BIN"
else
    echo "environment: $ENV_BIN  (not visible on $(hostname); assuming it exists on $NODE)"
fi
mkdir -p "$REPO/logs"
STAMP=$(date +%Y%m%d-%H%M%S)
JOB="$REPO/logs/job-$DATASET-$STAMP.sh"
OUT="$REPO/logs/job-$DATASET-$STAMP.out"

{
    echo '#!/bin/bash'
    printf 'export PATH=%q:"$PATH"\n' "$ENV_BIN"
    for name in SHARDS VLLM_GPUS NLI_GPUS NLI_GPU NLI_GPU_COUNT GPU_UTIL PORT MODEL \
                VLLM_MIN_FREE_MIB NLI_MIN_FREE_MIB; do
        if [ -n "${!name:-}" ]; then printf 'export %s=%q\n' "$name" "${!name}"; fi
    done
    printf 'ENV_BIN=%q\nREPO=%q\n' "$ENV_BIN" "$REPO"
    cat <<'JOB'
echo "job ${PBS_JOBID:-?} on $(hostname) at $(date)"
[ -x "$ENV_BIN/vllm" ] || { echo "ERROR: $ENV_BIN/vllm not found on $(hostname). Resubmit with ENV_BIN=/path/to/env/bin"; exit 1; }
cd "$REPO" || { echo "ERROR: $REPO is not visible on $(hostname): the code must be on a filesystem shared with the compute node"; exit 1; }
JOB
    printf 'exec bash scripts/cluster/run_job.sh'
    printf ' %q' "$@"
    echo
} > "$JOB"

# AFTER=<job id>: start only when that job has ended, to queue runs that need the same GPUs
DEPEND=()
if [ -n "${AFTER:-}" ]; then DEPEND=(-W "depend=afterany:$AFTER"); fi
qsub -N "atomic-$DATASET" -q "$QUEUE" \
    -l "nodes=$NODE:ppn=$PPN" -l "mem=$MEM" -l "walltime=$WALLTIME" \
    ${DEPEND[@]+"${DEPEND[@]}"} -j oe -o "$OUT" "$JOB"
echo "job script: $JOB"
echo "job output: $OUT    (tail -f it once the job starts; check with: qstat -u \$USER)"
