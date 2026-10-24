#!/bin/bash
# Submit scripts/train/train_sft.sh (or with TASK=dpo scripts/train/train_dpo.sh) as a PBS batch job.
#
#   bash scripts/train/submit_train.sh evidence
#   bash scripts/train/submit_train.sh align
#   SMOKE=1 bash scripts/train/submit_train.sh evidence     # a few steps first (see train_sft.sh)
#   TASK=dpo bash scripts/train/submit_train.sh evidence-s42          # DPO from a starting point of dpo.starts
#   TASK=dpo SMOKE=1 bash scripts/train/submit_train.sh evidence-s42
#
# The job runs with the conda environment CONDA_ENV (default trust_align: Trust-Align's versions of
# the packages training needs, see README; scripts/train/check_train_env.sh checks it), whatever is
# activated at submission, or with ENV_BIN=/path/to/env/bin. The job looks the environment up on
# the GPU node (scripts/common/find_env.sh): the host jobs are submitted from need not see it.
# Settings from environment variables:
#   QUEUE=gllgdx NODE=C3-H200 PPN=16 MEM=160GB WALLTIME=72:00:00 (02:00:00 with SMOKE)   AFTER=<id>
#   TRUST_ALIGN / MODEL / DATA_ROOT / MODEL_ROOT / GPU_COUNT / PER_DEVICE / BATCH /
#   TRAIN_GPUS / MIN_FREE_MIB / PORT / SMOKE / SEED are passed on to train_sft.sh (train_dpo.sh takes
#   the same ones but MODEL and SEED, which come with the starting point)
# Two versions can train at once on one node when it has four free GPUs; give each its own
# with TRAIN_GPUS, or start the second with AFTER=<first job>.
# Job output: logs/train-<version>-<timestamp>.out (train-smoke-<version>-..., train-dpo-<row>-...)
# Monitor: qstat -u $USER

set -euo pipefail
VERSION=${1:?usage: submit_train.sh <evidence|certain|follow|align>, or with TASK=dpo a starting point (evidence-s42 ...)}
TASK=${TASK:-sft}
case "$TASK" in
    sft|dpo) ;;
    *) echo "ERROR: TASK=$TASK - sft or dpo"; exit 1 ;;
esac

QUEUE=${QUEUE:-gllgdx}
NODE=${NODE:-C3-H200}
PPN=${PPN:-16}
MEM=${MEM:-160GB}
NAME=$VERSION
if [ "$TASK" = dpo ]; then NAME="dpo-$VERSION"; fi
if [ "$TASK" = sft ] && [ -n "${SEED:-}" ] && [ "$SEED" != 42 ]; then NAME="$VERSION-seed$SEED"; fi
if [ -n "${SMOKE:-}" ]; then NAME="smoke-$NAME"; fi
if [ -n "${SMOKE:-}" ]; then WALLTIME=${WALLTIME:-02:00:00}; else WALLTIME=${WALLTIME:-72:00:00}; fi

REPO=$(cd "$(dirname "$0")/../.." && pwd)
CONDA_ENV=${CONDA_ENV:-trust_align}
HERE=$(source "$REPO/scripts/common/find_env.sh"; echo "$ENV_BIN")
if [ -x "$HERE/accelerate" ]; then
    echo "environment: $HERE as seen from $(hostname); the job checks it again on $NODE"
else
    echo "environment: not visible from $(hostname) ($HERE); the job looks it up on $NODE and stops if it is missing there"
fi
mkdir -p "$REPO/logs"
STAMP=$(date +%Y%m%d-%H%M%S)
JOB="$REPO/logs/train-$NAME-$STAMP.sh"
OUT="$REPO/logs/train-$NAME-$STAMP.out"

{
    echo '#!/bin/bash'
    for name in TRUST_ALIGN MODEL DATA_ROOT MODEL_ROOT GPU_COUNT PER_DEVICE BATCH TRAIN_GPUS MIN_FREE_MIB PORT SMOKE SEED; do
        if [ -n "${!name:-}" ]; then printf 'export %s=%q\n' "$name" "${!name}"; fi
    done
    printf 'CONDA_ENV=%q\nENV_BIN=%q\nREPO=%q\n' "$CONDA_ENV" "${ENV_BIN:-}" "$REPO"
    cat <<'JOB'
echo "job ${PBS_JOBID:-?} on $(hostname) at $(date)"
cd "$REPO" || { echo "ERROR: $REPO is not visible on $(hostname)"; exit 1; }
source scripts/common/find_env.sh
[ -x "$ENV_BIN/accelerate" ] || { echo "ERROR: $ENV_BIN/accelerate not found on $(hostname) - set CONDA_ENV or ENV_BIN=/path/to/env/bin"; exit 1; }
echo "environment: $ENV_BIN"
export PATH="$ENV_BIN:$PATH"
JOB
    printf 'exec bash scripts/train/train_%s.sh %q\n' "$TASK" "$VERSION"
} > "$JOB"

DEPEND=()
if [ -n "${AFTER:-}" ]; then DEPEND=(-W "depend=afterany:$AFTER"); fi
JOB_NAME="sft-$NAME"
if [ "$TASK" = dpo ]; then JOB_NAME=$NAME; fi
qsub -N "$JOB_NAME" -q "$QUEUE" \
    -l "nodes=$NODE:ppn=$PPN" -l "mem=$MEM" -l "walltime=$WALLTIME" \
    ${DEPEND[@]+"${DEPEND[@]}"} -j oe -o "$OUT" "$JOB"
echo "job script: $JOB"
echo "job output: $OUT    (tail -f it once the job starts; check with: qstat -u \$USER)"
