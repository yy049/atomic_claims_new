#!/bin/bash
# Submit scripts/train_sft.sh as a PBS batch job.
#
#   bash scripts/submit_train.sh evidence
#   bash scripts/submit_train.sh align
#   SMOKE=1 bash scripts/submit_train.sh evidence     # a few steps first (see train_sft.sh)
#
# The job runs with the conda environment CONDA_ENV (default trust_align: Trust-Align's versions of
# the packages training needs, see README; scripts/check_train_env.sh checks it), whatever is
# activated at submission, or with ENV_BIN=/path/to/env/bin.
# Settings from environment variables:
#   QUEUE=gllgdx NODE=C3-H200 PPN=16 MEM=160GB WALLTIME=72:00:00 (02:00:00 with SMOKE)   AFTER=<id>
#   TRUST_ALIGN / MODEL / DATA_ROOT / MODEL_ROOT / GPU_COUNT / PER_DEVICE / BATCH /
#   TRAIN_GPUS / MIN_FREE_MIB / PORT / SMOKE are passed on to train_sft.sh
# Two versions can train at once on one node when it has four free GPUs; give each its own
# with TRAIN_GPUS, or start the second with AFTER=<first job>.
# Job output: logs/train-<version>-<timestamp>.out (train-smoke-<version>-...)   Monitor: qstat -u $USER

set -euo pipefail
VERSION=${1:?usage: submit_train.sh <evidence|certain|follow|align>}

QUEUE=${QUEUE:-gllgdx}
NODE=${NODE:-C3-H200}
PPN=${PPN:-16}
MEM=${MEM:-160GB}
NAME=$VERSION
if [ -n "${SMOKE:-}" ]; then NAME="smoke-$VERSION"; fi
if [ -n "${SMOKE:-}" ]; then WALLTIME=${WALLTIME:-02:00:00}; else WALLTIME=${WALLTIME:-72:00:00}; fi

REPO=$(cd "$(dirname "$0")/.." && pwd)
CONDA_ENV=${CONDA_ENV:-trust_align}
if [ -z "${ENV_BIN:-}" ]; then
    PREFIX=""
    if command -v conda > /dev/null; then
        PREFIX=$(conda env list 2> /dev/null | awk -v name="$CONDA_ENV" '$1 == name {print $NF}')
    fi
    ENV_BIN="${PREFIX:-$HOME/.conda/envs/$CONDA_ENV}/bin"
fi
[ -x "$ENV_BIN/accelerate" ] || { echo "ERROR: $ENV_BIN/accelerate not found - set CONDA_ENV or ENV_BIN=/path/to/env/bin"; exit 1; }
echo "environment: $ENV_BIN"
mkdir -p "$REPO/logs"
STAMP=$(date +%Y%m%d-%H%M%S)
JOB="$REPO/logs/train-$NAME-$STAMP.sh"
OUT="$REPO/logs/train-$NAME-$STAMP.out"

{
    echo '#!/bin/bash'
    printf 'export PATH=%q:"$PATH"\n' "$ENV_BIN"
    for name in TRUST_ALIGN MODEL DATA_ROOT MODEL_ROOT GPU_COUNT PER_DEVICE BATCH TRAIN_GPUS MIN_FREE_MIB PORT SMOKE; do
        if [ -n "${!name:-}" ]; then printf 'export %s=%q\n' "$name" "${!name}"; fi
    done
    printf 'ENV_BIN=%q\nREPO=%q\n' "$ENV_BIN" "$REPO"
    cat <<'JOB'
echo "job ${PBS_JOBID:-?} on $(hostname) at $(date)"
[ -x "$ENV_BIN/accelerate" ] || { echo "ERROR: $ENV_BIN/accelerate not found on $(hostname). Resubmit with ENV_BIN=/path/to/env/bin"; exit 1; }
cd "$REPO" || { echo "ERROR: $REPO is not visible on $(hostname)"; exit 1; }
JOB
    printf 'exec bash scripts/train_sft.sh %q\n' "$VERSION"
} > "$JOB"

DEPEND=()
if [ -n "${AFTER:-}" ]; then DEPEND=(-W "depend=afterany:$AFTER"); fi
qsub -N "sft-$NAME" -q "$QUEUE" \
    -l "nodes=$NODE:ppn=$PPN" -l "mem=$MEM" -l "walltime=$WALLTIME" \
    ${DEPEND[@]+"${DEPEND[@]}"} -j oe -o "$OUT" "$JOB"
echo "job script: $JOB"
echo "job output: $OUT    (tail -f it once the job starts; check with: qstat -u \$USER)"
