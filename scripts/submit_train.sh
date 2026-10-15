#!/bin/bash
# Submit scripts/train_sft.sh as a PBS batch job.
#
#   bash scripts/submit_train.sh evidence
#   bash scripts/submit_train.sh align
#
# The job runs with the environment Trust-Align trains with: the activated one if it has
# accelerate, else ~/.conda/envs/$CONDA_ENV (default cite, the name in Trust-Align's README),
# else ENV_BIN=/path/to/env/bin.
# Settings from environment variables:
#   QUEUE=gllgdx NODE=C3-H200 PPN=16 MEM=160GB WALLTIME=72:00:00   AFTER=<id>
#   TRUST_ALIGN / MODEL / DATA_ROOT / MODEL_ROOT / GPU_COUNT / PER_DEVICE / BATCH /
#   TRAIN_GPUS / MIN_FREE_MIB / PORT are passed on to train_sft.sh
# Two versions can train at once on one node when it has four free GPUs; give each its own
# with TRAIN_GPUS, or start the second with AFTER=<first job>.
# Job output: logs/train-<version>-<timestamp>.out     Monitor: qstat -u $USER

set -euo pipefail
VERSION=${1:?usage: submit_train.sh <evidence|certain|follow|align>}

QUEUE=${QUEUE:-gllgdx}
NODE=${NODE:-C3-H200}
PPN=${PPN:-16}
MEM=${MEM:-160GB}
WALLTIME=${WALLTIME:-72:00:00}

REPO=$(cd "$(dirname "$0")/.." && pwd)
CONDA_ENV=${CONDA_ENV:-cite}
if [ -z "${ENV_BIN:-}" ]; then
    if command -v accelerate > /dev/null; then
        ENV_BIN=$(dirname "$(command -v accelerate)")
    else
        ENV_BIN="$HOME/.conda/envs/$CONDA_ENV/bin"
    fi
fi
if [ -x "$ENV_BIN/accelerate" ]; then
    echo "environment: $ENV_BIN"
else
    echo "environment: $ENV_BIN  (no accelerate visible on $(hostname); assuming it exists on $NODE)"
fi
mkdir -p "$REPO/logs"
STAMP=$(date +%Y%m%d-%H%M%S)
JOB="$REPO/logs/train-$VERSION-$STAMP.sh"
OUT="$REPO/logs/train-$VERSION-$STAMP.out"

{
    echo '#!/bin/bash'
    printf 'export PATH=%q:"$PATH"\n' "$ENV_BIN"
    for name in TRUST_ALIGN MODEL DATA_ROOT MODEL_ROOT GPU_COUNT PER_DEVICE BATCH TRAIN_GPUS MIN_FREE_MIB PORT; do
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
qsub -N "sft-$VERSION" -q "$QUEUE" \
    -l "nodes=$NODE:ppn=$PPN" -l "mem=$MEM" -l "walltime=$WALLTIME" \
    ${DEPEND[@]+"${DEPEND[@]}"} -j oe -o "$OUT" "$JOB"
echo "job script: $JOB"
echo "job output: $OUT    (tail -f it once the job starts; check with: qstat -u \$USER)"
