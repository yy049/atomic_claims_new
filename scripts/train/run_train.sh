#!/bin/bash
# Run scripts/train/train_sft.sh (or with TASK=dpo scripts/train/train_dpo.sh) on this machine without PBS, from a
# shell on the GPU node (C3-H200), e.g. when the login host is slow. Every version runs in the background, detached from the terminal (it
# goes on after you log out), with its output in logs/train-<version>-<timestamp>.out as a PBS
# job's would be.
#
#   bash scripts/train/run_train.sh evidence
#   bash scripts/train/run_train.sh evidence align       # both at once, each on its own GPUs
#   SMOKE=1 bash scripts/train/run_train.sh evidence     # a few steps first (see train_sft.sh)
#   TASK=dpo bash scripts/train/run_train.sh evidence-s42 align-s42   # DPO from starting points of dpo.starts
#   TASK=dpo EVAL_ONLY="sft-120=outputs_models/sft-ta-repro/checkpoint-120" bash scripts/train/run_train.sh ta-repro
#                                                      # no training: models scored on the row's test pairs (see train_dpo.sh)
#
# The environment is CONDA_ENV (default trust_align) or ENV_BIN=/path/to/env/bin, found as the PBS
# job finds it (scripts/common/find_env.sh): nothing needs to be activated.
# GPUs: TRAIN_GPUS names GPU_COUNT (default 2) GPUs per version, in the order of the versions
# (TRAIN_GPUS=4,5,6,7 with "evidence align": evidence on 4,5, align on 6,7). Without it, the
# GPU_COUNT x <versions> GPUs with the most free memory are picked here at once, so two versions
# never get the same GPUs (scripts/common/pick_gpus.sh). The other settings of train_sft.sh (MODEL,
# DATA_ROOT, MODEL_ROOT, MIN_FREE_MIB, SMOKE, SEED, ...) are passed on from the environment.
#   SEED=43 bash scripts/train/run_train.sh evidence align   # a second training run of each, into
#                                                      # sft-<version>-seed43/ (see train_sft.sh)
# PBS does not know about these runs and may still place other jobs on the same GPUs.
# Follow a run: tail -f <its output>   Stop it: kill -- -<pid> (accelerate and its workers)

set -euo pipefail
[ $# -ge 1 ] || { echo "usage: run_train.sh <evidence|certain|follow|align> [more versions], or with TASK=dpo starting points"; exit 1; }
TASK=${TASK:-sft}
case "$TASK" in
    sft|dpo) ;;
    *) echo "ERROR: TASK=$TASK - sft or dpo"; exit 1 ;;
esac
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
source scripts/common/find_env.sh
[ -x "$ENV_BIN/accelerate" ] || { echo "ERROR: $ENV_BIN/accelerate not found on $(hostname) - set CONDA_ENV or ENV_BIN=/path/to/env/bin"; exit 1; }
export PATH="$ENV_BIN:$PATH"
echo "environment: $ENV_BIN"
source scripts/common/pick_gpus.sh
GPU_COUNT=${GPU_COUNT:-2}
NEED=$((GPU_COUNT * $#))
if [ -n "${TRAIN_GPUS:-}" ]; then
    ALL=$(tr -d ' ' <<< "$TRAIN_GPUS")
    if [ "$(tr ',' '\n' <<< "$ALL" | grep -c .)" -ne "$NEED" ] \
        || [ "$(tr ',' '\n' <<< "$ALL" | grep . | sort -u | wc -l)" -ne "$NEED" ]; then
        echo "ERROR: TRAIN_GPUS=$TRAIN_GPUS: need $NEED different GPUs, $GPU_COUNT for each of: $*"
        exit 1
    fi
else
    ALL=$(gpus_now | pick_gpus "$NEED")
    if [ "$(tr ',' '\n' <<< "$ALL" | grep -c .)" -ne "$NEED" ]; then
        echo "ERROR: need $NEED GPUs with $MIN_FREE_MIB MiB free ($GPU_COUNT for each of: $*), got '$ALL'"
        nvidia-smi
        exit 1
    fi
fi

mkdir -p logs
STAMP=$(date +%Y%m%d-%H%M%S)
PIDS=()
OUTS=()
i=0
for VERSION in "$@"; do
    GPUS=$(cut -d, -f"$((i * GPU_COUNT + 1))-$(((i + 1) * GPU_COUNT))" <<< "$ALL")
    i=$((i + 1))
    NAME=$VERSION
    if [ "$TASK" = dpo ]; then NAME="dpo-${EVAL_ONLY:+eval-}$VERSION"; fi
    if [ "$TASK" = sft ] && [ -n "${SEED:-}" ] && [ "$SEED" != 42 ]; then NAME="$VERSION-seed$SEED"; fi
    if [ -n "${SMOKE:-}" ]; then NAME="smoke-$NAME"; fi
    OUT="logs/train-$NAME-$STAMP.out"
    echo "run on $(hostname) at $(date) without PBS (scripts/train/run_train.sh); environment: $ENV_BIN" > "$OUT"
    # setsid: a session of its own, so logging out does not stop it and kill -- -<pid> stops all of it
    TRAIN_GPUS=$GPUS setsid bash "scripts/train/train_$TASK.sh" "$VERSION" >> "$OUT" 2>&1 < /dev/null &
    PIDS+=("$!")
    OUTS+=("$OUT")
    echo "$VERSION: pid $!, GPUs $GPUS, output $OUT"
done

# train_sft.sh / train_dpo.sh check the data, the GPUs and the output directory before they start: report those
# here rather than leave them to be found in the output later
echo "waiting for the checks before training (about half a minute; leaving now does not stop the runs) ..."
FAILED=0
LIVE=()
for k in "${!PIDS[@]}"; do
    for _ in $(seq 90); do
        if grep -q "^started:" "${OUTS[$k]}" || ! kill -0 "${PIDS[$k]}" 2> /dev/null; then break; fi
        sleep 2
    done
    if ! kill -0 "${PIDS[$k]}" 2> /dev/null && ! grep -q "^started:" "${OUTS[$k]}"; then
        echo "== ${OUTS[$k]}: stopped before training"
        tail -n 15 "${OUTS[$k]}"
        FAILED=1
        continue
    fi
    LIVE+=("$k")
    if grep -q "^started:" "${OUTS[$k]}"; then
        echo "== ${OUTS[$k]}: training started"
        sed -n '/^version:/,/^started:/p' "${OUTS[$k]}"
    else
        echo "== ${OUTS[$k]}: still checking after 3 minutes, see the output"
    fi
done
if [ ${#LIVE[@]} -gt 0 ]; then
    echo
    echo "follow:  tail -f$(for k in "${LIVE[@]}"; do printf ' %s' "${OUTS[$k]}"; done)"
    echo "stop:    $(for k in "${LIVE[@]}"; do printf 'kill -- -%s  ' "${PIDS[$k]}"; done)"
fi
exit $FAILED
