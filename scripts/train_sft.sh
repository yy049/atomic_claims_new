#!/bin/bash
# SFT of Llama-3-8B-Instruct on one exported version of the training data, with Trust-Align's
# own SFT script and hyperparameters (configuration: training/sft.yaml). On a GPU node, inside
# the environment Trust-Align trains with (accelerate, alignment-handbook, flash-attn):
#
#   bash scripts/train_sft.sh evidence      # our target answers
#   bash scripts/train_sft.sh align         # the control group: the dataset's own positives
#
# Long runs go through PBS: bash scripts/submit_train.sh evidence
# Reads <DATA_ROOT>/<version>/sft/{train,test} (scripts/export_training.py) and writes the
# model to <MODEL_ROOT>/sft-<version>/; at the end it names the checkpoint with the lowest
# validation perplexity, the one to evaluate. Peak GPU memory as nvidia-smi sees it goes to
# gpu_memory.csv there (every 10 s) and is printed at the end.
# SMOKE=1 runs 4 optimiser steps with an evaluation and a checkpoint every 2, into
# <MODEL_ROOT>/smoke-sft-<version>/ (replaced by the next smoke run): everything a full run does
# (loading with flash-attn and ZeRO-3, training, perplexity evaluation, checkpoints, final save)
# in about a quarter of an hour, before a job of a day or more.
# Settings (environment variables):
#   TRUST_ALIGN=/data/t_2014041/25_yy/projects/trust-align
#   MODEL=/data/t_2014041/models/Meta-Llama-3-8B-Instruct    "llama-3" must be in the path:
#                                     Trust-Align's script picks the chat template by it
#   DATA_ROOT=<repo>/outputs_train  MODEL_ROOT=<repo>/outputs_models
#   GPU_COUNT=2 PER_DEVICE=2 BATCH=72 gradient accumulation = BATCH / (GPU_COUNT x PER_DEVICE),
#                                     so the batch stays Trust-Align's 72 on any number of GPUs
#   TRAIN_GPUS=0,1                    choose the GPUs by hand (else those with the most free memory,
#                                     at least MIN_FREE_MIB=120000; the less busy one on a tie). The
#                                     smoke run peaked at 106,187 and 117,435 MiB (nvidia-smi).
#   PORT                              accelerate's main process port (else a free one)

set -euo pipefail
VERSION=${1:?usage: train_sft.sh <evidence|certain|follow|align>}
REPO=$(cd "$(dirname "$0")/.." && pwd)
TRUST_ALIGN=${TRUST_ALIGN:-/data/t_2014041/25_yy/projects/trust-align}
MODEL=${MODEL:-/data/t_2014041/models/Meta-Llama-3-8B-Instruct}
DATA_ROOT=${DATA_ROOT:-$REPO/outputs_train}
MODEL_ROOT=${MODEL_ROOT:-$REPO/outputs_models}
GPU_COUNT=${GPU_COUNT:-2}
PER_DEVICE=${PER_DEVICE:-2}
BATCH=${BATCH:-72}
MIN_FREE_MIB=${MIN_FREE_MIB:-120000}
DATA="$DATA_ROOT/$VERSION/sft"
OUT="$MODEL_ROOT/sft-$VERSION"
if [ -n "${SMOKE:-}" ]; then OUT="$MODEL_ROOT/smoke-sft-$VERSION"; fi

case "${MODEL,,}" in
    *llama-3*) ;;
    *) echo "ERROR: MODEL=$MODEL - Trust-Align's sft_only_out.py sets the Llama-3 chat template only when the path contains 'llama-3'"; exit 1 ;;
esac
[ -d "$MODEL" ] || { echo "ERROR: model $MODEL not found"; exit 1; }
[ -f "$TRUST_ALIGN/trust_align/sft_only_out.py" ] || { echo "ERROR: $TRUST_ALIGN/trust_align/sft_only_out.py not found - set TRUST_ALIGN"; exit 1; }
if [ ! -d "$DATA/train" ] || [ ! -d "$DATA/test" ]; then
    echo "ERROR: $DATA/train and $DATA/test not found - run scripts/export_training.py first (with the datasets package, without --jsonl-only)"
    exit 1
fi
# our versions must come from an export that leaves the mark off "4"s with clear support
python - "$DATA_ROOT/$VERSION/export_stats.json" "$VERSION" <<'PY'
import json, sys
stats = json.load(open(sys.argv[1], encoding="utf-8"))
if sys.argv[2] != "align" and stats["targets"].get("mark_answer_flips") is not False:
    sys.exit(f"ERROR: {sys.argv[1]} was exported before targets.mark_answer_flips: false - run "
             "'python -m atomic.label --targets --render' and export again with --force")
PY
if [ -e "$OUT" ] && [ -z "${SMOKE:-}" ]; then
    echo "ERROR: $OUT exists and may hold a trained model - move it away or set MODEL_ROOT"
    exit 1
fi
command -v accelerate > /dev/null || { echo "ERROR: 'accelerate' not on PATH - activate the Trust-Align environment"; exit 1; }
if (( BATCH % (GPU_COUNT * PER_DEVICE) )); then
    echo "ERROR: BATCH=$BATCH is not a multiple of GPU_COUNT x PER_DEVICE = $((GPU_COUNT * PER_DEVICE))"
    exit 1
fi
ACCUMULATION=$((BATCH / (GPU_COUNT * PER_DEVICE)))

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # make CUDA indices match nvidia-smi
if [ -z "${TRAIN_GPUS:-}" ]; then              # most free memory first, then least busy
    TRAIN_GPUS=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
        | tr -d ' ' | awk -F, -v min="$MIN_FREE_MIB" '$2 >= min {print $1, $2, $3}' \
        | sort -k2,2nr -k3,3n | head -n "$GPU_COUNT" | awk '{print $1}' | paste -sd, -)
else
    LOW=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' \
        | awk -F, -v min="$MIN_FREE_MIB" -v gpus=",$TRAIN_GPUS," \
            'index(gpus, "," $1 ",") && $2 < min {printf "  GPU %s: %s MiB free", $1, $2}' || true)
    if [ -n "$LOW" ]; then echo "WARNING: less than MIN_FREE_MIB=$MIN_FREE_MIB free:$LOW"; fi
fi
if [ "$(tr ',' '\n' <<< "$TRAIN_GPUS" | grep -c .)" -ne "$GPU_COUNT" ]; then
    echo "ERROR: need $GPU_COUNT GPUs with $MIN_FREE_MIB MiB free, got '$TRAIN_GPUS'"
    nvidia-smi
    exit 1
fi
PORT=${PORT:-$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}

if [ -n "${SMOKE:-}" ]; then rm -rf "$OUT"; fi       # only smoke runs write there
mkdir -p "$OUT"
sed -e "s|__MODEL__|$MODEL|" -e "s|__DATA__|$DATA|" -e "s|__OUTPUT__|$OUT|" \
    -e "s|__PER_DEVICE__|$PER_DEVICE|" -e "s|__ACCUMULATION__|$ACCUMULATION|" \
    -e "s|__RUN_NAME__|llama3-8b-sft-$VERSION|" "$REPO/training/sft.yaml" > "$OUT/train_config.yaml"
sed -e "s|^num_processes: .*|num_processes: $GPU_COUNT|" \
    "$TRUST_ALIGN/trust_align/training_configs/deepspeed_zero3.yaml" > "$OUT/accelerate.yaml"
if [ -n "${SMOKE:-}" ]; then
    sed -i -e "s|^max_steps: .*|max_steps: 4|" -e "s|^eval_steps: .*|eval_steps: 2|" \
        -e "s|^save_steps: .*|save_steps: 2|" -e "s|^logging_steps: .*|logging_steps: 1|" "$OUT/train_config.yaml"
fi
cp "$DATA_ROOT/$VERSION/export_stats.json" "$OUT/"
{
    echo "version: $VERSION${SMOKE:+ (smoke run: 4 steps)}"
    echo "data: $DATA"
    echo "model: $MODEL"
    echo "gpus: $TRAIN_GPUS on $(hostname); batch $GPU_COUNT x $PER_DEVICE x $ACCUMULATION = $BATCH"
    echo "atomic_claims: $(git -C "$REPO" rev-parse HEAD 2> /dev/null || echo '?')"
    echo "trust-align: $(git -C "$TRUST_ALIGN" rev-parse HEAD 2> /dev/null || echo '?')"
    echo "started: $(date)"
} > "$OUT/run_info.txt"
cat "$OUT/run_info.txt"

nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > "$OUT/gpu_memory.csv" 2> /dev/null &
MONITOR=$!
trap 'kill $MONITOR 2> /dev/null || true' EXIT

cd "$TRUST_ALIGN/trust_align"
CUDA_VISIBLE_DEVICES=$TRAIN_GPUS ACCELERATE_LOG_LEVEL=info accelerate launch \
    --main_process_port "$PORT" --config_file "$OUT/accelerate.yaml" \
    sft_only_out.py "$OUT/train_config.yaml"

echo "finished: $(date)" >> "$OUT/run_info.txt"
kill $MONITOR 2> /dev/null || true
awk -F', *' -v gpus=",$TRAIN_GPUS," 'index(gpus, "," $1 ",") && $2 + 0 >= peak[$1] + 0 {peak[$1] = $2}
    END {for (g in peak) printf "peak memory used on GPU %s: %d MiB (nvidia-smi)\n", g, peak[g]}' \
    "$OUT/gpu_memory.csv" | sort | tee -a "$OUT/run_info.txt"
python - "$OUT" <<'PY'
import json, os, sys
state = json.load(open(os.path.join(sys.argv[1], "trainer_state.json"), encoding="utf-8"))
print(f"best checkpoint (lowest validation perplexity {state.get('best_metric')}): {state.get('best_model_checkpoint')}")
PY
