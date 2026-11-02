#!/bin/bash
# SFT of Llama-3-8B-Instruct on one exported version of the training data, with Trust-Align's
# own SFT script and hyperparameters (configuration: training/sft.yaml). On a GPU node, inside
# the environment Trust-Align trains with (accelerate, alignment-handbook, flash-attn):
#
#   bash scripts/train/train_sft.sh evidence      # our target answers
#   bash scripts/train/train_sft.sh align         # the control group: the dataset's own positives
#   bash scripts/train/train_sft.sh evidence-plain     # ablations: evidence without the marks and gap
#   bash scripts/train/train_sft.sh evidence-shuffled  # sentences / with the marks moved at random
#   bash scripts/train/train_sft.sh ta-repro           # the Trust-Align reproduction: SFT_Cited_Text as it is
#                                                      # (scripts/train/export_ta_repro.py; DPO starts at its step 120)
#   bash scripts/train/train_sft.sh evidence-v2        # v2: evidence with QAMPARI records SFT has not seen
#                                                      # (scripts/train/export_v2.py; also align-v2, evidence-listcertain-v2)
#
# Long runs go through PBS (bash scripts/train/submit_train.sh evidence), or run in the background on the
# GPU node without PBS (bash scripts/train/run_train.sh evidence).
# Reads <DATA_ROOT>/<version>/sft/{train,test} (scripts/train/export_training.py) and writes the
# model to <MODEL_ROOT>/sft-<version>/, with a checkpoint every 20 steps (about 16 GB each, all
# kept: the one to evaluate is picked by generating on the validation split). Peak GPU memory as
# nvidia-smi sees it goes to gpu_memory.csv there (every 10 s) and is printed at the end.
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
#   SEED=42                           the training seed (Trust-Align's); another one (the data order)
#                                     trains into <MODEL_ROOT>/sft-<version>-seed<SEED>/: a second run
#                                     of the same version, for the training noise

set -euo pipefail
VERSION=${1:?usage: train_sft.sh <evidence|certain|follow|align|evidence-plain|evidence-shuffled|ta-repro|<version>-v2>}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TRUST_ALIGN=${TRUST_ALIGN:-/data/t_2014041/25_yy/projects/trust-align}
MODEL=${MODEL:-/data/t_2014041/models/Meta-Llama-3-8B-Instruct}
DATA_ROOT=${DATA_ROOT:-$REPO/outputs_train}
MODEL_ROOT=${MODEL_ROOT:-$REPO/outputs_models}
GPU_COUNT=${GPU_COUNT:-2}
PER_DEVICE=${PER_DEVICE:-2}
BATCH=${BATCH:-72}
SEED=${SEED:-42}
source "$REPO/scripts/common/pick_gpus.sh"          # gpus_now, pick_gpus, MIN_FREE_MIB
DATA="$DATA_ROOT/$VERSION/sft"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "ERROR: SEED=$SEED is not a number"; exit 1; }
RUN=$VERSION
if [ "$SEED" != 42 ]; then RUN="$VERSION-seed$SEED"; fi
OUT="$MODEL_ROOT/sft-$RUN"
if [ -n "${SMOKE:-}" ]; then OUT="$MODEL_ROOT/smoke-sft-$RUN"; fi

case "${MODEL,,}" in
    *llama-3*) ;;
    *) echo "ERROR: MODEL=$MODEL - Trust-Align's sft_only_out.py sets the Llama-3 chat template only when the path contains 'llama-3'"; exit 1 ;;
esac
[ -d "$MODEL" ] || { echo "ERROR: model $MODEL not found"; exit 1; }
[ -f "$TRUST_ALIGN/trust_align/sft_only_out.py" ] || { echo "ERROR: $TRUST_ALIGN/trust_align/sft_only_out.py not found - set TRUST_ALIGN"; exit 1; }
# the Trust-Align scripts we run must be those of the pinned commit (configs/default.yaml trust_align.commit)
python "$REPO/scripts/common/trust_align_pin.py" --repo "$TRUST_ALIGN" \
    trust_align/sft_only_out.py trust_align/utils.py trust_align/training_configs/deepspeed_zero3.yaml
if [ ! -d "$DATA/train" ] || [ ! -d "$DATA/test" ]; then
    echo "ERROR: $DATA/train and $DATA/test not found - run scripts/train/export_training.py first (with the datasets package, without --jsonl-only)"
    exit 1
fi
# our versions must come from an export that leaves the mark off "4"s with clear support
# (align and ta-repro train on TA's own answers, which have no marks)
python - "$DATA_ROOT/$VERSION/export_stats.json" "$VERSION" <<'PY'
import json, sys
stats = json.load(open(sys.argv[1], encoding="utf-8"))
if sys.argv[2] not in ("align", "ta-repro") and stats["targets"].get("mark_answer_flips") is not False:
    sys.exit(f"ERROR: {sys.argv[1]} was exported before targets.mark_answer_flips: false - run "
             "'python -m atomic.label --targets --render' and export again with --force")
PY
if [ -e "$OUT" ] && [ -z "${SMOKE:-}" ]; then
    if compgen -G "$OUT/checkpoint-*" > /dev/null || compgen -G "$OUT/*.safetensors" > /dev/null; then
        echo "ERROR: $OUT exists and holds a trained model or checkpoints - move it away or set MODEL_ROOT"
    else
        echo "ERROR: $OUT exists, without checkpoints or a model: a run that stopped before saving, or one that is"
        echo "still starting. If no job is using it: rm -r $OUT"
    fi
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
GPUS_NOW=$(gpus_now)
if [ -z "${TRAIN_GPUS:-}" ]; then              # most free memory first, then least busy
    TRAIN_GPUS=$(pick_gpus "$GPU_COUNT" <<< "$GPUS_NOW")
    if [ "$(tr ',' '\n' <<< "$TRAIN_GPUS" | grep -c .)" -ne "$GPU_COUNT" ]; then
        echo "ERROR: need $GPU_COUNT GPUs with $MIN_FREE_MIB MiB free, got '$TRAIN_GPUS'"
        nvidia-smi
        exit 1
    fi
else                                           # by hand: GPU_COUNT different indices nvidia-smi lists
    TRAIN_GPUS=$(tr -d ' ' <<< "$TRAIN_GPUS")
    if [ "$(tr ',' '\n' <<< "$TRAIN_GPUS" | grep . | sort -u | wc -l)" -ne "$GPU_COUNT" ]; then
        echo "ERROR: TRAIN_GPUS=$TRAIN_GPUS does not name $GPU_COUNT different GPUs (GPU_COUNT=$GPU_COUNT)"
        exit 1
    fi
    for GPU in ${TRAIN_GPUS//,/ }; do
        FREE=$(awk -F, -v g="$GPU" '$1 == g {print $2}' <<< "$GPUS_NOW")
        if [ -z "$FREE" ]; then
            echo "ERROR: TRAIN_GPUS=$TRAIN_GPUS: there is no GPU $GPU on $(hostname) (nvidia-smi indices: $(cut -d, -f1 <<< "$GPUS_NOW" | paste -sd, -))"
            exit 1
        fi
        if awk -v f="$FREE" -v min="$MIN_FREE_MIB" 'BEGIN {exit !(f < min)}'; then
            echo "WARNING: GPU $GPU has $FREE MiB free, less than MIN_FREE_MIB=$MIN_FREE_MIB"
        fi
    done
fi
# torch must see exactly these GPUs: one it cannot see leaves a process on the CPU, which fails only
# after the data is prepared ("Flash Attention 2 is not available on CPU")
if ! CUDA_VISIBLE_DEVICES=$TRAIN_GPUS python -c 'import sys, torch
n = torch.cuda.device_count()
print(f"torch sees {n} GPUs with CUDA_VISIBLE_DEVICES={sys.argv[2]}")
sys.exit(n != int(sys.argv[1]))' "$GPU_COUNT" "$TRAIN_GPUS"; then
    echo "ERROR: torch does not see the $GPU_COUNT GPUs $TRAIN_GPUS on $(hostname)"
    nvidia-smi
    exit 1
fi
PORT=${PORT:-$(python -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}

if [ -n "${SMOKE:-}" ]; then rm -rf "$OUT"; fi       # only smoke runs write there
mkdir -p "$OUT"
sed -e "s|__MODEL__|$MODEL|" -e "s|__DATA__|$DATA|" -e "s|__OUTPUT__|$OUT|" \
    -e "s|__PER_DEVICE__|$PER_DEVICE|" -e "s|__ACCUMULATION__|$ACCUMULATION|" \
    -e "s|__SEED__|$SEED|" -e "s|__RUN_NAME__|llama3-8b-sft-$RUN|" "$REPO/training/sft.yaml" > "$OUT/train_config.yaml"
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
    echo "seed: $SEED"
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
import glob, json, os, sys
state = json.load(open(os.path.join(sys.argv[1], "trainer_state.json"), encoding="utf-8"))
curve = [f"{e['step']}: {e['eval_perplexity']:.3f}" for e in state["log_history"] if "eval_perplexity" in e]
print("validation perplexity by step: " + ", ".join(curve))
print(f"{len(glob.glob(os.path.join(sys.argv[1], 'checkpoint-*')))} checkpoints kept; the one to evaluate is "
      "picked by generating on the validation split, not by perplexity")
PY
