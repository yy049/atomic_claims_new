#!/bin/bash
# DPO of one of our SFT checkpoints on its preference pairs (step 18), with Trust-Align's own DPO
# script and hyperparameters (configuration: training/dpo.yaml). On a GPU node, inside the
# environment Trust-Align trains with (trust_align: accelerate, alignment-handbook, trl 0.11.1):
#
#   bash scripts/train/train_dpo.sh evidence-s42     # a starting point of configs/default.yaml dpo.starts:
#   bash scripts/train/train_dpo.sh align-s43        # its SFT checkpoint and its seed
#
# Long runs go through PBS (TASK=dpo bash scripts/train/submit_train.sh evidence-s42), or run in the
# background on the GPU node without PBS (TASK=dpo bash scripts/train/run_train.sh evidence-s42 align-s42).
# Reads <DATA_ROOT>/<row>/{train,test} (scripts/dpo/dpo_pairs.py export), which must have passed
# scripts/train/check_dpo_data.py (token_check.json there, for this checkpoint and these files), and writes
# the model to <MODEL_ROOT>/dpo-<row>/, with a checkpoint every 20 steps (about 16 GB each, all kept:
# the one to evaluate is picked by generating on the validation split, step 14b). The pairs' manifest
# and token check are copied there; peak GPU memory as nvidia-smi sees it goes to gpu_memory.csv.
# SMOKE=1 runs 4 optimiser steps with an evaluation and a checkpoint every 2, into
# <MODEL_ROOT>/smoke-dpo-<row>/ (replaced by the next smoke run).
# Settings (environment variables):
#   TRUST_ALIGN=/data/t_2014041/25_yy/projects/trust-align
#   DATA_ROOT=<repo>/outputs_dpo/data  MODEL_ROOT=<repo>/outputs_models
#   GPU_COUNT=2 PER_DEVICE=2 BATCH=64 gradient accumulation = BATCH / (GPU_COUNT x PER_DEVICE),
#                                     so the batch stays Trust-Align's 64 (2 GPUs x 2 x 16) on any number of GPUs
#   TRAIN_GPUS=0,1                    choose the GPUs by hand (else those with the most free memory,
#                                     at least MIN_FREE_MIB=120000; the less busy one on a tie)
#   PORT                              accelerate's main process port (else a free one)

set -euo pipefail
ROW=${1:?usage: train_dpo.sh <starting point of dpo.starts, e.g. evidence-s42>}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
TRUST_ALIGN=${TRUST_ALIGN:-/data/t_2014041/25_yy/projects/trust-align}
DATA_ROOT=${DATA_ROOT:-$REPO/outputs_dpo/data}
MODEL_ROOT=${MODEL_ROOT:-$REPO/outputs_models}
GPU_COUNT=${GPU_COUNT:-2}
PER_DEVICE=${PER_DEVICE:-2}
BATCH=${BATCH:-64}
source "$REPO/scripts/common/pick_gpus.sh"          # gpus_now, pick_gpus, MIN_FREE_MIB
DATA="$DATA_ROOT/$ROW"
OUT="$MODEL_ROOT/dpo-$ROW"
if [ -n "${SMOKE:-}" ]; then OUT="$MODEL_ROOT/smoke-dpo-$ROW"; fi

# the starting checkpoint and seed, from the configuration
START=$(python - "$REPO" "$ROW" <<'PY'
import os, sys, yaml
repo, row = sys.argv[1:3]
cfg = yaml.safe_load(open(os.path.join(repo, "configs", "default.yaml"), encoding="utf-8"))
start = ((cfg.get("dpo") or {}).get("starts") or {}).get(row)
if not start:
    sys.exit(f"ERROR: configs/default.yaml has no dpo.starts.{row}")
print(os.path.join(repo, start["model"]), start["seed"])
PY
)
read -r MODEL SEED <<< "$START"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "ERROR: dpo.starts.$ROW.seed=$SEED is not a number"; exit 1; }
[ -f "$MODEL/config.json" ] || { echo "ERROR: starting checkpoint $MODEL not found"; exit 1; }
[ -f "$TRUST_ALIGN/trust_align/dpo.py" ] || { echo "ERROR: $TRUST_ALIGN/trust_align/dpo.py not found - set TRUST_ALIGN"; exit 1; }
# the Trust-Align scripts we run must be those of the pinned commit (configs/default.yaml trust_align.commit)
python "$REPO/scripts/common/trust_align_pin.py" --repo "$TRUST_ALIGN" \
    trust_align/dpo.py trust_align/utils.py trust_align/training_configs/deepspeed_zero3.yaml
if [ ! -d "$DATA/train" ] || [ ! -d "$DATA/test" ]; then
    echo "ERROR: $DATA/train and $DATA/test not found - run scripts/dpo/dpo_pairs.py export first (with the datasets package, without --jsonl-only)"
    exit 1
fi
# the pairs must have passed the token check, for this checkpoint and these very files
python - "$DATA" "$MODEL" <<'PY'
import hashlib, json, os, sys
data, model = sys.argv[1:3]
path = os.path.join(data, "token_check.json")
if not os.path.isfile(path):
    sys.exit(f"ERROR: {path} not found - run scripts/train/check_dpo_data.py {os.path.basename(data)} first")
check = json.load(open(path, encoding="utf-8"))
if not check["ok"]:
    sys.exit(f"ERROR: {path}: the token check failed: " + "; ".join(check["problems"]))
if check["model"] != os.path.realpath(model):
    sys.exit(f"ERROR: {path} checked the tokenizer of {check['model']}, not of {os.path.realpath(model)}")
for name, digest in check["data"].items():
    if hashlib.sha256(open(os.path.join(data, name), "rb").read()).hexdigest() != digest:
        sys.exit(f"ERROR: {data}/{name} changed since the token check - run scripts/train/check_dpo_data.py again")
print(f"token check passed on {check['checked']}: {check['pairs']} pairs")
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
    -e "s|__SEED__|$SEED|" -e "s|__RUN_NAME__|llama3-8b-dpo-$ROW|" "$REPO/training/dpo.yaml" > "$OUT/train_config.yaml"
sed -e "s|^num_processes: .*|num_processes: $GPU_COUNT|" \
    "$TRUST_ALIGN/trust_align/training_configs/deepspeed_zero3.yaml" > "$OUT/accelerate.yaml"
if [ -n "${SMOKE:-}" ]; then
    sed -i -e "s|^max_steps: .*|max_steps: 4|" -e "s|^eval_steps: .*|eval_steps: 2|" \
        -e "s|^save_steps: .*|save_steps: 2|" -e "s|^logging_steps: .*|logging_steps: 1|" "$OUT/train_config.yaml"
fi
cp "$DATA/manifest.json" "$OUT/pairs_manifest.json"
cp "$DATA/token_check.json" "$OUT/"
{
    echo "version: dpo-$ROW${SMOKE:+ (smoke run: 4 steps)}"
    echo "data: $DATA"
    echo "start: $MODEL"
    echo "seed: $SEED"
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
    dpo.py "$OUT/train_config.yaml"

echo "finished: $(date)" >> "$OUT/run_info.txt"
kill $MONITOR 2> /dev/null || true
awk -F', *' -v gpus=",$TRAIN_GPUS," 'index(gpus, "," $1 ",") && $2 + 0 >= peak[$1] + 0 {peak[$1] = $2}
    END {for (g in peak) printf "peak memory used on GPU %s: %d MiB (nvidia-smi)\n", g, peak[g]}' \
    "$OUT/gpu_memory.csv" | sort | tee -a "$OUT/run_info.txt"
python - "$OUT" <<'PY'
import glob, json, os, sys
state = json.load(open(os.path.join(sys.argv[1], "trainer_state.json"), encoding="utf-8"))
evals = [e for e in state["log_history"] if "eval_loss" in e]
print("validation pairs by step (loss / reward accuracy / reward margin): " + ", ".join(
    f"{e['step']}: {e['eval_loss']:.3f} / {e.get('eval_rewards/accuracies', float('nan')):.3f} / "
    f"{e.get('eval_rewards/margins', float('nan')):.3f}" for e in evals))
print(f"{len(glob.glob(os.path.join(sys.argv[1], 'checkpoint-*')))} checkpoints kept; the one to evaluate is "
      "picked by generating on the validation split, not by these figures")
PY
