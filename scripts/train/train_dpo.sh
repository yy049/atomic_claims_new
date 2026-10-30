#!/bin/bash
# DPO of one of our SFT checkpoints on its preference pairs (step 18), with Trust-Align's own DPO
# script and hyperparameters (configuration: training/dpo.yaml). On a GPU node, inside the
# environment Trust-Align trains with (trust_align: accelerate, alignment-handbook, trl 0.11.1):
#
#   bash scripts/train/train_dpo.sh evidence-s42     # a starting point of configs/default.yaml dpo.starts:
#   bash scripts/train/train_dpo.sh align-s43        # its SFT checkpoint and its seed (and, optionally, the
#                                                    # pairs' directory, the batch and the checkpoint interval)
#
# Long runs go through PBS (TASK=dpo bash scripts/train/submit_train.sh evidence-s42), or run in the
# background on the GPU node without PBS (TASK=dpo bash scripts/train/run_train.sh evidence-s42 align-s42).
# Reads <DATA_ROOT>/<data>/{train,test} (scripts/dpo/dpo_pairs.py export; <data> is the starting point's
# `data`, else its name), which must have passed scripts/train/check_dpo_data.py (token_check.json there,
# for this checkpoint and these files), and writes the model to <MODEL_ROOT>/dpo-<row>/, with an evaluation
# and a checkpoint every 20 steps, or every `checkpoint_every` (about 16 GB each, all kept: the one to
# evaluate is picked by generating on the validation split, step 14b, or as the plan doc says). The pairs' manifest
# and token check are copied there; peak GPU memory as nvidia-smi sees it goes to gpu_memory.csv.
# SMOKE=1 runs 4 optimiser steps with an evaluation and a checkpoint every 2, into
# <MODEL_ROOT>/smoke-dpo-<row>/ (replaced by the next smoke run).
# EVAL_ONLY="name=path name=path ..." trains nothing: for each model in turn, dpo.py runs with learning rate 0
# for one step and its final evaluation gives that model's mean log-probabilities of <row>'s test pairs
# (policy and reference the same model), in <MODEL_ROOT>/dpo-eval-<row>/<name>/eval_results.json; the saved
# weights are deleted. A model with results already is skipped. No token check: the run changes nothing,
# and scripts/train/ta_lineage.py fingerprint checks the figures against the DPO logs (plan §32, 10-29).
# Settings (environment variables):
#   TRUST_ALIGN=/data/t_2014041/25_yy/projects/trust-align
#   DATA_ROOT=<repo>/outputs_dpo/data  MODEL_ROOT=<repo>/outputs_models
#   GPU_COUNT=2 PER_DEVICE=2          gradient accumulation = the starting point's batch (its `batch`, else
#                                     Trust-Align's 64 = 2 GPUs x 2 x 16) / (GPU_COUNT x PER_DEVICE), so the batch
#                                     is the same on any number of GPUs; BATCH, if set, must be that batch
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
source "$REPO/scripts/common/pick_gpus.sh"          # gpus_now, pick_gpus, MIN_FREE_MIB
OUT="$MODEL_ROOT/dpo-$ROW"
if [ -n "${SMOKE:-}" ]; then OUT="$MODEL_ROOT/smoke-dpo-$ROW"; fi

# the starting checkpoint, seed, pairs, batch and checkpoint interval ("-": dpo.yaml's), from the configuration
START=$(python - "$REPO" "$ROW" <<'PY'
import os, sys, yaml
repo, row = sys.argv[1:3]
cfg = yaml.safe_load(open(os.path.join(repo, "configs", "default.yaml"), encoding="utf-8"))
start = ((cfg.get("dpo") or {}).get("starts") or {}).get(row)
if not start:
    sys.exit(f"ERROR: configs/default.yaml has no dpo.starts.{row}")
print(os.path.join(repo, start["model"]), start["seed"], start.get("data", row), start.get("batch", 64),
      start.get("checkpoint_every", "-"))
PY
)
read -r MODEL SEED PAIRS START_BATCH EVERY <<< "$START"
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo "ERROR: dpo.starts.$ROW.seed=$SEED is not a number"; exit 1; }
[[ "$START_BATCH" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: dpo.starts.$ROW.batch=$START_BATCH is not a number"; exit 1; }
[[ "$EVERY" = - || "$EVERY" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: dpo.starts.$ROW.checkpoint_every=$EVERY is not a number"; exit 1; }
if [ -n "${BATCH:-}" ] && [ "$BATCH" != "$START_BATCH" ]; then
    echo "ERROR: BATCH=$BATCH, but the batch of dpo.starts.$ROW is $START_BATCH - unset BATCH"
    exit 1
fi
BATCH=$START_BATCH
DATA="$DATA_ROOT/$PAIRS"
[ -f "$MODEL/config.json" ] || { echo "ERROR: starting checkpoint $MODEL not found"; exit 1; }
[ -f "$TRUST_ALIGN/trust_align/dpo.py" ] || { echo "ERROR: $TRUST_ALIGN/trust_align/dpo.py not found - set TRUST_ALIGN"; exit 1; }
# the Trust-Align scripts we run must be those of the pinned commit (configs/default.yaml trust_align.commit)
python "$REPO/scripts/common/trust_align_pin.py" --repo "$TRUST_ALIGN" \
    trust_align/dpo.py trust_align/utils.py trust_align/training_configs/deepspeed_zero3.yaml
if [ ! -d "$DATA/train" ] || [ ! -d "$DATA/test" ]; then
    echo "ERROR: $DATA/train and $DATA/test not found - run scripts/dpo/dpo_pairs.py export first (with the datasets package, without --jsonl-only)"
    exit 1
fi
EVAL_MODELS=()
if [ -n "${EVAL_ONLY:-}" ]; then
    [ -z "${SMOKE:-}" ] || { echo "ERROR: EVAL_ONLY and SMOKE together"; exit 1; }
    for ITEM in $EVAL_ONLY; do
        NAME=${ITEM%%=*}
        WHERE=${ITEM#*=}
        if [[ "$ITEM" != *=* ]] || ! [[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
            echo "ERROR: EVAL_ONLY: '$ITEM' is not name=path (the name: letters, digits, . _ -)"
            exit 1
        fi
        [[ "$WHERE" = /* ]] || WHERE="$REPO/$WHERE"
        [ -f "$WHERE/config.json" ] || { echo "ERROR: EVAL_ONLY: model $WHERE not found"; exit 1; }
        EVAL_MODELS+=("$NAME=$WHERE")
    done
    [ ${#EVAL_MODELS[@]} -gt 0 ] || { echo "ERROR: EVAL_ONLY names no model"; exit 1; }
fi
# the pairs must have passed the token check, for this checkpoint and these very files
[ -n "${EVAL_ONLY:-}" ] || python - "$DATA" "$MODEL" <<'PY'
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
if [ -e "$OUT" ] && [ -z "${SMOKE:-}" ] && [ -z "${EVAL_ONLY:-}" ]; then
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

# one run of dpo.py from $MODEL into $OUT (EVAL_ONLY: learning rate 0, one step, its final evaluation)
run_dpo() {
    mkdir -p "$OUT"
    sed -e "s|__MODEL__|$MODEL|" -e "s|__DATA__|$DATA|" -e "s|__OUTPUT__|$OUT|" \
        -e "s|__PER_DEVICE__|$PER_DEVICE|" -e "s|__ACCUMULATION__|$ACCUMULATION|" \
        -e "s|__SEED__|$SEED|" -e "s|__RUN_NAME__|llama3-8b-dpo-$ROW|" "$REPO/training/dpo.yaml" > "$OUT/train_config.yaml"
    if [ "$EVERY" != - ]; then
        sed -i -e "s|^eval_steps: .*|eval_steps: $EVERY|" -e "s|^save_steps: .*|save_steps: $EVERY|" "$OUT/train_config.yaml"
    fi
    sed -e "s|^num_processes: .*|num_processes: $GPU_COUNT|" \
        "$TRUST_ALIGN/trust_align/training_configs/deepspeed_zero3.yaml" > "$OUT/accelerate.yaml"
    if [ -n "${SMOKE:-}" ]; then
        sed -i -e "s|^max_steps: .*|max_steps: 4|" -e "s|^eval_steps: .*|eval_steps: 2|" \
            -e "s|^save_steps: .*|save_steps: 2|" -e "s|^logging_steps: .*|logging_steps: 1|" "$OUT/train_config.yaml"
    fi
    if [ -n "${EVAL_ONLY:-}" ]; then
        sed -i -e "s|^learning_rate: .*|learning_rate: 0.0|" -e "s|^max_steps: .*|max_steps: 1|" \
            -e "s|^eval_strategy: .*|eval_strategy: \"no\"|" -e "s|^save_strategy: .*|save_strategy: \"no\"|" "$OUT/train_config.yaml"
    fi
    cp "$DATA/manifest.json" "$OUT/pairs_manifest.json"
    cp "$DATA/token_check.json" "$OUT/"
    {
        echo "version: $VERSION"
        echo "data: $DATA"
        echo "start: $MODEL"
        echo "seed: $SEED"
        echo "gpus: $TRAIN_GPUS on $(hostname); batch $GPU_COUNT x $PER_DEVICE x $ACCUMULATION = $BATCH"
        echo "evaluation and checkpoint every $(sed -n 's/^save_steps: //p' "$OUT/train_config.yaml") steps"
        echo "atomic_claims: $(git -C "$REPO" rev-parse HEAD 2> /dev/null || echo '?')"
        echo "trust-align: $(git -C "$TRUST_ALIGN" rev-parse HEAD 2> /dev/null || echo '?')"
        echo "started: $(date)"
    } > "$OUT/run_info.txt"
    cat "$OUT/run_info.txt"

    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 10 > "$OUT/gpu_memory.csv" 2> /dev/null &
    MONITOR=$!
    trap 'kill $MONITOR 2> /dev/null || true' EXIT

    (cd "$TRUST_ALIGN/trust_align"
     CUDA_VISIBLE_DEVICES=$TRAIN_GPUS ACCELERATE_LOG_LEVEL=info accelerate launch \
         --main_process_port "$PORT" --config_file "$OUT/accelerate.yaml" \
         dpo.py "$OUT/train_config.yaml")

    echo "finished: $(date)" >> "$OUT/run_info.txt"
    kill $MONITOR 2> /dev/null || true
    awk -F', *' -v gpus=",$TRAIN_GPUS," 'index(gpus, "," $1 ",") && $2 + 0 >= peak[$1] + 0 {peak[$1] = $2}
        END {for (g in peak) printf "peak memory used on GPU %s: %d MiB (nvidia-smi)\n", g, peak[g]}' \
        "$OUT/gpu_memory.csv" | sort | tee -a "$OUT/run_info.txt"
}

if [ -n "${EVAL_ONLY:-}" ]; then
    for ITEM in "${EVAL_MODELS[@]}"; do
        NAME=${ITEM%%=*}
        MODEL=${ITEM#*=}
        OUT="$MODEL_ROOT/dpo-eval-$ROW/$NAME"
        if [ -f "$OUT/eval_results.json" ]; then
            echo "$NAME: done before ($OUT/eval_results.json), skipped"
            continue
        fi
        rm -rf "$OUT"                                # an eval-only run of this model that stopped: nothing kept
        VERSION="dpo-eval-$ROW/$NAME (eval only: learning rate 0, one step)"
        run_dpo
        rm -f "$OUT"/*.safetensors "$OUT"/model.safetensors.index.json
        python - "$OUT" "$NAME" <<'PY'
import json, os, sys
e = json.load(open(os.path.join(sys.argv[1], "eval_results.json"), encoding="utf-8"))
print(f"{sys.argv[2]}: validation pairs' mean log-probability chosen {e['eval_logps/chosen']:.3f}, "
      f"rejected {e['eval_logps/rejected']:.3f} (rewards {e['eval_rewards/chosen']:.4f} / {e['eval_rewards/rejected']:.4f}, should be 0)")
PY
    done
    exit 0
fi

if [ -n "${SMOKE:-}" ]; then rm -rf "$OUT"; fi       # only smoke runs write there
VERSION="dpo-$ROW${SMOKE:+ (smoke run: 4 steps)}"
run_dpo
python - "$OUT" <<'PY'
import glob, json, os, sys
state = json.load(open(os.path.join(sys.argv[1], "trainer_state.json"), encoding="utf-8"))
evals = [e for e in state["log_history"] if "eval_loss" in e]
print("validation pairs by step (loss / reward accuracy / reward margin): " + ", ".join(
    f"{e['step']}: {e['eval_loss']:.3f} / {e.get('eval_rewards/accuracies', float('nan')):.3f} / "
    f"{e.get('eval_rewards/margins', float('nan')):.3f}" for e in evals))
print(f"{len(glob.glob(os.path.join(sys.argv[1], 'checkpoint-*')))} checkpoints kept; the one to evaluate is "
      "picked as the plan doc says for this starting point (step 14b: by generating on the validation split), "
      "not by these figures")
PY
