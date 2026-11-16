#!/bin/bash
# Step 15 on the GPU node (C3-H200) without PBS: scripts/evaluation/trust_score.py generate or score for every
# row in the background, detached from the terminal (it goes on after you log out), one GPU per
# row, with its output in logs/trust-<generate|score|auroc|sc-sample|sc-ptrue>-<row>-<timestamp>.out. auroc runs
# scripts/evaluation/refusal_auroc.py score (the refusal's log probability, for the AUROC; as generate for the GPUs);
# sc-sample and sc-ptrue run scripts/evaluation/sufficient_context.py sample / ptrue for a start row of
# Sufficient Context (20 more answers per question; P(True) of each, both raters one after the other). probe runs
# scripts/evaluation/evidence_probe.py generate (experiment C: the row on both probes' sets, at posthoc.run).
#
#   bash scripts/evaluation/run_trust_score.sh generate base align evidence trustalign align-seed43 evidence-seed43
#   TEMPERATURE=0.1 SEEDS=42 bash scripts/evaluation/run_trust_score.sh generate trustalign evidence align
#   bash scripts/evaluation/run_trust_score.sh score base align evidence trustalign align-seed43 evidence-seed43
#   bash scripts/evaluation/run_trust_score.sh auroc align evidence trustalign
#   bash scripts/evaluation/run_trust_score.sh sc-sample dpo-evidence dpo-evidence-seed43 trustalign
#   bash scripts/evaluation/run_trust_score.sh probe evidence align evidence-seed43 align-seed43
#   python scripts/evaluation/trust_score.py report             # afterwards, anywhere (the results are small)
#
# generate runs every seed of the row (trust.seeds, or SEEDS="42 43") at trust.temperature (or
# TEMPERATURE); score scores every generated file of the row not scored yet, at any temperature.
# The environment must have vLLM and trust_eval: CONDA_ENV (default trust_eval) or
# ENV_BIN=/path/to/env/bin, found as scripts/common/find_env.sh finds it: nothing needs to be activated.
# GPUs: TRUST_GPUS=4,5 names one per row, in the order of the rows. Without it, the GPUs with the
# most free memory, each with at least MIN_FREE_MIB free (default 80000 for generate: vLLM takes
# trust.gpu_memory_utilization = 0.5 of an H200; 40000 for score: TRUE, T5-11B in bf16, takes
# about 23 GB), are picked here at once (scripts/common/pick_gpus.sh).
# A run stopped half-way goes on where it left off: files already there are skipped.
# Follow a run: tail -f <its output>   Stop it: kill -- -<pid>

set -euo pipefail
[ $# -ge 2 ] || { echo "usage: run_trust_score.sh <generate|score|auroc|sc-sample|sc-ptrue|probe> <row> [more rows]"; exit 1; }
MODE=$1
shift
case "$MODE" in generate|score|auroc|sc-sample|sc-ptrue|probe) ;;
    *) echo "ERROR: the first argument is generate, score, auroc, sc-sample, sc-ptrue or probe, not $MODE"; exit 1;; esac
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
CONDA_ENV=${CONDA_ENV:-trust_eval}
source scripts/common/find_env.sh
"$ENV_BIN/python" -c "import vllm, trust_eval" 2> /dev/null \
    || { echo "ERROR: no vllm or trust_eval in $ENV_BIN on $(hostname) - set CONDA_ENV or ENV_BIN=/path/to/env/bin"; exit 1; }
export PATH="$ENV_BIN:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # make CUDA indices match nvidia-smi
if [ "$MODE" = score ]; then MIN_FREE_MIB=${MIN_FREE_MIB:-40000}; else MIN_FREE_MIB=${MIN_FREE_MIB:-80000}; fi
source scripts/common/pick_gpus.sh
if [ -n "${TRUST_GPUS:-}" ]; then
    GPUS=$(tr -d ' ' <<< "$TRUST_GPUS")
else
    GPUS=$(gpus_now | pick_gpus "$#")
fi
if [ "$(tr ',' '\n' <<< "$GPUS" | grep -c .)" -ne "$#" ]; then
    echo "ERROR: need $# GPUs with $MIN_FREE_MIB MiB free, one for each of: $*; got '$GPUS'"
    nvidia-smi
    exit 1
fi
EXTRA=()
if [ "$MODE" = generate ]; then
    if [ -n "${TEMPERATURE:-}" ]; then EXTRA+=(--temperature "$TEMPERATURE"); fi
    # shellcheck disable=SC2206
    if [ -n "${SEEDS:-}" ]; then EXTRA+=(--seeds ${SEEDS//,/ }); fi
fi

mkdir -p logs
STAMP=$(date +%Y%m%d-%H%M%S)
i=0
for ROW in "$@"; do
    i=$((i + 1))
    GPU=$(cut -d, -f"$i" <<< "$GPUS")
    OUT="logs/trust-$MODE-$ROW-$STAMP.out"
    echo "run on $(hostname) at $(date), GPU $GPU, environment $ENV_BIN," \
         "atomic_claims $(git rev-parse --short HEAD 2> /dev/null || echo '?')" > "$OUT"
    # setsid: a session of its own, so logging out does not stop it and kill -- -<pid> stops all of it
    if [ "$MODE" = auroc ]; then
        COMMAND=(scripts/evaluation/refusal_auroc.py score "$ROW")
    elif [ "$MODE" = sc-sample ] || [ "$MODE" = sc-ptrue ]; then
        COMMAND=(scripts/evaluation/sufficient_context.py "${MODE#sc-}" "$ROW")
    elif [ "$MODE" = probe ]; then
        COMMAND=(scripts/evaluation/evidence_probe.py generate "$ROW")
    else
        COMMAND=(scripts/evaluation/trust_score.py "$MODE" "$ROW" ${EXTRA[@]+"${EXTRA[@]}"})
    fi
    CUDA_VISIBLE_DEVICES=$GPU setsid python "${COMMAND[@]}" >> "$OUT" 2>&1 < /dev/null &
    echo "$ROW: pid $!, GPU $GPU, output $OUT"
done
echo "follow: tail -f logs/trust-$MODE-*-$STAMP.out"
