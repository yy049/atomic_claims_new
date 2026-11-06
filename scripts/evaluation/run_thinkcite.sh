#!/bin/bash
# Think&Cite's comparison row on the GPU node (C3-H200) without PBS: scripts/evaluation/thinkcite.py run in the
# background, detached from the terminal, the chunks of a stage shared out over N cards, two to a run
# (thinkcite.cards_per_run), its output in logs/thinkcite-<stage>-<timestamp>.out and each chunk's in
# outputs_thinkcite/<stage>/logs/.
#
#   bash scripts/evaluation/run_thinkcite.sh trial 4        # the first thinkcite.trial questions of each set, 2 runs
#   python scripts/evaluation/thinkcite.py estimate          # afterwards: card-days, failures, which stage the rule picks
#   bash scripts/evaluation/run_thinkcite.sh full 8          # or: partial 8
#
# Two environments, both found as scripts/common/find_env.sh finds them (nothing needs to be activated): the
# runner in CONDA_ENV_RUNNER (default trust_eval; it needs PyYAML) and Think&Cite's search in THINKCITE_ENV
# (default thinkcite: Python 3.12, vLLM 0.6.3.post1, scripts/evaluation/requirements-thinkcite.txt).
# Cards: THINKCITE_GPUS=2,3,6,7 names them (taken two at a time, in that order). Without it, the N with the most
# free memory, each with at least MIN_FREE_MIB free (default 90000: in float32 the first card of a run holds vLLM,
# GTR and the reward model, about 79 GiB, the second the reference model and TRUE, about 72 GiB; thinkcite.placement),
# are picked here at once (scripts/common/pick_gpus.sh). Sharing a card with another job is fine; it is slower.
# A run stopped half-way goes on where it left off: questions already answered are skipped.
# Follow a run: tail -f <its output>   Stop it: kill -- -<pid>

set -euo pipefail
[ $# -ge 1 ] || { echo "usage: run_thinkcite.sh <trial|full|partial> [number of cards, even, default 4]"; exit 1; }
STAGE=$1
N=${2:-4}
case "$STAGE" in trial|full|partial) ;;
    *) echo "ERROR: the first argument is trial, full or partial, not $STAGE"; exit 1;; esac
[ $((N % 2)) -eq 0 ] || { echo "ERROR: a run takes two cards; give an even number, not $N"; exit 1; }
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
unset ENV_BIN                                     # two environments: each looked up by name
CONDA_ENV=${THINKCITE_ENV:-thinkcite}
source scripts/common/find_env.sh
THINKCITE_BIN=$ENV_BIN
"$THINKCITE_BIN/python" -c "import sys, vllm; sys.exit(sys.version_info < (3, 12) or vllm.__version__ != '0.6.3.post1')" 2> /dev/null \
    || { echo "ERROR: no Python 3.12 with vLLM 0.6.3.post1 in $THINKCITE_BIN on $(hostname) - set THINKCITE_ENV (scripts/evaluation/requirements-thinkcite.txt)"; exit 1; }
unset ENV_BIN
CONDA_ENV=${CONDA_ENV_RUNNER:-trust_eval}
source scripts/common/find_env.sh
"$ENV_BIN/python" -c "import yaml" 2> /dev/null \
    || { echo "ERROR: no PyYAML in $ENV_BIN on $(hostname) - set CONDA_ENV_RUNNER"; exit 1; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # make CUDA indices match nvidia-smi
MIN_FREE_MIB=${MIN_FREE_MIB:-90000}
source scripts/common/pick_gpus.sh
if [ -n "${THINKCITE_GPUS:-}" ]; then
    GPUS=$(tr -d ' ' <<< "$THINKCITE_GPUS")
else
    GPUS=$(gpus_now | pick_gpus "$N")
fi
if [ "$(tr ',' '\n' <<< "$GPUS" | grep -c .)" -ne "$N" ]; then
    echo "ERROR: need $N GPUs with $MIN_FREE_MIB MiB free; got '$GPUS'"
    nvidia-smi
    exit 1
fi

mkdir -p logs
OUT="logs/thinkcite-$STAGE-$(date +%Y%m%d-%H%M%S).out"
echo "run on $(hostname) at $(date), GPUs $GPUS, runner $ENV_BIN, Think&Cite $THINKCITE_BIN," \
     "atomic_claims $(git rev-parse --short HEAD 2> /dev/null || echo '?')" > "$OUT"
# setsid: a session of its own, so logging out does not stop it and kill -- -<pid> stops all of it
setsid "$ENV_BIN/python" scripts/evaluation/thinkcite.py run --stage "$STAGE" --gpus "$GPUS" \
    --python "$THINKCITE_BIN/python" >> "$OUT" 2>&1 < /dev/null &
echo "Think&Cite $STAGE: pid $!, GPUs $GPUS, output $OUT"
echo "follow: tail -f $OUT"
