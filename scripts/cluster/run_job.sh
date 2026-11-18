#!/bin/bash
# Run the pipeline on a GPU node, directly in the terminal (no scheduler needed).
#
#   bash scripts/cluster/run_job.sh asqa --limit 200            # start vLLM, run, stop vLLM
#
# Stage 2 (three gates on a pilot set) uses the same launcher:
#   bash scripts/cluster/run_job.sh label --per-dataset 200 --output-dir outputs_pilot
# and so does Qwen's verdict on the candidate pairs of scripts/evaluation/eval_overlap.py (no NLI):
#   bash scripts/cluster/run_job.sh overlap --out-dir outputs_overlap
# and the gap pilot of scripts/evaluation/gap_pilot.py (Qwen and NLI):
#   bash scripts/cluster/run_job.sh gap --out-dir outputs_gap_pilot
# and the stability probes C and D of scripts/annotation/stability_probe.py (Qwen and NLI):
#   bash scripts/cluster/run_job.sh probe
# and what the gate costs at inference, scripts/evaluation/gate_cost.py gate (Qwen and NLI):
#   bash scripts/cluster/run_job.sh cost
# and experiment B's target answers with facts drawn at random, scripts/train/factshuffle.py build (Qwen and NLI):
#   bash scripts/cluster/run_job.sh factshuffle
# and its stricter arm, facts drawn only from the claims the fact gate passed (factshuffle.py build --pool supported):
#   bash scripts/cluster/run_job.sh supportshuffle
# and the same draws cited as evidence cites (factshuffle.py build --pool supported --cite support):
#   bash scripts/cluster/run_job.sh supportcite
#
# Debugging loop - load the model once and reuse it for every following run:
#   KEEP_VLLM=1 bash scripts/cluster/run_job.sh asqa --limit 200   # prints the port it used
#   PORT=8000   bash scripts/cluster/run_job.sh eli5 --limit 200   # reuses that server, starts in seconds
#   bash scripts/cluster/stop_vllm.sh                              # when finished
#
# Run it inside the environment that has vllm / torch / transformers.
# GPUs are picked automatically: among those with enough free memory, the idle
# ones first (on a shared node a GPU someone else is computing on halves our speed).
#   VLLM_GPUS=4 NLI_GPUS=5 GPU_UTIL=0.80   choose everything by hand
#   NLI_GPU_COUNT=2   more GPUs for the NLI models (rarely useful: vLLM is the other limit)
# QAMPARI needs no NLI GPU.
#
# Full runs - split the data over several independent vLLM + NLI pairs:
#   SHARDS=2 bash scripts/cluster/run_job.sh eli5 --output-dir outputs_full   # 2 x (1 + 1) = 4 GPUs
# Each shard logs to logs/shard-<dataset>-<i>.log and resumes on its own; when all
# are done their outputs are merged. Long runs: bash scripts/cluster/submit_pbs.sh ...
# vLLM log: logs/vllm-<port>.log

set -euo pipefail
DATASET=${1:?usage: run_job.sh <asqa|eli5|qampari|expertqa|label|overlap|gap|probe|cost|factshuffle|supportshuffle|supportcite> [arguments of atomic.run / atomic.label / eval_overlap.py judge]}
shift
# "label" runs stage 2 (atomic.label) instead of the stage-1 decomposition of a dataset;
# "overlap" runs `scripts/evaluation/eval_overlap.py judge`.
if [ "$DATASET" = label ]; then
    ENTRY=(-m atomic.label)
elif [ "$DATASET" = overlap ]; then
    ENTRY=(scripts/evaluation/eval_overlap.py judge)
elif [ "$DATASET" = gap ]; then
    ENTRY=(scripts/evaluation/gap_pilot.py run)
elif [ "$DATASET" = probe ]; then
    ENTRY=(scripts/annotation/stability_probe.py probe)
elif [ "$DATASET" = cost ]; then
    ENTRY=(scripts/evaluation/gate_cost.py gate)
elif [ "$DATASET" = factshuffle ]; then
    ENTRY=(scripts/train/factshuffle.py build)
elif [ "$DATASET" = supportshuffle ]; then
    ENTRY=(scripts/train/factshuffle.py build --pool supported)
elif [ "$DATASET" = supportcite ]; then
    ENTRY=(scripts/train/factshuffle.py build --pool supported --cite support)
else
    ENTRY=(-m atomic.run --dataset "$DATASET")
fi

MODEL=${MODEL:-/data/t_2014041/models/Qwen2.5-32B-Instruct}
SERVED_NAME=qwen2.5-32b-instruct
KEEP_VLLM=${KEEP_VLLM:-0}
VLLM_MIN_FREE_MIB=${VLLM_MIN_FREE_MIB:-90000}   # Qwen2.5-32B bf16: ~65 GB weights + KV cache
NLI_MIN_FREE_MIB=${NLI_MIN_FREE_MIB:-32000}     # T5-xxl bf16 (~23 GB) + DeBERTa + activations
HEADROOM_MIB=8000                                # left free on the vLLM GPU
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}            # prompt (with repair history) + up to 4096 output tokens
NLI_GPUS=${NLI_GPUS:-${NLI_GPU:-}}               # NLI_GPU: older name for a single GPU
NLI_GPU_COUNT=${NLI_GPU_COUNT:-1}
SHARDS=${SHARDS:-1}
if { [ "$DATASET" = label ] || [ "$DATASET" = overlap ] || [ "$DATASET" = gap ] || [ "$DATASET" = probe ] || [ "$DATASET" = cost ] || [ "$DATASET" = factshuffle ] || [ "$DATASET" = supportshuffle ] || [ "$DATASET" = supportcite ]; } && [ "$SHARDS" -gt 1 ]; then
    echo "ERROR: SHARDS is only for the stage-1 datasets; run '$DATASET' as a single job."; exit 1
fi
if [ "$DATASET" = qampari ] || [ "$DATASET" = overlap ]; then NLI_GPU_COUNT=0; NLI_GPUS=""; fi
if [ -n "$NLI_GPUS" ] && [ "$SHARDS" -eq 1 ]; then NLI_GPU_COUNT=$(awk -F, '{print NF}' <<< "$NLI_GPUS"); fi

cd "$(dirname "$0")/../.."
mkdir -p logs
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # make CUDA indices match nvidia-smi

command -v vllm > /dev/null || { echo "ERROR: 'vllm' not on PATH - activate the environment first"; exit 1; }
free_ports() {  # free_ports <count>: ports from 8000 that nothing is listening on
    python -c '
import socket, sys
found = []
for port in range(8000, 8200):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) != 0:
            found.append(str(port))
    if len(found) == int(sys.argv[1]):
        break
print(" ".join(found))' "$1"
}
if [ -z "${PORT:-}" ]; then PORT=$(free_ports 1); fi
VLLM_LOG="logs/vllm-$PORT.log"
PID_FILE="logs/vllm-$PORT.pid"
GPU_FILE="logs/vllm-$PORT.gpus"

# An explicitly given PORT that already serves our model is reused instead of started.
REUSE=0
if curl -s --noproxy '*' -o /dev/null "http://127.0.0.1:$PORT/v1/models"; then
    if curl -s --noproxy '*' "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$SERVED_NAME\""; then
        REUSE=1
    else
        echo "ERROR: port $PORT is in use by something that is not our vLLM. Set PORT=<free port>."; exit 1
    fi
fi

# "index free_mib total_mib util_pct"; utilisation is averaged over three samples
GPU_TABLE=$(for _ in 1 2 3; do
                nvidia-smi --query-gpu=index,memory.free,memory.total,utilization.gpu \
                    --format=csv,noheader,nounits
                sleep 1
            done | tr -d ' ' | awk -F, '
                {free[$1] = $2; total[$1] = $3; util[$1] += $4; n[$1]++}
                END {for (g in free) printf "%s %s %s %.0f\n", g, free[g], total[g], util[g] / n[g]}' \
            | sort -n)
gpu_field() {  # gpu_field <index> <column>
    awk -v gpu="$1" -v col="$2" '$1 == gpu {print $col}' <<< "$GPU_TABLE"
}
pick_gpus() {  # pick_gpus <count> <min_free_mib> <exclude,list>: idle first, then most free memory
    awk -v min="$2" -v used="$3" '
        BEGIN {split(used, u, ","); for (i in u) skip[u[i]] = 1}
        !($1 in skip) && $2 >= min {print $1, $2, int($4 / 10)}' <<< "$GPU_TABLE" \
        | sort -k3,3n -k2,2nr | head -n "$1" | awk '{print $1}' | paste -sd, -
}
echo "GPUs (free / total MiB, utilisation), $(nproc) CPU cores available:"
awk '{printf "  gpu %s: %6d / %d, %3d%%\n", $1, $2, $3, $4}' <<< "$GPU_TABLE"

if [ "$SHARDS" -gt 1 ]; then
    # One vLLM (+ NLI GPUs) per shard. GPUs and ports are fixed here, so that shards
    # starting together cannot pick the same ones. With SHARDS, VLLM_GPUS / NLI_GPUS
    # list the GPUs of all shards in order.
    count() { awk -F, '{print NF}' <<< "$1"; }
    VLLM_LIST=${VLLM_GPUS:-$(pick_gpus "$SHARDS" "$VLLM_MIN_FREE_MIB" "")}
    if [ "$(count "$VLLM_LIST")" -ne "$SHARDS" ]; then
        echo "ERROR: $SHARDS shards need $SHARDS GPUs with $VLLM_MIN_FREE_MIB MiB free for vLLM," \
             "got ${VLLM_LIST:-none}. Lower SHARDS."
        exit 1
    fi
    NLI_LIST=""
    if [ "$NLI_GPU_COUNT" -gt 0 ]; then
        NLI_LIST=${NLI_GPUS:-$(pick_gpus $((SHARDS * NLI_GPU_COUNT)) "$NLI_MIN_FREE_MIB" "$VLLM_LIST")}
        if [ "$(count "$NLI_LIST")" -ne $((SHARDS * NLI_GPU_COUNT)) ]; then
            echo "ERROR: $SHARDS shards need $((SHARDS * NLI_GPU_COUNT)) GPUs with $NLI_MIN_FREE_MIB MiB" \
                 "free for the NLI models, got ${NLI_LIST:-none}. Lower SHARDS."
            exit 1
        fi
    fi
    read -r -a PORTS <<< "$(free_ports "$SHARDS")"
    pids=()
    trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
    for ((i = 0; i < SHARDS; i++)); do
        vllm_gpu=$(cut -d, -f$((i + 1)) <<< "$VLLM_LIST")
        nli_gpus=""
        if [ "$NLI_GPU_COUNT" -gt 0 ]; then
            nli_gpus=$(cut -d, -f$((i * NLI_GPU_COUNT + 1))-$(((i + 1) * NLI_GPU_COUNT)) <<< "$NLI_LIST")
        fi
        log="logs/shard-$DATASET-$i.log"
        echo "shard $i/$SHARDS: vllm_gpu=$vllm_gpu nli_gpus=${nli_gpus:-none} port=${PORTS[$i]} log=$log"
        SHARDS=1 KEEP_VLLM=0 VLLM_GPUS=$vllm_gpu NLI_GPUS=$nli_gpus NLI_GPU= PORT=${PORTS[$i]} \
            bash "$0" "$DATASET" "$@" --shard "$i/$SHARDS" > "$log" 2>&1 &
        pids+=($!)
    done
    failed=0
    for ((i = 0; i < SHARDS; i++)); do
        status=0
        wait "${pids[$i]}" || status=$?
        if [ "$status" -eq 0 ]; then
            echo "[$(date +%H:%M:%S)] shard $i finished"
        else
            echo "[$(date +%H:%M:%S)] shard $i FAILED (exit $status), see logs/shard-$DATASET-$i.log"
            failed=1
        fi
    done
    trap - EXIT
    if [ "$failed" -ne 0 ]; then
        echo "Not merging. Finished work is checkpointed: run the same command again to resume."
        exit 1
    fi
    python -m atomic.run --dataset "$DATASET" "$@" --merge-shards "$SHARDS"
    exit
fi

if [ "$REUSE" -eq 1 ]; then
    VLLM_GPUS=$(cat "$GPU_FILE" 2> /dev/null || true)   # only to keep the NLI models off them
else
    VLLM_GPUS=${VLLM_GPUS:-$(pick_gpus 1 "$VLLM_MIN_FREE_MIB" "")}
    if [ -z "$VLLM_GPUS" ]; then
        echo "ERROR: no GPU has $VLLM_MIN_FREE_MIB MiB free for vLLM."
        echo "       Wait for a free GPU, or spread the model over two: VLLM_GPUS=a,b"
        exit 1
    fi
    TP_SIZE=$(awk -F, '{print NF}' <<< "$VLLM_GPUS")
    for gpu in ${VLLM_GPUS//,/ }; do
        free=$(gpu_field "$gpu" 2)
        if [ "$free" -lt "$VLLM_MIN_FREE_MIB" ] && [ "$TP_SIZE" -eq 1 ]; then
            echo "ERROR: GPU $gpu has only $free MiB free; vLLM needs about $VLLM_MIN_FREE_MIB MiB."
            exit 1
        fi
    done
fi

if [ "$NLI_GPU_COUNT" -gt 0 ]; then
    NLI_GPUS=${NLI_GPUS:-$(pick_gpus "$NLI_GPU_COUNT" "$NLI_MIN_FREE_MIB" "$VLLM_GPUS")}
    found=$(awk -F, '{print NF}' <<< "$NLI_GPUS")
    if [ "$found" -lt "$NLI_GPU_COUNT" ]; then
        echo "ERROR: wanted $NLI_GPU_COUNT GPU(s) with $NLI_MIN_FREE_MIB MiB free for the NLI models," \
             "found $found (${NLI_GPUS:-none}). Lower NLI_GPU_COUNT."
        exit 1
    fi
    for gpu in ${NLI_GPUS//,/ }; do
        free=$(gpu_field "$gpu" 2)
        if [ "${free:-0}" -lt "$NLI_MIN_FREE_MIB" ]; then
            echo "ERROR: GPU $gpu has only ${free:-0} MiB free; the NLI models need about $NLI_MIN_FREE_MIB MiB."
            exit 1
        fi
    done
fi

if [ "$REUSE" -eq 1 ]; then
    echo "host=$(hostname) reusing vLLM on port $PORT (gpus ${VLLM_GPUS:-unknown}), nli_gpus=${NLI_GPUS:-none}"
else
    # vLLM reserves GPU_UTIL x total memory and refuses to start if that is not free,
    # so derive it from the least-free GPU it will use.
    if [ -z "${GPU_UTIL:-}" ]; then
        GPU_UTIL=$(for gpu in ${VLLM_GPUS//,/ }; do
                       echo "$(gpu_field "$gpu" 2) $(gpu_field "$gpu" 3)"
                   done | awk -v headroom="$HEADROOM_MIB" '
                       {u = ($1 - headroom) / $2; if (NR == 1 || u < min) min = u}
                       END {if (min > 0.90) min = 0.90; printf "%.2f", min - 0.005}')
    fi
    echo "host=$(hostname) vllm_gpus=$VLLM_GPUS (tp=$TP_SIZE, util=$GPU_UTIL)" \
         "nli_gpus=${NLI_GPUS:-none} port=$PORT log=$VLLM_LOG"

    # KEEP_VLLM=1: own session, so the server survives this script. Otherwise it stays
    # in this job's session, where the scheduler can clean it up if the job is killed.
    detach=""
    if [ "$KEEP_VLLM" -eq 1 ]; then detach=setsid; fi
    CUDA_VISIBLE_DEVICES=$VLLM_GPUS $detach vllm serve "$MODEL" \
        --served-model-name "$SERVED_NAME" \
        --port "$PORT" \
        --tensor-parallel-size "$TP_SIZE" \
        --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization "$GPU_UTIL" \
        --enable-prefix-caching \
        > "$VLLM_LOG" 2>&1 < /dev/null &
    VLLM_PID=$!
    echo "$VLLM_PID" > "$PID_FILE"
    echo "$VLLM_GPUS" > "$GPU_FILE"
    stop_vllm() {
        kill "$VLLM_PID" 2>/dev/null || true
        for _ in $(seq 30); do                      # give it time to release the GPU
            kill -0 "$VLLM_PID" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$VLLM_PID" 2>/dev/null || true
        rm -f "$PID_FILE" "$GPU_FILE"
    }
    if [ "$KEEP_VLLM" -eq 1 ]; then
        trap 'echo; echo "vLLM left running. Reuse it:  PORT='"$PORT"' bash scripts/cluster/run_job.sh <dataset> ...   Stop it:  bash scripts/cluster/stop_vllm.sh"' EXIT
    else
        trap stop_vllm EXIT
    fi

    echo "waiting for vLLM (pid $VLLM_PID) ..."
    until curl -sf --noproxy '*' "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
        if ! kill -0 $VLLM_PID 2>/dev/null; then
            echo "ERROR: vLLM exited during startup. Last errors from $VLLM_LOG:"
            grep -E "Error|ERROR" "$VLLM_LOG" | tail -n 5 | cut -c1-400
            trap - EXIT; rm -f "$PID_FILE" "$GPU_FILE"
            exit 1
        fi
        sleep 10
    done
    echo "vLLM is ready"
fi

# replica_devices=all: T5 gets one copy on every NLI GPU (only those are visible here)
CUDA_VISIBLE_DEVICES=$NLI_GPUS python "${ENTRY[@]}" \
    --set llm.base_url="http://127.0.0.1:$PORT/v1" --set nli.replica_devices=all "$@"
