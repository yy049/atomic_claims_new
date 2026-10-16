# Sourced by the training scripts (train_sft.sh, run_train.sh): how they read and pick GPUs.
#   gpus_now      one line "index,free MiB,utilisation %" per GPU, from nvidia-smi
#   pick_gpus N   from such lines on stdin, the N GPUs with the most free memory, each with at least
#                 MIN_FREE_MIB free (default 120000: the smoke run peaked at 106,187 and 117,435 MiB;
#                 the less busy one on a tie), as "a,b"; fewer when not enough GPUs qualify
MIN_FREE_MIB=${MIN_FREE_MIB:-120000}
gpus_now() {
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ' '
}
pick_gpus() {
    awk -F, -v min="$MIN_FREE_MIB" '$2 >= min {print $1, $2, $3}' | sort -k2,2nr -k3,3n \
        | head -n "$1" | awk '{print $1}' | paste -sd, -
}
