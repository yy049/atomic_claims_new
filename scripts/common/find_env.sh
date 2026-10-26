# Sourced by the training scripts (submit_train.sh, its job scripts, check_train_env.sh): unless
# ENV_BIN is already set, set it to the bin directory of the conda environment CONDA_ENV (default
# trust_align) - the prefix `conda env list` gives, else ~/.conda/envs/$CONDA_ENV.
# The answer depends on the machine: the host jobs are submitted from need not see the environment
# the GPU node has, so a training job looks it up again on the node.
# An ENV_BIN this file found for another CONDA_ENV (an interactive shell that sourced it for
# trust_eval earlier and now for trust_align) is looked up again; one set by hand is kept.
CONDA_ENV=${CONDA_ENV:-trust_align}
if [ -n "${ENV_BIN:-}" ] && [ "$ENV_BIN" = "${_FIND_ENV_BIN:-}" ] && [ "$CONDA_ENV" != "${_FIND_ENV_FOR:-}" ]; then
    unset ENV_BIN
fi
if [ -z "${ENV_BIN:-}" ]; then
    _prefix=""
    if command -v conda > /dev/null; then
        _prefix=$(conda env list 2> /dev/null | awk -v name="$CONDA_ENV" '$1 == name {print $NF}')
    fi
    ENV_BIN="${_prefix:-$HOME/.conda/envs/$CONDA_ENV}/bin"
    _FIND_ENV_BIN=$ENV_BIN _FIND_ENV_FOR=$CONDA_ENV
    unset _prefix
fi
