#!/usr/bin/env bash
#
# Reproduce the depth-6, 243,531,776-token experiment locally on an RX 9070.
#
# Usage:
#   ./run_rx9070_d6.sh baseline
#   ./run_rx9070_d6.sh spiking train
#   ./run_rx9070_d6.sh spiking eval
#   ./run_rx9070_d6.sh adaptive all
#   ./run_rx9070_d6.sh matrix_ss train
#
set -euo pipefail

VARIANT="${1:-}"
PHASE="${2:-all}"

case "$VARIANT" in
    baseline|spiking|stochastic|both|adaptive|matrix_ss|matrix_ss_v5|matrix_ss_v5_rms) ;;
    *)
        echo "Usage: $0 baseline|spiking|stochastic|both|adaptive|matrix_ss|matrix_ss_v5|matrix_ss_v5_rms [train|eval|all]" >&2
        exit 2
        ;;
esac

case "$PHASE" in
    train|eval|all) ;;
    *)
        echo "Unknown phase: $PHASE (expected train, eval, or all)" >&2
        exit 2
        ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${STOCHASTIC_VENV:-$HOME/.venvs/stochastic-rocm}"
MODEL_TAG="${STOCHASTIC_MODEL_TAG:-rx9070-d6-$VARIANT}"

if [[ ! -x "$VENV_PATH/bin/python" ]]; then
    echo "Missing ROCm environment: $VENV_PATH" >&2
    echo "Run setup_rocm_wsl.sh first." >&2
    exit 1
fi

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/nanochat"
export PYTHONUNBUFFERED=1
if [[ "$VARIANT" == matrix_ss* ]]; then
    # LIF(current expectation) is not the expected response of a nonlinear
    # stochastic neuron. Evaluate in the stochastic mode used for training.
    export MATRIX_SS_STOCHASTIC_EVAL="${MATRIX_SS_STOCHASTIC_EVAL:-1}"
fi

if [[ "$PHASE" == "train" || "$PHASE" == "all" ]]; then
    "$VENV_PATH/bin/python" -m experiments.train \
        --variant="$VARIANT" \
        --depth=6 \
        --max-seq-len=2048 \
        --window-pattern=L \
        --device-batch-size=16 \
        --total-batch-size=262144 \
        --num-iterations=929 \
        --eval-every=-1 \
        --core-metric-every=-1 \
        --sample-every=-1 \
        --save-every=-1 \
        --run=dummy \
        --model-tag="$MODEL_TAG"

    # ROCm on WSL can release HSA allocations asynchronously when the training
    # process exits. Give it a moment before a new process compiles eval kernels.
    if [[ "$PHASE" == "all" ]]; then
        sleep 5
    fi
fi

if [[ "$PHASE" == "eval" || "$PHASE" == "all" ]]; then
    "$VENV_PATH/bin/python" -m experiments.eval \
        --variant="$VARIANT" \
        --model-tag="$MODEL_TAG" \
        --device-batch-size=16 \
        --eval=core,bpb \
        --max-per-task=500 \
        --split-tokens=20971520
fi
