#!/usr/bin/env bash
#
# Depth-6, 243,531,776-token reproduction on the local Radeon VII (gfx906).
#
# The gfx906 build of PyTorch has no working Triton/Inductor backend, so
# torch.compile is disabled and the model runs in fp32 (native bf16 is emulated
# and slower than fp32 on Vega 20).
#
# Usage:
#   ./run_gfx906_d6.sh baseline
#   ./run_gfx906_d6.sh adaptive train
#   ./run_gfx906_d6.sh matrix_ss_v5 eval
#   STOCHASTIC_ITER=20 ./run_gfx906_d6.sh baseline train   # quick timing run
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
VENV_PATH="${STOCHASTIC_VENV:-$HOME/.venvs/stochastic}"
if [[ "$VARIANT" == "adaptive" && "${ADAPTIVE_ALL_BLOCKS:-0}" == "1" ]]; then
    DEFAULT_TAG="gfx906-d6-adaptive-all"
else
    DEFAULT_TAG="gfx906-d6-$VARIANT"
fi
MODEL_TAG="${STOCHASTIC_MODEL_TAG:-$DEFAULT_TAG}"
ITER="${STOCHASTIC_ITER:-929}"
DEVICE_BATCH="${STOCHASTIC_DEVICE_BATCH:-4}"

if [[ ! -x "$VENV_PATH/bin/python" ]]; then
    echo "Missing ROCm environment: $VENV_PATH" >&2
    exit 1
fi

cd "$REPO_ROOT"
# The TheRock gfx906 wheels provide their own HSA/ROCm runtime; stale overrides
# from the machine-wide shell would point torch at the wrong libraries.
unset ROCM_PATH HIP_PATH HSA_OVERRIDE_GFX_VERSION || true
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/nanochat"
export PYTHONUNBUFFERED=1
export NANOCHAT_DTYPE="${NANOCHAT_DTYPE:-float32}"
export TORCHDYNAMO_DISABLE=1
export STOCHASTIC_NO_COMPILE=1
# NOTE: expandable_segments:True deadlocks the gfx906 HSA runtime, leave it off.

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
        --device-batch-size="$DEVICE_BATCH" \
        --total-batch-size=262144 \
        --num-iterations="$ITER" \
        --eval-every=-1 \
        --core-metric-every=-1 \
        --sample-every=-1 \
        --save-every=-1 \
        --run=dummy \
        --model-tag="$MODEL_TAG"
fi

if [[ "$PHASE" == "eval" || "$PHASE" == "all" ]]; then
    "$VENV_PATH/bin/python" -m experiments.eval \
        --variant="$VARIANT" \
        --model-tag="$MODEL_TAG" \
        --device-batch-size="$DEVICE_BATCH" \
        --eval=core,bpb \
        --max-per-task=500 \
        --split-tokens=20971520
fi
