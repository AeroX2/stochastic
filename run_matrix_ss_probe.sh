#!/usr/bin/env bash
# Short apples-to-apples probe for the matrix stochastic-spiking model.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="${STOCHASTIC_VENV:-$HOME/.venvs/stochastic-rocm}"
VARIANT="${STOCHASTIC_VARIANT:-matrix_ss_v5}"
MODEL_TAG="${STOCHASTIC_MODEL_TAG:-rx9070-d6-matrix-ss-probe-v5}"

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/nanochat"
export PYTHONUNBUFFERED=1

"$VENV_PATH/bin/python" -m experiments.train \
    --variant="$VARIANT" \
    --depth=6 \
    --max-seq-len=2048 \
    --window-pattern=L \
    --device-batch-size=16 \
    --total-batch-size=262144 \
    --num-iterations=200 \
    --eval-every=-1 \
    --core-metric-every=-1 \
    --sample-every=-1 \
    --save-every=-1 \
    --run=dummy \
    --model-tag="$MODEL_TAG"
