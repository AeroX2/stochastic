# Experiments: Spiking and Stochastic GPT Variants

Model variants for testing the hypothesis that **spiking + stochastic computing** can speed up LLM training and inference:

| Variant | Flag | What changes |
|--------|------|----------------|
| **Spiking only** | `--variant=spiking` | MLP uses a spiking activation (binary/ternary + surrogate gradient) instead of ReLU². |
| **Stochastic only** | `--variant=stochastic` | MLP uses `StochasticLinear` (input mapped to [0,1] unipolar) instead of standard Linear. |
| **Both** | `--variant=both` | MLP uses `StochasticLinear` + spiking activation. |
| **Adaptive spikes** | `--variant=adaptive` | Every third MLP uses a learned hard spike gate over ReLU² while retaining the baseline 4× width. |
| **Matrix stochastic + LIF** | `--variant=matrix_ss` | Every third MLP uses matrix-native bipolar bitstream moments, four antithetic stochastic current chunks, and a learned multi-step LIF neuron. |
| **Sparse-outlier stochastic + LIF (V5)** | `--variant=matrix_ss_v5` | Splits each stochastic matrix into a clipped bitstream bulk and the largest 20% of weights as a sparse deterministic excess lane. |
| **RMS-clipped stochastic + LIF (V5.1)** | `--variant=matrix_ss_v5_rms` | Uses a fixed 1.2× row-RMS clipping threshold instead of exact top-k routing. |
| **Baseline** | `--variant=baseline` | Unchanged nanochat GPT. |

Attention, embeddings, and the rest of the architecture are the same as nanochat.

## Layout

- **`layers/`** – Shared building blocks:
  - `spiking.py`: `SpikingActivation` (LIF-style threshold + surrogate gradient).
  - `stochastic.py`: `StochasticLinear` (sigmoid input, differentiable).
  - `adaptive_spiking.py`: magnitude-preserving hard spike gate with a sigmoid straight-through estimator.
  - `matrix_stochastic.py`: bipolar-bitstream mean and finite-stream variance using GEMMs/reductions.
  - `stochastic_lif.py`: multi-step leak, threshold, spike, and hard-reset dynamics.
- **`models/`** – Model definitions:
  - `gpt_spiking.py`: `GPTSpiking`, `SpikingMLP`, `SpikingBlock`.
  - `gpt_stochastic.py`: `GPTStochastic`, `StochasticMLP`, `StochasticBlock`.
  - `gpt_spiking_stochastic.py`: `GPTSpikingStochastic`, `SpikingStochasticMLP`, `SpikingStochasticBlock`.
  - `gpt_adaptive.py`: parameter-matched `GPTAdaptiveSpiking`.
  - `gpt_matrix_ss.py`: parameter-matched matrix-stochastic/LIF hybrid.
- **`train.py`** – Entrypoint: selects the variant, patches `nanochat.gpt.GPT`, then runs nanochat’s `base_train`.

## How to run

From the **stochastic** repo root (parent of `nanochat` and `experiments`):

```bash
# Spiking-only (small run for sanity check)
python -m experiments.train --variant=spiking --depth=12 --run=exp-spiking --num-iterations=10 --eval-every=-1 --core-metric-every=-1 --sample-every=-1 --save-every=-1

# Stochastic-only
python -m experiments.train --variant=stochastic --depth=12 --run=exp-stochastic ...

# Both
python -m experiments.train --variant=both --depth=12 --run=exp-both ...

# Baseline (same as nanochat)
python -m experiments.train --variant=baseline --depth=12 --run=exp-baseline ...

# Parameter-matched adaptive spikes
python -m experiments.train --variant=adaptive --depth=12 --run=exp-adaptive ...

# Matrix-native stochastic input projection + real multi-step LIF
python -m experiments.train --variant=matrix_ss --depth=12 --run=exp-matrix-ss ...

# Lower-variance stochastic bulk plus sparse deterministic outlier correction
python -m experiments.train --variant=matrix_ss_v5 --depth=12 --run=exp-matrix-ss-v5 ...
```

All other arguments are passed through to nanochat’s `base_train` (e.g. `--depth`, `--device-batch-size`, `--total-batch-size`).  
The local RX 9070 ROCm environment is described in the repository README;
reduce `--device-batch-size` if you hit its 16 GB VRAM limit.

## Dependencies

- **nanochat** and its environment (see `nanochat/README.md`).  
- No extra deps for the experiments package; it uses nanochat’s `GPT`, tokenizer, dataloader, and training loop.
- Use Python 3.10–3.12 for training (nanochat uses `torch.compile`, which is not supported on Python 3.14+).

## Python version (pyenv)

nanochat uses `torch.compile`, which **does not support Python 3.14+**. Use **Python 3.12** for training and validation.

A `.python-version` file at the repo root is set to `3.12.10`. With pyenv:

1. **Use 3.12 in this repo** (optional; makes `python` here be 3.12):
   ```bash
   cd stochastic
   pyenv local 3.12.10   # or leave the existing .python-version
   ```

2. **Install deps for 3.12** (torch, nanochat, etc.). From the **nanochat** directory with that Python active:
   ```bash
   cd nanochat
   pyenv local 3.12.10
   uv venv && uv sync --extra gpu   # or: pip install torch ...
   source .venv/bin/activate       # or on Windows: .venv\Scripts\activate
   ```

3. **Run validation from repo root** with the 3.12 env active:
   ```bash
   cd stochastic
   python -m experiments.run_validation
   ```
   (If you use a venv inside nanochat, activate it first so `python` is 3.12 with torch.)

## Validation (small-scale, before renting a GPU)

From repo root, with Python 3.12 active (e.g. via `.python-version` or `pyenv run 3.12.10`):

```bash
python -m experiments.run_validation
```

This runs the original variants with a tiny model (depth=4, 4×64 tokens per
step) for 10 steps each on **synthetic random data**. No tokenizer or dataset
is needed. The full optimizer smoke test below also covers both V5 variants.

## Smoke test (one complete training step)

```bash
python -m experiments.run_smoke_test
```

Builds all eight models with depth=2 and runs a forward pass, backward pass, and
the real mixed Muon/AdamW optimizer step. Use Python 3.12 (same as above).

The matrix-stochastic regression suite also compares its analytic moments with
literal bipolar streams and checks the zero-initialised bfloat16 backward path:

```bash
python -m experiments.test_matrix_ss
```

## Matrix stochastic-spiking configuration

The default `matrix_ss` design keeps attention dense. Every third MLP uses a
32-bit bipolar stochastic estimator for `c_fc`, four antithetic current chunks,
a learned elastic LIF neuron, and an ordinary matrix `c_proj`. Useful overrides:

- `MATRIX_SS_BITSTREAM_LENGTH` (default `32`)
- `MATRIX_SS_TIMESTEPS` (default `4`; must divide the bitstream length)
- `MATRIX_SS_VARIANCE_MODE=exact|factorized` (default `factorized`)
- `MATRIX_SS_ANTITHETIC=0|1` (default `1`)
- `MATRIX_SS_INITIAL_THRESHOLD` (default `0.1`)
- `MATRIX_SS_STOCHASTIC_PROJECTION=0|1` (default `0`)
- `MATRIX_SS_STOCHASTIC_EVAL=0|1`
- `MATRIX_SS_OUTLIER_FRACTION` (V5 default `0.2`)
- `MATRIX_SS_OUTLIER_MODE=topk|rms` (V5 default `topk`)
- `MATRIX_SS_OUTLIER_RMS_MULTIPLIER` (V5.1 default `1.2`)

V5 computes the exact dense mean during surrogate training, but attributes
finite-stream variance only to the clipped bulk. Its hardware interpretation
is a packed bitstream bulk plus a sparse ordinary-MAC correction for the excess
outside the clip threshold. This implementation tests learning quality; it is
not yet a packed or fused speed kernel.

The design search and rejected alternatives are recorded in `V5_DESIGN.md`.
The two real-checkpoint probes can be repeated with:

```bash
python -m experiments.probe_structured_streams
python -m experiments.probe_residual_scaffold
```

`run_rx9070_d6.sh matrix_ss_v5` enables stochastic evaluation because feeding
only the mean current through a nonlinear LIF neuron is not its expected
response. Inspect a checkpoint with:

```bash
python -m experiments.inspect_matrix_ss \
  --variant=matrix_ss_v5 \
  --model-tag=rx9070-d6-matrix_ss_v5 --step=929
```

## Adaptive-spike diagnostics and calibration

The adaptive model defaults to an initial threshold of `0.1`; override it for
an ablation with `ADAPTIVE_INITIAL_THRESHOLD`. Inspect a checkpoint and measure
real validation activation sparsity with:

```bash
python -m experiments.inspect_adaptive --model-tag=rx9070-d6-adaptive --step=929
python -m experiments.measure_adaptive_activity --model-tag=rx9070-d6-adaptive --step=929
```

Logit scale is parameter-free and should be selected on training BPB only:

```bash
python -m experiments.calibrate_adaptive \
  --model-tag=rx9070-d6-adaptive --step=929 \
  --scales 1.0 --logit-scales 1.01 1.02 1.03

python -m experiments.eval --variant=adaptive \
  --adaptive-logit-scale=1.02 --model-tag=rx9070-d6-adaptive \
  --device-batch-size=16 --eval=core,bpb --max-per-task=500 \
  --split-tokens=20971520
```
