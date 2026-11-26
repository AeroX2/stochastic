# Stochastic Spiking LLMs

Exploring the hypothesis that combining **spiking neural networks** with **stochastic computing** can lead to substantially faster LLM training and inference.

## Thesis

Traditional LLMs rely on dense floating-point matrix multiplications. By replacing these with:
1. **Spiking activations** (binary event-driven signals instead of continuous values)
2. **Stochastic computing** (encoding values as bitstreams, where multiplication reduces to AND gates)

...we may achieve dramatic speedups, especially on hardware designed for sparse/binary operations.

## Included Repos

### SpikeGPT (`SpikeGPT/`)
- **Paper**: [arXiv:2302.13939](https://arxiv.org/abs/2302.13939) (2023)
- **Architecture**: RWKV-based recurrent model with LIF (Leaky Integrate-and-Fire) spiking neurons
- **Spiking**: True spiking via SpikingJelly's `MultiStepLIFNode` with surrogate gradients (ATan)
- **Key insight**: Each transformer block passes activations through LIF neurons, producing binary spikes
- **Strengths**: Genuine end-to-end spiking training, CUDA-optimized WKV kernel, pre-trained 216M model available
- **Limitations**: Based on older RWKV-v2, no modern attention, requires CuPy for spiking neuron backend, small scale (216M params max)

### SpikingBrain-7B (`SpikingBrain-7B/`)
- **Paper**: [arXiv:2509.05276](https://arxiv.org/abs/2509.05276) (2025)
- **Architecture**: Hybrid GLA (Gated Linear Attention) + sliding window attention + MoE
- **Spiking**: **Pseudo-spiking only** - activations approximated as spike-like signals at the tensor level, not true event-driven spiking
- **Key insight**: W8ASpike quantization converts integer activations into spike sequences (binary/ternary/bitwise LIF encoding) for efficient matmul
- **Strengths**: 7B scale, vLLM integration, Int2Spike encoding library, hybrid attention architecture
- **Limitations**: Not truly spiking during training, pseudo-spiking is inference-only optimization, requires MetaX/NVIDIA GPU cluster

### nanochat (`nanochat/`)
- **Paper**: [Karpathy, 2025](https://github.com/karpathy/nanochat)
- **Architecture**: GPT-2 style transformer with modern improvements (RoPE, GQA, Flash Attention 3, ReLU^2 MLP, Muon optimizer)
- **Spiking**: None - standard dense transformer
- **Key insight**: Single-dial complexity via `--depth`, trains GPT-2 capability in ~2hrs on 8xH100 for ~$48
- **Strengths**: Clean/hackable codebase, full pipeline (pretrain -> SFT -> RL -> eval -> chat UI), well-tested, active development
- **Limitations**: No spiking components, requires 8xH100 for full speedrun (can run on single GPU with grad accumulation)

## Related Work & Resources

### Most Relevant Papers
| Paper | Year | Key Contribution |
|-------|------|-----------------|
| **Stochastic Spiking Attention** (Song et al.) | 2024 | **Directly combines stochastic computing + spiking attention.** 6.3x energy reduction, 48x lower latency on FPGA vs GPU |
| **SpikeLLM** (Xing et al., ICLR 2025) | 2025 | First spiking LLM at 7-70B scale via GIF neurons + Optimal Brain Spiking |
| **SpikingLLM** (ICLR 2026 submission) | 2025 | Fully binary spike-driven LLM from scratch, 4-6% of ANN compute cost |
| **SpikeLM** (Xing et al., ICML 2024) | 2024 | Elastic bi-spiking for language modeling, bridges SNN-ANN gap |
| **Xpikeformer** | 2024 | Hybrid analog-digital arch combining in-memory computing + stochastic spiking attention, 13x energy reduction |

### Cloned for Study (Phase 1)
| Repo | Path | Study notes |
|------|------|-------------|
| **SpikeLM** | `SpikeLM/` | ICML 2024 elastic bi-spiking; see **STUDY_SpikeLM_and_SC-PyTorch.md** |
| **SC-PyTorch** | `SC-PyTorch/` | Stochastic Conv/Linear via CUDA (inference-only); see STUDY doc |

### Additional Repos to Consider
| Repo | URL | Why |
|------|-----|-----|
| **SpikeLLM** | https://github.com/Xingrun-Xing2/SpikeLLM | ICLR 2025, scales to 7-70B params |
| **Spike-Driven-Transformer-V3** | https://github.com/BICLab/Spike-Driven-Transformer-V3 | IEEE T-PAMI 2025, efficient spike firing approximation |
| **SpikingBERT** | https://github.com/NeuroCompLab-psu/SpikingBERT | Knowledge distillation approach for spiking language models |

## Ready for training (RX 9070 / ROCm on WSL)

The local GPU environment uses Ubuntu 24.04 under WSL2, AMD ROCm 7.2, and
PyTorch 2.9.1. The venv lives in the Linux filesystem at
`~/.venvs/stochastic-rocm`.

- **Enter the environment from Windows:**

  ```powershell
  wsl -d Ubuntu-24.04
  ```

  Then, inside Ubuntu:

  ```bash
  source ~/.venvs/stochastic-rocm/bin/activate
  cd /mnt/c/Users/James/Documents/git/stochastic
  export PYTHONPATH="$PWD:$PWD/nanochat"
  ```

- **Validate the GPU and all four variants:**

  ```bash
  python -m experiments.run_smoke_test
  python -m experiments.run_validation
  ```

- **Recreate the environment on this machine:**

  ```powershell
  wsl -d Ubuntu-24.04 -u root -- bash /mnt/c/Users/James/Documents/git/stochastic/setup_rocm_wsl.sh system
  wsl -d Ubuntu-24.04 -- bash /mnt/c/Users/James/Documents/git/stochastic/setup_rocm_wsl.sh venv
  ```

  The first command installs the ROCm system stack and must run as root. The
  second creates the project venv as the normal WSL user.

- **One-time before first training:** Prepare data and tokenizer with the ROCm venv active:

  `python -m nanochat.dataset -n 8`

  then  
  `python -m scripts.tok_train --max-chars=2000000000`.

  See nanochat README for details.

- **Run training:**

  `python -m experiments.train --variant=baseline --depth=12 ...`

  Same for `--variant=spiking`, `--variant=stochastic`, `--variant=both`,
  `--variant=adaptive`, `--variant=matrix_ss`, and `--variant=matrix_ss_v5`.
  See `experiments/README.md`.

- **Reproduce the depth-6 comparison locally:**

  ```bash
  bash run_rx9070_d6.sh baseline
  bash run_rx9070_d6.sh spiking
  bash run_rx9070_d6.sh adaptive
  bash run_rx9070_d6.sh matrix_ss
  bash run_rx9070_d6.sh matrix_ss_v5
  ```

  Each command trains for exactly 929 steps / 243,531,776 tokens and then
  evaluates BPB and CORE. The RX 9070 path uses `--window-pattern=L`, because
  PyTorch SDPA under ROCm does not implement Nanochat's sliding-window path.

  The winning local adaptive checkpoint uses parameter-free logit calibration
  selected on training BPB. Reproduce its final evaluation with:

  ```bash
  python -m experiments.eval --variant=adaptive \
    --adaptive-logit-scale=1.02 --model-tag=rx9070-d6-adaptive \
    --device-batch-size=16 --eval=core,bpb --max-per-task=500 \
    --split-tokens=20971520
  ```

### Radeon VII (gfx906) on native Debian

The second local box is a Radeon VII (gfx906, 16 GB HBM2) running Debian with
ROCm from TheRock nightly Python wheels. gfx906 has **no working Triton/Inductor
backend** (`PassManager::run failed`) and **emulated bf16** (measured ~400x
slower than fp32), so training runs in **fp32 with torch.compile disabled**.

The environment lives at `~/.venvs/stochastic` (Python 3.12) and was built with:

```bash
uv venv --python 3.12 ~/.venvs/stochastic
uv pip install --python ~/.venvs/stochastic/bin/python \
  --index-url https://rocm.nightlies.amd.com/whl-multi-arch/ \
  --index-strategy unsafe-best-match \
  "torch==2.9.1" torchvision torchaudio amd-torch-device-gfx906
# then the nanochat deps listed in setup_rocm_wsl.sh
```

`run_gfx906_d6.sh` sets `NANOCHAT_DTYPE=float32`, `TORCHDYNAMO_DISABLE=1`, and
`STOCHASTIC_NO_COMPILE=1`, and uses `--device-batch-size=4` (fp32 logits for
vocab 32768 need the memory). One d6/929 run takes ~2.6 h.

```bash
./run_gfx906_d6.sh baseline          # reference
./run_gfx906_d6.sh adaptive          # gated every 3rd MLP
ADAPTIVE_ALL_BLOCKS=1 ./run_gfx906_d6.sh adaptive   # gated every MLP
./run_gfx906_d6.sh matrix_ss_v5
```

Post-hoc logit temperature can be calibrated for any variant (including the
baseline control) without allocating a second logits tensor:

```bash
python -m experiments.calibrate_logits --variant=baseline \
  --model-tag=gfx906-d6-baseline --step=929 --split=train
python -m experiments.eval --variant=baseline --logit-scale=1.02 \
  --model-tag=gfx906-d6-baseline --eval=core,bpb --max-per-task=500
```

### Existing NVIDIA/cloud helper

`setup_and_train.sh` remains available for NVIDIA Linux/cloud machines. For
the local AMD GPU under WSL, use `setup_rocm_wsl.sh` above so it does not fall
back to a CPU-only PyTorch build.

On a Linux cloud GPU instance, from the **stochastic** repo root:

```bash
chmod +x setup_and_train.sh
./setup_and_train.sh --variant=baseline
```

The script will: create a venv (if needed), install PyTorch (CUDA if `nvidia-smi` works) and deps, download data and train the tokenizer (if not already present), then run training. Options:

- `--variant=baseline|spiking|stochastic|both` (required)
- `--depth=N` (default 12)
- `--run=NAME` (default `dummy`; see **wandb** below)
- `--skip-setup` — reuse existing venv
- `--skip-data` — skip dataset/tokenizer (use existing)
- `--num-iterations=N` — e.g. `100` for a short test
- `--device-batch-size=N` (default 32)
- `--hf-repo=USERNAME/REPO` — after training, upload the checkpoint to Hugging Face (set `HF_TOKEN` or run `huggingface-cli login` first)
- `--nproc-per-node=N` — use `torchrun` with N GPUs (e.g. `8` for 8× H100)
- `--save-every=N` — save a checkpoint every N steps (recommended on **interruptible** instances)
- `--hf-upload-interval=N` — when using `--hf-repo`, upload to HF every N seconds in the background (default 600 = 10 min)
- `--skip-eval` — skip running evaluation after training (by default the script runs nanochat’s base_eval: CORE metric, BPB on train/val, and samples)

**Test HF upload (no training):** From repo root, set `HF_TOKEN` and run:  
`python -m experiments.test_hf_upload --repo=USERNAME/stochastic-upload-test`  
This uploads a minimal fake checkpoint to the given repo so you can confirm token and permissions work.

**Example: 8× H100 on Vast.ai (interruptible), then upload and shut down**

```bash
# Create a model repo at huggingface.co (e.g. myuser/baseline-d12) and set your token once:
export HF_TOKEN=your_token   # or: huggingface-cli login

./setup_and_train.sh --variant=baseline --nproc-per-node=8 \
  --hf-repo=myuser/baseline-d12 --save-every=500
```

When training **finishes**, the script uploads the checkpoint dir to the HF repo. If you use `--hf-repo`, the script also **uploads every 10 minutes in the background** (override with `--hf-upload-interval=N`). So if the instance is **preempted**, the last periodic upload (up to ~10 min ago) is already on Hugging Face. Use `--save-every=N` (e.g. 500) so nanochat writes checkpoints often; then the background upload pushes whatever is on disk to HF. When training ends, the background upload is stopped and a final upload runs. Then stop the instance from the Vast dashboard to stop billing.

Example short test on GPU:  
`./setup_and_train.sh --variant=spiking --depth=6 --num-iterations=100`

### wandb (logging)

nanochat can log metrics (loss, etc.) to **Weights & Biases** (wandb). If you use a real run name, e.g. `--run=my-exp`, the training script will call `wandb.init()` and try to upload; that requires an API key.

- **No wandb:** use `--run=dummy`. No login, no upload; metrics are only printed locally.
- **With wandb:** create an account at [wandb.com](https://wandb.com), then once on the machine run `wandb login` and paste your API key. After that, use any `--run=...` name and runs will appear in your wandb project.

## Latest Breakthrough Paper (`experiments/sc_snn/`)

See **[experiments/sc_snn/PAPER.md](experiments/sc_snn/PAPER.md)** for the full hardware-honest study: *Breaking the $O(1/\sqrt{K})$ Wall in Stochastic Spiking LLMs: Hadamard-Rotated Sobol Bitstreams and Magnitude Bi-Spiking*.

- **`HS-Sobol-SC` (0% FP outlier lane, 0 multipliers, literal 1-bit `AND`+popcount):** Beats Hadamard W4A4 INT4 zero-shot across 4 models (`GPT-2 124M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, `Qwen2.5-1.5B`) at $K=32$, beats W5A5 at $K=64$ (`+1.6%` PPL above FP32 across all 196 layers of `Qwen2.5-1.5B`), beats W4A4 on official `PIQA`/`ARC`/`HellaSwag` (`0.5051` vs. `0.4954`), and reverses SC's scaling law.
- **Two-Sided Magnitude Bi-Spiking SwiGLU:** Cuts the 70–80% sparsity spiking PPL tax by **14.5× on `SmolLM2-360M`** and **3.6× on `Qwen2.5-0.5B`** (`+3.8` downstream accuracy pts over one-sided spiking).
- **Real Wall-Clock Kernels:** Bit-exact AVX-512 in-register ZMM-LUT `HS-Sobol-SC` ($K=32$) runs **1.52× faster than AVX-512 FP32** on `Qwen2.5-1.5B` with zero multipliers; column-skipping Bi-Spiking `down_proj` delivers **4.25–11.53×** FP32 / **11.77–23.69×** Sparse-INT4 speedup on CPU and **3.08–4.65×** full dynamic speedup on Radeon VII GPU.

## Project Plan

- **Phase 1 (done):** Clone SpikeLM and SC-PyTorch; study implementations. Notes: **STUDY_SpikeLM_and_SC-PyTorch.md**.
- **Phase 2 (done):** Build model variants + baseline in `experiments/`, validation script, env setup.
- **Phase 3 (done):** From-scratch depth-6 runs (`experiments/RESULTS.md`) and pretrained MLP-swap surrogate study (`experiments/qwen_swap/PAPER.md`).
- **Phase 4 (done):** Hardware-honest audit, `HS-Sobol-SC` literal bitstream conversion, Two-Sided Magnitude Bi-Spiking, real AVX-512 & ROCm GPU kernels, and publication-ready paper (`experiments/sc_snn/PAPER.md`).
