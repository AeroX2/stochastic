# Stochastic Spiking LLMs (`HS-Sobol-SC` & Magnitude Bi-Spiking)

**Two Companion Guides (Broad & Accessible):**
1. **Paper 1 — Multiplier-Free Stochastic Computing:** [experiments/sc_snn/PAPER_HS_SOBOL.md](experiments/sc_snn/PAPER_HS_SOBOL.md) — *Multiplier-Free LLMs with Hadamard Sign-Magnitude Sobol Stochastic Computing (`HS-Sobol-SC`)* (10-model `124M → 27B` scaling including 64-layer hybrid `Qwen3.8-27B`, native AMD `gfx906` HIP & AVX-512 kernels, `1.81–1.83×` end-to-end GPU decode speedup, MMLU-Pro / HumanEval / GSM8K / LiveBench).
2. **Paper 2 — Spiking SwiGLU Sparsity:** [experiments/sc_snn/PAPER_BISPIKE.md](experiments/sc_snn/PAPER_BISPIKE.md) — *Fixing Spiking SwiGLU LLMs: Two-Sided Magnitude Bi-Spiking (`Bi-Spike`)* (negative-lobe diagnosis, `14.5×` smaller spiking PPL tax, `0.5B → 27B` zero-shot scaling, real CPU/GPU column-skipping speedups & honest Amdahl's Law analysis, and `13.7×` bit-switching synergy with `HS-Sobol-SC`).

*(The earlier combined draft is retained at [experiments/sc_snn/PAPER.md](experiments/sc_snn/PAPER.md); exploratory phases are preserved at commit `efed1a5`.)*

## Key Results

1. **`HS-Sobol-SC` (0% FP outlier lane, 0 multipliers, literal 1-bit `AND` + popcount):**
   - Breaks the $O(1/\sqrt{K})$ Bernoulli barrier down to $O(K^{-0.87})$ by combining dual-rail sign-magnitude unipolar bitstreams, block-diagonal Walsh-Hadamard rotation ($H_{128}$), and a single shared extensible 2D Sobol $(0,m,2)$-net.
   - Across **all Attention + MLP linear layers** with **zero fine-tuning**:
     - **$K=32$ (`uint32`)** beats Hadamard **W4A4 INT4** on all 4 tested models (`GPT-2 124M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, `Qwen2.5-1.5B`).
     - **$K=64$ (`uint64`)** beats **W5A5 INT5** on all 4 models, ties **W6A6 INT6** on `Qwen2.5-1.5B` (`13.29` vs. `13.28`, just **`+1.6%`** above FP32 dense `13.07`), and beats W4A4 on official zero-shot downstream benchmarks (`PIQA`/`ARC-E`/`ARC-C`/`HellaSwag` mean **`0.5051`** vs. `0.4954`).
     - **Scaling-law reversal:** Unlike Bernoulli SC (which degrades worse with scale), `HS-Sobol-SC` overhead shrinks as models grow.

2. **Two-Sided Magnitude Bi-Spiking SwiGLU:**
   - Gating on $|{\rm SiLU}(g)\odot u| \ge \tau$ preserves negative-lobe signal while delivering 70–90% true activation sparsity.
   - Cuts the spiking perplexity tax by **$14.5\times$ on `SmolLM2-360M`** (`13.10` vs. `26.26`) and **$3.6\times$ on `Qwen2.5-0.5B`** (`19.48` vs. `27.55`, `+3.8` downstream accuracy pts).
   - Combining 80% Bi-Spiking with `HS-Sobol-SC` cuts `down_proj` 1-bit `AND` switching activity by **$13.7\times$** (to `1.83%`) at `0.4769` downstream accuracy.

3. **Real Wall-Clock Kernels (No Surrogate-Only Speed Claims):**
   - **AVX-512 In-Register ZMM-LUT `HS-Sobol-SC K=32`** ([sc_bench.cpp](experiments/sc_snn/kernels/sc_bench.cpp)): bit-exact (`max_diff = 0.00e+00`), runs **$1.52\times$ faster than AVX-512 FP32** on `Qwen2.5-1.5B` with zero multipliers and $3.9\times$ smaller DRAM footprint.
   - **Column-Skipping Bi-Spiking `down_proj` decode:** **$4.25\text{–}11.53\times$** (Sparse-FP32) / **$11.77\text{–}23.69\times$** (Sparse-INT4) on CPU, and **$3.08\text{–}4.65\times$** full dynamic (**$9.37\text{–}13.09\times$** gather+mm) on AMD Radeon VII GPU ([bench_gpu_sparse.py](experiments/sc_snn/bench_gpu_sparse.py)).

## Repository Layout

```
experiments/sc_snn/
├── PAPER.md                  # Full publication-ready manuscript
├── ops.py                    # Block-FWHT, literal HS-Sobol-SC, and Bi-Spiking modules
├── run_zeroshot_suite.py     # Hidden-FP audit, ablation ladder, and 4-model suite
├── eval_large_streaming.py   # Streaming 1-layer-at-a-time FP32 evaluator (1.7B–14B+)
├── train_bispike.py          # Bi-Spiking & literal HS-Sobol-SC STE fine-tuning
├── eval_downstream_sc.py     # Batched PIQA / ARC-Easy / ARC-Challenge / HellaSwag eval
├── bench_gpu_sparse.py       # Real ROCm GPU sparse-decode latency benchmark
├── hardware_model.py         # First-principles 45nm CMOS energy & DRAM traffic model
├── make_figures.py           # Reproduces all 7 camera-ready figures (300 DPI)
├── kernels/sc_bench.cpp      # AVX-512 ZMM-LUT Sobol-SC & sparse-decode C++ benchmark
├── figures/                  # 7 publication figures (fig1..fig7)
└── results/                  # Raw JSON & benchmark logs backing every table & figure
```

## Quick Reproduction

```bash
# 1. Zero-shot audit, ablation ladder, and 4-model full-network suite
PYTHONPATH=$PWD python -m experiments.sc_snn.run_zeroshot_suite

# 2. Streaming large-model evaluation (SmolLM2-1.7B, Qwen2.5-3B/7B, Qwen3-8B/14B)
PYTHONPATH=$PWD python -m experiments.sc_snn.eval_large_streaming --models Qwen2.5-7B Qwen3-8B

# 3. Bi-Spiking fine-tuning & official downstream benchmarks
PYTHONPATH=$PWD python -m experiments.sc_snn.train_bispike --spike-mode topk_prod --target-sparsity 0.80 --steps 1024 --lr 2e-5
PYTHONPATH=$PWD python -m experiments.sc_snn.eval_downstream_sc --sc-mode h_sobol_sm --sc-K 64 --sc-scope all --limit 500

# 4. Real AVX-512 C++ kernel & GPU sparse-decode benchmarks
g++ -O3 -march=native -fopenmp -std=c++17 experiments/sc_snn/kernels/sc_bench.cpp -o experiments/sc_snn/kernels/sc_bench
OMP_NUM_THREADS=4 ./experiments/sc_snn/kernels/sc_bench
PYTHONPATH=$PWD python -m experiments.sc_snn.bench_gpu_sparse

# 5. Regenerate all 7 figures
python experiments/sc_snn/make_figures.py
```
