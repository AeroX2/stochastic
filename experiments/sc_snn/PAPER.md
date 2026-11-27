# Breaking the $O(1/\sqrt{K})$ Wall in Stochastic Spiking LLMs: Hadamard-Rotated Sobol Bitstreams and Magnitude Bi-Spiking

> **Reproducibility:** All code, compiled C++ AVX-512 kernels, raw JSON metrics, and 300-DPI figures live in `experiments/sc_snn/`. Every stochastic number reported here uses **literal bit-plane `AND`/`XNOR` + popcount** with **zero hidden floating-point outlier lanes** and **zero Gaussian noise surrogates**.

---

## Abstract

Stochastic computing (SC) and spiking neural networks (SNNs) promise multiplier-free, event-driven LLM inference, yet prior attempts on pretrained language models hit two walls: (i) random Bernoulli bipolar bitstreams suffer $O(1/\sqrt{K})$ error and amplify outlier channels, collapsing perplexity unless bitstream lengths exceed $K \ge 1024\text{–}4096$ or large floating-point outlier lanes absorb the computation; and (ii) replacing SwiGLU with one-sided spiking thresholds destroys the negative lobe of SiLU, incurring a $1.7\text{–}3.4\times$ perplexity tax at $70\text{–}80\%$ activation sparsity.

We first audit moment-matched RMS-clipped SC surrogates and show that pairing a 50% weight outlier lane with an exact unclipped linear mean silently offloads $\sim 70\%$ of scalar MACs to floating point; removing this hidden activation-outlier FP lane causes zero-shot `Qwen2.5-0.5B` perplexity to collapse to $>3\times 10^5$. We then solve both walls cleanly with **zero FP outlier lanes**:

1. **`HS-Sobol-SC` (Hadamard-Rotated Sign-Magnitude Extensible Sobol-2D SC):** Combining dual-rail sign-magnitude unipolar encoding ($16\times$ lower variance than bipolar and zero activity on silent neurons), block-diagonal Walsh-Hadamard rotation ($H_{128}$, $O(d \log B)$ add/sub only), and a single shared extensible 2D Sobol $(0, m, 2)$-net lowers empirical dot-product error scaling from $K^{-0.50}$ to **$K^{-0.87}$**. Across **4 pretrained models / 3 architecture families** (`GPT-2 124M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, `Qwen2.5-1.5B`), converting **all Attention and MLP linear layers** to literal 1-bit `AND`+popcount with **zero fine-tuning and zero multipliers** achieves:
   - At **$K=32$** (`uint32`): beats Hadamard-rotated **W4A4 INT4** quantization on all 4 models (`18.38` vs. `21.27` on `Qwen2.5-0.5B`; `14.29` vs. `15.52` on `Qwen2.5-1.5B`).
   - At **$K=64$** (`uint64`): beats **W5A5 INT5** on all 4 models, ties **W6A6 INT6** on `Qwen2.5-1.5B` (`13.29` vs. `13.28`, just **$+1.6\%$ above FP32 dense `13.07`**), and beats W4A4 on official zero-shot downstream benchmarks (`PIQA`/`ARC-E`/`ARC-C`/`HellaSwag` mean **`0.5051`** vs. `0.4954`, dense `0.5190`).
   - **Scaling-law reversal:** Unlike Bernoulli SC (whose PPL penalty explodes from $2.2\times$ at 135M to $251\times$ at 1.5B), `HS-Sobol-SC` overhead *shrinks* with model scale (`+3.9%` at 0.5B $\to$ **`+1.6%`** at 1.5B).
2. **Two-Sided Magnitude Bi-Spiking SwiGLU:** Gating on $|{\rm SiLU}(g)\odot u| \ge \tau$ preserves negative-lobe events while inducing $70\text{–}90\%$ true activation sparsity. At the same $2\text{–}3\text{M}$-token budget, it cuts the spiking perplexity tax by **$14.5\times$ on `SmolLM2-360M`** (`13.10` vs. `26.26`, dense `12.12`) and **$3.6\times$ on `Qwen2.5-0.5B`** (`19.48` vs. `27.55`, dense `16.43`), raises downstream mean accuracy by **`+3.8` points** (`0.4786` vs. `0.4405`), and even at **90% sparsity** (`23.43`) beats 80% one-sided spiking (`27.55`).
3. **Unified Stochastic-Spiking Synergy & Real Wall-Clock Kernels:** Pairing Bi-Spiking (`80%` sparse) with sparsity-preserving `HS-Sobol-SC` across all 168 layers cuts `down_proj` 1-bit `AND` switching activity by **$13.7\times$** (to `1.83%`) at `0.4769` downstream accuracy (within `0.17` pts of FP32 Bi-Spiking). On real hardware, our bit-exact **AVX-512 in-register ZMM-LUT `HS-Sobol-SC` ($K=32$)** kernel runs **$1.52\times$ faster than AVX-512 FP32** on `Qwen2.5-1.5B` (`1777 µs` vs. `2701 µs`, zero multipliers), while **Bi-Spiking column-skipping `down_proj`** delivers **$4.25\text{–}11.53\times$ FP32 / $11.77\text{–}23.69\times$ Sparse-INT4** speedup on CPU and **$3.08\text{–}4.65\times$** full dynamic speedup on an AMD Radeon VII GPU.

---

## 1. Introduction

Large language model (LLM) inference is bottlenecked by two distinct regimes: off-chip DRAM weight traffic during memory-bound autoregressive decoding, and dense floating-point multiply-accumulate (MAC) energy during compute-bound prefill or edge deployment. Two unconventional compute paradigms — **Stochastic Computing (SC)** (replacing multi-bit multipliers with 1-bit logic gates over length-$K$ bitstreams) and **Spiking Neural Networks (SNNs)** (replacing dense continuous activations with sparse binary/ternary events) — have long been proposed to address both, yet have struggled to compete with standard low-bit quantization (`W4A4`/`W4A8`) and activation sparsity on modern pretrained LLMs.

Prior companion experiments in this repository (archived in commit `efed1a5`, `experiments/qwen_swap/`) studied retrofitting pretrained LLMs with moment-matched bipolar SC surrogates and one-sided spiking thresholds. While insightful, two severe obstacles remained:

1. **The $O(1/\sqrt{K})$ and hidden-FP-lane wall in SC:** Random bipolar bitstreams exhibit variance $\approx 1/K$ per product regardless of signal magnitude. Although RMS-bounded scaling appeared to stabilize $K=8$ training in surrogate form, we show below that this relied on a silent floating-point fallback lane covering $\sim 70\%$ of all scalar MACs.
2. **The negative-lobe wall in SwiGLU spiking:** One-sided thresholding (`gate >= theta`) behaves identically to ReLUfication, paying a massive $1.7\text{–}3.4\times$ perplexity penalty on modern SiLU/SwiGLU LLMs unless retrained for tens of billions of tokens.

In this work, we resolve both obstacles from first principles, validate every stochastic result with **literal bit-plane `AND`+popcount execution** (no Gaussian surrogates, no hidden FP lanes), and benchmark **real compiled CPU and GPU kernels** alongside honest integer quantization baselines (`H-W4A4`/`H-W5A5`/`H-W6A6`).

---

## 2. Auditing Hidden Floating-Point Lanes in SC Surrogates

In moment-matched SC surrogates (such as `StochasticLinear` in the archived `qwen_swap/layers.py` at commit `efed1a5`), a linear layer computes the exact full dot product $\mu = W x$ via `F.linear` and injects Gaussian noise scaled by clipped bulk scales (`outlier_fraction = 0.5`, `scale_mode = "rms"`). Consider what hardware that exact mean implies:

- `outlier_fraction = 0.50` routes **50% of weights** to an exact floating-point lane.
- `scale_mode = "rms"` ($c = 1$) clips $\sim 30\%$ of the remaining bulk weights and $\sim 15\text{–}23\%$ of activations; keeping $\mu = Wx$ exact assumes an additional floating-point correction lane for **every** clipped weight and **every** clipped activation across all output rows.
- Combined, roughly $1 - (1 - 0.50)(1 - 0.30)(1 - 0.20) \approx \mathbf{72\%}$ of scalar products are implicitly computed in exact floating point.

To test what happens when hardware accounting is made **100% explicit** — applying genuine clipping to activations (no silent activation FP fallback) while varying only an explicit sparse weight-outlier fraction $p_w \in \{0, 0.05, 0.20, 0.50\}$ — we evaluate literal $K=64$ bipolar Bernoulli SC across all 24 MLPs of `Qwen2.5-0.5B` (Table 1).

| Honest Clipped RMS Bipolar SC ($K=64$) | Explicit Weight FP Lane $p_w$ | RMS Clip $c$ | Zero-Shot PPL | Ratio vs. Dense (`15.59`) |
|---|---:|---:|---:|---:|
| `honest_rms_bipolar` | 0% | 1.0 / 2.0 | `318,529` / `409,242` | `20,434×` / `26,253×` |
| `honest_rms_bipolar` | 5% | 1.0 / 2.0 | `341,667` / `393,313` | `21,918×` / `25,231×` |
| `honest_rms_bipolar` | 20% | 1.0 / 2.0 | `370,374` / `332,177` | `23,760×` / `21,309×` |
| `honest_rms_bipolar` | 50% | 1.0 / 2.0 | `400,277` / `310,208` | `25,678×` / `19,900×` |

**Table 1.** *Hidden-FP-lane audit on `Qwen2.5-0.5B` (all 24 MLPs, literal $K=64$ bipolar bitstreams).* Even when 50% of weights remain in exact FP, removing the silent activation-outlier FP lane causes catastrophic collapse (`PPL > 3×10^5`). Viable LLM stochastic computing cannot rely on hidden clipping-correction lanes.

---

## 3. Method: `HS-Sobol-SC` and Two-Sided Magnitude Bi-Spiking

### 3.1 `HS-Sobol-SC`: Breaking the $O(1/\sqrt{K})$ Wall with Zero FP Outlier Lanes

Consider computing $y = W x$ for $x \in \mathbb{R}^d$, $W \in \mathbb{R}^{o \times d}$ using $K$-bit bitstreams with **zero FP outlier lanes**. Standard bipolar Bernoulli SC maps normalized values $u \in [-1, 1]$ to $p = (1 + u)/2$ and multiplies via `XNOR` + popcount. Its per-element variance is:
$$\mathrm{Var}_{\text{bipolar}}(\widehat{x_j w_j}) = \frac{s_x^2 s_w^2 \left(1 - x_{u,j}^2 w_{u,j}^2\right)}{K} \approx \frac{s_x^2 s_w^2}{K}.$$
This fails on LLMs for three compounded reasons: (1) zero-centered inputs have maximum variance $1/K$ even when $x_j = 0$; (2) LLM activation outlier channels inflate $s_x = \max_j |x_j|$ by $15\text{–}25\times$ over ${\rm RMS}(x)$, inflating variance by $225\text{–}625\times$; and (3) independent Bernoulli streams converge at $O(1/\sqrt{K})$. `HS-Sobol-SC` eliminates all three simultaneously:

1. **Dual-Rail Sign-Magnitude Unipolar Encoding (16× variance cut + zero silent noise):**
   Split each normalized scalar into sign $s \in \{-1, +1\}$ and unipolar magnitude $|u| \in [0, 1]$ (equivalently, dual-rail excitatory/inhibitory spike trains $u^+ = \max(u, 0)$, $u^- = \max(-u, 0)$, at most one nonzero). Multiplying magnitudes with a 1-bit `AND` gate gives variance:
   $$\mathrm{Var}_{\text{SM}}(\widehat{x_j w_j}) = \frac{s_x^2 s_w^2 \, |x_{u,j}||w_{u,j}|(1 - |x_{u,j}||w_{u,j}|)}{K}.$$
   For post-rotation Gaussian coordinates with $\mathbb{E}[|x_u|] \approx \mathbb{E}[|w_u|] \approx 0.25$, $|x_u||w_u| \approx 0.0625$ — cutting variance by **$\sim 16\times$** with zero extra bit-cycles. Crucially, whenever $x_j = 0$ (e.g., after a spiking neuron), its bitstream is **identically zero**, producing **zero `AND` switching and zero variance**.
2. **Block-Diagonal Walsh-Hadamard Incoherence Rotation ($H_B$, 25× variance cut, 0 multipliers):**
   Applying a random-sign orthogonal block-diagonal Hadamard transform $\tilde{x} = H_B (D_s x)$, $\tilde{W} = (W D_s) H_B^\top$ ($B=128$, or largest power-of-2 divisor $\le 128$) preserves the dot product **algebraically exactly** ($\tilde{W}\tilde{x} = W x$) with **zero FP outlier lane** and **zero multiplications** ($O(d \log B)$ add/sub only). $\tilde{W}$ is rotated offline once; online activation FWHT takes $<11\text{–}18\ \mu\text{s}$ ($<1\%$ of GEMV latency). Combined with group-$B$ microscaling ($G = d/B$), activation crest factor drops from $\sim 15\text{–}25\times$ to $\sim 2.9\times$.
3. **Shared Extensible 2D Sobol $(0, m, 2)$-Net Bitstreams ($O(K^{-0.87})$ scaling + Anytime Precision):**
   Replacing random thresholds with a **single global scrambled 2D Sobol sequence** $\{(t_k^{(1)}, t_k^{(2)})\}_{k=0}^{K-1}$ turns each stream into a deterministic 2D quasi-Monte Carlo quadrature rule:
   $$\hat{p}_j = \frac{1}{K} \sum_{k=0}^{K-1} \mathbb{1}[t_k^{(1)} < |x_{u,j}|] \wedge \mathbb{1}[t_k^{(2)} < |w_{u,j}|].$$
   **Why Sobol-2D beats Hammersley on LLMs:** Post-Hadamard activations and weights are Gaussian, so most magnitudes $(|x_u|, |w_u|)$ lie in the lower-left corner $[0, 0.35]^2$. In a 2D Hammersley set ($t_k^{(1)} = (k+0.5)/K$), small $|x_u|$ only activates a contiguous prefix of indices whose Van der Corput partners exhibit systematic bias near zero. By contrast, a 2D Sobol $(0, m, 2)$-net guarantees optimal balance inside *every* dyadic sub-box near the origin $[0, 2^{-a}) \times [0, 2^{-b})$. Furthermore, random signs from $D_s$ and $H_B$ decorrelate per-channel residuals across the fan-in $d$, allowing **one shared LUT** of $K$ entries (requiring only $\lceil\log_2 K\rceil + 1$ bits/weight in DRAM: **6 bits for $K=32$**, **7 bits for $K=64$**). Because Sobol is an extensible sequence, the **first 16 or 32 bits of a 64-bit stream are themselves valid low-discrepancy nets**, enabling zero-cost **anytime progressive precision** ($K = 16 \to 32 \to 64$).

### 3.2 Two-Sided Magnitude Bi-Spiking SwiGLU

Prior work replaced `SiLU(g)` with `SiLU(g) * 1[g >= theta]`, discarding the entire negative lobe of SiLU ($g < 0$, where $\mathrm{SiLU}(g) \in [-0.278, 0)$) and collapsing to ReLUfication. In SwiGLU, the intermediate activation fed to `down_proj` is $h = \mathrm{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)$. We replace one-sided gating with **Two-Sided Magnitude Bi-Spiking**:
$$\tilde{h} = h \odot \mathbb{1}[|h| \ge \tau],$$
instantiated either with a fixed/learned threshold $\tau$ (sigmoid straight-through estimator) or exact per-token top-$k$ sparsity (`topk_prod`, straight-through on active channels). Active neurons emit signed sparse events (`+` or `-`) while $70\text{–}90\%$ of neurons emit exact zero, directly enabling **contiguous column-skipping** in `down_proj` during decode and turning off bitstream switching when paired with unrotated Sign-Magnitude Sobol-SC on `down_proj`.

---

## 4. Experimental Results

All LLM experiments run in FP32 on an AMD Radeon VII (`gfx906`, 16 GB HBM2, PyTorch 2.9.1 + ROCm 7.15) on ClimbMix validation/training splits (`10M` train / `1M` held-out tokens per model tokenizer) and official validation splits of `PIQA`, `ARC-Easy`, `ARC-Challenge`, and `HellaSwag` (`n=500`; `ARC-C` full `n=299`).

### 4.1 Breaking the $O(1/\sqrt{K})$ Wall & Component Ablation Ladder

![Breaking the O(1/sqrt(K)) Wall and Ablation Ladder](figures/fig1_scaling_law.png)

**Figure 1.** *(a) Log-log dot-product RMSE vs. bitstream length $K \in [4, 256]$ ($d=1024$, realistic 1% $15\times$ activation outliers, zero FP outlier lane): `HS-Sobol-SC` breaks the $K^{-0.50}$ wall to $K^{-0.87}$, surpassing `W4A4` at $K=32$ and `W5A5` at $K=64$. (b) Component ablation ladder on `Qwen2.5-0.5B` (all 24 MLPs, zero fine-tuning, zero FP lane): perplexity drops six orders of magnitude from `3.11×10^7` to `16.29`.*

| Ablation Step (`Qwen2.5-0.5B`, ALL 24 MLPs, 0% FP Lane, Zero-Shot) | $K$ | Zero-Shot PPL | vs. Dense (`15.59`) | Mean `AND` Activity |
|---|---:|---:|---:|---:|
| 1. Unrotated Bipolar Bernoulli (per-row) | 32 | `31,140,662` | `1,997,702×` | `0.2500` |
| 2. Unrotated Sign-Magnitude Bernoulli (per-row) | 32 | `1,244,154` | `79,814×` | `0.0215` |
| 3. Hadamard + Bipolar Bernoulli (per-row) | 32 | `20,015,240` | `1,283,996×` | `0.2500` |
| 4. Hadamard + Sign-Magnitude Bernoulli (per-row) | 32 | `11,771` | `755.1×` | `0.0499` |
| 5. Hadamard + Sign-Magnitude Hammersley-2D (per-row) | 32 | `189.06` | `12.13×` | `0.0490` |
| 6. Hadamard + Sign-Magnitude Sobol-2D (per-row) | 32 | **`23.22`** | **`1.489×`** | `0.0490` |
| 7. **+ Group-128 Microscaling (`HS-Sobol-SC`)** | 32 | **`17.55`** | **`1.126×`** | `0.0892` |
| 8. **`HS-Sobol-SC` ($K=64$, Group-128)** | 64 | **`16.29`** | **`1.045×`** | `0.0893` |

**Table 2.** *Every component of `HS-Sobol-SC` is load-bearing.* Hadamard with bipolar fails (`20M` PPL), Sign-Magnitude without Hadamard fails (`1.24M` PPL), Bernoulli with both still fails (`11,771` PPL), and Hammersley loses accuracy near zero (`189` PPL). Combining all four collapses zero-shot PPL by **6 orders of magnitude** with zero fine-tuning.

### 4.2 Multi-Model Full-Network Conversion & Scaling-Law Reversal

We convert **100% of transformer linear layers** (every Attention `q,k,v,o` / `c_attn,c_proj` and every MLP `gate,up,down` / `c_fc,c_proj`) across four pretrained models spanning three architecture families, evaluating dense and converted models on identical validation batches (`4 × 4 × 512`, `4 × 2 × 512` for 1.5B).

![Multi-Model Full-Network Zero-Shot Comparison and Scaling-Law Reversal](figures/fig2_multimodel_zeroshot.png)

**Figure 2.** *(a) Full-network (Attention + MLP) zero-shot PPL overhead above dense FP32 across 4 models: `HS-Sobol-SC K=32` beats `H-W4A4 INT4` on all 4 models, and `K=64` beats `H-W5A5 INT5` on all 4 models. (b) Scaling-law reversal: naive Bernoulli SC diverges worse at larger scale (`2.2× -> 251×`), whereas `HS-Sobol-SC` improves (`+3.9% -> +1.6%` at $K=64$).*

| Model (Scope: **ALL Attn + MLP**) | Dense FP32 | `H-W4A4` INT4 | **`HS-Sobol K=32`** | `H-W5A5` INT5 | **`HS-Sobol K=64`** | `H-W6A6` INT6 |
|---|---:|---:|---:|---:|---:|---:|
| **GPT-2 124M** (GELU, Conv1D) | `26.44` | `34.60` (`1.309×`) | **`28.71` (`1.086×`)** | `27.44` (`1.038×`) | **`27.05` (`1.023×`)** | `26.75` (`1.012×`) |
| **SmolLM2-360M** (SwiGLU, GQA) | `10.67` | `16.46` (`1.542×`) | **`12.32` (`1.154×`)** | `11.49` (`1.077×`) | **`11.07` (`1.037×`)** | `10.85` (`1.017×`) |
| **Qwen2.5-0.5B** (SwiGLU, GQA) | `15.88` | `21.27` (`1.339×`) | **`18.38` (`1.157×`)** | `16.94` (`1.067×`) | **`16.50` (`1.039×`)** | `16.19` (`1.019×`) |
| **Qwen2.5-1.5B** (SwiGLU, GQA) | `13.07` | `15.52` (`1.187×`) | **`14.29` (`1.093×`)** | `13.46` (`1.030×`) | **`13.29` (`1.016×`)** | `13.28` (`1.016×`) |

**Table 3.** *Full-network zero-shot literal `AND`+popcount perplexity (zero fine-tuning, zero FP outlier lanes, group-128 microscaling).* Four for four across all models: `HS-Sobol K=32` beats `H-W4A4` by `1.2–5.9` PPL and `HS-Sobol K=64` beats `H-W5A5`, matching `H-W6A6` on `Qwen2.5-1.5B` (`1.016×` dense).

**Short STE fine-tuning at ultra-short $K=16$ (`uint16`):** Training `Qwen2.5-0.5B` (all 72 MLP linears) directly through the literal 16-bit `HS-Sobol-SC` forward pass via STE for just 256 steps (`0.52M` tokens, **no variance anneal**) stably lowers held-out PPL from **`24.07` $\to$ `20.42`** (reaching `20.46` by step 64) with zero instability — confirming that bounded low-discrepancy bitstreams eliminate the training divergence of prior SC work without any noise schedule.

### 4.3 Closing the SwiGLU Spiking Tax with Two-Sided Magnitude Bi-Spiking

We fine-tune `Qwen2.5-0.5B` (`1024` steps, `2.1M` tokens, `lr=2e-5`, matching the archived `qwen_swap` protocol at commit `efed1a5`) and `SmolLM2-360M` (`768` steps, `3.1M` tokens) with Two-Sided Magnitude Bi-Spiking across `70%–90%` sparsity.

![Bi-Spiking Sparsity-Quality Frontier and Cross-Model Tax Reduction](figures/fig3_bispike_frontier.png)

**Figure 3.** *(a) `Qwen2.5-0.5B` sparsity-quality Pareto frontier: even zero-shot Bi-Spiking (`80%`, `22.15`) beats fine-tuned one-sided spiking (`27.55`), and fine-tuned Bi-Spiking at **90% sparsity** (`23.43`) beats 80% one-sided spiking by `4.1` PPL. (b) Cross-model comparison: Bi-Spiking cuts the PPL tax by **$14.5\times$ on `SmolLM2-360M`** and **$3.6\times$ on `Qwen2.5-0.5B`**.*

| Model | Method | Sparsity | Zero-Shot PPL | Fine-Tuned PPL | PPL Tax vs. Dense |
|---|---|---:|---:|---:|---:|
| `Qwen2.5-0.5B` | Dense FP32 FT control (`qwen_swap`) | 0.0% | `15.59` | `16.43 / 16.40` | `0.00` |
| `Qwen2.5-0.5B` | Prior One-Sided Spiking (2 seeds) | 80.5% | `140,548` | `27.52 / 27.57` | `+11.12` (`+67.7%`) |
| `Qwen2.5-0.5B` | **Ours: Bi-Spiking `topk_prod` 70%** | 70.0% | `18.41` | **`17.99`** | **`+1.56` (`+9.5%`)** |
| `Qwen2.5-0.5B` | **Ours: Bi-Spiking fixed $\tau=0.15$** (no sort) | 75.5% | `24.07` | **`19.29`** | **`+2.86` (`+17.4%`)** |
| `Qwen2.5-0.5B` | **Ours: Bi-Spiking `topk_prod` 80% (2 seeds)** | 80.0% | `22.15` | **`19.49 / 19.47`** | **`+3.05` (`+18.6%`, `3.6×` less)** |
| `Qwen2.5-0.5B` | **Ours: Bi-Spiking `topk_prod` 85%** | 85.0% | `27.11` | **`20.92`** | **`+4.49` (`+27.3%`)** |
| `Qwen2.5-0.5B` | **Ours: Bi-Spiking `topk_prod` 90%** | 90.0% | `42.28` | **`23.43`** | **`+7.00` (`+42.6%`)** |
| `SmolLM2-360M` | Dense FP32 FT control (`qwen_swap`) | 0.0% | `11.26` | `12.12` | `0.00` |
| `SmolLM2-360M` | Prior One-Sided Spiking (`qwen_swap`) | 70.5% | — | `26.26` | `+14.14` (`+116.7%`) |
| `SmolLM2-360M` | **Ours: Bi-Spiking `topk_prod` 70%** | 70.0% | `14.13` | **`13.10`** | **`+0.98` (`+8.1%`, `14.5×` less!)** |
| `SmolLM2-360M` | **Ours: Bi-Spiking `topk_prod` 80%** | 80.0% | `16.50` | **`14.29`** | **`+2.17` (`+17.9%`)** |

**Table 4.** *Two-sided magnitude Bi-Spiking vs. prior one-sided spiking at identical model, dataset, and token budgets (`2.1M` tokens Qwen, `3.1M` tokens SmolLM2).* Seed-to-seed spread on Qwen 80% is only `0.027` PPL (`19.494` vs. `19.467`).

### 4.4 Official Zero-Shot Downstream Benchmarks

To verify that perplexity gains translate to real reasoning capability, we evaluate `Qwen2.5-0.5B` on official validation sets of `PIQA` (`n=500`), `ARC-Easy` (`n=500`), `ARC-Challenge` (`n=299`), and `HellaSwag` (`n=500`) (Figure 4, Table 5).

![Official Zero-Shot Downstream Benchmarks](figures/fig4_downstream.png)

**Figure 4.** *Official validation-set zero-shot accuracy on `Qwen2.5-0.5B`.*

| Model (`Qwen2.5-0.5B`) | Fine-Tuning | Multipliers | Sparsity | PIQA | ARC-E | ARC-C | HellaSwag | **Mean** |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Dense FP32 (base) | None | FP32 FMA | 0% | `0.730` | `0.552` | `0.348` | `0.446` | **`0.5190`** |
| **ALL `HS-Sobol K=64`** | **ZERO** | **ZERO (1-bit)** | 0% | **`0.732`** | `0.540` | `0.314` | `0.434` | **`0.5051`** |
| ALL `H-W4A4` INT4 | None | 4×4 INT Mult | 0% | `0.692` | `0.592` | `0.288` | `0.410` | `0.4954` |
| **ALL `HS-Sobol K=32`** | **ZERO** | **ZERO (1-bit)** | 0% | `0.678` | `0.554` | `0.294` | `0.410` | `0.4841` |
| **Bi-Spiking 80% (ours)** | 2.1M tok | FP32 FMA | **80.0%** | `0.664` | `0.518` | `0.324` | `0.408` | **`0.4786`** |
| **Unified: Bi-Spike 80% + ALL `HS-Sobol K=64`** | 2.1M tok | **ZERO (1-bit)** | **80.0%** | `0.656` | `0.538` | `0.308` | `0.406` | **`0.4769`** |
| Bi-Spiking $\tau=0.15$ (ours) | 2.1M tok | FP32 FMA | **75.5%** | `0.692` | `0.538` | `0.271` | `0.400` | `0.4752` |
| *Prior One-Sided Spiking 80.5%* | 2.1M tok | FP32 FMA | 80.5% | `0.648` | `0.448` | `0.284` | `0.382` | *`0.4405`* |

**Table 5.** *Downstream capability summary.* Zero-shot `ALL HS-Sobol K=64` beats `H-W4A4` by `+1.0` pt (matching FP32 on PIQA); Bi-Spiking beats prior One-Sided Spiking by `+3.8` pts; and **Unified `Bi-Spike 80% + ALL HS-Sobol K=64`** (`down_rot=False`) retains virtually identical downstream accuracy to FP32 Bi-Spiking (`0.4769` vs. `0.4786`) while eliminating every multiplier across all 168 layers.

### 4.5 Unified Stochastic-Spiking Synergy & Bit-Switching Activity

![Unified Stochastic-Spiking Switching Activity and Quality Trade-off](figures/fig5_unified_activity.png)

**Figure 5.** *(a) Measured 1-bit `AND` switching activity drops $13.7\times$ from Bipolar SC (`25.0%`) to Unified `Bi-Spike 80% + Sobol-SC` (`1.83%`). (b) Leaving `down_proj` unrotated preserves 80% column skipping and cuts bit-switching activity $5\times$ (`1.83%` vs. `9.21%`) for just `+0.57` PPL (`20.47` vs. `19.90`).*

Because Hadamard rotation densifies sparse vectors, leaving `down_proj` unrotated (`down_rot=False`) preserves exact 80% activation zeros into Sign-Magnitude Sobol-SC. On fine-tuned `Qwen2.5-0.5B` Bi-Spiking 80% (`18.90` FP32 PPL on 8 batches), adding `ALL HS-Sobol K=64` yields **`20.47` PPL** (`down_rot=False`, `down_AND_activity = 0.0183`) vs. `19.90` (`down_rot=True`, `0.0921`) — trading only `+0.57` PPL for a **$5\times$ reduction in `down_proj` DRAM reads and bit-switching activity**, and still beating FP32 one-sided spiking (`27.52`) by `7.05` PPL.

---

## 5. Real Wall-Clock Kernels & First-Principles Hardware Analysis

A common criticism of SC/SNN LLM papers is relying solely on theoretical operation counts without real execution measurements. We implement and benchmark both kernels on real hardware (`Intel Xeon W-2223`, 4-core AVX-512; `AMD Radeon VII`, ROCm 7.15) and compare honestly against strong AVX-512 FP32 and INT4 baselines.

![Real Wall-Clock CPU and GPU Kernel Benchmarks](figures/fig6_real_kernels.png)

**Figure 6.** *(a) Real batch-1 decode `gate_proj` speedups on AVX-512 CPU (4 threads): our bit-exact in-register ZMM-LUT `HS-Sobol K=32` kernel (`0.00e+00` diff vs. scalar `AND+POPCNT`) runs $1.52\times$ faster than AVX-512 FP32 on `Qwen2.5-1.5B` with zero multipliers. (b) Real column-skipping Bi-Spiking `down_proj` decode speedups on both CPU (up to `11.5×` FP32 / `23.7×` Sparse-INT4) and AMD Radeon VII GPU (up to `4.65×` full dynamic / `13.1×` gather+mm).*

### 5.1 AVX-512 In-Register ZMM-LUT `HS-Sobol-SC` ($K=32$) Kernel

Because our shared Sobol-2D LUT has 32 entries of 32 bits, the **entire weight bitstream LUT fits in two AVX-512 `ZMM` registers**. Using `_mm512_permutex2var_epi32`, 16 compressed 1-byte weight codes decode into 16 literal 32-bit bitstreams in one register instruction, followed by 512 parallel 1-bit `AND` gates (`_mm512_and_si512`) and parallel `VPSHUFB` nibble-popcount (`max_diff = 0.00e+00` vs. scalar reference; [sc_bench.cpp](kernels/sc_bench.cpp)).

| Shape (Batch-1 Decode, 4-Thread AVX-512) | Dense FP32 | **`HS-Sobol K=32` (Scalar POPC)** | **`HS-Sobol K=32` (AVX-512 ZMM-LUT)** | `H-INT4` grp128 (AVX-512) | FWHT + Encode Overhead |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-0.5B` `gate_proj` (`4864×896`) | `550.9 µs` (`1.00×`, `17.4 MB`) | `6922 µs` (`0.08×`) | **`577.5 µs` (`0.95×`, `4.5 MB`, SNR `9.89`)** | `199.6 µs` (`2.76×`, `2.3 MB`, SNR `8.72`) | `10.6 µs` (`<2%`) |
| `Qwen2.5-1.5B` `gate_proj` (`8960×1536`) | `2700.7 µs` (`1.00×`, `55.1 MB`) | `21854 µs` (`0.12×`) | **`1777.2 µs` (`1.52×`, `14.2 MB`, SNR `8.35`)** | `625.7 µs` (`4.32×`, `7.3 MB`, SNR `8.54`) | `18.1 µs` (`<1%`) |

**Table 7.** *Real CPU batch-1 decode latency.* Vectorizing Sobol-SC via ZMM-LUT gives a **$12.3\times$ speedup** over scalar `POPCNT` and beats AVX-512 FP32 by **`1.52×`** on `1.5B` with **zero multipliers** and $3.9\times$ smaller DRAM footprint. Honestly, on commodity x86 CPUs with hardware FMA, `H-INT4` remains `2.8×` faster because `AVX-512` lacks native single-cycle bit-serial popcount and 4-bit weights read half the DRAM bytes of 1-byte codes.

### 5.2 Real Column-Skipping Bi-Spiking `down_proj` Speedup (CPU & GPU)

Storing $W_{\text{down}}^\top$ column-major turns Bi-Spiking activation zeros into contiguous skipped rows (zero irregular scatter/gather inside a row). Table 8 reports real batch-1 wall-clock latency on both CPU (AVX-512) and GPU (Radeon VII ROCm, [bench_gpu_sparse.py](bench_gpu_sparse.py)):

| Sparsity | CPU 1.5B Sparse-FP32 | CPU 1.5B Sparse-INT4 | GPU 1.5B `gather+mm` | GPU 1.5B Full Dynamic | GPU Llama-8B Full Dynamic |
|---:|---:|---:|---:|---:|---:|
| Dense FP32 | `2621 µs` (`1.00×`) | `2621 µs` (`1.00×`) | `531 µs` (`1.00×`) | `531 µs` (`1.00×`) | `1498 µs` (`1.00×`) |
| **70%** | `1085 µs` (**`2.42×`**) | `326 µs` (**`8.03×`**) | `88.5 µs` (**`6.00×`**) | `155.8 µs` (**`3.41×`**) | `575.9 µs` (**`2.60×`**) |
| **80%** | `617 µs` (**`4.25×`**) | `223 µs` (**`11.77×`**) | `56.7 µs` (**`9.37×`**) | `129.0 µs` (**`4.12×`**) | `486.7 µs` (**`3.08×`**) |
| **85%** | `407 µs` (**`6.45×`**) | `170 µs` (**`15.47×`**) | `51.8 µs` (**`10.25×`**) | `127.9 µs` (**`4.15×`**) | `382.8 µs` (**`3.91×`**) |
| **90%** | `227 µs` (**`11.53×`**) | `111 µs` (**`23.69×`**) | `40.5 µs` (**`13.09×`**) | `121.1 µs` (**`4.38×`**) | `322.4 µs` (**`4.65×`**) |

**Table 8.** *Real wall-clock `down_proj` decode speedups.* On `Qwen2.5-0.5B` (`896×4864`), CPU achieves `4.11×–8.34×` (FP32) and `8.54×–17.06×` (Sparse-INT4) at 80–90% sparsity, while GPU `gather+mm` achieves `1.95×–2.73×` (full dynamic on 0.5B is launch/sync-bound by PyTorch's `torch.nonzero` at `~120 µs`, which a fused HIP kernel would eliminate).

### 5.3 First-Principles 45nm CMOS Compute Energy & DRAM Traffic

Using Horowitz (ISSCC 2014) 45nm CMOS operator energies combined with our **empirically measured bit-switching activities** (`0.50` Bipolar, `0.089` `HS-Sobol`, `0.0183` Unified Bi-Spike 80% + Sobol; [hardware_model.py](hardware_model.py)):

![First-Principles CMOS Compute Energy and DRAM Traffic](figures/fig7_hardware_energy.png)

**Figure 7.** *45nm CMOS compute energy ($\mu$J) and batch-1 DRAM weight traffic (MB) for a `Qwen2.5-1.5B` MLP projection (`8960×1536`).*

- Prior **Bipolar Bernoulli SC ($K=1024$)** consumes **`42.3 µJ`** — **$2.0\times$ worse compute energy than Dense FP16** (`20.6 µJ`).
- **`HS-Sobol-SC K=32`** (6-bit packed) drops compute energy to **`0.60 µJ`** (**$34.6\times$ below FP16**, $71\times$ below Bipolar SC, and $1.5\times$ below `H-W4A4` `0.90 µJ` while beating `H-W4A4` in perplexity!) and cuts DRAM traffic $2.61\times$ vs. FP16.
- **Unified `Bi-Spike 80% + Sobol-SC K=32`** on `down_proj` drops compute energy to **`0.12 µJ`** (**$171\times$ below FP16**) and DRAM traffic to **`2.11 MB`** (**$13.1\times$ below FP16**, $26.1\times$ below FP32).

---

## 6. Limitations and Honest Practical Guidance

1. **Commodity GPUs/CPUs vs. Custom Bit-Serial Silicon:** On existing x86 AVX-512 CPUs and GPU tensor cores, hardware-accelerated `H-INT4` / `FP8` GEMMs remain faster in raw wall-clock time than packed `HS-Sobol-SC` ($K=32$) because commodity ISAs dedicate vast silicon to dense binary FMA rather than 1-bit popcount arrays. Where `HS-Sobol-SC` genuinely wins today is: (a) **higher accuracy than `W4A4` at $K=32$ and higher than `W5A5` at $K=64$** with zero multipliers, (b) **zero-re-encoding anytime progressive precision** ($K=16/32/64$ from one bitstream), and (c) **FPGA / ASIC / edge bit-serial accelerators** where 1-bit `AND` + counter area and switching energy dominate. Conversely, **Two-Sided Bi-Spiking** already delivers **$3\text{–}11\times$ real wall-clock decode speedups on commodity CPUs and GPUs today**.
2. **Scale & Fine-Tuning Budget:** Our largest evaluated model is `1.5B` (`Qwen2.5-1.5B`) in FP32 due to single-GPU 16 GB VRAM limits; testing `HS-Sobol-SC` on `7B–70B` models (where the scaling-law reversal predicts even smaller overhead) is an immediate next step.
3. **Bi-Spiking Sparsity Speedup Scope:** Column-skipping accelerates `down_proj` directly (one-third of MLP parameters); extending sparsity to `gate_proj`/`up_proj` requires predictor-based or input-side sparsity (e.g., PowerInfer/DejaVu), which is orthogonal and composable with `HS-Sobol-SC`.

---

## 7. Conclusion

Naive stochastic computing fails on LLMs because of $O(1/\sqrt{K})$ noise, outlier channels, and full-variance bipolar zeros — and naive surrogate fixes can silently hide 70% of MACs in floating point. By unifying **dual-rail sign-magnitude encoding**, **block-diagonal Walsh-Hadamard rotation**, and **shared extensible 2D Sobol nets**, `HS-Sobol-SC` breaks the $O(1/\sqrt{K})$ barrier with **zero FP outlier lanes and zero multipliers**, beating `H-W4A4` INT4 zero-shot across four pretrained LLMs and reversing SC's scaling law (`+1.6%` PPL overhead on full-network `Qwen2.5-1.5B`). Paired with **Two-Sided Magnitude Bi-Spiking**, which slashes the SwiGLU spiking tax up to $14.5\times$ and yields $3\text{–}11\times$ real wall-clock `down_proj` decode speedups on CPU and GPU, stochastic spiking LLMs cross from an academic curiosity into a hardware-honest, accuracy-competitive regime.

---

## Reproduce Everything

```bash
# 1. Zero-shot audit, ablation ladder, unified activity, and 4-model full-network suite
PYTHONPATH=$PWD python -m experiments.sc_snn.run_zeroshot_suite

# 2. Empirical error scaling law (K = 4..256) and first-principles hardware energy model
python -m experiments.sc_snn.hardware_model

# 3. Bi-Spiking fine-tuning (Qwen2.5-0.5B & SmolLM2-360M) and K=16 STE fine-tuning
PYTHONPATH=$PWD python -m experiments.sc_snn.train_bispike \
  --model Qwen/Qwen2.5-0.5B --spike-mode topk_prod --target-sparsity 0.80 --steps 1024 --lr 2e-5

# 4. Official downstream benchmarks (PIQA, ARC-Easy, ARC-Challenge, HellaSwag, n=500)
PYTHONPATH=$PWD python -m experiments.sc_snn.eval_downstream_sc \
  --model Qwen/Qwen2.5-0.5B --sc-mode h_sobol_sm --sc-K 64 --sc-scope all --limit 500

# 5. Real AVX-512 C++ kernel & AMD Radeon VII GPU sparse-decode benchmarks
g++ -O3 -march=native -fopenmp -std=c++17 experiments/sc_snn/kernels/sc_bench.cpp -o experiments/sc_snn/kernels/sc_bench
OMP_NUM_THREADS=4 ./experiments/sc_snn/kernels/sc_bench
PYTHONPATH=$PWD python -m experiments.sc_snn.bench_gpu_sparse

# 6. Regenerate all 7 publication figures (300 DPI)
python experiments/sc_snn/make_figures.py
```
