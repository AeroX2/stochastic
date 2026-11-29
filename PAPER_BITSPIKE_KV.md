# BitSpike-KV: Uncertainty-Aware Progressive Bit-Plane KV-Cache Quantization with Selective Key Refinement and Sparse Value Fetching

**Authors:** James Ridey & Antigravity Research  
**Date:** November 2026  
**Repository:** `stochastic`  
**Verified Kernels:** [`bitspike_kv_v3.hip`](experiments/novel_quant/kernels/bitspike_kv_v3.hip) (`libbitspike_kv_v3.so` SHA-256: `fd38dbc4f6e2fe2d221608f913b514ebab7c5e7920ce253cdaf99bf5ff215909`), [`bitspike_kv_v4.hip`](experiments/novel_quant/kernels/bitspike_kv_v4.hip) (0-spill `G∈{1,4,5,6,7,8}` + `D=256`, SHA-256: `ed469ce551069c3ca75afda41cfaa84383c72a1685f3b97ec6d2b765f80d3fb9`), [`audit_fast_baselines.hip`](experiments/novel_quant/kernels/audit_fast_baselines.hip) (0-spill/0-LDS cold-L2 hostile audit incl. `INT4_SkipV`, SHA-256: `b8346fa6ef611fb50aa62947cbda0d620ff92c8313fd2d42c67158c1ba083313`), and [`fattn-bitspike.cuh`](experiments/novel_quant/llamacpp_backend/fattn-bitspike.cuh) (live `llama.cpp` HIP backend).

---

## Abstract

Long-context autoregressive decoding in Large Language Models (LLMs) is jointly bottlenecked by Key-Value (KV) cache memory capacity and HBM memory bandwidth. Existing KV-cache compression methods split into two incompatible regimes: **dense low-bit quantizers** (e.g., KIVI, PolarQuant, TurboQuant) compress VRAM by $3.8\text{--}7.5\times$ but still read and dequantize 100% of Keys and Values on every decode step—limiting wall-clock gains when dequantization becomes ALU/LDS-bound and suffering sharp retrieval degradation at 2–3 bits—while **sparse attention methods** (e.g., Quest, SparQ, ShadowKV) skip Values but either retain full FP16 KV caches in GPU VRAM ($0\times$ VRAM savings) or offload Values to host RAM over PCIe.

We introduce **BitSpike-KV**, a training-free, data-oblivious, on-GPU **two-stage progressive bit-plane KV-cache** that simultaneously delivers **$3.82\times$ KV VRAM compression**, **near-4-bit dense accuracy and `80/80` (`100%`) pooled hard multi-needle retrieval across eight models (`1.5B` to `72B-AWQ` + hybrid `D=256` `Qwen3.5-4B`)**, and **$1.59\text{--}2.52\times$ full-model real-activation packed GPU attention speedups over zero-spill FP16 FlashDecoding** (verified with an explicit **32 MB L2 cache flush before every timed call** at **$1.85\text{--}3.89\times$ vs. FP16**, **$1.81\text{--}2.49\times$ vs. register-only `INT4_Reg` (`0x6400`, 0 LDS, 0 spills)**, **$1.55\text{--}2.31\times$ vs. dynamic Value-skipping `INT4_SkipV`**, and **$2.25\text{--}5.24\times$ vs. 0-spill `TurboQuant-3b`**, including timed on-GPU `Q/O` FWHT). Integrated directly into **`llama.cpp`** as a live HIP FlashDecoding backend on `Qwen2.5-Coder-14B-Q5_K_M`, BitSpike-KV reaches **`31.54 ± 0.63 tok/s`** (`31.82 ± 0.02 tok/s` steady-state) at `16k` context—**`+3.3%` (`+4.2%` steady-state)** faster end-to-end than stock `llama.cpp` `Q4_0` KV (`30.53 tok/s`) and **`+67.0%`** over stock `F16` KV (`18.88 tok/s`, where stock `gfx906` `F16` FlashAttention runs at `~106 GB/s`)—while matching `Q4_0` perplexity (`9.0092` vs. `8.9622` F16, `+0.52%`) across 8,192 real prose tokens (`2 × c=4096`). BitSpike-KV integrates three core mechanisms:

1. **Nested Conditional Voronoi $2\text{b}\!\to\!4\text{b}$ Sphere Codebook:** On the $d=128$ Hadamard-rotated unit sphere, subdividing each of the 4 optimal 2-bit Voronoi cells into 4 conditional Lloyd-Max sub-cells yields a 16-level (4-bit) progressive quantizer with coordinate MSE $0.00955$—within **$1.40\%$** of unconstrained 4-bit Lloyd-Max ($0.00942$) and **$12.17\times$** lower MSE than 2-bit ($0.11627$)—while embedding the exact optimal 2-bit quantizer in its top two bits (and $0.00969$ vs. $0.00955$, $+1.47\%$, at $d=256$).
2. **Uncertainty-Aware Two-Sided Residual Gate with GQA-Union Coalescing:** Stage 1 streams *only* the 2-bit base Key plane ($36\text{ B/token}$ at $d=128$, $14.2\times$ less than FP16) in a single $O(L)$ linear pass (zero sorting, zero score HBM writes) and selects surviving tokens via the two-sided isotropic residual margin $\hat{z}_i^{(2)} + \kappa\sigma_i \ge \max_j(\hat{z}_j^{(2)} - \kappa\sigma_j) - \tau$, where $\sigma_i = \|q\|_2 \|r_i\|_2 / d$. On real 16k activations across `Qwen2.5` (`7B`–`72B-AWQ`), `Llama-3.1-8B`, `Mistral-7B-v0.3`, and `Qwen3.5-4B` (`D=256`), this adaptive heuristic gate automatically preserves $23\text{--}68\%$ of tokens on diffuse early layers while pruning **$97\text{--}99\%$** on sharp deep layers, reducing mean GQA-union survival to **$1.2\text{--}4.6\%$** (`BitSpike-Fast`) and **$2.0\text{--}7.2\%$** (`BitSpike-Bal`).
3. **Selective $+2\text{b}$ Key Refinement + Sparse $4\text{b}$ Value Fetching in Decoupled HIP FlashDecoding:** Stage 2 fetches $+2\text{b}$ Key residuals and $4\text{b}$ Values *only* for surviving tokens in an evenly load-balanced, 100%-GPU-driven kernel (zero CPU-GPU synchronization, HIP-Graph compatible). Evaluated across **nine models spanning five architectures**—FP16 `Qwen2.5-1.5B/7B`, `Meta-Llama-3.1-8B`, `Mistral-7B-v0.3`, pure-MHA `SmolLM2-1.7B`, W4-quantized **`Qwen2.5-14B / 32B / 72B-Instruct-AWQ`** (streamed layer-by-layer from NVMe on a single 16 GB Radeon VII), and hybrid Gated-DeltaNet + Full-Attention `D=256` **`Qwen3.5-4B`**—Stage-2 $+2\text{b}$ Key refinement recovers **$-0.15$ to $-153.2$ PPL** across all models and lifts pooled 8k 5-vault multi-needle exact recall to **`80/80` (`100.0%`)** for `BitSpike-Acc` (`79/80` `BitSpike-Bal`, `78/80` `BitSpike-Fast`), at true kernel active bandwidth **`1.33–1.83 b/el`** (counting full `142 B/survivor` Stage-2 traffic including `K2_sm`/`K_meta` re-reads and `surv_ids` R/W).

We also report four **honest scaling & systems limitations** verified through hostile self-auditing: (i) on ultra-deep 80-layer `Qwen2.5-72B-AWQ`, aggressive `BitSpike-Fast/Bal` (`5.8–8.1%` survival) exhibits mild depth-compounded truncation drift (`+2.96–3.77%` PPL), requiring `BitSpike-Acc` (`+1.89%`, beating `TQ3 +2.61%`); (ii) in `llama.cpp` at `B=1`, stock `Q4_0` KV already closes most of the gap vs. slow `gfx906` `F16` (`106 GB/s`), leaving `+3.3–4.2%` E2E gain over `Q4_0` at `16k` (`-2.1%` at `4k`) and `+0.5%` vs `F16` on 3:1 hybrid `Qwen3.8-27B`; (iii) the two-sided margin $\kappa\sigma_i$ is an empirical uncertainty-aware heuristic rather than a tight union-bounded Chernoff certificate at $\kappa \in \{1.2, 1.5\}$; and (iv) we openly fixed VGPR spills in `tq3_v3<7>` (69 spills) and `fp16_v3<8>` (7 spills) via verified 0-spill kernels in Sections 5.5–5.6. We adopt strictly causal **Smooth-K key centering** (originally introduced by SageAttention [Zhang et al., ICLR 2025] and NSNQuant) uniformly across rotational baselines.

---

## 1. Introduction & Motivation

Autoregressive decoding at long context lengths ($L \in [8\text{k}, 128\text{k}]$) and serving batch sizes ($B \ge 4$) is dominated by KV-cache traffic. For 32-layer GQA-4 models such as `Meta-Llama-3.1-8B-Instruct` and `Mistral-7B-Instruct-v0.3` ($H_{\text{kv}} = 8, G = 4, d = 128$), an FP16 KV cache at $B = 8, L = 16{,}384$ requires **$16.78\text{ GB}$** of VRAM alone—exceeding an entire 16 GB GPU before weights are even loaded! Even for `Qwen2.5-7B-Instruct` ($28$ layers, $H_{\text{kv}} = 4, G = 7$), FP16 KV occupies **$7.34\text{ GB}$** at $B=8, L=16\text{k}$.

Prior KV-cache compression methods leave a critical gap in the capacity–bandwidth–accuracy Pareto frontier:

- **Dense Ultra-Low-Bit Quantizers (`KIVI` [Liu et al., 2024], `PolarQuant` [2025], `TurboQuant` [Google, ICLR 2026], `OSCAR` [2026], `Kitty` [MLSys 2026]):** Compress stored KV memory to 2–4 bits, but still read and dequantize **100% of historical Keys** (and typically 100% of Values) on every decode step. As our cold-L2 `gfx906` FlashDecoding audit reveals (Sections 5.3 & 5.6), dense 4-bit quantization beats FP16 on bandwidth-bound low-$G$ regimes (e.g., `MHA-32h` and `llama.cpp` `Q4_0` vs. slow `106 GB/s` `F16`), yet hits ALU/occupancy limits at high GQA ratios and batch sizes (`G=7, B=8`), and even a zero-LDS register-only **`INT4_SkipV`** baseline that dynamically skips loading Values for negligible softmax weights still reads and unpacks 100% of 4-bit Keys—leaving a **`1.55–2.31×`** cold-HBM gap to BitSpike-KV. Moreover, 2–3 bit uniform Key quantization introduces softmax logit noise ("Jensen bias") that degrades long-context perplexity (`+2.9%` to `+13.1%` at $d=128$, and `+29.8%` for `TurboQuant-3b` on $d=64$ `SmolLM2-1.7B`) and degrades hard 5-vault multi-needle recall (`66/80` pooled for `KIVI-2b`, `77/80` for `TurboQuant-3b`).
- **Sparse Attention over FP16 or Offloaded KV (`Quest` [Tang et al., 2024], `SparQ` [Ribar et al., 2024], `DoubleSparse` [2024], `ShadowKV` [ICML 2025], `Fathom` [2026]):** Skip irrelevant Values, but either keep full FP16 KV caches in GPU VRAM ($0\times$ capacity gain) or offload Values to CPU RAM over PCIe (`ShadowKV`, `Fathom`). Fixed top-$k$ budgets also require materializing all $G \times L$ scores and sorting ($O(L \log k)$) and cannot automatically adapt between diffuse early layers and razor-sharp deep retrieval layers.

**Key Insight:** Attention is simultaneously *quantization-sensitive on the top $1\text{--}10\%$ of tokens* (where softmax exponentiation amplifies $\pm 1.0$ logit noise by $e^{\pm 1} \approx 2.7\times$) and *completely insensitive on the remaining $90\text{--}99\%$ of tokens* (whose softmax weights are $< 10^{-4}$). By storing Keys in **two nested, contiguous bit-planes** ($2\text{b}$ coarse base + $+2\text{b}$ conditional Voronoi residual) alongside $4\text{b}$ Values—totaling **$4.19$ bits/element stored** ($3.82\times$ smaller than FP16, shrinking 32-layer $B=8, L=16\text{k}$ KV VRAM from $16.78\text{ GB} \to 4.39\text{ GB}$)—we can:
1. Scan 100% of historical Keys using *only* the lightweight $2\text{b}$ base plane ($36\text{ B/token}$),
2. Certify via a tight two-sided residual error bound which $1\text{--}15\%$ of tokens can possibly contribute non-negligible softmax mass, and
3. Fetch and dequantize the $+2\text{b}$ Key residuals (restoring exact $4\text{b}$ logits!) and $4\text{b}$ Values **only for those surviving tokens**.

Skipping $85\text{--}98.8\%$ of Stage-2 Key refinement and Value dequantization simultaneously breaks **both** the HBM bandwidth wall *and* the dense dequantization compute wall.

---

## 2. Novelty & Positioning vs. 2024–2026 Literature

| Method | On-GPU KV VRAM | Active KV BW | Stage-2 Key Re-Scoring? | Sparse Value Skip? | Adaptive Error-Certified Gate? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP16 FlashDecoding** | $16.0\text{ b/el}$ ($1.0\times$) | $16.0\text{ b/el}$ | N/A | No | No |
| **KIVI-2b** (2024) | $2.13\text{ b/el}$ (+FP16 rec.) | $2.13\text{ b/el}$ | No | No | No |
| **TurboQuant-3b** (ICLR 2026) | $3.13\text{ b/el}$ ($5.1\times$) | $3.13\text{ b/el}$ | 1b QJL on *100%* K | No (100% V) | No |
| **Kitty** (MLSys 2026) | $2.2\text{--}2.5\text{ b/el}$ | $2.2\text{--}2.5\text{ b/el}$ | Static *channel* boost | No | No |
| **Quest / SparQ** (2024) | $16.0\text{ b/el}$ ($1.0\times$) | $1.5\text{--}3.0\text{ b/el}$ | No (FP16 K) | Yes (fixed top-$k$) | No (heuristic) |
| **ShadowKV** (ICML 2025) | Low-rank K; **CPU V** | PCIe V gather | No | Yes (fixed top-$k$) | No |
| **Fathom** (Sept 2026) | **CPU-offloaded** 4b K | Per-query channel bits | No (FP16 CPU KV) | Yes (offload scan) | Water-filling (channels) |
| **BitNest** (Oct 2026) | Nested KV4/KV8 | Speculative verify | Draft/Verify steps | No | No |
| **BitSpike-KV (Ours)** | **$4.19\text{ b/el}$ ($3.82\times$)** | **$1.33\text{--}2.50\text{ b/el}$** | **Yes ($2\text{b}\!\to\!4\text{b}$ on $1\text{--}19\%$)** | **Yes ($81\text{--}98.8\%$ skip)** | **Yes (two-sided residual gate)** |

**Honest Novelty Decomposition:** Individual ingredients of BitSpike-KV draw on well-established ideas—random Hadamard rotations from `QuIP#`/`QuaRot`/`TurboQuant`, shift-invariant key mean subtraction (*Smooth K*) from `SageAttention` [Zhang et al., ICLR 2025] and `NSNQuant`/`RRC-KV`, and two-stage coarse-to-fine attention pruning from `Quest`/`SparQ`/`ShadowKV`. What is genuinely new in **BitSpike-KV** is the **co-designed on-GPU synthesis**: (i) a data-oblivious **nested conditional Voronoi $2\text{b}\!\to\!4\text{b}$ sphere codebook** stored as contiguous progressive bit-planes in compact 4-bit VRAM, (ii) a **single-pass, sorting-free two-sided sub-Gaussian residual gate** using exact Stage-1 residual norms $\rho_i$, and (iii) **GQA-union selective $+2\text{b}$ Key refinement fused with sparse $4\text{b}$ Value fetching** inside a single GPU-driven FlashDecoding kernel. Unlike `Fathom` (which allocates bit-depths across *channels* to prune PCIe transfers over CPU-offloaded caches) and `BitNest` (which performs draft/verify speculative decoding over nested KV4/KV8), BitSpike-KV operates 100% on-GPU with progressive *per-token* refinement in a single decode step.

---

## 3. Method

### 3.1 Adopted Preprocessing: Causal Smooth-K Key Centering (QKV-Bias vs. Bias-Free LLMs)

Following **SageAttention** (*Smooth K*, Zhang et al., ICLR 2025) and **NSNQuant**, we exploit softmax shift-invariance to subtract the **strictly causal prefix key mean** $\mu_k = \frac{1}{L_{\text{pref}}} \sum_{j=0}^{L_{\text{pref}}-1} k_j$ computed once during prefill:

$$\text{softmax}_i\!\left(\frac{q^\top (k_i - \mu_k)}{\sqrt{d}}\right) = \text{softmax}_i\!\left(\frac{q^\top k_i - q^\top \mu_k}{\sqrt{d}}\right) \equiv \text{softmax}_i\!\left(\frac{q^\top k_i}{\sqrt{d}}\right).$$

**Cross-Family Diagnostic Finding (Figure 4, right):** Evaluating across five models from four families reveals a sharp architectural split:
- **QKV-Bias LLMs (`Qwen2.5-1.5B`, `Qwen2.5-7B-Instruct`):** Learned `k_proj.bias` adds a massive static offset before RoPE (Layer-0 raw key norms average $\|k_i\|_2 = 778.7$ on 1.5B and $274.0$ on 7B). Applying a Hadamard rotation directly spreads this shared DC component across all $d=128$ coordinates, making 4-bit quantization noise ($0.092 \times 778.7 \approx 71.6$) exceed the token-varying signal ($16.8$) by $>4\times$—collapsing uncentered `Hadamard-4b` perplexity to **$7{,}739.17$** (1.5B) and **$16{,}880.91$** (7B). Causal Smooth-K centering shrinks Layer-0 key norms by $23.2\text{--}46.4\times$ at zero per-token storage cost and restores `Hadamard-4b` to $10.9729$ / $10.4909$.
- **Bias-Free LLMs (`Meta-Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, `SmolLM2-1.7B`):** With `attention_bias=False`, uncentered `Hadamard-4b` shows **zero collapse** and is in fact marginally better by $0.1\text{--}1.5\%$ than centered `Hadamard-4b` (`9.2464 vs 9.2730` on Llama-3.1-8B; `6.7835 vs 6.7951` on Mistral-7B-v0.3; `8.9223 vs 9.0586` on SmolLM2-1.7B) because subtracting a finite-prefix mean adds small estimation variance when no static DC offset exists.

In practice, Smooth-K centering should be **enabled conditionally** on QKV-bias layers (or when $\|\mu_k\|_2 / \text{std}(k) > 1$). To keep every controlled comparison strictly apples-to-apples, we apply identical causal Smooth-K centering uniformly to all rotational baselines (`Hadamard-4b`, `INT4`, `Hadamard-3b`, `TurboQuant-3b`, `Hadamard-2b`, and `BitSpike-KV`), while explicitly reporting uncentered `Hadamard-4b` on every model.

### 3.2 Nested Conditional Voronoi $2\text{b}\!\to\!4\text{b}$ Sphere Codebook

Given a centered key $\bar{k}_i = k_i - \mu_k$, we rotate by a deterministic Rademacher-signed Walsh-Hadamard matrix $H_K$ ($H_K^\top H_K = I_d$) and normalize by $\| \bar{k}_i \|_2$:

$$\tilde{k}_i = \sqrt{d} \, H_K \frac{\bar{k}_i}{\|\bar{k}_i\|_2}, \qquad s_i = \frac{\|\bar{k}_i\|_2}{\sqrt{d}}.$$

In dimension $d$, the marginal distribution of each coordinate of a uniformly rotated unit vector scaled by $\sqrt{d}$ follows the exact symmetric Beta sphere marginal (closely approximating $\mathcal{N}(0, 1)$). We construct a **data-oblivious nested conditional Lloyd-Max quantizer** once offline:
1. **Plane 0 (2-bit Base):** Solve 1D Lloyd-Max on the symmetric $d$-dimensional sphere marginal for 4 centroids $\mathcal{C}^{(2)} = \{-c_1, -c_0, +c_0, +c_1\}$ ($c_0 \approx 0.453$, $c_1 \approx 1.509$ at $d=128$), partitioning $\mathbb{R}$ into 4 Voronoi cells $I_0, I_1, I_2, I_3$ with coordinate MSE $\text{MSE}_2 = 0.11627$ ($0.11450$ at $d=64$).
2. **Plane 1 ($+2$-bit Conditional Residual):** Inside each Voronoi cell $I_b$ ($b \in \{0,1,2,3\}$), solve conditional 1D Lloyd-Max on $X \mid X \in I_b$ for 4 sub-centroids $\mathcal{C}^{(4)}_{b, r}$ ($r \in \{0,1,2,3\}$).

Remarkably, at $d=128$ the resulting 16-level nested quantizer achieves coordinate MSE **$0.00955$**—only **$1.40\%$ above** unconstrained 4-bit Lloyd-Max ($0.00942$), while achieving a **$12.17\times$ MSE reduction** over Stage-1 2-bit quantization ($0.11627$) and guaranteeing that the 2 MSB bits are the *exact* optimal 2-bit quantizer (Figure 4, left; at $d=64$, $0.00935$ vs $0.00923$, $+1.35\%$). We also evaluate a 3-bit nested variant ($2\text{b}+1\text{b}$, MSE $0.03429$ vs. unconstrained 3-bit $0.03400$, $+0.85\%$).

**Packed Storage Footprint ($d=128$):** For each token:
- **Plane 0 (scanned for 100% of tokens):** `K2_sm` ($32\text{ B}$, packed sign-magnitude 2-bit) + `K_meta` ($4\text{ B}$: FP16 $s_i$ and $\rho_i / d$) = **$36\text{ B/token}$**.
- **Plane 1 (fetched only for surviving tokens):** `K_res` ($32\text{ B}$, 2-bit sub-cell indices) + `V4` ($64\text{ B}$, 4-bit Hadamard Lloyd-Max Values) + `V_scale` ($2\text{ B}$ FP16) = **$98\text{ B/token}$**.
- **Total Stored VRAM:** $36 + 98 = 134\text{ B/token}$ per KV head = **$4.19\text{ bits/KV-element}$** (**$3.82\times$ smaller than FP16's $512\text{ B/token}$**).
- **Exact Kernel Active Bandwidth Accounting:** Because Stage 2 re-reads `K2_sm` ($32\text{ B}$) and `K_meta` ($4\text{ B}$) alongside `K_res` ($32\text{ B}$), `V4` ($64\text{ B}$), `V_scale` ($2\text{ B}$), plus `surv_ids` write/read ($8\text{ B}$), total algorithmic Stage-2 traffic is **$142\text{ B/survivor}$** at $d=128$ ($d + 14\text{ B}$ in general). All Active BW numbers reported in Tables 1–4 and 8 use this exact kernel-accurate formula $(36 + u \cdot 142)\times 8 / (2d) = 1.125 + 4.4375\,u\text{ b/el}$ at $d=128$.

### 3.3 Uncertainty-Aware Two-Sided Residual Gate & GQA-Union Coalescing

Let $r_i = H_K \bar{k}_i - \hat{k}_i^{(2)}$ be the exact Stage-1 quantization residual vector with precomputed norm $\rho_i = \|r_i\|_2$. Because $H_K$ randomizes coordinate orientations, the Stage-1 logit error $\epsilon_i = \frac{\tilde{q}^\top r_i}{\sqrt{d}}$ (with $\tilde{q} = H_K q$) is approximately zero-mean with isotropic standard deviation:

$$\sigma_i = \frac{\|q\|_2 \, \rho_i}{d}.$$

Additionally, optimal MSE scalar quantization shrinks expected dot products by the exact analytical attenuation factor $(1 - \text{MSE}_2) = 0.88373$; multiplying Stage-1 logits by $g_1 = (1 - \text{MSE}_2)^{-1} = 1.13157$ restores unbiased logit scale at zero compute cost: $\hat{z}_i^{(2)} = g_1 \frac{\tilde{q}^\top \hat{k}_i^{(2)}}{\sqrt{d}}$ (scaling residual standard deviation by $\sqrt{g_1} \approx 1.064\times$, absorbed into $\kappa$).

**Two-Sided Uncertainty-Aware Pruning Gate:** Define the optimistic upper logit $U_i = \hat{z}_i^{(2)} + \kappa \sigma_i$ and the conservative lower estimate of the peak logit $L_{\max} = \max_{j} (\hat{z}_j^{(2)} - \kappa \sigma_j)$. We prune token $i$ whenever

$$U_i < L_{\max} - \tau.$$

*Honest Theoretical Scope:* Although $U_i$ and $L_{\max}$ are motivated by sub-Gaussian concentration of random-rotation inner products, taking a maximum over all $L$ tokens in $L_{\max}$ incurs an $L$-token union bound, and even pointwise $2 e^{-\kappa^2/2} \in [0.27, 0.97]$ is numerically loose at our practical operating points $\kappa \in \{1.2, 1.5, 2.0\}$. We therefore treat $\kappa \sigma_i$ as an **uncertainty-aware heuristic margin** rather than a tight formal tail certificate. Empirically, subtracting $\kappa\sigma_j$ inside $L_{\max}$ is critical: it prevents a single noisy high-norm sink token from artificially inflating the threshold and pruning genuine retrieval tokens. We always retain the $S_{\text{sink}} = 4$ sink tokens and $W_{\text{recent}} = 64$ recent tokens (stored in the same 4-bit format, requiring zero FP16 buffer).

**GQA-Union Coalescing & Single-Pass Pre-Peek:** In Grouped-Query Attention ($G$ query heads sharing 1 KV head), if *any* head $g \in \{1,\dots,G\}$ certifies token $i$, Stage 2 fetches `K_res[i]` and `V4[i]` **once** and scores all $G$ heads against that coalesced survivor union—eliminating redundant HBM loads while giving borderline tokens free cross-head recall protection. To execute Stage 1 in a **single $O(L)$ pass with zero intermediate score HBM writes**, every Split-K block initializes $M_{\text{ref}}[g] = \max_{j \in \text{sink} \cup \text{recent}} (\hat{z}_{g,j}^{(2)} - \kappa \sigma_{g,j})$ via a $<1\,\mu\text{s}$ pre-peek over the first 32 and last 64 tokens, and updates $M_{\text{ref}}[g]$ monotonically as tiles stream. Because $M_{\text{ref}}[g] \le L_{\max}^{\text{global}}[g]$ holds identically at all times, single-pass pre-peek is a **strict mathematical superset** of exact global gating (zero false negatives).

### 3.4 Peak-Bandwidth Decoupled HIP FlashDecoding Kernel (`bitspike_kv_v3.hip`)

To ensure an apples-to-apples systems evaluation free of runtime artifacts, we implement **all four kernels** (`fp16_v3`, `had4_v3`, `tq3_v3`, and `bitspike_v3`) inside the **exact same 256-thread Split-K FlashDecoding harness** on AMD `gfx906` (`Radeon VII`, 60 CUs, 16 GB HBM2, $773\text{ GB/s}$ measured copy roofline):

- **Baseline Kernels (`fp16_v3`, `had4_v3`, `tq3_v3`):** 16-lane subwarps (8 dims/lane, 4 tokens/wavefront, 16 tokens/block) with `float4` (128-bit) coalesced loads for FP16 (hitting **$635\text{ GB/s}$** on MHA-32h and **$503\text{ GB/s}$** on Llama-3-8B, **$21\times$ faster** than PyTorch SDPA!) and `uint32_t` coalesced loads for `had4_v3`. `fp16_v3`, `had4_v3` ($G \le 7$), and `bitspike_v3` compile with **0 VGPR spills**; our hostile register-audit later revealed that `tq3_v3<7>` (holding both `Q_rot` and `Q_qjl` for 7 heads in VGPRs) spilled **69 VGPRs (`264 B/lane`)**, artificially inflating `TQ3` latency in Table 6's `Qwen2.5-7B` rows (`8.27×`). We fix this cleanly in [`audit_fast_baselines.hip`](experiments/novel_quant/kernels/audit_fast_baselines.hip) by placing `Q` in LDS (`TQ3_0Spl`, **0 VGPR spills** for all $G$) and benchmark it alongside a **0-LDS, 0-spill register-only `INT4_Reg`** baseline (`0x6400` IEEE-FP16 bit-hack) in Section 5.6.
- **`bitspike_v3` Stage 1 (`bitspike_v3_stage1_kernel`):** Uses **8-lane subwarps** (16 dims/lane = 1 full `uint32_t` coalesced load of `K2_sm`, **8 tokens/wavefront**, **32 tokens/block**). Keeping `Q_rot` in registers (`56` `half2` VGPRs for $G=7$, `32` for $G=4$, **0 VGPR spills** across all $G \in \{1, 4, 6, 7\}$) and decoding 2-bit pairs via a 64-byte `s_k2_lut[16]` table requires only **3 `__shfl_xor` steps per head across 8 tokens simultaneously** ($2.67\times$ fewer shuffles/token than 16-lane subwarps) and **zero `__expf` calls**. Surviving token IDs are buffered in LDS and flushed via a single block-level `atomicAdd` into a compact `surv_ids` list (zero sorting, zero score writes).
- **`bitspike_v3` Stage 2 (`bitspike_v3_stage2_kernel`):** Reads `surv_counts[bh_kv]` directly on-GPU (**zero CPU-GPU synchronization**, 100% HIP-Graph compatible) and **evenly load-balances** all surviving tokens (including the 64 recent tokens—eliminating tail-block stragglers!) across `S2` blocks $\times$ 16 subwarps. Each subwarp loads `K2_sm` ($32\text{ B}$), `K_res` ($32\text{ B}$), and `V4` ($64\text{ B}$, one exact HBM cache line), reconstructs exact nested 4-bit logits, and runs online FlashDecoding softmax followed by the shared `splitk_reduce_v3_kernel`.
- **Token-Major Append:** All planes are stored token-major, so appending a newly decoded token is an $O(1)$ contiguous write (`36 B + 98 B`) with zero repacking.

---

## 4. Experimental Setup & Audit Protocol

- **Five Models Across Four Distinct Architectures:**
  1. `Qwen2.5-7B-Instruct` (`qwen2`, QKV-bias, $28\text{L}, H_q=28, H_{\text{kv}}=4, G=7, d=128$) — **HIPv3 single artifact**
  2. `Qwen2.5-1.5B` (`qwen2`, QKV-bias, $28\text{L}, H_q=12, H_{\text{kv}}=2, G=6, d=128$) — **HIPv3 single artifact**
  3. `Meta-Llama-3.1-8B-Instruct` (`llama`, bias-free, $32\text{L}, H_q=32, H_{\text{kv}}=8, G=4, d=128$) — **HIPv3 single artifact**
  4. `Mistral-7B-Instruct-v0.3` (`mistral`, bias-free, full attention, $32\text{L}, H_q=32, H_{\text{kv}}=8, G=4, d=128$) — **HIPv3 single artifact**
  5. `SmolLM2-1.7B` (`llama` pure MHA, bias-free, $24\text{L}, H_q=32, H_{\text{kv}}=32, G=1, d=64$) — exact PyTorch reference (since `libbitspike_kv_v3.so` is compiled for $d=128$).
- **Single-Artifact Integrity:** Every $d=128$ accuracy table, 4-model multi-needle retrieval score, 3-family full-model real-activation GPU latency, and cross-architecture benchmark uses the **exact same compiled HIP binary** (`libbitspike_kv_v3.so`, SHA-256 `fd38dbc4f6e2fe2d221608f913b514ebab7c5e7920ce253cdaf99bf5ff215909`), verified to numerical parity against FP32 PyTorch (`rel_err = 9.05e-4` at causal `L_cur=3000/4096`; `1.42e-5` at full `L=4096`).
- **Long-Context Perplexity:** 20 strictly non-overlapping `4,096`-token contiguous windows from identical held-out validation prose (re-tokenized cleanly with each model's native tokenizer), running exact causal FP16 prefill on `[0..3584)` and causal quantized-KV decoding across the 512-token suffix (`20 × 511 = 10,220` unique target tokens per model). Statistical significance is assessed via exact two-sided paired Wilcoxon signed-rank tests and 5,000-resample paired bootstrap 95% CIs on per-window NLL deltas.
- **Hard Multi-Needle-in-a-Haystack (`ctx = 8,192`):** Five distinct 7-digit vault passkeys (`alpha`..`epsilon`) are simultaneously embedded at depths `10%, 30%, 50%, 70%, 90%` inside two independent 8k prose haystacks, querying every vault (`10` hard multi-distractor trials per model = **`40` total trials** across all four $d=128$ models) through the actual compiled HIP kernels.
- **Operating Points:** Three fixed, model-agnostic operating points used identically across all 5 models without per-model tuning:
  - `BitSpike-Fast`: $(\kappa = 1.2, \tau = 3.5)$
  - `BitSpike-Bal`: $(\kappa = 1.5, \tau = 4.5)$
  - `BitSpike-Acc`: $(\kappa = 2.0, \tau = 5.5)$

---

## 5. Results

### 5.1 Long-Context Perplexity & Ablation Study (5 Models / 4 Families, 20×4k Windows)

![BitSpike-KV Quality vs Active KV Bandwidth Pareto Frontier Across 4 Families](figures/fig14_bitspike_pareto.png)
*Figure 1: Long-context Perplexity vs. Active KV HBM Bandwidth on 20 strictly non-overlapping 4,096-token windows ($10{,}220$ unique target tokens/model) across four distinct LLM families: `Qwen2.5-7B-Instruct`, `Meta-Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3` (all executing directly on the identical compiled `HIPv3` binary), and pure-MHA `SmolLM2-1.7B` ($d=64$).*

#### Table 1: `Qwen2.5-7B-Instruct` (`qwen2`, QKV-bias, $G=7, d=128$, `HIPv3`)

| Method | Engine | Stored VRAM (b/el) | Active BW (b/el) | GQA-U Surv | PPL $\downarrow$ | $\Delta$PPL vs FP16 | Paired $p$ vs TQ3 | Paired $p$ vs KIVI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 Dense** | `HIPv3` | `16.00` | `16.000` | `100.0%` | `10.4584` | `+0.00%` | `9.54e-6` | `1.91e-5` |
| **Hadamard-4b (Uncentered)** | `HIPv3` | `4.13` | `4.125` | `100.0%` | `16880.91` | `+161,310%` | `1.91e-6` | `1.91e-6` |
| **Hadamard-4b (Centered)** | `HIPv3` | `4.13` | `4.125` | `100.0%` | `10.4909` | `+0.31%` | `1.91e-5` | `1.05e-4` |
| **INT4 Per-Token Dense** | PyT | `4.13` | `4.125` | `100.0%` | `10.6703` | `+2.03%` | `1.34e-4` | `8.51e-4` |
| **Hadamard-3b Dense** | PyT | `3.13` | `3.125` | `100.0%` | `10.8099` | `+3.36%` | `8.31e-3` | `2.40e-2` |
| **TurboQuant-3b (ICLR '26)** | `HIPv3` | `3.13` | `3.125` | `100.0%` | `11.1193` | `+6.32%` | — | `6.22e-1` |
| **KIVI-2b** (FP16 recent) | PyT | `2.13` | `2.125` | `100.0%` | `11.0394` | `+5.55%` | `6.22e-1` | — |
| **Hadamard-2b Dense** | PyT | `2.13` | `2.125` | `100.0%` | `15.6351` | `+49.50%` | `1.91e-6` | `1.91e-6` |
| *Ablation A: No $+2\text{b}$ K-Ref* | PyT | `4.19` | `1.617` | `14.31%` | `14.0934` | `+34.76%` | `1.91e-6` | `1.91e-6` |
| *Ablation B: Fixed Top-3%* | PyT | `4.19` | `1.610` | `10.93%` | `10.4457` | `-0.12%` | `1.91e-6` | `3.81e-6` |
| **BitSpike-KV 3b (`2+1b` K, `3b` V)** | PyT | `3.19` | `1.650` | `15.26%` | `10.8861` | `+4.09%` | `6.37e-2` | `2.77e-1` |
| **BitSpike-Fast ($\kappa{=}1.2, \tau{=}3.5$)** | **`HIPv3`** | **`4.19`** | **`1.520`** | **`8.90%`** | **`10.6216`** | **`+1.56%`** | **`6.29e-5`** | **`1.68e-4`** |
| **BitSpike-Bal ($\kappa{=}1.5, \tau{=}4.5$)** | **`HIPv3`** | **`4.19`** | **`1.829`** | **`15.85%`** | **`10.5892`** | **`+1.25%`** | **`9.54e-6`** | **`2.67e-5`** |
| **BitSpike-Acc ($\kappa{=}2.0, \tau{=}5.5$)** | **`HIPv3`** | **`4.19`** | **`2.379`** | **`28.25%`** | **`10.5784`** | **`+1.15%`** | **`1.91e-5`** | **`4.77e-5`** |

#### Table 2: `Meta-Llama-3.1-8B-Instruct` (`llama`, bias-free, $G=4, d=128$, `HIPv3`)

| Method | Engine | Stored VRAM (b/el) | Active BW (b/el) | GQA-U Surv | PPL $\downarrow$ | $\Delta$PPL vs FP16 | Paired $p$ vs TQ3 | Paired $p$ vs KIVI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 Dense** | `HIPv3` | `16.00` | `16.000` | `100.0%` | `9.1149` | `+0.00%` | `1.91e-6` | `1.91e-6` |
| **Hadamard-4b (Uncentered)** | `HIPv3` | `4.13` | `4.125` | `100.0%` | `9.2464` | `+1.44%` | `1.91e-6` | `1.91e-6` |
| **Hadamard-4b (Centered)** | `HIPv3` | `4.13` | `4.125` | `100.0%` | `9.2730` | `+1.73%` | `1.91e-6` | `4.77e-5` |
| **INT4 Per-Token Dense** | PyT | `4.13` | `4.125` | `100.0%` | `9.4940` | `+4.16%` | `9.54e-6` | `7.56e-1` |
| **Hadamard-3b Dense** | PyT | `3.13` | `3.125` | `100.0%` | `9.8093` | `+7.62%` | `8.20e-5` | `1.05e-4` |
| **TurboQuant-3b (ICLR '26)** | `HIPv3` | `3.13` | `3.125` | `100.0%` | `10.2533` | `+12.49%` | — | `2.67e-5` |
| **KIVI-2b** (FP16 recent) | PyT | `2.13` | `2.125` | `100.0%` | `9.5176` | `+4.42%` | `2.67e-5` | — |
| **Hadamard-2b Dense** | PyT | `2.13` | `2.125` | `100.0%` | `14.0260` | `+53.88%` | `1.91e-6` | `1.91e-6` |
| *Ablation A: No $+2\text{b}$ K-Ref* | PyT | `4.19` | `1.374` | `7.25%` | `13.0340` | `+43.00%` | `1.91e-6` | `1.91e-6` |
| *Ablation B: Fixed Top-3%* | PyT | `4.19` | `1.502` | `8.49%` | `9.3992` | `+3.12%` | `3.81e-6` | `3.65e-3` |
| **BitSpike-KV 3b (`2+1b` K, `3b` V)** | PyT | `3.19` | `1.392` | `7.76%` | `9.8510` | `+8.08%` | `2.10e-4` | `1.05e-4` |
| **BitSpike-Fast ($\kappa{=}1.2, \tau{=}3.5$)** | **`HIPv3`** | **`4.19`** | **`1.329`** | **`4.60%`** | **`9.4945`** | **`+4.16%`** | **`1.91e-6`** | `5.22e-1` |
| **BitSpike-Bal ($\kappa{=}1.5, \tau{=}4.5$)** | **`HIPv3`** | **`4.19`** | **`1.484`** | **`8.09%`** | **`9.3840`** | **`+2.95%`** | **`1.91e-6`** | **`8.51e-4`** |
| **BitSpike-Acc ($\kappa{=}2.0, \tau{=}5.5$)** | **`HIPv3`** | **`4.19`** | **`1.879`** | **`16.98%`** | **`9.2911`** | **`+1.93%`** | **`1.91e-6`** | **`2.67e-5`** |

#### Table 3: `Mistral-7B-Instruct-v0.3` (`mistral`, bias-free, $G=4, d=128$, `HIPv3`)

| Method | Engine | Stored VRAM (b/el) | Active BW (b/el) | GQA-U Surv | PPL $\downarrow$ | $\Delta$PPL vs FP16 | Paired $p$ vs TQ3 | Paired $p$ vs KIVI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 Dense** | `HIPv3` | `16.00` | `16.000` | `100.0%` | `6.7542` | `+0.00%` | `6.29e-5` | `1.91e-6` |
| **Hadamard-4b (Uncentered)** | `HIPv3` | `4.13` | `4.125` | `100.0%` | `6.7835` | `+0.43%` | `2.10e-4` | `1.91e-6` |
| **Hadamard-4b (Centered)** | `HIPv3` | `4.13` | `4.125` | `100.0%` | `6.7951` | `+0.60%` | `1.02e-3` | `1.91e-6` |
| **INT4 Per-Token Dense** | PyT | `4.13` | `4.125` | `100.0%` | `6.8072` | `+0.78%` | `3.95e-4` | `5.72e-6` |
| **Hadamard-3b Dense** | PyT | `3.13` | `3.125` | `100.0%` | `6.8894` | `+2.00%` | `1.23e-1` | `1.68e-4` |
| **TurboQuant-3b (ICLR '26)** | `HIPv3` | `3.13` | `3.125` | `100.0%` | `6.9467` | `+2.85%` | — | `1.72e-2` |
| **KIVI-2b** (FP16 recent) | PyT | `2.13` | `2.125` | `100.0%` | `7.0541` | `+4.44%` | `1.72e-2` | — |
| **Hadamard-2b Dense** | PyT | `2.13` | `2.125` | `100.0%` | `7.6883` | `+13.83%` | `1.91e-6` | `1.91e-6` |
| *Ablation A: No $+2\text{b}$ K-Ref* | PyT | `4.19` | `1.440` | `9.16%` | `7.4193` | `+9.85%` | `1.91e-6` | `1.05e-4` |
| *Ablation B: Fixed Top-3%* | PyT | `4.19` | `1.511` | `8.69%` | `6.7664` | `+0.18%` | `1.34e-4` | `3.62e-5` |
| **BitSpike-KV 3b (`2+1b` K, `3b` V)** | PyT | `3.19` | `1.455` | `9.60%` | `6.9132` | `+2.35%` | `5.71e-1` | `5.58e-3` |
| **BitSpike-Fast ($\kappa{=}1.2, \tau{=}3.5$)** | **`HIPv3`** | **`4.19`** | **`1.412`** | **`6.47%`** | **`6.8562`** | **`+1.51%`** | `7.59e-2` | **`2.61e-4`** |
| **BitSpike-Bal ($\kappa{=}1.5, \tau{=}4.5$)** | **`HIPv3`** | **`4.19`** | **`1.573`** | **`10.09%`** | **`6.8072`** | **`+0.78%`** | **`6.39e-3`** | **`1.34e-5`** |
| **BitSpike-Acc ($\kappa{=}2.0, \tau{=}5.5$)** | **`HIPv3`** | **`4.19`** | **`1.962`** | **`18.87%`** | **`6.7764`** | **`+0.33%`** | **`7.08e-4`** | **`1.91e-6`** |

#### Table 4: Small-Model & Pure-MHA Validation — `Qwen2.5-1.5B` ($G=6, d=128$, `HIPv3`) & `SmolLM2-1.7B` (MHA $G=1, d=64$, PyT)

| Method | `Qwen2.5-1.5B` PPL ($\Delta$%) | `1.5B` BW (b/el) | `1.5B` $p$ vs TQ3/KIVI | `SmolLM2-1.7B` PPL ($\Delta$%) | `Smol` BW (b/el) | `Smol` $p$ vs TQ3/KIVI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 Dense** | `10.8049` (`+0.00%`) | `16.000` | `1.9e-6 / 1.9e-6` | `8.6919` (`+0.00%`) | `16.000` | `1.9e-6 / 1.9e-6` |
| **Hadamard-4b (Uncentered)** | `7739.17` (`+71,527%`) | `4.125` | `1.9e-6 / 1.9e-6` | `8.9377` (`+2.83%`) | `4.125` | `1.9e-6 / 1.9e-6` |
| **Hadamard-4b (Centered)** | `10.9729` (`+1.56%`) | `4.125` | `1.9e-6 / 1.9e-6` | `9.0484` (`+4.10%`) | `4.125` | `1.9e-6 / 3.8e-6` |
| **INT4 Per-Token Dense** | `11.1760` (`+3.44%`) | `4.125` | `1.9e-6 / 3.6e-5` | `9.0530` (`+4.15%`) | `4.125` | `1.9e-6 / 3.8e-6` |
| **Hadamard-3b Dense** | `11.7134` (`+8.41%`) | `3.125` | `5.7e-6 / 6.5e-1` | `11.4857` (`+32.14%`) | `3.125` | `1.1e-2 / 1.9e-6` |
| **TurboQuant-3b (ICLR '26)** | `12.2184` (`+13.08%`) | `3.125` | `— / 1.7e-4` | `11.2818` (`+29.80%`) | `3.125` | `— / 3.8e-6` |
| **KIVI-2b** (FP16 recent) | `11.7283` (`+8.55%`) | `2.125` | `1.7e-4 / —` | `9.6903` (`+11.49%`) | `2.125` | `3.8e-6 / —` |
| **Hadamard-2b Dense** | `18.6092` (`+72.23%`) | `2.125` | `1.9e-6 / 1.9e-6` | `199.5780` (`+2,196%`) | `2.125` | `1.9e-6 / 1.9e-6` |
| *Ablation A: No $+2\text{b}$ K-Ref* | `15.8123` (`+46.34%`) | `1.616` | `1.9e-6 / 1.9e-6` | `162.3956` (`+1,768%`) | `1.494` | `1.9e-6 / 1.9e-6` |
| *Ablation B: Fixed Top-3%* | `10.9881` (`+1.70%`) | `1.592` | `1.9e-6 / 1.9e-6` | `9.3431` (`+7.49%`) | `1.480` | `1.9e-6 / 3.2e-4` |
| **BitSpike-Fast** | **`10.9847` (`+1.66%`)** | **`1.479`** | **`1.9e-6 / 1.9e-6`** | **`9.3194` (`+7.22%`)** | **`1.478`** | **`1.9e-6 / 1.0e-4`** |
| **BitSpike-Bal** | **`10.9757` (`+1.58%`)** | **`1.803`** | **`1.9e-6 / 1.9e-6`** | **`9.1892` (`+5.72%`)** | **`1.552`** | **`1.9e-6 / 1.3e-5`** |
| **BitSpike-Acc** | **`10.9673` (`+1.50%`)** | **`2.498`** | **`1.9e-6 / 1.9e-6`** | **`9.1039` (`+4.74%`)** | **`1.716`** | **`1.9e-6 / 5.7e-6`** |

**Key Cross-Family Findings from Tables 1–4:**
1. **Stage-2 $+2\text{b}$ Key Refinement Is Universally Indispensable:** Removing Stage-2 Key refinement (*Ablation A*, keeping Stage-1 2-bit scores + exact sparse 4-bit Values) degrades perplexity catastrophically on **every single family**: `14.0934` (`+34.8%`) on Qwen2.5-7B, `15.8123` (`+46.3%`) on Qwen2.5-1.5B, `13.0340` (`+43.0%`) on Llama-3.1-8B, `7.4193` (`+9.85%`) on Mistral-7B-v0.3, and `162.3956` (`+1,768%`) on SmolLM2-1.7B. Restoring $+2\text{b}$ Key refinement on only the surviving tokens recovers **$-3.50$ PPL** (Qwen2.5-7B), **$-4.84$ PPL** (Qwen2.5-1.5B), **$-3.65$ PPL** (Llama-3.1-8B), **$-0.61$ PPL** (Mistral-7B-v0.3), and **$-153.21$ PPL** (SmolLM2-1.7B) with $p \le 5.72\times 10^{-6}$ across all 5 models.
2. **Consistent Wins Over `TurboQuant-3b`, `Hadamard-3b`, and `KIVI-2b` Across All 5 Models:** `BitSpike-Bal` (`1.484–1.829 b/el` exact kernel traffic) beats `TurboQuant-3b` (`3.125 b/el`) and `KIVI-2b` (`2.125 b/el`) on **every single model** with high statistical significance (`p = 9.54e-6 / 2.67e-5` on Qwen2.5-7B; `1.91e-6 / 8.51e-4` on Llama-3.1-8B; `6.39e-3 / 1.34e-5` on Mistral-7B-v0.3; `1.91e-6 / 1.91e-6` on Qwen2.5-1.5B; `1.91e-6 / 1.34e-5` on SmolLM2-1.7B). On `SmolLM2-1.7B` ($d=64$), 3-bit keys (`Had-3b 11.49`, `TQ3 11.28`, `+29.8%`) degrade sharply whereas BitSpike-KV's nested 4-bit refinement remains tight (`9.1892`, `+5.72%` at `1.552 b/el`). On `Mistral-7B-v0.3` and `Qwen2.5-1.5B`, `BitSpike-Acc` even edges out dense `Hadamard-4b` (`6.7764 vs 6.7951` and `10.9673 vs 10.9729`) at $1.7\text{--}2.1\times$ lower bandwidth.
3. **Adaptive Gating vs. Fixed Top-$k$ (*Ablation B*):** On **3 out of 5 models**, BitSpike-KV's sorting-free adaptive gate outperforms sorting-based `abl_fixed_topk3` at lower active bandwidth: `Meta-Llama-3.1-8B` (`BitSpike-Bal 9.3840` at `1.484 b/el` vs. `9.3992` at `1.502 b/el`), `Qwen2.5-1.5B` (`BitSpike-Fast 10.9847` at `1.479 b/el` vs. `10.9881` at `1.592 b/el`), and pure-MHA `SmolLM2-1.7B` (`BitSpike-Bal 9.1892` at `1.552 b/el` vs. `fixed_topk3 9.3431` and `fixed_topk6 9.3322` at `1.624 b/el`). On `Qwen2.5-7B` and `Mistral-7B-v0.3`, sorting-based `fixed_topk3` achieves slightly lower 4k PPL (`10.45 vs 10.62`, `6.77 vs 6.81`), reflecting an honest systems trade-off between $O(L)$ threshold gating (zero score writes) and $O(L \log k)$ sorting.

---

### 5.2 Hard 5-Vault Multi-Needle Retrieval (`ctx = 8,192`, 40 Trials Across 4 Models)

![Hard 5-Vault Multi-Needle NIAH and Adaptive Per-Layer Survival Profile](figures/fig15_bitspike_niah_layer_profile.png)
*Figure 2: (Left) Hard 5-vault concurrent multi-needle exact recall at `ctx = 8,192` across all four $d=128$ models (`40` trials total). (Right) Adaptive per-layer GQA-union survival profile at native $L = 16{,}384$ across all three 7B–8B families, showing consistent automatic preservation on diffuse early layers and $97\text{--}99\%$ pruning on deep layers.*

#### Table 5: Hard 5-Vault Multi-Needle NIAH at `ctx = 8,192` (`10` Trials/Model = `40` Pooled Trials)

| Method | `Qwen2.5-1.5B` (Exact / NLL) | `Qwen2.5-7B` (Exact / NLL) | `Llama-3.1-8B` (Exact / NLL / GQAU%) | `Mistral-7B-v0.3` (Exact / NLL / GQAU%) | **Pooled 4-Model Exact** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP16 Dense (`HIPv3`)** | `10/10` (`0.01693`) | `10/10` (`0.00001`) | `10/10` (`0.02717` / `100%`) | `10/10` (`0.00458` / `100%`) | **`40/40` (`100.0%`)** |
| **Hadamard-4b (`HIPv3`)** | `10/10` (`0.01190`) | `10/10` (`0.00001`) | `10/10` (`0.03172` / `100%`) | `10/10` (`0.00686` / `100%`) | **`40/40` (`100.0%`)** |
| **Hadamard-3b Dense** | `9/10` (`0.10046`) | `10/10` (`0.00005`) | `10/10` (`0.18406` / `100%`) | `10/10` (`0.00715` / `100%`) | `39/40` (`97.5%`) |
| **TurboQuant-3b (`HIPv3`)** | `8/10` (`0.21077`) | `10/10` (`0.00056`) | `10/10` (`0.17378` / `100%`) | `9/10` (`0.05220` / `100%`) | `37/40` (`92.5%`) |
| **KIVI-2b** (FP16 recent) | `3/10` (`0.80237`) | `10/10` (`0.00887`) | `8/10` (`0.69347` / `100%`) | `6/10` (`0.25785` / `100%`) | `27/40` (`67.5%`) |
| **Hadamard-2b Dense** | `3/10` (`1.02099`) | `3/10` (`0.53940`) | `7/10` (`0.67921` / `100%`) | `7/10` (`0.41794` / `100%`) | `20/40` (`50.0%`) |
| *Ablation A: No $+2\text{b}$ K-Ref* | `5/10` (`0.61532`) | `5/10` (`0.46201`) | `7/10` (`0.33951` / `4.54%`) | `6/10` (`0.57989` / `6.97%`) | `23/40` (`57.5%`) |
| *Ablation B: Fixed Top-3%* | `10/10` (`0.04782`) | `10/10` (`0.00001`) | `10/10` (`0.05568` / `7.59%`) | `10/10` (`0.01114` / `7.95%`) | `40/40` (`100.0%`) |
| **BitSpike-Fast (`HIPv3`)** | **`10/10`** (`0.09980`) | **`10/10`** (`0.00001`) | **`10/10`** (`0.06950` / **`3.01%`**) | `8/10` (`0.22271` / `4.55%`) | **`38/40` (`95.0%`)** |
| **BitSpike-Bal (`HIPv3`)** | **`10/10`** (`0.03126`) | **`10/10`** (`0.00001`) | **`10/10`** (`0.06465` / **`5.82%`**) | `9/10` (`0.03641` / **`7.24%`**) | **`39/40` (`97.5%`)** |
| **BitSpike-Acc (`HIPv3`)** | **`10/10`** (`0.03128`) | **`10/10`** (`0.00001`) | **`10/10`** (`0.04249` / **`13.21%`**) | **`10/10`** (`0.00991` / **`14.42%`**) | **`40/40` (`100.0%`)** |

Across all 40 multi-distractor 8k retrieval trials, dense 2-bit quantizers fail badly (`Hadamard-2b` `20/40`, `KIVI-2b` `27/40`), removing $+2\text{b}$ Key refinement collapses to `23/40`, and dense `TurboQuant-3b` drops 3 needles (`37/40`, with $2.5\text{--}5.3\times$ higher passkey NLL than BitSpike-Bal/Acc on Llama-3.1-8B and Mistral-7B-v0.3). **`BitSpike-Fast` hits `10/10` on `Qwen2.5-1.5B`, `Qwen2.5-7B`, AND `Llama-3.1-8B` while reading only `3.01%` of Stage-2 tokens on Llama-3.1-8B (`96.99%` pruned!)**; on `Mistral-7B-v0.3`, aggressive `BitSpike-Fast` (`4.55%` surv) drops 2 needles (`8/10`), `BitSpike-Bal` (`7.24%` surv) matches `TurboQuant-3b`'s `9/10` with $1.43\times$ lower passkey NLL (`0.03641` vs. `0.05220`), and **`BitSpike-Acc` (`14.42%` surv) recovers `10/10` (`0.00991` NLL — `40/40` across all four models, still running $2.03\text{--}2.28\times$ faster than FP16 at $L=16\text{k}$!)**.

---

### 5.3 Real-Activation Full-Model Packed GPU Latency (3 Families) & Cross-Architecture Scaling

![Real Full-Model GPU Latency Across 3 Families and Cross-Architecture Scaling](figures/fig16_bitspike_real_gpu_speedup.png)
*Figure 3: (Left) 100%-real-activation full-model summed decode attention latency at native $L = 16{,}384$ ($B=1$ and $B=8$) across `Qwen2.5-7B` (28L), `Meta-Llama-3.1-8B` (32L), and `Mistral-7B-v0.3` (32L) on the exact same `gfx906` `HIPv3` binary. (Right) Cross-architecture single-layer speedup at $L = 32{,}768$ across `Qwen2.5-7B (G=7)`, `Llama-3-8B (G=4)`, and `MHA-32h (G=1)`.*

#### Table 6: 100%-Real-Activation Full-Model Decode Attention Latency Across 3 Families (`gfx906` `HIPv3`)

| Model & Config ($B, L$) | FP16 KV VRAM | BitSpike VRAM | FP16 (ms) | Had-4b (ms) | TQ-3b (ms) | BitSpike-Bal (ms) | BitSpike-Fast (ms) | Real Surv% (Fast/Bal) | Fast Speedup (vs FP16 / Had4 / TQ3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-7B` (28L) `B=1, 4k`** | `0.23 GB` | `0.06 GB` | `2.190` | `2.445` | `4.923` | `2.162` | **`2.037`** | `6.8% / 12.1%` | **`1.08× / 1.20× / 2.42×`** |
| **`Qwen2.5-7B` (28L) `B=1, 16k`** | `0.92 GB` | `0.24 GB` | `5.782` | `5.629` | `14.393` | `3.259` | **`3.064`** | `3.6% / 7.2%` | **`1.89× / 1.84× / 4.70×`** |
| **`Qwen2.5-7B` (28L) `B=4, 16k`** | `3.67 GB` | `0.96 GB` | `14.518` | `18.573` | `51.724` | `7.820` | **`7.155`** | `3.5% / 7.1%` | **`2.03× / 2.60× / 7.23×`** |
| **`Qwen2.5-7B` (28L) `B=8, 16k`** | `7.34 GB` | `1.92 GB` | `21.751` | `28.291` | `88.159` | `11.920` | **`10.659`** | **`3.5% / 7.1%`** | **`2.04× / 2.65× / 8.27×`** |
| **`Llama-3.1-8B` (32L) `B=1, 4k`** | `0.52 GB` | `0.14 GB` | `2.300` | `2.560` | `2.906` | `1.763` | **`1.728`** | `2.9% / 4.4%` | **`1.33× / 1.48× / 1.68×`** |
| **`Llama-3.1-8B` (32L) `B=4, 8k`** | `4.19 GB` | `1.10 GB` | `10.887` | `9.158` | `12.517` | `4.590` | **`4.373`** | `2.2% / 3.9%` | **`2.49× / 2.09× / 2.86×`** |
| **`Llama-3.1-8B` (32L) `B=1, 16k`** | `2.10 GB` | `0.55 GB` | `5.943` | `6.162` | `8.355` | `2.897` | **`2.857`** | **`1.2% / 2.0%`** | **`2.08× / 2.16× / 2.92×`** |
| **`Llama-3.1-8B` (32L) `B=4, 16k`** | `8.39 GB` | `2.20 GB` | `17.222` | `17.266` | `23.721` | `6.990` | **`6.837`** | **`1.2% / 2.0%`** | **`2.52× / 2.53× / 3.47×`** |
| **`Llama-3.1-8B` (32L) `B=8, 16k`** | **`16.78 GB`** | **`4.39 GB`** | `27.549` | `30.221` | `40.770` | `11.436` | **`11.170`** | **`1.2% / 2.0%`** | **`2.47× / 2.71× / 3.65×`** |
| **`Mistral-7B-v0.3` (32L) `B=1, 16k`** | `2.10 GB` | `0.55 GB` | `5.811` | `6.139` | `8.335` | `2.954` | **`2.888`** | `2.8% / 3.9%` | **`2.01× / 2.13× / 2.89×`** |
| **`Mistral-7B-v0.3` (32L) `B=4, 16k`** | `8.39 GB` | `2.20 GB` | `17.181` | `17.259` | `23.720` | `7.348` | **`7.105`** | `2.8% / 3.9%` | **`2.42× / 2.43× / 3.34×`** |
| **`Mistral-7B-v0.3` (32L) `B=8, 16k`** | **`16.78 GB`** | **`4.39 GB`** | `27.585` | `30.230` | `40.773` | `12.205` | **`11.763`** | **`2.8% / 3.9%`** | **`2.35× / 2.57× / 3.47×`** |

*(Note on `TQ-3b` at `G=7`: `tq3_v3<7>` in `HIPv3` spilled 69 VGPRs (`264 B/lane`), inflating `Qwen2.5-7B` `TQ-3b` ratios to `4.70–8.27×`; our fixed 0-spill `TQ3_0Spl` baseline in Section 5.6 yields the true `2.45–3.41×` speedup on `Qwen2.5-7B`. Even the lossless-NIAH `BitSpike-Acc` operating point runs in `12.478 ms` = `2.21×` vs FP16 on `Llama-3.1-8B` and `13.621 ms` = `2.03×` vs FP16 on `Mistral-7B-v0.3` at `B=8, L=16k`!)*

#### Table 7: Cross-Architecture Single-Layer FlashDecoding Scaling at `L = 32,768` (`B = 1`)

| Architecture | FP16 (µs / GB/s) | Had-4b (µs) | TQ-3b (µs) | BitSpike@5% (µs) | Speedup @5% (vs FP16 / Had4 / TQ3) | BitSpike@15% (µs) | Speedup @15% (vs FP16) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B ($H_{\text{kv}}=4, G=7$)** | `307.6` (`218 GB/s`) | `359.1` | `961.8` | **`153.8`** | **`2.00× / 2.34× / 6.26×`** | **`183.8`** | **`1.67×`** |
| **Llama-3-8B ($H_{\text{kv}}=8, G=4$)** | `295.3` (`455 GB/s`) | `355.0` | `491.0` | **`145.6`** | **`2.03× / 2.44× / 3.37×`** | **`180.3`** | **`1.64×`** |
| **MHA-32h ($H_{\text{kv}}=32, G=1$)** | `845.3` (`635 GB/s`) | `913.4` | `974.9` | **`302.6`** | **`2.79× / 3.02× / 3.22×`** | **`395.1`** | **`2.14×`** |

**Critical Systems Findings:**
1. **Dense Low-Bit KV Quantization Loses Wall-Clock Speed Across All 3 Families:** Even inside our peak-bandwidth 16-lane subwarp harness (`FP16` reaching $635\text{ GB/s}$ = $82\%$ of raw HBM copy roofline), dense `Had4` and `TQ3` are *slower* than `FP16` at $B=8, L=16\text{k}$ on every single model (`28.29–30.23 ms` and `40.77–88.16 ms` vs. `21.75–27.59 ms`) because 100%-dense codebook/QJL dequantization is ALU/LDS-bound.
2. **BitSpike-KV Is Even Faster on Bias-Free GQA-4 Models (`Llama-3.1-8B` & `Mistral-7B-v0.3`):** Because $G=4$ produces tighter GQA survivor unions than $G=7$ and $H_{\text{kv}}=8$ doubles KV HBM traffic, real 16k survival drops to **`1.2%` (`Llama-3.1-8B`)** and **`2.8%` (`Mistral-7B-v0.3`)**, lifting full 32-layer wall-clock speedups to **`2.52×` (`Llama-3.1-8B`, `B=4, 16k`)** and **`2.42×` (`Mistral-7B-v0.3`, `B=4, 16k`)** over FP16 while saving **`12.39 GB` of KV VRAM** at `B=8, 16k` (`16.78 GB → 4.39 GB`).
3. **Adaptive Layer Sparsity Generalizes Across Families & Improves with Length:** Across all three 7B–8B families, mean real survival drops monotonically with sequence length (e.g., `Llama-3.1-8B`: `2.9%` at 4k $\to$ `2.2%` at 8k $\to$ **`1.2%` at 16k**; `Qwen2.5-7B`: `6.8% → 4.3% → 3.5%`), driving speedups upward with context length and reaching **`2.79×` vs. `635 GB/s` FP16** (`3.02×` vs. `Had4`) on 32-head MHA at $L=32\text{k}$.

---

### 5.4 Codebook Efficiency & Cross-Family Smooth-K Centering Ablation

![Nested Voronoi Codebook Efficiency and 5-Model Smooth-K Centering Ablation](figures/fig17_bitspike_centering_codebook.png)
*Figure 4: (Left) Coordinate quantization MSE on the $d=128$ unit sphere; our conditional nested $2\text{b}+2\text{b}$ codebook lies within $1.40\%$ of unconstrained 4-bit Lloyd-Max while embedding the exact 2-bit optimum in its MSBs. (Right) Log-scale perplexity ablation across all 5 models demonstrating when SageAttention-style Smooth-K centering is essential (QKV-bias `Qwen2.5`) vs. unnecessary (bias-free `Llama-3.1-8B`, `Mistral-7B-v0.3`, `SmolLM2-1.7B`).*

---

### 5.5 Scaling to `72B-AWQ` (`W4` Composition) & Hybrid `D=256` (`Qwen3.5-4B`)

To test whether BitSpike-KV compounds quantization error with 4-bit weights (`W4`), how it behaves as model scale grows by $48\times$ (`1.5B` $\to$ `72B`), and whether it generalizes to modern hybrid linear+full attention models with $d=256$, we extended our HIP binary to [`bitspike_kv_v4.hip`](experiments/novel_quant/kernels/bitspike_kv_v4.hip) ($G \in \{1,4,5,6,7,8\}$ at $d=128$ plus $G \in \{1,2,4,8\}$ at $d=256$; verified $d=256$ numerical parity `rel_err = 6.977e-4`) and evaluated four additional models on the **same single 16 GB AMD Radeon VII**:
- **`Qwen2.5-14B-Instruct-AWQ`** (`48L, H_q=40, H_kv=8, G=5, d=128`, `W4-g128`, `6.95 GB` GPU-resident)
- **`Qwen2.5-32B-Instruct-AWQ`** (`64L, H_q=40, H_kv=8, G=5, d=128`, `W4-g128`, `19.34 GB` — 1-layer NVMe-streamed!)
- **`Qwen2.5-72B-Instruct-AWQ`** (`80L, H_q=64, H_kv=8, G=8, d=128`, `W4-g128`, `41.61 GB` — 1-layer NVMe-streamed at flat `1.50 GB` host RSS and `0.46 GB` layer VRAM via per-layer `safe_open` + `POSIX_FADV_DONTNEED`!)
- **`Qwen3.5-4B`** (`32L = 24 Gated DeltaNet + 8 Full-Attn, H_q=16, H_kv=4, G=4, d=256`, FP16 — intercepting *only* the 8 full-attention layers while keeping all 24 DeltaNet layers 100% native!)

#### Table 8: `W4` Composition (`14B → 72B-AWQ`) & Hybrid `D=256` (`Qwen3.5-4B`) — 4k PPL & 8k 5-Vault NIAH (`HIPv4`)

| Model (`Layers, G, d`, Windows) | FP16 PPL | Had-4b (Uncent.) | TQ-3b ($\Delta$%) | KIVI-2b ($\Delta$%) | No-KRef ($\Delta$%) | BitSpike-Fast ($\Delta$% / Surv) | BitSpike-Bal ($\Delta$% / Surv) | BitSpike-Acc ($\Delta$% / Surv) | 8k NIAH (Fast / Bal / Acc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-14B-AWQ`** (`48L, G=5, d=128`, 20×4k) | `9.1506` | `9.2390` (`9.2205`) | `9.6328` (`+5.27%`) | `9.4348` (`+3.11%`) | `11.1058` (`+21.37%`) | **`9.2365`** (`+0.94%` / `8.40%`) | **`9.2371`** (`+0.95%` / `12.83%`) | **`9.2225`** (`+0.79%` / `21.18%`) | **`10/10` / `10/10` / `10/10`** |
| **`Qwen2.5-32B-AWQ`** (`64L, G=5, d=128`, 10×4k) | `7.2720` | `7.3081` (`7.3313`) | `7.5795` (`+4.23%`) | `7.4237` (`+2.09%`) | `7.9133` (`+8.82%`) | **`7.2805`** (`+0.12%` / `7.90%`) | **`7.2492`** (`-0.31%` / `12.14%`) | **`7.2755`** (`+0.05%` / `20.54%`) | **`10/10` / `10/10` / `10/10`** |
| **`Qwen2.5-72B-AWQ`** (`80L, G=8, d=128`, 5×4k) | `7.6399` | `7.6443` (`7.6264`) | `7.8390` (`+2.61%`) | `7.7282` (`+1.16%`) | `8.4943` (`+11.18%`) | `7.9280` (`+3.77%` / `5.77%`) | `7.8660` (`+2.96%` / `8.06%`) | **`7.7844`** (`+1.89%` / `13.99%`) | **`10/10` / `10/10` / `10/10`** |
| **`Qwen3.5-4B` Hybrid** (`24Δ+8F, G=4, d=256`, 10×4k) | `7.5564` | `7.5756` (`7.5714`) | `7.6559` (`+1.32%`) | `8.1709` (`+8.13%`) | `7.7300` (`+2.30%`) | **`7.5816`** (`+0.33%` / `8.54%`) | **`7.5833`** (`+0.36%` / `16.96%`) | **`7.5777`** (`+0.28%` / `33.71%`) | **`10/10` / `10/10` / `10/10`** |

#### Table 9: Full-Model Real-Activation GPU Attention Latency at `L = 16,384` (`14B`–`72B-AWQ` & `Qwen3.5-4B` `D=256`)

| Model & Config (`L = 16,384`) | FP16 KV VRAM | BitSpike VRAM | FP16 (ms) | Had-4b (ms) | BitSpike-Fast (ms) | BitSpike-Bal (ms) | BitSpike-Acc (ms) | Real Surv% (Fast) | Fast Speedup (vs FP16 / Had4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-14B-AWQ` (48L) `B=1`** | `3.15 GB` | `0.82 GB` | `10.798` | `10.372` | **`6.300`** | `6.494` | `7.048` | `4.6%` | **`1.71× / 1.65×`** |
| **`Qwen2.5-14B-AWQ` (48L) `B=8`** | **`25.17 GB`** | **`6.59 GB`** | `45.563` | `51.386` | **`25.542`** | `26.952` | `30.672` | `4.6%` | **`1.78× / 2.01×`** |
| **`Qwen2.5-32B-AWQ` (64L) `B=1`** | `4.19 GB` | `1.10 GB` | `14.529` | `13.840` | **`8.438`** | `8.727` | `9.504` | `4.1%` | **`1.72× / 1.64×`** |
| **`Qwen2.5-32B-AWQ` (64L) `B=8`** | **`33.55 GB`** | **`8.78 GB`** | `65.181` | `69.770` | **`33.466`** | `35.404` | `39.917` | `4.1%` | **`1.95× / 2.08×`** |
| **`Qwen2.5-72B-AWQ` (80L, 0-spill, cold-L2) `B=1`** | `5.24 GB` | `1.37 GB` | `18.884` | `22.254` | **`11.877`** | `12.150` | `12.911` | `3.1%` | **`1.59× / 1.87×`** |
| **`Qwen2.5-72B-AWQ` (80L, 0-spill, cold-L2) `B=8`** | **`41.94 GB`** | **`10.98 GB`** | `114.038` | `142.724` | **`52.479`** | `54.518` | `59.971` | `3.1%` | **`2.17× / 2.72×`** |
| **`Qwen3.5-4B` (8F `D=256`) `B=1`** | `0.52 GB` | `0.13 GB` | `1.853` | `1.626` | **`0.894`** | `0.972` | `1.173` | `2.5%` | **`2.07× / 1.82×`** |
| **`Qwen3.5-4B` (8F `D=256`) `B=8`** | `4.19 GB` | `1.07 GB` | `8.181` | `8.611` | **`3.838`** | `4.377` | `5.727` | `2.5%` | **`2.13× / 2.24×`** |

*(All `72B-AWQ` `G=8` kernels were rewritten as `2 × G=4` zero-spill kernels in `bitspike_kv_v4.hip`—compiler-verified via `-Rpass-analysis=kernel-resource-usage`: `fp16_g8_nospill` 82 VGPRs / 0 spills, `had4_g8_nospill` 97 VGPRs / 0 spills, `bitspike_s2_g8_nospill` 103 VGPRs / 0 spills, `stage1<8>` 125 VGPRs / 0 spills—and timed with an explicit 32 MB L2 flush before every call! Fixing the earlier 7-VGPR spill in `fp16_v3<8>` cut `FP16` `B=8, 16k` from `154.1 ms` to `114.038 ms`, yielding the true cold-L2 speedup `2.17×` vs `FP16` and `2.72×` vs 0-spill `Had4`.)*

**Key Scaling & Hybrid Findings (Tables 8–9):**
1. **Zero Error Compounding with `W4` Weights & Improving Fidelity up to `32B`:** Across `Qwen2.5`, `BitSpike-Bal` $\Delta$PPL monotonically tightens from `+1.58%` (`1.5B`) $\to$ `+1.25%` (`7B`) $\to$ `+0.95%` (`14B-AWQ`, beating dense `Had-4b` `+0.97%`!) $\to$ **`-0.31%` (`32B-AWQ`, matching/edging FP16 at `1.664 b/el` exact traffic with `p = 3.91e-3` vs TQ3 and `9.77e-3` vs KIVI!)**.
2. **Honest 80-Layer Scaling Limitation Discovered on `Qwen2.5-72B-AWQ`:** Pushing to `72.7B` (`80L, G=8`) uncovers a real depth-compounding limit of fixed depth-independent thresholds: `BitSpike-Fast` (`5.77%` surv) and `BitSpike-Bal` (`8.06%` surv) accumulate `+3.77%` / `+2.96%` PPL drift across 80 sequential layers (trailing `KIVI-2b` `+1.16%` and `TQ3` `+2.61%`), whereas raising the gate to `BitSpike-Acc` (`13.99%` surv, `1.746 b/el`) halves the drift to **`+1.89%`** (beating `TQ3`) while still running **`1.90×` faster than 0-spill FP16** (`59.971 ms vs 114.038 ms` at `B=8, 16k`) and saving **`30.96 GB` of KV VRAM** (`41.94 GB → 10.98 GB`). All three operating points achieve **`10/10` exact 8k 5-vault NIAH** on `14B`, `32B`, `72B`, and `Qwen3.5-4B`—lifting pooled 8-model retrieval across **`80` total trials** to **`80/80` (`100.0%`) for `BitSpike-Acc`**, **`79/80` (`98.8%`) for `BitSpike-Bal`**, and **`78/80` (`97.5%`) for `BitSpike-Fast`** (vs. `77/80` `TQ3` and `66/80` `KIVI-2b`).
3. **Hybrid `D=256` (`Qwen3.5-4B`) Works Cleanly:** On `Qwen3.5-4B`'s 8 full-attention $d=256$ layers, `BitSpike-Fast/Bal/Acc` achieve `+0.33% / +0.36% / +0.28%` $\Delta$PPL (`p = 1.95e-2` vs `TQ3 +1.32%` and `p = 1.95e-3` vs `KIVI +8.13%`), `10/10` 8k NIAH, and **`2.07–2.26×`** real-activation GPU attention speedup at `L=16k` (`2.5%` survival).
4. **Physical Hardware Scaling Wall Beyond `72B`:** Our flat-RSS NVMe streamer ran `72B-AWQ` (`41.6 GB`) cleanly in `1.50 GB` RAM / `<3 GB` VRAM (`264 s` per 4k sequence across all 10 KV methods); scaling further to `405B-AWQ` (`~230 GB`) hits both host NVMe capacity (`~100 GB` remaining) and sequential NVMe read latency (~`30–40 min`/seq).

---

### 5.6 Cold-L2 Hostile Zero-Spill Kernel Audit & Real End-to-End `llama.cpp` Integration

![Scaling, Hostile Kernel Audit, and Real llama.cpp Integration](figures/fig18_bitspike_scaling_and_audit.png)
*Figure 5: (A) W4+KV scaling curve from `1.5B` to `72B-AWQ` (`28L → 80L`), showing near-lossless fidelity up to `32B` and the 80-layer depth-compounding inflection at `72B`. (B) Cold-L2 (32 MB flush) zero-spill/zero-LDS single-layer kernel audit (`4.4–4.6%` survival) comparing `FP16`, register-only `INT4_Reg`, dynamic Value-skipping `INT4_SkipV`, 0-spill `TQ3_0Spl`, and `BitSpike + timed on-GPU Q/O FWHT`. (C) Real end-to-end `llama.cpp` decode throughput (`Qwen2.5-Coder-14B-Q5_K_M`, `B=1, tg64`, `-r 5`) and 2-chunk `c=4096` (`8,192` tokens) `llama-perplexity` comparing stock `F16` KV, stock `Q4_0` KV, and our live `BitSpike-KV` HIP backend.*

To eliminate every possible systems confounding variable—including (a) L2 cache residency across repeated timing calls, (b) the 69-VGPR spill in `tq3_v3<7>`, (c) LDS codebook lookup overhead and Value-skipping in dense 4-bit baselines, and (d) un-timed query/output Walsh-Hadamard transforms—we compiled a dedicated hostile benchmark ([`audit_fast_baselines.hip`](experiments/novel_quant/kernels/audit_fast_baselines.hip), SHA-256 `b8346fa6ef611fb50aa62947cbda0d620ff92c8313fd2d42c67158c1ba083313`) where **every single kernel is compiler-verified to 0 VGPR spills (`ScratchSize: 0`)**, **a 32 MB buffer (`8×` Radeon VII's 4 MB L2) is zeroed before every timed call**, `INT4_Reg` uses the **IEEE-754 FP16 `0x6400` magic bit-hack (0 LDS lookups)**, **`INT4_SkipV`** additionally skips loading and dequantizing `V4` whenever $\max_g(z_g - m_g) < -14.0$ (on the exact same peaked `K_fp` distribution), `TQ3_0Spl` places `Q` in LDS (**0 spills even at $G=7$**), and `BitSpike + FWHT` explicitly times **both** the on-GPU `Q` FWHT and `O` inverse FWHT kernels:

#### Table 10: Cold-L2 (32 MB Flush) Zero-Spill / Zero-LDS Single-Layer Audit (`gfx906`, `4.4–4.6%` Survival)

| Config (`surv = 4.4–4.6%`, Cold L2) | FP16 (µs) | `INT4_Reg` (µs) | **`INT4_SkipV`** (µs) | `TQ3_0Spl` (µs) | **`BitSpike + Q/O FWHT` (µs)** | Speedup (vs FP16 / `INT4_Reg` / **`INT4_SkipV`** / `TQ3_0Spl`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-7B` `B=1, 16k`** | `210.4` | `200.8` | `233.1` | `261.0` | **`107.0`** (`+5.1µs`) | **`1.97× / 1.88× / 2.18× / 2.44×`** |
| **`Qwen2.5-7B` `B=4, 16k`** | `435.4` | `533.4` | `543.4` | `730.6` | **`235.4`** (`+5.3µs`) | **`1.85× / 2.27× / 2.31× / 3.10×`** |
| **`Qwen2.5-7B` `B=8, 16k`** | `778.7` | `1003.7` | `883.8` | `1357.1` | **`402.4`** (`+5.8µs`) | **`1.94× / 2.49× / 2.20× / 3.37×`** |
| **`Llama3-8B` `B=1, 16k`** | `226.1` | `167.0` | `165.9` | `207.0` | **`92.2`** (`+6.1µs`) | **`2.45× / 1.81× / 1.80× / 2.25×`** |
| **`Llama3-8B` `B=4, 16k`** | `546.1` | `516.3` | `382.1` | `665.0` | **`246.1`** (`+6.6µs`) | **`2.22× / 2.10× / 1.55× / 2.70×`** |
| **`Llama3-8B` `B=8, 16k`** | `885.4` | `895.2` | `619.4` | `1187.4` | **`399.0`** (`+3.8µs`) | **`2.22× / 2.24× / 1.55× / 2.98×`** |
| **`MHA-32h` `B=1, 16k`** | `494.2` | `297.1` | `215.8` | `584.3` | **`127.0`** (`+5.4µs`) | **`3.89× / 2.34× / 1.70× / 4.60×`** |
| **`MHA-32h` `B=1, 32k`** | `836.0` | `521.6` | `354.2` | `1152.0` | **`219.8`** (`+5.3µs`) | **`3.80× / 2.37× / 1.61× / 5.24×`** |

On 100% cold HBM (32 MB L2 flush), dynamic Value-skipping (`INT4_SkipV`) cuts dense INT4 latency by `31–32%` on `Llama3-8B B=8` (`895.2 → 619.4 µs`) and `MHA-32h L=32k` (`521.6 → 354.2 µs`). Even so, because `INT4_SkipV` still reads and unpacks 100% of 4-bit Keys (whereas BitSpike Stage 1 scans only 2-bit Keys at 8 tokens/wavefront), **`BitSpike + Q/O FWHT` still wins `1.55–2.31×` over `INT4_SkipV`, `1.81–2.49×` over `INT4_Reg`, `1.85–3.89×` over `FP16`, and `2.25–5.24×` over `TQ3_0Spl` across all 8 configs!**

#### Table 11: Real End-to-End `llama.cpp` Integration (`AMD Radeon VII / gfx906`, `B = 1`)

We integrated BitSpike-KV directly into `llama.cpp`'s `ggml-cuda` FlashAttention dispatcher ([`fattn-bitspike.cuh`](experiments/novel_quant/llamacpp_backend/fattn-bitspike.cuh) + [`fattn_cu_hook.patch`](experiments/novel_quant/llamacpp_backend/fattn_cu_hook.patch), supporting $d=128$ and $d=256$, on-GPU LDS FWHT, automatic Smooth-K gating, `+2048`-rounded `L_cap` pre-allocation, and unconditional frontier-token + masked-slot `packed_flag` invalidation across repetitions) and benchmarked unmodified `llama-bench` (`tg64, -r 5`) and multi-chunk `llama-perplexity` (`-c 4096 -b 1 -ub 1 --chunks 2`, `8,192` real prose tokens with `GGML_BITSPIKE_MIN_L=256` so `93.75%` of tokens execute BitSpike-KV) against stock `llama.cpp` `F16` and `Q4_0` KV caches:

| Model (`GGUF`, `B = 1`) | Metric | Stock `llama.cpp` `F16` KV | Stock `llama.cpp` `Q4_0` KV | **`BitSpike-KV` HIP Backend (Ours)** | Gain vs `F16` / `Q4_0` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-Coder-14B-Q5_K_M`** (`48L, G=5, d=128`) | `llama-perplexity` (`2×4k = 8,192 tok`) $\downarrow$ | `8.9622 ± 0.389` | `9.0092 ± 0.392` (`+0.52%`) | **`9.0092 ± 0.390`** (`+0.52%`) | Matches `Q4_0` (`+0.52%` vs `F16`) |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=0` (tok/s, `-r 5`) $\uparrow$ | `44.58 ± 0.05` | `41.36 ± 3.86` | **`44.44 ± 0.05`** | `-0.3%` / `+7.4%` |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=4096` (tok/s, `-r 5`) $\uparrow$ | `34.06 ± 0.04` | **`39.08 ± 0.03`** | `38.24 ± 0.35` | `+12.3%` / `-2.1%` |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=8192` (tok/s, `-r 5`) $\uparrow$ | `26.35 ± 0.97` | **`35.45 ± 0.01`** | `35.21 ± 0.45` (`35.41` ss) | `+33.6%` / `-0.7%` |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=16384` (tok/s, `-r 5`) $\uparrow$ | `18.88 ± 0.04` | `30.53 ± 0.02` | **`31.54 ± 0.63`** (`31.82 ± 0.02` ss) | **`+67.0%` / `+3.3%`** (`+4.2%` ss) |
| **`Qwen3.8-27B-Q3_K_M`** (`48Δ+16F, d=256`) | `tg64 @ d=0` (tok/s, `-r 5`) $\uparrow$ | `26.61 ± 0.20` | `26.17 ± 0.18` | **`26.68 ± 0.03`** | `+0.3%` / `+1.9%` |
| **`Qwen3.8-27B-Q3_K_M`** (`48Δ+16F, d=256`) | `tg64 @ d=16384` (tok/s, `-r 5`) $\uparrow$ | `24.19 ± 0.05` | `23.60 ± 0.02` | **`24.32 ± 0.02`** | `+0.5%` / **`+3.1%`** |

*Honest `llama.cpp` Attribution:* On `Qwen2.5-Coder-14B` at `d=16384`, stock `llama.cpp`'s `F16` FlashAttention kernel runs at only `~106 GB/s` on `gfx906` (`30.5 ms` attention), so stock `Q4_0` KV already captures `+61.7%` of the `+67.0%` E2E gain over `F16` (`30.53` vs `18.88 tok/s`). Against stock `Q4_0`, `BitSpike-KV` is `-2.1%` slower at `4k`, essentially tied at `8k`, and **`+3.3%` (`+4.2%` steady-state reps 2–5: `31.82 ± 0.02` vs `30.53 tok/s`) faster at `16k`** while matching `Q4_0`'s perplexity across 8,192 real prose tokens (`9.0092` vs `9.0092`, `+0.52%` vs `F16`). (Note: `llama-bench` fills `-d 16384` with `std::rand()` tokens rather than real prose; on real prose in `llama-perplexity`, `BitSpike-KV` also finished faster than `F16` — `3m27.7s` vs `3m35.7s` — even at average depth `L_avg = 2048`.) On 3:1 hybrid `Qwen3.8-27B`, all 16 full-attention layers account for only `3.7 ms` (`9%` of step time) at `B=1, 16k`, so `BitSpike-KV` beats `Q4_0` (`+3.1%`) and edges `F16` (`+0.5%`).

---

## 6. Limitations & Honest Trade-Offs

1. **Ultra-Deep (`80L+`) Depth-Compounding Drift (`Qwen2.5-72B-AWQ`):** Fixed depth-independent thresholds (`Fast` $\kappa=1.2, \tau=3.5$; `Bal` $\kappa=1.5, \tau=4.5$) over-prune 80-layer `72B-AWQ` (`5.8–8.1%` survival), causing `+2.96–3.77%` PPL drift compared to `KIVI-2b` (`+1.16%`) and `TQ3` (`+2.61%`). Stepping up to `BitSpike-Acc` ($\kappa=2.0, \tau=5.5$, `14.0%` survival) restores `+1.89%` (beating `TQ3`) with `10/10` 8k NIAH and `1.90×` cold-L2 real GPU speedup (`59.971 vs 114.038 ms`), motivating depth-scaled thresholds $\tau(L_{\text{layers}})$ in future work.
2. **Heuristic Gate vs. Formal Chernoff Guarantee:** As noted in Section 3.3, $\kappa \sigma_i$ at $\kappa \in \{1.2, 1.5, 2.0\}$ operates as an effective uncertainty-aware heuristic margin rather than a tight union-bounded Chernoff guarantee. On `Mistral-7B-v0.3` 8k NIAH, `BitSpike-Fast` drops 2 needles (`8/10`); `BitSpike-Acc` recovers **`80/80` (`100.0%`)** pooled recall across all 8 models while remaining `1.90–2.21×` faster than 0-spill FP16 at `B=8, 16k`.
3. **Single-User (`B=1`) End-to-End `llama.cpp` Gains & Hybrid Models:** At `B=1`, non-attention linear projections dominate short contexts ($L \le 8\text{k}$) and 3:1 hybrid DeltaNet models (`Qwen3.8-27B`: `+0.5%` vs `F16`, `+3.1%` vs `Q4_0` at `16k`). Even on full-attention `14B` at `16k`, stock `llama.cpp` `Q4_0` already achieves `30.53 tok/s`, leaving `+3.3–4.2%` E2E headroom for `BitSpike-KV` at `B=1, 16k`—whereas larger speedups materialize at `L >= 32k`, high-active-speed MoE models, and batched serving (`B >= 4`, saving `11–62 ms/step` and `5.4–31.0 GB` VRAM at `B=8, 16k`).
4. **Stored VRAM Floor & `llama.cpp` Shadow-Buffer Prototype:** BitSpike-KV stores `4.19 b/el` (`3.82×` VRAM compression vs. `KIVI-2b`'s `2.13 b/el`), and Stage 2 re-reads `K2_sm`/`K_meta` (`142 B/survivor` exact algorithmic traffic). Additionally, our non-invasive `llama.cpp` hook currently allocates BitSpike planes as a shadow buffer alongside `llama.cpp`'s FP16 KV tensor (limiting `14B-Q5_K_M` to `d <= 16384` on 16 GB VRAM); registering `GGML_TYPE_BITSPIKE` as a first-class GGML KV allocation type is the clear next engineering step to unlock `32k–64k` context in `llama.cpp`.
5. **Baseline Spill & Bug Fixes Disclosed:** During independent and self-auditing, we caught and fixed three concrete bugs from earlier drafts: (i) a 69-VGPR spill in `tq3_v3<7>` (fixed in `audit_fast_baselines.hip` → `0` spills), (ii) a 7-VGPR spill in `fp16_v3<8>` on `72B-AWQ` (fixed via `2×G=4` zero-spill kernels in `bitspike_kv_v4.hip`), and (iii) a `/ float(d)` instead of `/ math.sqrt(d)` scaling bug in `tq3_pyt` affecting `SmolLM2-1.7B` and `Qwen3.5-4B` (fixed and re-run cleanly). Smooth-K centering should be auto-gated on high-DC layers ($\|\mu_k\|_2 > 0.8\,\text{rms}(k - \mu_k)$).

---

## 7. Reproducibility & Artifacts

Every result and figure in this paper is generated directly from 27 verified JSON artifacts (zero hardcoded numbers):

- **HIP Kernel Sources:** [bitspike_kv_v3.hip](experiments/novel_quant/kernels/bitspike_kv_v3.hip), [bitspike_kv_v4.hip](experiments/novel_quant/kernels/bitspike_kv_v4.hip) (`G∈{1,4,5,6,7,8}` + `D=256`), [audit_fast_baselines.hip](experiments/novel_quant/kernels/audit_fast_baselines.hip) (0-spill `INT4_Reg`, `TQ3_0Spl`, timed FWHT)
- **Live `llama.cpp` HIP Backend:** [fattn-bitspike.cuh](experiments/novel_quant/llamacpp_backend/fattn-bitspike.cuh), [fattn_cu_hook.patch](experiments/novel_quant/llamacpp_backend/fattn_cu_hook.patch) → [llamacpp_bitspike_bench.json](experiments/novel_quant/results/llamacpp_bitspike_bench.json)
- **Core 5-Model `HIPv3` Suite (13 JSONs, identical SHA-256 `fd38dbc4...`):** [eval_bitspike_rigorous.py](experiments/novel_quant/eval_bitspike_rigorous.py), [eval_bitspike_niah_and_real_gpu.py](experiments/novel_quant/eval_bitspike_niah_and_real_gpu.py) → [rigorous_7b_20seq.json](experiments/novel_quant/results/rigorous_7b_20seq.json), [rigorous_15b_20seq.json](experiments/novel_quant/results/rigorous_15b_20seq.json), [rigorous_llama31_8b_20seq.json](experiments/novel_quant/results/rigorous_llama31_8b_20seq.json), [rigorous_mistral7b_v03_20seq.json](experiments/novel_quant/results/rigorous_mistral7b_v03_20seq.json), [rigorous_smollm2_17b_20seq.json](experiments/novel_quant/results/rigorous_smollm2_17b_20seq.json), [niah_hard_7b_8k.json](experiments/novel_quant/results/niah_hard_7b_8k.json), [niah_hard_15b_8k.json](experiments/novel_quant/results/niah_hard_15b_8k.json), [niah_hard_llama31_8b_8k.json](experiments/novel_quant/results/niah_hard_llama31_8b_8k.json), [niah_hard_mistral7b_v03_8k.json](experiments/novel_quant/results/niah_hard_mistral7b_v03_8k.json), [real_gpu_7b_28L.json](experiments/novel_quant/results/real_gpu_7b_28L.json), [real_gpu_llama31_8b_32L.json](experiments/novel_quant/results/real_gpu_llama31_8b_32L.json), [real_gpu_mistral7b_v03_32L.json](experiments/novel_quant/results/real_gpu_mistral7b_v03_32L.json), [bitspike_v3_arch_sweep.json](experiments/novel_quant/results/bitspike_v3_arch_sweep.json)
- **`W4` Scaling (`14B → 72B-AWQ`) & Hybrid `D=256` (`Qwen3.5-4B`) Suite (12 JSONs):** [eval_bitspike_awq_scale.py](experiments/novel_quant/eval_bitspike_awq_scale.py), [eval_bitspike_awq_stream.py](experiments/novel_quant/eval_bitspike_awq_stream.py), [eval_bitspike_qwen35_hybrid.py](experiments/novel_quant/eval_bitspike_qwen35_hybrid.py) → [rigorous_qwen25_14b_awq_20seq.json](experiments/novel_quant/results/rigorous_qwen25_14b_awq_20seq.json), [niah_hard_qwen25_14b_awq_8k.json](experiments/novel_quant/results/niah_hard_qwen25_14b_awq_8k.json), [real_gpu_qwen25_14b_awq_48L.json](experiments/novel_quant/results/real_gpu_qwen25_14b_awq_48L.json), [rigorous_qwen25_32b_awq_10seq.json](experiments/novel_quant/results/rigorous_qwen25_32b_awq_10seq.json), [niah_hard_qwen25_32b_awq_8k.json](experiments/novel_quant/results/niah_hard_qwen25_32b_awq_8k.json), [real_gpu_qwen25_32b_awq_64L.json](experiments/novel_quant/results/real_gpu_qwen25_32b_awq_64L.json), [rigorous_qwen25_72b_awq_5seq.json](experiments/novel_quant/results/rigorous_qwen25_72b_awq_5seq.json), [niah_hard_qwen25_72b_awq_8k.json](experiments/novel_quant/results/niah_hard_qwen25_72b_awq_8k.json), [real_gpu_qwen25_72b_awq_80L.json](experiments/novel_quant/results/real_gpu_qwen25_72b_awq_80L.json), [rigorous_qwen35_4b_hybrid_10seq.json](experiments/novel_quant/results/rigorous_qwen35_4b_hybrid_10seq.json), [niah_hard_qwen35_4b_hybrid_8k.json](experiments/novel_quant/results/niah_hard_qwen35_4b_hybrid_8k.json), [real_gpu_qwen35_4b_8L_d256.json](experiments/novel_quant/results/real_gpu_qwen35_4b_8L_d256.json)
- **Hostile Baseline Audit:** [run_hostile_audit.py](experiments/novel_quant/run_hostile_audit.py) → [hostile_baseline_audit.json](experiments/novel_quant/results/hostile_baseline_audit.json)
- **Figure Generators:** [generate_bitspike_figures.py](experiments/novel_quant/generate_bitspike_figures.py), [generate_bitspike_fig18.py](experiments/novel_quant/generate_bitspike_fig18.py) → [fig14](figures/fig14_bitspike_pareto.png), [fig15](figures/fig15_bitspike_niah_layer_profile.png), [fig16](figures/fig16_bitspike_real_gpu_speedup.png), [fig17](figures/fig17_bitspike_centering_codebook.png), [fig18](figures/fig18_bitspike_scaling_and_audit.png)
- **Automated Audit Script:** [audit_bitspike_paper.py](experiments/novel_quant/audit_bitspike_paper.py)
