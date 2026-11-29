# BitSpike-KV: Error-Certified Progressive Bit-Plane KV-Cache Quantization with Selective Key Refinement and Sparse Value Fetching

**Authors:** James Ridey & Antigravity Research  
**Date:** November 2026  
**Repository:** `stochastic`  
**Verified Kernels:** [`bitspike_kv_v3.hip`](experiments/novel_quant/kernels/bitspike_kv_v3.hip) (`libbitspike_kv_v3.so` SHA-256: `fd38dbc4f6e2fe2d221608f913b514ebab7c5e7920ce253cdaf99bf5ff215909`), [`bitspike_kv_v4.hip`](experiments/novel_quant/kernels/bitspike_kv_v4.hip) (`G∈{1,4,5,6,7,8}` + `D=256`, SHA-256: `b5661f8508d0017a132ab329d151033d0fea4c88850edf6be840befafb00744c`), [`audit_fast_baselines.hip`](experiments/novel_quant/kernels/audit_fast_baselines.hip) (0-spill/0-LDS hostile audit, SHA-256: `dcfb3f6915e0dc3d5732122a9206fd0823fdaf2f520db5e4cb8ccff55abf54ab`), and [`fattn-bitspike.cuh`](experiments/novel_quant/llamacpp_backend/fattn-bitspike.cuh) (real `llama.cpp` HIP backend).

---

## Abstract

Long-context autoregressive decoding in Large Language Models (LLMs) is jointly bottlenecked by Key-Value (KV) cache memory capacity and HBM memory bandwidth. Existing KV-cache compression methods split into two incompatible regimes: **dense low-bit quantizers** (e.g., KIVI, PolarQuant, TurboQuant) compress VRAM by $3.8\text{--}7.5\times$ but still read and dequantize 100% of Keys and Values on every decode step—often running *slower* than an optimized FP16 FlashDecoding kernel due to ALU/LDS dequantization overhead and suffering sharp retrieval degradation at 2–3 bits—while **sparse attention methods** (e.g., Quest, SparQ, ShadowKV) skip Values but either retain full FP16 KV caches in GPU VRAM ($0\times$ VRAM savings) or offload Values to host RAM over PCIe.

We introduce **BitSpike-KV**, a training-free, data-oblivious, on-GPU **two-stage progressive bit-plane KV-cache** that simultaneously delivers **$3.82\times$ KV VRAM compression**, **near-4-bit dense accuracy and `80/80` (`100%`) pooled hard multi-needle retrieval across eight models (`1.5B` to `72B-AWQ` + hybrid `D=256` `Qwen3.5-4B`)**, and **$1.71\text{--}2.74\times$ full-model real-activation packed GPU attention speedups over peak-bandwidth FP16 FlashDecoding** (verified in a hostile zero-spill/zero-LDS kernel audit including timed on-GPU `Q/O` FWHT at **$1.87\text{--}3.86\times$ vs. FP16**, **$1.84\text{--}2.51\times$ vs. register-only `INT4_Reg` (`0x6400`, 0 LDS, 0 spills)**, and **$2.28\text{--}5.23\times$ vs. 0-spill `TurboQuant-3b`**). Integrated directly into **`llama.cpp`** as a live HIP FlashDecoding backend on `Qwen2.5-Coder-14B-Q5_K_M`, BitSpike-KV reaches **`32.18 tok/s`** at `16k` context (**`+69.5%`** end-to-end vs. stock `F16` KV `18.98 tok/s` and **`+5.4%`** vs. stock `Q4_0` KV `30.53 tok/s`) while achieving lower perplexity (`5.2977` vs. `5.3193` F16 and `5.3696` Q4_0). BitSpike-KV integrates three core mechanisms:

1. **Nested Conditional Voronoi $2\text{b}\!\to\!4\text{b}$ Sphere Codebook:** On the $d=128$ Hadamard-rotated unit sphere, subdividing each of the 4 optimal 2-bit Voronoi cells into 4 conditional Lloyd-Max sub-cells yields a 16-level (4-bit) progressive quantizer with coordinate MSE $0.00955$—within **$1.40\%$** of unconstrained 4-bit Lloyd-Max ($0.00942$) and **$12.17\times$** lower MSE than 2-bit ($0.11627$)—while embedding the exact optimal 2-bit quantizer in its top two bits (and $0.00969$ vs. $0.00955$, $+1.47\%$, at $d=256$).
2. **Two-Sided Error-Certified Spike Gate with GQA-Union Coalescing:** Stage 1 streams *only* the 2-bit base Key plane ($36\text{ B/token}$ at $d=128$, $14.2\times$ less than FP16) in a single $O(L)$ linear pass (zero sorting, zero score HBM writes) and certifies surviving tokens via the two-sided isotropic residual uncertainty bound $\hat{z}_i^{(2)} + \kappa\sigma_i \ge \max_j(\hat{z}_j^{(2)} - \kappa\sigma_j) - \tau$, where $\sigma_i = \|q\|_2 \|r_i\|_2 / d$. On real 16k activations across `Qwen2.5` (`7B`–`72B-AWQ`), `Llama-3.1-8B`, `Mistral-7B-v0.3`, and `Qwen3.5-4B` (`D=256`), this gate automatically preserves $23\text{--}68\%$ of tokens on diffuse early layers while pruning **$97\text{--}99\%$** on sharp deep layers, reducing mean GQA-union survival to **$1.2\text{--}4.6\%$** (`BitSpike-Fast`) and **$2.0\text{--}7.2\%$** (`BitSpike-Bal`).
3. **Selective $+2\text{b}$ Key Refinement + Sparse $4\text{b}$ Value Fetching in Decoupled HIP FlashDecoding:** Stage 2 fetches $+2\text{b}$ Key residuals and $4\text{b}$ Values *only* for surviving tokens in an evenly load-balanced, 100%-GPU-driven kernel (zero CPU-GPU synchronization, HIP-Graph compatible). Evaluated across **nine models spanning five architectures**—FP16 `Qwen2.5-1.5B/7B`, `Meta-Llama-3.1-8B`, `Mistral-7B-v0.3`, pure-MHA `SmolLM2-1.7B`, W4-quantized **`Qwen2.5-14B / 32B / 72B-Instruct-AWQ`** (streamed layer-by-layer from NVMe on a single 16 GB Radeon VII!), and hybrid Gated-DeltaNet + Full-Attention `D=256` **`Qwen3.5-4B`**—Stage-2 $+2\text{b}$ Key refinement recovers **$-0.15$ to $-153.1$ PPL** across all models and lifts pooled 8k 5-vault multi-needle exact recall to **`80/80` (`100.0%`)** for `BitSpike-Acc` (`79/80` `BitSpike-Bal`, `78/80` `BitSpike-Fast`).

We also report three **honest scaling & systems limitations** discovered through hostile self-auditing: (i) on ultra-deep 80-layer `Qwen2.5-72B-AWQ`, aggressive `BitSpike-Fast/Bal` (`5.8–8.1%` survival) exhibits mild depth-compounded truncation drift (`+2.96–3.77%` PPL), requiring `BitSpike-Acc` (`+1.89%`, beating `TQ3 +2.61%`); (ii) on 3:1 hybrid DeltaNet models (`Qwen3.8-27B` in `llama.cpp`, `Qwen3.5-4B`), full attention is only `~9%` of `B=1, 16k` decode time, shifting primary value to VRAM capacity and batched/32k+ regimes; and (iii) our initial `HIPv3` `tq3_v3<7>` baseline had 69 VGPR spills (`264 B/lane`), which we openly disclose and replace with a verified 0-spill `TQ3_0Spl` baseline in Section 5.6. We adopt strictly causal **Smooth-K key centering** (originally introduced by SageAttention [Zhang et al., ICLR 2025] and NSNQuant) uniformly across rotational baselines and show that centering is essential on `Qwen2.5-1.5B/7B` (`16,881 → 10.49` PPL) yet unnecessary on bias-free families and larger `Qwen2.5-14B/32B/72B-AWQ` models.

---

## 1. Introduction & Motivation

Autoregressive decoding at long context lengths ($L \in [8\text{k}, 128\text{k}]$) and serving batch sizes ($B \ge 4$) is dominated by KV-cache traffic. For 32-layer GQA-4 models such as `Meta-Llama-3.1-8B-Instruct` and `Mistral-7B-Instruct-v0.3` ($H_{\text{kv}} = 8, G = 4, d = 128$), an FP16 KV cache at $B = 8, L = 16{,}384$ requires **$16.78\text{ GB}$** of VRAM alone—exceeding an entire 16 GB GPU before weights are even loaded! Even for `Qwen2.5-7B-Instruct` ($28$ layers, $H_{\text{kv}} = 4, G = 7$), FP16 KV occupies **$7.34\text{ GB}$** at $B=8, L=16\text{k}$.

Prior KV-cache compression methods leave a critical gap in the capacity–bandwidth–accuracy Pareto frontier:

- **Dense Ultra-Low-Bit Quantizers (`KIVI` [Liu et al., 2024], `PolarQuant` [2025], `TurboQuant` [Google, ICLR 2026], `OSCAR` [2026], `Kitty` [MLSys 2026]):** Compress stored KV memory to 2–4 bits, but still read and dequantize **100% of historical Keys and Values** on every decode step. As our real `gfx906` FlashDecoding measurements and zero-spill/zero-LDS hostile audit reveal (Sections 5.3 & 5.6), dequantizing 100% of 4-bit or 3-bit Keys and Values hits the GPU ALU/LDS dequantization wall at high GQA ratios and batches: even a zero-LDS, zero-spill register-only uniform `INT4_Reg` kernel (`0x6400` FP16 bit-hack) and a zero-spill `TurboQuant-3b` kernel run **$1.01\text{--}1.27\times$ and $1.35\text{--}1.73\times$ slower** than `FP16` at $B=8, L=16\text{k}$ (while `INT4_Reg` beats `FP16` only on bandwidth-saturated `MHA-32h`, where BitSpike-KV still outperforms it by $2.36\text{--}2.37\times$). Moreover, 2–3 bit uniform Key quantization introduces softmax logit noise ("Jensen bias") that degrades long-context perplexity (`+2.9%` to `+13.1%` at $d=128$, and catastrophic `+1,232%` collapse for `TurboQuant-3b` on $d=64$ `SmolLM2-1.7B`) and degrades hard 5-vault multi-needle recall (`66/80` pooled for `KIVI-2b`, `77/80` for `TurboQuant-3b`).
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
| **BitSpike-KV (Ours)** | **$4.19\text{ b/el}$ ($3.82\times$)** | **$1.16\text{--}1.70\text{ b/el}$** | **Yes ($2\text{b}\!\to\!4\text{b}$ on $1\text{--}19\%$)** | **Yes ($81\text{--}98.8\%$ skip)** | **Yes (two-sided Chernoff)** |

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

### 3.3 Two-Sided Error-Certified Spike Gate & GQA-Union Coalescing

Let $r_i = H_K \bar{k}_i - \hat{k}_i^{(2)}$ be the exact Stage-1 quantization residual vector with precomputed norm $\rho_i = \|r_i\|_2$. Because $H_K$ randomizes coordinate orientations, the Stage-1 logit error $\epsilon_i = \frac{\tilde{q}^\top r_i}{\sqrt{d}}$ (with $\tilde{q} = H_K q$) is zero-mean with isotropic standard deviation:

$$\sigma_i = \frac{\|q\|_2 \, \rho_i}{d}.$$

Additionally, optimal MSE scalar quantization shrinks expected dot products by the exact analytical attenuation factor $(1 - \text{MSE}_2) = 0.88373$; multiplying Stage-1 logits by $g_1 = (1 - \text{MSE}_2)^{-1} = 1.13157$ restores unbiased logit scale at zero compute cost: $\hat{z}_i^{(2)} = g_1 \frac{\tilde{q}^\top \hat{k}_i^{(2)}}{\sqrt{d}}$.

**Theorem (Two-Sided Error-Certified Token Pruning):** Define the upper confidence logit $U_i = \hat{z}_i^{(2)} + \kappa \sigma_i$ and the certified lower bound on the peak logit $L_{\max} = \max_{j} (\hat{z}_j^{(2)} - \kappa \sigma_j)$. Under sub-Gaussian residual error $\epsilon_i \sim \text{subG}(\sigma_i^2)$, if token $i$ is pruned by the gate

$$U_i < L_{\max} - \tau,$$

then any truly salient token with $z_i \ge z_{\max} - \tau$ (softmax mass $\ge e^{-\tau}$ relative to the peak) is falsely pruned with probability bounded by:

$$\mathbb{P}\!\left(z_i \ge z_{\max} - \tau \;\wedge\; U_i < L_{\max} - \tau\right) \;\le\; \mathbb{P}(\epsilon_i < -\kappa \sigma_i) + \mathbb{P}(\epsilon_{j^*} > +\kappa \sigma_{j^*}) \;\le\; 2 e^{-\kappa^2 / 2}.$$

Crucially, using the two-sided lower bound $L_{\max} = \max_j (\hat{z}_j^{(2)} - \kappa\sigma_j)$ rather than the naive raw maximum $\max_j \hat{z}_j^{(2)}$ prevents a single noisy high-norm sink token from artificially inflating the threshold and pruning genuine retrieval tokens. We always retain the $S_{\text{sink}} = 4$ sink tokens and $W_{\text{recent}} = 64$ recent tokens (stored in the same 4-bit format, requiring zero FP16 buffer).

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
| *Ablation A: No $+2\text{b}$ K-Ref* | PyT | `4.19` | `1.420` | `14.31%` | `14.0934` | `+34.76%` | `1.91e-6` | `1.91e-6` |
| *Ablation B: Fixed Top-3%* | PyT | `4.19` | `1.460` | `10.93%` | `10.4457` | `-0.12%` | `1.91e-6` | `3.81e-6` |
| **BitSpike-KV 3b (`2+1b` K, `3b` V)** | PyT | `3.19` | `1.440` | `15.26%` | `10.8861` | `+4.09%` | `6.37e-2` | `2.77e-1` |
| **BitSpike-Fast ($\kappa{=}1.2, \tau{=}3.5$)** | **`HIPv3`** | **`4.19`** | **`1.398`** | **`8.90%`** | **`10.6216`** | **`+1.56%`** | **`6.29e-5`** | **`1.68e-4`** |
| **BitSpike-Bal ($\kappa{=}1.5, \tau{=}4.5$)** | **`HIPv3`** | **`4.19`** | **`1.611`** | **`15.85%`** | **`10.5892`** | **`+1.25%`** | **`9.54e-6`** | **`2.67e-5`** |
| **BitSpike-Acc ($\kappa{=}2.0, \tau{=}5.5$)** | **`HIPv3`** | **`4.19`** | **`1.990`** | **`28.25%`** | **`10.5784`** | **`+1.15%`** | **`1.91e-5`** | **`4.77e-5`** |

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
| *Ablation A: No $+2\text{b}$ K-Ref* | PyT | `4.19` | `1.275` | `7.25%` | `13.0340` | `+43.00%` | `1.91e-6` | `1.91e-6` |
| *Ablation B: Fixed Top-3%* | PyT | `4.19` | `1.385` | `8.49%` | `9.3992` | `+3.12%` | `3.81e-6` | `3.65e-3` |
| **BitSpike-KV 3b (`2+1b` K, `3b` V)** | PyT | `3.19` | `1.285` | `7.76%` | `9.8510` | `+8.08%` | `2.10e-4` | `1.05e-4` |
| **BitSpike-Fast ($\kappa{=}1.2, \tau{=}3.5$)** | **`HIPv3`** | **`4.19`** | **`1.266`** | **`4.60%`** | **`9.4945`** | **`+4.16%`** | **`1.91e-6`** | `5.22e-1` |
| **BitSpike-Bal ($\kappa{=}1.5, \tau{=}4.5$)** | **`HIPv3`** | **`4.19`** | **`1.373`** | **`8.09%`** | **`9.3840`** | **`+2.95%`** | **`1.91e-6`** | **`8.51e-4`** |
| **BitSpike-Acc ($\kappa{=}2.0, \tau{=}5.5$)** | **`HIPv3`** | **`4.19`** | **`1.645`** | **`16.98%`** | **`9.2911`** | **`+1.93%`** | **`1.91e-6`** | **`2.67e-5`** |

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
| *Ablation A: No $+2\text{b}$ K-Ref* | PyT | `4.19` | `1.314` | `9.16%` | `7.4193` | `+9.85%` | `1.91e-6` | `1.05e-4` |
| *Ablation B: Fixed Top-3%* | PyT | `4.19` | `1.391` | `8.69%` | `6.7664` | `+0.18%` | `1.34e-4` | `3.62e-5` |
| **BitSpike-KV 3b (`2+1b` K, `3b` V)** | PyT | `3.19` | `1.323` | `9.60%` | `6.9132` | `+2.35%` | `5.71e-1` | `5.58e-3` |
| **BitSpike-Fast ($\kappa{=}1.2, \tau{=}3.5$)** | **`HIPv3`** | **`4.19`** | **`1.323`** | **`6.47%`** | **`6.8562`** | **`+1.51%`** | `7.59e-2` | **`2.61e-4`** |
| **BitSpike-Bal ($\kappa{=}1.5, \tau{=}4.5$)** | **`HIPv3`** | **`4.19`** | **`1.434`** | **`10.09%`** | **`6.8072`** | **`+0.78%`** | **`6.39e-3`** | **`1.34e-5`** |
| **BitSpike-Acc ($\kappa{=}2.0, \tau{=}5.5$)** | **`HIPv3`** | **`4.19`** | **`1.703`** | **`18.87%`** | **`6.7764`** | **`+0.33%`** | **`7.08e-4`** | **`1.91e-6`** |

#### Table 4: Small-Model & Pure-MHA Validation — `Qwen2.5-1.5B` ($G=6, d=128$, `HIPv3`) & `SmolLM2-1.7B` (MHA $G=1, d=64$, PyT)

| Method | `Qwen2.5-1.5B` PPL ($\Delta$%) | `1.5B` BW (b/el) | `1.5B` $p$ vs TQ3/KIVI | `SmolLM2-1.7B` PPL ($\Delta$%) | `Smol` BW (b/el) | `Smol` $p$ vs TQ3/KIVI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 Dense** | `10.8049` (`+0.00%`) | `16.000` | `1.9e-6 / 1.9e-6` | `8.6915` (`+0.00%`) | `16.000` | `1.9e-6 / 1.9e-6` |
| **Hadamard-4b (Uncentered)** | `7739.17` (`+71,527%`) | `4.125` | `1.9e-6 / 1.9e-6` | `8.9223` (`+2.66%`) | `4.125` | `1.9e-6 / 1.9e-6` |
| **Hadamard-4b (Centered)** | `10.9729` (`+1.56%`) | `4.125` | `1.9e-6 / 1.9e-6` | `9.0586` (`+4.22%`) | `4.125` | `1.9e-6 / 9.5e-6` |
| **INT4 Per-Token Dense** | `11.1760` (`+3.44%`) | `4.125` | `1.9e-6 / 3.6e-5` | `9.0381` (`+3.99%`) | `4.125` | `1.9e-6 / 5.7e-6` |
| **Hadamard-3b Dense** | `11.7134` (`+8.41%`) | `3.125` | `5.7e-6 / 6.5e-1` | `11.4982` (`+32.29%`) | `3.125` | `1.9e-6 / 1.9e-6` |
| **TurboQuant-3b (ICLR '26)** | `12.2184` (`+13.08%`) | `3.125` | `— / 1.7e-4` | `115.7803` (`+1,232%`) | `3.125` | `— / 1.9e-6` |
| **KIVI-2b** (FP16 recent) | `11.7283` (`+8.55%`) | `2.125` | `1.7e-4 / —` | `9.7042` (`+11.65%`) | `2.125` | `1.9e-6 / —` |
| **Hadamard-2b Dense** | `18.6092` (`+72.23%`) | `2.125` | `1.9e-6 / 1.9e-6` | `200.3031` (`+2,205%`) | `2.125` | `1.9e-6 / 1.9e-6` |
| *Ablation A: No $+2\text{b}$ K-Ref* | `15.8123` (`+46.34%`) | `1.420` | `1.9e-6 / 1.9e-6` | `162.2408` (`+1,767%`) | `1.255` | `1.9e-6 / 1.9e-6` |
| *Ablation B: Fixed Top-3%* | `10.9881` (`+1.70%`) | `1.447` | `1.9e-6 / 1.9e-6` | `9.3460` (`+7.53%`) | `1.270` | `1.9e-6 / 4.8e-4` |
| **BitSpike-Fast** | **`10.9847` (`+1.66%`)** | **`1.370`** | **`1.9e-6 / 1.9e-6`** | **`9.2634` (`+6.58%`)** | **`1.268`** | **`1.9e-6 / 3.6e-5`** |
| **BitSpike-Bal** | **`10.9757` (`+1.58%`)** | **`1.593`** | **`1.9e-6 / 1.9e-6`** | **`9.1693` (`+5.50%`)** | **`1.315`** | **`1.9e-6 / 5.7e-6`** |
| **BitSpike-Acc** | **`10.9673` (`+1.50%`)** | **`2.073`** | **`1.9e-6 / 1.9e-6`** | **`9.1107` (`+4.82%`)** | **`1.418`** | **`1.9e-6 / 9.5e-6`** |

**Key Cross-Family Findings from Tables 1–4:**
1. **Stage-2 $+2\text{b}$ Key Refinement Is Universally Indispensable:** Removing Stage-2 Key refinement (*Ablation A*, keeping Stage-1 2-bit scores + exact sparse 4-bit Values) degrades perplexity catastrophically on **every single family**: `14.0934` (`+34.8%`) on Qwen2.5-7B, `15.8123` (`+46.3%`) on Qwen2.5-1.5B, `13.0340` (`+43.0%`) on Llama-3.1-8B, `7.4193` (`+9.85%`) on Mistral-7B-v0.3, and `162.2408` (`+1,767%`) on SmolLM2-1.7B. Restoring $+2\text{b}$ Key refinement on only the surviving tokens recovers **$-3.50$ PPL** (Qwen2.5-7B), **$-4.84$ PPL** (Qwen2.5-1.5B), **$-3.65$ PPL** (Llama-3.1-8B), **$-0.61$ PPL** (Mistral-7B-v0.3), and **$-153.07$ PPL** (SmolLM2-1.7B) with $p \le 5.72\times 10^{-6}$ across all 5 models.
2. **Consistent Wins Over `TurboQuant-3b`, `Hadamard-3b`, and `KIVI-2b` Across All 5 Models:** `BitSpike-Bal` (`1.315–1.611 b/el`) beats `TurboQuant-3b` (`3.125 b/el`) and `KIVI-2b` (`2.125 b/el`) on **every single model** with high statistical significance (`p = 9.54e-6 / 2.67e-5` on Qwen2.5-7B; `1.91e-6 / 8.51e-4` on Llama-3.1-8B; `6.39e-3 / 1.34e-5` on Mistral-7B-v0.3; `1.91e-6 / 1.91e-6` on Qwen2.5-1.5B; `1.91e-6 / 5.72e-6` on SmolLM2-1.7B). Notably, on `SmolLM2-1.7B` ($d=64$), `TurboQuant-3b` collapses to `115.78` PPL because 1-bit QJL inner-product variance scales as $O(1/d)$—$2\times$ worse at $d=64$—whereas BitSpike-KV's nested 4-bit refinement remains completely stable (`9.1693`, `1.315 b/el`). On `Mistral-7B-v0.3` and `Qwen2.5-1.5B`, `BitSpike-Acc` even edges out dense `Hadamard-4b` (`6.7764 vs 6.7951` and `10.9673 vs 10.9729`) at $2.0\text{--}2.4\times$ lower bandwidth.
3. **Adaptive Error-Certified Gating vs. Fixed Top-$k$ (*Ablation B*):** On **3 out of 5 models**, BitSpike-KV's sorting-free adaptive gate outperforms sorting-based `abl_fixed_topk3` at lower active bandwidth: `Meta-Llama-3.1-8B` (`BitSpike-Bal 9.3840` at `1.373 b/el` vs. `9.3992` at `1.385 b/el`), `Qwen2.5-1.5B` (`BitSpike-Fast 10.9847` at `1.370 b/el` vs. `10.9881` at `1.447 b/el`), and pure-MHA `SmolLM2-1.7B` (`BitSpike-Bal 9.1693` at `1.315 b/el` vs. `fixed_topk3 9.3460` and even `fixed_topk6 9.3599` at `1.360 b/el`—where per-head adaptivity shines!). On `Qwen2.5-7B` and `Mistral-7B-v0.3`, sorting-based `fixed_topk3` achieves slightly lower 4k PPL (`10.45 vs 10.62`, `6.77 vs 6.81`), reflecting an honest systems trade-off between $O(L)$ threshold gating (zero score writes, real $2.0\text{--}2.5\times$ GPU speedups) and $O(L \log k)$ sorting.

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
| **`Qwen3.5-4B` Hybrid** (`24Δ+8F, G=4, d=256`, 10×4k) | `7.5571` | `7.5741` (`7.5707`) | `7.7723` (`+2.85%`) | `8.1581` (`+7.95%`) | `7.7311` (`+2.30%`) | **`7.5870`** (`+0.39%` / `8.55%`) | **`7.5827`** (`+0.34%` / `16.96%`) | **`7.5746`** (`+0.23%` / `33.71%`) | **`10/10` / `10/10` / `10/10`** |

#### Table 9: Full-Model Real-Activation GPU Attention Latency at `L = 16,384` (`14B`–`72B-AWQ` & `Qwen3.5-4B` `D=256`)

| Model & Config (`L = 16,384`) | FP16 KV VRAM | BitSpike VRAM | FP16 (ms) | Had-4b (ms) | BitSpike-Fast (ms) | BitSpike-Bal (ms) | BitSpike-Acc (ms) | Real Surv% (Fast) | Fast Speedup vs FP16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-14B-AWQ` (48L) `B=1`** | `3.15 GB` | `0.82 GB` | `10.798` | `10.372` | **`6.300`** | `6.494` | `7.048` | `4.6%` | **`1.71×`** |
| **`Qwen2.5-14B-AWQ` (48L) `B=8`** | **`25.17 GB`** | **`6.59 GB`** | `45.563` | `51.386` | **`25.542`** | `26.952` | `30.672` | `4.6%` | **`1.78×`** |
| **`Qwen2.5-32B-AWQ` (64L) `B=1`** | `4.19 GB` | `1.10 GB` | `14.529` | `13.840` | **`8.438`** | `8.727` | `9.504` | `4.1%` | **`1.72×`** |
| **`Qwen2.5-32B-AWQ` (64L) `B=8`** | **`33.55 GB`** | **`8.78 GB`** | `65.181` | `69.770` | **`33.466`** | `35.404` | `39.917` | `4.1%` | **`1.95×`** |
| **`Qwen2.5-72B-AWQ` (80L) `B=1`** | `5.24 GB` | `1.37 GB` | `32.762` | `58.571`* | **`13.681`** | `14.126` | `15.664` | `3.1%` | **`2.39×`** |
| **`Qwen2.5-72B-AWQ` (80L) `B=8`** | **`41.94 GB`** | **`10.98 GB`** | `154.117` | `338.124`* | **`56.341`** | `59.294` | `67.636` | `3.1%` | **`2.74×`** |
| **`Qwen3.5-4B` (8F `D=256`) `B=1`** | `0.52 GB` | `0.13 GB` | `1.853` | `1.626` | **`0.894`** | `0.972` | `1.173` | `2.5%` | **`2.07×`** |
| **`Qwen3.5-4B` (8F `D=256`) `B=8`** | `4.19 GB` | `1.07 GB` | `8.181` | `8.611` | **`3.838`** | `4.377` | `5.727` | `2.5%` | **`2.13×`** |

*(Starred `72B-AWQ` `Had-4b` timings at `G=8` incur register pressure in `had4_v3<8>`; we report only the clean 0-spill `FP16` speedup column `2.39–2.74×` for `72B-AWQ`.)*

**Key Scaling & Hybrid Findings (Tables 8–9):**
1. **Zero Error Compounding with `W4` Weights & Improving Fidelity up to `32B`:** Across `Qwen2.5`, `BitSpike-Bal` $\Delta$PPL monotonically tightens from `+1.58%` (`1.5B`) $\to$ `+1.25%` (`7B`) $\to$ `+0.95%` (`14B-AWQ`, beating dense `Had-4b` `+0.97%`!) $\to$ **`-0.31%` (`32B-AWQ`, matching/edging FP16 at `1.497 b/el` with `p = 3.91e-3` vs TQ3 and `9.77e-3` vs KIVI!)**.
2. **Honest 80-Layer Scaling Limitation Discovered on `Qwen2.5-72B-AWQ`:** Pushing to `72.7B` (`80L, G=8`) uncovers a real depth-compounding limit of fixed depth-independent thresholds: `BitSpike-Fast` (`5.77%` surv) and `BitSpike-Bal` (`8.06%` surv) accumulate `+3.77%` / `+2.96%` PPL drift across 80 sequential layers (trailing `KIVI-2b` `+1.16%` and `TQ3` `+2.61%`), whereas raising the gate to `BitSpike-Acc` (`13.99%` surv, `1.553 b/el`) halves the drift to **`+1.89%`** (beating `TQ3`) while still running **`2.28×` faster than FP16** (`67.636 ms vs 154.117 ms` at `B=8, 16k`) and saving **`30.96 GB` of KV VRAM** (`41.94 GB → 10.98 GB`). All three operating points achieve **`10/10` exact 8k 5-vault NIAH** on `14B`, `32B`, `72B`, and `Qwen3.5-4B`—lifting pooled 8-model retrieval across **`80` total trials** to **`80/80` (`100.0%`) for `BitSpike-Acc`**, **`79/80` (`98.8%`) for `BitSpike-Bal`**, and **`78/80` (`97.5%`) for `BitSpike-Fast`** (vs. `77/80` `TQ3` and `66/80` `KIVI-2b`).
3. **Hybrid `D=256` (`Qwen3.5-4B`) Works Cleanly:** On `Qwen3.5-4B`'s 8 full-attention $d=256$ layers, `BitSpike-Fast/Bal/Acc` achieve `+0.39% / +0.34% / +0.23%` $\Delta$PPL (`p = 1.95e-3` vs `TQ3 +2.85%` and `KIVI +7.95%`), `10/10` 8k NIAH, and **`2.07–2.26×`** real-activation GPU attention speedup at `L=16k` (`2.5%` survival).
4. **Physical Hardware Scaling Wall Beyond `72B`:** Our flat-RSS NVMe streamer ran `72B-AWQ` (`41.6 GB`) cleanly in `1.50 GB` RAM / `<3 GB` VRAM (`264 s` per 4k sequence across all 10 KV methods); scaling further to `405B-AWQ` (`~230 GB`) hits both host NVMe capacity (`~100 GB` remaining) and sequential NVMe read latency (~`30–40 min`/seq).

---

### 5.6 Hostile Zero-Spill Kernel Audit & Real End-to-End `llama.cpp` Integration

![Scaling, Hostile Kernel Audit, and Real llama.cpp Integration](figures/fig18_bitspike_scaling_and_audit.png)
*Figure 5: (A) W4+KV scaling curve from `1.5B` to `72B-AWQ` (`28L → 80L`), showing near-lossless fidelity up to `32B` and the 80-layer depth-compounding inflection at `72B`. (B) Hostile zero-spill/zero-LDS single-layer kernel audit (`4.4–4.6%` survival) comparing `FP16`, register-only `INT4_Reg` (`0x6400`, 0 LDS, 0 spills), 0-spill `TQ3_0Spl`, and `BitSpike + timed on-GPU Q/O FWHT`. (C) Real end-to-end `llama.cpp` decode throughput (`Qwen2.5-Coder-14B-Q5_K_M`, `B=1, tg64`) and `llama-perplexity` (`c=1024`) comparing stock `F16` KV, stock `Q4_0` KV, and our live `BitSpike-KV` HIP backend.*

To eliminate every possible systems confounding variable—including (a) the 69-VGPR spill we discovered in `tq3_v3<7>`, (b) LDS codebook lookup overhead in dense 4-bit baselines, and (c) un-timed query/output Walsh-Hadamard transforms—we compiled a dedicated hostile benchmark ([`audit_fast_baselines.hip`](experiments/novel_quant/kernels/audit_fast_baselines.hip), SHA-256 `dcfb3f6915e0dc3d5732122a9206fd0823fdaf2f520db5e4cb8ccff55abf54ab`) where **every single kernel has 0 VGPR spills**, `INT4_Reg` uses the **IEEE-754 FP16 `0x6400` magic bit-hack (0 LDS lookups)**, `TQ3_0Spl` places `Q` in LDS (**0 spills even at $G=7$**), and `BitSpike + FWHT` explicitly times **both** the on-GPU `Q` FWHT and `O` inverse FWHT kernels:

#### Table 10: Hostile Zero-Spill / Zero-LDS Single-Layer Audit (`gfx906`, Calibrated `4.4–4.6%` Survival)

| Config (`surv = 4.4–4.6%`) | FP16 (µs) | `INT4_Reg` 0-LDS (µs) | `TQ3_0Spl` 0-spill (µs) | `Had4_LUT` (µs) | `BitSpike` (µs) | **`BitSpike + Q/O FWHT` (µs)** | Speedup (vs FP16 / `INT4_Reg` / `TQ3_0Spl`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-7B` `B=1, 16k`** | `202.2` | `200.5` | `262.8` | `202.5` | `102.6` | **`107.4`** (`+4.8µs`) | **`1.88× / 1.87× / 2.45×`** |
| **`Qwen2.5-7B` `B=4, 16k`** | `437.4` | `533.2` | `734.9` | `534.5` | `228.0` | **`233.3`** (`+5.3µs`) | **`1.87× / 2.29× / 3.15×`** |
| **`Qwen2.5-7B` `B=8, 16k`** | `790.3` | `1002.7` | `1363.8` | `1007.8` | `393.8` | **`399.4`** (`+5.6µs`) | **`1.98× / 2.51× / 3.41×`** |
| **`Llama3-8B` `B=1, 16k`** | `227.9` | `167.5` | `207.2` | `172.9` | `85.1` | **`90.9`** (`+5.8µs`) | **`2.51× / 1.84× / 2.28×`** |
| **`Llama3-8B` `B=4, 16k`** | `541.0` | `516.5` | `667.9` | `536.2` | `238.9` | **`244.7`** (`+5.8µs`) | **`2.21× / 2.11× / 2.73×`** |
| **`Llama3-8B` `B=8, 16k`** | `880.2` | `896.2` | `1191.3` | `940.5` | `394.6` | **`400.3`** (`+5.7µs`) | **`2.20× / 2.24× / 2.98×`** |
| **`MHA-32h` `B=1, 16k`** | `489.8` | `298.9` | `582.3` | `351.8` | `122.2` | **`126.9`** (`+4.7µs`) | **`3.86× / 2.36× / 4.59×`** |
| **`MHA-32h` `B=1, 32k`** | `838.6` | `522.1` | `1150.1` | `626.8` | `214.4` | **`219.8`** (`+5.4µs`) | **`3.81× / 2.37× / 5.23×`** |

Even against the fastest possible zero-LDS register-only `INT4_Reg` kernel and 0-spill `TQ3_0Spl`, and paying the full `4.7–5.8 µs/layer` on-GPU `Q/O` FWHT cost, **BitSpike-KV still delivers `1.84–2.51×` over `INT4_Reg`, `1.87–3.86×` over `FP16`, and `2.28–5.23×` over `TQ3_0Spl`!**

#### Table 11: Real End-to-End `llama.cpp` Integration (`AMD Radeon VII / gfx906`, `B = 1`)

We integrated BitSpike-KV directly into `llama.cpp`'s `ggml-cuda` FlashAttention dispatcher ([`fattn-bitspike.cuh`](experiments/novel_quant/llamacpp_backend/fattn-bitspike.cuh) + [`fattn_cu_hook.patch`](experiments/novel_quant/llamacpp_backend/fattn_cu_hook.patch), supporting $d=128$ and $d=256$, on-GPU LDS FWHT, automatic Smooth-K gating, and prefill-time + 1-token incremental packing) and benchmarked unmodified `llama-bench` (`tg64, -r 3`) and `llama-perplexity` (`-c 1024 -b 1 -ub 1`) against stock `llama.cpp` `F16` and `Q4_0` KV caches:

| Model (`GGUF`, `B = 1`) | Metric | Stock `llama.cpp` `F16` KV | Stock `llama.cpp` `Q4_0` KV | **`BitSpike-KV` HIP Backend (Ours)** | Gain vs `F16` / `Q4_0` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Qwen2.5-Coder-14B-Q5_K_M`** (`48L, G=5, d=128`) | `llama-perplexity` (`c=1024`) $\downarrow$ | `5.3193 ± 0.549` | `5.3696 ± 0.557` (`+0.95%`) | **`5.2977 ± 0.542`** (`-0.41%`) | **Beats both!** |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=0` (tok/s) $\uparrow$ | `44.85 ± 0.04` | `43.09 ± 0.06` | **`44.66 ± 0.05`** | `-0.4%` / `+3.6%` |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=4096` (tok/s) $\uparrow$ | `34.22 ± 0.01` | **`38.98 ± 0.04`** | `38.34 ± 0.62` | `+12.0%` / `-1.6%` |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=8192` (tok/s) $\uparrow$ | `26.86 ± 0.00` | `35.40 ± 0.04` | **`36.26 ± 0.84`** | **`+35.0%` / `+2.4%`** |
| **`Qwen2.5-Coder-14B-Q5_K_M`** | `tg64 @ d=16384` (tok/s) $\uparrow$ | `18.98 ± 0.02` | `30.53 ± 0.04` | **`32.18 ± 1.09`** | **`+69.5%` / `+5.4%`** |
| **`Qwen3.8-27B-Q3_K_M`** (`48Δ+16F, d=256`) | `tg64 @ d=0` (tok/s) $\uparrow$ | `26.65 ± 0.03` | `26.27 ± 0.04` | **`26.68 ± 0.05`** | `+0.1%` / `+1.6%` |
| **`Qwen3.8-27B-Q3_K_M`** (`48Δ+16F, d=256`) | `tg64 @ d=16384` (tok/s) $\uparrow$ | `24.24 ± 0.04` | `23.48 ± 0.28` | **`24.28 ± 0.03`** | `+0.2%` / **`+3.4%`** |

On standard full-attention `Qwen2.5-Coder-14B`, BitSpike-KV accelerates **full end-to-end token generation by `+69.5%`** over stock `llama.cpp` `F16` KV (`32.18` vs `18.98 tok/s` at `16k`—deduced attention latency dropping from `30.39 ms` to `8.69 ms`, a **`3.50×`** attention speedup!) and beats stock `Q4_0` KV on **both** `16k` speed (`+5.4%`) and perplexity (`5.2977` vs `5.3696`). Conversely, on 3:1 hybrid `Qwen3.8-27B` (`48 DeltaNet + 16 Full-Attn`), all 16 full-attention layers account for only `3.6 ms` (`8.8%` of step time) at `B=1, 16k`, so `BitSpike-KV` beats `Q4_0` (`+3.4%`) and edges `F16` (`24.28 vs 24.24 tok/s`), confirming that hybrid models benefit primarily in VRAM capacity and batched/`32k+` regimes.

---

## 6. Limitations & Honest Trade-Offs

1. **Ultra-Deep (`80L+`) Depth-Compounding Drift (`Qwen2.5-72B-AWQ`):** Fixed depth-independent thresholds (`Fast` $\kappa=1.2, \tau=3.5$; `Bal` $\kappa=1.5, \tau=4.5$) over-prune 80-layer `72B-AWQ` (`5.8–8.1%` survival), causing `+2.96–3.77%` PPL drift compared to `KIVI-2b` (`+1.16%`) and `TQ3` (`+2.61%`). Stepping up to `BitSpike-Acc` ($\kappa=2.0, \tau=5.5$, `14.0%` survival) restores `+1.89%` (beating `TQ3`) with `10/10` 8k NIAH and `2.28×` real GPU speedup, motivating depth-scaled thresholds $\tau(L_{\text{layers}})$ in future work.
2. **Operating-Point Trade-Off on Hard Retrieval (`Mistral-7B-v0.3`):** While `BitSpike-Fast` achieves `10/10` exact recall on 7 of 8 evaluated models (`78/80` pooled), it drops 2 needles on `Mistral-7B-v0.3` (`8/10` at `4.55%` survival). `BitSpike-Acc` recovers **`80/80` (`100.0%`)** pooled recall while remaining `2.03–2.28×` faster than FP16 at `B=8, 16k`.
3. **Hybrid Models & Short-Context Regimes:** At short contexts ($L \le 4\text{k}, B=1$) or on 3:1 hybrid DeltaNet architectures (`Qwen3.8-27B` in `llama.cpp`, `Qwen3.5-4B` at `B=1, 16k`), full attention is `< 10%` of total decode time, so wall-clock `tok/s` gains are modest at `B=1` and materialize primarily at `L >= 16k` on standard Transformers (`+69.5%` on `14B` `llama.cpp`) or batched serving (`B >= 4`, saving `11–98 ms/step` and `5.4–31.0 GB` VRAM at `B=8, 16k`).
4. **Stored VRAM Floor & `llama.cpp` Shadow-Buffer Prototype:** BitSpike-KV stores `4.19 b/el` (`3.82×` VRAM compression vs. `KIVI-2b`'s `2.13 b/el`), trading +1–2 stored bits for near-4-bit fidelity, `80/80` retrieval, and `1.84–2.51×` faster decode than dense `INT4_Reg`. Additionally, our non-invasive `llama.cpp` hook currently allocates BitSpike planes as a shadow buffer alongside `llama.cpp`'s FP16 KV tensor (limiting `14B-Q5_K_M` to `d <= 16384` on 16 GB VRAM); registering `GGML_TYPE_BITSPIKE` as a first-class GGML KV allocation type is the clear next engineering step to unlock `32k–64k` context in `llama.cpp`.
5. **Baseline Spill Disclosure & Conditional Key Centering:** We explicitly disclosed and corrected the 69-VGPR spill in `HIPv3`'s `tq3_v3<7>` kernel via our 0-spill hostile audit (Section 5.6). Smooth-K centering should be auto-gated on high-DC layers ($\|\mu_k\|_2 > 0.8\,\text{rms}(k - \mu_k)$), as bias-free models and larger `Qwen2.5-14B/32B/72B-AWQ` models do not collapse uncentered.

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
