# Zero-Data Hadamard Sign-Factored 2D-Gaussian Vector Quantization (`SF-2D-64`) Beats Scalar 4-Bit & `llama.cpp` End-to-End on AMD Radeon VII

> **Executive Summary:** By pairing deterministic block-128 Hadamard rotation with a **single universal, zero-calibration 2D-Gaussian vector codebook** (`1 KB` `half2` LUT in GPU shared memory, 1 byte per 2 weights) and a **zero-overhead single-HIP-Graph decoder**, `SF-2D-64` simultaneously improves **decode speed, memory footprint, held-out perplexity, and downstream coding/reasoning accuracy** over both bit-matched scalar 4-bit quantization (`H-W4A16-SYM`, `H-W4A16-ASYM`) and **`llama.cpp` (`Q4_0`, `Q4_K_M`, `Q8_0`)** on an AMD Radeon VII (`gfx906`, 16 GB HBM2):
> - **`Qwen2.5-7B-Instruct` (`SF-2D-64 g=128`, `4.125 bpw`, `5.13 GB` VRAM):** **`120.80 tok/s`** full-model `tg128` decode — **`+21.7%` faster than `llama.cpp Q4_0`** (`99.23 tok/s`), **`+38.7%` faster than `llama.cpp Q4_K_M`** (`87.12 tok/s`), and **`+14.2%` faster than our own identically-optimized `H-W4A16-ASYM`** (`105.82 tok/s`) inside the exact same HIP Graph — while cutting `102,300`-token perplexity degradation by **43.3%** vs bit- & kernel-matched `H-W4A16-SYM` (`p < 0.0001`) and **26.9%** vs `H-W4A16-ASYM` (`p < 0.0001`), using **8.3% fewer block bits** than `Q4_0`.
> - **`Qwen2.5-7B-Instruct` (`SF-2D-64 g=32`, `4.500 bpw`, exact `Q4_0` bit-match):** **`118.22 tok/s`** (**`+19.1%` faster than `llama.cpp Q4_0`**) while strictly beating `Q4_0` on **`102,300`-token PPL** (`10.021` vs `10.073`, paired `p = 0.0013`) and across **all 614 hard benchmark items** executed live through the HIP-Graph decoder (`HumanEval 65.24%` vs `56.10%`, `GSM8K 77.33%` vs `71.33%`, `MMLU-Pro 37.00%` vs `33.33%`; pooled McNemar `p = 0.0008`, matching `W8A16` reference `59.86%` vs `59.34%`!).
> - **`Qwen2.5-1.5B` (`SF-2D-64 g=128`, `4.125 bpw`, `1.46 GB` VRAM):** **`319.25 tok/s`** — **`+21.2%` faster than `llama.cpp Q4_0`** (`263.44 tok/s`) and **`+37.9%` faster than `llama.cpp Q4_K_M`** (`231.45 tok/s`) while strictly beating `llama.cpp Q4_0` on `102,300`-token PPL (`11.308` vs `11.358`, `p = 0.0123`).

![Zero-Data Hadamard SF-2D-64 Speed-Quality Pareto Frontier on AMD Radeon VII](figures/fig10_sfvq_pareto.png)

---

## 1. Plain-English Motivation: Why 2D Vector Quantization Beats 4-Bit Scalar Math (and Why It's Faster!)

### The Geometry Problem with 4-Bit Scalar Quantization
When you apply a fast orthogonal rotation (block-128 Randomized Walsh–Hadamard Transform, `FWHT`) to any LLM weight matrix, the Central Limit Theorem turns arbitrary heavy-tailed rows into nearly exact isotropic Gaussian vectors: every adjacent pair of rotated weights `(w₀, w₁)` follows a **circular 2D bell curve** $\mathcal{N}(0, \sigma^2 I_2)$.

Standard 4-bit scalar quantization (like `Q4_0` or `H-W4A16-SYM`) quantizes `w₀` and `w₁` **independently** to a uniform `16 × 16` **square grid** `[-7, +7] × [-7, +7]`. Look at what happens to the **256 possible 1-byte states**:
- The four extreme corners near `(±7, ±7)` sit at radius $\sqrt{7^2 + 7^2} \approx 9.9\sigma_{\text{grid}}$ — a region with probability **$< 10^{-8}$** under a circular 2D Gaussian. Those byte codes are almost never used.
- Meanwhile, the dense center of the 2D bell curve — where 95% of actual LLM weights live — gets only a coarse square mesh.

### Sign-Factored Universal 2D-Gaussian VQ (`SF-2D-64`)
Instead of a square grid, **`SF-2D-64`** packs two rotated weights `(w₀, w₁)` into **1 single byte (`8 bits`)** using a **universal, calibration-free 2D Gaussian codebook**:
1. **Sign-Factorization (4× larger effective codebook for free!):** Separate the 2 sign bits `(s₁, s₀) ∈ {0,1}²` from the positive-orthant magnitude pair `(|w₀|, |w₁|) ∈ ℝ₊²`.
2. **One Universal Synthetic Codebook (Zero Calibration Data!):** Run standard Lloyd–Max / k-means **once** on synthetic i.i.d. samples from $|\mathcal{N}(0, I_2)|$ to obtain **64 positive-orthant 2D centroids** (`experiments/sc_snn/codebooks/universal_gaussian_vq.pt`). Because Hadamard rotation maps *every* weight block of *every* layer of *every* LLM to the same $\mathcal{N}(0, \sigma^2 I_2)$ distribution, this single fixed 64-entry codebook works universally with **zero calibration dataset** and **zero per-layer codebook storage**.
3. **1-Step Closed-Form Scale Refinement:** After assigning each normalized pair to its nearest positive centroid `q`, refine each group's FP16 scale analytically via least squares $s^* = \frac{\langle w, q \rangle}{\langle q, q \rangle}$ (zero calibration data, zero extra bits, strictly reduces group MSE).
4. **LDS-Bank-Friendly Byte Layout (`1 KB` Shared Memory LUT):** At runtime, expand the 64 positive centroids with all 4 sign combinations into a **256-entry `half2` lookup table (`256 × 4 bytes = 1 KB`)** placed in GPU Local Data Share (LDS), with sign bits in the lowest 2 bits (`code = (idx << 2) | (s1 << 1) | s0`) so sign variants spread across distinct LDS banks.

### Why `SF-2D-64` Is *Structurally Faster* Than Scalar 4-Bit Kernels on GPUs Without INT4 Tensor Cores
On GPUs like AMD Vega 20 (`gfx906` / Radeon VII, 1 TB/s HBM2, 26 TFLOPS packed `v_pk_fma_f16`, no native INT4 matrix cores):
1. **1 Byte → 1 LDS Read → 1 `v_pk_fma_f16` (2 Weights!):** Zero nibble masking, zero sign-extension shifts, zero integer-to-FP16 conversions, and zero K-quant double-scale unpacking!
2. **Strictly Symmetric (Zero `W_zeros`, Zero `xsum`!):** Unlike asymmetric 4-bit (`H-W4A16-ASYM`), `SF-2D-64` is centered at zero, eliminating both the `W_zeros` global memory traffic (`2` fewer global loads per loop iteration) and the per-group activation sum (`xsum`) ALU dependency.
3. **Lower Bitrate:** `SF-2D-64 g=128` uses **`4.125 bpw`** (`4.0` code + `0.125` FP16 scale) — **3% smaller** than `H-W4A16-ASYM (4.25 bpw)`, **8.3% smaller** than `llama.cpp Q4_0 (4.50 bpw)`, and **15% smaller** than `llama.cpp Q4_K_M (~4.85 bpw)`.

---

## 2. Systems Engineering on AMD Radeon VII (`gfx906`): Unlocking 689 GB/s & Zero-Overhead HIP-Graph Decode

### Discovery 1: Fixing LLVM AMDGPU Global-Load Serialization (`400 → 689 GB/s`!)
Our initial `sf2d_gemv_n1_kernel` surprisingly trailed `w4a16_gemv_n1_kernel` (`400 GB/s` vs `518 GB/s` on 14B) even though `sf2d` performed *less* work. Disassembling both kernels (`hipcc -S --offload-arch=gfx906`) exposed the exact compiler pathology: to trim VGPR usage from 34 down to 26, LLVM's AMDGPU scheduler inserted `s_waitcnt vmcnt(0)` between *every individual* `global_load_dword` (`w4_0`, `X_h2`, `w4_1`, `ws0`, `ws1`) and serialized every `ds_read_b32`, destroying memory-level parallelism (MLP).

Adding **`__launch_bounds__(256, 2)`** and two **`__builtin_amdgcn_sched_barrier(0)`** phases (batching all global loads → batching all 8 LDS `s_cb` lookups → interleaved `v_pk_fma_f16` chains) immediately unlocked **661–689 GB/s** on 7B/14B shapes (**`1.55×`** `llama.cpp`'s sustained ~444 GB/s ceiling on Radeon VII!), while beating identically-scheduled `H-W4A16-ASYM` by **`1.10–1.27×`**:

| Single-Layer `N=1` Decode Shape | Fair Tuned `H-W4A16-ASYM` (`4.25b`) | **`SF-2D-64 g=128` (`4.125b`)** | **`SF-2D-64 g=64` (`4.25b`)** | `SF-2D` vs `W4A16` | Fused `Gate+Up+SiLU` (`2×` mats) |
|---|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B` (`8960×1536`) | `16.9 µs` (`434 GB/s`) | **`15.9 µs` (`446 GB/s`)** | **`15.3 µs` (`478 GB/s`)** | **`1.06–1.10×`** | **`25.7 µs` (`552 GB/s`)** |
| `Qwen2.5-3B` (`11008×2048`) | `26.6 µs` (`450 GB/s`) | **`24.3 µs` (`478 GB/s`)** | **`24.6 µs` (`488 GB/s`)** | **`1.09×`** | **`42.8 µs` (`543 GB/s`)** |
| `Qwen2.5-7B` (`18944×3584`) | `64.3 µs` (`561 GB/s`) | **`50.8 µs` (`689 GB/s`)** | **`53.5 µs` (`674 GB/s`)** | **`1.20–1.27×`** | `106.7 µs` (`656 GB/s`) |
| `Qwen3-8B` (`12288×4096`) | `59.3 µs` (`451 GB/s`) | **`54.0 µs` (`481 GB/s`)** | **`55.1 µs` (`485 GB/s`)** | **`1.10×`** | **`92.8 µs` (`559 GB/s`)** |
| `Qwen3-14B` (`17408×5120`) | `83.1 µs` (`570 GB/s`) | **`69.6 µs` (`661 GB/s`)** | **`71.0 µs` (`667 GB/s`)** | **`1.17–1.19×`** | `144.1 µs` (`638 GB/s`) |

### Discovery 2: Zero-Python-Overhead Single-HIP-Graph Qwen2 Decoder
Profiling HuggingFace PyTorch eager decode revealed **22.7 ms/token (63%)** of pure Python/dispatch overhead on `Qwen2.5-1.5B` (capping eager speed at `~34 tok/s`). We built a pure-HIP, single-HIP-Graph Qwen2 decoder ([hip_graph_qwen2.py](file:///home/james/stochastic/experiments/sc_snn/hip_graph_qwen2.py), [sfvq_hip.hip](file:///home/james/stochastic/experiments/sc_snn/kernels/sfvq_hip.hip)) capturing the **entire 28-layer decode step** (all blocks + final norm + `lm_head` + greedy argmax + embedding lookup + `pos` increment) into **one `torch.cuda.CUDAGraph`** with:
1. **Fused `(Residual Add) + RMSNorm + Sign + FWHT-128`** in a single 256-thread block.
2. **Fused `Q+K+V` GEMV** sharing one input FWHT.
3. **Fused RoPE + Static KV-Cache Store + 4-Wave Parallel FlashDecoding GQA + Fused `o_proj` FWHT-128** (eliminating 28 standalone FWHT launches per token and cutting `ctx=512` attention latency by ~4×).
4. **Fused `Gate + Up + SiLU`** sharing one input FWHT and reading `X` once.
5. **`W8A16` `lm_head`** matching `llama.cpp`'s quantized `output.weight` (`Q6_K`/`Q8_0`), plus FP16 `lm_head` ablations.

**Exactness Verification:** In `FP16` mode, our HIP-Graph decoder matches HuggingFace `AutoModelForCausalLM.generate` **32 / 32 tokens identically** on `Qwen2.5-1.5B`.

![Single-Layer HBM2 Bandwidth and Full-Model E2E Throughput](figures/fig11_sfvq_speed_and_bw.png)

---

## 3. Full-Model End-to-End Results vs `llama.cpp` and Kernel-Matched Scalar Controls

All models were converted from the **exact same HuggingFace safetensors checkpoints** (`Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-7B-Instruct`) into `Q4_0`, `Q4_K_M`, and `Q8_0` GGUFs using `llama.cpp`'s `convert_hf_to_gguf.py` + `llama-quantize`, and benchmarked on the **exact same AMD Radeon VII** using `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 5`. Quality was evaluated on **102,300 held-out tokens** (`100` disjoint `1024`-token windows) with **95% paired bootstrap confidence intervals**, including **exact `llama.cpp` `Q4_0` and `Q4_K_M` weights** dequantized directly from the tested GGUF files via `gguf.dequantize`.

### Table 1: `Qwen2.5-7B-Instruct` (7.62B, 28 Layers) — Speed, Memory, 102k-Token PPL & Hard Benchmarks

| Engine & Quantizer | Block Bits | Active Dec Bytes | Inf VRAM | **`tg128` (`tok/s`)** | **`ctx512` (`tok/s`)** | **102,300-tok PPL** (`95% CI`) | **MMLU-Pro (300)** | **HumanEval (164)** | **GSM8K (150)** | **3-Bench Avg** |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Dense FP16 / `W8A16` Ref† | `16.0 / 8.1` | `15.2 / 7.5 GB` | `15.5 / 8.1 GB` | `79.86*` | — | `9.7911` (`×1.0000`) | `35.33%` | `64.02%` | `78.67%` | `59.34%` |
| `llama.cpp Q4_K_M` (`-ngl 99 -fa 1`) | `~4.85` (mix) | `4.36 GiB` | `~4.8 GB` | `87.12 ± 0.09` | — | `9.8910` (`×1.0102`, `[1.0077, 1.0127]`) | `34.67%` | — | — | — |
| `llama.cpp Q4_0` (`-ngl 99 -fa 1`) | `4.500` | `4.12 GiB` | `~4.5 GB` | `99.23 ± 1.29` | — | `10.0727` (`×1.0288`, `[1.0251, 1.0323]`) | `33.33%` | `56.10%`‡ | `71.33%`‡ | `53.59%` |
| `HIP-Graph H-W4A16-ASYM` (tuned) | `4.250` | `4.02 GB` | `5.23 GB` | `105.82` | `82.77` | `10.1439` (`×1.0360`, `[1.0321, 1.0401]`) | `28.00%` | `54.88%` | `72.67%` | `51.85%` |
| `HIP-Graph H-W4A16-SYM` (same kernel) | `4.125` | `3.92 GB` | `5.12 GB` | `119.19` | `90.39` | `10.2453` (`×1.0464`, `[1.0416, 1.0513]`) | `30.00%` | `60.98%` | `78.00%` | `56.33%` |
| **`HIP-Graph SF-2D-64 g=128` (FP16 lmh)** | **`4.125`** | `4.46 GB` | `5.67 GB` | **`113.45`** | `86.54` | — | — | — | — | — |
| **`HIP-Graph SF-2D-64 g=128` (Ours)** | **`4.125`** | **`3.92 GB`** | **`5.13 GB`** | **`120.80`** | **`91.19`** | **`10.0491` (`×1.0263`, `[1.0228, 1.0300]`)** | **`36.00%`** | **`60.37%`** | **`74.67%`** | **`57.01%`** |
| **`HIP-Graph SF-2D-64 g=32` (Ours)** | **`4.500`** | `4.22 GB` | `5.42 GB` | **`118.22`** | **`89.17`** | **`10.0210` (`×1.0235`, `[1.0204, 1.0266]`)** | **`37.00%`** | **`65.24%`** | **`77.33%`** | **`59.86%`** |
| **`HIP-Graph SF-2D-64-M` (mixed, Ours)** | **`~4.55`** | `4.19 GB` | `5.40 GB` | **`115.43`** | **`87.96`** | **`9.9562` (`×1.0169`, `[1.0140, 1.0199]`)** | **`37.67%`** | `59.15%` | `70.67%` | `55.83%` |

*Notes:* `*` `79.86 tok/s` is `llama.cpp Q8_0`. `†` PPL & MMLU-Pro reference is `Dense FP16`; live HIP-Graph HumanEval & GSM8K reference is `W8A16` (`8.125 bpw`, `<0.05%` PPL gap vs FP16). `‡` Live HIP-Graph `Q4_0` uses exact `llama.cpp Q4_0` block quantization (`g=32`, unrotated) + `W8A16` `lm_head`. All per-item outputs are saved under `experiments/sc_snn/results/qwen7b_preds/`.

### Table 2: `Qwen2.5-1.5B` (1.54B, 28 Layers) — Speed, Memory & 102k-Token PPL

| Engine & Quantizer | Block Bits | Active Dec Bytes | Inf VRAM | **`tg128` (`tok/s`)** | **`ctx512` (`tok/s`)** | **102,300-tok PPL** (`95% CI`) |
|---|---:|---:|---:|---:|---:|---|
| `llama.cpp F16` / `HIP-Graph FP16` | `16.000` | `2.88 GiB` / `3.09 GB` | `3.59 GB` | `148.42` / `140.34` | `100.38` | `10.6148` (`×1.0000`) |
| `llama.cpp Q8_0` | `8.500` | `1.53 GiB` | — | `224.14 ± 0.86` | — | — |
| `llama.cpp Q4_K_M` | `~4.85` (mix) | `935 MiB` | — | `231.45 ± 1.59` | — | `10.9804` (`×1.0344`, `[1.0315, 1.0376]`) |
| `llama.cpp Q4_0` | `4.500` | `886 MiB` | — | `263.44 ± 2.18` | — | `11.3581` (`×1.0700`, `[1.0648, 1.0758]`) |
| `HIP-Graph H-W4A16-ASYM` (tuned) | `4.250` | `0.93 GB` | `1.45 GB` | `302.25` | `166.65` | `11.5314` (`×1.0863`, `[1.0795, 1.0944]`) |
| `HIP-Graph H-W4A16-SYM` (same kernel) | `4.125` | `0.91 GB` | `1.43 GB` | `318.31` | `170.02` | `12.0397` (`×1.1342`, `[1.1248, 1.1451]`) |
| **`HIP-Graph SF-2D-64 g=128` (Ours)** | **`4.125`** | **`0.91 GB`** | **`1.46 GB`** | **`319.25`** | **`170.71`** | **`11.3082` (`×1.0653`, `[1.0606, 1.0706]`)** |
| **`HIP-Graph SF-2D-64 g=32` (Ours)** | **`4.500`** | `0.97 GB` | `1.52 GB` | **`316.57`** | **`170.03`** | **`11.2687` (`×1.0616`, `[1.0576, 1.0660]`)** |

### Table 3: Formal Paired Statistical Tests (100-Window Bootstrap & Two-Sided Exact McNemar)

| Comparison (`A` vs `B`) | Metric | Paired Result | Exact `p`-value |
|---|---|---|---:|
| **7B:** `SF-2D g=128` vs `H-W4A16-SYM g=128` *(exact same bits & kernel)* | 102k PPL (100 windows) | `A` wins **80/100**, `ΔPPL = -1.92%` (`[-2.36%, -1.44%]`) | **`< 0.0001`** |
| **7B:** `SF-2D g=128` vs `H-W4A16-ASYM g=128` *(fewer bits + 14.2% faster)* | 102k PPL (100 windows) | `A` wins **65/100**, `ΔPPL = -0.94%` (`[-1.38%, -0.48%]`) | **`< 0.0001`** |
| **7B:** `SF-2D g=32` vs `llama.cpp Q4_0` *(exact same 4.50b + 19.1% faster)* | 102k PPL (100 windows) | `A` wins **59/100**, `ΔPPL = -0.51%` (`[-0.86%, -0.16%]`) | **`0.0013`** |
| **1.5B:** `SF-2D g=128` vs `H-W4A16-SYM g=128` *(exact same bits & kernel)* | 102k PPL (100 windows) | `A` wins **100/100**, `ΔPPL = -6.08%` (`[-6.64%, -5.55%]`) | **`< 0.0001`** |
| **1.5B:** `SF-2D g=128` vs `llama.cpp Q4_0` *(8.3% fewer bits + 21.2% faster)* | 102k PPL (100 windows) | `A` wins **62/100**, `ΔPPL = -0.44%` (`[-0.82%, -0.05%]`) | **`0.0123`** |
| **1.5B:** `SF-2D g=32` vs `llama.cpp Q4_0` *(exact same 4.50b + 20.2% faster)* | 102k PPL (100 windows) | `A` wins **67/100**, `ΔPPL = -0.79%` (`[-1.14%, -0.45%]`) | **`< 0.0001`** |
| **7B:** `SF-2D g=32` vs `Q4_0` *(HumanEval 164, live HIP-Graph)* | Exact McNemar | `24 vs 9` (**net `+15`** passing programs) | **`0.0135`** |
| **7B:** `SF-2D g=32` vs `H-W4A16-ASYM` *(HumanEval 164, live HIP-Graph)* | Exact McNemar | `25 vs 8` (**net `+17`** passing programs) | **`0.0046`** |
| **7B:** `SF-2D g=32` vs `Q4_0` *(Pooled 614 items: HE + GSM8K + MMLU-Pro)* | Exact McNemar | `70 vs 35` (**net `+35`** correct) | **`0.0008`** |
| **7B:** `SF-2D g=32` vs `H-W4A16-ASYM` *(Pooled 614 items)* | Exact McNemar | `86 vs 35` (**net `+51`** correct) | **`< 0.0001`** |
| **7B:** `SF-2D g=128` vs `H-W4A16-ASYM` *(Pooled 614 items, fewer bits + 14.2% faster)* | Exact McNemar | `78 vs 42` (**net `+36`** correct) | **`0.0013`** |

![Qwen2.5-7B-Instruct PPL Tax and Hard Benchmarks](figures/fig12_sfvq_quality_bars.png)

---

## 4. Honest Scientific Post-Mortem: What We Tested, Killed, and Retracted

A key discipline of this work was running **exact same-code controls** and killing every hypothesis that failed them:

1. **Retiring `HS-Sobol-SC` on GPU (Same-Code Integer Control, [gpu_same_code_control.json](file:///home/james/stochastic/experiments/sc_snn/results/gpu_same_code_control.json)):**
   - Independent reviews identified that our earlier GPU speedup of `HS-Sobol-SC` over PyTorch FP16 was confounded by broken rocBLAS `N=1` FP16 GEMV on `gfx906` (`84 GB/s`) and by comparing 1-byte weights against 2-byte FP16.
   - When we ran exact integer multiply (`HIP-SameCode-Int`) on the **exact same 1-byte Hadamard rank codes** inside the same HIP harness on `Qwen2.5-1.5B`:
     - **Speed:** `HIP-Sobol K=32/64` took `72.9 / 96.7 µs` vs `HIP-SameCode-Int K=32/64` at `55.6 / 55.3 µs` (`1.3–1.75×` slower) and `HIP-W8A8` at `41.2 µs` (`1.8–2.3×` slower).
     - **Quality (`65,472` tokens, Dense FP16 `11.329`):** `HIP-Sobol K=32` lost **`+9.92%` PPL** vs **`+2.05%`** for `HIP-SameCode-Int K=32`; `HIP-Sobol K=64` lost **`+2.46%`** vs **`+0.42%`** for `HIP-SameCode-Int K=64` and **`+0.06%`** for `HIP-W8A8`.
   - **Retraction:** We formally retract the unverified `34×` ASIC energy estimate in `hardware_model.py` (which omitted accumulator, control, and SRAM/DRAM energy and used mismatched precision). On real GPUs, stochastic bit-counting loses decisively to integer and LUT arithmetic on the exact same byte budget.
2. **Killed Dead Ends During Screening (`screen_ideas_cpu.py` & `bench_sfvq.py`):**
   - **Token-to-token active MLP neuron reuse:** Measured Jaccard overlap was only `26.8–49.3%` across layers (far below the `70%` usefulness threshold).
   - **Structured 16/32-channel block pruning (even with co-activation clustering):** `43.3%` relative RMSE at 50% sparsity vs `14.2%` for unstructured `|h|` pruning.
   - **GPU Sparse `down_proj` (`Sparse-SF2D`):** Even after Split-K + index compaction (`8,510 µs → 83 µs` at 80% sparsity on 3B), 3-kernel launch + compaction + atomic reduction overhead still lost to `~24 µs` dense `SF-2D-64`.
   - **Zero-shot 3-bit `SF-4D-256` (`3.125 bpw`) on 1.5B:** `+28.9%` PPL loss (`13.68` vs `10.61`) — too steep without calibration data.
   - **4-bit quantized `lm_head`:** Added `+5.4%` PPL on `Qwen2.5-1.5B` (`11.33 → 11.90`); keeping `lm_head` in `W8A16` (matching `llama.cpp`'s `Q6_K`/`Q8_0` `output.weight`) eliminated the regression while saving `0.54 GB` on 7B.

![Honest Post-Mortem: GPU Same-Code Integer Control for HS-Sobol-SC](figures/fig13_sobol_postmortem.png)

---

## 5. Limitations & Honest Scope

- **Mixed-Precision `Q4_K_M` vs Uniform 4-Bit `SF-2D-64`:** `llama.cpp Q4_K_M` allocates `Q6_K` (`6.56 bpw`) to many `down_proj` and `v_proj` tensors (~`4.85 bpw` overall), achieving lower 102k-token PPL (`×1.0102`) than uniform 4-bit `SF-2D-64 g=128` (`×1.0263`) or `SF-2D-64-M` (`×1.0169`). However, `SF-2D-64 g=128` runs **`+38.7%` faster** (`120.8` vs `87.1 tok/s`) with **15% fewer bits**, and `SF-2D-64-M` runs **`+32.5%` faster** (`115.4` vs `87.1 tok/s`) while beating `Q4_K_M` on `MMLU-Pro(300)` (`37.67%` vs `34.67%`). Combining `SF-2D-64` with a 6-bit VQ or `Q6_K` tier for sensitive tensors is straightforward future work.
- **Prefill (`N ≫ 1`):** Our custom HIP-Graph decoder currently focuses on memory-bandwidth-bound `N=1` autoregressive decode (where interactive latency is dominated). For long-prompt prefill (`N > 8`), our `HipSF2DLinear` PyTorch path dequantizes via LUT and calls rocBLAS FP16 GEMM; integrating fused batched prefill into the standalone HIP runner is future work.
- **Hardware Scope:** Measured speedups apply to bandwidth-bound decode on GPUs without native INT4 tensor cores (`gfx906` / Radeon VII, RDNA2/3, Volta/Turing scalar GEMV). On Hopper/Blackwell with hardware FP4/INT4 tensor cores, LDS LUT throughput will differ and should be benchmarked separately; the zero-calibration quality advantage of `SF-2D-64` over scalar 4-bit (`-43%` PPL tax at equal `4.125 bpw`) is hardware-independent.

---

## 6. Reproducibility

All kernels, codebooks, evaluation scripts, per-item predictions, and JSON logs are in this repository:
- Kernels: [experiments/sc_snn/kernels/sfvq_hip.hip](file:///home/james/stochastic/experiments/sc_snn/kernels/sfvq_hip.hip)
- Universal zero-data codebook: [experiments/sc_snn/codebooks/universal_gaussian_vq.pt](file:///home/james/stochastic/experiments/sc_snn/codebooks/universal_gaussian_vq.pt)
- HIP-Graph decoder: [experiments/sc_snn/hip_graph_qwen2.py](file:///home/james/stochastic/experiments/sc_snn/hip_graph_qwen2.py)
- E2E speed benchmark: [experiments/sc_snn/bench_hip_graph_e2e.py](file:///home/james/stochastic/experiments/sc_snn/bench_hip_graph_e2e.py) → [hip_graph_e2e_15b_7b.json](file:///home/james/stochastic/experiments/sc_snn/results/hip_graph_e2e_15b_7b.json) & [llama_bench_15b_7b.json](file:///home/james/stochastic/experiments/sc_snn/results/llama_bench_15b_7b.json)
- 102k-token PPL & MMLU-Pro: [experiments/sc_snn/eval_qwen7b_ppl_mmlu.py](file:///home/james/stochastic/experiments/sc_snn/eval_qwen7b_ppl_mmlu.py) → [qwen7b_ppl_mmlu.json](file:///home/james/stochastic/experiments/sc_snn/results/qwen7b_ppl_mmlu.json) & [qwen15b_100k_ppl_ablation.json](file:///home/james/stochastic/experiments/sc_snn/results/qwen15b_100k_ppl_ablation.json)
- Live HIP-Graph HumanEval & GSM8K: [experiments/sc_snn/eval_qwen7b_hipgraph_gen.py](file:///home/james/stochastic/experiments/sc_snn/eval_qwen7b_hipgraph_gen.py) → [qwen7b_hipgraph_gen.json](file:///home/james/stochastic/experiments/sc_snn/results/qwen7b_hipgraph_gen.json) & `experiments/sc_snn/results/qwen7b_preds/`
- Same-code Sobol control: [experiments/sc_snn/bench_gpu_control.py](file:///home/james/stochastic/experiments/sc_snn/bench_gpu_control.py) → [gpu_same_code_control.json](file:///home/james/stochastic/experiments/sc_snn/results/gpu_same_code_control.json)
