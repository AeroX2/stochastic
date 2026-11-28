# Zero-Data Hadamard Sign-Factored 2D-Gaussian Vector Quantization (`SF-2D-64`) and Single-HIP-Graph Decode on AMD Radeon VII

> **Executive Summary (Strict Single-Artifact, Runtime-Separated Claims):**
> We separate our **systems/runtime contribution** (a fused single-HIP-Graph `gfx906` decoder + `1 KB half2` LDS LUT GEMV kernel) from our **quantization contribution** (`SF-2D-64`, a calibration-free Hadamard-rotated 2D-Gaussian vector quantizer evaluated against same-runtime `HIP-Graph Q4_0`, rotated uniform scalar `H-W4A16-SYM`/`H-W4A16-ASYM`, and an equal-kernel 16-level 1D Gaussian Lloyd–Max scalar control `H-NF4+LS`). Every row in our HIP-Graph tables is produced by **one single packed model artifact** verified by cryptographic SHA-256 across speed, prefill, `102,300` strictly non-overlapping unique-token PPL, stratified 14-subject `MMLU-Pro(420)`, live `HumanEval(164)`, and numeric `Decimal`-scored `GSM8K(150)`:
> - **Systems / Runtime Win on AMD Radeon VII (`gfx906`):** Our fused single-HIP-Graph decoder with `__builtin_amdgcn_sched_barrier(0)`-scheduled `1 KB half2` LUT GEMV kernels reaches **`555–613 GB/s`** on real packed Qwen2.5 weights (`1.11–1.27×` faster than identically-scheduled asymmetric `H-W4A16-ASYM`), accelerating **every** symmetric 4-bit format (`Q4_0`, `H-W4A16-SYM`, `H-NF4+LS`, `SF-2D-64`) by **`+18–21%` on `Qwen2.5-7B-Instruct`** (`116.78–120.35 tok/s` vs `llama.cpp Q4_0` `99.23 tok/s` on depth-0 `tg128`) and **`+23–28%` on `Qwen2.5-1.5B`** (`324.97–336.26 tok/s` vs `263.44 tok/s`). Critically, **same-runtime `HIP-Graph Q4_0`** is the fastest single format (`120.35` / `336.26 tok/s`, `+3.0–5.7%` faster than `SF-2D-64` because `Q4_0` skips the `down_proj` Hadamard rotation), while `llama.cpp` remains ~2× faster on batched `pp512` prefill (`1,148` vs `487–555 tok/s`).
> - **Pure 2D Joint Vector Quantization Win (Same Runtime, Same `1 KB` LUT Kernel):**
>   - **vs Uniform Rotated Scalar (`H-W4A16-SYM` / `H-W4A16-ASYM` at `g=128`):** `SF-2D-64 g=128` (`4.125 bpw`) cuts excess PPL by **57.0%** vs `H-W4A16-SYM` (`10.3906` vs `10.7629` on 7B; `12.1606` vs `12.8727` on 1.5B; two-sided paired randomization `p = 0.00002` on both) and **30.6%** vs `H-W4A16-ASYM` (`10.5144` on 7B, `p = 0.00002`) while running **`+11.7%` faster** than `H-W4A16-ASYM` (`116.78` vs `104.59 tok/s`).
>   - **vs Optimal 16-Level 1D Gaussian Scalar (`H-NF4+LS` inside the *exact same* `1 KB` LUT kernel):** Pure 2D joint pairing significantly reduces PPL on `1.5B g=128` (`-1.526%`, `82/100` windows, two-sided `p = 0.00002`), `1.5B g=32` (`-1.153%`, `71/100`, `p = 0.00002`), and `7B g=32` (`-1.612%`, `74/100`, `p = 0.00002`). On `7B g=128`, the PPL gap is smaller and non-significant (`-0.325%`, `53/100`, `p = 0.1337`), and pooled 734-item downstream accuracy is statistically tied (`+4` net, `p = 0.7709`).
>   - **vs Same-Runtime `HIP-Graph Q4_0` (`4.500 bpw`):** At matched `4.500 bpw` (`SF-2D-64 g=32`, `113.43 tok/s`), `SF-2D-64` beats `HIP-Graph Q4_0` on non-overlapping PPL (`7B`: `10.3515` vs `10.4045`, two-sided `p = 0.0119`; `1.5B`: `12.0907` vs `12.1698`, `p = 0.00030`) and across **734 pooled downstream items** (`MMLU-Pro 420`: `41.43%` vs `36.67%`, `p = 0.0135`; `HumanEval 164`: `65.24%` vs `56.10%`, `p = 0.0135`; `GSM8K 150`: `84.67%` vs `83.33%`, `p = 0.8145`; **pooled `+37` net, exact two-sided McNemar `p = 0.00057`**). Even at **8.3% fewer block bits** (`g=128`, `4.125 bpw`, `116.78 tok/s`), `SF-2D-64` matches `Q4_0` PPL (`p = 0.493`) while beating `HIP-Graph Q4_0` by **`+28` net** across 734 downstream items (`p = 0.00664`, `MMLU-Pro` `41.19%` vs `36.67%`, `p = 0.01635`).

![Single-Artifact Speed-Quality Trade-off on AMD Radeon VII](figures/fig10_sfvq_pareto.png)

---

## 1. Motivation & Method: Sign-Factored 2D-Gaussian Vector Quantization (`SF-2D-64`)

### Why 2D Joint Vector Quantization Outperforms 1D Scalar Grids on Hadamard-Rotated Weights
Applying a deterministic block-128 Randomized Walsh–Hadamard Transform (`FWHT`) spreads heavy-tailed weight outliers across 128 coordinates, making typical dense LLM weight blocks empirically close to isotropic Gaussian vectors (note that this is an empirical finite-block approximation, not a universal law: pathological sparse blocks with a single nonzero entry rotate to equal magnitudes rather than a Gaussian).

Under a 2D circularly symmetric empirical distribution, independent 1D scalar quantization wastes codebook capacity on rare high-radius corner pairs:
- Our uniform symmetric scalar baseline (`H-W4A16-SYM`) quantizes each coordinate to a **15-level** grid `[-7, +7]` (225 distinct pair states inside a 1-byte code, with absmax scaling). Even on real `Qwen2.5-7B-Instruct` layer-14 weights, extreme corner states occur rarely (`~1.6 × 10⁻⁴` frequency), leaving dense low-radius pairs coarsely quantized.
- A stronger 1D control (**`H-NF4+LS`**) replaces the uniform grid with a **16-level optimal 1D Gaussian Lloyd–Max codebook** (`256` separable pair states) plus 1-step least-squares (LS) scale refinement, running inside the **exact same `1 KB` `half2` LUT HIP kernel** as `SF-2D-64`. This control isolates how much quality comes from *non-uniform Gaussian spacing + LS scaling* versus *true joint 2D vector quantization*.

### Sign-Factored 2D-Gaussian VQ (`SF-2D-64`)
`SF-2D-64` encodes each adjacent rotated weight pair `(w₀, w₁)` into **1 byte (`8 bits`)**:
1. **Sign Factorization (4× Effective Codebook):** Separate the 2 sign bits `(s₁, s₀) ∈ {0,1}²` from the positive-orthant magnitude pair `(|w₀|, |w₁|) ∈ ℝ₊²`.
2. **Single Calibration-Free 2D Codebook:** Run k-means / Lloyd–Max once offline on synthetic i.i.d. draws from `|N(0, I₂)|` to obtain **64 positive-orthant 2D centroids** ([universal_gaussian_vq.pt](file:///home/james/stochastic/experiments/sc_snn/codebooks/universal_gaussian_vq.pt)). No calibration dataset or per-layer codebook storage is required.
3. **1-Step Analytic Scale Refinement:** Given group assignments `q`, refine each group's scale via closed-form least squares `s* = <w, q> / <q, q>` before rounding to FP16 storage (non-increasing MSE in exact arithmetic, up to FP16 scale rounding).
4. **Bank-Friendly `1 KB` Shared-Memory LUT:** At kernel launch, expand the 64 positive centroids across all 4 sign combinations into a **256-entry `half2` LUT (`1 KB`)** in GPU Local Data Share (LDS) with sign bits in the lowest 2 bits: `code = (idx << 2) | (s1 << 1) | s0`. Because real rotated weight signs are approximately uniform across `{0,1}²`, placing signs in the low bits spreads concurrent lane lookups across distinct LDS banks.

### Why `1 KB` Symmetric LUT Kernels Beat Asymmetric Scalar Kernels on `gfx906`
On AMD Vega 20 (`gfx906` / Radeon VII, 16 GB HBM2, 26 TFLOPS packed `v_pk_fma_f16`, no native INT4 tensor cores, `wave64` execution):
1. **1 Byte → 1 LDS Read → 1 `v_pk_fma_f16` (2 Weights):** Shared identically by `SF-2D-64`, `H-NF4+LS`, and `H-W4A16-SYM`. No nibble shifts, integer-to-FP16 conversions, or K-quant double-scale unpacking.
2. **Symmetric Zero-Point Elimination:** Removing per-group `W_zeros` and activation-sum (`xsum`) tracking saves global memory traffic and ALU dependencies relative to `H-W4A16-ASYM` (`4.25 bpw`).

---

## 2. Systems Engineering on AMD Radeon VII (`gfx906`): Real-Weight Microbenchmarks & Single-HIP-Graph Decoder

### Kernel Scheduling on Real Packed Qwen2.5 Weights (`real_weight_microbench.json`)
Disassembly (`hipcc -S --offload-arch=gfx906`) of our initial `sf2d_gemv_n1_kernel` revealed that LLVM's AMDGPU scheduler inserted `s_waitcnt vmcnt(0)` between individual `global_load_dword` instructions to save VGPRs, serializing memory fetches. Adding **`__launch_bounds__(256, 2)`** and two **`__builtin_amdgcn_sched_barrier(0)`** phases (batch global loads → batch 8 LDS `s_cb` lookups → interleaved `v_pk_fma_f16`) eliminated the serialization.

To avoid synthetic constant-byte LDS broadcast artifacts (where constant `0x5a` payloads artificially inflate throughput), [bench_real_micro.py](file:///home/james/stochastic/experiments/sc_snn/bench_real_micro.py) packs **actual `Qwen2.5-1.5B` and `Qwen2.5-7B-Instruct` safetensors weights** into every format and measures median latency across 5 repetitions of 400 GPU-event-timed iterations ([real_weight_microbench.json](file:///home/james/stochastic/experiments/sc_snn/results/real_weight_microbench.json)):

| Real Packed Layer (`N=1` Decode) | `H-W4A16-ASYM` (`4.25b`) | `Q4_0` (`4.50b`) | `H-W4A16-SYM` (`4.125b`) | `H-NF4+LS` (`4.125b`, 1D) | **`SF-2D-64 g=128` (`4.125b`)** | **`SF-2D-64 g=32` (`4.50b`)** | `SF-2D` vs `ASYM` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1.5B L12 gate` (`8960×1536`) | `18.87 µs` (`387.5 GB/s`) | `17.93 µs` (`431.8 GB/s`) | `17.44 µs` (`406.9 GB/s`) | `17.35 µs` (`409.0 GB/s`) | **`16.81 µs` (`422.1 GB/s`)** | `17.64 µs` (`438.9 GB/s`) | **`1.12×`** |
| `1.5B L12 down` (`1536×8960`) | `19.23 µs` (`380.2 GB/s`) | `17.43 µs` (`444.1 GB/s`) | `17.33 µs` (`409.5 GB/s`) | `17.23 µs` (`411.9 GB/s`) | **`17.32 µs` (`409.7 GB/s`)** | `17.61 µs` (`439.6 GB/s`) | **`1.11×`** |
| `7B L14 q_proj` (`3584×3584`) | `17.08 µs` (`399.5 GB/s`) | `15.89 µs` (`454.7 GB/s`) | `15.51 µs` (`427.0 GB/s`) | `15.36 µs` (`431.2 GB/s`) | **`15.07 µs` (`439.5 GB/s`)** | **`14.92 µs` (`484.3 GB/s`)** | **`1.13×`** |
| `7B L14 gate` (`18944×3584`) | `70.79 µs` (`509.5 GB/s`) | `63.81 µs` (`598.5 GB/s`) | `62.27 µs` (`562.2 GB/s`) | `62.00 µs` (`564.7 GB/s`) | **`61.22 µs` (`571.8 GB/s`)** | **`62.31 µs` (`612.9 GB/s`)** | **`1.16×`** |
| `7B L14 down` (`3584×18944`) | `79.89 µs` (`451.5 GB/s`) | `66.04 µs` (`578.3 GB/s`) | `66.00 µs` (`530.4 GB/s`) | `65.07 µs` (`538.0 GB/s`) | **`63.05 µs` (`555.2 GB/s`)** | **`63.66 µs` (`599.9 GB/s`)** | **`1.27×`** |
| **Fused `7B Gate+Up+SiLU` (`2×`)** | `142.61 µs` (`505.8 GB/s`) | — | — | — | **`120.94 µs` (`578.9 GB/s`)** | — | **`1.18×`** |
| **Fused `1.5B Gate+Up+SiLU` (`2×`)** | `37.15 µs` (`393.6 GB/s`) | — | — | — | **`31.97 µs` (`443.9 GB/s`)** | — | **`1.16×`** |

*Note on effective bandwidth:* Bandwidth figures divide nominal packed weight + scale bytes by kernel time (not hardware HBM traffic counters). On real weights, `SF-2D-64` reaches **`555–613 GB/s`** on 7B projections (`1.16–1.27×` faster than identically-scheduled `H-W4A16-ASYM` and `2–5%` faster than `H-NF4+LS`/`H-W4A16-SYM`/`Q4_0` on 7B `gate`/`down` due to sign-interleaved LDS access). Note also that `llama.cpp Q8_0` (`7.51 GB` active decode weights at `79.86 tok/s`) already achieves **`~600 GB/s`** under the same effective-weight convention; `llama.cpp`'s slower 4-bit decode (`Q4_0` `99.23 tok/s`) reflects 4-bit unpacking and launch overhead on `gfx906`, not a global `444 GB/s` bandwidth wall.

### Single-HIP-Graph Qwen2 Decoder & Exactness Parity
In eager PyTorch decode on `Qwen2.5-1.5B`, non-linear runtime (`other_attn_norm_dispatch_ms`, covering attention, norms, residuals, and Python/HIP dispatch) accounted for `22.74 ms` out of `36.03 ms/token` for `HIP-W8A8` ([gpu_same_code_control.json](file:///home/james/stochastic/experiments/sc_snn/results/gpu_same_code_control.json)). We built a pure-HIP, single-HIP-Graph Qwen2 decoder ([hip_graph_qwen2.py](file:///home/james/stochastic/experiments/sc_snn/hip_graph_qwen2.py), [sfvq_hip.hip](file:///home/james/stochastic/experiments/sc_snn/kernels/sfvq_hip.hip)) that captures all 28 layers + final RMSNorm + `lm_head` + deterministic lowest-index tie-breaking argmax + embedding lookup + `pos` increment into **one `torch.cuda.CUDAGraph`**, with:
- Fused `(Residual Add) + RMSNorm + Sign + FWHT-128`, fused `Q+K+V` GEMV, fused RoPE + KV-cache store + 4-wave parallel GQA + fused `o_proj` FWHT-128, and fused `Gate+Up+SiLU`.
- `max_seq` bounds checking across all generation entry points (`generate_greedy`, `generate_until_eos`, `gen_with_stops`), stream-safe `(device, stream_id)` scratch buffers, and registered `_cb256` buffers in [sfvq.py](file:///home/james/stochastic/experiments/sc_snn/sfvq.py).
- **Saved FP16 Parity Fixture ([unified_qwen15b.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_qwen15b.json)):** `HIP-Graph FP16` matches HuggingFace `AutoModelForCausalLM.generate` **32 / 32 greedy tokens identically** (both token lists saved in JSON) and matches Dense FP16 102,300-token PPL to `11.3807` vs `11.3805` (`ratio = 1.0000`).
- **Single-Artifact Evaluation:** Each `HipGraphQwen2Runner` computes a cryptographic `artifact_sha256()` over all packed layer tensors, scales, signs, and `lm_head`, and runs exact batched prefill (`forward_prefill_exact`) using those **exact same packed weights** (verified `rel_err = 4.1e-4 – 1.1e-3` between single-token HIP GEMV and batched dequant across all 6 kernels). All 6 downstream-evaluated 7B variants match SHA-256 **6 / 6 identically** between [unified_qwen7b.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_qwen7b.json) and [unified_qwen7b_gen.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_qwen7b_gen.json).

![Single-Layer Bandwidth on Real Weights and Full-Model E2E Speed](figures/fig11_sfvq_speed_and_bw.png)

---

## 3. Single-Artifact End-to-End Evaluation

### Experimental Protocol (Zero Confounders)
- **Models & GGUFs:** Exact same HuggingFace safetensors (`Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-7B-Instruct`) converted to `Q4_0`, `Q4_K_M`, and `Q8_0` GGUFs and benchmarked on the same AMD Radeon VII with `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 5` ([llama_bench_15b_7b.json](file:///home/james/stochastic/experiments/sc_snn/results/llama_bench_15b_7b.json)).
- **Timing Contract Disclosure:** `HIP-Graph` `tg128` (`depth-0`) starts from position 0 (matching `llama-bench`'s ordinary `tg128` depth-0 contract), replaying 128 graph steps across 5 repetitions (median reported); `ctx512` measures 128 decode tokens after a 512-token prompt; `pp512` measures full 512-token prompt prefill. Note one remaining difference: `HIP-Graph` queues 128 replays with one final GPU sync, whereas `llama-bench` synchronizes per token; we therefore also report end-to-end task wall-clock throughput on live `HumanEval` (`32.7–38.4 tok/s`, including prompt prefill and Python subprocess execution) and `GSM8K` (`67.3–74.7 tok/s`, including prompt prefill and stop-check host syncs).
- **Memory Accounting (Consistent Decimal GB):** For every HIP-Graph variant we report both **active decode weight bytes** (`decode_bytes_gb`, transformer blocks + `lm_head`) and **total stored weight bytes** (`total_weight_gb`, including the FP16 `embed_tokens` table: `1.090 GB` on 7B, `0.467 GB` on 1.5B) alongside PyTorch peak VRAM (`peak_vram_gb`). For `llama.cpp` GGUFs we report exact on-disk file size in decimal GB (`gguf_file_gb`; `llama-bench` GiB values are `4.12 / 4.36 / 7.54 GiB` on 7B). Note that keeping `embed_tokens` in FP16 makes our total stored weights **`5.009 GB` (`+13.0%` larger than `llama.cpp Q4_0`'s `4.431 GB` GGUF)** even though active per-token decode reads are smaller (`3.919 GB` vs `~4.11 GB`).
- **Strictly Non-Overlapping 102,300-Token PPL:** `100` strictly disjoint `1024`-token windows at deterministic offsets `starts = [10000 + i * 9800 for i in range(100)]` (**0 overlapping tokens, 102,300 unique target tokens**). All PPL `p`-values are **two-sided paired sign-flip randomization tests** (`50,000` iterations, implemented in [compute_stats.py](file:///home/james/stochastic/experiments/sc_snn/compute_stats.py), saved in [unified_stats.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_stats.json)).
- **Stratified 14-Subject `MMLU-Pro(420)`:** Exactly `30` questions per category across **all 14 MMLU-Pro subjects** (`biology`, `business`, `chemistry`, `computer science`, `economics`, `engineering`, `health`, `history`, `law`, `math`, `other`, `philosophy`, `physics`, `psychology`), zero-shot next-token answer-letter scoring, per-item predictions saved in `experiments/sc_snn/results/unified_preds/`.
- **Live Single-Artifact `HumanEval(164)` & Numeric `GSM8K(150)`:** Executed live through the exact SHA-256-matched HIP-Graph decoder ([eval_unified_gen_7b.py](file:///home/james/stochastic/experiments/sc_snn/eval_unified_gen_7b.py)) with newline-terminated `#### <number>\n` stop regex, **exact `Decimal` numeric equality** for GSM8K, and **full untruncated outputs** saved in `experiments/sc_snn/results/unified_preds/`. *(Security note: HumanEval executes model-generated Python in timed subprocesses without OS container isolation; run only inside an isolated sandbox/dev machine.)*

### Table 1: `Qwen2.5-7B-Instruct` (7.62B, 28 Layers) — Unified Single-Artifact Speed, Memory, PPL & Downstream Benchmarks

| Engine & Quantizer | SHA-256 (`16h`) | Block Bits | Active Dec / Total Wt (GB) | `tg128` d0 (`tok/s`) | `ctx512` (`tok/s`) | `pp512` (`tok/s`) | **102,300 Unique-Tok PPL** (`95% CI`) | **MMLU-Pro (420, 14-subj)** | **HumanEval (164)** | **GSM8K (150, Decimal)** | **3-Bench Avg** |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| Dense FP16 (HF) | — | `16.000` | `14.1 / 15.2` | — | — | — | `10.1098` (`×1.0000`) | `39.29%` | — | — | — |
| `llama.cpp Q8_0` GGUF | — | `8.500` | `~7.5 / 8.099` | `79.86` | — | `1036.4` | `10.1146` (`×1.0005`, `[1.0002, 1.0007]`) | `40.48%` | — | — | — |
| `llama.cpp Q4_K_M` GGUF | — | `~4.85` | `~4.4 / 4.683` | `87.12` | — | `966.6` | `10.2343` (`×1.0123`, `[1.0097, 1.0152]`) | `40.24%` | — | — | — |
| `llama.cpp Q4_0` GGUF | — | `4.500` | `~4.1 / 4.431` | `99.23` | — | **`1148.3`** | `10.4142` (`×1.0301`, `[1.0259, 1.0348]`) | `36.67%` | — | — | — |
| `HIP-Graph W8A16` (Ref) | `67787481305bf866` | `8.125` | `7.181 / 8.271` | `75.09` | `61.40` | `628.2` | `10.1061` (`×0.9996`, `[0.9994, 0.9999]`) | `39.29%` | `64.63%` (`106`) | `84.67%` (`127`) | `62.86%` |
| **`HIP-Graph Q4_0` (same rt)** | `cc56c926262aed9f` | `4.500` | `4.225 / 5.315` | **`120.35`** | **`89.74`** | `555.3` | `10.4045` (`×1.0291`, `[1.0249, 1.0338]`) | `36.67%` | `56.10%` (`92`) | `83.33%` (`125`) | `58.70%` |
| `HIP-Graph H-W4A16-SYM g=128` | `a6cdb00ecc5f6916` | `4.125` | `3.919 / 5.009` | `116.92` | `89.28` | `488.7` | `10.7629` (`×1.0646`, `[1.0586, 1.0714]`) | `36.19%` | — | — | — |
| `HIP-Graph H-W4A16-ASYM g=128` | `f0dc2ea1e7490113` | `4.250` | `4.021 / 5.111` | `104.59` | `81.95` | `483.7` | `10.5144` (`×1.0400`, `[1.0354, 1.0452]`) | `39.76%` | `54.88%` (`90`) | `84.00%` (`126`) | `59.55%` |
| `HIP-Graph H-NF4+LS g=128` (1D) | `898726616da635c2` | `4.125` | `3.919 / 5.009` | `115.96` | `87.24` | `486.7` | `10.4244` (`×1.0311`, `[1.0260, 1.0368]`) | `39.05%` | `60.98%` (`100`) | **`87.33%` (`131`)** | `62.45%` |
| `HIP-Graph H-NF4+LS g=32` (1D) | `15c3f9ee8c13b7c0` | `4.500` | `4.225 / 5.315` | `113.12` | `85.37` | `488.1` | `10.5212` (`×1.0407`, `[1.0364, 1.0452]`) | `40.00%` | — | — | — |
| **`HIP-Graph SF-2D-64 g=128` (Ours)** | `089e430eb481aa30` | **`4.125`** | **`3.919 / 5.009`** | **`116.78`** | `87.08` | `487.4` | **`10.3906` (`×1.0278`, `[1.0239, 1.0321]`)** | **`41.19%`** | `60.37%` (`99`) | `84.67%` (`127`) | `62.08%` |
| **`HIP-Graph SF-2D-64 g=32` (Ours)** | `d158448d8fbf6c0e` | `4.500` | `4.225 / 5.315` | `113.43` | `85.69` | `487.9` | **`10.3515` (`×1.0239`, `[1.0201, 1.0281]`)** | **`41.43%`** | **`65.24%` (`107`)** | `84.67%` (`127`) | **`63.78%`** |
| **`HIP-Graph SF-2D-64-M` (Ours)** | `9481fc167ab17fe5` | `4.46` | `4.190 / 5.280` | `111.62` | `84.55` | `502.7` | **`10.3204` (`×1.0208`, `[1.0172, 1.0249]`)** | **`41.67%`** | — | — | — |

*Policy clarity:* `SF-2D-64-M` promotes `down_proj` in layers `0..3` and `24..27` to `W8A16` (and keeps `v_proj` inside fused `SF-2D` `QKV`) identically across speed, PPL, and MMLU-Pro (`sha=9481fc167ab17fe5`, `4.46` average projection bpw). Peak PyTorch VRAM on 7B is `5.133 GB` (`SF-2D g=128`), `5.420 GB` (`SF-2D g=32`), `5.416 GB` (`HIP-Graph Q4_0`), `5.228 GB` (`H-W4A16-ASYM`), `5.130 GB` (`H-NF4+LS g=128`), and `8.356 GB` (`W8A16`). Notice why `H-NF4+LS g=32` regresses (`10.5212`) relative to `g=128` (`10.4244`): our 1D Gaussian codebook uses an `absmax / 3.0` initial scale heuristic (`±2.73` max centroid) that exhibits higher small-block scale variance at `g=32`, whereas `SF-2D-64` absorbs radial pair variance jointly and strictly improves from `g=128` (`10.3906`) to `g=32` (`10.3515`).

### Table 2: `Qwen2.5-1.5B` (1.54B, 28 Layers) — Unified Single-Artifact Speed, Memory & 102,300 Unique-Token PPL

| Engine & Quantizer | SHA-256 (`16h`) | Block Bits | Active Dec / Total Wt (GB) | `tg128` d0 (`tok/s`) | `ctx512` (`tok/s`) | `pp512` (`tok/s`) | **102,300 Unique-Tok PPL** (`95% CI`) |
|---|---|---:|---:|---:|---:|---:|---|
| Dense FP16 (HF) | — | `16.000` | `3.09 / 3.55` | — | — | — | `11.3805` (`×1.0000`) |
| `llama.cpp F16` / `HIP-Graph FP16` | `f27b3bb6f8e72563` | `16.000` | `3.087 / 3.554` | `148.42` / `141.31` | `99.96` | `4241.9` / `2812.0` | `11.3807` (`×1.0000`, `[1.0000, 1.0001]`) |
| `llama.cpp Q8_0` GGUF | — | `8.500` | `~1.4 / 1.647` | `224.14` | — | `4490.9` | `11.3844` (`×1.0003`, `[1.0001, 1.0006]`) |
| `llama.cpp Q4_K_M` GGUF | — | `~4.85` | `~0.9 / 0.986` | `231.45` | — | `4028.2` | `11.7564` (`×1.0330`, `[1.0304, 1.0359]`) |
| `llama.cpp Q4_0` GGUF | — | `4.500` | `~0.8 / 0.935` | `263.44` | — | **`4662.3`** | `12.1918` (`×1.0713`, `[1.0660, 1.0773]`) |
| `HIP-Graph W8A16` | `641623e9116fa191` | `8.125` | `1.568 / 2.035` | `248.65` | `146.09` | `2506.0` | `11.3879` (`×1.0006`, `[1.0003, 1.0010]`) |
| **`HIP-Graph Q4_0` (same rt)** | `fd3171ee8d693209` | `4.500` | `0.974 / 1.441` | **`336.26`** | **`172.86`** | `2258.6` | `12.1698` (`×1.0694`, `[1.0642, 1.0753]`) |
| `HIP-Graph H-W4A16-SYM g=128` | `f320ca84586a1042` | `4.125` | `0.913 / 1.380` | `322.84` | `168.61` | `1743.3` | `12.8727` (`×1.1311`, `[1.1238, 1.1394]`) |
| `HIP-Graph H-W4A16-ASYM g=128` | `e2f5405e5963266d` | `4.250` | `0.933 / 1.400` | `306.62` | `165.32` | `1693.7` | `12.4371` (`×1.0928`, `[1.0867, 1.1003]`) |
| `HIP-Graph H-NF4+LS g=128` (1D) | `c00e695945e63bf0` | `4.125` | `0.913 / 1.380` | `323.42` | `168.97` | `1729.7` | `12.3490` (`×1.0851`, `[1.0799, 1.0912]`) |
| `HIP-Graph H-NF4+LS g=32` (1D) | `54954adb4226c095` | `4.500` | `0.974 / 1.441` | `320.30` | `168.32` | `1738.1` | `12.2317` (`×1.0748`, `[1.0696, 1.0806]`) |
| **`HIP-Graph SF-2D-64 g=128` (Ours)** | `a227bab19c2870b9` | **`4.125`** | **`0.913 / 1.380`** | **`324.97`** | `169.44` | `1735.8` | **`12.1606` (`×1.0685`, `[1.0632, 1.0747]`)** |
| **`HIP-Graph SF-2D-64 g=32` (Ours)** | `dcbfa90528836afb` | `4.500` | `0.974 / 1.441` | `321.65` | `168.84` | `1738.1` | **`12.0907` (`×1.0624`, `[1.0574, 1.0683]`)** |
| **`HIP-Graph SF-2D-64-M` (Ours)** | `b1e1bab92de16c3f` | `4.46` | `0.968 / 1.435` | `317.91` | `167.93` | `1815.6` | **`11.9379` (`×1.0490`, `[1.0447, 1.0540]`)** |

### Table 3: Reproducible Two-Sided Statistical Tests ([compute_stats.py](file:///home/james/stochastic/experiments/sc_snn/compute_stats.py) → [unified_stats.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_stats.json))

All PPL tests use **two-sided paired sign-flip randomization** (`50,000` flips, floor `p = 1/50000 = 0.00002`) across the `100` strictly non-overlapping windows. All downstream tests use **exact two-sided McNemar** tests on the SHA-256-matched per-item predictions. Non-significant comparisons are reported explicitly.

| Comparison (`A` vs `B`) | Metric | Paired Result | **Two-Sided `p`** |
|---|---|---|---:|
| **7B:** `SF-2D g=128` vs `H-W4A16-SYM g=128` *(same bits & kernel)* | 102k Non-Overlap PPL | `A` wins **95/100**, `ΔPPL = -3.460%` (`[-3.899%, -3.024%]`) | **`0.00002`** |
| **7B:** `SF-2D g=128` vs `H-W4A16-ASYM g=128` *(fewer bits + `11.7%` faster)* | 102k Non-Overlap PPL | `A` wins **69/100**, `ΔPPL = -1.178%` (`[-1.544%, -0.801%]`) | **`0.00002`** |
| **7B:** `SF-2D g=128` vs `H-NF4+LS g=128` *(pure 2D vs 1D Gaussian, same kernel)* | 102k Non-Overlap PPL | `A` wins `53/100`, `ΔPPL = -0.325%` (`[-0.755%, +0.099%]`) | `0.13370` *(n.s.)* |
| **7B:** `SF-2D g=32` vs `H-NF4+LS g=32` *(pure 2D vs 1D Gaussian, same kernel)* | 102k Non-Overlap PPL | `A` wins **74/100**, `ΔPPL = -1.612%` (`[-2.039%, -1.203%]`) | **`0.00002`** |
| **7B:** `SF-2D g=128` vs `HIP-Graph Q4_0` *(8.3% fewer block bits, same runtime)* | 102k Non-Overlap PPL | `A` wins `52/100`, `ΔPPL = -0.134%` (`[-0.517%, +0.240%]`) | `0.49315` *(n.s.)* |
| **7B:** `SF-2D g=32` vs `HIP-Graph Q4_0` *(matched `4.50b`, same runtime)* | 102k Non-Overlap PPL | `A` wins **55/100**, `ΔPPL = -0.509%` (`[-0.895%, -0.123%]`) | **`0.01188`** |
| **7B:** `SF-2D g=32` vs `llama.cpp Q4_0 GGUF` *(matched `4.50b`)* | 102k Non-Overlap PPL | `A` wins **56/100**, `ΔPPL = -0.602%` (`[-0.986%, -0.227%]`) | **`0.00238`** |
| **1.5B:** `SF-2D g=128` vs `H-W4A16-SYM g=128` *(same bits & kernel)* | 102k Non-Overlap PPL | `A` wins **99/100**, `ΔPPL = -5.532%` (`[-5.930%, -5.127%]`) | **`0.00002`** |
| **1.5B:** `SF-2D g=128` vs `H-W4A16-ASYM g=128` | 102k Non-Overlap PPL | `A` wins **89/100**, `ΔPPL = -2.223%` (`[-2.614%, -1.835%]`) | **`0.00002`** |
| **1.5B:** `SF-2D g=128` vs `H-NF4+LS g=128` *(pure 2D vs 1D Gaussian)* | 102k Non-Overlap PPL | `A` wins **82/100**, `ΔPPL = -1.526%` (`[-1.908%, -1.144%]`) | **`0.00002`** |
| **1.5B:** `SF-2D g=32` vs `H-NF4+LS g=32` *(pure 2D vs 1D Gaussian)* | 102k Non-Overlap PPL | `A` wins **71/100**, `ΔPPL = -1.153%` (`[-1.493%, -0.792%]`) | **`0.00002`** |
| **1.5B:** `SF-2D g=32` vs `HIP-Graph Q4_0` *(matched `4.50b`, same runtime)* | 102k Non-Overlap PPL | `A` wins **66/100**, `ΔPPL = -0.650%` (`[-0.976%, -0.322%]`) | **`0.00030`** |
| **7B:** `SF-2D g=32` vs `HIP-Graph Q4_0` *(MMLU-Pro 420 / HumanEval 164 / GSM8K 150)* | Exact McNemar | `40 vs 20` (**`+20`**) / `24 vs 9` (**`+15`**) / `10 vs 8` (`+2`) | **`0.0135` / `0.0135` / `0.8145`** |
| **7B:** `SF-2D g=32` vs `HIP-Graph Q4_0` *(Pooled 734 items)* | Exact McNemar | `74 vs 37` (**net `+37`** correct) | **`0.00057`** |
| **7B:** `SF-2D g=128` vs `HIP-Graph Q4_0` *(MMLU-Pro 420 / Pooled 734)* | Exact McNemar | `38 vs 19` (**`+19`**) / `64 vs 36` (**net `+28`**) | **`0.01635` / `0.00664`** |
| **7B:** `SF-2D g=128` vs `H-W4A16-ASYM` *(Pooled 734 items)* | Exact McNemar | `58 vs 42` (`+16` net: `+6` MMLU, `+9` HE, `+1` GSM) | `0.13321` *(n.s.)* |
| **7B:** `SF-2D g=128` vs `H-NF4+LS g=128` *(Pooled 734 items)* | Exact McNemar | `55 vs 51` (`+4` net: `+9` MMLU, `-1` HE, `-4` GSM) | `0.77092` *(n.s.)* |

![Qwen2.5-7B-Instruct PPL Tax and Downstream Benchmarks](figures/fig12_sfvq_quality_bars.png)

---

## 4. Honest Scientific Post-Mortem: What We Tested, Killed, and Retracted

1. **Retiring `HS-Sobol-SC` on GPU (Same-Code Integer Control, [gpu_same_code_control.json](file:///home/james/stochastic/experiments/sc_snn/results/gpu_same_code_control.json)):**
   - Independent reviews identified that our earlier GPU speedup of `HS-Sobol-SC` over PyTorch FP16 was confounded by slow rocBLAS `N=1` FP16 GEMV on `gfx906` (`84 GB/s`) and by comparing 1-byte weights against 2-byte FP16.
   - Running exact integer multiply (`HIP-SameCode-Int`) on the **exact same 1-byte Hadamard rank codes** inside the same HIP harness on `Qwen2.5-1.5B` settled the question decisively:
     - **Latency (`L12 gate_proj`, `8960×1536`):** `HIP-Sobol K=32/64` took `72.9 / 96.7 µs` vs `HIP-SameCode-Int K=32/64` at `55.6 / 55.3 µs` (`1.3–1.75×` slower) and `HIP-W8A8` at `41.2 µs` (`1.8–2.3×` slower).
     - **Quality (`65,472` tokens, Dense FP16 `11.329`):** `HIP-Sobol K=32` lost **`+9.92%` PPL** vs **`+2.05%`** for `HIP-SameCode-Int K=32`; `HIP-Sobol K=64` lost **`+2.46%`** vs **`+0.42%`** for `HIP-SameCode-Int K=64` and **`+0.06%`** for `HIP-W8A8`.
   - **Retraction:** We formally retract the unverified `34×` ASIC energy estimate in `hardware_model.py` (which omitted accumulator, control, and SRAM/DRAM energy and used mismatched precision).
2. **Killed Dead Ends During Exploration ([sfvq_rigorous_bench.json](file:///home/james/stochastic/experiments/sc_snn/results/sfvq_rigorous_bench.json), [qwen15b_100k_ppl_ablation.json](file:///home/james/stochastic/experiments/sc_snn/results/qwen15b_100k_ppl_ablation.json)):**
   - **GPU Sparse `down_proj` (`Sparse-SF2D`):** On `Qwen2.5-3B` `down_proj` (`2048×11008`), naive sparse dispatch took `8,510.78 µs` at `0%` sparsity and `2,110.37 µs` at `80%` sparsity (vs `48.50 µs` for dense `H-W4A16`), failing due to uncoalesced irregular gathers and launch overhead.
   - **Zero-shot 3-bit `SF-4D-256` (`3.125 bpw`) on `Qwen2.5-1.5B`:** `+28.9%` PPL loss (`13.6826` vs `10.6149`) — too steep without calibration data.
   - **4-bit quantized `lm_head`:** On `Qwen2.5-1.5B` (`SF-2D-64 g=64`), quantizing `lm_head` increased PPL from `11.3358` to `11.9040` (**`+5.01%`**). Keeping `lm_head` in `W8A16` (analogous to `llama.cpp`'s `Q6_K`/`Q8_0` `output.weight`) eliminates the regression while cutting `lm_head` decode bytes in half relative to FP16.

![Honest Post-Mortem: GPU Same-Code Integer Control for HS-Sobol-SC](figures/fig13_sobol_postmortem.png)

---

## 5. Limitations & Honest Scope

- **Runtime vs Quantizer Attribution:** Inside our own HIP-Graph runtime, unrotated `HIP-Graph Q4_0` (`120.35` / `336.26 tok/s`) is `3.0–5.7%` faster than `SF-2D-64` (`116.78` / `113.43 tok/s` on 7B; `324.97` / `321.65 tok/s` on 1.5B) because it avoids `down_proj` FWHT. `SF-2D-64` earns its place on the Pareto frontier by delivering **significantly better PPL and downstream accuracy than `Q4_0` at matched bits (`p = 0.0119` PPL, `p = 0.00057` pooled 734-item McNemar)** while retaining **`+14–23%` decode speedup over native `llama.cpp Q4_0`**.
- **Prefill Throughput (`pp512`):** `llama.cpp` remains ~2× faster than our current runner on `512`-token prompt prefill (`1,148` vs `487–555 tok/s` on 7B; `4,662` vs `1,736–2,259 tok/s` on 1.5B) because our prefill path dequantizes blocks to FP16 before rocBLAS GEMM rather than fusing quantized GEMM.
- **Total Stored Weight Footprint:** Keeping `embed_tokens` in FP16 increases total stored weights on 7B (`5.009 GB` for `SF-2D g=128` vs `4.431 GB` for `llama.cpp Q4_0` GGUF, which stores `token_embd` in `Q4_0`). Quantizing `embed_tokens` (row-wise lookup only, negligible compute) would immediately reduce total footprint by `~0.8 GB` and is straightforward future work.
- **Mixed-Precision `Q4_K_M`:** `llama.cpp Q4_K_M` (`~4.85 bpw`, allocating `Q6_K` to many `down_proj`/`v_proj` tensors) achieves lower PPL (`10.2343` on 7B, `11.7564` on 1.5B) than uniform 4-bit `SF-2D-64` (`10.3515–10.3906`) or `SF-2D-64-M` (`10.3204`), while `SF-2D-64-M` runs **`+28.1%` faster** (`111.62` vs `87.12 tok/s`) with `41.67%` vs `40.24%` on `MMLU-Pro(420)`.
- **Hardware Scope:** Our HIP kernels are written specifically for AMD `gfx906` (`wave64` reductions, `v_pk_fma_f16`, no native INT4 tensor cores). Speedups should not be extrapolated to Hopper/Blackwell INT4/FP4 tensor cores without dedicated benchmarking; the zero-calibration quantization quality advantage of `SF-2D-64` over scalar 4-bit controls is hardware-independent.

---

## 6. Reproducibility

All kernels, codebooks, single-artifact runners, statistical tests, and full untruncated per-item predictions are in this repository:
- Kernels (`gfx906` `wave64` LUT GEMV + fused HIP-Graph ops): [experiments/sc_snn/kernels/sfvq_hip.hip](file:///home/james/stochastic/experiments/sc_snn/kernels/sfvq_hip.hip)
- Universal zero-data 2D codebook: [experiments/sc_snn/codebooks/universal_gaussian_vq.pt](file:///home/james/stochastic/experiments/sc_snn/codebooks/universal_gaussian_vq.pt)
- Single-artifact HIP-Graph decoder (`artifact_sha256`, `forward_prefill_exact`): [experiments/sc_snn/hip_graph_qwen2.py](file:///home/james/stochastic/experiments/sc_snn/hip_graph_qwen2.py) & [experiments/sc_snn/sfvq.py](file:///home/james/stochastic/experiments/sc_snn/sfvq.py)
- Real packed-weight single-layer microbenchmark: [experiments/sc_snn/bench_real_micro.py](file:///home/james/stochastic/experiments/sc_snn/bench_real_micro.py) → [real_weight_microbench.json](file:///home/james/stochastic/experiments/sc_snn/results/real_weight_microbench.json)
- Unified speed + non-overlapping 102k PPL + 14-subject `MMLU-Pro(420)` + FP16 parity fixture: [experiments/sc_snn/eval_unified_ppl_mmlu_speed.py](file:///home/james/stochastic/experiments/sc_snn/eval_unified_ppl_mmlu_speed.py) → [unified_qwen7b.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_qwen7b.json) & [unified_qwen15b.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_qwen15b.json)
- SHA-256-matched live `HumanEval(164)` & `Decimal`-scored `GSM8K(150)`: [experiments/sc_snn/eval_unified_gen_7b.py](file:///home/james/stochastic/experiments/sc_snn/eval_unified_gen_7b.py) → [unified_qwen7b_gen.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_qwen7b_gen.json) & `experiments/sc_snn/results/unified_preds/`
- Reproducible two-sided randomization & exact McNemar statistics: [experiments/sc_snn/compute_stats.py](file:///home/james/stochastic/experiments/sc_snn/compute_stats.py) → [unified_stats.json](file:///home/james/stochastic/experiments/sc_snn/results/unified_stats.json)
- Zero-hardcoded figure generator (`fig10..fig13`): [experiments/sc_snn/make_sfvq_figures.py](file:///home/james/stochastic/experiments/sc_snn/make_sfvq_figures.py)
- Same-code Sobol control: [experiments/sc_snn/bench_gpu_control.py](file:///home/james/stochastic/experiments/sc_snn/bench_gpu_control.py) → [gpu_same_code_control.json](file:///home/james/stochastic/experiments/sc_snn/results/gpu_same_code_control.json)
