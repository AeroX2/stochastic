# BitSpike-KV: Error-Certified Progressive Bit-Plane KV-Cache Quantization & Earlier GPU/FPGA LLM Inference Studies

> **Featured Novel Research Paper:** [**`PAPER_BITSPIKE_KV.md`**](PAPER_BITSPIKE_KV.md) — *BitSpike-KV: Error-Certified Progressive Bit-Plane KV-Cache Quantization with Selective Key Refinement and Sparse Value Fetching* (`gfx906` single-artifact `HIPv3` SHA-256: `fd38dbc4f6e2fe2d221608f913b514ebab7c5e7920ce253cdaf99bf5ff215909`).

![Real Full-Model GPU Latency Across 3 Families and Cross-Architecture Scaling](figures/fig16_bitspike_real_gpu_speedup.png)

## BitSpike-KV Headline Verified Results (5 Models / 4 Families, Single Compiled HIP Artifact)

| Benchmark (`Qwen2.5`, `Llama-3.1`, `Mistral-v0.3`, `SmolLM2`) | FP16 Dense (`HIPv3`) | Hadamard-4b (`HIPv3`) | TurboQuant-3b (`HIPv3`) | KIVI-2b (FP16 rec.) | Ablation: No $+2\text{b}$ K-Ref | **BitSpike-Fast (`HIPv3`)** | **BitSpike-Bal (`HIPv3`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stored KV VRAM** | `16.0 b/el` (`1.0×`) | `4.13 b/el` (`3.88×`) | `3.13 b/el` (`5.12×`) | `2.13 b/el` | `4.19 b/el` | **`4.19 b/el` (`3.82×`)** | **`4.19 b/el` (`3.82×`)** |
| **`Qwen2.5-7B` 20×4k PPL** (`G=7`, QKV-bias) | `10.4584` | `10.4909` (`+0.31%`) | `11.1193` (`+6.32%`) | `11.0394` (`+5.55%`) | `14.0934` (`+34.76%`) | **`10.6216` (`1.40 b/el`)** | **`10.5892` (`1.61 b/el`)** |
| **`Llama-3.1-8B` 20×4k PPL** (`G=4`, bias-free) | `9.1149` | `9.2730` (`+1.73%`) | `10.2533` (`+12.49%`) | `9.5176` (`+4.42%`) | `13.0340` (`+43.00%`) | **`9.4945` (`1.27 b/el`)** | **`9.3840` (`1.37 b/el`)** |
| **`Mistral-7B-v0.3` 20×4k PPL** (`G=4`, bias-free) | `6.7542` | `6.7951` (`+0.60%`) | `6.9467` (`+2.85%`) | `7.0541` (`+4.44%`) | `7.4193` (`+9.85%`) | **`6.8562` (`1.32 b/el`)** | **`6.8072` (`1.43 b/el`)** |
| **`Qwen2.5-1.5B` 20×4k PPL** (`G=6`, QKV-bias) | `10.8049` | `10.9729` (`+1.56%`) | `12.2184` (`+13.08%`) | `11.7283` (`+8.55%`) | `15.8123` (`+46.34%`) | **`10.9847` (`1.37 b/el`)** | **`10.9757` (`1.59 b/el`)** |
| **`SmolLM2-1.7B` 20×4k PPL** (MHA `G=1, d=64`) | `8.6915` | `9.0586` (`+4.22%`) | `115.78` (`+1,232%`) | `9.7042` (`+11.65%`) | `162.24` (`+1,767%`) | **`9.2634` (`1.27 b/el`)** | **`9.1693` (`1.32 b/el`)** |
| **Pooled 4-Model 5-Vault 8k NIAH (`40` trials)** | `40/40` | `40/40` | `37/40` | `27/40` | `23/40` | **`38/40`** (`Acc: 40/40`) | **`39/40`** (`Acc: 40/40`) |
| **Real 28L `Qwen2.5-7B` (`B=8, 16k`)** | `21.751 ms` (`7.34 GB`) | `28.291 ms` | `88.159 ms` | — | — | **`10.659 ms` (`2.04×`, `1.92 GB`)** | **`11.920 ms` (`1.82×`)** |
| **Real 32L `Llama-3.1-8B` (`B=8, 16k`)** | `27.549 ms` (`16.78 GB`) | `30.221 ms` | `40.770 ms` | — | — | **`11.170 ms` (`2.47×`, `4.39 GB`)** | **`11.436 ms` (`2.41×`)** |
| **Real 32L `Mistral-7B-v0.3` (`B=8, 16k`)** | `27.585 ms` (`16.78 GB`) | `30.230 ms` | `40.773 ms` | — | — | **`11.763 ms` (`2.35×`, `4.39 GB`)** | **`12.205 ms` (`2.26×`)** |
| **Cross-Arch `MHA-32h` (`L=32k, B=1`)** | `845.3 µs` (`635 GB/s`) | `913.4 µs` | `974.9 µs` | — | — | **`302.6 µs` (`2.79×`)** | — |

- **Key Contributions:** (1) **Nested Conditional Voronoi `2b→4b` Sphere Codebook** sits within `1.40%` of optimal unconstrained 4-bit Lloyd-Max (`MSE 0.00955` vs `0.00942`, `12.17×` lower than 2-bit); (2) **Two-Sided Error-Certified Spike Gate + GQA-Union Coalescing** skips `92.8–98.8%` of real 16k Stage-2 Key residuals & Values in a single sorting-free $O(L)$ pass across `Qwen2.5-7B`, `Llama-3.1-8B`, and `Mistral-7B-v0.3`; (3) **Decoupled Load-Balanced HIP FlashDecoding (`bitspike_kv_v3.hip`)** breaks *both* the HBM wall and the dense ALU/LDS dequantization wall (`2.04–2.52×` full-model speedup vs peak FP16, `2.79×` on 32-head MHA, `2.57–3.02×` vs Hadamard-4b, `3.22–8.27×` vs TurboQuant-3b, saving up to `12.39 GB` VRAM at `B=8, 16k`). We adopt strictly causal Smooth-K key centering (SageAttention, ICLR 2025; NSNQuant) uniformly across all rotational baselines and show via a 5-model ablation that it is indispensable on QKV-bias models (`Qwen2.5`) yet unnecessary on bias-free families (`Llama-3.1`, `Mistral-v0.3`, `SmolLM2`).

```bash
# Quick BitSpike-KV Reproduction (gfx906)
hipcc --offload-arch=gfx906 -O3 -shared -fPIC \
  experiments/novel_quant/kernels/bitspike_kv_v3.hip -o /tmp/libbitspike_kv_v3.so
python experiments/novel_quant/eval_bitspike_rigorous.py --model <QWEN25_7B_PATH> --ctx 4096 --n_seq 20 --suffix 512 --offload_emb --out experiments/novel_quant/results/rigorous_7b_20seq.json
python experiments/novel_quant/eval_bitspike_niah_and_real_gpu.py --model <QWEN25_7B_PATH> --mode real_gpu --lengths 4096,8192,16384 --batches 1,4,8 --offload_emb --out experiments/novel_quant/results/real_gpu_7b_28L.json
python experiments/novel_quant/generate_bitspike_figures.py && python experiments/novel_quant/audit_bitspike_paper.py
```

---

## Previous Study: Zero-Data Hadamard 2D-Gaussian Vector Quantization (`SF-2D-64`) & Single-HIP-Graph Decode on AMD Radeon VII

> **Audit-Clean Single-Artifact Paper:** [**`PAPER_SF2D_VQ.md`**](PAPER_SF2D_VQ.md) — *Zero-Data Hadamard Sign-Factored 2D-Gaussian Vector Quantization (`SF-2D-64`) and Single-HIP-Graph Decode on AMD Radeon VII (`gfx906`)*. *(Note: independently preceded in 2D-Gaussian weight VQ by HIGGS, NAACL 2025.)*

![Single-Artifact Speed-Quality Trade-off on AMD Radeon VII](figures/fig10_sfvq_pareto.png)

## Headline Verified Single-Artifact Results (AMD Radeon VII `gfx906`, 16 GB HBM2)

Every HIP-Graph row below is produced by **one single packed model artifact** (verified by SHA-256 across speed, prefill, non-overlapping PPL, stratified 14-subject `MMLU-Pro(420)`, live `HumanEval(164)`, and `Decimal`-scored `GSM8K(150)`), with **runtime speedups** explicitly separated from **quantizer quality gains** by including same-runtime `HIP-Graph Q4_0` and an equal-kernel 16-level 1D Gaussian scalar control (`H-NF4+LS`). All external `llama.cpp` baselines were converted from the exact same HuggingFace checkpoints and benchmarked with `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 5`.

### `Qwen2.5-7B-Instruct` (7.62B, 28 Layers)

| Engine & Quantizer | Block Bits | Active Dec / Total Wt (GB) | `tg128` d0 (`tok/s`) | `ctx512` (`tok/s`) | `pp512` (`tok/s`) | **102,300 Unique-Tok PPL** (`95% CI`) | **MMLU-Pro (420, 14-subj)** | **HumanEval (164)** | **GSM8K (150, Decimal)** |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Dense FP16 (HF) | `16.000` | `14.1 / 15.2` | — | — | — | `10.1098` (`×1.0000`) | `39.29%` | — | — |
| `llama.cpp Q8_0` GGUF | `8.500` | `~7.5 / 8.099` | `79.86` | — | `1036.4` | `10.1146` (`×1.0005`, `[1.0002, 1.0007]`) | `40.48%` | — | — |
| `llama.cpp Q4_K_M` GGUF | `~4.85` | `~4.4 / 4.683` | `87.12` | — | `966.6` | `10.2343` (`×1.0123`, `[1.0097, 1.0152]`) | `40.24%` | — | — |
| `llama.cpp Q4_0` GGUF | `4.500` | `~4.1 / 4.431` | `99.23` | — | **`1148.3`** | `10.4142` (`×1.0301`, `[1.0259, 1.0348]`) | `36.67%` | — | — |
| `HIP-Graph W8A16` (Ref) | `8.125` | `7.181 / 8.271` | `75.09` | `61.40` | `628.2` | `10.1061` (`×0.9996`, `[0.9994, 0.9999]`) | `39.29%` | `64.63%` | `84.67%` |
| **`HIP-Graph Q4_0` (same rt)** | `4.500` | `4.225 / 5.315` | **`120.35`** | **`89.74`** | `555.3` | `10.4045` (`×1.0291`, `[1.0249, 1.0338]`) | `36.67%` | `56.10%` | `83.33%` |
| `HIP-Graph H-W4A16-SYM g=128` | `4.125` | `3.919 / 5.009` | `116.92` | `89.28` | `488.7` | `10.7629` (`×1.0646`, `[1.0586, 1.0714]`) | `36.19%` | — | — |
| `HIP-Graph H-W4A16-ASYM g=128` | `4.250` | `4.021 / 5.111` | `104.59` | `81.95` | `483.7` | `10.5144` (`×1.0400`, `[1.0354, 1.0452]`) | `39.76%` | `54.88%` | `84.00%` |
| `HIP-Graph H-NF4+LS g=128` (1D) | `4.125` | `3.919 / 5.009` | `115.96` | `87.24` | `486.7` | `10.4244` (`×1.0311`, `[1.0260, 1.0368]`) | `39.05%` | `60.98%` | **`87.33%`** |
| **`HIP-Graph SF-2D-64 g=128` (Ours)** | **`4.125`** | **`3.919 / 5.009`** | **`116.78`** | `87.08` | `487.4` | **`10.3906` (`×1.0278`, `[1.0239, 1.0321]`)** | **`41.19%`** | `60.37%` | `84.67%` |
| **`HIP-Graph SF-2D-64 g=32` (Ours)** | `4.500` | `4.225 / 5.315` | `113.43` | `85.69` | `487.9` | **`10.3515` (`×1.0239`, `[1.0201, 1.0281]`)** | **`41.43%`** | **`65.24%`** | `84.67%` |
| **`HIP-Graph SF-2D-64-M` (Ours)** | `4.46` | `4.190 / 5.280` | `111.62` | `84.55` | `502.7` | **`10.3204` (`×1.0208`, `[1.0172, 1.0249]`)** | **`41.67%`** | — | — |

- **Systems/Runtime Win:** Our single-HIP-Graph decoder + `1 KB half2` LUT GEMV kernel (`555–613 GB/s` on real packed Qwen2.5 weights) speeds up all symmetric 4-bit formats by **`+18–21%` on 7B** (`116.78–120.35` vs `99.23 tok/s`) and **`+23–28%` on 1.5B** (`324.97–336.26` vs `263.44 tok/s`) over native `llama.cpp Q4_0` on short-context `tg128` decode. Same-runtime `HIP-Graph Q4_0` is the fastest single format (`120.35` / `336.26 tok/s`, skipping `down_proj` FWHT), while `llama.cpp` remains ~2× faster on batched `pp512` prefill (`1,148` vs `487–555 tok/s`).
- **Pure 2D Joint VQ Win (`SF-2D-64`):**
  - Beats rotated uniform scalar (`H-W4A16-SYM`, `H-W4A16-ASYM`) overwhelmingly on non-overlapping PPL (`two-sided p = 0.00002` on 1.5B & 7B) and runs **`+11.7%` faster** than `H-W4A16-ASYM` (`116.78` vs `104.59 tok/s`).
  - Beats even **16-level optimal 1D Gaussian Lloyd–Max (`H-NF4+LS`)** inside the *exact same* `1 KB` LUT kernel on `1.5B g=128` (`-1.526%`, `p = 0.00002`), `1.5B g=32` (`-1.153%`, `p = 0.00002`), and `7B g=32` (`-1.612%`, `p = 0.00002`); on `7B g=128`, the PPL edge (`-0.325%`, `p = 0.1337`) and pooled 734-item difference (`+4`, `p = 0.7709`) are not statistically significant.
  - Beats **same-runtime `HIP-Graph Q4_0`** at matched `4.500 bpw` (`SF-2D g=32`) on non-overlapping PPL (`7B p = 0.0119`, `1.5B p = 0.00030`) and across **734 pooled downstream items** (`+37` net, exact two-sided McNemar **`p = 0.00057`**, clearing `p = 0.0135` independently on both 14-subject `MMLU-Pro` and `HumanEval`).

---

## Earlier Investigations, FPGA Architecture Study & Honest Post-Mortem

1. **Main GPU Paper:** [PAPER_SF2D_VQ.md](PAPER_SF2D_VQ.md) — `SF-2D-64` universal 2D-Gaussian VQ, real-weight `555–613 GB/s` `gfx906` HIP kernels, single-HIP-Graph Qwen2 decoder, full runtime-separated `llama.cpp` + `HIP-Graph Q4_0` + `H-NF4+LS` comparisons, and honest `HS-Sobol-SC` post-mortem.
2. **FPGA Architecture Deep-Dive:** [BLOG_FPGA_QWEN38.md](BLOG_FPGA_QWEN38.md) — *Can an FPGA Actually Beat a GPU on LLM Inference (Like Qwen3.8-27B)?* Real Yosys 0.52 UltraScale+ synthesis, bit-exact Icarus Verilog simulation, JEDEC 16-bank HBM2/HBM2e scheduling, and GPU vs FPGA scorecards.
3. **Archived Investigation 1 (Retracted GPU/Energy Claims):** [experiments/sc_snn/PAPER_HS_SOBOL.md](experiments/sc_snn/PAPER_HS_SOBOL.md) — includes an erratum banner pointing to `bench_gpu_control.py` (`results/gpu_same_code_control.json`), which proved exact integer multiply beats Sobol bit-counting on the exact same 1-byte GPU codes on both speed (`1.3–1.75×`) and 65k-token PPL (`5–6×` less degradation).
4. **Archived Investigation 2:** [experiments/sc_snn/PAPER_BISPIKE.md](experiments/sc_snn/PAPER_BISPIKE.md) — Two-Sided Magnitude Bi-Spiking SwiGLU (`0.5B → 27B`).

## Quick Reproduction

```bash
# 1. Compile gfx906 SF-2D-64 + HIP-Graph decode kernels
hipcc --offload-arch=gfx906 -O3 -shared -fPIC \
  experiments/sc_snn/kernels/sfvq_hip.hip -o experiments/sc_snn/kernels/libsfvq_hip.so

# 2. Real packed-weight single-layer N=1 microbenchmark (Qwen2.5-1.5B & 7B)
PYTHONPATH=. python experiments/sc_snn/bench_real_micro.py

# 3. Unified single-artifact speed + 102,300 unique-token PPL + 14-subject MMLU-Pro(420)
PYTHONPATH=. python experiments/sc_snn/eval_unified_ppl_mmlu_speed.py --model 1.5b
PYTHONPATH=. python experiments/sc_snn/eval_unified_ppl_mmlu_speed.py --model 7b

# 4. SHA-256-matched live HIP-Graph HumanEval(164) & Decimal-scored GSM8K(150)
PYTHONPATH=. python experiments/sc_snn/eval_unified_gen_7b.py

# 5. Recompute two-sided randomization & exact McNemar statistics + regenerate fig10..fig13
python experiments/sc_snn/compute_stats.py
python experiments/sc_snn/make_sfvq_figures.py
```
