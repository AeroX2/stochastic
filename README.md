# Zero-Data Hadamard 2D-Gaussian Vector Quantization (`SF-2D-64`) & Stochastic/Spiking LLM Studies

> **🏆 Verified Real-World Inference Breakthrough:** [**`PAPER_SF2D_VQ.md`**](PAPER_SF2D_VQ.md) — *Zero-Data Hadamard Sign-Factored 2D-Gaussian Vector Quantization (`SF-2D-64`) Beats Scalar 4-Bit & `llama.cpp` End-to-End on AMD Radeon VII (`gfx906`)*.

![Zero-Data Hadamard SF-2D-64 Speed-Quality Pareto Frontier on AMD Radeon VII](figures/fig10_sfvq_pareto.png)

## Headline Verified Results (AMD Radeon VII `gfx906`, 16 GB HBM2)

All external baselines (`llama.cpp Q4_0`, `Q4_K_M`, `Q8_0`) were converted from the **exact same HuggingFace checkpoints** and benchmarked with `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 5` on the same GPU. All PPL evaluations use **102,300 held-out tokens** (`100 × 1024` windows) with **95% paired bootstrap CIs**; all `HumanEval(164)` & `GSM8K(150)` scores execute **live through our zero-overhead single-HIP-Graph decoder** (verified **32/32 exact FP16 token match** vs HuggingFace).

### `Qwen2.5-7B-Instruct` (7.62B, 28 Layers)

| Engine & Quantizer | Block Bits | Inf VRAM | **`tg128` (`tok/s`)** | **`ctx512` (`tok/s`)** | **102,300-tok PPL** (`95% CI`) | **MMLU-Pro (300)** | **HumanEval (164)** | **GSM8K (150)** |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| Dense FP16 / `W8A16` Ref | `16.0 / 8.1` | `15.5 / 8.1 GB` | `79.86*` | — | `9.7911` (`×1.0000`) | `35.33%` | `64.02%` | `78.67%` |
| `llama.cpp Q4_K_M` (`-ngl 99 -fa 1`) | `~4.85` (mix) | `~4.8 GB` | `87.12` | — | `9.8910` (`×1.0102`, `[1.0077, 1.0127]`) | `34.67%` | — | — |
| `llama.cpp Q4_0` (`-ngl 99 -fa 1`) | `4.500` | `~4.5 GB` | `99.23` | — | `10.0727` (`×1.0288`, `[1.0251, 1.0323]`) | `33.33%` | `56.10%` | `71.33%` |
| `HIP-Graph H-W4A16-ASYM` (tuned) | `4.250` | `5.23 GB` | `105.82` | `82.77` | `10.1439` (`×1.0360`, `[1.0321, 1.0401]`) | `28.00%` | `54.88%` | `72.67%` |
| `HIP-Graph H-W4A16-SYM` (same kernel) | `4.125` | `5.12 GB` | `119.19` | `90.39` | `10.2453` (`×1.0464`, `[1.0416, 1.0513]`) | `30.00%` | `60.98%` | `78.00%` |
| **`HIP-Graph SF-2D-64 g=128` (Ours)** | **`4.125`** | **`5.13 GB`** | **`120.80`** | **`91.19`** | **`10.0491` (`×1.0263`, `[1.0228, 1.0300]`)** | **`36.00%`** | **`60.37%`** | **`74.67%`** |
| **`HIP-Graph SF-2D-64 g=32` (Ours)** | **`4.500`** | `5.42 GB` | **`118.22`** | **`89.17`** | **`10.0210` (`×1.0235`, `[1.0204, 1.0266]`)** | **`37.00%`** | **`65.24%`** | **`77.33%`** |
| **`HIP-Graph SF-2D-64-M` (mixed, Ours)** | **`~4.55`** | `5.40 GB` | **`115.43`** | **`87.96`** | **`9.9562` (`×1.0169`, `[1.0140, 1.0199]`)** | **`37.67%`** | `59.15%` | `70.67%` |

- **`SF-2D-64 g=128` (`4.125 bpw`):** **`+21.7%` faster than `llama.cpp Q4_0`**, **`+38.7%` faster than `llama.cpp Q4_K_M`**, **`+14.2%` faster than our own identically-tuned `H-W4A16-ASYM`** — while cutting 102k-token PPL tax by **43.3%** vs bit- & kernel-matched `H-W4A16-SYM` (`p < 0.0001`) and **26.9%** vs `H-W4A16-ASYM` (`p < 0.0001`).
- **`SF-2D-64 g=32` (`4.500 bpw`, exact `Q4_0` bit-match):** **`+19.1%` faster than `llama.cpp Q4_0`** while beating `Q4_0` on 102k PPL (`p = 0.0013`) and across **614 pooled hard benchmark items** (`+35` net correct, exact McNemar `p = 0.0008`; `59.86%` 3-bench average matching `W8A16` reference `59.34%`).
- **`Qwen2.5-1.5B`:** **`319.25 tok/s`** (`SF-2D-64 g=128`, `+21.2%` vs `llama.cpp Q4_0` `263.44 tok/s`, `+37.9%` vs `Q4_K_M` `231.45 tok/s`), beating `llama.cpp Q4_0` on 102k PPL (`11.308` vs `11.358`, `p = 0.0123`).

---

## Earlier Investigations, FPGA Architecture Study & Honest Post-Mortem

1. **Main GPU Breakthrough Paper:** [PAPER_SF2D_VQ.md](PAPER_SF2D_VQ.md) — `SF-2D-64` universal 2D-Gaussian VQ, `689 GB/s` `gfx906` HIP kernels, single-HIP-Graph Qwen2 decoder, full `llama.cpp` comparison, and honest `HS-Sobol-SC` post-mortem.
2. **FPGA Architecture Deep-Dive (Blog-Style Guide):** [BLOG_FPGA_QWEN38.md](BLOG_FPGA_QWEN38.md) — *Can an FPGA Actually Beat a GPU on LLM Inference (Like Qwen3.8-27B)?* Real Yosys 0.52 UltraScale+ synthesis, bit-exact Icarus Verilog simulation, JEDEC 16-bank HBM2/HBM2e scheduling, Randomized Left-Only Hadamard `SF-4D/SF-2D` + Event-Driven Spiking (verified end-to-end on `Qwen2.5-7B-Instruct`), and strictly audited apples-to-apples GPU vs FPGA scorecards ([experiments/fpga_eval](experiments/fpga_eval)).
3. **Archived Investigation 1 (Retracted GPU/Energy Claims):** [experiments/sc_snn/PAPER_HS_SOBOL.md](experiments/sc_snn/PAPER_HS_SOBOL.md) — includes an erratum banner pointing to `bench_gpu_control.py` (`results/gpu_same_code_control.json`), which proved exact integer multiply beats Sobol bit-counting on the exact same 1-byte GPU codes on both speed (`1.3–1.75×`) and 65k-token PPL (`5–6×` less degradation).
4. **Archived Investigation 2:** [experiments/sc_snn/PAPER_BISPIKE.md](experiments/sc_snn/PAPER_BISPIKE.md) — Two-Sided Magnitude Bi-Spiking SwiGLU (`0.5B → 27B` including 64-layer hybrid `Qwen3.8-27B`).

## Quick Reproduction

```bash
# 1. Compile gfx906 SF-2D-64 + HIP-Graph decode kernels
hipcc --offload-arch=gfx906 -O3 -shared -fPIC \
  experiments/sc_snn/kernels/sfvq_hip.hip -o experiments/sc_snn/kernels/libsfvq_hip.so

# 2. Full-model HIP-Graph E2E decode benchmark (Qwen2.5-1.5B & Qwen2.5-7B-Instruct)
PYTHONPATH=. python experiments/sc_snn/bench_hip_graph_e2e.py

# 3. 102,300-token PPL (with 95% paired bootstrap CIs) & MMLU-Pro(300) vs exact llama.cpp GGUFs
PYTHONPATH=. python experiments/sc_snn/eval_qwen7b_ppl_mmlu.py

# 4. Live 120 tok/s HIP-Graph HumanEval(164) & GSM8K(150) with per-item outputs saved
PYTHONPATH=. python experiments/sc_snn/eval_qwen7b_hipgraph_gen.py

# 5. Regenerate all 300 DPI publication figures (fig10..fig13)
python experiments/sc_snn/make_sfvq_figures.py
```
