"""First-principles CMOS/FPGA energy, bit-op, and DRAM-traffic model for
Dense FP16/FP32, W4A4/W6A6 INT, Bipolar SC, HS-Sobol-SC, and Unified Bi-Spiking SC.

Uses standard Horowitz (ISSCC 2014, 45nm CMOS) operator energy benchmarks:
  - FP32 MAC : 3.7 pJ (mult) + 0.9 pJ (add) = 4.6 pJ
  - FP16 MAC : 1.1 pJ (mult) + 0.4 pJ (add) = 1.5 pJ
  - INT8 MAC : 0.2 pJ (mult) + 0.03 pJ (add) = 0.23 pJ
  - INT4 MAC : ~0.05 pJ (mult) + 0.015 pJ (add) = 0.065 pJ (quadratic mult scaling)
  - 1-bit AND + counter increment (active bit): ~0.002 pJ per switching bit-op
    (gated by measured switching activity alpha_AND!)
  - DRAM read (off-chip HBM/LPDDR): ~10–20 pJ/bit (dominant in batch-1 decode!)

This module computes honest, transparent compute-energy and memory-traffic
comparisons for Qwen2.5-0.5B and Qwen2.5-1.5B using empirically measured
switching activities from zeroshot_suite.json.
"""

import json
import os


def analyze_layer(name: str, O: int, D: int, group_size: int = 128):
    n_macs = O * D
    n_groups = O * (D // group_size)

    # 45nm Horowitz reference energies (pJ)
    E_FP32_MAC = 4.60
    E_FP16_MAC = 1.50
    E_INT8_MAC = 0.23
    E_INT4_MAC = 0.065
    # 1-bit logic gate (AND/XNOR) + bit-serial accumulator toggle energy (45nm CMOS):
    # Static/baseline ~0.001 pJ/bit-cycle + ~0.004 pJ per active toggle (1-bit AND=1).
    E_BIT_BASE = 0.001
    E_BIT_TOGGLE = 0.004
    E_DRAM_PER_BYTE = 120.0  # ~15 pJ/bit = 120 pJ/byte (conservative HBM/DDR midpoint)

    configs = [
        # (label, weight_bytes_eff, active_frac, compute_pJ_per_mac, notes)
        ("Dense FP32", 4.0, 1.0, E_FP32_MAC, "Exact FP32 FMA"),
        ("Dense FP16", 2.0, 1.0, E_FP16_MAC, "Exact FP16 FMA"),
        ("H-W8A8 INT8 (grp128)", 1.0 + 2.0 / group_size, 1.0, E_INT8_MAC, "8x8 int multiplier"),
        ("H-W4A4 INT4 (grp128)", 0.5 + 2.0 / group_size, 1.0, E_INT4_MAC, "4x4 int multiplier"),
        ("Bipolar Bernoulli SC K=1024", 1.25 + 2.0 / group_size, 1.0,
         1024 * (E_BIT_BASE + 0.50 * E_BIT_TOGGLE), "Needs K>=1024; 50% bit activity"),
        ("HS-Sobol-SC K=32 (6b packed)", 0.75 + 2.0 / group_size, 1.0,
         32 * (E_BIT_BASE + 0.089 * E_BIT_TOGGLE), "0 mults; measured AND act=0.089"),
        ("HS-Sobol-SC K=64 (7b packed)", 0.875 + 2.0 / group_size, 1.0,
         64 * (E_BIT_BASE + 0.089 * E_BIT_TOGGLE), "0 mults; measured AND act=0.089"),
        ("Bi-Spike 80% + Dense FP16 (down)", 2.0, 0.20, E_FP16_MAC, "Skips 80% DRAM + MACs"),
        ("Bi-Spike 80% + INT4 (down)", 0.5 + 2.0 / group_size, 0.20, E_INT4_MAC, "Skips 80% cols + 4b weights"),
        ("Bi-Spike 80% + Sobol-SC K=32 (down)", 0.75 + 2.0 / group_size, 0.20,
         32 * (E_BIT_BASE + 0.0183 / 0.20 * E_BIT_TOGGLE), "Skips 80% cols; measured total AND=0.0183"),
        ("Bi-Spike 80% + Sobol-SC K=64 (down)", 0.875 + 2.0 / group_size, 0.20,
         64 * (E_BIT_BASE + 0.0183 / 0.20 * E_BIT_TOGGLE), "Skips 80% cols; measured total AND=0.0183"),
    ]

    rows = []
    fp16_comp = n_macs * E_FP16_MAC
    fp16_dram = n_macs * 2.0 * E_DRAM_PER_BYTE
    for label, b_per_w, act_f, e_mac, notes in configs:
        dram_bytes = n_macs * b_per_w * act_f
        e_comp_uJ = (n_macs * act_f * e_mac) / 1e6
        e_dram_uJ = (dram_bytes * E_DRAM_PER_BYTE) / 1e6
        rows.append({
            "label": label,
            "dram_MB": round(dram_bytes / 1e6, 3),
            "compute_uJ": round(e_comp_uJ, 3),
            "dram_uJ": round(e_dram_uJ, 3),
            "total_uJ": round(e_comp_uJ + e_dram_uJ, 3),
            "compute_vs_fp16": round((fp16_comp / 1e6) / max(e_comp_uJ, 1e-12), 2),
            "dram_vs_fp16": round((fp16_dram / 1e6) / max(e_dram_uJ, 1e-12), 2),
            "notes": notes,
        })
    return {"layer": name, "O": O, "D": D, "rows": rows}


def main():
    out = [
        analyze_layer("Qwen2.5-0.5B MLP proj (4864x896)", 4864, 896),
        analyze_layer("Qwen2.5-1.5B MLP proj (8960x1536)", 8960, 1536),
    ]
    for blk in out:
        print(f"\n=== {blk['layer']} ===")
        print(f"{'Method':38s} | {'DRAM MB':>8s} | {'Comp uJ':>8s} | {'vs FP16':>7s} | {'DRAM vs FP16':>12s}")
        for r in blk["rows"]:
            print(f"{r['label']:38s} | {r['dram_MB']:8.3f} | {r['compute_uJ']:8.3f} | {r['compute_vs_fp16']:6.2f}x | {r['dram_vs_fp16']:11.2f}x")
    out_path = os.path.join(os.path.dirname(__file__), "results", "hardware_model.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
