"""Synthesize all Verilog MAC tiles with Yosys (Xilinx UltraScale+ FPGA & CMOS 2-input gates)
and compute real hardware-grounded raw tok/s rooflines across FPGA boards vs Radeon VII.

Runs 100% on CPU (zero GPU usage). Outputs JSON + clean summary tables to experiments/fpga_eval/out/.
"""

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
RTL_DIR = os.path.join(ROOT, "rtl")
OUT_DIR = os.path.join(ROOT, "out")
NATIVE_ROOT = os.path.join(ROOT, "native_yosys", "usr")
YOSYS_BIN = os.path.join(NATIVE_ROOT, "bin", "yosys")
YOSYS_ENV = os.environ.copy()
YOSYS_ENV["LD_LIBRARY_PATH"] = os.path.join(NATIVE_ROOT, "lib", "x86_64-linux-gnu") + ":" + YOSYS_ENV.get("LD_LIBRARY_PATH", "")
YOSYS_ENV["PATH"] = os.path.join(NATIVE_ROOT, "bin") + ":" + YOSYS_ENV.get("PATH", "")

# Metadata per module:
# (module_name, display_name, macs_per_cycle, eff_bpw, snr_note, category)
MODULES = [
    ("sobol_k32_full_8lane",      "HS-Sobol K=32 (full: ROM+AND+pop)", 8.0,      6.125, "11.4–14.2 (6b code)",   "Sobol SC"),
    ("sobol_k32_pre_8lane",       "HS-Sobol K=32 (pre-exp lower bnd)", 8.0,      6.125, "11.4–14.2 (no ROM)",    "Sobol SC"),
    ("sobol_k64_pre_8lane",       "HS-Sobol K=64 (pre-exp lower bnd)", 8.0,      7.125, "20.1–24.8 (no ROM)",    "Sobol SC"),
    ("sobol_k32_bitserial_8lane", "HS-Sobol K=32 (bit-serial 32 cyc)", 8.0/32.0, 6.125, "11.4–14.2 (serial)",    "Sobol SC"),
    ("int6_w6a6_lut_8lane",       "Exact INT W6A6 (LUT-only)",         8.0,      6.125, "37.2 (exact 6x6)",      "Exact INT"),
    ("int6_w6a6_dsp_8lane",       "Exact INT W6A6 (with DSP48E2)",     8.0,      6.125, "37.2 (exact 6x6)",      "Exact INT"),
    ("int4_w4a8_lut_8lane",       "Exact INT W4A8 (LUT-only)",         8.0,      4.125, "~16–20 (4b weight)",    "Exact INT"),
    ("int4_w4a8_dsp_8lane",       "Exact INT W4A8 (with DSP48E2)",     8.0,      4.125, "~16–20 (4b weight)",    "Exact INT"),
    ("int8_w8a8_lut_8lane",       "Exact INT W8A8 (LUT-only)",         8.0,      8.125, "153–190 (1B exact)",    "Exact INT"),
    ("int8_w8a8_dsp_8lane",       "Exact INT W8A8 (with DSP48E2)",     8.0,      8.125, "153–190 (1B exact)",    "Exact INT"),
    ("bitplane_w4a6_64wide",      "Bit-Plane W4A6 (64b pop, 0 mult)",  64.0/24.0,4.125, "~15–18 (exact W4A6)",   "Bit-Plane"),
    ("sf2d64_vq_lut_8lane",       "SF-2D-64 VQ (LUT-only, sfvq.py)",   8.0,      4.125, "beats W4A16 PPL",       "VQ / LUT"),
    ("sf2d64_vq_dsp_8lane",       "SF-2D-64 VQ (DSP48E2, sfvq.py)",    8.0,      4.125, "beats W4A16 PPL",       "VQ / LUT"),
    ("ternary_1p58_8lane",        "Ternary 1.58-bit BitNet (0 mult)",  8.0,      1.625, "needs QAT/BitNet",      "Ultra-Low"),
    ("tmac_lut_4w_8lane",         "T-MAC 4w LUTRAM (1.5b, 0 mult)",    8.0,      1.625, "needs QAT/2b-VQ",       "Ultra-Low"),
]


def parse_yosys_stat(stdout: str) -> dict:
    """Parse cell counts from Yosys `stat` output (handles both Yosys 0.3x and 0.5x formats)."""
    cells = {}
    # Find the LAST `stat` block (after all synthesis passes finish)
    blocks = stdout.split("Printing statistics.")
    section = blocks[-1] if len(blocks) > 1 else stdout
    in_cells = False
    for line in section.splitlines():
        if "Number of cells:" in line or re.match(r"^\s+\d+\s+cells\s*$", line):
            in_cells = True
            continue
        if in_cells:
            # Yosys 0.5x format: "    123   LUT6"
            m_new = re.match(r"^\s+(\d+)\s+([A-Za-z0-9_$\-]+)\s*$", line)
            # Yosys 0.3x format: "    LUT6   123"
            m_old = re.match(r"^\s+([A-Za-z0-9_$\-]+)\s+(\d+)\s*$", line)
            if m_new and m_new.group(2) not in ("submodules", "wires", "ports", "memories", "processes"):
                cells[m_new.group(2)] = int(m_new.group(1))
            elif m_old and not m_old.group(1).isdigit():
                cells[m_old.group(1)] = int(m_old.group(2))
            elif line.strip() == "" or line.startswith("==="):
                in_cells = False
    return cells


def parse_ltp(stdout: str) -> int:
    """Parse longest topological path length from Yosys `ltp` output."""
    matches = re.findall(r"Longest topological path.*?\(length=(\d+)\)", stdout)
    return int(matches[-1]) if matches else -1


def run_yosys(script: str) -> tuple[str, int]:
    proc = subprocess.run(
        [YOSYS_BIN, "-p", script],
        capture_output=True,
        text=True,
        env=YOSYS_ENV,
        timeout=300,
    )
    return proc.stdout + "\n" + proc.stderr, proc.returncode


def synth_one(entry: tuple) -> dict:
    mod, label, macs_per_cyc, bpw, snr_note, cat = entry
    vpath = os.path.join(RTL_DIR, f"{mod}.v")
    t0 = time.perf_counter()

    # Use -nodsp explicitly for LUT-only controls and multiplier-free designs
    nodsp_flag = "-nodsp" if ("_lut_" in mod or cat in ("Sobol SC", "Bit-Plane", "Ultra-Low")) else ""

    # 1. Xilinx UltraScale+ FPGA synthesis (-abc9 for LUT6/CARRY-aware mapping)
    xilinx_cmd = (
        f"read_verilog {vpath}; "
        f"synth_xilinx -family xcup -noiopad -abc9 {nodsp_flag} -top {mod}; "
        f"stat"
    )
    out_x, rc_x = run_yosys(xilinx_cmd)
    if rc_x != 0:
        raise RuntimeError(f"Xilinx synth failed for {mod}:\n{out_x}")
    x_cells = parse_yosys_stat(out_x)
    x_depth = -1

    # Count FPGA primitives
    luts_logic = sum(x_cells.get(f"LUT{k}", 0) for k in range(1, 7))
    # Distributed LUTRAM equivalents on UltraScale+
    luts_ram = (
        x_cells.get("RAM64X1D", 0) * 1
        + x_cells.get("RAM64X1S", 0) * 1
        + x_cells.get("RAM32X1D", 0) * 1
        + x_cells.get("RAM32X1S", 0) * 1
        + x_cells.get("RAM64M", 0) * 4
        + x_cells.get("RAM64M8", 0) * 8
        + x_cells.get("RAM32M", 0) * 4
        + x_cells.get("RAM32M16", 0) * 8
    )
    total_luts = luts_logic + luts_ram
    ffs = sum(v for k, v in x_cells.items() if k.startswith("FD"))
    dsps = sum(v for k, v in x_cells.items() if k.startswith("DSP"))
    carries = sum(v for k, v in x_cells.items() if k.startswith("CARRY"))
    muxes = sum(v for k, v in x_cells.items() if k.startswith("MUXF"))
    brams = sum(v for k, v in x_cells.items() if k.startswith("RAMB"))

    # 2. Generic CMOS 2-input standard-cell gate synthesis (exact transistor equivalents!)
    cmos_cmd = (
        f"read_verilog {vpath}; "
        f"synth -top {mod}; "
        f"abc -fast -g cmos2; "
        f"opt_clean; "
        f"stat; ltp"
    )
    out_c, rc_c = run_yosys(cmos_cmd)
    if rc_c != 0:
        raise RuntimeError(f"CMOS synth failed for {mod}:\n{out_c}")
    c_cells = parse_yosys_stat(out_c)
    c_depth = parse_ltp(out_c)
    x_depth = c_depth

    n_not = c_cells.get("$_NOT_", 0)
    n_nand = c_cells.get("$_NAND_", 0)
    n_nor = c_cells.get("$_NOR_", 0)
    n_dff = sum(v for k, v in c_cells.items() if "DFF" in k or "SDFF" in k)
    cmos_comb_gates = n_not + n_nand + n_nor
    # Standard static CMOS transistor counts: NOT=2T, NAND2=4T, NOR2=4T, DFF=~24T
    cmos_comb_transistors = 2 * n_not + 4 * n_nand + 4 * n_nor
    cmos_total_transistors = cmos_comb_transistors + 24 * n_dff

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "module": mod,
        "label": label,
        "category": cat,
        "macs_per_cyc": round(macs_per_cyc, 4),
        "eff_bpw": bpw,
        "snr_note": snr_note,
        "xilinx": {
            "luts_total": total_luts,
            "luts_logic": luts_logic,
            "luts_ram": luts_ram,
            "ffs": ffs,
            "dsps": dsps,
            "carries": carries,
            "muxes": muxes,
            "brams": brams,
            "depth": x_depth,
            "luts_per_mac_cyc": round(total_luts / macs_per_cyc, 2),
            "ffs_per_mac_cyc": round(ffs / macs_per_cyc, 2),
            "dsps_per_mac_cyc": round(dsps / macs_per_cyc, 3),
            "raw_cells": x_cells,
        },
        "cmos": {
            "comb_gates": cmos_comb_gates,
            "dffs": n_dff,
            "comb_transistors": cmos_comb_transistors,
            "total_transistors": cmos_total_transistors,
            "depth": c_depth,
            "comb_gates_per_mac_cyc": round(cmos_comb_gates / macs_per_cyc, 1),
            "comb_transistors_per_mac_cyc": round(cmos_comb_transistors / macs_per_cyc, 1),
            "total_transistors_per_mac_cyc": round(cmos_total_transistors / macs_per_cyc, 1),
            "raw_cells": c_cells,
        },
        "synth_sec": elapsed,
    }


def compute_rooflines(synth_results: list[dict]) -> dict:
    """Compute realistic raw tok/s rooflines for concrete FPGA boards vs GPUs."""
    # Real FPGA boards (with conservative shell LUT overhead & 70% max routable LUT utilization)
    fpgas = [
        {
            "name": "Kria KV260 / ZU5EV (~$250)",
            "luts_avail": int((117_120 - 20_000) * 0.70),
            "dsps_avail": int(1_248 * 0.85),
            "mem_gb": 4.0,
            "peak_bw_gbs": 19.2,
            "sustained_bw_gbs": 14.5,  # 64-bit DDR4-2400 realistic ~75%
            "fmax_mhz": 220.0,
            "tdp_w": 15,
        },
        {
            "name": "Kintex US+ KU15P (~$2,000)",
            "luts_avail": int((522_720 - 50_000) * 0.70),
            "dsps_avail": int(1_968 * 0.85),
            "mem_gb": 8.0,
            "peak_bw_gbs": 38.4,
            "sustained_bw_gbs": 29.0,  # Dual-channel DDR4
            "fmax_mhz": 250.0,
            "tdp_w": 45,
        },
        {
            "name": "Alveo U50 used (~$1,500)",
            "luts_avail": int((871_680 - 150_000) * 0.70),
            "dsps_avail": int(5_952 * 0.85),
            "mem_gb": 8.0,
            "peak_bw_gbs": 316.0,
            "sustained_bw_gbs": 190.0, # HBM2 (201 GB/s usable shell limit)
            "fmax_mhz": 250.0,
            "tdp_w": 75,
        },
        {
            "name": "Alveo U280 used (~$2,800)",
            "luts_avail": int((1_303_680 - 180_000) * 0.70),
            "dsps_avail": int(9_024 * 0.85),
            "mem_gb": 8.0,
            "peak_bw_gbs": 460.0,
            "sustained_bw_gbs": 360.0, # 32 HBM2 pseudo-channels (~78% sustained)
            "fmax_mhz": 250.0,
            "tdp_w": 225,
        },
        {
            "name": "Alveo V80 new (~$10,000+)",
            "luts_avail": int((2_574_000 - 250_000) * 0.70),
            "dsps_avail": int(10_848 * 0.85),
            "mem_gb": 32.0,
            "peak_bw_gbs": 819.0,
            "sustained_bw_gbs": 660.0, # HBM2e
            "fmax_mhz": 300.0,
            "tdp_w": 300,
        },
    ]

    # GPU references (peak & realistic GEMV sustained bandwidth)
    gpus = [
        {
            "name": "AMD Radeon VII (OWNED, $0)",
            "mem_gb": 16.0,
            "peak_bw_gbs": 1024.0,
            "sustained_bw_gbs": 700.0,   # Realistic optimized HIP-Graph GEMV (~68% of 1TB/s)
            "measured_sf2d_gbs": 464.0,  # Already measured on Qwen3-14B in sfvq_rigorous_bench.json!
            "tdp_w": 295,
        },
        {
            "name": "Used RTX 3090 (~$750)",
            "mem_gb": 24.0,
            "peak_bw_gbs": 936.0,
            "sustained_bw_gbs": 750.0,
            "tdp_w": 350,
        },
        {
            "name": "RTX 4090 (~$1,800)",
            "mem_gb": 24.0,
            "peak_bw_gbs": 1008.0,
            "sustained_bw_gbs": 820.0,
            "tdp_w": 450,
        },
    ]

    # Models: (name, linear_params_B, lm_head_params_B)
    # Note: lm_head usually stays in FP16/INT8; linear params are quantized
    models = [
        {"name": "Qwen2.5-1.5B", "lin_params": 1.31e9, "emb_params": 0.23e9},
        {"name": "Qwen2.5-3B",   "lin_params": 2.78e9, "emb_params": 0.31e9},
        {"name": "Qwen3-8B",     "lin_params": 6.96e9, "emb_params": 0.62e9},
    ]

    # Pick representative synthesized schemes to evaluate on each FPGA
    by_mod = {r["module"]: r for r in synth_results}
    schemes = [
        ("sobol_k32_full_8lane",  "Sobol K=32 (6.1b)"),
        ("int4_w4a8_lut_8lane",   "W4A8 INT4 (4.1b, LUT)"),
        ("int4_w4a8_dsp_8lane",   "W4A8 INT4 (4.1b, DSP)"),
        ("sf2d64_vq_dsp_8lane",   "SF-2D-64 VQ (4.1b)"),
        ("ternary_1p58_8lane",    "BitNet 1.58b (1.6b)"),
        ("tmac_lut_4w_8lane",     "T-MAC 1.5b LUTRAM"),
    ]

    rooflines = {}
    for m in models:
        mname = m["name"]
        rooflines[mname] = {"gpus": [], "fpgas": []}

        # GPU rooflines at 4.125 bpw (SF-2D / W4A16) and 1.625 bpw (1.58-bit ternary)
        for g in gpus:
            g_entry = {"device": g["name"], "mem_gb": g["mem_gb"], "peak_bw_gbs": g["peak_bw_gbs"], "tdp_w": g["tdp_w"]}
            for tag, bpw in [("w4_4.125b", 4.125), ("w8_8.125b", 8.125), ("ternary_1.625b", 1.625)]:
                # Linear weights at bpw + lm_head at 8-bit (or FP16/2) + ~5% KV/overhead
                model_gb = (m["lin_params"] * (bpw / 8.0) + m["emb_params"] * 1.0) / 1e9
                fits = model_gb * 1.15 < g["mem_gb"]
                tok_s_sust = round(g["sustained_bw_gbs"] / model_gb, 1) if fits else 0.0
                g_entry[tag] = {
                    "model_gb": round(model_gb, 2),
                    "fits": fits,
                    "tok_s_sustained": tok_s_sust,
                    "tok_s_peak": round(g["peak_bw_gbs"] / model_gb, 1) if fits else 0.0,
                }
            rooflines[mname]["gpus"].append(g_entry)

        # FPGA rooflines: min(Compute_Ceiling_from_Yosys, Memory_BW_Ceiling)
        for f in fpgas:
            f_entry = {"device": f["name"], "mem_gb": f["mem_gb"], "sustained_bw_gbs": f["sustained_bw_gbs"], "tdp_w": f["tdp_w"], "schemes": {}}
            for mod_key, s_label in schemes:
                r = by_mod[mod_key]
                bpw = r["eff_bpw"]
                model_gb = (m["lin_params"] * (bpw / 8.0) + m["emb_params"] * 1.0) / 1e9
                fits = model_gb * 1.15 < f["mem_gb"]
                # Memory-bandwidth ceiling (batch=1 decode)
                bw_tok_s = f["sustained_bw_gbs"] / model_gb

                # Compute ceiling from ACTUAL Yosys LUT & DSP counts!
                luts_per_mac = max(r["xilinx"]["luts_per_mac_cyc"], 0.01)
                dsps_per_mac = r["xilinx"]["dsps_per_mac_cyc"]
                max_macs_lut = f["luts_avail"] / luts_per_mac
                max_macs_dsp = (f["dsps_avail"] / dsps_per_mac) if dsps_per_mac > 0 else float("inf")
                max_macs_per_cyc = min(max_macs_lut, max_macs_dsp)
                bottleneck_hw = "DSP" if max_macs_dsp < max_macs_lut else "LUT"

                # Total MACs per token = linear_params + emb_params (1 MAC per weight at batch 1)
                total_macs_per_tok = m["lin_params"] + m["emb_params"]
                gmacs_per_s = max_macs_per_cyc * (f["fmax_mhz"] / 1000.0)  # GMAC/s
                compute_tok_s = (gmacs_per_s * 1e9) / total_macs_per_tok

                actual_tok_s = min(bw_tok_s, compute_tok_s) if fits else 0.0
                regime = "OOM" if not fits else ("MEM-BW" if bw_tok_s <= compute_tok_s else f"COMPUTE({bottleneck_hw})")

                # Prefill (batch=512, compute-bound!) in tokens/sec
                prefill_tok_s = round(compute_tok_s, 1) if fits else 0.0

                f_entry["schemes"][s_label] = {
                    "model_gb": round(model_gb, 2),
                    "fits": fits,
                    "max_macs_per_cyc": int(max_macs_per_cyc),
                    "gmacs_per_s": round(gmacs_per_s, 1),
                    "bw_tok_s": round(bw_tok_s, 1),
                    "compute_tok_s": round(compute_tok_s, 1),
                    "decode_tok_s": round(actual_tok_s, 1),
                    "tok_per_watt": round(actual_tok_s / f["tdp_w"], 2) if fits else 0.0,
                    "prefill_tok_s": prefill_tok_s,
                    "regime": regime,
                }
            rooflines[mname]["fpgas"].append(f_entry)

    return rooflines


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(YOSYS_BIN):
        sys.exit(f"ERROR: Yosys not found at {YOSYS_BIN}")

    print(f"Running Yosys synthesis across {len(MODULES)} RTL tiles on CPU ({os.cpu_count()} threads)...")
    t_all = time.perf_counter()

    results = []
    # Run up to 4 parallel Yosys jobs (4 physical cores on Xeon W-2223)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(synth_one, m): m[0] for m in MODULES}
        done_map = {}
        for fut in concurrent.futures.as_completed(futs):
            mod = futs[fut]
            res = fut.result()
            done_map[mod] = res
            x = res["xilinx"]
            c = res["cmos"]
            print(
                f"  [OK] {mod:28s} | LUTs/MAC={x['luts_per_mac_cyc']:6.1f} | DSP/MAC={x['dsps_per_mac_cyc']:4.2f} "
                f"| Depth={x['depth']:2d} | CMOS_T/MAC={c['comb_transistors_per_mac_cyc']:7.1f} ({res['synth_sec']}s)",
                flush=True,
            )
    results = [done_map[m[0]] for m in MODULES]
    print(f"\nAll {len(results)} modules synthesized in {time.perf_counter() - t_all:.1f}s.")

    rooflines = compute_rooflines(results)

    out_json = os.path.join(OUT_DIR, "fpga_synth_and_roofline.json")
    with open(out_json, "w") as fh:
        json.dump({"synthesis": results, "rooflines": rooflines}, fh, indent=2)
    print(f"Saved full results to {out_json}\n")

    # Pretty print Table 1: Hardware Area Synthesis (Normalized per 1 MAC/cycle)
    print("=" * 124)
    print("TABLE 1: REAL YOSYS SYNTHESIS — XILINX ULTRASCALE+ FPGA & GENERIC CMOS (NORMALIZED TO 1 MAC/CYCLE)")
    print("=" * 124)
    hdr = f"{'Method':36s} | {'BPW':>5s} | {'LUT/MAC':>7s} | {'FF/MAC':>6s} | {'DSP/MAC':>7s} | {'Depth':>5s} | {'CMOS Gates/MAC':>14s} | {'CMOS Tr/MAC':>11s} | {'Quality/SNR'}"
    print(hdr)
    print("-" * 124)
    for r in results:
        x = r["xilinx"]
        c = r["cmos"]
        print(
            f"{r['label']:36s} | {r['eff_bpw']:5.2f} | {x['luts_per_mac_cyc']:7.1f} | {x['ffs_per_mac_cyc']:6.1f} | "
            f"{x['dsps_per_mac_cyc']:7.2f} | {x['depth']:5d} | {c['comb_gates_per_mac_cyc']:14.1f} | "
            f"{c['comb_transistors_per_mac_cyc']:11.1f} | {r['snr_note']}"
        )

    # Pretty print Table 2: Raw Decode tok/s Roofline (Qwen2.5-1.5B & Qwen2.5-3B)
    for mname in ["Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen3-8B"]:
        print("\n" + "=" * 120)
        print(f"TABLE 2 ({mname}): RAW BATCH-1 DECODE TOK/S ROOFLINE (FPGAs USING ACTUAL SYNTHESIZED LUTs/DSPs vs GPUs)")
        print("=" * 120)
        print("GPUs:")
        for g in rooflines[mname]["gpus"]:
            w4 = g["w4_4.125b"]
            w8 = g["w8_8.125b"]
            t1 = g["ternary_1.625b"]
            s_w4 = f"{w4['tok_s_sustained']:6.1f} tok/s ({w4['model_gb']:.2f} GB)" if w4["fits"] else "OOM"
            s_w8 = f"{w8['tok_s_sustained']:6.1f} tok/s ({w8['model_gb']:.2f} GB)" if w8["fits"] else "OOM"
            s_t1 = f"{t1['tok_s_sustained']:6.1f} tok/s ({t1['model_gb']:.2f} GB)" if t1["fits"] else "OOM"
            print(f"  {g['device']:30s} | W4 (4.1b): {s_w4:24s} | W8 (8.1b): {s_w8:24s} | 1.58b: {s_t1}")
        print("\nFPGAs (decode tok/s [bottleneck]):")
        print(f"  {'FPGA Board':28s} | {'Sobol K=32 (6.1b)':>19s} | {'W4A8 INT4 (4.1b)':>19s} | {'SF-2D-64 (4.1b)':>19s} | {'BitNet 1.58b (1.6b)':>21s}")
        print("  " + "-" * 116)
        for f in rooflines[mname]["fpgas"]:
            sc = f["schemes"]
            def fmt(key):
                v = sc[key]
                if not v["fits"]:
                    return "OOM"
                return f"{v['decode_tok_s']:5.1f} [{v['regime']}]"
            print(
                f"  {f['device']:28s} | {fmt('Sobol K=32 (6.1b)'):>19s} | "
                f"{fmt('W4A8 INT4 (4.1b, LUT)'):>19s} | {fmt('SF-2D-64 VQ (4.1b)'):>19s} | "
                f"{fmt('BitNet 1.58b (1.6b)'):>21s}"
            )


if __name__ == "__main__":
    main()
