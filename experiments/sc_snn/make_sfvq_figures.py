"""Generate publication-quality 300 DPI figures from strictly verified single-artifact JSONs.

Zero hardcoded arrays. Every point traces directly to:
  - experiments/sc_snn/results/unified_qwen7b.json
  - experiments/sc_snn/results/unified_qwen15b.json
  - experiments/sc_snn/results/unified_qwen7b_gen.json
  - experiments/sc_snn/results/real_weight_microbench.json
  - experiments/sc_snn/results/llama_bench_15b_7b.json
  - experiments/sc_snn/results/gpu_same_code_control.json
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.92,
})

os.makedirs("figures", exist_ok=True)


def compute_pareto_frontier(points):
    """Exact non-dominated frontier: maximize x (tok/s), minimize y (PPL)."""
    # Sort descending by speed x, then ascending by PPL y
    srt = sorted(points, key=lambda p: (-p[0], p[1]))
    front = []
    best_y = float("inf")
    for x, y in srt:
        if y < best_y - 1e-9:
            front.append((x, y))
            best_y = y
    front.sort(key=lambda p: p[0])
    return [p[0] for p in front], [p[1] for p in front]


def fig10_pareto():
    u7  = json.load(open("experiments/sc_snn/results/unified_qwen7b.json"))
    u15 = json.load(open("experiments/sc_snn/results/unified_qwen15b.json"))
    lb  = json.load(open("experiments/sc_snn/results/llama_bench_15b_7b.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))

    # --- Panel A: Qwen2.5-7B-Instruct (strictly non-overlapping 102,300 unique tokens, depth-0 tg128) ---
    d7 = u7["Dense FP16 (HF)"]["ppl_100k"]
    pts7 = [
        ("llama.cpp Q4_K_M\n(~4.85b)",      lb["Qwen2.5-7B-Instruct"]["llama.cpp Q4_K_M"]["tg128_tok_s"], u7["llama.cpp Q4_K_M GGUF"]["ppl_100k"], u7["llama.cpp Q4_K_M GGUF"]["ci95"], "#5C6BC0", "s", (6, 12)),
        ("llama.cpp Q4_0\n(4.50b)",         lb["Qwen2.5-7B-Instruct"]["llama.cpp Q4_0"]["tg128_tok_s"],   u7["llama.cpp Q4_0 GGUF"]["ppl_100k"],   u7["llama.cpp Q4_0 GGUF"]["ci95"],   "#7E57C2", "s", (-48, 22)),
        ("HIP-Graph H-W4A16-ASYM\n(4.25b)", u7["HIP-Graph H-W4A16-ASYM g=128 (4.25b)"]["speed"]["tg128_depth0_tok_s"], u7["HIP-Graph H-W4A16-ASYM g=128 (4.25b)"]["ppl_100k"], u7["HIP-Graph H-W4A16-ASYM g=128 (4.25b)"]["ci95"], "#E67E22", "^", (-44, 24)),
        ("HIP-Graph H-W4A16-SYM\n(4.125b)", u7["HIP-Graph H-W4A16-SYM g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], u7["HIP-Graph H-W4A16-SYM g=128 (4.125b)"]["ppl_100k"], u7["HIP-Graph H-W4A16-SYM g=128 (4.125b)"]["ci95"], "#D32F2F", "v", (-76, -26)),
        ("HIP-Graph H-NF4+LS\n(4.125b, 1D)",u7["HIP-Graph H-NF4+LS g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], u7["HIP-Graph H-NF4+LS g=128 (4.125b)"]["ppl_100k"], u7["HIP-Graph H-NF4+LS g=128 (4.125b)"]["ci95"], "#8D6E63", "o", (-86, 22)),
        ("HIP-Graph Q4_0\n(4.50b)",         u7["HIP-Graph Q4_0 (4.500b, w8)"]["speed"]["tg128_depth0_tok_s"], u7["HIP-Graph Q4_0 (4.500b, w8)"]["ppl_100k"], u7["HIP-Graph Q4_0 (4.500b, w8)"]["ci95"], "#AB47BC", "s", (10, 18)),
        ("SF-2D-64 g=128\n(4.125b, Ours)",  u7["HIP-Graph SF-2D-64 g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], u7["HIP-Graph SF-2D-64 g=128 (4.125b)"]["ppl_100k"], u7["HIP-Graph SF-2D-64 g=128 (4.125b)"]["ci95"], "#00897B", "*", (10, -32)),
        ("SF-2D-64 g=32\n(4.50b, Ours)",    u7["HIP-Graph SF-2D-64 g=32 (4.500b)"]["speed"]["tg128_depth0_tok_s"], u7["HIP-Graph SF-2D-64 g=32 (4.500b)"]["ppl_100k"], u7["HIP-Graph SF-2D-64 g=32 (4.500b)"]["ci95"], "#00ACC1", "D", (-14, -40)),
        ("SF-2D-64-M\n(4.46b, Ours)",       u7["HIP-Graph SF-2D-64-M (4.46b, w8)"]["speed"]["tg128_depth0_tok_s"], u7["HIP-Graph SF-2D-64-M (4.46b, w8)"]["ppl_100k"], u7["HIP-Graph SF-2D-64-M (4.46b, w8)"]["ci95"], "#2E7D32", "P", (-82, -32)),
    ]
    ax1.axhline(d7, color="#37474F", linestyle=":", linewidth=1.3, label=f"Dense FP16 PPL = {d7:.3f}")
    for lbl, x, y, ci, col, mk, off in pts7:
        yerr = [[max(0.0, y - d7 * ci[0])], [max(0.0, d7 * ci[1] - y)]]
        ax1.errorbar(x, y, yerr=yerr, fmt=mk, color=col, markersize=12.5 if mk == "*" else 7.8,
                     ecolor=col, elinewidth=1.2, capsize=3, zorder=5)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=7.8,
                     fontweight="bold" if "Ours" in lbl else "normal", color=col,
                     arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8))
    fx, fy = compute_pareto_frontier([(p[1], p[2]) for p in pts7])
    ax1.plot(fx, fy, color="#00897B", linestyle="--", alpha=0.6, linewidth=1.5, label="Exact Pareto Frontier (computed)")
    ax1.set_title("Qwen2.5-7B-Instruct: Single-Artifact Speed vs. Non-Overlap PPL")
    ax1.set_xlabel("Depth-0 Decode Throughput (tok/s, tg128 on Radeon VII) →")
    ax1.set_ylabel("← 102,300 Unique-Token Perplexity (lower is better)")
    ax1.set_xlim(82, 134)
    ax1.set_ylim(10.05, 10.86)
    ax1.legend(loc="upper left", fontsize=8.2)

    # --- Panel B: Qwen2.5-1.5B ---
    d15 = u15["Dense FP16 (HF)"]["ppl_100k"]
    pts15 = [
        ("llama.cpp Q4_K_M\n(~4.85b)",      lb["Qwen2.5-1.5B"]["llama.cpp Q4_K_M"]["tg128_tok_s"], u15["llama.cpp Q4_K_M GGUF"]["ppl_100k"], u15["llama.cpp Q4_K_M GGUF"]["ci95"], "#5C6BC0", "s", (6, 10)),
        ("llama.cpp Q4_0\n(4.50b)",         lb["Qwen2.5-1.5B"]["llama.cpp Q4_0"]["tg128_tok_s"],   u15["llama.cpp Q4_0 GGUF"]["ppl_100k"],   u15["llama.cpp Q4_0 GGUF"]["ci95"],   "#7E57C2", "s", (-16, 20)),
        ("HIP-Graph H-W4A16-ASYM\n(4.25b)", u15["HIP-Graph H-W4A16-ASYM g=128 (4.25b)"]["speed"]["tg128_depth0_tok_s"], u15["HIP-Graph H-W4A16-ASYM g=128 (4.25b)"]["ppl_100k"], u15["HIP-Graph H-W4A16-ASYM g=128 (4.25b)"]["ci95"], "#E67E22", "^", (-72, 24)),
        ("HIP-Graph H-W4A16-SYM\n(4.125b)", u15["HIP-Graph H-W4A16-SYM g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], u15["HIP-Graph H-W4A16-SYM g=128 (4.125b)"]["ppl_100k"], u15["HIP-Graph H-W4A16-SYM g=128 (4.125b)"]["ci95"], "#D32F2F", "v", (-76, -24)),
        ("HIP-Graph H-NF4+LS\n(4.125b, 1D)",u15["HIP-Graph H-NF4+LS g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], u15["HIP-Graph H-NF4+LS g=128 (4.125b)"]["ppl_100k"], u15["HIP-Graph H-NF4+LS g=128 (4.125b)"]["ci95"], "#8D6E63", "o", (10, 20)),
        ("HIP-Graph Q4_0\n(4.50b)",         u15["HIP-Graph Q4_0 (4.500b, w8)"]["speed"]["tg128_depth0_tok_s"], u15["HIP-Graph Q4_0 (4.500b, w8)"]["ppl_100k"], u15["HIP-Graph Q4_0 (4.500b, w8)"]["ci95"], "#AB47BC", "s", (6, 18)),
        ("SF-2D-64 g=128\n(4.125b, Ours)",  u15["HIP-Graph SF-2D-64 g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], u15["HIP-Graph SF-2D-64 g=128 (4.125b)"]["ppl_100k"], u15["HIP-Graph SF-2D-64 g=128 (4.125b)"]["ci95"], "#00897B", "*", (6, -38)),
        ("SF-2D-64 g=32\n(4.50b, Ours)",    u15["HIP-Graph SF-2D-64 g=32 (4.500b)"]["speed"]["tg128_depth0_tok_s"], u15["HIP-Graph SF-2D-64 g=32 (4.500b)"]["ppl_100k"], u15["HIP-Graph SF-2D-64 g=32 (4.500b)"]["ci95"], "#00ACC1", "D", (-82, -10)),
        ("SF-2D-64-M\n(4.46b, Ours)",       u15["HIP-Graph SF-2D-64-M (4.46b, w8)"]["speed"]["tg128_depth0_tok_s"], u15["HIP-Graph SF-2D-64-M (4.46b, w8)"]["ppl_100k"], u15["HIP-Graph SF-2D-64-M (4.46b, w8)"]["ci95"], "#2E7D32", "P", (-72, -34)),
    ]
    ax2.axhline(d15, color="#37474F", linestyle=":", linewidth=1.3, label=f"Dense FP16 PPL = {d15:.3f}")
    for lbl, x, y, ci, col, mk, off in pts15:
        yerr = [[max(0.0, y - d15 * ci[0])], [max(0.0, d15 * ci[1] - y)]]
        ax2.errorbar(x, y, yerr=yerr, fmt=mk, color=col, markersize=12.5 if mk == "*" else 7.8,
                     ecolor=col, elinewidth=1.2, capsize=3, zorder=5)
        ax2.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=7.8,
                     fontweight="bold" if "Ours" in lbl else "normal", color=col,
                     arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8))
    fx2, fy2 = compute_pareto_frontier([(p[1], p[2]) for p in pts15])
    ax2.plot(fx2, fy2, color="#00897B", linestyle="--", alpha=0.6, linewidth=1.5, label="Exact Pareto Frontier (computed)")
    ax2.set_title("Qwen2.5-1.5B: Single-Artifact Speed vs. Non-Overlap PPL")
    ax2.set_xlabel("Depth-0 Decode Throughput (tok/s, tg128 on Radeon VII) →")
    ax2.set_ylabel("← 102,300 Unique-Token Perplexity (lower is better)")
    ax2.set_xlim(220, 365)
    ax2.set_ylim(11.25, 13.05)
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Single-Artifact Speed–Quality Trade-off on AMD Radeon VII (Including Same-Runtime Q4_0 & 1D H-NF4+LS)",
                 fontsize=12.6, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig("figures/fig10_sfvq_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig11_speed_and_bw():
    rm  = json.load(open("experiments/sc_snn/results/real_weight_microbench.json"))
    u7  = json.load(open("experiments/sc_snn/results/unified_qwen7b.json"))
    lb  = json.load(open("experiments/sc_snn/results/llama_bench_15b_7b.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    # Left: Real packed-weight single-layer N=1 effective bandwidth (100% from real_weight_microbench.json!)
    layer_keys = [
        ("1.5B gate\n8960×1536",  "1.5B L12 gate (8960x1536)"),
        ("1.5B down\n1536×8960",  "1.5B L12 down (1536x8960)"),
        ("7B q_proj\n3584×3584",  "7B L14 q_proj (3584x3584)"),
        ("7B gate\n18944×3584",   "7B L14 gate (18944x3584)"),
        ("7B down\n3584×18944",   "7B L14 down (3584x18944)"),
    ]
    x = np.arange(len(layer_keys))
    w = 0.18
    for idx, (lbl, mkey, col) in enumerate([
        ("H-W4A16-ASYM (4.25b)",   "H-W4A16-ASYM (4.250b, real wts)",    "#E67E22"),
        ("H-NF4+LS (4.125b, 1D)",  "H-NF4+LS (4.125b, real wts)",        "#8D6E63"),
        ("SF-2D-64 g=128 (4.125b)","SF-2D-64 g=128 (4.125b, real wts)",  "#00897B"),
        ("SF-2D-64 g=32 (4.50b)",  "SF-2D-64 g=32 (4.500b, real wts)",   "#00ACC1"),
    ]):
        vals = [rm["layers"][lk][mkey]["gbs"] for _, lk in layer_keys]
        off = (idx - 1.5) * w
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col)
        if "SF-2D-64 g=32" in lbl:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width()/2, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#006064")
    ax1.set_xticks(x); ax1.set_xticklabels([n for n, _ in layer_keys], fontsize=8.4)
    ax1.set_ylabel("Effective Weight Bandwidth (GB/s, real packed weights)")
    ax1.set_title("Single-Layer N=1 Bandwidth on Real Packed Qwen2.5 Weights")
    ax1.set_ylim(0, 740)
    ax1.legend(loc="upper left", fontsize=8.2, ncol=2)

    # Right: Full-Model Single-Artifact E2E tg128 (honestly showing HIP-Graph Q4_0 alongside SF-2D-64 & llama.cpp!)
    l7 = lb["Qwen2.5-7B-Instruct"]
    rows = [
        ("llama.cpp Q8_0",           l7["llama.cpp Q8_0"]["tg128_tok_s"], "#90A4AE"),
        ("llama.cpp Q4_K_M",         l7["llama.cpp Q4_K_M"]["tg128_tok_s"], "#5C6BC0"),
        ("llama.cpp Q4_0",           l7["llama.cpp Q4_0"]["tg128_tok_s"], "#7E57C2"),
        ("HIP-Graph H-W4A16-ASYM",   u7["HIP-Graph H-W4A16-ASYM g=128 (4.25b)"]["speed"]["tg128_depth0_tok_s"], "#E67E22"),
        ("HIP-Graph SF-2D-64-M",     u7["HIP-Graph SF-2D-64-M (4.46b, w8)"]["speed"]["tg128_depth0_tok_s"], "#2E7D32"),
        ("HIP-Graph SF-2D-64 g=32",  u7["HIP-Graph SF-2D-64 g=32 (4.500b)"]["speed"]["tg128_depth0_tok_s"], "#00ACC1"),
        ("HIP-Graph H-NF4+LS g=128", u7["HIP-Graph H-NF4+LS g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], "#8D6E63"),
        ("HIP-Graph SF-2D-64 g=128", u7["HIP-Graph SF-2D-64 g=128 (4.125b)"]["speed"]["tg128_depth0_tok_s"], "#00897B"),
        ("HIP-Graph Q4_0 (same rt)", u7["HIP-Graph Q4_0 (4.500b, w8)"]["speed"]["tg128_depth0_tok_s"], "#AB47BC"),
    ]
    y_pos = np.arange(len(rows))
    bars2 = ax2.barh(y_pos, [r[1] for r in rows], color=[r[2] for r in rows], height=0.64)
    ax2.set_yticks(y_pos); ax2.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax2.set_xlabel("Depth-0 Decode Throughput (tok/s, tg128 on Radeon VII)")
    ax2.set_title("Qwen2.5-7B-Instruct E2E Speed: Separating Runtime vs Quantizer")
    ax2.set_xlim(0, 148)
    for bar, (_, v, _) in zip(bars2, rows):
        ax2.text(v + 1.5, bar.get_y() + bar.get_height()/2, f"{v:.1f} tok/s", va="center", fontsize=8.4)

    fig.tight_layout()
    fig.savefig("figures/fig11_sfvq_speed_and_bw.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig12_quality_bars():
    u7 = json.load(open("experiments/sc_snn/results/unified_qwen7b.json"))
    g7 = json.load(open("experiments/sc_snn/results/unified_qwen7b_gen.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    items = [
        ("H-W4A16-SYM\n(4.125b)",      "HIP-Graph H-W4A16-SYM g=128 (4.125b)", "#D32F2F"),
        ("H-W4A16-ASYM\n(4.250b)",     "HIP-Graph H-W4A16-ASYM g=128 (4.25b)", "#E67E22"),
        ("H-NF4+LS\n(4.125b, 1D)",     "HIP-Graph H-NF4+LS g=128 (4.125b)",    "#8D6E63"),
        ("HIP-Graph Q4_0\n(4.500b)",   "HIP-Graph Q4_0 (4.500b, w8)",          "#AB47BC"),
        ("SF-2D g=128\n(4.125b, Ours)","HIP-Graph SF-2D-64 g=128 (4.125b)",    "#00897B"),
        ("SF-2D g=32\n(4.500b, Ours)", "HIP-Graph SF-2D-64 g=32 (4.500b)",     "#00ACC1"),
        ("SF-2D-M\n(4.46b, Ours)",     "HIP-Graph SF-2D-64-M (4.46b, w8)",     "#2E7D32"),
        ("llama.cpp Q4_K_M\n(~4.85b)", "llama.cpp Q4_K_M GGUF",                "#5C6BC0"),
    ]
    xs = np.arange(len(items))
    taxes = [(u7[k]["ratio_vs_dense"] - 1.0) * 100.0 for _, k, _ in items]
    lo_e  = [max(0.0, (u7[k]["ratio_vs_dense"] - u7[k]["ci95"][0]) * 100.0) for _, k, _ in items]
    hi_e  = [max(0.0, (u7[k]["ci95"][1] - u7[k]["ratio_vs_dense"]) * 100.0) for _, k, _ in items]
    bars = ax1.bar(xs, taxes, yerr=[lo_e, hi_e], capsize=3.5, color=[c for _, _, c in items], width=0.58, edgecolor="#222", linewidth=0.5)
    ax1.set_xticks(xs); ax1.set_xticklabels([n for n, _, _ in items], fontsize=7.8, rotation=16, ha="right")
    ax1.set_ylabel("← 102,300 Unique-Token PPL Increase vs FP16 (%)")
    ax1.set_title("Qwen2.5-7B-Instruct: Non-Overlap PPL Tax (95% Paired CI)")
    ax1.set_ylim(0, 8.2)
    for b, t, he in zip(bars, taxes, hi_e):
        ax1.text(b.get_x() + b.get_width()/2, t + he + 0.14, f"+{t:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    benches = ["MMLU-Pro\n(420, 14 subjects)", "HumanEval\n(164, live HIP-Graph)", "GSM8K\n(150, numeric Decimal)"]
    series = [
        ("W8A16 Ref (8.125b)",       "HIP-Graph W8A16 (8.125b, w8)",          "#455A64"),
        ("H-W4A16-ASYM (4.25b)",     "HIP-Graph H-W4A16-ASYM g=128 (4.25b)",  "#E67E22"),
        ("HIP-Graph Q4_0 (4.50b)",   "HIP-Graph Q4_0 (4.500b, w8)",           "#AB47BC"),
        ("H-NF4+LS (4.125b, 1D)",    "HIP-Graph H-NF4+LS g=128 (4.125b)",     "#8D6E63"),
        ("SF-2D g=128 (4.125b, Ours)","HIP-Graph SF-2D-64 g=128 (4.125b)",    "#00897B"),
        ("SF-2D g=32 (4.50b, Ours)", "HIP-Graph SF-2D-64 g=32 (4.500b)",      "#00ACC1"),
    ]
    bx = np.arange(len(benches))
    bw = 0.13
    for idx, (lbl, k, col) in enumerate(series):
        ys = [u7[k]["mmlu_pro_420"], g7[k]["humaneval_164_pass1"], g7[k]["gsm8k_150_acc"]]
        off = (idx - (len(series) - 1) / 2) * bw
        bs = ax2.bar(bx + off, ys, bw, label=lbl, color=col)
        if "Ours" in lbl:
            y_bump = 0.9 if "g=128" in lbl else 3.6
            for b, v in zip(bs, ys):
                ax2.text(b.get_x() + b.get_width()/2, v + y_bump, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)
    ax2.set_xticks(bx); ax2.set_xticklabels(benches)
    ax2.set_ylabel("Accuracy / Pass@1 (%) →")
    ax2.set_title("Qwen2.5-7B-Instruct: Single-Artifact Downstream Benchmarks")
    ax2.set_ylim(0, 104)
    ax2.legend(loc="upper left", fontsize=7.7, ncol=2)

    fig.tight_layout()
    fig.savefig("figures/fig12_sfvq_quality_bars.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig13_sobol_postmortem():
    d = json.load(open("experiments/sc_snn/results/gpu_same_code_control.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    cats = ["Sobol SC\nK=32", "SameCode Int\nK=32", "Sobol SC\nK=64", "SameCode Int\nK=64", "HIP-W8A8\n(INT8)"]
    s = d["part1_layers"]["Qwen2.5-1.5B L12 gate_proj (real, 8960x1536)"]
    lats = [s["HIP-Sobol K=32"]["us"], s["HIP-SameCode-Int K=32"]["us"],
            s["HIP-Sobol K=64"]["us"], s["HIP-SameCode-Int K=64"]["us"], s["HIP-W8A8 (1B int8)"]["us"]]
    snrs = [s["HIP-Sobol K=32"]["snr"], s["HIP-SameCode-Int K=32"]["snr"],
            s["HIP-Sobol K=64"]["snr"], s["HIP-SameCode-Int K=64"]["snr"], s["HIP-W8A8 (1B int8)"]["snr"]]
    cols = ["#E53935", "#1E88E5", "#C62828", "#1565C0", "#2E7D32"]
    x = np.arange(len(cats))
    bs = ax1.bar(x, lats, color=cols, width=0.58)
    for b, l, sn in zip(bs, lats, snrs):
        ax1.text(b.get_x() + b.get_width()/2, l + 2, f"{l:.1f}µs\nSNR {sn:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylabel("← Kernel Latency (µs, lower is faster)")
    ax1.set_title("GPU Same-Code Integer Control (L12 gate_proj, 1 Byte/Wt)")
    ax1.set_ylim(0, 118)

    p = d["part3_ppl_65k"]
    dense = p["Dense FP16"]["ppl"]
    pkeys = ["HIP-Sobol K=32", "HIP-SameCode-Int K=32", "HIP-Sobol K=64", "HIP-SameCode-Int K=64", "HIP-W8A8 (1B int8)"]
    ptax = [(p[k]["ppl"] / dense - 1.0) * 100.0 for k in pkeys]
    bs2 = ax2.bar(x, ptax, color=cols, width=0.58)
    for b, t in zip(bs2, ptax):
        ax2.text(b.get_x() + b.get_width()/2, t + 0.25, f"+{t:.2f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(x); ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("← 65,472-Token PPL Increase vs FP16 (%)")
    ax2.set_title("Same 1-Byte Codes: Integer Multiply Beats Sobol by 5–6×")
    ax2.set_ylim(0, 11.5)

    fig.suptitle("Honest Scientific Control: Why We Retired HS-Sobol-SC on GPU and Pivoted to SF-2D-64",
                 fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig("figures/fig13_sobol_postmortem.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig10_pareto()
    fig11_speed_and_bw()
    fig12_quality_bars()
    fig13_sobol_postmortem()
    print("Generated all 4 audit-clean figures (fig10..fig13)!")
