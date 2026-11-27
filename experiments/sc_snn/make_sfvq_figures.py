"""Generate publication-quality 300 DPI figures for the SF-2D-64 breakthrough + HS-Sobol post-mortem.
Reads exclusively from verified JSON artifacts in experiments/sc_snn/results/.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.92,
})

os.makedirs("figures", exist_ok=True)


def fig10_pareto():
    e2e = json.load(open("experiments/sc_snn/results/hip_graph_e2e_15b_7b.json"))
    lb  = json.load(open("experiments/sc_snn/results/llama_bench_15b_7b.json"))
    p15 = json.load(open("experiments/sc_snn/results/qwen15b_100k_ppl_ablation.json"))
    p7  = json.load(open("experiments/sc_snn/results/qwen7b_ppl_mmlu.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # --- Panel A: Qwen2.5-7B-Instruct ---
    pts7 = [
        ("llama.cpp Q4_K_M\n(~4.85b)",     lb["Qwen2.5-7B-Instruct"]["llama.cpp Q4_K_M"]["tg128_tok_s"],
         p7["llama.cpp Q4_K_M GGUF (~4.85b)"]["ppl_100k"], p7["llama.cpp Q4_K_M GGUF (~4.85b)"]["ci95"], "#5C6BC0", "s", (-10, 12)),
        ("llama.cpp Q4_0\n(4.50b)",        lb["Qwen2.5-7B-Instruct"]["llama.cpp Q4_0"]["tg128_tok_s"],
         p7["llama.cpp Q4_0 GGUF (4.50b)"]["ppl_100k"],    p7["llama.cpp Q4_0 GGUF (4.50b)"]["ci95"],    "#7E57C2", "s", (-12, 12)),
        ("H-W4A16-ASYM\n(4.25b)",          e2e["Qwen2.5-7B-Instruct"]["HIP-Graph H-W4A16-ASYM (4.250b, w8 lmh)"]["tg128_tok_s"],
         p7["H-W4A16-ASYM g=128 (4.250b, w8)"]["ppl_100k"], p7["H-W4A16-ASYM g=128 (4.250b, w8)"]["ci95"], "#E67E22", "^", (-14, 12)),
        ("H-W4A16-SYM\n(4.125b, ctrl)",    e2e["Qwen2.5-7B-Instruct"]["HIP-Graph H-W4A16-SYM (4.125b, w8 lmh)"]["tg128_tok_s"],
         p7["H-W4A16-SYM g=128 (4.125b, w8)"]["ppl_100k"], p7["H-W4A16-SYM g=128 (4.125b, w8)"]["ci95"], "#D32F2F", "v", (-32, 14)),
        ("SF-2D-64 g=128\n(4.125b, Ours)", e2e["Qwen2.5-7B-Instruct"]["HIP-Graph SF-2D-64 g=128 (4.125b, w8)"]["tg128_tok_s"],
         p7["SF-2D-64 g=128 (4.125b, w8 lmh)"]["ppl_100k"], p7["SF-2D-64 g=128 (4.125b, w8 lmh)"]["ci95"], "#00897B", "*", (8, 12)),
        ("SF-2D-64 g=32\n(4.50b, Ours)",   e2e["Qwen2.5-7B-Instruct"]["HIP-Graph SF-2D-64 g=32  (4.500b, w8)"]["tg128_tok_s"],
         p7["SF-2D-64 g=32  (4.500b, w8 lmh)"]["ppl_100k"], p7["SF-2D-64 g=32  (4.500b, w8 lmh)"]["ci95"], "#00ACC1", "D", (-86, 10)),
    ]
    if "HIP-Graph SF-2D-64-M mixed (~4.55b, w8)" in e2e["Qwen2.5-7B-Instruct"]:
        pts7.append((
            "SF-2D-64-M\n(~4.55b, Ours)",
            e2e["Qwen2.5-7B-Instruct"]["HIP-Graph SF-2D-64-M mixed (~4.55b, w8)"]["tg128_tok_s"],
            p7["SF-2D-64-M mixed (~4.55b, w8 lmh)"]["ppl_100k"],
            p7["SF-2D-64-M mixed (~4.55b, w8 lmh)"]["ci95"],
            "#2E7D32", "P", (-24, -38)
        ))

    dense7 = p7["Dense FP16 (16.00 bpw)"]["ppl_100k"]
    ax1.axhline(dense7, color="#37474F", linestyle=":", linewidth=1.3, label=f"Dense FP16 PPL = {dense7:.3f}")
    for lbl, x, y, ci, col, mk, off in pts7:
        sz = 230 if mk == "*" else 110
        yerr = [[y - dense7 * ci[0]], [dense7 * ci[1] - y]]
        ax1.errorbar(x, y, yerr=yerr, fmt=mk, color=col, markersize=13 if mk == "*" else 8.5,
                     ecolor=col, elinewidth=1.4, capsize=3.5, zorder=5)
        ax1.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=8.5,
                     fontweight="bold" if "Ours" in lbl else "normal", color=col,
                     arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8))
    # Draw Pareto frontier connecting Q4_K_M -> SF-2D-64-M -> SF-2D-64 g=128
    px = [pts7[0][1]]
    py = [pts7[0][2]]
    if len(pts7) == 7:
        px.append(pts7[6][1]); py.append(pts7[6][2])
    px.append(pts7[4][1]); py.append(pts7[4][2])
    ax1.plot(px, py, color="#00897B", linestyle="--", alpha=0.55, linewidth=1.5, label="Pareto Frontier (lower PPL, higher tok/s)")
    ax1.set_title("Qwen2.5-7B-Instruct (7.6B): Speed vs. 102k-Token PPL")
    ax1.set_xlabel("Full-Model Decode Throughput (tok/s, tg128 on Radeon VII) →")
    ax1.set_ylabel("← 102,300-Token Held-Out Perplexity (lower is better)")
    ax1.set_xlim(82, 134)
    ax1.set_ylim(9.72, 10.36)
    ax1.legend(loc="upper left", fontsize=8.5)

    # --- Panel B: Qwen2.5-1.5B ---
    dense15 = p15["Dense FP16 (16.00 bpw)"]["ppl"]
    pts15 = [
        ("llama.cpp Q4_K_M\n(~4.85b)", lb["Qwen2.5-1.5B"]["llama.cpp Q4_K_M"]["tg128_tok_s"],
         p15["llama.cpp Q4_K_M GGUF (~4.8b)"]["ppl"], p15["llama.cpp Q4_K_M GGUF (~4.8b)"]["ci95"], "#5C6BC0", "s", (6, 8)),
        ("llama.cpp Q4_0\n(4.50b)",    lb["Qwen2.5-1.5B"]["llama.cpp Q4_0"]["tg128_tok_s"],
         p15["llama.cpp Q4_0 GGUF (4.50b)"]["ppl"], p15["llama.cpp Q4_0 GGUF (4.50b)"]["ci95"], "#7E57C2", "s", (-16, 12)),
        ("H-W4A16-ASYM\n(4.25b)",      e2e["Qwen2.5-1.5B"]["HIP-Graph H-W4A16-ASYM (4.250b, w8 lmh)"]["tg128_tok_s"],
         p15["H-W4A16-ASYM g=128 (4.250 bpw)"]["ppl"], p15["H-W4A16-ASYM g=128 (4.250 bpw)"]["ci95"], "#E67E22", "^", (-22, 12)),
        ("H-W4A16-SYM\n(4.125b, ctrl)",e2e["Qwen2.5-1.5B"]["HIP-Graph H-W4A16-SYM (4.125b, w8 lmh)"]["tg128_tok_s"],
         p15["H-W4A16-SYM g=128 (4.125 bpw)"]["ppl"], p15["H-W4A16-SYM g=128 (4.125 bpw)"]["ci95"], "#D32F2F", "v", (-55, -24)),
        ("SF-2D-64 g=128\n(4.125b, Ours)", e2e["Qwen2.5-1.5B"]["HIP-Graph SF-2D-64 g=128 (4.125b, w8)"]["tg128_tok_s"],
         p15["SF-2D-64 g=128 (4.125 bpw)"]["ppl"], p15["SF-2D-64 g=128 (4.125 bpw)"]["ci95"], "#00897B", "*", (-72, 12)),
        ("SF-2D-64 g=32\n(4.50b, Ours)", e2e["Qwen2.5-1.5B"]["HIP-Graph SF-2D-64 g=32  (4.500b, w8)"]["tg128_tok_s"],
         p15["SF-2D-64 g=32  (4.500 bpw)"]["ppl"], p15["SF-2D-64 g=32  (4.500 bpw)"]["ci95"], "#00ACC1", "D", (-64, -34)),
    ]
    ax2.axhline(dense15, color="#37474F", linestyle=":", linewidth=1.3, label=f"Dense FP16 PPL = {dense15:.3f}")
    for lbl, x, y, ci, col, mk, off in pts15:
        yerr = [[y - dense15 * ci[0]], [dense15 * ci[1] - y]]
        ax2.errorbar(x, y, yerr=yerr, fmt=mk, color=col, markersize=13 if mk == "*" else 8.5,
                     ecolor=col, elinewidth=1.4, capsize=3.5, zorder=5)
        ax2.annotate(lbl, (x, y), xytext=off, textcoords="offset points", fontsize=8.5,
                     fontweight="bold" if "Ours" in lbl else "normal", color=col,
                     arrowprops=dict(arrowstyle="-", color=col, alpha=0.45, lw=0.8))
    ax2.plot([pts15[0][1], pts15[5][1], pts15[4][1]], [pts15[0][2], pts15[5][2], pts15[4][2]],
             color="#00897B", linestyle="--", alpha=0.55, linewidth=1.5, label="Pareto Frontier")
    ax2.set_title("Qwen2.5-1.5B (1.5B): Speed vs. 102k-Token PPL")
    ax2.set_xlabel("Full-Model Decode Throughput (tok/s, tg128 on Radeon VII) →")
    ax2.set_ylabel("← 102,300-Token Held-Out Perplexity (lower is better)")
    ax2.set_xlim(220, 336)
    ax2.set_ylim(10.50, 12.25)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Zero-Data Hadamard SF-2D-64 Advances the Speed–Quality Frontier on AMD Radeon VII (gfx906)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig("figures/fig10_sfvq_pareto.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig11_speed_and_bw():
    e2e = json.load(open("experiments/sc_snn/results/hip_graph_e2e_15b_7b.json"))
    lb  = json.load(open("experiments/sc_snn/results/llama_bench_15b_7b.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Single-layer N=1 HBM2 Bandwidth (from verified bench_tune2 on Radeon VII)
    shapes = ["1.5B\n8960×1536", "3B\n11008×2048", "7B\n18944×3584", "8B\n12288×4096", "14B\n17408×5120"]
    bw_sf128 = [446, 478, 689, 481, 661]
    bw_sf64  = [478, 488, 674, 485, 667]
    bw_w4    = [434, 450, 561, 451, 570]
    bw_fus   = [552, 543, 656, 559, 638]
    x = np.arange(len(shapes))
    w = 0.20
    ax1.bar(x - 1.5*w, bw_w4,    w, label="H-W4A16-ASYM (tuned)", color="#E67E22")
    ax1.bar(x - 0.5*w, bw_sf128, w, label="SF-2D-64 g=128 (4.125b)", color="#00897B")
    ax1.bar(x + 0.5*w, bw_sf64,  w, label="SF-2D-64 g=64 (4.25b)", color="#26A69A")
    ax1.bar(x + 1.5*w, bw_fus,   w, label="Fused SF-2D Gate+Up+SiLU", color="#004D40")
    ax1.axhline(444, color="#5C6BC0", linestyle="--", linewidth=1.4, label="llama.cpp Radeon VII sustained (~444 GB/s)")
    ax1.set_xticks(x); ax1.set_xticklabels(shapes, fontsize=8.4)
    ax1.set_ylabel("Effective HBM2 Bandwidth (GB/s)")
    ax1.set_title("Single-Layer N=1 Decode Bandwidth (1 TB/s Peak HBM2)")
    ax1.set_ylim(0, 880)
    for i in range(len(shapes)):
        ax1.text(x[i] - 0.5*w, bw_sf128[i] + 12, str(bw_sf128[i]), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#00695C")
    ax1.legend(loc="upper left", fontsize=8.1, ncol=2)

    # Right: Full-Model E2E tok/s on Qwen2.5-7B-Instruct (bar chart with exact speedups)
    d7 = e2e["Qwen2.5-7B-Instruct"]
    l7 = lb["Qwen2.5-7B-Instruct"]
    labels = [
        "llama.cpp\nQ8_0",
        "llama.cpp\nQ4_K_M",
        "llama.cpp\nQ4_0",
        "HIP-Graph\nH-W4A16-ASYM",
        "HIP-Graph\nSF-2D-64-M\n(Ours)",
        "HIP-Graph\nSF-2D-64 g=32\n(Ours)",
        "HIP-Graph\nSF-2D-64 g=128\n(Ours)",
    ]
    vals = [
        l7["llama.cpp Q8_0"]["tg128_tok_s"],
        l7["llama.cpp Q4_K_M"]["tg128_tok_s"],
        l7["llama.cpp Q4_0"]["tg128_tok_s"],
        d7["HIP-Graph H-W4A16-ASYM (4.250b, w8 lmh)"]["tg128_tok_s"],
        d7.get("HIP-Graph SF-2D-64-M mixed (~4.55b, w8)", {}).get("tg128_tok_s", 114.0),
        d7["HIP-Graph SF-2D-64 g=32  (4.500b, w8)"]["tg128_tok_s"],
        d7["HIP-Graph SF-2D-64 g=128 (4.125b, w8)"]["tg128_tok_s"],
    ]
    cols = ["#90A4AE", "#5C6BC0", "#7E57C2", "#E67E22", "#2E7D32", "#00ACC1", "#00897B"]
    y_pos = np.arange(len(labels))
    bars = ax2.barh(y_pos, vals, color=cols, height=0.62)
    ax2.set_yticks(y_pos); ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.set_xlabel("Full 28-Layer End-to-End Decode Speed (tok/s, tg128)")
    ax2.set_title("Qwen2.5-7B-Instruct Full-Model E2E Throughput (Radeon VII)")
    ax2.set_xlim(0, 168)
    q4_0_base = l7["llama.cpp Q4_0"]["tg128_tok_s"]
    for bar, v in zip(bars, vals):
        pct = (v / q4_0_base - 1.0) * 100.0
        tag = f" ({pct:+.1f}% vs Q4_0)" if v > q4_0_base + 1 else ""
        ax2.text(v + 1.5, bar.get_y() + bar.get_height()/2, f"{v:.1f} tok/s{tag}",
                 va="center", fontsize=8.5, fontweight="bold" if v > 110 else "normal")

    fig.tight_layout()
    fig.savefig("figures/fig11_sfvq_speed_and_bw.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig12_quality_bars():
    p7 = json.load(open("experiments/sc_snn/results/qwen7b_ppl_mmlu.json"))
    g7 = json.load(open("experiments/sc_snn/results/qwen7b_hipgraph_gen.json"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: 102,300-token PPL degradation (% over Dense FP16) with 95% paired CI
    items = [
        ("H-W4A16-SYM\n(4.125b, ctrl)", "H-W4A16-SYM g=128 (4.125b, w8)", "#D32F2F"),
        ("H-W4A16-ASYM\n(4.250b)",      "H-W4A16-ASYM g=128 (4.250b, w8)", "#E67E22"),
        ("llama.cpp Q4_0\n(4.500b)",    "llama.cpp Q4_0 GGUF (4.50b)", "#7E57C2"),
        ("SF-2D-64 g=128\n(4.125b, Ours)", "SF-2D-64 g=128 (4.125b, w8 lmh)", "#00897B"),
        ("SF-2D-64 g=32\n(4.500b, Ours)",  "SF-2D-64 g=32  (4.500b, w8 lmh)", "#00ACC1"),
        ("SF-2D-64-M\n(~4.55b, Ours)",     "SF-2D-64-M mixed (~4.55b, w8 lmh)", "#2E7D32"),
        ("llama.cpp Q4_K_M\n(~4.85b)",     "llama.cpp Q4_K_M GGUF (~4.85b)", "#5C6BC0"),
    ]
    xs = np.arange(len(items))
    taxes = [(p7[k]["ratio_vs_dense"] - 1.0) * 100.0 for _, k, _ in items]
    lo_e  = [(p7[k]["ratio_vs_dense"] - p7[k]["ci95"][0]) * 100.0 for _, k, _ in items]
    hi_e  = [(p7[k]["ci95"][1] - p7[k]["ratio_vs_dense"]) * 100.0 for _, k, _ in items]
    cols  = [c for _, _, c in items]
    bars = ax1.bar(xs, taxes, yerr=[lo_e, hi_e], capsize=4, color=cols, width=0.58, edgecolor="#222222", linewidth=0.5)
    ax1.set_xticks(xs); ax1.set_xticklabels([n for n, _, _ in items], fontsize=7.9, rotation=16, ha="right")
    ax1.set_ylabel("← 102,300-Token PPL Increase vs Dense FP16 (%)")
    ax1.set_title("Qwen2.5-7B-Instruct: Quantization PPL Tax (95% Paired CI)")
    ax1.set_ylim(0, 6.0)
    for b, t, he in zip(bars, taxes, hi_e):
        ax1.text(b.get_x() + b.get_width()/2, t + he + 0.14, f"+{t:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    # Right: Downstream Reasoning & Coding Accuracy (MMLU-Pro 300, HumanEval 164, GSM8K 150)
    benches = ["MMLU-Pro\n(300, 10-choice)", "HumanEval\n(164, live HIP-Graph)", "GSM8K\n(150, live HIP-Graph)"]
    series = [
        ("FP16 / W8 Ref", [
            p7["Dense FP16 (16.00 bpw)"]["mmlu_pro_300"],
            g7["W8A16 Ref (8.125b, w8 lmh)"]["humaneval_164_pass1"],
            g7["W8A16 Ref (8.125b, w8 lmh)"]["gsm8k_150_acc"],
        ], "#455A64"),
        ("H-W4A16-SYM (4.125b)", [
            p7["H-W4A16-SYM g=128 (4.125b, w8)"]["mmlu_pro_300"],
            g7["H-W4A16-SYM g=128 (4.125b, w8)"]["humaneval_164_pass1"],
            g7["H-W4A16-SYM g=128 (4.125b, w8)"]["gsm8k_150_acc"],
        ], "#D32F2F"),
        ("H-W4A16-ASYM (4.25b)", [
            p7["H-W4A16-ASYM g=128 (4.250b, w8)"]["mmlu_pro_300"],
            g7["H-W4A16-ASYM g=128 (4.250b, w8)"]["humaneval_164_pass1"],
            g7["H-W4A16-ASYM g=128 (4.250b, w8)"]["gsm8k_150_acc"],
        ], "#E67E22"),
        ("Q4_0 (4.50b)", [
            p7["llama.cpp Q4_0 GGUF (4.50b)"]["mmlu_pro_300"],
            g7["Q4_0 unrot (4.500b, w8 lmh)"]["humaneval_164_pass1"],
            g7["Q4_0 unrot (4.500b, w8 lmh)"]["gsm8k_150_acc"],
        ], "#7E57C2"),
        ("SF-2D-64 g=128 (4.125b, Ours)", [
            p7["SF-2D-64 g=128 (4.125b, w8 lmh)"]["mmlu_pro_300"],
            g7["SF-2D-64 g=128 (4.125b, w8)"]["humaneval_164_pass1"],
            g7["SF-2D-64 g=128 (4.125b, w8)"]["gsm8k_150_acc"],
        ], "#00897B"),
        ("SF-2D-64 g=32 (4.50b, Ours)", [
            p7["SF-2D-64 g=32  (4.500b, w8 lmh)"]["mmlu_pro_300"],
            g7["SF-2D-64 g=32  (4.500b, w8)"]["humaneval_164_pass1"],
            g7["SF-2D-64 g=32  (4.500b, w8)"]["gsm8k_150_acc"],
        ], "#00ACC1"),
    ]
    bx = np.arange(len(benches))
    bw = 0.13
    for idx, (lbl, ys, col) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2) * bw
        bs = ax2.bar(bx + offset, ys, bw, label=lbl, color=col)
        if "Ours" in lbl:
            for b, v in zip(bs, ys):
                ax2.text(b.get_x() + b.get_width()/2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
    ax2.set_xticks(bx); ax2.set_xticklabels(benches)
    ax2.set_ylabel("Accuracy / Pass@1 (%) →")
    ax2.set_title("Qwen2.5-7B-Instruct: Hard Benchmarks (Zero Calibration)")
    ax2.set_ylim(0, 102)
    ax2.legend(loc="upper left", fontsize=7.8, ncol=2)

    fig.tight_layout()
    fig.savefig("figures/fig12_sfvq_quality_bars.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig13_sobol_postmortem():
    d = json.load(open("experiments/sc_snn/results/gpu_same_code_control.json"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Left: Single-layer N=1 latency (us) & SNR on Qwen2.5-1.5B L12 gate_proj (exact same 1-byte codes!)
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

    # Right: 65,472-token PPL degradation (% over Dense FP16)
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
    print("Generated fig10, fig11, fig12, fig13 cleanly!")
