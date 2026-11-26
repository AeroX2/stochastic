"""Generate all 7 publication-grade figures (300 DPI) for the SC+SNN LLM paper."""

import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIGS = os.path.join(HERE, "figures")
os.makedirs(FIGS, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Colorblind-safe Okabe-Ito palette
C_BLACK  = "#1a1a1a"
C_BLUE   = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN  = "#009E73"
C_RED    = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY    = "#56B4E9"
C_GRAY   = "#777777"


def load_json(rel):
    with open(os.path.join(RES, rel)) as fh:
        return json.load(fh)


def fig1_scaling_and_ablation():
    sl = load_json("scaling_law.json")
    zs = load_json("zeroshot_suite.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: RMSE vs K log-log with empirical exponents
    styles = [
        ("Bipolar Bernoulli (unrot)",    C_RED,    "o", "--"),
        ("H-SignMag Bernoulli (grp128)", C_ORANGE, "s", "-."),
        ("H-SignMag Hammersley (grp128)",C_PURPLE, "^", ":"),
        ("H-SignMag Sobol-2D (grp128)",  C_BLUE,   "D", "-"),
    ]
    for name, color, mk, ls in styles:
        pts = sl["methods"][name]
        ks = [p["K"] for p in pts]
        rmses = [p["rmse"] for p in pts]
        slope = sl["slopes"][name]
        ax1.loglog(ks, rmses, marker=mk, color=color, linestyle=ls, lw=2.0, ms=5.5,
                   label=f"{name} ($\\propto K^{{{slope:.2f}}}$)")

    # Quantization reference lines
    for qn, col in [("W4A4", C_GREEN), ("W5A5", C_SKY), ("W6A6", C_GRAY)]:
        r = sl["quant"][qn]["rmse"]
        ax1.axhline(r, color=col, linestyle="--", lw=1.2, alpha=0.85)
        ax1.text(265, r * 1.04, qn, color=col, fontsize=8, va="bottom", ha="right", fontweight="bold")

    ax1.set_xticks(sl["Ks"])
    ax1.set_xticklabels([str(k) for k in sl["Ks"]])
    ax1.set_xlabel("Bitstream length $K$ (bit-cycles)")
    ax1.set_ylabel("Dot-product RMSE (log scale)")
    ax1.set_title("(a) Breaking the $O(1/\\sqrt{K})$ Wall (Zero FP Outlier Lane)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    # Right: Component ablation ladder on Qwen2.5-0.5B (all MLPs, K=32 / K=64)
    abl = zs["part1"]["ablation"]
    short_labels = [
        "1. Bipolar Bern\n(unrot, K=32)",
        "2. Sign-Mag Bern\n(unrot, K=32)",
        "3. Hadamard +\nBipolar (K=32)",
        "4. Hadamard +\nSign-Mag Bern",
        "5. + Hammersley\n2D (K=32)",
        "6. + Sobol-2D\n(per-row, K=32)",
        "7. + Group-128\n(Sobol K=32)",
        "8. + Sobol K=64\n(Group-128)",
    ]
    ppls = [a["ppl"] for a in abl]
    colors = [C_RED, C_RED, C_RED, C_ORANGE, C_PURPLE, C_SKY, C_BLUE, C_GREEN]
    y_pos = np.arange(len(short_labels))
    bars = ax2.barh(y_pos, ppls, color=colors, edgecolor="black", linewidth=0.5, height=0.65)
    ax2.axvline(zs["part1"]["dense_ppl"], color=C_BLACK, linestyle="--", lw=1.3, label=f"Dense FP32 ({zs['part1']['dense_ppl']:.2f})")
    ax2.set_xscale("log")
    ax2.set_xlim(10, 2.5e8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Qwen2.5-0.5B Zero-Shot PPL (all 24 MLPs, log scale)")
    ax2.set_title("(b) Component Ablation Ladder (6 Orders of Magnitude)")
    for bar, p in zip(bars, ppls):
        txt = f"{p:,.0f}" if p >= 100 else f"{p:.2f}"
        ax2.text(p * 1.25, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8, fontweight="bold")
    ax2.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig1_scaling_law.png"), dpi=300)
    plt.close()


def fig2_multimodel_and_scaling_reversal():
    zs = load_json("zeroshot_suite.json")
    p2 = zs["part2"]
    models = ["GPT-2-124M", "SmolLM2-360M", "Qwen2.5-0.5B", "Qwen2.5-1.5B"]
    methods = [
        ("ALL  H-W4A4 INT4",     "ALL H-W4A4 (INT4)",    C_GRAY),
        ("ALL  H-Sobol-SM K=32", "ALL HS-Sobol K=32",    C_BLUE),
        ("ALL  H-W5A5 INT5",     "ALL H-W5A5 (INT5)",    C_ORANGE),
        ("ALL  H-Sobol-SM K=64", "ALL HS-Sobol K=64",    C_GREEN),
        ("ALL  H-W6A6 INT6",     "ALL H-W6A6 (INT6)",    C_PURPLE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    x = np.arange(len(models))
    w = 0.155
    for idx, (key, label, col) in enumerate(methods):
        vals = []
        for m in models:
            r = [row for row in p2[m]["runs"] if row["label"] == key][0]
            vals.append((r["ratio"] - 1.0) * 100.0)  # % PPL overhead above dense!
        offset = (idx - 2) * w
        bars = ax1.bar(x + offset, vals, width=w, label=label, color=col, edgecolor="black", lw=0.4)
        for b, v in zip(bars, vals):
            if idx in (1, 3):  # label our Sobol bars
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"+{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["GPT-2\n124M", "SmolLM2\n360M", "Qwen2.5\n0.5B", "Qwen2.5\n1.5B"])
    ax1.set_ylabel("Zero-Shot PPL Overhead vs. Dense FP32 (%)")
    ax1.set_title("(a) Full-Network (Attn + MLP) Conversion Across 4 Models")
    ax1.set_ylim(0, 62)
    ax1.legend(loc="upper right", frameon=True, ncol=1)

    # Right: Scaling-law reversal (naive Bipolar Bernoulli vs HS-Sobol-SC)
    # Naive Bernoulli K=64 ratios from qwen_swap/RESULTS.md:
    # SmolLM2-135M (2.19x), SmolLM2-360M (7.45x), Qwen2.5-0.5B (103.9x), Qwen2.5-1.5B (251.4x)
    sizes_b = [0.135, 0.362, 0.494, 1.54]
    naive_k64 = [2.19, 7.45, 103.9, 251.4]
    # HS-Sobol-SC ALL-layer ratios on 0.36B, 0.5B, 1.5B
    sizes_s = [0.362, 0.494, 1.54]
    sobol32 = [
        [r for r in p2["SmolLM2-360M"]["runs"] if r["label"] == "ALL  H-Sobol-SM K=32"][0]["ratio"],
        [r for r in p2["Qwen2.5-0.5B"]["runs"] if r["label"] == "ALL  H-Sobol-SM K=32"][0]["ratio"],
        [r for r in p2["Qwen2.5-1.5B"]["runs"] if r["label"] == "ALL  H-Sobol-SM K=32"][0]["ratio"],
    ]
    sobol64 = [
        [r for r in p2["SmolLM2-360M"]["runs"] if r["label"] == "ALL  H-Sobol-SM K=64"][0]["ratio"],
        [r for r in p2["Qwen2.5-0.5B"]["runs"] if r["label"] == "ALL  H-Sobol-SM K=64"][0]["ratio"],
        [r for r in p2["Qwen2.5-1.5B"]["runs"] if r["label"] == "ALL  H-Sobol-SM K=64"][0]["ratio"],
    ]
    ax2.plot(sizes_b, naive_k64, "o--", color=C_RED, lw=2.0, ms=6, label="Prior Bipolar Bernoulli SC (K=64, unannealed)")
    ax2.plot(sizes_s, sobol32, "s-", color=C_BLUE, lw=2.2, ms=6.5, label="Ours: ALL HS-Sobol-SC (K=32, zero-shot)")
    ax2.plot(sizes_s, sobol64, "D-", color=C_GREEN, lw=2.2, ms=6.5, label="Ours: ALL HS-Sobol-SC (K=64, zero-shot)")
    ax2.axhline(1.0, color=C_BLACK, linestyle=":", lw=1.2, label="Dense FP32 parity (1.0x)")
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.set_xticks([0.135, 0.362, 0.494, 1.54])
    ax2.set_xticklabels(["135M", "360M", "0.5B", "1.5B"])
    ax2.set_xlim(0.11, 1.95)
    ax2.set_ylim(0.8, 450)
    ax2.set_xlabel("Model Parameters")
    ax2.set_ylabel("Perplexity Ratio vs. Dense (log scale)")
    ax2.set_title("(b) Scaling-Law Reversal: HS-Sobol-SC Improves with Scale")
    ax2.annotate("1.016x\n(+1.6%!)", xy=(1.54, sobol64[-1]), xytext=(0.82, 2.3),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2), fontsize=8.5, fontweight="bold", color=C_GREEN)
    ax2.annotate("251x (diverges)", xy=(1.54, 251.4), xytext=(0.68, 70),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=8.5, fontweight="bold", color=C_RED)
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig2_multimodel_zeroshot.png"), dpi=300)
    plt.close()


def fig3_bispike_frontier():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Qwen2.5-0.5B Sparsity-PPL Pareto frontier
    # Old one-sided retrained frontier from qwen_swap/RESULTS.md: (7.6%, 16.98), (21.9%, 20.07), (80.8%, 27.56)
    old_sp = [7.6, 21.9, 80.8]
    old_ppl = [16.98, 20.07, 27.56]

    # Our zero-shot Bi-Spiking topk_prod (from diagnostic B + ft step 0)
    zs_sp = [50.0, 70.0, 80.0, 85.0, 90.0]
    zs_ppl = [16.04, 18.41, 22.15, 27.11, 42.28]

    # Our fine-tuned Bi-Spiking (2.1M tokens)
    ft_files = [
        ("ft/qwen05_bispike_topk70_s0.json", "topk"),
        ("ft/qwen05_bispike_tau015_s0.json", "tau"),
        ("ft/qwen05_bispike_topk80_s0.json", "topk"),
        ("ft/qwen05_bispike_topk85_s0.json", "topk"),
        ("ft/qwen05_bispike_topk90_s0.json", "topk"),
    ]
    ft_topk_sp, ft_topk_ppl = [], []
    tau_pt = None
    for f, kind in ft_files:
        d = load_json(f)
        if kind == "topk":
            ft_topk_sp.append(d["final_sparsity"] * 100.0)
            ft_topk_ppl.append(d["final_val_ppl"])
        else:
            tau_pt = (d["final_sparsity"] * 100.0, d["final_val_ppl"])

    ax1.plot(old_sp, old_ppl, "o--", color=C_RED, lw=2.0, ms=6.5, label="Prior One-Sided Spiking (FT, 2.1M tok)")
    ax1.plot(zs_sp, zs_ppl, "^:", color=C_ORANGE, lw=1.8, ms=6, label="Ours: Bi-Spiking Top-k (Zero-Shot, 0 tok)")
    ax1.plot(ft_topk_sp, ft_topk_ppl, "D-", color=C_BLUE, lw=2.3, ms=6.5, label="Ours: Bi-Spiking Top-k (FT, 2.1M tok)")
    if tau_pt:
        ax1.scatter([tau_pt[0]], [tau_pt[1]], marker="*", s=160, color=C_GREEN, zorder=6,
                    label=f"Ours: Bi-Spike Fixed $\\tau=0.15$ ({tau_pt[0]:.1f}%, {tau_pt[1]:.2f})")
    ax1.axhline(16.43, color=C_BLACK, linestyle="--", lw=1.2, label="Dense FP32 FT (16.43)")
    ax1.annotate("90% Bi-Spike (23.4)\nbeats 80% One-Sided (27.5)!",
                 xy=(90.0, 23.43), xytext=(45, 29.5),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), fontsize=8, fontweight="bold", color=C_BLUE)
    ax1.set_xlabel("MLP Activation Sparsity (%)")
    ax1.set_ylabel("Held-Out Perplexity (lower is better)")
    ax1.set_title("(a) Qwen2.5-0.5B Sparsity-Quality Pareto Frontier")
    ax1.set_xlim(0, 95)
    ax1.set_ylim(14, 44)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Right: Cross-model comparison at 70-80% sparsity (Qwen2.5-0.5B & SmolLM2-360M)
    sm70 = load_json("ft/smol360_bispike_topk70_s0.json")["final_val_ppl"]
    sm80 = load_json("ft/smol360_bispike_topk80_s0.json")["final_val_ppl"]
    q80_0 = load_json("ft/qwen05_bispike_topk80_s0.json")["final_val_ppl"]
    q80_1 = load_json("ft/qwen05_bispike_topk80_s1.json")["final_val_ppl"]
    q70 = load_json("ft/qwen05_bispike_topk70_s0.json")["final_val_ppl"]

    groups = ["Qwen2.5-0.5B\n(2.1M tok)", "SmolLM2-360M\n(3.1M tok)"]
    dense_v = [16.43, 12.12]
    old_v   = [27.55, 26.26]   # 80.5% Qwen, 70.5% SmolLM2
    bi70_v  = [q70, sm70]
    bi80_v  = [(q80_0 + q80_1) / 2, sm80]

    x = np.arange(len(groups))
    w = 0.19
    b0 = ax2.bar(x - 1.5*w, dense_v, w, label="Dense FP32", color=C_BLACK, alpha=0.85)
    b1 = ax2.bar(x - 0.5*w, old_v,   w, label="Prior One-Sided Spike (70–80%)", color=C_RED)
    b2 = ax2.bar(x + 0.5*w, bi70_v,  w, label="Ours: Bi-Spiking 70%", color=C_GREEN)
    b3 = ax2.bar(x + 1.5*w, bi80_v,  w, label="Ours: Bi-Spiking 80%", color=C_BLUE)
    for bars in (b0, b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width()/2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax2.annotate("14.5x smaller\nPPL tax!", xy=(1 + 0.5*w, sm70 + 1.8), xytext=(1.04, 21.0),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.3), fontsize=8.3, fontweight="bold", color=C_GREEN)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups)
    ax2.set_ylabel("Fine-Tuned Held-Out PPL")
    ax2.set_ylim(0, 38)
    ax2.set_title("(b) Killing the SwiGLU Negative-Lobe Spiking Tax")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig3_bispike_frontier.png"), dpi=300)
    plt.close()


def fig4_downstream():
    entries = [
        ("Dense FP32\n(base)",                 "downstream/qwen05_dense_base.json",                    C_BLACK),
        ("ALL HS-Sobol\nK=64 (0-shot)",        "downstream/qwen05_all_sobol64.json",                   C_GREEN),
        ("ALL H-W4A4\nINT4 (0-shot)",          "downstream/qwen05_all_w4a4.json",                      C_GRAY),
        ("ALL HS-Sobol\nK=32 (0-shot)",        "downstream/qwen05_all_sobol32.json",                   C_BLUE),
        ("Bi-Spike 80%\n(FT, FP32)",           "downstream/qwen05_ft_bispike80.json",                  C_SKY),
        ("Unified: Bi-Spike\n80% + Sobol K=64","downstream/qwen05_ft_unified_bispike80_sobol64.json",  C_ORANGE),
    ]
    tasks = ["piqa", "arc_easy", "arc_challenge", "hellaswag", "mean"]
    task_labels = ["PIQA", "ARC-Easy", "ARC-Chall.", "HellaSwag", "MEAN"]

    data = []
    for label, path, col in entries:
        d = load_json(path)["results"]
        data.append((label, [d[t] * 100.0 for t in tasks], col))
    # Add Prior One-Sided Spiking 80.5% from qwen_swap/RESULTS.md (same exact official validation sets, n=500)
    data.append(("Prior One-Sided\nSpike 80.5% (FT)", [64.8, 44.8, 28.4, 38.2, 44.05], C_RED))

    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    x = np.arange(len(tasks))
    n = len(data)
    w = 0.115
    for i, (label, vals, col) in enumerate(data):
        off = (i - (n - 1) / 2) * w
        bars = ax.bar(x + off, vals, width=w, label=label.replace("\n", " "), color=col, edgecolor="black", lw=0.4)
        # Annotate MEAN bars clearly
        mean_bar = bars[-1]
        ax.text(mean_bar.get_x() + mean_bar.get_width() / 2, vals[-1] + 0.7, f"{vals[-1]:.1f}",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontweight="bold")
    ax.set_ylabel("Zero-Shot Accuracy (%)")
    ax.set_ylim(20, 82)
    ax.set_title("Qwen2.5-0.5B Official Zero-Shot Downstream Benchmarks (n=500 per task; ARC-C n=299)")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig4_downstream.png"), dpi=300)
    plt.close()


def fig5_unified_activity():
    u_ft = load_json("unified_ft_eval.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Left: Bit-switching AND activity comparison
    labels = [
        "Bipolar SC\n(dense)",
        "HS-Sobol-SC\n(rotated)",
        "Bi-Spike 50%\n+ Sobol (unrot)",
        "Bi-Spike 70%\n+ Sobol (unrot)",
        "Bi-Spike 80%\n+ Sobol (unrot)",
    ]
    acts = [0.2500, 0.0893, 0.0290, 0.0229, 0.0183]
    cols = [C_RED, C_BLUE, C_SKY, C_ORANGE, C_GREEN]
    bars = ax1.bar(labels, [a * 100 for a in acts], color=cols, edgecolor="black", lw=0.5, width=0.58)
    for b, a in zip(bars, acts):
        ax1.text(b.get_x() + b.get_width() / 2, a * 100 + 0.6, f"{a*100:.2f}%\n({0.25/a:.1f}x less)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("Effective 1-Bit AND Switching Activity (%)")
    ax1.set_ylim(0, 31)
    ax1.set_title("(a) Dual-Rail Sign-Mag + Bi-Spiking Cuts Switching 13.7x")

    # Right: Post-FT Unified Bi-Spike 80% + HS-Sobol-SC PPL vs down_proj AND activity
    pts_unrot = [r for r in u_ft if r["scope"] != "none" and not r["down_rot"]]
    pts_rot   = [r for r in u_ft if r["scope"] != "none" and r["down_rot"]]
    ax2.axhline(18.897, color=C_BLACK, linestyle="--", lw=1.2, label="FT Bi-Spike 80% FP32 (18.90)")
    ax2.axhline(27.52, color=C_RED, linestyle=":", lw=1.4, label="Prior One-Sided Spike 80% FP32 (27.52)")

    # Explicit non-overlapping label positions for every point
    unrot_offsets = {
        ("all", 32): (2.7, 23.2),
        ("mlp", 32): (2.7, 21.85),
        ("all", 64): (2.7, 20.6),
        ("mlp", 64): (2.7, 19.35),
    }
    for r in pts_unrot:
        mk = "o" if r["scope"] == "mlp" else "D"
        xv = r["activity"]["down_and_act"] * 100
        ax2.scatter(xv, r["ppl"], s=90, marker=mk, color=C_GREEN, edgecolor="black", zorder=5)
        tx, ty = unrot_offsets[(r["scope"], r["K"])]
        ax2.annotate(f"{r['scope'].upper()} K={r['K']} ({r['ppl']:.2f})",
                     xy=(xv, r["ppl"]), xytext=(tx, ty),
                     arrowprops=dict(arrowstyle="-", color=C_GREEN, lw=0.8, alpha=0.7),
                     fontsize=7.8, fontweight="bold", color=C_GREEN, va="center")

    rot_offsets = {
        ("mlp", 32): (5.7, 21.9),
        ("all", 64): (5.7, 20.5),
        ("mlp", 64): (5.7, 19.25),
    }
    for r in pts_rot:
        mk = "o" if r["scope"] == "mlp" else "D"
        xv = r["activity"]["down_and_act"] * 100
        ax2.scatter(xv, r["ppl"], s=90, marker=mk, color=C_BLUE, edgecolor="black", zorder=5)
        tx, ty = rot_offsets[(r["scope"], r["K"])]
        ax2.annotate(f"{r['scope'].upper()} K={r['K']} rot ({r['ppl']:.2f})",
                     xy=(xv, r["ppl"]), xytext=(tx, ty),
                     arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.8, alpha=0.7),
                     fontsize=7.8, color=C_BLUE, va="center")

    ax2.set_xlabel("down_proj Bit-Switching AND Activity (%)")
    ax2.set_ylabel("Held-Out PPL (Qwen2.5-0.5B, 80% Sparse)")
    ax2.set_xlim(0.8, 10.6)
    ax2.set_ylim(17.8, 28.8)
    ax2.set_title("(b) Unified Stochastic-Spiking: 5x Less Activity at +0.6 PPL")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.6)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig5_unified_activity.png"), dpi=300)
    plt.close()


def fig6_real_kernels():
    gpu = load_json("gpu_sparse_bench.json")
    cpu_txt = open(os.path.join(RES, "cpu_kernel_bench_4t.txt")).read()

    # Parse CPU Part A & Part B cleanly
    def parse_part_a(shape_key):
        blk = cpu_txt.split(shape_key)[1].split("\n\n")[0]
        out = {}
        for line in blk.splitlines()[1:]:
            m = re.search(r"^\s*(.+?)\s*\|\s*([\d.]+)\s*us", line)
            if m:
                out[m.group(1).strip()] = float(m.group(2))
        return out

    def parse_part_b(shape_key):
        blk = cpu_txt.split(shape_key)[1].split("\n\n")[0]
        dense = float(re.search(r"Dense FP32 = ([\d.]+) us", blk).group(1))
        rows = []
        for line in blk.splitlines()[1:]:
            m = re.search(r"sp=\s*(\d+)%.*Sparse-FP32=\s*([\d.]+) us.*Sparse-INT4=\s*([\d.]+) us", line)
            if m:
                sp = int(m.group(1))
                rows.append((sp, dense / float(m.group(2)), dense / float(m.group(3))))
        return rows

    a05 = parse_part_a("Qwen2.5-0.5B gate_proj")
    a15 = parse_part_a("Qwen2.5-1.5B gate_proj")
    b15 = parse_part_b("Qwen2.5-1.5B down_proj")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: CPU Batch-1 Decode Speedup vs Dense FP32 (gate_proj)
    shapes = ["Qwen2.5-0.5B\ngate_proj\n(4864×896)", "Qwen2.5-1.5B\ngate_proj\n(8960×1536)"]
    fp = [a05["Dense FP32 (AVX-512)"], a15["Dense FP32 (AVX-512)"]]
    sc_s = [a05["H-Sobol-SC K=32 (Scalar POPCNT)"], a15["H-Sobol-SC K=32 (Scalar POPCNT)"]]
    sc_v = [a05["H-Sobol-SC K=32 (AVX-512 ZMM-LUT)"], a15["H-Sobol-SC K=32 (AVX-512 ZMM-LUT)"]]
    i4 = [a05["H-INT4 grp128 (AVX-512)"], a15["H-INT4 grp128 (AVX-512)"]]

    x = np.arange(len(shapes))
    w = 0.22
    bars1 = ax1.bar(x - w, [1.0, 1.0], w, label="Dense FP32 (AVX-512 FMA)", color=C_BLACK, alpha=0.85)
    bars2 = ax1.bar(x,     [fp[0]/sc_v[0], fp[1]/sc_v[1]], w, label="Ours: HS-Sobol K=32 (AVX-512 ZMM-LUT, 0 mults)", color=C_BLUE)
    bars3 = ax1.bar(x + w, [fp[0]/i4[0],   fp[1]/i4[1]],   w, label="H-INT4 grp128 (AVX-512 FMA)", color=C_GRAY)
    for bars in (bars1, bars2, bars3):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, h + 0.08, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.axhline(1.0, color=C_BLACK, linestyle=":", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(shapes)
    ax1.set_ylabel("Real Batch-1 Decode Speedup vs. Dense FP32")
    ax1.set_ylim(0, 5.0)
    ax1.set_title("(a) AVX-512 In-Register ZMM-LUT Sobol-SC (Bit-Exact)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Right: Real Column-Skipping Bi-Spiking down_proj Speedups (CPU + GPU!)
    sps = [r[0] for r in b15]
    cpu_sp_fp = [r[1] for r in b15]
    cpu_sp_i4 = [r[2] for r in b15]
    gpu_15 = gpu["shapes"]["Qwen2.5-1.5B down_proj (1536x8960)"]["rows"]
    gpu_8b = gpu["shapes"]["Llama-8B down_proj (4096x14336)"]["rows"]
    gpu_15_dyn = [r["speedup_dynamic"] for r in gpu_15]
    gpu_15_gmm = [r["speedup_sparse_mm"] for r in gpu_15]
    gpu_8b_dyn = [r["speedup_dynamic"] for r in gpu_8b]

    ax2.plot(sps, cpu_sp_i4, "D-", color=C_GREEN, lw=2.2, ms=6, label="CPU AVX-512: Sparse-INT4 (1.5B)")
    ax2.plot(sps, gpu_15_gmm, "s--", color=C_BLUE, lw=2.0, ms=5.5, label="GPU Radeon VII: gather+mm (1.5B)")
    ax2.plot(sps, cpu_sp_fp, "o-", color=C_ORANGE, lw=2.0, ms=5.5, label="CPU AVX-512: Sparse-FP32 (1.5B)")
    ax2.plot(sps, gpu_15_dyn, "^-", color=C_RED, lw=2.0, ms=5.5, label="GPU Radeon VII: full dynamic (1.5B)")
    ax2.plot(sps, gpu_8b_dyn, "v:", color=C_PURPLE, lw=1.8, ms=5.5, label="GPU Radeon VII: full dynamic (Llama-8B)")
    ax2.axhline(1.0, color=C_BLACK, linestyle=":", lw=1.0)
    ax2.set_xlabel("Bi-Spiking Activation Sparsity (%)")
    ax2.set_ylabel("Real Wall-Clock down_proj Speedup vs. Dense FP32")
    ax2.set_title("(b) Real Decode Speedup via Column-Skipping Bi-Spiking")
    ax2.set_ylim(0, 26)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig6_real_kernels.png"), dpi=300)
    plt.close()


def fig7_hardware_energy():
    hw = load_json("hardware_model.json")[1]  # Qwen2.5-1.5B MLP proj
    keep = [
        ("Dense FP16",                         "Dense FP16",            C_BLACK),
        ("Bipolar Bernoulli SC K=1024",        "Bipolar SC (K=1024)",   C_RED),
        ("H-W8A8 INT8 (grp128)",               "H-W8A8 INT8",           C_GRAY),
        ("H-W4A4 INT4 (grp128)",               "H-W4A4 INT4",           C_PURPLE),
        ("HS-Sobol-SC K=64 (7b packed)",       "HS-Sobol K=64 (7b)",    C_SKY),
        ("HS-Sobol-SC K=32 (6b packed)",       "HS-Sobol K=32 (6b)",    C_BLUE),
        ("Bi-Spike 80% + Sobol-SC K=64 (down)","Bi-Spike80 + Sobol64",  C_ORANGE),
        ("Bi-Spike 80% + Sobol-SC K=32 (down)","Bi-Spike80 + Sobol32",  C_GREEN),
    ]
    by_label = {r["label"]: r for r in hw["rows"]}
    labels = [k[1] for k in keep]
    comp = [by_label[k[0]]["compute_uJ"] for k in keep]
    dram = [by_label[k[0]]["dram_MB"] for k in keep]
    cols = [k[2] for k in keep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    x = np.arange(len(labels))
    b1 = ax1.bar(x, comp, color=cols, edgecolor="black", lw=0.45, width=0.62)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8, rotation=24, ha="right")
    ax1.set_ylabel("Estimated 45nm CMOS Compute Energy ($\\mu$J, log)")
    ax1.set_title("(a) Compute Energy per MLP Projection (Qwen2.5-1.5B)")
    for b, c in zip(b1, comp):
        ax1.text(b.get_x() + b.get_width()/2, c * 1.18, f"{c:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_ylim(0.05, 110)

    b2 = ax2.bar(x, dram, color=cols, edgecolor="black", lw=0.45, width=0.62)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8, rotation=24, ha="right")
    ax2.set_ylabel("Weight DRAM Traffic per Token (MB)")
    ax2.set_title("(b) Effective DRAM Read Traffic (Qwen2.5-1.5B, Batch-1)")
    for b, d in zip(b2, dram):
        ax2.text(b.get_x() + b.get_width()/2, d + 0.5, f"{d:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.set_ylim(0, 32)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig7_hardware_energy.png"), dpi=300)
    plt.close()


def main():
    fig1_scaling_and_ablation()
    fig2_multimodel_and_scaling_reversal()
    fig3_bispike_frontier()
    fig4_downstream()
    fig5_unified_activity()
    fig6_real_kernels()
    fig7_hardware_energy()
    print("Generated 7 publication figures in", FIGS)


if __name__ == "__main__":
    main()
