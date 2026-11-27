"""Generate all 9 publication-grade figures (300 DPI) for the split HS-Sobol-SC & Bi-Spiking papers.

Automatically includes Qwen3.8-27B in scaling figures if present in large_models_suite.json.
"""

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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.3,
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


def _find_ratio(runs, *candidates):
    for cand in candidates:
        for r in runs:
            if r["label"] == cand:
                return r["ratio"]
    raise KeyError(f"Could not find any of {candidates}")


def fig1_scaling_and_ablation():
    sl = load_json("scaling_law.json")
    zs = load_json("zeroshot_suite.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    styles = [
        ("Bipolar Bernoulli (unrot)",     C_RED,    "o", "--"),
        ("H-SignMag Bernoulli (grp128)",  C_ORANGE, "s", "-."),
        ("H-SignMag Hammersley (grp128)", C_PURPLE, "^", ":"),
        ("H-SignMag Sobol-2D (grp128)",   C_BLUE,   "D", "-"),
    ]
    for name, color, mk, ls in styles:
        pts = sl["methods"][name]
        ks = [p["K"] for p in pts]
        rmses = [p["rmse"] for p in pts]
        slope = sl["slopes"][name]
        ax1.loglog(ks, rmses, marker=mk, color=color, linestyle=ls, lw=2.0, ms=5.5,
                   label=f"{name} ($\\propto K^{{{slope:.2f}}}$)")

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
    ax2.axvline(zs["part1"]["dense_ppl"], color=C_BLACK, linestyle="--", lw=1.3,
                label=f"Dense FP32 ({zs['part1']['dense_ppl']:.2f})")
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
    zs = load_json("zeroshot_suite.json")["part2"]
    lg = load_json("large_models_suite.json")

    # Assemble all models in parameter order
    entries = [
        ("GPT-2\n124M",   0.124, zs["GPT-2-124M"]["runs"]),
        ("Smol2\n360M",   0.362, zs["SmolLM2-360M"]["runs"]),
        ("Qwen2.5\n0.5B", 0.494, zs["Qwen2.5-0.5B"]["runs"]),
        ("Qwen2.5\n1.5B", 1.54,  zs["Qwen2.5-1.5B"]["runs"]),
        ("Smol2\n1.7B",   1.71,  lg["SmolLM2-1.7B"]["runs"]),
        ("Qwen2.5\n3B",   3.09,  lg["Qwen2.5-3B"]["runs"]),
        ("Qwen2.5\n7B",   7.62,  lg["Qwen2.5-7B"]["runs"]),
        ("Qwen3\n8B",     8.19,  lg["Qwen3-8B"]["runs"]),
        ("Qwen3\n14B",    14.8,  lg["Qwen3-14B"]["runs"]),
    ]
    if "Qwen3.8-27B" in lg:
        entries.append(("Qwen3.8\n27B", 27.0, lg["Qwen3.8-27B"]["runs"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Left: Bar chart of ALL-layer PPL overhead (%) across Qwen + GPT-2/SmolLM2 models
    x = np.arange(len(entries))
    w = 0.19
    series = [
        ("ALL H-W4A4 INT4",   ("ALL  H-W4A4 INT4", "ALL H-W4A4 INT4"),       C_GRAY),
        ("ALL HS-Sobol K=32", ("ALL  H-Sobol-SM K=32", "ALL HS-Sobol K=32"), C_BLUE),
        ("ALL H-W5A5 INT5",   ("ALL  H-W5A5 INT5", "ALL H-W5A5 INT5"),       C_ORANGE),
        ("ALL HS-Sobol K=64", ("ALL  H-Sobol-SM K=64", "ALL HS-Sobol K=64"), C_GREEN),
    ]
    for idx, (lbl, keys, col) in enumerate(series):
        vals = [(_find_ratio(runs, *keys) - 1.0) * 100.0 for _, _, runs in entries]
        off = (idx - 1.5) * w
        bars = ax1.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="black", lw=0.35)
        if idx == 3:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"+{v:.1f}%",
                         ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_GREEN, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=7.5)
    ax1.set_ylabel("Zero-Shot PPL Overhead vs. Dense FP32 (%)")
    ax1.set_title(f"(a) Full-Network (Attn+MLP) Conversion Across {len(entries)} Models")
    ax1.set_ylim(0, 105)
    ax1.legend(loc="upper right", frameon=True)

    # Right: Scaling-law reversal (log-log x=Params, y=PPL Ratio)
    sizes_b = [0.135, 0.362, 0.494, 1.54]
    naive_k64 = [2.19, 7.45, 103.9, 251.4]

    # Plot Qwen family + SmolLM2 scaling curve cleanly through 14B/27B
    q_entries = [e for e in entries if "Qwen" in e[0] or "Smol2\n360M" in e[0]]
    sizes_s = [e[1] for e in q_entries]
    sobol32 = [_find_ratio(e[2], "ALL  H-Sobol-SM K=32", "ALL HS-Sobol K=32") for e in q_entries]
    sobol64 = [_find_ratio(e[2], "ALL  H-Sobol-SM K=64", "ALL HS-Sobol K=64") for e in q_entries]
    w4a4    = [_find_ratio(e[2], "ALL  H-W4A4 INT4", "ALL H-W4A4 INT4") for e in q_entries]

    ax2.plot(sizes_b, naive_k64, "o--", color=C_RED, lw=2.0, ms=6, label="Prior Bipolar Bernoulli SC (K=64)")
    ax2.plot(sizes_s, w4a4, "^:", color=C_GRAY, lw=1.6, ms=5.5, label="ALL H-W4A4 INT4 (zero-shot)")
    ax2.plot(sizes_s, sobol32, "s-", color=C_BLUE, lw=2.1, ms=6, label="Ours: ALL HS-Sobol K=32 (zero-shot)")
    ax2.plot(sizes_s, sobol64, "D-", color=C_GREEN, lw=2.2, ms=6, label="Ours: ALL HS-Sobol K=64 (zero-shot)")
    ax2.axhline(1.0, color=C_BLACK, linestyle=":", lw=1.1, label="Dense FP32 parity (1.0x)")
    ax2.set_yscale("log")
    ax2.set_xscale("log")
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ticks = [0.135, 0.5, 1.54, 3.09, 8.19, 14.8] + ([27.0] if "Qwen3.8-27B" in lg else [])
    tlabels = ["135M", "0.5B", "1.5B", "3B", "8B", "14B"] + (["27B"] if "Qwen3.8-27B" in lg else [])
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(tlabels)
    ax2.set_xlim(0.11, 35 if "Qwen3.8-27B" in lg else 20)
    ax2.set_ylim(0.85, 450)
    ax2.set_xlabel("Model Parameters (log scale)")
    ax2.set_ylabel("Perplexity Ratio vs. Dense (log scale)")
    ax2.set_title("(b) Scaling-Law Reversal: HS-Sobol-SC Improves with Scale")
    ax2.annotate("Qwen3-8B: 1.0025x\n(+0.25%, beats W6A6!)", xy=(8.19, 1.0025), xytext=(1.6, 3.8),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2), fontsize=8.0, fontweight="bold", color=C_GREEN)
    ax2.annotate("251x (diverges)", xy=(1.54, 251.4), xytext=(0.48, 38),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), fontsize=8.0, fontweight="bold", color=C_RED)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig2_multimodel_zeroshot.png"), dpi=300)
    plt.close()


def fig3_bispike_frontier():
    lg = load_json("large_models_suite.json")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left: Qwen2.5-0.5B Sparsity-PPL Pareto frontier
    old_sp = [7.6, 21.9, 80.8]
    old_ppl = [16.98, 20.07, 27.56]
    zs_sp = [50.0, 70.0, 80.0, 85.0, 90.0]
    zs_ppl = [16.04, 18.41, 22.15, 27.11, 42.28]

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
    ax1.plot(zs_sp, zs_ppl, "^:", color=C_ORANGE, lw=1.8, ms=6, label="Ours: Bi-Spike Top-k (Zero-Shot, 0 tok)")
    ax1.plot(ft_topk_sp, ft_topk_ppl, "D-", color=C_BLUE, lw=2.3, ms=6.5, label="Ours: Bi-Spike Top-k (FT, 2.1M tok)")
    if tau_pt:
        ax1.scatter([tau_pt[0]], [tau_pt[1]], marker="*", s=160, color=C_GREEN, zorder=6,
                    label=f"Ours: Bi-Spike Fixed $\\tau=0.15$ ({tau_pt[0]:.1f}%, {tau_pt[1]:.2f})")
    ax1.axhline(16.43, color=C_BLACK, linestyle="--", lw=1.2, label="Dense FP32 FT (16.43)")
    ax1.annotate("90% Bi-Spike (23.4)\nbeats 80% One-Sided (27.5)!",
                 xy=(90.0, 23.43), xytext=(42, 29.5),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), fontsize=8, fontweight="bold", color=C_BLUE)
    ax1.set_xlabel("MLP Activation Sparsity (%)")
    ax1.set_ylabel("Held-Out Perplexity (lower is better)")
    ax1.set_title("(a) Qwen2.5-0.5B Sparsity-Quality Pareto Frontier")
    ax1.set_xlim(0, 95)
    ax1.set_ylim(14, 44)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Right: Zero-Shot Bi-Spiking Scaling from 0.5B -> 14B/27B!
    models_sp = [
        ("Qwen2.5\n0.5B", 0.494, 1.029, 1.181, 1.421),
        ("Smol2\n1.7B",   1.71,
         _find_ratio(lg["SmolLM2-1.7B"]["runs"], "Bi-Spike 50% (0-shot)"),
         _find_ratio(lg["SmolLM2-1.7B"]["runs"], "Bi-Spike 70% (0-shot)"),
         _find_ratio(lg["SmolLM2-1.7B"]["runs"], "Bi-Spike 80% (0-shot)")),
        ("Qwen2.5\n3B",   3.09,
         _find_ratio(lg["Qwen2.5-3B"]["runs"], "Bi-Spike 50% (0-shot)"),
         _find_ratio(lg["Qwen2.5-3B"]["runs"], "Bi-Spike 70% (0-shot)"),
         _find_ratio(lg["Qwen2.5-3B"]["runs"], "Bi-Spike 80% (0-shot)")),
        ("Qwen2.5\n7B",   7.62,
         _find_ratio(lg["Qwen2.5-7B"]["runs"], "Bi-Spike 50% (0-shot)"),
         _find_ratio(lg["Qwen2.5-7B"]["runs"], "Bi-Spike 70% (0-shot)"),
         _find_ratio(lg["Qwen2.5-7B"]["runs"], "Bi-Spike 80% (0-shot)")),
        ("Qwen3\n8B",     8.19,
         _find_ratio(lg["Qwen3-8B"]["runs"], "Bi-Spike 50% (0-shot)"),
         _find_ratio(lg["Qwen3-8B"]["runs"], "Bi-Spike 70% (0-shot)"),
         _find_ratio(lg["Qwen3-8B"]["runs"], "Bi-Spike 80% (0-shot)")),
        ("Qwen3\n14B",    14.8,
         _find_ratio(lg["Qwen3-14B"]["runs"], "Bi-Spike 50% (0-shot)"),
         _find_ratio(lg["Qwen3-14B"]["runs"], "Bi-Spike 70% (0-shot)"),
         _find_ratio(lg["Qwen3-14B"]["runs"], "Bi-Spike 80% (0-shot)")),
    ]
    if "Qwen3.8-27B" in lg:
        r27 = lg["Qwen3.8-27B"]["runs"]
        models_sp.append((
            "Qwen3.8\n27B", 27.0,
            _find_ratio(r27, "Bi-Spike 50% (0-shot)"),
            _find_ratio(r27, "Bi-Spike 70% (0-shot)"),
            _find_ratio(r27, "Bi-Spike 80% (0-shot)"),
        ))

    x = np.arange(len(models_sp))
    w = 0.25
    v50 = [(m[2] - 1.0) * 100 for m in models_sp]
    v70 = [(m[3] - 1.0) * 100 for m in models_sp]
    v80 = [(m[4] - 1.0) * 100 for m in models_sp]
    b50 = ax2.bar(x - w, v50, w, label="Bi-Spike 50% (Zero-Shot)", color=C_SKY, edgecolor="black", lw=0.4)
    b70 = ax2.bar(x,     v70, w, label="Bi-Spike 70% (Zero-Shot)", color=C_GREEN, edgecolor="black", lw=0.4)
    b80 = ax2.bar(x + w, v80, w, label="Bi-Spike 80% (Zero-Shot)", color=C_BLUE, edgecolor="black", lw=0.4)
    for b, v in zip(b70, v70):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_GREEN)
    for b, v in zip(b80, v80):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in models_sp], fontsize=7.8)
    ax2.set_ylabel("Zero-Shot PPL Overhead vs. Dense FP32 (%)")
    ax2.set_ylim(0, 49)
    ax2.set_title("(b) Larger LLMs Are Naturally Sparser Under Zero-Shot Bi-Spiking")
    ax2.text(0.46, 0.58, "Note: One-Sided (h > 0) collapses every model\n(624x to 129,713x PPL blowup!)",
             transform=ax2.transAxes, fontsize=7.6, color=C_RED, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5f0", edgecolor=C_RED, alpha=0.95))
    ax2.legend(loc="upper right", frameon=True, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig3_bispike_frontier.png"), dpi=300)
    plt.close()


def fig4_downstream():
    entries = [
        ("Dense FP32\n(base)",                  "downstream/qwen05_dense_base.json",                   C_BLACK),
        ("ALL HS-Sobol\nK=64 (0-shot)",         "downstream/qwen05_all_sobol64.json",                  C_GREEN),
        ("ALL H-W4A4\nINT4 (0-shot)",           "downstream/qwen05_all_w4a4.json",                     C_GRAY),
        ("ALL HS-Sobol\nK=32 (0-shot)",         "downstream/qwen05_all_sobol32.json",                  C_BLUE),
        ("Bi-Spike 80%\n(FT, FP32)",            "downstream/qwen05_ft_bispike80.json",                 C_SKY),
        ("Unified: Bi-Spike\n80% + Sobol K=64", "downstream/qwen05_ft_unified_bispike80_sobol64.json", C_ORANGE),
    ]
    tasks = ["piqa", "arc_easy", "arc_challenge", "hellaswag", "mean"]
    task_labels = ["PIQA", "ARC-Easy", "ARC-Chall.", "HellaSwag", "MEAN"]

    data = []
    for label, path, col in entries:
        d = load_json(path)["results"]
        data.append((label, [d[t] * 100.0 for t in tasks], col))
    data.append(("Prior One-Sided\nSpike 80.5% (FT)", [64.8, 44.8, 28.4, 38.2, 44.05], C_RED))

    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    x = np.arange(len(tasks))
    n = len(data)
    w = 0.115
    for i, (label, vals, col) in enumerate(data):
        off = (i - (n - 1) / 2) * w
        bars = ax.bar(x + off, vals, width=w, label=label.replace("\n", " "), color=col, edgecolor="black", lw=0.4)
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

    pts_unrot = [r for r in u_ft if r["scope"] != "none" and not r["down_rot"]]
    pts_rot   = [r for r in u_ft if r["scope"] != "none" and r["down_rot"]]
    ax2.axhline(18.897, color=C_BLACK, linestyle="--", lw=1.2, label="FT Bi-Spike 80% FP32 (18.90)")
    ax2.axhline(27.52, color=C_RED, linestyle=":", lw=1.4, label="Prior One-Sided Spike 80% FP32 (27.52)")

    unrot_offsets = {("all", 32): (2.7, 23.2), ("mlp", 32): (2.7, 21.85), ("all", 64): (2.7, 20.6), ("mlp", 64): (2.7, 19.35)}
    for r in pts_unrot:
        mk = "o" if r["scope"] == "mlp" else "D"
        xv = r["activity"]["down_and_act"] * 100
        ax2.scatter(xv, r["ppl"], s=90, marker=mk, color=C_GREEN, edgecolor="black", zorder=5)
        tx, ty = unrot_offsets[(r["scope"], r["K"])]
        ax2.annotate(f"{r['scope'].upper()} K={r['K']} ({r['ppl']:.2f})",
                     xy=(xv, r["ppl"]), xytext=(tx, ty),
                     arrowprops=dict(arrowstyle="-", color=C_GREEN, lw=0.8, alpha=0.7),
                     fontsize=7.8, fontweight="bold", color=C_GREEN, va="center")

    rot_offsets = {("mlp", 32): (5.7, 21.9), ("all", 64): (5.7, 20.5), ("mlp", 64): (5.7, 19.25)}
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

    shapes = ["Qwen2.5-0.5B\ngate_proj\n(4864×896)", "Qwen2.5-1.5B\ngate_proj\n(8960×1536)"]
    fp = [a05["Dense FP32 (AVX-512)"], a15["Dense FP32 (AVX-512)"]]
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
    hw = load_json("hardware_model.json")[1]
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


def fig8_hard_benchmarks_and_livebench():
    hb = load_json("hard_benchmarks_qwen3b.json")["variants"]
    lb = load_json("livebench_qwen3b_inst.json")["variants"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))

    # Left: Qwen2.5-3B Hard Generative & Reasoning Benchmarks
    variants = [
        ("Dense FP16",            "Dense FP16",        C_BLACK),
        ("ALL H-W4A4 INT4",       "ALL H-W4A4 INT4",   C_GRAY),
        ("ALL HS-Sobol K=32",     "HS-Sobol K=32",     C_BLUE),
        ("ALL HS-Sobol K=64",     "HS-Sobol K=64",     C_GREEN),
        ("Bi-Spike 70% (0-shot)", "Bi-Spike 70%",      C_ORANGE),
        ("Bi-Spike 80% (0-shot)", "Bi-Spike 80%",      C_RED),
    ]
    x = np.arange(3)
    w = 0.135
    for idx, (key, lbl, col) in enumerate(variants):
        v = hb[key]
        vals = [v["mmlu_pro"]["acc"] * 100, v["humaneval"]["pass@1"] * 100, v["gsm8k"]["acc"] * 100]
        off = (idx - 2.5) * w
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="black", lw=0.4)
        if idx in (0, 1, 3):
            for b, val in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width()/2, val + 1.0, f"{val:.1f}",
                         ha="center", va="bottom", fontsize=6.7, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["MMLU-Pro\n(10-way, n=300)", "HumanEval\n(pass@1, n=164)", "GSM8K\n(4-shot CoT, n=100)"], fontweight="bold")
    ax1.set_ylabel("Accuracy / Pass@1 (%)")
    ax1.set_ylim(0, 92)
    ax1.set_title("(a) Qwen2.5-3B Hard Generative & Reasoning Benchmarks")
    ax1.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.3)

    # Right: Contamination-Free LiveBench (Qwen2.5-3B-Instruct, n=200)
    x2 = np.arange(5)
    for idx, (key, lbl, col) in enumerate(variants):
        v = lb[key]
        c = v["categories"]
        vals = [
            c["instruction_following"] * 100,
            c["data_analysis"] * 100,
            c["reasoning"] * 100,
            v["strict_3cat_avg"] * 100,
            v["macro_4cat_avg"] * 100,
        ]
        off = (idx - 2.5) * w
        bars = ax2.bar(x2 + off, vals, w, label=lbl, color=col, edgecolor="black", lw=0.4)
        if idx in (0, 3):
            for b, val in zip(bars[3:], vals[3:]):
                ax2.text(b.get_x() + b.get_width()/2, val + 0.9, f"{val:.1f}",
                         ha="center", va="bottom", fontsize=6.8, fontweight="bold", rotation=90)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Instr.\nFollow", "Data\n(CTA)", "Spatial\nReason", "3-Cat\nStrict", "4-Cat\nAvg"], fontweight="bold")
    ax2.set_ylabel("LiveBench Score (%)")
    ax2.set_ylim(0, 68)
    ax2.set_title("(b) Contamination-Free LiveBench (Qwen2.5-3B-Instruct, n=200)")
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig8_hard_benchmarks_livebench.png"), dpi=300)
    plt.close()


def fig9_hip_gpu_e2e():
    hip = load_json("gpu_hip_sobol_bench.json")["shapes"]
    e2e = load_json("e2e_decode_qwen3b.json")["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left: Single-layer N=1 decode speedup on AMD Radeon VII (3B -> 8B -> 14B)
    shape_keys = [
        ("Qwen2.5-3B gate_proj (11008x2048)", "Qwen2.5-3B\n(11008×2048)"),
        ("Qwen3-8B   gate_proj (12288x4096)", "Qwen3-8B\n(12288×4096)"),
        ("Qwen3-14B  gate_proj (17408x5120)", "Qwen3-14B\n(17408×5120)"),
    ]
    x = np.arange(len(shape_keys))
    w = 0.19
    sp32_fp32 = [hip[k][0]["speedup_k32_vs_fp32"] for k, _ in shape_keys]
    sp32_fp16 = [hip[k][0]["speedup_k32_vs_fp16"] for k, _ in shape_keys]
    sp64_fp32 = [hip[k][0]["speedup_k64_vs_fp32"] for k, _ in shape_keys]
    sp64_fp16 = [hip[k][0]["speedup_k64_vs_fp16"] for k, _ in shape_keys]

    b1 = ax1.bar(x - 1.5*w, sp32_fp32, w, label="HIP-Sobol K=32 vs FP32", color=C_BLUE, edgecolor="black", lw=0.4)
    b2 = ax1.bar(x - 0.5*w, sp32_fp16, w, label="HIP-Sobol K=32 vs FP16", color=C_SKY, edgecolor="black", lw=0.4)
    b3 = ax1.bar(x + 0.5*w, sp64_fp32, w, label="HIP-Sobol K=64 vs FP32", color=C_GREEN, edgecolor="black", lw=0.4)
    b4 = ax1.bar(x + 1.5*w, sp64_fp16, w, label="HIP-Sobol K=64 vs FP16", color=C_ORANGE, edgecolor="black", lw=0.4)
    for bars in (b1, b2, b3, b4):
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, h + 0.06, f"{h:.2f}x", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax1.axhline(1.0, color=C_BLACK, linestyle=":", lw=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in shape_keys])
    ax1.set_ylabel("Real N=1 Decode Speedup (AMD Radeon VII)")
    ax1.set_ylim(0, 4.3)
    ax1.set_title("(a) Native gfx906 HIP Sobol Layer Speedups (1 Byte/Weight)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Right: Real full 36-layer Qwen2.5-3B End-to-End tok/s + VRAM labels
    order = [
        ("Dense FP16",              "Dense FP16",           C_GRAY),
        ("Dense FP32",              "Dense FP32",           C_BLACK),
        ("Bi-Spike 80% (FP16)",     "Bi-Spike 80%\n(FP16)", C_ORANGE),
        ("Unified: BiSpike80+S32",  "Unified:\nBiSp80+S32", C_PURPLE),
        ("ALL HIP-Sobol K=64",      "ALL Sobol\nK=64",      C_GREEN),
        ("ALL HIP-Sobol K=32",      "ALL Sobol\nK=32",      C_BLUE),
    ]
    toks = [e2e[k]["tok_per_s"] for k, _, _ in order]
    vrams = [e2e[k]["vram_gb"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    bars = ax2.bar(np.arange(len(order)), toks, color=cols, edgecolor="black", lw=0.5, width=0.58)
    for b, t, vm in zip(bars, toks, vrams):
        ax2.text(b.get_x() + b.get_width()/2, t + 0.6, f"{t:.1f} tok/s\n({vm:.1f} GB)",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.set_xticks(np.arange(len(order)))
    ax2.set_xticklabels([lbl for _, lbl, _ in order], fontsize=7.8)
    ax2.set_ylabel("Real Full 36-Layer Decode Throughput (tok/s)")
    ax2.set_ylim(0, 33)
    ax2.set_title("(b) End-to-End Qwen2.5-3B Decode Speed & VRAM (Radeon VII)")

    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "fig9_hip_gpu_e2e.png"), dpi=300)
    plt.close()


def main():
    fig1_scaling_and_ablation()
    fig2_multimodel_and_scaling_reversal()
    fig3_bispike_frontier()
    fig4_downstream()
    fig5_unified_activity()
    fig6_real_kernels()
    fig7_hardware_energy()
    fig8_hard_benchmarks_and_livebench()
    fig9_hip_gpu_e2e()
    print("Generated 9 publication figures in", FIGS)


if __name__ == "__main__":
    main()
