"""Build paper figures from the neuron-swap run JSONs."""

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
FIGS = os.path.join(HERE, "figures")
os.makedirs(FIGS, exist_ok=True)


def load(name):
    with open(os.path.join(RUNS, name)) as fh:
        return json.load(fh)


# Measured signal/noise of the injected stochastic variance (diagnose_noise).
SNR = {
    64: [1.216, 1.012, 1.042],
    256: [2.432, 2.024, 2.084],
    1024: [4.864, 4.049, 4.168],
}


def fig_training():
    plt.figure(figsize=(6, 4))
    curves = [
        ("dense_s0.json", "dense", "black", "-"),
        ("relu_s0.json", "relu swap", "tab:blue", "-"),
        ("spike_s0.json", "spike (learned)", "tab:green", "-"),
        ("stochA_s0.json", "stochastic + anneal", "tab:orange", "-"),
        ("stoch_s0.json", "stochastic (no anneal)", "tab:red", "-"),
    ]
    for fname, label, color, ls in curves:
        d = load(fname)
        steps = [h["step"] for h in d["history"]]
        ppl = [h["val_ppl"] for h in d["history"]]
        plt.plot(steps, ppl, label=label, color=color, linestyle=ls, marker="o", ms=3)
    plt.yscale("log")
    plt.xlabel("fine-tuning step")
    plt.ylabel("held-out perplexity")
    plt.title("Qwen2.5-0.5B MLP neuron replacement")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "training_curves.png"), dpi=150)
    plt.close()


def fig_frontier():
    plt.figure(figsize=(6, 4))
    for seed, color in [(0, "tab:green"), (1, "tab:olive")]:
        pts = []
        for t in (-2, -1, 0):
            name = f"spikefix_t{t}_s{seed}.json"
            if os.path.exists(os.path.join(RUNS, name)):
                d = load(name)
                pts.append((d["final_sparsity"], d["final_val_ppl"]))
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        plt.plot(xs, ys, marker="o", color=color, label=f"spike, seed {seed}")
    dense = load("dense_s0.json")
    plt.axhline(dense["final_val_ppl"], color="black", linestyle="--", label="dense")
    plt.xlabel("MLP activation sparsity")
    plt.ylabel("held-out perplexity after fine-tuning")
    plt.title("Sparsity-quality frontier")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "sparsity_frontier.png"), dpi=150)
    plt.close()


def fig_convergence():
    plt.figure(figsize=(6, 4))
    for fname, label, color in [
        ("dense4096_s0.json", "dense", "black"),
        ("relu4096_s0.json", "relu swap", "tab:blue"),
        ("spike4096_s0.json", "spike (learned)", "tab:green"),
    ]:
        path = os.path.join(RUNS, fname)
        if not os.path.exists(path):
            continue
        d = load(fname)
        hist = [h for h in d["history"] if h["step"] >= 256]
        steps = [h["step"] for h in hist]
        ppl = [h["val_ppl"] for h in hist]
        plt.plot(steps, ppl, label=label, color=color, marker="o", ms=3)
    plt.xlabel("fine-tuning step (after the initial recovery)")
    plt.ylabel("held-out perplexity")
    plt.title("Long schedule: non-negative activation floor")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "convergence_4096.png"), dpi=150)
    plt.close()


def fig_two_models():
    import numpy as np

    groups = {
        "Qwen2.5-0.5B": {
            "dense": load("dense_s0.json")["final_val_ppl"],
            "stochastic\nno anneal": load("stoch_s0.json")["final_val_ppl"],
            "stochastic\nannealed": load("stochA_s0.json")["final_val_ppl"],
        },
        "SmolLM2-360M": {
            "dense": load(os.path.join("smollm", "dense_s0.json"))["final_val_ppl"],
            "stochastic\nno anneal": load(os.path.join("smollm", "stoch_s0.json"))["final_val_ppl"],
            "stochastic\nannealed": load(os.path.join("smollm", "stochA_s0.json"))["final_val_ppl"],
        },
    }
    labels = ["dense", "stochastic\nno anneal", "stochastic\nannealed"]
    colors = ["black", "tab:red", "tab:orange"]
    x = np.arange(len(groups))
    width = 0.25
    plt.figure(figsize=(7, 4))
    for i, (lab, col) in enumerate(zip(labels, colors)):
        vals = [groups[g][lab] for g in groups]
        bars = plt.bar(x + (i - 1) * width, vals, width, label=lab, color=col)
        for b, v in zip(bars, vals):
            plt.text(b.get_x() + b.get_width() / 2, v * 1.05, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=7)
    plt.yscale("log")
    plt.xticks(x, list(groups.keys()))
    plt.ylabel("held-out perplexity (log)")
    plt.title("Variance annealing recovers dense parity")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "anneal_two_models.png"), dpi=150)
    plt.close()


def fig_k_stability():
    qwen = {
        64: load("stochK64_s0.json")["final_val_ppl"],
        256: load("stoch_s0.json")["final_val_ppl"],
        1024: load("stochK1024_s0.json")["final_val_ppl"],
        4096: load("stochK4096_s0.json")["final_val_ppl"],
        16384: load("stochK16384_s0.json")["final_val_ppl"],
    }
    smol = {
        64: load("smollm/stochK64.json")["final_val_ppl"],
        256: load("smollm/stoch_s0.json")["final_val_ppl"],
        1024: load("smollm/stochK1024.json")["final_val_ppl"],
    }
    plt.figure(figsize=(6.5, 4))
    plt.plot(sorted(qwen), [qwen[k] for k in sorted(qwen)], "o-", color="tab:red",
             label="Qwen, no anneal")
    plt.plot(sorted(smol), [smol[k] for k in sorted(smol)], "s-", color="tab:blue",
             label="SmolLM2, no anneal")
    plt.axhline(load("dense_s0.json")["final_val_ppl"], color="black", ls="--", label="Qwen dense")
    plt.axhline(load("smollm/dense_s0.json")["final_val_ppl"], color="gray", ls=":", label="SmolLM2 dense")
    plt.scatter([64], [load("stochK64A_s0.json")["final_val_ppl"]], color="tab:orange",
                zorder=5, marker="*", s=140, label="Qwen K=64 annealed")
    plt.scatter([64], [load("smollm/stochA_s0.json")["final_val_ppl"]], color="tab:cyan",
                zorder=5, marker="*", s=140, label="SmolLM2 K=64 annealed")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xticks(sorted(qwen), [str(k) for k in sorted(qwen)])
    plt.xlabel("bitstream length K")
    plt.ylabel("held-out perplexity (log)")
    plt.title("Bitstream length threshold; annealing substitutes for K")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "k_stability.png"), dpi=150)
    plt.close()


def fig_schedule():
    lin = {64: "stochK64_lin64.json", 128: "stochK64_lin128.json",
           256: "stochK64A_s0.json", 512: "stochK64_lin512.json",
           1024: "stochK64_lin1024.json"}
    xs = sorted(lin)
    ys = [load(lin[k])["final_val_ppl"] for k in xs]
    plt.figure(figsize=(6, 4))
    plt.plot(xs, ys, "o-", color="tab:purple", label="linear anneal")
    plt.scatter([256], [load("stochK64_cos256.json")["final_val_ppl"]],
                color="tab:green", marker="s", zorder=5, label="cosine 256")
    plt.scatter([128], [load("stochK64_step128.json")["final_val_ppl"]],
                color="tab:red", marker="^", zorder=5, label="abrupt step 128")
    plt.axhline(load("stochK64_s0.json")["final_val_ppl"], color="gray", ls=":",
                label="no anneal")
    plt.axhline(load("dense_s0.json")["final_val_ppl"], color="black", ls="--", label="dense")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xticks(xs, [str(k) for k in xs])
    plt.xlabel("anneal horizon (steps)")
    plt.ylabel("held-out perplexity (log)")
    plt.title("Noise must be annealed within a few hundred steps")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "schedule.png"), dpi=150)
    plt.close()


def fig_downstream():
    import numpy as np

    tasks = ["piqa", "arc_easy", "hellaswag"]
    models = [("dense", "dense"), ("stochA", "stochastic K=64 annealed"), ("spike", "spike 80.5% sparse")]
    colors = {"dense": "black", "stochA": "tab:orange", "spike": "tab:green"}
    x = np.arange(len(tasks))
    width = 0.26
    plt.figure(figsize=(6.5, 4))
    for i, (key, label) in enumerate(models):
        path = os.path.join(RUNS, "downstream", f"zeroshot_{key}.json")
        if not os.path.exists(path):
            continue
        d = json.load(open(path))
        vals = [d[t] for t in tasks]
        plt.bar(x + (i - 1) * width, vals, width, label=label, color=colors[key])
    plt.xticks(x, ["PIQA", "ARC-easy", "HellaSwag"])
    plt.ylabel("zero-shot accuracy")
    plt.title("Downstream capabilities (Qwen2.5-0.5B, n=300)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "downstream.png"), dpi=150)
    plt.close()


def fig_scaling():
    def f(p):
        return json.load(open(os.path.join(RUNS, p)))["final_val_ppl"]
    models = {
        "SmolLM2-135M (inter 1536)": (
            f("smollm/s135_dense.json"),
            {64: f("smollm/s135_K64.json"), 256: f("smollm/s135_K256.json"),
             1024: f("smollm/s135_K1024.json"), 4096: f("smollm/s135_K4096.json")},
            f("smollm/s135_K64A.json"), "tab:blue"),
        "SmolLM2-360M (inter 2560)": (
            f("smollm/dense_s0.json"),
            {64: f("smollm/stochK64.json"), 256: f("smollm/stoch_s0.json"),
             1024: f("smollm/stochK1024.json")},
            f("smollm/stochA_s0.json"), "tab:green"),
        "Qwen2.5-0.5B (inter 4864)": (
            f("dense_s0.json"),
            {64: f("stochK64_s0.json"), 256: f("stoch_s0.json"),
             1024: f("stochK1024_s0.json"), 4096: f("stochK4096_s0.json")},
            f("stochA_s0.json"), "tab:red"),
    }
    plt.figure(figsize=(6.5, 4))
    for name, (dense, ks, ann, color) in models.items():
        xs = sorted(ks)
        ys = [ks[k] / dense for k in xs]
        plt.plot(xs, ys, "o-", color=color, label=name)
        plt.scatter([64], [ann / dense], color=color, marker="*", s=150, zorder=5)
    plt.axhline(1.0, color="black", ls="--", lw=0.8)
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xticks([64, 256, 1024, 4096], ["64", "256", "1024", "4096"])
    plt.xlabel("bitstream length K")
    plt.ylabel("PPL / dense PPL (log)")
    plt.title("Unannealed damage grows with scale; stars = annealed K=64")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7, title="dense PPL: 15.3 / 12.1 / 16.4")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "scaling.png"), dpi=150)
    plt.close()


def fig_layers():
    def f(p):
        return json.load(open(os.path.join(RUNS, p)))["final_val_ppl"]
    pts = [(1, f("stride24_K64.json")), (4, f("stride6_K64.json")),
           (8, f("stride3_K64.json")), (24, f("stochK64_s0.json"))]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    plt.figure(figsize=(6, 4))
    plt.plot(xs, ys, "o-", color="tab:red", label="K=64, no anneal")
    plt.scatter([1], [f("stride24_K64A.json")], color="tab:orange", marker="*",
                s=150, zorder=5, label="1 layer, annealed")
    plt.axhline(f("dense_s0.json"), color="black", ls="--", label="dense")
    plt.yscale("log")
    plt.xlabel("number of stochastic MLP layers (of 24)")
    plt.ylabel("held-out perplexity (log)")
    plt.title("Damage accumulates with number of noisy layers")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "layers.png"), dpi=150)
    plt.close()


def fig_encoding():
    def f(p):
        return json.load(open(os.path.join(RUNS, p)))["final_val_ppl"]
    mults = [0.5, 1.0, 2.0, 4.0]
    ppls = [f("mult_0.5.json"), f("mult_1.0.json"), f("mult_2.0.json"), f("mult_4.0.json")]
    plt.figure(figsize=(6, 4))
    plt.plot(mults, ppls, "o-", color="tab:purple", label="rms scale c*RMS, K=64, no anneal")
    plt.scatter([16], [f("stochK64_s0.json")], color="tab:red", marker="X", s=120,
                zorder=5, label="max scaling (diverge)")
    plt.axhline(f("dense_s0.json"), color="black", ls="--", label="dense")
    plt.yscale("log")
    plt.xscale("log", base=2)
    plt.xticks([0.5, 1, 2, 4, 16], ["0.5", "1", "2", "4", "max"])
    plt.xlabel("encoding scale (multiples of RMS)")
    plt.ylabel("held-out perplexity (log)")
    plt.title("Bounded encoding needs enough clipping")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "encoding.png"), dpi=150)
    plt.close()


def fig_encoding_kmin():
    def f(p):
        return json.load(open(os.path.join(RUNS, p)))["final_val_ppl"]
    ks = [2, 4, 8, 16, 32, 64]
    ppls = [f(f"kmin2_{k}.json") if os.path.exists(os.path.join(RUNS, f"kmin2_{k}.json")) else f(f"kmin_{k}.json") for k in ks]
    plt.figure(figsize=(5.5, 3.8))
    plt.plot(ks, ppls, "o-", color="tab:purple", label="rms (bounded), no anneal")
    plt.scatter([64], [f("stochK64_s0.json")], color="tab:red", marker="X", s=120,
                zorder=5, label="max K=64 (diverge)")
    plt.axhline(f("dense_s0.json"), color="black", ls="--", label="dense")
    plt.xscale("log", base=2)
    plt.xticks(ks, [str(k) for k in ks])
    plt.xlabel("bitstream length K")
    plt.ylabel("held-out perplexity")
    plt.title("Bounded encoding: K=8 is enough")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "encoding_kmin.png"), dpi=150)
    plt.close()


def fig_placement():
    def f(p):
        return json.load(open(os.path.join(RUNS, p)))["final_val_ppl"]
    labels = ["first 4", "first 8", "last 4", "last 8", "spread 4", "spread 8"]
    vals = [f("place_first4.json"), f("place_first8.json"), f("place_last4.json"),
            f("place_last8.json"), f("stride6_K64.json"), f("stride3_K64.json")]
    colors = ["tab:red", "tab:red", "tab:green", "tab:green", "tab:olive", "tab:olive"]
    plt.figure(figsize=(6, 4))
    plt.bar(range(len(vals)), vals, color=colors)
    plt.axhline(f("dense_s0.json"), color="black", ls="--", label="dense")
    plt.yscale("log")
    plt.xticks(range(len(labels)), labels, rotation=25, ha="right", fontsize=8)
    plt.ylabel("held-out perplexity (log)")
    plt.title("Where noise hurts: first layers diverge, last tolerate it")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "placement.png"), dpi=150)
    plt.close()


def fig_scale15b():
    def f(p):
        return json.load(open(os.path.join(RUNS, p)))["final_val_ppl"]
    labels = ["dense\nLoRA", "spike\nLoRA", "stoch\nmax K=64", "stoch\nrms K=8"]
    vals = [f("b15_dense.json"), f("b15_spike.json"), f("b15_stoch_max.json"),
            f("b15_stoch_rms.json")]
    colors = ["black", "tab:green", "tab:red", "tab:purple"]
    plt.figure(figsize=(5.5, 4))
    plt.bar(range(len(vals)), vals, color=colors)
    for i, v in enumerate(vals):
        plt.text(i, v * 1.05, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    plt.yscale("log")
    plt.xticks(range(len(labels)), labels, fontsize=8)
    plt.ylabel("held-out perplexity (log)")
    plt.title("Qwen2.5-1.5B (LoRA): bounded encoding fixes it")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "scale15b.png"), dpi=150)
    plt.close()


def fig_inference():
    rms = json.load(open(os.path.join(RUNS, "infer_rmsK8.json")))
    mx = json.load(open(os.path.join(RUNS, "infer_stochA.json")))
    samples = [1, 4, 16, 64]
    plt.figure(figsize=(6.5, 4))
    plt.plot(samples[:3], [mx["K64_N1"], mx["K64_N4"], mx["K64_N16"]], "o-",
             color="tab:red", label="max K=64")
    plt.plot([1, 4, 16], [mx["K1024_N1"], mx["K1024_N4"], mx["K1024_N16"]], "s-",
             color="tab:orange", label="max K=1024")
    plt.plot(samples, [rms[f"K8_N{n}"] for n in samples], "^-",
             color="tab:purple", label="rms (bounded) K=8")
    plt.plot([1, 4, 16, 64], [rms["K64_N1"], rms["K64_N4"], rms["K64_N16"], rms["K64_N64"]], "v-",
             color="tab:blue", label="rms (bounded) K=64")
    plt.axhline(16.43, color="black", ls="--", label="dense")
    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xticks([1, 4, 16, 64], ["1", "4", "16", "64"])
    plt.xlabel("samples averaged at inference (N)")
    plt.ylabel("held-out perplexity (log)")
    plt.title("Inference cost: bounded vs max encoding")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "inference.png"), dpi=150)
    plt.close()


def fig_overfitting():
    plt.figure(figsize=(6, 4))
    for fname, label, color in [
        ("reg_dense.json", "dense", "black"),
        ("reg_stochA.json", "stochastic max, annealed", "tab:red"),
        ("reg_rmsK8.json", "stochastic rms K=8 (bounded)", "tab:purple"),
    ]:
        d = load(fname)
        steps = [h["step"] for h in d["history"]]
        ppl = [h["val_ppl"] for h in d["history"]]
        plt.plot(steps, ppl, "-", label=label, color=color)
    plt.xlabel("fine-tuning step (500K unique tokens, repeated)")
    plt.ylabel("held-out perplexity")
    plt.title("Overfitting regime: noise slows forgetting")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "overfitting.png"), dpi=150)
    plt.close()


def fig_anneal_dynamics():
    targets = [
        ("stochK64_lin64.json", "horizon 64", "tab:green"),
        ("stochK64_lin128.json", "horizon 128", "tab:olive"),
        ("stochK64_lin256.json", "horizon 256", "tab:blue"),
        ("stochK64_lin512.json", "horizon 512", "tab:orange"),
        ("stochK64_lin1024.json", "horizon 1024", "tab:red"),
    ]
    plt.figure(figsize=(6.5, 4))
    for fname, label, color in targets:
        path = os.path.join(RUNS, fname)
        if not os.path.exists(path):
            continue
        d = load(fname)
        steps = [h["step"] for h in d["history"]]
        ppl = [h["val_ppl"] for h in d["history"]]
        plt.plot(steps, ppl, "o-", ms=3, color=color, label=label)
    plt.axhline(16.02, color="black", ls="--", lw=0.8, label="init")
    plt.yscale("log")
    plt.xlabel("training step")
    plt.ylabel("val perplexity (log)")
    plt.title("All schedules blow up ~step 128; recovery iff noise already gone")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "anneal_dynamics.png"), dpi=150)
    plt.close()


def fig_tax():
    def g(p):
        return json.load(open(os.path.join(RUNS, p)))["final_val_ppl"]
    items = [
        ("Qwen2.5-0.5B\n(SiLU)", g("dense_s0.json"), g("spike_s0.json"), "tab:blue"),
        ("SmolLM2-360M\n(SiLU)", g("smollm/dense_s0.json"), g("smollm/spike_s0.json"), "tab:green"),
        ("GPT-2 124M\n(GELU)", g("gpt2_dense.json"), g("gpt2_spike.json"), "tab:orange"),
    ]
    taxes = [s / d for _, d, s, _ in items]
    plt.figure(figsize=(5.5, 3.8))
    plt.bar(range(len(items)), taxes, color=[c for *_, c in items])
    for i, t in enumerate(taxes):
        plt.text(i, t + 0.03, f"{t:.2f}x", ha="center", fontsize=9)
    plt.axhline(1.0, color="black", ls="--", lw=0.8)
    plt.xticks(range(len(items)), [n for n, *_ in items], fontsize=8)
    plt.ylabel("spiking PPL / dense PPL")
    plt.title("Spiking tax shrinks with the activation's negative lobe")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "tax_by_activation.png"), dpi=150)
    plt.close()


def fig_diffusion():
    def g(p):
        return json.load(open(os.path.join(RUNS, p)))
    d = g("mdlm_dense.json"); s = g("mdlm_spike.json")
    m = g("mdlm_maxK64.json"); r = g("mdlm_rmsK8.json")
    labels = ["dense", "spike", "stoch\nmax K=64", "stoch\nrms K=8"]
    vals = [d["val_nelbo"], s["val_nelbo"], m["val_nelbo"], r["val_nelbo"]]
    colors = ["black", "tab:green", "tab:red", "tab:purple"]
    plt.figure(figsize=(5.5, 4))
    plt.bar(range(4), vals, color=colors)
    for i, v in enumerate(vals):
        plt.text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=8)
    plt.axhline(d["val_nelbo"], color="black", ls="--", lw=0.8)
    plt.xticks(range(4), labels, fontsize=8)
    plt.ylabel("val diffusion NELBO")
    plt.title("MDLM-OWT (diffusion): bounded fixes it, unbounded still fails")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "diffusion.png"), dpi=150)
    plt.close()


def fig_snr():
    plt.figure(figsize=(5, 3.5))
    ks = sorted(SNR)
    mean = [sum(SNR[k]) / len(SNR[k]) for k in ks]
    lo = [min(SNR[k]) for k in ks]
    hi = [max(SNR[k]) for k in ks]
    plt.plot(ks, mean, marker="o", color="tab:purple")
    plt.fill_between(ks, lo, hi, color="tab:purple", alpha=0.2)
    plt.axhline(1.0, color="gray", linestyle=":", label="noise = signal")
    plt.xscale("log", base=2)
    plt.xticks(ks, [str(k) for k in ks])
    plt.xlabel("bitstream length K")
    plt.ylabel("signal / noise (std ratio)")
    plt.title("Injected stochastic noise vs K")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGS, "snr_vs_k.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    fig_training()
    fig_frontier()
    fig_convergence()
    fig_two_models()
    fig_k_stability()
    fig_schedule()
    fig_downstream()
    fig_scaling()
    fig_layers()
    fig_encoding()
    fig_encoding_kmin()
    fig_placement()
    fig_scale15b()
    fig_inference()
    fig_overfitting()
    fig_anneal_dynamics()
    fig_tax()
    fig_diffusion()
    fig_snr()
    print("wrote figures to", FIGS)
    print(os.listdir(FIGS))
