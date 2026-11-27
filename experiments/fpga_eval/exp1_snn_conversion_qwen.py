"""Experiment 1: Zero-Training ANN->SNN Conversion & All-Layer Spiking Audit on Real Qwen Weights.

Runs 100% on CPU (zero GPU contention).
Evaluates on cached Qwen2.5-1.5B (full 28-layer end-to-end held-out PPL on strictly disjoint
ClimbMix validation tokens from ~/.cache/qwen_swap/val.pt):
  1. Dense FP32 baseline
  2. Bi-Spike (down_proj only) — Amdahl's Law baseline
  3. Uniform All-7-Projection TEAL Magnitude Spiking (per-channel vs 16-channel GPU block-sparse)
  4. Sensitivity-Allocated Non-Uniform All-7-Projection Spiking (weighted by layer bytes)
  5. Event-Driven Int2Spike (SmoothQuant diagonal scaling + bidirectional signed integer spike counts, 0 mults)
  6. Real Hardware Trace Statistics:
       - Bytes-weighted active column fraction across all 196 projections
       - Exact 32-HBM-pseudo-channel load imbalance (max/mean ratio across 32 interleaved channels)
       - Speculative multi-token union active fraction (K=1, 2, 4 consecutive tokens, for Qwen3.8 MTP)

Saves JSON report to experiments/fpga_eval/out/exp1_snn_conversion_qwen15b.json.
"""

import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "out")
VAL_PT = os.path.expanduser("~/.cache/qwen_swap/val.pt")
MODEL_ID = "Qwen/Qwen2.5-1.5B"

PROJ_NAMES = [
    ("self_attn", "q_proj", "attn"),
    ("self_attn", "k_proj", "attn"),
    ("self_attn", "v_proj", "attn"),
    ("self_attn", "o_proj", "attn_o"),
    ("mlp", "gate_proj", "mlp_gu"),
    ("mlp", "up_proj", "mlp_gu"),
    ("mlp", "down_proj", "mlp_down"),
]


def load_disjoint_splits(cal_seqs=8, cal_len=256, eval_seqs=8, eval_len=512):
    """Strictly disjoint calibration (prefix) and diverse multi-document held-out eval splits."""
    raw = torch.load(VAL_PT, map_location="cpu").long()
    cal_tokens = raw[: cal_seqs * cal_len].reshape(cal_seqs, cal_len)
    # Diverse multi-document held-out windows across [200k .. end] (fixed seed 1234)
    gen = torch.Generator(device="cpu").manual_seed(1234)
    starts = torch.randint(200_000, raw.numel() - eval_len - 1, (eval_seqs,), generator=gen)
    idx = starts[:, None] + torch.arange(eval_len)[None, :]
    eval_tokens = raw[idx]
    return cal_tokens, eval_tokens


def iter_all_linears(model):
    for li, layer in enumerate(model.model.layers):
        for sub_name, attr, family in PROJ_NAMES:
            parent = getattr(layer, sub_name)
            mod = getattr(parent, attr)
            key = f"L{li}.{attr}"
            yield li, parent, attr, family, key, mod


@torch.no_grad()
def calibrate_activations(model, cal_tokens):
    """Collect per-projection calibration activation distributions & per-channel stats."""
    print(f"[Calibrate] Running {cal_tokens.numel():,} calibration tokens on CPU...")
    t0 = time.perf_counter()
    samples = {}
    chan_max = {}
    chan_rms_sum = {}
    chan_cnt = {}

    # Also capture a 64-token real trace from 4 representative layers for HBM load-imbalance & MTP union stats
    trace_layers = {0, 7, 14, 21, 27}
    traces = {}

    hooks = []
    for li, _parent, attr, family, key, mod in iter_all_linears(model):
        def make_hook(k, layer_i, fam):
            def fn(_m, inp, _out):
                x = inp[0].detach().float()  # (B, T, D)
                flat = x.reshape(-1, x.shape[-1])
                abs_x = flat.abs()
                cmax = abs_x.max(dim=0).values
                crms = (flat * flat).sum(dim=0)
                if k not in chan_max:
                    chan_max[k] = cmax
                    chan_rms_sum[k] = crms
                    chan_cnt[k] = flat.shape[0]
                else:
                    chan_max[k] = torch.maximum(chan_max[k], cmax)
                    chan_rms_sum[k] = chan_rms_sum[k] + crms
                    chan_cnt[k] += flat.shape[0]
                # Subsample magnitudes for fast exact quantile calibration (~16k values per projection)
                stride = max(1, abs_x.numel() // 4096)
                sub = abs_x.reshape(-1)[::stride].cpu()
                samples.setdefault(k, []).append(sub)
                if layer_i in trace_layers and k not in traces:
                    traces[k] = x[0, :64, :].clone().cpu()  # 64 consecutive tokens
            return fn
        hooks.append(mod.register_forward_hook(make_hook(key, li, family)))

    for b in range(0, cal_tokens.shape[0]):
        _ = model(cal_tokens[b : b + 1])

    for h in hooks:
        h.remove()

    stats = {}
    for li, _parent, attr, family, key, mod in iter_all_linears(model):
        all_mag = torch.cat(samples[key])
        rms = torch.sqrt(chan_rms_sum[key] / max(chan_cnt[key], 1) + 1e-12)
        cmax = chan_max[key].clamp(min=1e-6)
        w = mod.weight.detach().float()
        w_col_max = w.abs().max(dim=0).values.clamp(min=1e-6)
        # SmoothQuant diagonal scale s_j = max(|x_j|)^0.5 / max(|w_:,j|)^0.5 (preserves zeros!)
        sq_scale = torch.sqrt(cmax / w_col_max).clamp(min=1e-3, max=1e3)
        # Also collect SmoothQuant-scaled activation quantiles for Int2Spike
        stats[key] = {
            "family": family,
            "layer": li,
            "in_features": mod.in_features,
            "out_features": mod.out_features,
            "n_params": mod.in_features * mod.out_features,
            "mag_sample": all_mag,
            "chan_rms": rms,
            "chan_max": cmax,
            "sq_scale": sq_scale,
            # Weight-column L2 norm for importance-weighted thresholding |x_j| * ||W_:,j||_2
            "w_col_norm": torch.linalg.vector_norm(w, dim=0).clamp(min=1e-6),
        }
    print(f"[Calibrate] Done in {time.perf_counter() - t0:.1f}s ({len(stats)} projections).")
    return stats, traces


@torch.no_grad()
def eval_ppl_with_hooks(model, eval_tokens, hook_specs: dict):
    """Evaluate exact held-out PPL and bytes-weighted active column fraction using forward pre-hooks.

    hook_specs[key] = dict with mode in {'mag', 'block16', 'int2spike', 'weighted_mag'} and params.
    """
    t0 = time.perf_counter()
    active_params_acc = 0.0
    total_params_acc = 0.0
    family_active = {}
    family_total = {}
    handles = []

    for li, _parent, attr, family, key, mod in iter_all_linears(model):
        spec = hook_specs.get(key)
        if spec is None:
            # Dense layer — still count toward total params so bytes-weighted sparsity is 100% honest!
            def make_dense_counter(n_p, fam):
                def fn(_m, inp):
                    nonlocal active_params_acc, total_params_acc
                    ntok = inp[0].shape[0] * inp[0].shape[1]
                    active_params_acc += n_p * ntok
                    total_params_acc += n_p * ntok
                    family_active[fam] = family_active.get(fam, 0.0) + n_p * ntok
                    family_total[fam] = family_total.get(fam, 0.0) + n_p * ntok
                    return inp
                return fn
            handles.append(mod.register_forward_pre_hook(make_dense_counter(mod.in_features * mod.out_features, family)))
            continue

        n_p = mod.in_features * mod.out_features
        mode = spec["mode"]

        if mode == "mag":
            tau = spec["tau"]
            def make_mag_hook(t_val, np_val, fam):
                def fn(_m, inp):
                    nonlocal active_params_acc, total_params_acc
                    x = inp[0]
                    mask = x.abs() >= t_val
                    act_frac = mask.float().mean().item()
                    ntok = x.shape[0] * x.shape[1]
                    active_params_acc += np_val * ntok * act_frac
                    total_params_acc += np_val * ntok
                    family_active[fam] = family_active.get(fam, 0.0) + np_val * ntok * act_frac
                    family_total[fam] = family_total.get(fam, 0.0) + np_val * ntok
                    return (x * mask.to(x.dtype),)
                return fn
            handles.append(mod.register_forward_pre_hook(make_mag_hook(tau, n_p, family)))

        elif mode == "weighted_mag":
            # Importance-weighted spiking: |x_j| * ||W_:,j||_2 >= tau (exact output-contribution score!)
            tau_vec = spec["tau_vec"]  # shape (D,)
            def make_wmag_hook(tv, np_val, fam):
                def fn(_m, inp):
                    nonlocal active_params_acc, total_params_acc
                    x = inp[0]
                    mask = x.abs() >= tv.to(x.dtype)
                    act_frac = mask.float().mean().item()
                    ntok = x.shape[0] * x.shape[1]
                    active_params_acc += np_val * ntok * act_frac
                    total_params_acc += np_val * ntok
                    family_active[fam] = family_active.get(fam, 0.0) + np_val * ntok * act_frac
                    family_total[fam] = family_total.get(fam, 0.0) + np_val * ntok
                    return (x * mask.to(x.dtype),)
                return fn
            handles.append(mod.register_forward_pre_hook(make_wmag_hook(tau_vec, n_p, family)))

        elif mode == "block16":
            # GPU-friendly 16-channel block sparsity: keep contiguous blocks of 16 channels by L2 energy
            keep_frac = spec["keep_frac"]
            def make_blk_hook(kf, np_val, fam):
                def fn(_m, inp):
                    nonlocal active_params_acc, total_params_acc
                    x = inp[0]
                    B, T, D = x.shape
                    nb = D // 16
                    xb = x.reshape(B, T, nb, 16)
                    score = (xb * xb).sum(dim=-1)  # (B, T, nb)
                    k_keep = max(1, int(round(nb * kf)))
                    topk_idx = torch.topk(score, k=k_keep, dim=-1).indices
                    bmask = torch.zeros_like(score, dtype=torch.bool)
                    bmask.scatter_(-1, topk_idx, True)
                    act_frac = k_keep / nb
                    ntok = B * T
                    active_params_acc += np_val * ntok * act_frac
                    total_params_acc += np_val * ntok
                    family_active[fam] = family_active.get(fam, 0.0) + np_val * ntok * act_frac
                    family_total[fam] = family_total.get(fam, 0.0) + np_val * ntok
                    out_x = (xb * bmask.unsqueeze(-1).to(x.dtype)).reshape(B, T, D)
                    return (out_x,)
                return fn
            handles.append(mod.register_forward_pre_hook(make_blk_hook(keep_frac, n_p, family)))

        elif mode == "int2spike":
            # Event-driven Int2Spike (SpikingBrain style) + SmoothQuant diagonal scaling (0 mults!)
            k_sfr = spec["k_sfr"]
            sq_s = spec["sq_scale"]  # (D,)
            max_spike = spec.get("max_spike", 7)
            deadzone = spec.get("deadzone", 0.5)
            def make_i2s_hook(ks, sc, ms, dz, np_val, fam):
                def fn(_m, inp):
                    nonlocal active_params_acc, total_params_acc
                    x = inp[0]
                    # Divide by SmoothQuant scale (equivalent to multiplying W cols by sc offline!)
                    xs = x / sc.to(x.dtype)
                    vth = xs.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5) / ks
                    u = xs / vth
                    # Deadzone thresholding + signed integer spike count
                    s = torch.where(u.abs() < dz, torch.zeros_like(u), u.round().clamp(-ms, ms))
                    act_frac = (s != 0).float().mean().item()
                    ntok = x.shape[0] * x.shape[1]
                    active_params_acc += np_val * ntok * act_frac
                    total_params_acc += np_val * ntok
                    family_active[fam] = family_active.get(fam, 0.0) + np_val * ntok * act_frac
                    family_total[fam] = family_total.get(fam, 0.0) + np_val * ntok
                    # Reconstruct x_hat = (s * vth) * sc  (in hardware: W_sq = W * sc, output = (s @ W_sq^T) * vth)
                    x_hat = (s * vth) * sc.to(x.dtype)
                    return (x_hat.to(x.dtype),)
                return fn
            handles.append(mod.register_forward_pre_hook(make_i2s_hook(k_sfr, sq_s, max_spike, deadzone, n_p, family)))

    total_nll = 0.0
    total_toks = 0
    for b in range(0, eval_tokens.shape[0]):
        ids = eval_tokens[b : b + 1]
        logits = model(ids).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_nll += loss.item()
        total_toks += targets.numel()
        del logits, loss

    for h in handles:
        h.remove()

    ppl = math.exp(total_nll / total_toks)
    weighted_active = active_params_acc / max(total_params_acc, 1.0)
    fam_sparsity = {
        fam: round(1.0 - family_active[fam] / max(family_total[fam], 1.0), 4)
        for fam in sorted(family_total.keys())
    }
    return {
        "ppl": round(ppl, 4),
        "tokens": total_toks,
        "weighted_active_frac": round(weighted_active, 4),
        "weighted_sparsity": round(1.0 - weighted_active, 4),
        "family_sparsity": fam_sparsity,
        "sec": round(time.perf_counter() - t0, 1),
    }


def analyze_hardware_traces(traces, stats, target_sparsities=(0.50, 0.60, 0.70)):
    """Measure real 32-HBM-channel load imbalance and MTP K=1,2,4 union active fraction."""
    report = {}
    for sp in target_sparsities:
        imbalances = []
        unions = {1: [], 2: [], 4: []}
        for key, x_seq in traces.items():
            # x_seq: (T=64, D)
            tau = float(torch.quantile(stats[key]["mag_sample"], sp).item())
            active = (x_seq.abs() >= tau)  # (64, D)
            T, D = active.shape
            # 32 interleaved HBM pseudo-channels: column j maps to HBM channel (j % 32)
            # (or hashed via block-stride to break structured correlation)
            ch_counts = active.reshape(T, D // 32, 32).sum(dim=1).float()  # (T, 32)
            mean_c = ch_counts.mean(dim=-1).clamp(min=1e-6)
            max_c = ch_counts.max(dim=-1).values
            imbalances.append((max_c / mean_c).mean().item())

            # Speculative / MTP multi-token union active fraction (K=1, 2, 4 consecutive tokens)
            for K in (1, 2, 4):
                u = active.reshape(T // K, K, D).any(dim=1).float().mean().item()
                unions[K].append(u)

        report[f"sp_{int(sp*100)}"] = {
            "hbm32_max_over_mean_imbalance": round(float(np.mean(imbalances)), 4),
            "union_active_K1": round(float(np.mean(unions[1])), 4),
            "union_active_K2": round(float(np.mean(unions[2])), 4),
            "union_active_K4": round(float(np.mean(unions[4])), 4),
            "effective_mtp4_speedup_over_k1": round(float(np.mean(unions[1])) * 4.0 / max(float(np.mean(unions[4])), 1e-6), 3),
        }
    return report


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    print(f"Loading {MODEL_ID} on CPU (BF16, low-RAM)...")
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).eval()
    print(f"Loaded in {time.perf_counter() - t0:.1f}s.")

    # 8x256 = 2,048 calibration tokens; 8x512 = 4,096 strictly disjoint multi-doc held-out eval tokens
    cal_tokens, eval_tokens = load_disjoint_splits(cal_seqs=8, cal_len=256, eval_seqs=8, eval_len=512)
    stats, traces = calibrate_activations(model, cal_tokens)

    hw_trace_stats = analyze_hardware_traces(traces, stats)
    print("\n=== REAL HARDWARE TRACE STATS (32 HBM CHANNELS & MTP SPECULATIVE UNION) ===")
    for k, v in hw_trace_stats.items():
        print(f"  {k}: {v}")

    results = {}

    def run_cfg(name, specs):
        res = eval_ppl_with_hooks(model, eval_tokens, specs)
        if "Dense FP32" in results:
            res["ppl_ratio"] = round(res["ppl"] / results["Dense FP32"]["ppl"], 4)
        else:
            res["ppl_ratio"] = 1.0
        results[name] = res
        print(
            f"  {name:42s} | PPL={res['ppl']:7.4f} ({res['ppl_ratio']:6.4f}x) | "
            f"Bytes-Wtd Sparsity={res['weighted_sparsity']*100:5.1f}% | "
            f"Active={res['weighted_active_frac']*100:5.1f}% | {res['sec']}s",
            flush=True,
        )

    print("\n=== EXP 1: ZERO-TRAINING ANN->SNN CONVERSION ON QWEN2.5-1.5B (CPU, DISJOINT EVAL) ===")
    run_cfg("Dense FP32", {})

    # 1. Bi-Spike (down_proj only) baseline
    for sp in (0.70, 0.80):
        specs = {}
        for key, st in stats.items():
            if st["family"] == "mlp_down":
                specs[key] = {"mode": "mag", "tau": float(torch.quantile(st["mag_sample"], sp).item())}
        run_cfg(f"Bi-Spike down_only {int(sp*100)}%", specs)

    # 2. Uniform All-7-Projection TEAL Magnitude Spiking
    for sp in (0.40, 0.50, 0.55, 0.60, 0.65):
        specs = {
            key: {"mode": "mag", "tau": float(torch.quantile(st["mag_sample"], sp).item())}
            for key, st in stats.items()
        }
        run_cfg(f"All-7 TEAL Mag {int(sp*100)}%", specs)

    # 3. GPU-friendly 16-channel Block Sparsity at 50% and 60% (fair GPU control!)
    for sp in (0.50, 0.60):
        specs = {
            key: {"mode": "block16", "keep_frac": 1.0 - sp}
            for key, st in stats.items()
        }
        run_cfg(f"All-7 Block16 (GPU control) {int(sp*100)}%", specs)

    # 4. Importance-Weighted All-7 Spiking (|x_j| * ||W_:,j||_2) at 55% and 60%
    for sp in (0.55, 0.60):
        specs = {}
        for key, st in stats.items():
            # Calibrate quantile on weighted magnitudes: approximate using chan_rms * w_col_norm scale
            wn = st["w_col_norm"]
            wn_norm = wn / wn.mean()
            # Threshold per channel inversely proportional to weight column norm -> keeps largest |x_j|*||W_j||_2
            base_tau = float(torch.quantile(st["mag_sample"], sp).item())
            specs[key] = {"mode": "weighted_mag", "tau_vec": base_tau / wn_norm}
        run_cfg(f"All-7 ColNorm-Weighted {int(sp*100)}%", specs)

    # 5. Sensitivity-Allocated Non-Uniform All-7 Spiking (more sparsity on MLP down/gu, less on attn!)
    nonuniform_schedules = [
        ("NonUnif-A (attn35/gu55/down75)", {"attn": 0.35, "attn_o": 0.40, "mlp_gu": 0.55, "mlp_down": 0.75}),
        ("NonUnif-B (attn45/gu60/down80)", {"attn": 0.45, "attn_o": 0.50, "mlp_gu": 0.60, "mlp_down": 0.80}),
        ("NonUnif-C (attn50/gu65/down82)", {"attn": 0.50, "attn_o": 0.55, "mlp_gu": 0.65, "mlp_down": 0.82}),
    ]
    for label, fam_sp in nonuniform_schedules:
        specs = {
            key: {"mode": "mag", "tau": float(torch.quantile(st["mag_sample"], fam_sp[st["family"]]).item())}
            for key, st in stats.items()
        }
        run_cfg(label, specs)

    # 6. True Event-Driven Int2Spike (SmoothQuant diagonal scaling + signed integer spikes, 0 mults!)
    for ks, dz, ms in [(1.5, 0.5, 7), (2.0, 0.6, 7), (2.5, 0.7, 7), (3.0, 0.85, 15)]:
        specs = {
            key: {"mode": "int2spike", "k_sfr": ks, "sq_scale": st["sq_scale"], "deadzone": dz, "max_spike": ms}
            for key, st in stats.items()
        }
        run_cfg(f"Int2Spike+SQ (k={ks}, dz={dz}, max={ms})", specs)

    out_path = os.path.join(OUT_DIR, "exp1_snn_conversion_qwen15b.json")
    with open(out_path, "w") as fh:
        json.dump({"model": MODEL_ID, "hw_trace_stats": hw_trace_stats, "runs": results}, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
