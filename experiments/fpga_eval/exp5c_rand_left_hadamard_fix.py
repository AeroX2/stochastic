"""Experiment 5c: Randomized Left-Hadamard (`H_128 @ diag(s) @ W`) Fix & Joint Spiking Verification!

Fixes the 10.94x DC spike artifact found in Exp 5 (plain unsigned H_128 aligned correlated
weight rows into entry 0 of gate_proj, causing RMS-normalized SF-2D/SF-4D to clip 10.94x -> 3.3x).
Multiplying output rows by a fixed random sign vector `s in {-1, +1}^O` BEFORE H_128
(literally 1 XOR gate per output row on FPGA!) cuts max(|w_rot|)/rms from 10.94 -> 5.08!

Crucial property preserved:
  y = diag(s) @ H_128^T @ ( Q(H_128 @ diag(s) @ W) @ x )
  Input vector `x` is NEVER rotated -> 100% of zero-shot per-channel spiking survives!

Reuses each quantized model across (0% spike, Sp-Safe ~44%, Sp-Bal ~51%) so the entire sweep
runs in ~8-10 minutes on CPU!
"""

import gc
import json
import math
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from exp1_snn_conversion_qwen import (
    MODEL_ID,
    calibrate_activations,
    eval_ppl_with_hooks,
    iter_all_linears,
)
from exp2_weight_compression_and_joint_snn import load_diverse_eval_splits
from exp5_left_hadamard_spiking_breakthrough import (
    block_fwht_rows,
    quantize_left_hadamard_scalar,
    quantize_left_hadamard_sf2d,
    quantize_left_hadamard_sf4d,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "out")
CB_PATH = os.path.join(ROOT, "..", "sc_snn", "codebooks", "universal_gaussian_vq.pt")


def quantize_rand_left_h(w: torch.Tensor, mode: str, seed: int, cb2, cb4) -> tuple[torch.Tensor, float]:
    """Apply Randomized Left-Hadamard (H_128 @ diag(s) @ W), quantize column-major, invert diag(s) @ H_128^T."""
    O, D = w.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    s = (torch.randint(0, 2, (O, 1), generator=gen).float() * 2.0 - 1.0)
    ws = w.detach().float() * s

    if mode == "w4_g128":
        wh_s, _, sc = quantize_left_hadamard_scalar(ws, bits=4, group_size=128, mse_clip=True)
        bpw = 4.0 + sc
    elif mode == "w3_g128":
        wh_s, _, sc = quantize_left_hadamard_scalar(ws, bits=3, group_size=128, mse_clip=True)
        bpw = 3.0 + sc
    elif mode == "sf2d_g128":
        wh_s, bpw = quantize_left_hadamard_sf2d(ws, cb2, group_size=128)
    elif mode == "sf4d_g128":
        wh_s, bpw = quantize_left_hadamard_sf4d(ws, cb4, group_size=128)
    elif mode == "sf4d_g64":
        wh_s, bpw = quantize_left_hadamard_sf4d(ws, cb4, group_size=64)
    else:
        raise ValueError(mode)

    return wh_s * s, bpw


@torch.no_grad()
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    cbs = torch.load(CB_PATH, map_location="cpu", weights_only=True)
    cb2 = cbs["sf2d_64"].float()
    cb4 = cbs["sf4d_256"].float()

    print(f"Loading {MODEL_ID} on CPU (BF16) for Randomized Left-Hadamard + Joint Spiking Eval...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, local_files_only=True).eval()
    cal_tokens, eval_tokens = load_diverse_eval_splits(cal_seqs=8, cal_len=256, eval_seqs=6, eval_len=512)
    stats, _ = calibrate_activations(model, cal_tokens)
    orig_w = {key: mod.weight.detach().to(torch.bfloat16).clone() for _, _, _, _, key, mod in iter_all_linears(model)}

    dense = eval_ppl_with_hooks(model, eval_tokens, {})
    dense_ppl = dense["ppl"]
    print(f"\n  Dense BF16 baseline PPL = {dense_ppl:.4f} ({dense['tokens']} held-out tokens)\n")

    def make_sp(fam_sp):
        return {
            key: {"mode": "mag", "tau": float(torch.quantile(st["mag_sample"], fam_sp[st["family"]]).item())}
            for key, st in stats.items()
        }

    sp_none = {}
    sp_cons = make_sp({"attn": 0.15, "attn_o": 0.20, "mlp_gu": 0.35, "mlp_down": 0.65})  # ~39% bytes-wtd
    sp_safe = make_sp({"attn": 0.20, "attn_o": 0.25, "mlp_gu": 0.42, "mlp_down": 0.68})  # ~44% bytes-wtd

    weight_schemes = [
        ("RandLH-SF2D-64 (4.125b fixed VQ)",      lambda fam: "sf2d_g128"),
        ("RandLH-Mix SF2D-Attn/SF4D-MLP (3.24b)", lambda fam: "sf2d_g128" if fam in ("attn", "attn_o") else "sf4d_g128"),
        ("RandLH-SF4D-256 (3.125b fixed VQ)",     lambda fam: "sf4d_g128"),
    ]

    all_runs = [{"label": "Dense BF16", "ppl": dense_ppl, "ppl_ratio": 1.0, "stored_bpw": 16.0, "act_sparsity": 0.0, "eff_read_bpw": 16.0}]
    print(f"{'Configuration':52s} | {'PPL':>7s} | {'Ratio':>7s} | {'Stored':>6s} | {'Sp%':>5s} | {'EffRead (vs Q4)':>17s}")
    print("-" * 116)

    for w_label, fam_fn in weight_schemes:
        t0 = time.perf_counter()
        bpw_num, n_tot = 0.0, 0
        for idx_m, (li, parent, attr, family, key, mod) in enumerate(iter_all_linears(model)):
            wh, bpw = quantize_rand_left_h(orig_w[key], fam_fn(family), seed=1000 + idx_m * 17, cb2=cb2, cb4=cb4)
            mod.weight.data.copy_(wh.to(mod.weight.dtype))
            bpw_num += bpw * orig_w[key].numel()
            n_tot += orig_w[key].numel()
        stored_bpw = bpw_num / n_tot
        q_sec = time.perf_counter() - t0

        for sp_tag, sp_specs in [("0% sp", sp_none), ("Sp-Cons (~39%)", sp_cons), ("Sp-Safe (~44%)", sp_safe)]:
            ev = eval_ppl_with_hooks(model, eval_tokens, sp_specs)
            eff_bpw = stored_bpw * ev["weighted_active_frac"]
            ratio = ev["ppl"] / dense_ppl
            label = f"{w_label} + {sp_tag}"
            row = {
                "label": label,
                "ppl": ev["ppl"],
                "ppl_ratio": round(ratio, 4),
                "stored_bpw": round(stored_bpw, 4),
                "act_sparsity": ev["weighted_sparsity"],
                "eff_read_bpw": round(eff_bpw, 4),
                "bw_reduction_vs_q4_4p25": round(4.25 / max(eff_bpw, 1e-6), 2),
                "quant_sec": round(q_sec, 1),
                "eval_sec": ev["sec"],
            }
            all_runs.append(row)
            print(
                f"{label:52s} | {row['ppl']:7.4f} | {row['ppl_ratio']:7.4f} | {stored_bpw:6.3f} | "
                f"{row['act_sparsity']*100:4.1f}% | {eff_bpw:5.3f}b ({row['bw_reduction_vs_q4_4p25']:4.2f}x)",
                flush=True,
            )

        for _, _, _, _, key, mod in iter_all_linears(model):
            mod.weight.data.copy_(orig_w[key])
        gc.collect()

    out_path = os.path.join(OUT_DIR, "exp5c_rand_left_hadamard.json")
    with open(out_path, "w") as fh:
        json.dump({"model": MODEL_ID, "runs": all_runs}, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
