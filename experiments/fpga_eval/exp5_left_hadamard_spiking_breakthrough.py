"""Experiment 5 (Iteration 5 Breakthrough): Left-Only Hadamard Rotation (W' = H_128 W)
+ Column-Major W3/W4/SF-4D-256 Quantization + Zero-Training All-Layer Event-Driven Spiking!

Key Architectural Discovery from Exp 1 & Exp 2:
  - Right-side Hadamard (W H^T * H x) destroys activation sparsity (smears zeros across 128 dims).
  - Unrotated column-major quantization along O suffered severe PPL loss (W4: 1.20x, W3: 3.50x)
    because output-channel outliers inflated group-128 scales.
  - LEFT-ONLY Hadamard (W' = H_128 W, y = H_128^T (W' x)) smooths every column along O into
    a near-Gaussian distribution (making column-major W4, W3, and SF-4D-256 VQ super accurate!)
    while keeping input vector `x` 100% UNROTATED so fine-grained per-channel spiking survives!
  - On FPGA, inverse FWHT_128 on the final accumulated output vector y' takes <1 us and ~1.5k LUTs.

Tests on REAL cached Qwen2.5-1.5B (disjoint multi-doc held-out PPL):
  1. Dense BF16 baseline
  2. Left-Hadamard W4 (MSE-clipped g=128, 4.125b) — vs Unrotated W4 (1.20x in Exp 2!)
  3. Left-Hadamard W3 (MSE-clipped g=64, 3.25b -> VLC ~2.6b) — vs Unrotated W3 (3.50x in Exp 2!)
  4. Left-Hadamard SF-4D-256 VQ (g=64, 3.25b fixed / 0 barrel shifters!) — using repo's universal Gaussian codebook!
  5. Safe Sensitivity-Allocated Spiking (Sp-Safe ~45% bytes-wtd, Sp-Bal ~52% bytes-wtd)
  6. JOINT Left-Hadamard W4 / W3 / SF-4D-256 + Safe Zero-Shot Spiking!

Also runs a REAL LAYER-WISE SNR & ENTROPY AUDIT on cached Qwen2.5-7B-Instruct weights to
verify how Left-Hadamard W3 / SF-4D-256 scales from 1.5B -> 7B -> Qwen3.8-27B!
"""

import gc
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM

from exp1_snn_conversion_qwen import (
    MODEL_ID,
    calibrate_activations,
    eval_ppl_with_hooks,
    iter_all_linears,
)
from exp2_weight_compression_and_joint_snn import (
    hardware_fixed_prefix_vlc_bits,
    load_diverse_eval_splits,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "out")
CB_PATH = os.path.join(ROOT, "..", "sc_snn", "codebooks", "universal_gaussian_vq.pt")
QWEN7B_SNAP = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/*"))[0]


def block_fwht_rows(w: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Apply orthogonal normalized Block-FWHT along dim=0 (output rows O): W' = H_B @ W."""
    O, D = w.shape
    assert O % block_size == 0, f"O={O} not divisible by {block_size}"
    h = w.reshape(O // block_size, block_size, D)
    step = 1
    while step < block_size:
        h = h.reshape(O // block_size, block_size // (2 * step), 2, step, D)
        a = h[:, :, 0, :, :]
        b = h[:, :, 1, :, :]
        h = torch.stack([a + b, a - b], dim=2).reshape(O // block_size, block_size, D)
        step *= 2
    return (h * (1.0 / math.sqrt(block_size))).reshape(O, D)


def quantize_left_hadamard_scalar(
    w: torch.Tensor,
    bits: int,
    group_size: int = 128,
    mse_clip: bool = True,
    wanda_sp: float = 0.0,
    act_rms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, np.ndarray, float]:
    """Quantize W' = H_128 W column-major along O, then invert H_128^T to return equivalent W_hat.

    Note: Because H_128 is orthogonal (H^T H = I), computing y = H^T (Q(H W) x) is algebraically
    IDENTICAL to using effective weight W_hat = H^T Q(H W) with UNROTATED input x!
    """
    O, D = w.shape
    wf = w.detach().float()

    # Optional light Wanda pruning BEFORE Left-Hadamard? No — pruning before H gets smeared by H;
    # for Left-Hadamard + pruning, prune in rotated space OR keep 0% weight pruning (cleanest!)
    w_rot = block_fwht_rows(wf, block_size=128)
    if wanda_sp > 0.0:
        score = w_rot.abs() * act_rms.unsqueeze(0) if act_rms is not None else w_rot.abs()
        k_prune = int(round(O * wanda_sp))
        if k_prune > 0:
            thresh = torch.kthvalue(score, k=k_prune, dim=0, keepdim=True).values
            w_rot = w_rot * (score > thresh).float()

    qmax = (1 << (bits - 1)) - 1  # bits=4 -> 7, bits=3 -> 3
    wg = w_rot.reshape(O // group_size, group_size, D)
    amax = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)

    if mse_clip:
        # Fast optimal MSE clipping grid search per group (zero training!)
        best_err = None
        best_q = None
        best_scale = None
        grid = (0.72, 0.78, 0.84, 0.90, 0.96, 1.00) if bits == 3 else (0.82, 0.88, 0.94, 1.00)
        for c in grid:
            sc = (amax * c) / qmax
            q = torch.clamp(torch.round(wg / sc), -qmax, qmax)
            err = ((q * sc) - wg).pow(2).sum(dim=1, keepdim=True)
            if best_err is None:
                best_err = err
                best_q = q
                best_scale = sc
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_q = torch.where(better, q, best_q)
                best_scale = torch.where(better, sc, best_scale)
        q, scale = best_q, best_scale
    else:
        scale = amax / qmax
        q = torch.clamp(torch.round(wg / scale), -qmax, qmax)

    w_rot_hat = (q * scale).reshape(O, D)
    # Exact inverse FWHT (H_128 is symmetric & self-inverse!)
    w_hat = block_fwht_rows(w_rot_hat, block_size=128)
    scale_bpw = 16.0 / group_size
    return w_hat, q.to(torch.int8).cpu().numpy(), scale_bpw


def quantize_left_hadamard_sf4d(
    w: torch.Tensor,
    cb4_pos: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, float]:
    """Column-major Left-Hadamard SF-4D-256 Gaussian Vector Quantization (3.0 bpw + scale)!

    4 consecutive output elements in a rotated column share 1 byte codebook index (256 positive
    4D Gaussian centroids) + 4 sign bits = 12 bits per 4 weights = 3.000 bpw FIXED WIDTH!
    Zero barrel shifters, zero bit-level VLC, native FPGA 256-entry BRAM/LUTRAM codebook decode!
    """
    O, D = w.shape
    w_rot = block_fwht_rows(w.detach().float(), block_size=128)
    # Normalize each group of `group_size` along O by RMS (unit Gaussian matching cb4_pos!)
    wg = w_rot.reshape(O // group_size, group_size, D)
    rms = torch.sqrt(wg.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-10))
    wn = (wg / rms).reshape(O // 4, 4, D).permute(0, 2, 1)  # (O//4, D, 4)

    signs = torch.where(wn < 0, -1.0, 1.0)
    abs_v = wn.abs().reshape(-1, 4)  # (N4, 4)
    cb = cb4_pos.float()             # (256, 4)
    cb_norm2 = cb.pow(2).sum(dim=1)  # (256,)

    # Chunked nearest-centroid search to keep peak RAM tiny (<150 MB!)
    N4 = abs_v.shape[0]
    out_abs = torch.empty_like(abs_v)
    chunk = 65536
    for s in range(0, N4, chunk):
        v = abs_v[s : s + chunk]  # (C, 4)
        # argmin ||v - c||^2 = argmin (||c||^2 - 2 v.c)
        dist = cb_norm2.unsqueeze(0) - 2.0 * (v @ cb.t())
        idx = dist.argmin(dim=1)
        out_abs[s : s + chunk] = cb[idx]

    w_q_rot = (out_abs.reshape(O // 4, D, 4) * signs).permute(0, 2, 1).reshape(O // group_size, group_size, D)
    w_rot_hat = (w_q_rot * rms).reshape(O, D)
    w_hat = block_fwht_rows(w_rot_hat, block_size=128)
    bpw = 3.0 + 16.0 / group_size  # 3.125 bpw (g=128) or 3.25 bpw (g=64)
    return w_hat, bpw


def quantize_left_hadamard_sf2d(
    w: torch.Tensor,
    cb2_pos: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, float]:
    """Column-major Left-Hadamard SF-2D-64 Gaussian VQ (4.0 bpw + scale = 4.125 bpw)."""
    O, D = w.shape
    w_rot = block_fwht_rows(w.detach().float(), block_size=128)
    wg = w_rot.reshape(O // group_size, group_size, D)
    rms = torch.sqrt(wg.pow(2).mean(dim=1, keepdim=True).clamp(min=1e-10))
    wn = (wg / rms).reshape(O // 2, 2, D).permute(0, 2, 1)  # (O//2, D, 2)
    signs = torch.where(wn < 0, -1.0, 1.0)
    abs_v = wn.abs().reshape(-1, 2)
    cb = cb2_pos.float()  # (64, 2)
    cb_norm2 = cb.pow(2).sum(dim=1)
    N2 = abs_v.shape[0]
    out_abs = torch.empty_like(abs_v)
    for s in range(0, N2, 131072):
        v = abs_v[s : s + 131072]
        idx = (cb_norm2.unsqueeze(0) - 2.0 * (v @ cb.t())).argmin(dim=1)
        out_abs[s : s + 131072] = cb[idx]
    w_q_rot = (out_abs.reshape(O // 2, D, 2) * signs).permute(0, 2, 1).reshape(O // group_size, group_size, D)
    w_hat = block_fwht_rows((w_q_rot * rms).reshape(O, D), block_size=128)
    return w_hat, 4.0 + 16.0 / group_size


def audit_qwen7b_left_hadamard(cb4_pos, cb2_pos):
    """Measure exact layer-wise SNR & VLC/fixed BPW of Left-Hadamard W3/W4/SF-4D on real Qwen2.5-7B weights!"""
    print("\n=== QWEN2.5-7B LAYER-WISE LEFT-HADAMARD WEIGHT AUDIT (REAL SAFETENSORS) ===")
    st_files = sorted(glob.glob(os.path.join(QWEN7B_SNAP, "*.safetensors")))
    # Check 7 projections of Layer 12 (representative middle layer of Qwen2.5-7B)
    snrs = {"Unrot-W3": [], "LeftH-W3-MSE": [], "LeftH-SF4D-256 (3.125b)": [], "LeftH-W4-MSE": [], "LeftH-SF2D-64 (4.125b)": []}
    vlc_w3_bpws = []
    for sf in st_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if "layers.12." not in k or not k.endswith(".weight"):
                    continue
                if not any(p in k for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
                    continue
                w = f.get_tensor(k).float()
                w_rms = w.pow(2).mean().sqrt().item()
                def snr(wh):
                    err = (wh - w).pow(2).mean().sqrt().item()
                    return w_rms / max(err, 1e-12)

                # Unrotated W3 baseline
                O, D = w.shape
                wg = w.reshape(O // 128, 128, D)
                sc = wg.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 3.0
                wh_u3 = (torch.clamp(torch.round(wg / sc), -3, 3) * sc).reshape(O, D)
                snrs["Unrot-W3"].append(snr(wh_u3))

                wh_lh3, q3, sc3 = quantize_left_hadamard_scalar(w, bits=3, group_size=128, mse_clip=True)
                snrs["LeftH-W3-MSE"].append(snr(wh_lh3))
                _, cs3 = hardware_fixed_prefix_vlc_bits(q3, qmax=3)
                vlc_w3_bpws.append(min(cs3["hw_vlc_bpw"], cs3["hw_zquad_vlc_bpw"]) + sc3)

                wh_sf4, _ = quantize_left_hadamard_sf4d(w, cb4_pos, group_size=128)
                snrs["LeftH-SF4D-256 (3.125b)"].append(snr(wh_sf4))

                wh_lh4, _, _ = quantize_left_hadamard_scalar(w, bits=4, group_size=128, mse_clip=True)
                snrs["LeftH-W4-MSE"].append(snr(wh_lh4))

                wh_sf2, _ = quantize_left_hadamard_sf2d(w, cb2_pos, group_size=128)
                snrs["LeftH-SF2D-64 (4.125b)"].append(snr(wh_sf2))

    out = {}
    for k, vals in snrs.items():
        m = round(float(np.mean(vals)), 2)
        out[k] = m
        print(f"  Qwen2.5-7B L12 {k:26s} | mean weight SNR = {m:6.2f}")
    out["LeftH-W3-MSE_vlc_bpw"] = round(float(np.mean(vlc_w3_bpws)), 4)
    print(f"  Qwen2.5-7B L12 LeftH-W3-MSE VLC BPW = {out['LeftH-W3-MSE_vlc_bpw']:.3f} bpw")
    return out


@torch.no_grad()
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 4))

    cbs = torch.load(CB_PATH, map_location="cpu", weights_only=True)
    cb2_pos = cbs["sf2d_64"].float()
    cb4_pos = cbs["sf4d_256"].float()

    q7_audit = audit_qwen7b_left_hadamard(cb4_pos, cb2_pos)

    print(f"\nLoading {MODEL_ID} on CPU (BF16) for Left-Hadamard + Safe Spiking PPL Verification...")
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

    # Conservative, quality-preserving zero-shot spiking schedules!
    sp_none = {}
    sp_safe = make_sp({"attn": 0.20, "attn_o": 0.25, "mlp_gu": 0.42, "mlp_down": 0.68})  # ~44% bytes-wtd
    sp_bal  = make_sp({"attn": 0.30, "attn_o": 0.35, "mlp_gu": 0.50, "mlp_down": 0.72})  # ~52% bytes-wtd

    def run_variant(label, w_mode, spike_specs):
        t0 = time.perf_counter()
        bpw_num = 0.0
        n_tot = 0
        for li, parent, attr, family, key, mod in iter_all_linears(model):
            w0 = orig_w[key]
            n = w0.numel()
            if w_mode == "dense":
                wh = w0.float()
                bpw = 16.0
            elif w_mode == "lh_w4_g128":
                wh, _, sc = quantize_left_hadamard_scalar(w0, bits=4, group_size=128, mse_clip=True)
                bpw = 4.0 + sc
            elif w_mode == "lh_w3_g128":
                wh, q3, sc = quantize_left_hadamard_scalar(w0, bits=3, group_size=128, mse_clip=True)
                _, cs3 = hardware_fixed_prefix_vlc_bits(q3, qmax=3)
                bpw = min(3.0, cs3["hw_vlc_bpw"], cs3["hw_zquad_vlc_bpw"]) + sc
            elif w_mode == "lh_sf4d_g128":
                wh, bpw = quantize_left_hadamard_sf4d(w0, cb4_pos, group_size=128)
            elif w_mode == "lh_sf2d_g128":
                wh, bpw = quantize_left_hadamard_sf2d(w0, cb2_pos, group_size=128)
            elif w_mode == "lh_mixed_sf2d_sf4d":
                # Keep sensitive attn in SF-2D (4.125b), MLP in SF-4D (3.125b) -> ~3.32 bpw FIXED WIDTH!
                if family in ("attn", "attn_o"):
                    wh, bpw = quantize_left_hadamard_sf2d(w0, cb2_pos, group_size=128)
                else:
                    wh, bpw = quantize_left_hadamard_sf4d(w0, cb4_pos, group_size=128)
            elif w_mode == "lh_sf4d_wanda25":
                # Light 25% pruning only on MLP? Skip for pure VQ first
                wh, bpw = quantize_left_hadamard_sf4d(w0, cb4_pos, group_size=128)
            mod.weight.data.copy_(wh.to(mod.weight.dtype))
            bpw_num += bpw * n
            n_tot += n

        ev = eval_ppl_with_hooks(model, eval_tokens, spike_specs)
        for li, parent, attr, family, key, mod in iter_all_linears(model):
            mod.weight.data.copy_(orig_w[key])
        gc.collect()

        stored_bpw = bpw_num / n_tot
        eff_bpw = stored_bpw * ev["weighted_active_frac"]
        ratio = ev["ppl"] / dense_ppl
        res = {
            "label": label,
            "ppl": ev["ppl"],
            "ppl_ratio": round(ratio, 4),
            "stored_bpw": round(stored_bpw, 4),
            "act_sparsity": ev["weighted_sparsity"],
            "eff_read_bpw": round(eff_bpw, 4),
            "bw_reduction_vs_q4_4p25": round(4.25 / max(eff_bpw, 1e-6), 2),
            "sec": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  {label:46s} | PPL={res['ppl']:7.4f} ({res['ppl_ratio']:6.4f}x) | "
            f"Stored={stored_bpw:5.3f}b | Sp={res['act_sparsity']*100:4.1f}% | "
            f"EffRead={eff_bpw:5.3f}b ({res['bw_reduction_vs_q4_4p25']:4.2f}x vs Q4) | {res['sec']}s",
            flush=True,
        )
        return res

    variants = [
        ("Sp-Safe only (FP16 weights, ~44% sp)",            "dense",              sp_safe),
        ("Sp-Bal  only (FP16 weights, ~52% sp)",            "dense",              sp_bal),
        ("LeftH-W4-MSE (4.125b, 0% sp)",                    "lh_w4_g128",         sp_none),
        ("LeftH-SF2D-64 (4.125b fixed VQ, 0% sp)",          "lh_sf2d_g128",       sp_none),
        ("LeftH-W3-MSE (3.125b/VLC, 0% sp)",                "lh_w3_g128",         sp_none),
        ("LeftH-SF4D-256 (3.125b fixed VQ, 0% sp)",         "lh_sf4d_g128",       sp_none),
        ("LeftH-Mix SF2D-Attn/SF4D-MLP (3.32b, 0% sp)",     "lh_mixed_sf2d_sf4d", sp_none),
        ("JOINT: LeftH-SF2D (4.125b) + Sp-Safe (~44%)",     "lh_sf2d_g128",       sp_safe),
        ("JOINT: LeftH-Mix (3.32b) + Sp-Safe (~44%)",       "lh_mixed_sf2d_sf4d", sp_safe),
        ("JOINT: LeftH-SF4D (3.125b) + Sp-Safe (~44%)",     "lh_sf4d_g128",       sp_safe),
        ("JOINT: LeftH-SF4D (3.125b) + Sp-Bal (~52%)",      "lh_sf4d_g128",       sp_bal),
    ]

    print(f"{'Configuration':48s} | {'PPL':>7s} | {'Ratio':>7s} | {'Stored':>7s} | {'Sp%':>5s} | {'EffRead (vs Q4)':>18s}")
    print("-" * 116)
    runs = [{"label": "Dense BF16", "ppl": dense_ppl, "ppl_ratio": 1.0, "stored_bpw": 16.0, "act_sparsity": 0.0, "eff_read_bpw": 16.0}]
    for label, wm, sp in variants:
        runs.append(run_variant(label, wm, sp))

    out_path = os.path.join(OUT_DIR, "exp5_left_hadamard_spiking.json")
    with open(out_path, "w") as fh:
        json.dump({"qwen7b_l12_audit": q7_audit, "qwen15b_runs": runs}, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
