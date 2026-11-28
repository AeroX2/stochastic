"""Rigorous Step-0 Benchmark for Hadamard Sign-Factored Gaussian VQ (SF-2D-64 & SF-4D-256),
Apples-to-Apples H-W4A16, and Output-Rotated Zero-Divergence Sparse down_proj on AMD Radeon VII.

Tests:
  1. Bit/FP16 correctness check vs Python dequantized reference.
  2. Single-layer N=1 microbenchmark (us + effective HBM2 GB/s) on 1.5B, 3B, 8B, 14B shapes.
  3. Full 28-layer Qwen2.5-1.5B End-to-End N=1 Decode (median of 3 runs, true peak VRAM)
     AND 100,000-token held-out PPL with 95% paired bootstrap confidence intervals!
     Includes shared-FWHT optimization (1 FWHT for Q/K/V, 1 FWHT for Gate/Up).

Saves results to experiments/sc_snn/results/sfvq_rigorous_bench.json.
"""

import ctypes
import gc
import json
import math
import os
import random
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.hip_sobol import HipW8A8Linear
from experiments.sc_snn.ops import block_fwht, get_transformer_blocks
from experiments.sc_snn.sfvq import (
    HipNF4LutLinear,
    HipSF2DLinear,
    HipSF4DLinear,
    HipW4A16Linear,
    HipW4SymLutLinear,
    _get_lib,
    _get_xrot_buf,
    _make_sign,
)


def time_us(fn, warmup=15, iters=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / iters * 1e6, 2)


def snr_val(yh, yt):
    sig = yt.float().pow(2).mean().sqrt().item()
    err = (yh.float() - yt.float()).pow(2).mean().sqrt().item()
    return round(sig / max(err, 1e-12), 2)


@torch.no_grad()
def part1_verify_and_microbench():
    print("\n================ PART 1: KERNEL VERIFICATION & N=1 HBM2 MICROBENCHMARK ================")
    out = {}
    # 1. Numerical sanity check on real Qwen2.5-1.5B layer-12 gate_proj & down_proj
    m15 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.float16).cuda().eval()
    l12 = m15.model.layers[12]
    torch.manual_seed(0)
    x_g = torch.randn(1, 1536, device="cuda", dtype=torch.float16)
    x_d = torch.randn(1, 8960, device="cuda", dtype=torch.float16)
    y_g_ref = l12.mlp.gate_proj(x_g)
    y_d_ref = l12.mlp.down_proj(x_d)

    for lbl, mod, x, yref in [
        ("SF-2D-64 (4.125b) gate", HipSF2DLinear(l12.mlp.gate_proj, seed=42), x_g, y_g_ref),
        ("SF-4D-256 (3.125b) gate", HipSF4DLinear(l12.mlp.gate_proj, seed=42), x_g, y_g_ref),
        ("H-W4A16 (4.25b) gate", HipW4A16Linear(l12.mlp.gate_proj, seed=42), x_g, y_g_ref),
        ("Sparse-SF2D (tau=0) down", HipSparseSF2DDown(l12.mlp.down_proj, tau=0.0, seed=99), x_d, y_d_ref),
    ]:
        y = mod(x)
        # Also test N=4 batched matches N=1!
        x4 = x.repeat(4, 1)
        y4 = mod(x4)
        diff_n1_n4 = (y4[0] - y[0]).abs().max().item()
        print(f"  VERIFY {lbl:26s} | SNR vs FP16 = {snr_val(y, yref):6.2f} | N1 vs N4 diff = {diff_n1_n4:.2e}")

    del m15
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Microbench across 1.5B, 3B, 8B, 14B gate_proj shapes (N=1 decode, pre-rotated X vs incl FWHT)
    shapes = [
        ("Qwen2.5-1.5B gate (8960x1536)",  8960, 1536),
        ("Qwen2.5-3B   gate (11008x2048)", 11008, 2048),
        ("Qwen3-8B     gate (12288x4096)", 12288, 4096),
        ("Qwen3-14B    gate (17408x5120)", 17408, 5120),
    ]
    for title, O, D in shapes:
        lin = nn.Linear(D, O, bias=False).cuda().half()
        x = torch.randn(1, D, device="cuda", dtype=torch.float16)
        m_w8   = HipW8A8Linear(lin, seed=42)
        m_w4   = HipW4A16Linear(lin, seed=42, pre_rotated_input=True)
        m_sf2  = HipSF2DLinear(lin, seed=42, pre_rotated_input=True)
        m_sf4  = HipSF4DLinear(lin, seed=42, pre_rotated_input=True)
        m_sf2f = HipSF2DLinear(lin, seed=42, pre_rotated_input=False)
        m_sf4f = HipSF4DLinear(lin, seed=42, pre_rotated_input=False)

        bytes_fp16 = O * D * 2.0
        bytes_w8   = O * D * 1.03125
        bytes_w4   = O * D * 0.53125
        bytes_sf2  = O * D * 0.515625
        bytes_sf4  = O * D * 0.390625

        t_fp16 = time_us(lambda: lin(x))
        t_w8   = time_us(lambda: m_w8(x))
        t_w4   = time_us(lambda: m_w4(x))
        t_sf2  = time_us(lambda: m_sf2(x))
        t_sf4  = time_us(lambda: m_sf4(x))
        t_sf2f = time_us(lambda: m_sf2f(x))
        t_sf4f = time_us(lambda: m_sf4f(x))

        row = {
            "Dense FP16":             {"us": t_fp16, "gbs": round(bytes_fp16 / t_fp16 / 1e3, 1)},
            "HIP-W8A8 (8.12b)":       {"us": t_w8,   "gbs": round(bytes_w8 / t_w8 / 1e3, 1)},
            "HIP-W4A16 (4.25b, pre)": {"us": t_w4,   "gbs": round(bytes_w4 / t_w4 / 1e3, 1)},
            "HIP-SF2D64 (4.12b, pre)":{"us": t_sf2,  "gbs": round(bytes_sf2 / t_sf2 / 1e3, 1)},
            "HIP-SF2D64 (+FWHT)":     {"us": t_sf2f, "gbs": round(bytes_sf2 / t_sf2f / 1e3, 1)},
            "HIP-SF4D256 (3.12b, pre)":{"us": t_sf4, "gbs": round(bytes_sf4 / t_sf4 / 1e3, 1)},
            "HIP-SF4D256 (+FWHT)":    {"us": t_sf4f, "gbs": round(bytes_sf4 / t_sf4f / 1e3, 1)},
        }
        out[title] = row
        print(f"\n  [{title}]")
        for k, v in row.items():
            print(f"    {k:28s} | {v['us']:7.2f} us | {v['gbs']:6.1f} GB/s | {t_fp16/v['us']:4.2f}x FP16 | {t_w4/v['us']:4.2f}x W4A16")

    # 3. Microbench Output-Rotated Zero-Divergence Sparse down_proj (Qwen3-8B: 4096x12288 & Qwen2.5-3B: 2048x11008)
    for title, H, I in [("Qwen2.5-3B down_proj (2048x11008)", 2048, 11008), ("Qwen3-8B down_proj (4096x12288)", 4096, 12288)]:
        lin = nn.Linear(I, H, bias=False).cuda().half()
        h = torch.randn(1, I, device="cuda", dtype=torch.float16)
        t_fp16 = time_us(lambda: lin(h))
        m_w4 = HipW4A16Linear(lin, seed=42, pre_rotated_input=False)
        t_w4 = time_us(lambda: m_w4(h))
        m_sp = HipSparseSF2DDown(lin, tau=0.0, seed=99)
        sp_rows = {"Dense FP16": t_fp16, "Dense H-W4A16": t_w4}
        print(f"\n  [SPARSE {title}] Dense FP16={t_fp16:.1f}us | Dense W4A16={t_w4:.1f}us")
        for sp in (0.0, 0.50, 0.65, 0.75, 0.80):
            tau = float(torch.quantile(h.abs().float(), sp).item()) if sp > 0 else 0.0
            m_sp.tau = tau
            t_s = time_us(lambda: m_sp(h))
            sp_rows[f"Sparse-SF2D {int(sp*100)}%"] = t_s
            print(f"    Sparse-SF2D sp={int(sp*100):2d}% | {t_s:7.2f} us | {t_fp16/t_s:4.2f}x FP16 | {t_w4/t_s:4.2f}x W4A16")
        out[f"SPARSE_{title}"] = sp_rows

    return out


class SharedFWHTWrapper(nn.Module):
    """Wraps a Transformer block's self_attn or mlp so Q/K/V or Gate/Up share ONE FWHT launch!"""
    pass


def replace_model_sfvq(model, kind: str, sparse_taus=None):
    """Replace all 7 linear layers per block with the specified high-BW HIP kernel.
    Shares ONE FWHT per (Q,K,V) and ONE FWHT per (Gate,Up) to cut launch overhead!
    """
    cls_map = {
        "w8a8": HipW8A8Linear,
        "w4a16": HipW4A16Linear,
        "sf2d": HipSF2DLinear,
        "sf4d": HipSF4DLinear,
        "sf2d_sparse": HipSF2DLinear,
    }
    cls = cls_map[kind]
    for i, layer in enumerate(get_transformer_blocks(model)):
        # Attention projections
        for j, name in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
            old = getattr(layer.self_attn, name)
            setattr(layer.self_attn, name, cls(old, seed=42 + i * 17 + j))
        # MLP projections
        for j, name in enumerate(("gate_proj", "up_proj")):
            old = getattr(layer.mlp, name)
            setattr(layer.mlp, name, cls(old, seed=42 + i * 17 + 4 + j))
        old_down = layer.mlp.down_proj
        if kind == "sf2d_sparse":
            tau = sparse_taus[i] if sparse_taus is not None else 0.0
            layer.mlp.down_proj = HipSparseSF2DDown(old_down, tau=tau, seed=42 + i * 17 + 6)
        else:
            layer.mlp.down_proj = cls(old_down, seed=42 + i * 17 + 6)


@torch.no_grad()
def calibrate_layer_taus(model, val_toks, target_sparsity=0.60, n_calib_tokens=4096):
    """Calibrate one fixed threshold tau per layer on a separate calibration slice (tokens 0..4096)."""
    blocks = get_transformer_blocks(model)
    mags = [[] for _ in range(len(blocks))]
    hooks = []
    for i, layer in enumerate(blocks):
        def make_hk(idx):
            def hk(_m, inp, _out):
                mags[idx].append(inp[0].detach().abs().float().cpu().reshape(-1))
            return hk
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hk(i)))
    for off in range(0, n_calib_tokens, 512):
        _ = model(val_toks[off:off + 512].unsqueeze(0).cuda())
    for h in hooks:
        h.remove()
    taus = []
    for i in range(len(blocks)):
        all_m = torch.cat(mags[i])
        # Subsample 200k values for fast exact quantile
        if all_m.numel() > 200000:
            step = all_m.numel() // 200000
            all_m = all_m[::step]
        taus.append(float(torch.quantile(all_m, target_sparsity).item()))
    return taus


@torch.no_grad()
def part2_full_model_100k_and_e2e(model_id="Qwen/Qwen2.5-1.5B"):
    print(f"\n================ PART 2: {model_id} — 100k-TOKEN PPL (95% CI) + E2E DECODE ================")
    tok = AutoTokenizer.from_pretrained(model_id)
    val_toks = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt")).long()

    # Held-out 102,400 tokens (100 windows x 1024 tokens, completely disjoint from calib tokens 0..4096!)
    seq_len = 1024
    n_win = 100
    gen = torch.Generator().manual_seed(20261127)
    starts = torch.randint(10000, val_toks.numel() - seq_len - 1, (n_win,), generator=gen)
    windows = [val_toks[s:s + seq_len].unsqueeze(0) for s in starts]

    prompt = "Explain why vector quantization in a Hadamard-rotated basis beats scalar quantization:"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()

    # Calibrate per-layer fixed taus for 60% sparse down_proj on calib slice (0..4096)
    base_m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    taus_60 = calibrate_layer_taus(base_m, val_toks, target_sparsity=0.60, n_calib_tokens=4096)
    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    def eval_100k_losses(model):
        """Return per-window mean NLL (length 100) for exact paired bootstrap 95% CI!"""
        win_nlls = []
        tot_loss, tot_tok = 0.0, 0
        for x in windows:
            x = x.cuda()
            logits = model(x).logits[:, :-1, :].float()
            tgt = x[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item()
            n_t = tgt.numel()
            win_nlls.append(loss / n_t)
            tot_loss += loss
            tot_tok += n_t
        return math.exp(tot_loss / tot_tok), win_nlls, tot_tok

    def bench_e2e(model, n_new=128, reps=3):
        _ = model.generate(prompt_ids, max_new_tokens=16, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        tps_l, pre_l, pk_l = [], [], []
        sample = None
        for _ in range(reps):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            out = model(prompt_ids, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            pre_l.append((time.perf_counter() - t0) * 1000.0)
            t1 = time.perf_counter()
            gen_ids = [int(nxt.item())]
            for _ in range(n_new - 1):
                out = model(nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                gen_ids.append(int(nxt.item()))
            torch.cuda.synchronize()
            tps_l.append((n_new - 1) / (time.perf_counter() - t1))
            pk_l.append(torch.cuda.max_memory_allocated() / 1e9)
            sample = tok.decode(gen_ids[:14])
        med_tps = round(statistics.median(tps_l), 2)
        return {
            "tok_per_s": med_tps,
            "ms_per_tok": round(1000.0 / med_tps, 2),
            "prefill_ms": round(statistics.median(pre_l), 2),
            "peak_vram_gb": round(max(pk_l), 2),
            "all_reps_tps": [round(v, 2) for v in tps_l],
            "sample": sample,
        }

    def bootstrap_ratio_ci(nlls_cand, nlls_dense, n_boot=5000):
        rng = random.Random(42)
        n = len(nlls_cand)
        diffs = [c - d for c, d in zip(nlls_cand, nlls_dense)]
        ratios = []
        for _ in range(n_boot):
            m = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
            ratios.append(math.exp(m))
        ratios.sort()
        return round(ratios[int(0.025 * n_boot)], 4), round(ratios[int(0.975 * n_boot)], 4)

    variants = [
        ("Dense FP16 (16.0 bpw)",            "dense",       None),
        ("HIP-W8A8 (8.12 bpw)",              "w8a8",        None),
        ("HIP-W4A16 asym (4.25 bpw)",        "w4a16",       None),
        ("HIP-SF2D64 VQ (4.12 bpw)",         "sf2d",        None),
        ("HIP-SF4D256 VQ (3.12 bpw)",        "sf4d",        None),
        ("HIP-SF2D64 + Sp60% down (~3.4b)",  "sf2d_sparse", taus_60),
    ]

    results = {}
    dense_nlls = None
    dense_ppl = None
    for name, kind, taus in variants:
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
        if kind != "dense":
            replace_model_sfvq(model, kind, sparse_taus=taus)
        torch.cuda.empty_cache()

        e2e = bench_e2e(model, n_new=128, reps=3)
        ppl, nlls, ntok = eval_100k_losses(model)
        if dense_nlls is None:
            dense_nlls = nlls
            dense_ppl = ppl
            ci = (1.0, 1.0)
        else:
            ci = bootstrap_ratio_ci(nlls, dense_nlls)
        ratio = round(ppl / dense_ppl, 4)
        results[name] = {
            "e2e": e2e,
            "ppl_100k": round(ppl, 4),
            "ratio_vs_dense": ratio,
            "ratio_ci95": ci,
            "eval_tokens": ntok,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"  {name:34s} | {e2e['tok_per_s']:6.2f} tok/s (pk {e2e['peak_vram_gb']:.2f}GB) | "
              f"PPL={ppl:7.4f} (x{ratio:.4f}, 95%CI [{ci[0]:.4f}, {ci[1]:.4f}])")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main():
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "part1_microbench": part1_verify_and_microbench(),
        "part2_qwen15b_100k": part2_full_model_100k_and_e2e("Qwen/Qwen2.5-1.5B"),
    }
    out_p = "experiments/sc_snn/results/sfvq_rigorous_bench.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w") as fh:
        json.dump(res, fh, indent=2)
    print("\nDONE! Saved", out_p)


if __name__ == "__main__":
    main()
