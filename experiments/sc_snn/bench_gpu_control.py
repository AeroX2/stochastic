"""Decisive GPU Same-Code Integer Control & Dense FP16 Overhead Profiler (Claude C1 + Codex #1/#2).

Directly tests on AMD Radeon VII (gfx906):
  Part 1 — Single-layer N=1 microbench & SNR on real Qwen2.5-1.5B weights + 3B shape:
           Dense FP32 vs Dense FP16 vs HIP-Sobol (K=32, K=64) vs
           HIP-SameCode-Int (exact r_x * r_w on identical 1-byte W_codes!) vs
           HIP-W8A8 (standard uniform 1-byte INT8 in identical harness!).
  Part 2 — Full-model 28-layer Qwen2.5-1.5B end-to-end N=1 decode (median of 3 runs,
           true peak VRAM via max_memory_allocated) + per-module breakdown isolating
           why PyTorch Dense FP16 was slower than FP32 on gfx906!
  Part 3 — 65,536-token held-out PPL comparison on Qwen2.5-1.5B (all 196 linears).

Saves full JSON report to experiments/sc_snn/results/gpu_same_code_control.json.
"""

import gc
import json
import math
import os
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.hip_sobol import HipRankIntLinear, HipSobolLinear, HipW8A8Linear
from experiments.sc_snn.ops import get_transformer_blocks


def snr_val(y_approx: torch.Tensor, y_ref: torch.Tensor) -> float:
    sig = y_ref.float().pow(2).mean().sqrt().item()
    err = (y_approx.float() - y_ref.float()).pow(2).mean().sqrt().item()
    return round(sig / max(err, 1e-12), 2)


def time_fn_us(fn, warmup=15, iters=60):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / iters * 1e6, 2)


@torch.no_grad()
def part1_layer_control():
    print("\n=== PART 1: SINGLE-LAYER N=1 GPU CONTROL (SAME 1-BYTE WEIGHTS, SPEED + SNR) ===")
    out = {}
    # Load real layer-12 gate_proj & down_proj from cached Qwen2.5-1.5B + synthetic 3B gate_proj
    m15 = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", dtype=torch.float32).cuda().eval()
    l12 = m15.model.layers[12]
    # Get real activation vector x at layer 12 from ClimbMix val tokens
    val_toks = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt"))[:256].long().unsqueeze(0).cuda()
    captured = {}
    def hook_gate(_m, inp, _out): captured["gate_in"] = inp[0].detach().clone()
    def hook_down(_m, inp, _out): captured["down_in"] = inp[0].detach().clone()
    h1 = l12.mlp.gate_proj.register_forward_hook(hook_gate)
    h2 = l12.mlp.down_proj.register_forward_hook(hook_down)
    _ = m15(val_toks)
    h1.remove(); h2.remove()

    fixtures = [
        ("Qwen2.5-1.5B L12 gate_proj (real, 8960x1536)", l12.mlp.gate_proj, captured["gate_in"].reshape(-1, 1536)),
        ("Qwen2.5-1.5B L12 down_proj (real, 1536x8960)", l12.mlp.down_proj, captured["down_in"].reshape(-1, 8960)),
    ]
    # Also add Qwen2.5-3B gate_proj shape (11008x2048)
    lin3b = nn.Linear(2048, 11008, bias=False).cuda().float()
    x3b = torch.randn(64, 2048, device="cuda", dtype=torch.float32)
    fixtures.append(("Qwen2.5-3B gate_proj shape (11008x2048)", lin3b, x3b))

    for title, lin_fp32, X_batch in fixtures:
        lin_fp16 = nn.Linear(lin_fp32.in_features, lin_fp32.out_features, bias=(lin_fp32.bias is not None)).cuda().half()
        lin_fp16.weight.data.copy_(lin_fp32.weight.data.half())
        if lin_fp32.bias is not None:
            lin_fp16.bias.data.copy_(lin_fp32.bias.data.half())

        mods = {
            "Dense FP32 (2D)":      (lin_fp32, X_batch[:1], X_batch),
            "Dense FP16 (2D)":      (lin_fp16, X_batch[:1].half(), X_batch.half()),
            "Dense FP16 (3D 1x1xD)":(lin_fp16, X_batch[:1].half().unsqueeze(0), X_batch.half()),
            "HIP-Sobol K=32":       (HipSobolLinear(lin_fp16, K=32, seed=42), X_batch[:1].half(), X_batch.half()),
            "HIP-SameCode-Int K=32":(HipRankIntLinear(lin_fp16, K=32, seed=42), X_batch[:1].half(), X_batch.half()),
            "HIP-Sobol K=64":       (HipSobolLinear(lin_fp16, K=64, seed=42), X_batch[:1].half(), X_batch.half()),
            "HIP-SameCode-Int K=64":(HipRankIntLinear(lin_fp16, K=64, seed=42), X_batch[:1].half(), X_batch.half()),
            "HIP-W8A8 (1B int8)":   (HipW8A8Linear(lin_fp16, seed=42), X_batch[:1].half(), X_batch.half()),
        }
        y_ref = lin_fp32(X_batch)
        rows = {}
        print(f"\n  [{title}]")
        for name, (mod, x1, xb) in mods.items():
            us = time_fn_us(lambda m=mod, inp=x1: m(inp))
            # Compute SNR across all rows in xb (calling N=1 loop for exact N=1 kernel verification)
            y_out = torch.cat([mod(xb[i:i+1]) for i in range(min(32, xb.shape[0]))], dim=0)
            s = snr_val(y_out, y_ref[:y_out.shape[0]]) if "FP32" not in name else float("inf")
            rows[name] = {"us": us, "snr": s}
            print(f"    {name:24s} | {us:7.2f} us | SNR = {s if s != float('inf') else 'inf':>8}")
        out[title] = rows

    del m15, lin3b
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def part2_e2e_and_profile():
    print("\n=== PART 2: FULL 28-LAYER Qwen2.5-1.5B E2E DECODE + PROFILING ('FIND THE 31ms') ===")
    model_id = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = "Explain why stochastic computing uses 1-bit AND gates instead of floating-point multipliers:"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"].cuda()

    def replace_all(model, cls, **kwargs):
        for i, layer in enumerate(get_transformer_blocks(model)):
            for j, (parent, attr) in enumerate([
                (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj"),
                (layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
                (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
            ]):
                setattr(parent, attr, cls(getattr(parent, attr), block_size=128, rotate=True, seed=42 + i * 17 + j, **kwargs))

    def measure_model(model, n_new=96, reps=3):
        # Warmup
        _ = model.generate(prompt_ids, max_new_tokens=12, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        toks_list, pref_list, peak_list = [], [], []
        sample_ids = None
        for _ in range(reps):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            out = model(prompt_ids, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            t_pre = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            gen = [int(nxt.item())]
            for _ in range(n_new - 1):
                out = model(nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                gen.append(int(nxt.item()))
            torch.cuda.synchronize()
            t_dec = time.perf_counter() - t1
            toks_list.append((n_new - 1) / t_dec)
            pref_list.append(t_pre)
            peak_list.append(torch.cuda.max_memory_allocated() / 1e9)
            sample_ids = gen[:12]
        med_tps = round(statistics.median(toks_list), 2)
        return {
            "tok_per_s": med_tps,
            "ms_per_tok": round(1000.0 / med_tps, 2),
            "prefill_ms": round(statistics.median(pref_list), 2),
            "peak_vram_gb": round(max(peak_list), 2),
            "sample_text": tok.decode(sample_ids),
            "all_reps_tps": [round(x, 2) for x in toks_list],
        }

    # First: Detailed CUDA-event profiler on Dense FP16 vs Dense FP32 vs HIP-W8A8!
    profile = {}
    for prof_name, dt, mod_kind in [
        ("Dense FP32", torch.float32, "dense"),
        ("Dense FP16", torch.float16, "dense"),
        ("HIP-W8A8",   torch.float16, "w8a8"),
        ("HIP-Sobol32",torch.float16, "sobol32"),
    ]:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).cuda().eval()
        if mod_kind == "w8a8": replace_all(model, HipW8A8Linear)
        elif mod_kind == "sobol32": replace_all(model, HipSobolLinear, K=32)

        # Prefill once to create KV cache
        out = model(prompt_ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        # Warmup 5 steps
        for _ in range(5):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()

        # Hook GPU time of linears, lm_head, and attention using CUDA events!
        buckets = {"mlp_linears": 0.0, "attn_linears": 0.0, "lm_head": 0.0}
        events = []
        hooks = []
        def make_hooks(bname):
            def pre(_m, _inp):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                events.append((bname, ev, None))
            def post(_m, _inp, _out):
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                b, s, _ = events[-1]
                events[-1] = (b, s, ev)
            return pre, post

        for layer in get_transformer_blocks(model):
            for name in ("gate_proj", "up_proj", "down_proj"):
                pr, po = make_hooks("mlp_linears")
                m = getattr(layer.mlp, name)
                hooks.append(m.register_forward_pre_hook(pr))
                hooks.append(m.register_forward_hook(po))
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                pr, po = make_hooks("attn_linears")
                m = getattr(layer.self_attn, name)
                hooks.append(m.register_forward_pre_hook(pr))
                hooks.append(m.register_forward_hook(po))
        pr, po = make_hooks("lm_head")
        hooks.append(model.lm_head.register_forward_pre_hook(pr))
        hooks.append(model.lm_head.register_forward_hook(po))

        n_steps = 16
        t_wall0 = time.perf_counter()
        for _ in range(n_steps):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t_wall0) * 1000.0 / n_steps
        for b, s, e in events:
            if e is not None:
                buckets[b] += s.elapsed_time(e) / n_steps
        for h in hooks: h.remove()
        accounted = sum(buckets.values())
        profile[prof_name] = {
            "wall_ms_per_tok": round(wall_ms, 2),
            "mlp_linears_gpu_ms": round(buckets["mlp_linears"], 2),
            "attn_linears_gpu_ms": round(buckets["attn_linears"], 2),
            "lm_head_gpu_ms": round(buckets["lm_head"], 2),
            "other_attn_norm_dispatch_ms": round(wall_ms - accounted, 2),
        }
        print(f"  PROFILE {prof_name:12s} | wall={wall_ms:5.2f}ms | mlp_lin={buckets['mlp_linears']:5.2f}ms | "
              f"attn_lin={buckets['attn_linears']:5.2f}ms | lm_head={buckets['lm_head']:4.2f}ms | other={wall_ms-accounted:5.2f}ms")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Clean unhooked end-to-end timings across ALL 7 variants!
    variants = [
        ("Dense FP32",            torch.float32, "dense", 0),
        ("Dense FP16",            torch.float16, "dense", 0),
        ("HIP-Sobol K=32",        torch.float16, "sobol", 32),
        ("HIP-SameCode-Int K=32", torch.float16, "rank_int", 32),
        ("HIP-Sobol K=64",        torch.float16, "sobol", 64),
        ("HIP-SameCode-Int K=64", torch.float16, "rank_int", 64),
        ("HIP-W8A8 (1B int8)",    torch.float16, "w8a8", 0),
    ]
    e2e = {}
    print("\n  [Unhooked End-to-End 28-Layer Decode (median of 3 runs, 96 tokens)]")
    for name, dt, kind, K in variants:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).cuda().eval()
        if kind == "sobol": replace_all(model, HipSobolLinear, K=K)
        elif kind == "rank_int": replace_all(model, HipRankIntLinear, K=K)
        elif kind == "w8a8": replace_all(model, HipW8A8Linear)
        torch.cuda.empty_cache()
        r = measure_model(model, n_new=96, reps=3)
        e2e[name] = r
        print(f"    {name:24s} | {r['tok_per_s']:6.2f} tok/s ({r['ms_per_tok']:5.2f} ms) | "
              f"prefill={r['prefill_ms']:6.1f}ms | peak={r['peak_vram_gb']:4.2f}GB | '{r['sample_text']}'")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    return {"profile": profile, "e2e_1.5b": e2e}


@torch.no_grad()
def part3_large_ppl():
    print("\n=== PART 3: 65,536-TOKEN PPL CHECK ON Qwen2.5-1.5B (ALL 196 LINEARS) ===")
    model_id = "Qwen/Qwen2.5-1.5B"
    toks = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt"))
    seq_len = 1024
    n_seqs = 64  # 65,536 tokens!
    gen = torch.Generator().manual_seed(2026)
    starts = torch.randint(0, toks.numel() - seq_len - 1, (n_seqs,), generator=gen)
    batches = [toks[s:s + seq_len].long().unsqueeze(0) for s in starts]

    def replace_all(model, cls, **kwargs):
        for i, layer in enumerate(get_transformer_blocks(model)):
            for j, (parent, attr) in enumerate([
                (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj"),
                (layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
                (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
            ]):
                setattr(parent, attr, cls(getattr(parent, attr), block_size=128, rotate=True, seed=42 + i * 17 + j, **kwargs))

    def eval_ppl(model):
        tot_loss, tot_tok = 0.0, 0
        for x in batches:
            x = x.cuda()
            logits = model(x).logits[:, :-1, :].float()
            tgt = x[:, 1:]
            tot_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item()
            tot_tok += tgt.numel()
        return math.exp(tot_loss / tot_tok), tot_tok

    variants = [
        ("Dense FP16",            "dense", 0),
        ("HIP-W8A8 (1B int8)",    "w8a8", 0),
        ("HIP-SameCode-Int K=64", "rank_int", 64),
        ("HIP-Sobol K=64",        "sobol", 64),
        ("HIP-SameCode-Int K=32", "rank_int", 32),
        ("HIP-Sobol K=32",        "sobol", 32),
    ]
    out = {}
    dense_ppl = None
    for name, kind, K in variants:
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
        if kind == "sobol": replace_all(model, HipSobolLinear, K=K)
        elif kind == "rank_int": replace_all(model, HipRankIntLinear, K=K)
        elif kind == "w8a8": replace_all(model, HipW8A8Linear)
        ppl, ntok = eval_ppl(model)
        if dense_ppl is None: dense_ppl = ppl
        ratio = ppl / dense_ppl
        out[name] = {"ppl": round(ppl, 4), "ratio": round(ratio, 4), "tokens": ntok, "sec": round(time.time() - t0, 1)}
        print(f"  {name:24s} | PPL = {ppl:7.4f} (x{ratio:.4f}, {(ratio-1)*100:+6.2f}%) | {ntok:,} tok [{time.time()-t0:.1f}s]")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return out


def main():
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "part1_layers": part1_layer_control(),
        "part2_e2e_and_profile": part2_e2e_and_profile(),
        "part3_ppl_65k": part3_large_ppl(),
    }
    out_p = "experiments/sc_snn/results/gpu_same_code_control.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w") as fh:
        json.dump(res, fh, indent=2)
    print("\nDONE! Saved", out_p)


if __name__ == "__main__":
    main()
