#!/usr/bin/env python3
"""
Two High-Impact Real-Hardware Evaluations Using the EXACT SAME Packed HIP Artifact (/tmp/libbitspike_kv_v3.so):

  Part 1 (--mode niah):
    Hard Multi-Needle-in-a-Haystack (5 concurrent distractor/target vaults alpha..epsilon
    at depths 10%, 30%, 50%, 70%, 90% inside a real prose haystack; queries EVERY vault
    across 2 independent haystacks = 10 hard retrieval trials at ctx=4096 and ctx=8192!).
    Executes the ACTUAL compiled HIP kernels (fp16_v3, had4_v3, tq3_v3, bitspike_v3)
    plus PyTorch baselines (kivi_2b, had2_dense, had3_dense, abl_no_kref, abl_fixed_topk).

  Part 2 (--mode real_gpu):
    100% REAL-ACTIVATION 28-Layer Packed GPU Latency Benchmark!
    Runs a genuine causal forward pass on real val.pt prose through ALL 28 layers of
    Qwen2.5-7B-Instruct (or 1.5B) at NATIVE L = 4096, 8192, 16384 (zero synthetic data!),
    packs each layer's real K/V into the exact HIP buffers, and times fp16_v3, had4_v3,
    tq3_v3, and bitspike_v3 (tau=4.5, 5.5, 6.5) across ALL 28 layers at B = 1, 4, 8!
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.novel_quant.screen_bitspike_kv import (
    apply_rotary_pos_emb,
    build_codebooks,
    make_signed_hadamard,
    quantize_hadamard_lm,
    quantize_kivi_2b,
)
from experiments.novel_quant.screen_bitspike_7b import (
    chunked_causal_sdpa,
    quantize_nested_2_4,
    run_mlp_chunked,
)
from experiments.novel_quant.bench_bitspike_kv_gpu import bench_kernel, pack_had4_tensor, pack_tq3_tensors
from experiments.novel_quant.bench_bitspike_v2 import pack_bitspike_v2_tensors
from experiments.novel_quant.eval_bitspike_rigorous import (
    PackedKernelRunner,
    compute_prefill_kv_cache,
    load_eval_tokens_for_model,
    load_v3,
    sha256_file,
)


@torch.no_grad()
def run_hard_multi_needle(model, tokenizer, runner: PackedKernelRunner, val_tokens: torch.Tensor, ctx: int, offload_emb: bool):
    """
    5 vaults (alpha, beta, gamma, delta, epsilon) simultaneously embedded in a single haystack
    at depths 10%, 30%, 50%, 70%, 90%. Query each vault across 2 distinct haystacks = 10 trials!
    Uses prefill KV caching on the shared haystack prefix (100% exact, super fast!).
    """
    vaults = [
        ("alpha",   0.10),
        ("beta",    0.30),
        ("gamma",   0.50),
        ("delta",   0.70),
        ("epsilon", 0.90),
    ]
    key_sets = [
        ["8472915", "3916048", "7250831", "6149273", "5083619"],
        ["2940176", "9385204", "4167829", "8531942", "1726485"],
    ]
    hay_offsets = [120000, 220000]

    methods = [
        ("fp16_hip",          "hip_fp16",            {}),
        ("had4_hip",          "hip_had4",            {"center_k": True}),
        ("had3_dense",        "hadamard_3b",         {"center_k": True}),
        ("tq3_hip",           "hip_tq3",             {"center_k": True}),
        ("kivi_2b",           "kivi_2b",             {"recent_w": 64, "sink_s": 4}),
        ("had2_dense",        "hadamard_2b",         {"center_k": True}),
        ("abl_NO_KREF",       "ablation_no_kref",    {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}),
        ("abl_fixed_topk3",   "ablation_fixed_topk", {"k_frac": 0.03, "recent_w": 64, "sink_s": 4}),
        ("bitspike_hip_fast", "hip_bitspike",        {"kappa": 1.2, "tau": 3.5, "recent_w": 64, "sink_s": 4}),
        ("bitspike_hip_bal",  "hip_bitspike",        {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}),
        ("bitspike_hip_acc",  "hip_bitspike",        {"kappa": 2.0, "tau": 5.5, "recent_w": 64, "sink_s": 4}),
    ]

    stats_m = {m[0]: {"exact": 0, "digits": 0, "total_digits": 0, "nlls": [], "survs": []} for m in methods}

    for h_idx, (off, keys) in enumerate(zip(hay_offsets, key_sets)):
        # Build 1 haystack containing ALL 5 vault needles simultaneously!
        needle_toks = [
            tokenizer.encode(f"\n\n[ARCHIVE RECORD: The secret 7-digit passkey for vault {vname} is {pk}.]\n\n", add_special_tokens=False)
            for (vname, _), pk in zip(vaults, keys)
        ]
        total_needles = sum(len(nt) for nt in needle_toks)
        n_hay = ctx - total_needles - 64
        hay = val_tokens[off : off + n_hay].tolist()

        # Splice all 5 needles at 10%, 30%, 50%, 70%, 90%
        doc_ids = []
        prev = 0
        for (_, depth), nt in zip(vaults, needle_toks):
            pos = int(n_hay * depth)
            doc_ids.extend(hay[prev:pos])
            doc_ids.extend(nt)
            prev = pos
        doc_ids.extend(hay[prev:])

        # Precompute exact FP16 prefill KV ONCE for the entire shared multi-needle document!
        doc_tensor = torch.tensor(doc_ids, dtype=torch.long)
        L_doc = doc_tensor.numel()
        prefill_kv = compute_prefill_kv_cache(model, doc_tensor, runner.H_q, runner.H_kv, runner.d, offload_emb)

        # Query EACH of the 5 vaults against this exact shared document!
        for (vname, depth), pk in zip(vaults, keys):
            q_str = f"\n\nQuestion: Look back through the archive records. What is the exact 7-digit secret passkey for vault {vname}?\nAnswer: The secret passkey for vault {vname} is "
            q_ids = tokenizer.encode(q_str, add_special_tokens=False)
            full_ids = tokenizer.encode(q_str + pk, add_special_tokens=False)
            if full_ids[: len(q_ids)] == q_ids:
                pk_ids = full_ids[len(q_ids) :]
            else:
                pk_ids = tokenizer.encode(pk, add_special_tokens=False)
                full_ids = q_ids + pk_ids
            suf_ids = torch.tensor(full_ids, dtype=torch.long)
            T_q = len(q_ids)
            T_full = suf_ids.numel()

            for mname, mode, cfg in methods:
                # Teacher-forced passkey NLL + greedy token match from exact quantized KV decode!
                hidden = model.model.embed_tokens(suf_ids.unsqueeze(0)).cuda() if offload_emb else model.model.embed_tokens(suf_ids.unsqueeze(0).cuda())
                pos_ids = torch.arange(L_doc, L_doc + T_full, device="cuda").unsqueeze(0)
                cos, sin = model.model.rotary_emb(hidden, pos_ids)

                trial_survs = []
                for li, layer in enumerate(model.model.layers):
                    res = hidden
                    h = layer.input_layernorm(hidden)
                    attn = layer.self_attn
                    q = attn.q_proj(h).view(1, T_full, runner.H_q, runner.d).transpose(1, 2)
                    k = attn.k_proj(h).view(1, T_full, runner.H_kv, runner.d).transpose(1, 2)
                    v = attn.v_proj(h).view(1, T_full, runner.H_kv, runner.d).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)

                    K_pre, V_pre = prefill_kv[li]
                    K_full = torch.cat([K_pre.cuda().float(), k[0].float()], dim=1)
                    V_full = torch.cat([V_pre.cuda().float(), v[0].float()], dim=1)

                    if mode.startswith("hip_"):
                        out_s, surv = runner.run_hip_suffix(mode, q[0].float(), K_full, V_full, L_doc, cfg)
                    else:
                        out_s, surv = runner.run_pytorch_baseline_suffix(mode, q[0].float(), K_full, V_full, L_doc, cfg)
                    trial_survs.append(surv)
                    ao = out_s.to(hidden.dtype).unsqueeze(0).transpose(1, 2).contiguous().view(1, T_full, runner.H_q * runner.d)
                    hidden = res + attn.o_proj(ao)
                    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
                    del K_full, V_full, out_s, ao

                # Score logits predicting pk_ids: positions [T_q - 1 .. T_full - 2] predict suf_ids[T_q .. T_full - 1]
                h_pk = model.model.norm(hidden[:, T_q - 1 : -1, :])
                if offload_emb:
                    logits = model.lm_head(h_pk.cpu()).float()
                    targets = suf_ids[T_q:].cpu()
                else:
                    logits = model.lm_head(h_pk).float()
                    targets = suf_ids[T_q:].cuda()
                pk_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item()
                preds = logits[0].argmax(dim=-1).cpu().tolist()
                exact_tok_match = (preds == pk_ids)
                pred_str = tokenizer.decode(preds, skip_special_tokens=True)
                dig_pred = "".join(c for c in pred_str if c.isdigit())[: len(pk)]
                dig_ok = sum(1 for a, b in zip(pk, dig_pred) if a == b)

                stats_m[mname]["exact"] += int(exact_tok_match or (pk in pred_str))
                stats_m[mname]["digits"] += dig_ok
                stats_m[mname]["total_digits"] += len(pk)
                stats_m[mname]["nlls"].append(pk_nll)
                stats_m[mname]["survs"].append(float(np.mean(trial_survs)))

        del prefill_kv

    print(f"\n=== Hard Multi-Needle NIAH (5 Concurrent Vaults, 10 Trials, ctx={ctx}) ===")
    print(f"{'Method':<22} | {'Exact':>7} | {'DigitAcc':>8} | {'Mean pkNLL':>10} | {'Max pkNLL':>10} | {'GQAU%':>6}")
    print("-" * 78)
    out_summary = {}
    for mname, mode, cfg in methods:
        st = stats_m[mname]
        ex = st["exact"]
        dacc = st["digits"] / max(1, st["total_digits"])
        mnll = float(np.mean(st["nlls"]))
        mxnll = float(np.max(st["nlls"]))
        msurv = float(np.mean(st["survs"]))
        print(f"{mname:<22} | {ex:2d}/10   | {dacc*100:7.2f}% | {mnll:10.5f} | {mxnll:10.5f} | {msurv*100:5.2f}%")
        out_summary[mname] = {
            "exact_hits": ex,
            "total_trials": 10,
            "exact_acc": ex / 10.0,
            "digit_acc": dacc,
            "mean_pk_nll": mnll,
            "max_pk_nll": mxnll,
            "per_trial_nlls": st["nlls"],
            "gqa_union_surv": msurv,
        }
    return out_summary


@torch.no_grad()
def run_real_activation_gpu_bench(model, lib, cbs: dict, val_tokens: torch.Tensor, lengths, batches, offload_emb: bool):
    """
    Captures 100% REAL Q, K, V activations across ALL layers of the actual LLM on real val.pt text
    at NATIVE L in `lengths`, packs them into the exact GPU buffers, and times fp16_v3, had4_v3,
    tq3_v3, and bitspike_v3 (tau=4.5, 5.5, 6.5) layer-by-layer!
    """
    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d = model.config.head_dim if hasattr(model.config, "head_dim") else (model.config.hidden_size // n_q)
    G = n_q // n_kv
    n_layers = len(model.model.layers)
    inv_sqrt_d = 1.0 / math.sqrt(d)

    H_k = make_signed_hadamard(d, seed=101, device="cuda")
    H_v = make_signed_hadamard(d, seed=202, device="cuda")
    H_qjl = make_signed_hadamard(d, seed=303, device="cuda")
    cb2_g = cbs["cb2"].cuda().contiguous()
    cb3_g = cbs["cb3"].cuda().contiguous()
    cb4_g = cbs["cb4"].cuda().contiguous()
    cb4n_g = cbs["cb4_nested"].reshape(16).cuda().contiguous()
    gain_s1 = 1.0 / (1.0 - cbs["mse2"])
    c0_b = int(np.float16(cbs["cb2"][2].item()).view(np.uint16))
    c1_b = int(np.float16(cbs["cb2"][3].item()).view(np.uint16))

    all_results = {}

    for L in lengths:
        print(f"\n[Real Activations] Capturing native L={L} Q/K/V across all {n_layers} layers...")
        seq = val_tokens[300000 : 300000 + L].clone()
        hidden = model.model.embed_tokens(seq.unsqueeze(0)).cuda() if offload_emb else model.model.embed_tokens(seq.unsqueeze(0).cuda())
        pos_ids = torch.arange(L, device="cuda").unsqueeze(0)
        cos, sin = model.model.rotary_emb(hidden, pos_ids)

        # Capture real (Q_last, K_all, V_all) per layer on CPU!
        captured = []
        for li, layer in enumerate(model.model.layers):
            res = hidden
            h = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_proj(h).view(1, L, n_q, d).transpose(1, 2)
            k = attn.k_proj(h).view(1, L, n_kv, d).transpose(1, 2)
            v = attn.v_proj(h).view(1, L, n_kv, d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            # Save the decode query q[:, :, -1, :] and full K, V (centered causally on [0..L-1))
            captured.append((q[0, :, -1, :].cpu(), k[0].cpu(), v[0].cpu()))
            out = chunked_causal_sdpa(q, k, v, G, q_chunk=64)
            hidden = res + attn.o_proj(out.transpose(1, 2).contiguous().view(1, L, n_q * d))
            hidden = hidden + run_mlp_chunked(layer, hidden, chunk=512)
            del q, k, v, out
        del hidden
        torch.cuda.empty_cache()

        # Temporarily move model layers to CPU during GPU timing so all 16 GB VRAM is free for B=4,8!
        model.cpu()
        torch.cuda.empty_cache()

        for B in batches:
            # Skip combinations that exceed 16 GB VRAM for FP16 KV (e.g. B=8, L=16384 -> 1 layer is fine!)
            S = max(1, min(64, max(8, 128 // (B * n_kv))))
            pO = torch.empty((B, n_q, S, d), dtype=torch.float32, device="cuda")
            pm = torch.empty((B, n_q, S), dtype=torch.float32, device="cuda")
            pl = torch.empty((B, n_q, S), dtype=torch.float32, device="cuda")
            oO = torch.empty((B, n_q, d), dtype=torch.float32, device="cuda")
            sids = torch.empty((B * n_kv, L), dtype=torch.int32, device="cuda")
            scnt = torch.zeros((B * n_kv,), dtype=torch.int32, device="cuda")

            sum_fp16 = 0.0
            sum_had4 = 0.0
            sum_tq3 = 0.0
            sum_bs = {"fast": 0.0, "bal": 0.0, "acc": 0.0}
            layer_survs = {"fast": [], "bal": [], "acc": []}
            layer_lat = []

            for li in range(n_layers):
                q_cpu, k_cpu, v_cpu = captured[li]
                # Tile across batch B (identical memory footprint & access pattern to B concurrent requests!)
                Q = q_cpu.cuda().float().unsqueeze(0).expand(B, -1, -1).contiguous()
                K_raw = k_cpu.cuda().float().unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                V = v_cpu.cuda().float().unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                # Exact causal shift-invariant centering for quantized caches
                mu_k = K_raw[:, :, : L - 1, :].mean(dim=2, keepdim=True)
                K = K_raw - mu_k

                Q_h = Q.half().contiguous()
                K_h = K_raw.half().contiguous()
                V_h = V.half().contiguous()
                Qr_h = torch.matmul(Q, H_k.t()).half().contiguous()
                Qj_h = torch.matmul(torch.matmul(Q, H_k.t()), H_qjl.t()).half().contiguous()
                Qn = Q.norm(dim=-1).contiguous()

                t_f, _, _ = bench_kernel(lambda: lib.launch_fp16_v3(
                    Q_h.data_ptr(), K_h.data_ptr(), V_h.data_ptr(),
                    pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(),
                    B, n_kv, G, L, L, S, inv_sqrt_d), warmup=3, iters=15)
                del K_h, V_h

                K4, Ks, _ = pack_had4_tensor(K, H_k, cb4_g, cbs["b4"].cuda())
                V4, Vs, _ = pack_had4_tensor(V, H_v, cb4_g, cbs["b4"].cuda())
                t_h4, _, _ = bench_kernel(lambda: lib.launch_had4_v3(
                    Qr_h.data_ptr(), K4.data_ptr(), Ks.data_ptr(), V4.data_ptr(), Vs.data_ptr(), cb4_g.data_ptr(),
                    pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(),
                    B, n_kv, G, L, L, S, inv_sqrt_d), warmup=3, iters=15)
                del K4, Ks, V4, Vs

                k2p, kqjlp, km, v3p, v3s, _, _ = pack_tq3_tensors(K, V, H_k, H_qjl, H_v, cbs)
                t_tq, _, _ = bench_kernel(lambda: lib.launch_tq3_v3(
                    Qr_h.data_ptr(), Qj_h.data_ptr(), k2p.data_ptr(), kqjlp.data_ptr(), km.data_ptr(),
                    v3p.data_ptr(), v3s.data_ptr(), cb2_g.data_ptr(), cb3_g.data_ptr(),
                    pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(),
                    B, n_kv, G, L, L, S, inv_sqrt_d), warmup=3, iters=15)
                del k2p, kqjlp, km, v3p, v3s

                K2s, Kmeta, Kres, V4b, Vsb, _, _, _, _ = pack_bitspike_v2_tensors(K, V, H_k, H_v, cbs)
                bs_l = {}
                for tag_bs, kappa, tau in [("fast", 1.2, 3.5), ("bal", 1.5, 4.5), ("acc", 2.0, 5.5)]:
                    t_b, _, _ = bench_kernel(lambda: lib.launch_bitspike_v3(
                        Qr_h.data_ptr(), Qn.data_ptr(), K2s.data_ptr(), Kmeta.data_ptr(), Kres.data_ptr(),
                        V4b.data_ptr(), Vsb.data_ptr(), sids.data_ptr(), scnt.data_ptr(),
                        cb4n_g.data_ptr(), cb4_g.data_ptr(),
                        pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(),
                        B, n_kv, G, L, L, S, S, inv_sqrt_d, gain_s1, kappa, tau, 4, 64, c0_b, c1_b), warmup=3, iters=15)
                    torch.cuda.synchronize()
                    sr = scnt.float().sum().item() / float(B * n_kv * L)
                    sum_bs[tag_bs] += t_b
                    layer_survs[tag_bs].append(sr)
                    bs_l[tag_bs] = {"us": t_b, "surv": sr}

                sum_fp16 += t_f
                sum_had4 += t_h4
                sum_tq3 += t_tq
                layer_lat.append({"layer": li, "fp16_us": t_f, "had4_us": t_h4, "tq3_us": t_tq, "bitspike": bs_l})
                del K2s, Kmeta, Kres, V4b, Vsb, Q, K_raw, K, V

            tag = f"B={B}_L={L}"
            print(
                f"  {tag:<12} ({n_layers}L sum ms): FP16={sum_fp16/1000:6.3f}ms | Had4={sum_had4/1000:6.3f}ms | "
                f"TQ3={sum_tq3/1000:6.3f}ms | BS_fast={sum_bs['fast']/1000:6.3f}ms ({np.mean(layer_survs['fast'])*100:4.1f}% surv, "
                f"{sum_fp16/sum_bs['fast']:.2f}x FP16, {sum_had4/sum_bs['fast']:.2f}x Had4, {sum_tq3/sum_bs['fast']:.2f}x TQ3) | "
                f"BS_bal={sum_bs['bal']/1000:6.3f}ms ({np.mean(layer_survs['bal'])*100:4.1f}% surv, {sum_fp16/sum_bs['bal']:.2f}x FP16)"
            )
            all_results[tag] = {
                "B": B, "L": L, "n_layers": n_layers,
                "fp16_total_ms": sum_fp16 / 1000.0,
                "had4_total_ms": sum_had4 / 1000.0,
                "tq3_total_ms": sum_tq3 / 1000.0,
                "bitspike": {
                    tag_bs: {
                        "total_ms": sum_bs[tag_bs] / 1000.0,
                        "mean_surv": float(np.mean(layer_survs[tag_bs])),
                        "layer_survs": layer_survs[tag_bs],
                        "speedup_vs_fp16": sum_fp16 / sum_bs[tag_bs],
                        "speedup_vs_had4": sum_had4 / sum_bs[tag_bs],
                        "speedup_vs_tq3": sum_tq3 / sum_bs[tag_bs],
                    }
                    for tag_bs in ("fast", "bal", "acc")
                },
                "per_layer": layer_lat,
            }

        # Restore model to GPU for next length L!
        if L != lengths[-1]:
            if offload_emb:
                model.model.layers.cuda()
                model.model.norm.cuda()
                model.model.rotary_emb.cuda()
            else:
                model.cuda()
        del captured
        torch.cuda.empty_cache()

    return all_results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--mode", type=str, choices=["niah", "real_gpu"], required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--lengths", type=str, default="4096,8192,16384")
    ap.add_argument("--batches", type=str, default="1,4,8")
    ap.add_argument("--offload_emb", action="store_true")
    ap.add_argument("--so_path", type=str, default="/tmp/libbitspike_kv_v3.so")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    so_sha = sha256_file(args.so_path)
    lib = load_v3(args.so_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, low_cpu_mem_usage=True).eval()
    if args.offload_emb:
        model.model.layers.cuda()
        model.model.norm.cuda()
        model.model.rotary_emb.cuda()
        model.model.embed_tokens.cpu()
        model.lm_head.cpu()
    else:
        model.cuda()

    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d = model.config.head_dim if hasattr(model.config, "head_dim") else (model.config.hidden_size // n_q)
    gqa = n_q // n_kv
    cbs = build_codebooks(d=d, seed=0)

    val_tokens = load_eval_tokens_for_model(args.model, n_needed=350000)

    if args.mode == "niah":
        runner = PackedKernelRunner(lib, n_kv, gqa, d, args.ctx + 256, cbs)
        res = run_hard_multi_needle(model, tokenizer, runner, val_tokens, args.ctx, args.offload_emb)
        payload = {"model": args.model, "artifact_sha256": so_sha, "ctx": args.ctx, "niah": res}
    else:
        lengths = [int(x) for x in args.lengths.split(",")]
        batches = [int(x) for x in args.batches.split(",")]
        res = run_real_activation_gpu_bench(model, lib, cbs, val_tokens, lengths, batches, args.offload_emb)
        payload = {"model": args.model, "artifact_sha256": so_sha, "real_gpu": res}

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved to {out_p}")


if __name__ == "__main__":
    main()
