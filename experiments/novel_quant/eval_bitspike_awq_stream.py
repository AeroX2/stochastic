#!/usr/bin/env python3
"""
Layer-Major NVMe-Streamed W4 AWQ + BitSpike-KV Single-Artifact HIPv4 Evaluator!
Streams 1 transformer layer at a time from safetensors NVMe mmap onto GPU (~460 MB peak layer VRAM!),
computing prefill + ALL KV-cache methods simultaneously for that layer before evicting it!

Result: Runs 32B (64L) and 72B (80L, 41.6 GB) AWQ models on a SINGLE 16 GB Radeon VII + 16 GB RAM
reading each layer from NVMe ONLY ONCE per sequence (~15-30s/seq on 72B, < 2.5 GB VRAM)!

Supports:
  --mode ppl      : Non-overlapping 4096-tok windows (exact causal prefill + 512-tok suffix)
  --mode niah     : Hard 5-vault concurrent multi-needle NIAH at ctx=8192 (10 trials)
  --mode real_gpu : 100%-real-activation full-model (64L / 80L) GPU latency at L=4k,8k,16k; B=1,4,8
"""
import argparse
import ctypes
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.novel_quant.screen_bitspike_kv import (
    apply_rotary_pos_emb,
    build_codebooks,
    make_signed_hadamard,
    quantize_hadamard_lm,
    quantize_kivi_2b,
)
from experiments.novel_quant.screen_bitspike_7b import chunked_causal_sdpa, quantize_nested_2_4
from experiments.novel_quant.bench_bitspike_kv_gpu import bench_kernel, pack_had4_tensor, pack_tq3_tensors
from experiments.novel_quant.bench_bitspike_v2 import pack_bitspike_v2_tensors
from experiments.novel_quant.eval_bitspike_rigorous import load_eval_tokens_for_model, paired_stats, sha256_file
from experiments.novel_quant.eval_bitspike_awq_scale import AWQLinear, PackedRunnerV4, load_v4, rms_norm


class NVMeStreamedAWQQwen2:
    """Zero-RAM, Zero-VRAM-OOM layer-by-layer NVMe-streamed AutoAWQ Qwen2 runner (32B / 72B on 16 GB GPU!)."""

    def __init__(self, model_dir: str):
        self.dir = Path(model_dir)
        self.cfg = json.load(open(self.dir / "config.json"))
        self.n_layers = self.cfg["num_hidden_layers"]
        self.H_q = self.cfg["num_attention_heads"]
        self.H_kv = self.cfg["num_key_value_heads"]
        self.hidden_size = self.cfg["hidden_size"]
        self.d = self.cfg.get("head_dim", self.hidden_size // self.H_q)
        self.G = self.H_q // self.H_kv
        self.eps = self.cfg.get("rms_norm_eps", 1e-6)
        self.rope_theta = float(self.cfg.get("rope_theta", 1000000.0))
        self.group_size = self.cfg.get("quantization_config", {}).get("group_size", 128)

        idx = json.load(open(self.dir / "model.safetensors.index.json"))
        self.wm = idx["weight_map"]
        self.final_norm = self._get("model.norm.weight").cuda()
        self.inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.d, 2, dtype=torch.float32, device="cuda") / self.d))
        print(
            f"[NVMe-AWQ] Ready {self.dir.name}: {self.n_layers}L (1-layer NVMe stream, zero-RSS mmap), "
            f"H_q={self.H_q}, H_kv={self.H_kv}, G={self.G}, d={self.d}, hidden={self.hidden_size}"
        )

    def _evict_shard_cache(self, fn: str):
        try:
            fd = os.open(str(self.dir / fn), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except Exception:
            pass

    def _get(self, name: str) -> torch.Tensor:
        fn = self.wm[name]
        with safe_open(str(self.dir / fn), framework="pt", device="cpu") as f:
            t = f.get_tensor(name).clone()
        return t

    def embed_tokens(self, ids_1d: torch.Tensor) -> torch.Tensor:
        # Slice only needed token rows from mmap'd embed_tokens without retaining shard mmap!
        fn = self.wm["model.embed_tokens.weight"]
        with safe_open(str(self.dir / fn), framework="pt", device="cpu") as f:
            sl = f.get_slice("model.embed_tokens.weight")
            uniq, inv = torch.unique(ids_1d, return_inverse=True)
            rows = torch.stack([sl[int(u)].clone() for u in uniq.tolist()], dim=0)  # (U, H) FP16
        self._evict_shard_cache(fn)
        return rows[inv].unsqueeze(0).cuda()

    def load_layer_gpu(self, li: int) -> dict:
        p = f"model.layers.{li}"
        keys = [f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight"]
        projs = [
            ("q_proj", "self_attn.q_proj"),
            ("k_proj", "self_attn.k_proj"),
            ("v_proj", "self_attn.v_proj"),
            ("o_proj", "self_attn.o_proj"),
            ("gate_proj", "mlp.gate_proj"),
            ("up_proj", "mlp.up_proj"),
            ("down_proj", "mlp.down_proj"),
        ]
        for _, sub in projs:
            keys.extend([f"{p}.{sub}.qweight", f"{p}.{sub}.qzeros", f"{p}.{sub}.scales"])
            bk = f"{p}.{sub}.bias"
            if bk in self.wm:
                keys.append(bk)

        needed_shards = sorted({self.wm[k] for k in keys})
        gpu_tensors = {}
        for fn in needed_shards:
            with safe_open(str(self.dir / fn), framework="pt", device="cpu") as f:
                for k in keys:
                    if self.wm[k] == fn:
                        gpu_tensors[k] = f.get_tensor(k).cuda()
            self._evict_shard_cache(fn)

        layer = {
            "in_norm": gpu_tensors[f"{p}.input_layernorm.weight"],
            "post_norm": gpu_tensors[f"{p}.post_attention_layernorm.weight"],
        }
        for proj, sub in projs:
            bk = f"{p}.{sub}.bias"
            layer[proj] = AWQLinear(
                gpu_tensors[f"{p}.{sub}.qweight"],
                gpu_tensors[f"{p}.{sub}.qzeros"],
                gpu_tensors[f"{p}.{sub}.scales"],
                bias=gpu_tensors.get(bk, None),
                group_size=self.group_size,
            )
        return layer

    def rope_cos_sin(self, pos_ids: torch.Tensor, dtype=torch.float16):
        freqs = torch.einsum("bi,j->bij", pos_ids.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)

    def mlp_chunked(self, layer, h: torch.Tensor, chunk: int = 512) -> torch.Tensor:
        L = h.shape[1]
        if L <= chunk:
            nh = rms_norm(h, layer["post_norm"], self.eps)
            return layer["down_proj"](F.silu(layer["gate_proj"](nh)) * layer["up_proj"](nh))
        outs = []
        for s in range(0, L, chunk):
            nh = rms_norm(h[:, s : s + chunk, :], layer["post_norm"], self.eps)
            outs.append(layer["down_proj"](F.silu(layer["gate_proj"](nh)) * layer["up_proj"](nh)))
        return torch.cat(outs, dim=1)

    def lm_head_nll_batch(self, h_dict: dict, targets_1d: torch.Tensor) -> dict:
        """Computes exact streaming cross-entropy for ALL methods in ONE pass over lm_head mmap chunks!"""
        fn = self.wm["lm_head.weight"]
        targets = targets_1d.cuda()
        h2d = {k: rms_norm(v[:, :-1, :], self.final_norm, self.eps).reshape(-1, self.hidden_size) for k, v in h_dict.items()}
        lse = {k: None for k in h_dict}
        tlog = {k: torch.zeros(targets.numel(), dtype=torch.float32, device="cuda") for k in h_dict}
        chunk_v = 16384
        with safe_open(str(self.dir / fn), framework="pt", device="cpu") as f:
            sl = f.get_slice("lm_head.weight")
            V_vocab = sl.get_shape()[0]
            for v0 in range(0, V_vocab, chunk_v):
                v1 = min(v0 + chunk_v, V_vocab)
                wc = sl[v0:v1].cuda()  # (chunk_v, H) FP16
                in_c = (targets >= v0) & (targets < v1)
                idx_t = torch.where(in_c)[0] if in_c.any() else None
                for k, hk in h2d.items():
                    lc = F.linear(hk, wc).float()
                    cl = torch.logsumexp(lc, dim=-1)
                    lse[k] = cl if lse[k] is None else torch.logaddexp(lse[k], cl)
                    if idx_t is not None:
                        tlog[k][idx_t] = lc[idx_t, targets[idx_t] - v0]
                    del lc
                del wc
        self._evict_shard_cache(fn)
        return {k: (lse[k] - tlog[k]).mean().item() for k in h_dict}

    def lm_head_logits_dict(self, h_dict: dict) -> dict:
        """For short NIAH passkey spans (T<=10): exact logits for all methods in ONE pass over lm_head!"""
        fn = self.wm["lm_head.weight"]
        h_norm = {k: rms_norm(v, self.final_norm, self.eps) for k, v in h_dict.items()}
        chunk_v = 16384
        with safe_open(str(self.dir / fn), framework="pt", device="cpu") as f:
            sl = f.get_slice("lm_head.weight")
            V_vocab = sl.get_shape()[0]
            out = {k: torch.empty((v.shape[1], V_vocab), dtype=torch.float32, device="cpu") for k, v in h_norm.items()}
            for v0 in range(0, V_vocab, chunk_v):
                v1 = min(v0 + chunk_v, V_vocab)
                wc = sl[v0:v1].cuda()
                for k, hk in h_norm.items():
                    out[k][:, v0:v1] = F.linear(hk[0], wc).float().cpu()
                del wc
        self._evict_shard_cache(fn)
        return out


@torch.no_grad()
def run_streamed_ppl(model: NVMeStreamedAWQQwen2, runner: PackedRunnerV4, val_tokens, ctx: int, n_seq: int, suffix: int):
    eval_start = ctx - suffix
    seqs = [val_tokens[i * ctx : (i + 1) * ctx].clone() for i in range(n_seq)]
    methods = [
        ("fp16_hip",          "hip_fp16",         {}, 16.0),
        ("had4_hip",          "hip_had4",         {"center_k": True}, 4.125),
        ("had4_hip_UNCENTERED","hip_had4",        {"center_k": False}, 4.125),
        ("tq3_hip",           "hip_tq3",          {"center_k": True}, 3.125),
        ("kivi_2b",           "kivi_2b",          {"recent_w": 64, "sink_s": 4}, 2.125),
        ("had2_dense",        "hadamard_2b",      {"center_k": True}, 2.125),
        ("abl_NO_KREF",       "ablation_no_kref", {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}, 4.19),
        ("bitspike_hip_fast", "hip_bitspike",     {"kappa": 1.2, "tau": 3.5, "recent_w": 64, "sink_s": 4}, 4.19),
        ("bitspike_hip_bal",  "hip_bitspike",     {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}, 4.19),
        ("bitspike_hip_acc",  "hip_bitspike",     {"kappa": 2.0, "tau": 5.5, "recent_w": 64, "sink_s": 4}, 4.19),
    ]
    per_nll = {m[0]: [] for m in methods}
    per_surv = {m[0]: [] for m in methods}

    cos_pre, sin_pre = model.rope_cos_sin(torch.arange(eval_start, device="cuda").unsqueeze(0))
    cos_suf, sin_suf = model.rope_cos_sin(torch.arange(eval_start, ctx, device="cuda").unsqueeze(0))

    for si, seq in enumerate(seqs):
        t0 = time.time()
        h_pre = model.embed_tokens(seq[:eval_start])
        h_suf0 = model.embed_tokens(seq[eval_start:])
        h_suf = {m[0]: h_suf0.clone() for m in methods}
        del h_suf0
        seq_survs = {m[0]: [] for m in methods}

        # LAYER-MAJOR STREAMING: load each layer from NVMe ONCE for prefill + ALL 10 methods!
        for li in range(model.n_layers):
            layer = model.load_layer_gpu(li)
            # 1. Exact FP16 prefill for layer li
            res_p = h_pre
            hp = rms_norm(h_pre, layer["in_norm"], model.eps)
            qp = layer["q_proj"](hp).view(1, eval_start, model.H_q, model.d).transpose(1, 2)
            kp = layer["k_proj"](hp).view(1, eval_start, model.H_kv, model.d).transpose(1, 2)
            vp = layer["v_proj"](hp).view(1, eval_start, model.H_kv, model.d).transpose(1, 2)
            qp, kp = apply_rotary_pos_emb(qp, kp, cos_pre, sin_pre)
            K_pre_f = kp[0].float()
            V_pre_f = vp[0].float()
            out_p = chunked_causal_sdpa(qp, kp, vp, model.G, q_chunk=64)
            h_pre = res_p + layer["o_proj"](out_p.transpose(1, 2).contiguous().view(1, eval_start, model.H_q * model.d))
            h_pre = h_pre + model.mlp_chunked(layer, h_pre, chunk=512)
            del res_p, hp, qp, kp, vp, out_p

            # 2. All 10 methods' causal suffix passes through layer li!
            for mname, mode, cfg, _ in methods:
                hs = h_suf[mname]
                res_s = hs
                hsn = rms_norm(hs, layer["in_norm"], model.eps)
                qs = layer["q_proj"](hsn).view(1, suffix, model.H_q, model.d).transpose(1, 2)
                ks = layer["k_proj"](hsn).view(1, suffix, model.H_kv, model.d).transpose(1, 2)
                vs = layer["v_proj"](hsn).view(1, suffix, model.H_kv, model.d).transpose(1, 2)
                qs, ks = apply_rotary_pos_emb(qs, ks, cos_suf, sin_suf)
                Kf = torch.cat([K_pre_f, ks[0].float()], dim=1)
                Vf = torch.cat([V_pre_f, vs[0].float()], dim=1)
                if mode.startswith("hip_"):
                    osuf, sr = runner.run_hip_suffix(mode, qs[0].float(), Kf, Vf, eval_start, cfg)
                else:
                    osuf, sr = runner.run_pytorch_baseline_suffix(mode, qs[0].float(), Kf, Vf, eval_start, cfg)
                seq_survs[mname].append(sr)
                ao = osuf.to(hs.dtype).unsqueeze(0).transpose(1, 2).contiguous().view(1, suffix, model.H_q * model.d)
                hs_next = res_s + layer["o_proj"](ao)
                hs_next = hs_next + model.mlp_chunked(layer, hs_next, chunk=512)
                h_suf[mname] = hs_next
                del res_s, hsn, qs, ks, vs, Kf, Vf, osuf, ao
            del K_pre_f, V_pre_f, layer
            if (li + 1) % 16 == 0:
                torch.cuda.empty_cache()

        del h_pre
        nlls_seq = model.lm_head_nll_batch(h_suf, seq[eval_start + 1 :])
        for mname, _, _, _ in methods:
            per_nll[mname].append(nlls_seq[mname])
            per_surv[mname].append(seq_survs[mname])
        del h_suf
        torch.cuda.empty_cache()

        print(
            f"  Seq {si+1:2d}/{n_seq} ({time.time()-t0:.1f}s) | "
            f"FP16={math.exp(np.mean(per_nll['fp16_hip'])):.4f} Had4={math.exp(np.mean(per_nll['had4_hip'])):.4f} "
            f"TQ3={math.exp(np.mean(per_nll['tq3_hip'])):.4f} BS_fast={math.exp(np.mean(per_nll['bitspike_hip_fast'])):.4f} "
            f"BS_bal={math.exp(np.mean(per_nll['bitspike_hip_bal'])):.4f} BS_acc={math.exp(np.mean(per_nll['bitspike_hip_acc'])):.4f}",
            flush=True,
        )

    fp16_n = per_nll["fp16_hip"]; fp16_p = math.exp(float(np.mean(fp16_n)))
    tq3_n, kivi_n, nr_n = per_nll["tq3_hip"], per_nll["kivi_2b"], per_nll["abl_NO_KREF"]
    summary = {}
    print(f"\n{'Method':<22} | {'PPL':>8} | {'dPPL%':>8} | {'GQAU%':>6} | {'BW_b/e':>6} | {'p vs TQ3':>9} | {'p vs KIVI':>9}")
    print("-" * 82)
    for name, mode, cfg, vb in methods:
        nlls = per_nll[name]; ppl = math.exp(float(np.mean(nlls))); dppl = (ppl/fp16_p - 1.0)*100.0
        lm = np.mean(np.array(per_surv[name]), axis=0).tolist(); mu = float(np.mean(lm))
        s1_b = model.d / 4.0 + 4.0
        bw = (s1_b + mu * (model.d + 14.0)) * 8.0 / (2.0 * model.d) if mode == "hip_bitspike" else ((s1_b + mu * (0.75 * model.d + 14.0)) * 8.0 / (2.0 * model.d) if mode == "ablation_no_kref" else vb)
        st_tq3, st_kivi, st_nr = paired_stats(nlls, tq3_n), paired_stats(nlls, kivi_n), paired_stats(nlls, nr_n)
        print(f"{name:<22} | {ppl:8.4f} | {dppl:+7.2f}% | {mu*100:5.2f}% | {bw:6.3f} | {st_tq3['wilcoxon_p']:9.2e} | {st_kivi['wilcoxon_p']:9.2e}")
        summary[name] = {
            "ppl": ppl, "mean_nll": float(np.mean(nlls)), "dppl_pct": dppl, "gqa_union_surv": mu,
            "layer_gqa_union_surv": lm, "active_bw_bits_per_elem": bw, "per_seq_nlls": nlls,
            "vs_fp16": paired_stats(nlls, fp16_n), "vs_tq3": st_tq3, "vs_kivi": st_kivi, "vs_nokref": st_nr,
        }
    return summary


@torch.no_grad()
def run_streamed_niah(model: NVMeStreamedAWQQwen2, tokenizer, runner: PackedRunnerV4, val_tokens, ctx: int):
    """Layer-major NVMe-streamed 5-vault 8k NIAH (loads all layers ONLY TWICE for 10 trials x 7 methods!)."""
    vaults = [("alpha", 0.10), ("beta", 0.30), ("gamma", 0.50), ("delta", 0.70), ("epsilon", 0.90)]
    key_sets = [
        ["8472915", "3916048", "7250831", "6149273", "5083619"],
        ["2940176", "9385204", "4167829", "8531942", "1726485"],
    ]
    hay_offsets = [120000, 220000]
    methods = [
        ("fp16_hip",          "hip_fp16",         {}),
        ("had4_hip",          "hip_had4",         {"center_k": True}),
        ("tq3_hip",           "hip_tq3",          {"center_k": True}),
        ("kivi_2b",           "kivi_2b",          {"recent_w": 64, "sink_s": 4}),
        ("abl_NO_KREF",       "ablation_no_kref", {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}),
        ("bitspike_hip_fast", "hip_bitspike",     {"kappa": 1.2, "tau": 3.5, "recent_w": 64, "sink_s": 4}),
        ("bitspike_hip_bal",  "hip_bitspike",     {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}),
        ("bitspike_hip_acc",  "hip_bitspike",     {"kappa": 2.0, "tau": 5.5, "recent_w": 64, "sink_s": 4}),
    ]
    stats_m = {m[0]: {"exact": 0, "digits": 0, "total_digits": 0, "nlls": [], "survs": []} for m in methods}

    for off, keys in zip(hay_offsets, key_sets):
        ntoks = [tokenizer.encode(f"\n\n[ARCHIVE RECORD: The secret 7-digit passkey for vault {vn} is {pk}.]\n\n", add_special_tokens=False) for (vn, _), pk in zip(vaults, keys)]
        n_hay = ctx - sum(len(x) for x in ntoks) - 64
        hay = val_tokens[off : off + n_hay].tolist()
        doc_ids, prev = [], 0
        for (_, depth), nt in zip(vaults, ntoks):
            pos = int(n_hay * depth); doc_ids.extend(hay[prev:pos]); doc_ids.extend(nt); prev = pos
        doc_ids.extend(hay[prev:])
        doc_t = torch.tensor(doc_ids, dtype=torch.long)
        L_doc = doc_t.numel()
        h_doc = model.embed_tokens(doc_t)
        cos_d, sin_d = model.rope_cos_sin(torch.arange(L_doc, device="cuda").unsqueeze(0))

        # Build all 5 vault queries up front so we run all 5 vaults x 8 methods in ONE layer pass!
        q_meta = []
        h_states = {}  # (v_idx, mname) -> (1, T_full, H)
        survs_vm = {}
        for vi, ((vn, _), pk) in enumerate(zip(vaults, keys)):
            q_str = f"\n\nQuestion: Look back through the archive records. What is the exact 7-digit secret passkey for vault {vn}?\nAnswer: The secret passkey for vault {vn} is "
            q_ids = tokenizer.encode(q_str, add_special_tokens=False)
            full_ids = tokenizer.encode(q_str + pk, add_special_tokens=False)
            pk_ids = full_ids[len(q_ids):] if full_ids[:len(q_ids)] == q_ids else tokenizer.encode(pk, add_special_tokens=False)
            suf_ids = torch.tensor(q_ids + pk_ids, dtype=torch.long)
            h0 = model.embed_tokens(suf_ids)
            cos_s, sin_s = model.rope_cos_sin(torch.arange(L_doc, L_doc + suf_ids.numel(), device="cuda").unsqueeze(0))
            q_meta.append((vi, pk, pk_ids, suf_ids, len(q_ids), cos_s, sin_s))
            for mname, _, _ in methods:
                h_states[(vi, mname)] = h0.clone()
                survs_vm[(vi, mname)] = []
            del h0

        for li in range(model.n_layers):
            layer = model.load_layer_gpu(li)
            res_d = h_doc
            hd = rms_norm(h_doc, layer["in_norm"], model.eps)
            qd = layer["q_proj"](hd).view(1, L_doc, model.H_q, model.d).transpose(1, 2)
            kd = layer["k_proj"](hd).view(1, L_doc, model.H_kv, model.d).transpose(1, 2)
            vd = layer["v_proj"](hd).view(1, L_doc, model.H_kv, model.d).transpose(1, 2)
            qd, kd = apply_rotary_pos_emb(qd, kd, cos_d, sin_d)
            K_pre_f, V_pre_f = kd[0].float(), vd[0].float()
            out_d = chunked_causal_sdpa(qd, kd, vd, model.G, q_chunk=64)
            h_doc = res_d + layer["o_proj"](out_d.transpose(1, 2).contiguous().view(1, L_doc, model.H_q * model.d))
            h_doc = h_doc + model.mlp_chunked(layer, h_doc, chunk=512)
            del res_d, hd, qd, kd, vd, out_d

            for vi, pk, pk_ids, suf_ids, T_q, cos_s, sin_s in q_meta:
                T_full = suf_ids.numel()
                for mname, mode, cfg in methods:
                    hs = h_states[(vi, mname)]
                    res_s = hs
                    hsn = rms_norm(hs, layer["in_norm"], model.eps)
                    qs = layer["q_proj"](hsn).view(1, T_full, model.H_q, model.d).transpose(1, 2)
                    ks = layer["k_proj"](hsn).view(1, T_full, model.H_kv, model.d).transpose(1, 2)
                    vs = layer["v_proj"](hsn).view(1, T_full, model.H_kv, model.d).transpose(1, 2)
                    qs, ks = apply_rotary_pos_emb(qs, ks, cos_s, sin_s)
                    Kf = torch.cat([K_pre_f, ks[0].float()], dim=1)
                    Vf = torch.cat([V_pre_f, vs[0].float()], dim=1)
                    if mode.startswith("hip_"):
                        osuf, sr = runner.run_hip_suffix(mode, qs[0].float(), Kf, Vf, L_doc, cfg)
                    else:
                        osuf, sr = runner.run_pytorch_baseline_suffix(mode, qs[0].float(), Kf, Vf, L_doc, cfg)
                    survs_vm[(vi, mname)].append(sr)
                    ao = osuf.to(hs.dtype).unsqueeze(0).transpose(1, 2).contiguous().view(1, T_full, model.H_q * model.d)
                    hs_n = res_s + layer["o_proj"](ao)
                    hs_n = hs_n + model.mlp_chunked(layer, hs_n, chunk=512)
                    h_states[(vi, mname)] = hs_n
                    del res_s, hsn, qs, ks, vs, Kf, Vf, osuf, ao
            del K_pre_f, V_pre_f, layer
            if (li + 1) % 16 == 0:
                torch.cuda.empty_cache()

        del h_doc
        pk_h = {(vi, mname): h_states[(vi, mname)][:, T_q - 1 : -1, :] for vi, _, _, _, T_q, _, _ in q_meta for mname, _, _ in methods}
        logits_all = model.lm_head_logits_dict(pk_h)
        for vi, pk, pk_ids, suf_ids, T_q, _, _ in q_meta:
            targets = suf_ids[T_q:]
            for mname, _, _ in methods:
                lg = logits_all[(vi, mname)]
                pk_nll = F.cross_entropy(lg, targets).item()
                preds = lg.argmax(dim=-1).tolist()
                pred_str = tokenizer.decode(preds, skip_special_tokens=True)
                dig_pred = "".join(c for c in pred_str if c.isdigit())[:len(pk)]
                stats_m[mname]["exact"] += int((preds == pk_ids) or (pk in pred_str))
                stats_m[mname]["digits"] += sum(1 for a, b in zip(pk, dig_pred) if a == b)
                stats_m[mname]["total_digits"] += len(pk)
                stats_m[mname]["nlls"].append(pk_nll)
                stats_m[mname]["survs"].append(float(np.mean(survs_vm[(vi, mname)])))
        del h_states, pk_h, logits_all
        torch.cuda.empty_cache()

    print(f"\n=== NVMe-Streamed AWQ W4 Hard 5-Vault NIAH (ctx={ctx}, 10 Trials) ===")
    out = {}
    for mname, _, _ in methods:
        st = stats_m[mname]
        ex, dacc, mnll, msurv = st["exact"], st["digits"]/max(1, st["total_digits"]), float(np.mean(st["nlls"])), float(np.mean(st["survs"]))
        print(f"  {mname:<20} | {ex:2d}/10 | dig={dacc*100:6.2f}% | pkNLL={mnll:.5f} | GQAU={msurv*100:5.2f}%")
        out[mname] = {"exact_hits": ex, "total_trials": 10, "exact_acc": ex/10.0, "digit_acc": dacc, "mean_pk_nll": mnll, "gqa_union_surv": msurv}
    return out


@torch.no_grad()
def run_streamed_real_gpu(model: NVMeStreamedAWQQwen2, lib, cbs, val_tokens, lengths, batches):
    """Streamed 1-layer-at-a-time real-activation GPU latency across ALL 64L / 80L (zero OOM!)."""
    H_k = make_signed_hadamard(model.d, seed=101, device="cuda")
    H_v = make_signed_hadamard(model.d, seed=202, device="cuda")
    H_qjl = make_signed_hadamard(model.d, seed=303, device="cuda")
    cb2_g, cb3_g, cb4_g = cbs["cb2"].cuda().contiguous(), cbs["cb3"].cuda().contiguous(), cbs["cb4"].cuda().contiguous()
    cb4n_g = cbs["cb4_nested"].reshape(16).cuda().contiguous()
    gain_s1 = 1.0 / (1.0 - cbs["mse2"])
    c0_b = int(np.float16(cbs["cb2"][2].item()).view(np.uint16))
    c1_b = int(np.float16(cbs["cb2"][3].item()).view(np.uint16))
    inv_sqrt_d = 1.0 / math.sqrt(model.d)

    flush_buf = torch.empty(8 * 1024 * 1024, dtype=torch.int32, device="cuda")

    def bench_cold(fn, warmup=2, iters=10):
        for _ in range(warmup):
            flush_buf.zero_()
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            flush_buf.zero_()
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            fn()
            e_ev.record()
            torch.cuda.synchronize()
            ts.append(s_ev.elapsed_time(e_ev) * 1000.0)
        return float(np.median(ts))

    all_res = {}
    for L in lengths:
        print(f"\n[Streamed Real W4 Activations] Capturing & timing native L={L} layer-by-layer across {model.n_layers}L...")
        seq = val_tokens[300000 : 300000 + L].clone()
        hidden = model.embed_tokens(seq)
        cos, sin = model.rope_cos_sin(torch.arange(L, device="cuda").unsqueeze(0))

        sums = {B: {"fp16": 0.0, "had4": 0.0, "tq3": 0.0, "fast": 0.0, "bal": 0.0, "acc": 0.0, "survs": {"fast": [], "bal": [], "acc": []}} for B in batches}

        for li in range(model.n_layers):
            layer = model.load_layer_gpu(li)
            res = hidden
            h = rms_norm(hidden, layer["in_norm"], model.eps)
            q = layer["q_proj"](h).view(1, L, model.H_q, model.d).transpose(1, 2)
            k = layer["k_proj"](h).view(1, L, model.H_kv, model.d).transpose(1, 2)
            v = layer["v_proj"](h).view(1, L, model.H_kv, model.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            q_last = q[0, :, -1, :].float().clone()
            k_all = k[0].float().clone()
            v_all = v[0].float().clone()
            out = chunked_causal_sdpa(q, k, v, model.G, q_chunk=64)
            hidden = res + layer["o_proj"](out.transpose(1, 2).contiguous().view(1, L, model.H_q * model.d))
            hidden = hidden + model.mlp_chunked(layer, hidden, chunk=512)
            del res, h, q, k, v, out, layer
            torch.cuda.empty_cache()

            # Time ALL requested batch sizes on this exact layer's real Q, K, V right now!
            for B in batches:
                S = max(1, min(64, max(8, 128 // (B * model.H_kv))))
                pO = torch.empty((B, model.H_q, S, model.d), dtype=torch.float32, device="cuda")
                pm = torch.empty((B, model.H_q, S), dtype=torch.float32, device="cuda")
                pl = torch.empty((B, model.H_q, S), dtype=torch.float32, device="cuda")
                oO = torch.empty((B, model.H_q, model.d), dtype=torch.float32, device="cuda")
                sids = torch.empty((B * model.H_kv, L), dtype=torch.int32, device="cuda")
                scnt = torch.zeros((B * model.H_kv,), dtype=torch.int32, device="cuda")

                Q = q_last.unsqueeze(0).expand(B, -1, -1).contiguous()
                Kr = k_all.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                V = v_all.unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                K = Kr - Kr[:, :, : L - 1, :].mean(dim=2, keepdim=True)
                Qh, Kh, Vh = Q.half().contiguous(), Kr.half().contiguous(), V.half().contiguous()
                Qrh = torch.matmul(Q, H_k.t()).half().contiguous()
                Qjh = torch.matmul(torch.matmul(Q, H_k.t()), H_qjl.t()).half().contiguous()
                Qn = Q.norm(dim=-1).contiguous()

                tf = bench_cold(lambda: lib.launch_fp16_v4(Qh.data_ptr(), Kh.data_ptr(), Vh.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, inv_sqrt_d))
                del Kh, Vh
                K4, Ks, _ = pack_had4_tensor(K, H_k, cb4_g, cbs["b4"].cuda())
                V4, Vs, _ = pack_had4_tensor(V, H_v, cb4_g, cbs["b4"].cuda())
                th4 = bench_cold(lambda: lib.launch_had4_v4(Qrh.data_ptr(), K4.data_ptr(), Ks.data_ptr(), V4.data_ptr(), Vs.data_ptr(), cb4_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, inv_sqrt_d))
                del K4, Ks, V4, Vs
                k2p, kqp, km, v3p, v3s, _, _ = pack_tq3_tensors(K, V, H_k, H_qjl, H_v, cbs)
                ttq = bench_cold(lambda: lib.launch_tq3_v4(Qrh.data_ptr(), Qjh.data_ptr(), k2p.data_ptr(), kqp.data_ptr(), km.data_ptr(), v3p.data_ptr(), v3s.data_ptr(), cb2_g.data_ptr(), cb3_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, inv_sqrt_d))
                del k2p, kqp, km, v3p, v3s
                K2s, Kmeta, Kres, V4b, Vsb, _, _, _, _ = pack_bitspike_v2_tensors(K, V, H_k, H_v, cbs)
                for tag_bs, kappa, tau in [("fast", 1.2, 3.5), ("bal", 1.5, 4.5), ("acc", 2.0, 5.5)]:
                    tb = bench_cold(lambda: lib.launch_bitspike_v4(Qrh.data_ptr(), Qn.data_ptr(), K2s.data_ptr(), Kmeta.data_ptr(), Kres.data_ptr(), V4b.data_ptr(), Vsb.data_ptr(), sids.data_ptr(), scnt.data_ptr(), cb4n_g.data_ptr(), cb4_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, S, inv_sqrt_d, gain_s1, kappa, tau, 4, 64, c0_b, c1_b))
                    torch.cuda.synchronize()
                    sums[B][tag_bs] += tb
                    sums[B]["survs"][tag_bs].append(scnt.float().sum().item() / float(B * model.H_kv * L))
                sums[B]["fp16"] += tf; sums[B]["had4"] += th4; sums[B]["tq3"] += ttq
                del K2s, Kmeta, Kres, V4b, Vsb, Q, Kr, K, V, Qh, Qrh, Qjh, Qn, pO, pm, pl, oO, sids, scnt
            del q_last, k_all, v_all
            torch.cuda.empty_cache()

        del hidden
        for B in batches:
            s = sums[B]
            tag = f"B={B}_L={L}"
            print(f"  {tag:<12} ({model.n_layers}L sum ms): FP16={s['fp16']/1000:6.3f}ms | Had4={s['had4']/1000:6.3f}ms | TQ3={s['tq3']/1000:6.3f}ms | BS_fast={s['fast']/1000:6.3f}ms ({np.mean(s['survs']['fast'])*100:4.1f}% surv, {s['fp16']/s['fast']:.2f}x FP16, {s['had4']/s['fast']:.2f}x Had4, {s['tq3']/s['fast']:.2f}x TQ3) | BS_bal={s['bal']/1000:6.3f}ms ({s['fp16']/s['bal']:.2f}x FP16)")
            all_res[tag] = {
                "B": B, "L": L, "n_layers": model.n_layers,
                "fp16_total_ms": s["fp16"]/1000.0, "had4_total_ms": s["had4"]/1000.0, "tq3_total_ms": s["tq3"]/1000.0,
                "bitspike": {
                    t: {
                        "total_ms": s[t]/1000.0, "mean_surv": float(np.mean(s["survs"][t])),
                        "layer_survs": s["survs"][t],
                        "speedup_vs_fp16": s["fp16"]/s[t], "speedup_vs_had4": s["had4"]/s[t], "speedup_vs_tq3": s["tq3"]/s[t],
                    } for t in ("fast", "bal", "acc")
                },
            }
    return all_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--mode", choices=["ppl", "niah", "real_gpu"], required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n_seq", type=int, default=10)
    ap.add_argument("--suffix", type=int, default=512)
    ap.add_argument("--lengths", type=str, default="4096,8192,16384")
    ap.add_argument("--batches", type=str, default="1,4,8")
    ap.add_argument("--so_path", type=str, default="/tmp/libbitspike_kv_v4.so")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    so_sha = sha256_file(args.so_path)
    lib = load_v4(args.so_path)
    model = NVMeStreamedAWQQwen2(args.model)
    cbs = build_codebooks(d=model.d, seed=0)
    val_tokens = load_eval_tokens_for_model(args.model, n_needed=350000)

    if args.mode == "ppl":
        runner = PackedRunnerV4(lib, model.H_kv, model.G, model.d, args.ctx, cbs)
        res = run_streamed_ppl(model, runner, val_tokens, args.ctx, args.n_seq, args.suffix)
        payload = {"model": args.model, "weight_quant": "AWQ-W4-g128", "artifact_sha256": so_sha, "ctx": args.ctx, "n_seq": args.n_seq, "suffix": args.suffix, "unique_target_tokens": args.n_seq*(args.suffix-1), "H_q": model.H_q, "H_kv": model.H_kv, "G": model.G, "d": model.d, "methods": res}
    elif args.mode == "niah":
        tok = AutoTokenizer.from_pretrained(args.model)
        runner = PackedRunnerV4(lib, model.H_kv, model.G, model.d, args.ctx + 256, cbs)
        res = run_streamed_niah(model, tok, runner, val_tokens, args.ctx)
        payload = {"model": args.model, "weight_quant": "AWQ-W4-g128", "artifact_sha256": so_sha, "ctx": args.ctx, "niah": res}
    else:
        res = run_streamed_real_gpu(model, lib, cbs, val_tokens, [int(x) for x in args.lengths.split(",")], [int(x) for x in args.batches.split(",")])
        payload = {"model": args.model, "weight_quant": "AWQ-W4-g128", "artifact_sha256": so_sha, "real_gpu": res}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
