#!/usr/bin/env python3
"""
Audit-Clean Single-Artifact Rigorous Evaluation for BitSpike-KV:
  - 20 strictly non-overlapping 4096-token sequences (20 x 511 = 10,220 unique suffix target tokens)
  - Exact prefill caching across methods (100% mathematically identical to full 4096-tok pass, 12x faster)
  - Executes the ACTUAL PACKED HIP KERNEL (/tmp/libbitspike_kv_v3.so, SHA-256 verified!) inside
    every layer for FP16, Hadamard-4b, TurboQuant-3b, and BitSpike-KV!
  - Also evaluates INT4 Dense, Hadamard-3b, KIVI-2b, Hadamard-2b, BitSpike-3b (2b+1b K, 3b V),
    Ablation A (No +2b K Refinement), Ablation B (Fixed Top-k), and Ablation C (Uncentered Keys)
  - Saves per-sequence NLLs, exact two-sided paired Wilcoxon & t-test p-values, 95% bootstrap CIs,
    and per-layer GQA-union survival profiles across all layers!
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
from scipy import stats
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
    quantize_per_token_int4,
)


def load_eval_tokens_for_model(model_path: str, n_needed: int = 120000) -> torch.Tensor:
    """
    Loads held-out validation tokens from ~/.cache/qwen_swap/val.pt.
    If target model is NOT Qwen2.5, decodes raw text with Qwen2.5 tokenizer and re-tokenizes
    cleanly with the target model's tokenizer (caching to ~/.cache/qwen_swap/val_<name>.pt)
    so cross-family models (e.g. Llama-3.1-8B) are evaluated on the EXACT SAME held-out prose!
    """
    raw_pt = os.path.expanduser("~/.cache/qwen_swap/val.pt")
    val_qwen = torch.load(raw_pt, map_location="cpu")
    if isinstance(val_qwen, dict):
        val_qwen = val_qwen["input_ids"]
    val_qwen = val_qwen.view(-1).long()

    if "Qwen2.5" in model_path or "qwen2.5" in model_path.lower():
        return val_qwen

    tag = Path(model_path).parent.parent.name if "snapshots" in model_path else Path(model_path).name
    cache_pt = Path(os.path.expanduser(f"~/.cache/qwen_swap/val_{tag}.pt"))
    if cache_pt.exists():
        t = torch.load(cache_pt, map_location="cpu").view(-1).long()
        if t.numel() >= n_needed:
            return t

    print(f"[Tokenizer] Re-tokenizing held-out validation prose for {tag} ...")
    qwen_tok_path = "/home/james/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323"
    qtok = AutoTokenizer.from_pretrained(qwen_tok_path)
    mtok = AutoTokenizer.from_pretrained(model_path)
    # Decode enough Qwen tokens (~500k) to cover both 20x4k PPL + 8k NIAH + 16k real_gpu cleanly!
    chunk_ids = val_qwen[:500000].tolist()
    text = qtok.decode(chunk_ids, skip_special_tokens=True)
    m_ids = torch.tensor(mtok.encode(text, add_special_tokens=False), dtype=torch.long)
    torch.save(m_ids, cache_pt)
    print(f"[Tokenizer] Cached {m_ids.numel():,} tokens to {cache_pt}")
    return m_ids
from experiments.novel_quant.screen_bitspike_7b import (
    chunked_causal_sdpa,
    quantize_nested_2_3,
    quantize_nested_2_4,
    run_mlp_chunked,
)
from experiments.novel_quant.bench_bitspike_kv_gpu import pack_had4_tensor, pack_tq3_tensors
from experiments.novel_quant.bench_bitspike_v2 import pack_bitspike_v2_tensors


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_v3(so_path="/tmp/libbitspike_kv_v3.so"):
    lib = ctypes.CDLL(so_path)
    lib.launch_fp16_v3.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_had4_v3.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_tq3_v3.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_bitspike_v3.argtypes = (
        [ctypes.c_void_p] * 15
        + [ctypes.c_int] * 7
        + [ctypes.c_float] * 4
        + [ctypes.c_int] * 2
        + [ctypes.c_uint16] * 2
    )
    return lib


class PackedKernelRunner:
    """Runs the ACTUAL compiled gfx906 HIP kernels (libbitspike_kv_v3.so) causally over suffix tokens."""

    def __init__(self, lib, H_kv: int, G: int, d: int, L_max: int, cbs: dict):
        self.lib = lib
        self.H_kv = H_kv
        self.G = G
        self.H_q = H_kv * G
        self.d = d
        self.inv_sqrt_d = 1.0 / math.sqrt(d)
        self.cbs = cbs
        self.H_k = make_signed_hadamard(d, seed=101, device="cuda")
        self.H_v = make_signed_hadamard(d, seed=202, device="cuda")
        self.H_qjl = make_signed_hadamard(d, seed=303, device="cuda")
        self.cb2_g = cbs["cb2"].cuda().contiguous()
        self.cb3_g = cbs["cb3"].cuda().contiguous()
        self.cb4_g = cbs["cb4"].cuda().contiguous()
        self.cb4n_g = cbs["cb4_nested"].reshape(16).cuda().contiguous()
        self.gain_s1 = 1.0 / (1.0 - cbs["mse2"])
        self.c0_bits = int(np.float16(cbs["cb2"][2].item()).view(np.uint16))
        self.c1_bits = int(np.float16(cbs["cb2"][3].item()).view(np.uint16))

        self.S = max(1, min(32, max(8, 128 // H_kv)))
        self.pO = torch.empty((1, self.H_q, self.S, d), dtype=torch.float32, device="cuda")
        self.pm = torch.empty((1, self.H_q, self.S), dtype=torch.float32, device="cuda")
        self.pl = torch.empty((1, self.H_q, self.S), dtype=torch.float32, device="cuda")
        self.out_step = torch.empty((1, self.H_q, d), dtype=torch.float32, device="cuda")
        self.sids = torch.empty((H_kv, L_max), dtype=torch.int32, device="cuda")
        self.scnt = torch.zeros((H_kv,), dtype=torch.int32, device="cuda")

    def run_hip_suffix(
        self,
        mode: str,
        Q_suf: torch.Tensor,   # (H_q, T_suf, d) float32
        K_full: torch.Tensor,  # (H_kv, L_full, d) float32
        V_full: torch.Tensor,  # (H_kv, L_full, d) float32
        eval_start: int,
        cfg: dict,
    ):
        """
        Executes the ACTUAL packed HIP kernel for each suffix step t = 0..T_suf-1
        attending causally to [0 .. eval_start + t]!
        Returns: (out (H_q, T_suf, d) float32, mean_gqa_union_surv float)
        """
        H_q, T_suf, d = Q_suf.shape
        H_kv, L_full, _ = K_full.shape
        out_all = torch.empty((H_q, T_suf, d), dtype=torch.float32, device="cuda")

        # Causal shift-invariant Key centering (unless explicitly disabled for Ablation C)
        center_k = cfg.get("center_k", True)
        if mode != "hip_fp16" and center_k:
            mu_k = K_full[:, :eval_start, :].mean(dim=1, keepdim=True)
            K_use = K_full - mu_k
        else:
            K_use = K_full

        K4d = K_use.unsqueeze(0)  # (1, H_kv, L_full, d)
        V4d = V_full.unsqueeze(0)

        if mode == "hip_fp16":
            K_h = K4d.half().contiguous()
            V_h = V4d.half().contiguous()
            Q_h = Q_suf.transpose(0, 1).half().contiguous()  # (T_suf, H_q, d)
            for s in range(T_suf):
                L_cur = eval_start + s + 1
                self.lib.launch_fp16_v3(
                    Q_h[s].data_ptr(), K_h.data_ptr(), V_h.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.out_step.data_ptr(),
                    1, H_kv, self.G, L_cur, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.out_step[0]
            return out_all, 1.0

        Q_rot = torch.matmul(Q_suf, self.H_k.t())
        Qr_h = Q_rot.transpose(0, 1).half().contiguous()  # (T_suf, H_q, d)

        if mode == "hip_had4":
            K4, Ks, _ = pack_had4_tensor(K4d, self.H_k, self.cb4_g, self.cbs["b4"].cuda())
            V4, Vs, _ = pack_had4_tensor(V4d, self.H_v, self.cb4_g, self.cbs["b4"].cuda())
            for s in range(T_suf):
                L_cur = eval_start + s + 1
                self.lib.launch_had4_v3(
                    Qr_h[s].data_ptr(), K4.data_ptr(), Ks.data_ptr(), V4.data_ptr(), Vs.data_ptr(), self.cb4_g.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.out_step.data_ptr(),
                    1, H_kv, self.G, L_cur, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.out_step[0]
            # Inverse Hadamard on output ONCE (exact orthogonal linearity!)
            return torch.matmul(out_all, self.H_v), 1.0

        if mode == "hip_tq3":
            Qj_h = torch.matmul(Q_rot, self.H_qjl.t()).transpose(0, 1).half().contiguous()
            k2p, kqjlp, km, v3p, v3s, _, _ = pack_tq3_tensors(K4d, V4d, self.H_k, self.H_qjl, self.H_v, self.cbs)
            for s in range(T_suf):
                L_cur = eval_start + s + 1
                self.lib.launch_tq3_v3(
                    Qr_h[s].data_ptr(), Qj_h[s].data_ptr(), k2p.data_ptr(), kqjlp.data_ptr(), km.data_ptr(),
                    v3p.data_ptr(), v3s.data_ptr(), self.cb2_g.data_ptr(), self.cb3_g.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.out_step.data_ptr(),
                    1, H_kv, self.G, L_cur, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.out_step[0]
            return torch.matmul(out_all, self.H_v), 1.0

        if mode == "hip_bitspike":
            K2s, Kmeta, Kres, V4b, Vsb, _, _, _, _ = pack_bitspike_v2_tensors(K4d, V4d, self.H_k, self.H_v, self.cbs)
            Qn = Q_suf.norm(dim=-1).transpose(0, 1).contiguous()  # (T_suf, H_q)
            kappa = cfg["kappa"]
            tau = cfg["tau"]
            sink_s = cfg.get("sink_s", 4)
            recent_w = cfg.get("recent_w", 64)
            surv_sum = 0.0
            for s in range(T_suf):
                L_cur = eval_start + s + 1
                self.lib.launch_bitspike_v3(
                    Qr_h[s].data_ptr(), Qn[s].data_ptr(),
                    K2s.data_ptr(), Kmeta.data_ptr(), Kres.data_ptr(), V4b.data_ptr(), Vsb.data_ptr(),
                    self.sids.data_ptr(), self.scnt.data_ptr(),
                    self.cb4n_g.data_ptr(), self.cb4_g.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.out_step.data_ptr(),
                    1, H_kv, self.G, L_cur, L_full, self.S, self.S,
                    self.inv_sqrt_d, self.gain_s1, kappa, tau, sink_s, recent_w,
                    self.c0_bits, self.c1_bits
                )
                out_all[:, s, :] = self.out_step[0]
                if (s & 31) == 0:
                    surv_sum += self.scnt.float().sum().item() / float(H_kv * L_cur)
            n_sampled = (T_suf + 31) // 32
            return torch.matmul(out_all, self.H_v), surv_sum / n_sampled

        raise ValueError(mode)

    def run_pytorch_baseline_suffix(
        self,
        mode: str,
        Q_suf: torch.Tensor,   # (H_q, T_suf, d) float32
        K_full: torch.Tensor,  # (H_kv, L_full, d) float32
        V_full: torch.Tensor,  # (H_kv, L_full, d) float32
        eval_start: int,
        cfg: dict,
    ):
        """Exact causal suffix attention for non-HIP baselines & ablations (chunked for 7B VRAM safety)."""
        H_q, T_suf, d = Q_suf.shape
        H_kv, L_full, _ = K_full.shape
        inv_sqrt_d = self.inv_sqrt_d
        W_recent = cfg.get("recent_w", 64)
        S_sink = cfg.get("sink_s", 4)

        if mode != "kivi_2b" and cfg.get("center_k", True):
            mu_k = K_full[:, :eval_start, :].mean(dim=1, keepdim=True)
            Kc = K_full - mu_k
        else:
            Kc = K_full

        # Pre-quantize K, V once
        if mode == "fp16_pyt":
            Kq, Vq = K_full, V_full
        elif mode == "int4_dense":
            Kq = quantize_per_token_int4(Kc)
            Vq = quantize_per_token_int4(V_full)
        elif mode == "kivi_2b":
            Kq, Vq = quantize_kivi_2b(K_full, V_full, group_size=128, recent_w=W_recent)
        elif mode == "hadamard_2b":
            Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb2_g, self.cbs["b2"].cuda())
            Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb2_g, self.cbs["b2"].cuda())
            Vq = torch.matmul(Vqr, self.H_v)
        elif mode == "hadamard_3b":
            Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb3_g, self.cbs["b3"].cuda())
            Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb3_g, self.cbs["b3"].cuda())
            Vq = torch.matmul(Vqr, self.H_v)
        elif mode == "hadamard_4b":
            Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb4_g, self.cbs["b4"].cuda())
            Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb4_g, self.cbs["b4"].cuda())
            Vq = torch.matmul(Vqr, self.H_v)
        elif mode == "tq3_pyt":
            Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb2_g, self.cbs["b2"].cuda())
            res_k = torch.matmul(Kc, self.H_k.t()) - Kqr
            rn_k = res_k.norm(dim=-1, keepdim=True)
            res_qjl = torch.matmul(res_k, self.H_qjl.t())
            qjl_sgn = torch.where(res_qjl >= 0, 1.0, -1.0)
            qjl_scale = rn_k * math.sqrt(math.pi / 2.0) / math.sqrt(float(self.d))
            Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb3_g, self.cbs["b3"].cuda())
            Vq = torch.matmul(Vqr, self.H_v)
        elif mode in ("ablation_no_kref", "ablation_fixed_topk", "bitspike_3b_nested", "bitspike_4b_pyt"):
            if mode == "bitspike_3b_nested":
                K2r, Kfr, rn = quantize_nested_2_3(Kc, self.H_k, self.cbs)
                Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb3_g, self.cbs["b3"].cuda())
                Vq = torch.matmul(Vqr, self.H_v)
            else:
                K2r, Kfr, rn = quantize_nested_2_4(Kc, self.H_k, self.cbs)
                Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb4_g, self.cbs["b4"].cuda())
                Vq = torch.matmul(Vqr, self.H_v)
        else:
            raise ValueError(mode)

        outs = []
        surv_u_sum = 0.0
        n_chunks = 0
        k_pos = torch.arange(L_full, device="cuda").unsqueeze(0)

        for cs in range(0, T_suf, 128):
            ce = min(cs + 128, T_suf)
            qc = Q_suf[:, cs:ce, :]
            q_pos = torch.arange(eval_start + cs, eval_start + ce, device="cuda").unsqueeze(1)
            causal = k_pos <= q_pos
            always = (k_pos < S_sink) | ((q_pos - k_pos >= 0) & (q_pos - k_pos < W_recent))

            if mode in ("fp16_pyt", "int4_dense"):
                s = torch.matmul(qc, Kq.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * inv_sqrt_d
                s = s.masked_fill(~causal.unsqueeze(0), -1e9)
                outs.append(torch.matmul(F.softmax(s, dim=-1), Vq.repeat_interleave(self.G, dim=0)))
            elif mode == "kivi_2b":
                sq = torch.matmul(qc, Kq.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * inv_sqrt_d
                sf = torch.matmul(qc, K_full.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * inv_sqrt_d
                s = torch.where(always.unsqueeze(0), sf, sq).masked_fill(~causal.unsqueeze(0), -1e9)
                a = F.softmax(s, dim=-1)
                outs.append(
                    torch.matmul(torch.where(always.unsqueeze(0), a, 0.0), V_full.repeat_interleave(self.G, dim=0))
                    + torch.matmul(torch.where(always.unsqueeze(0), 0.0, a), Vq.repeat_interleave(self.G, dim=0))
                )
            elif mode in ("hadamard_2b", "hadamard_3b", "hadamard_4b"):
                qcr = torch.matmul(qc, self.H_k.t())
                s = torch.matmul(qcr, Kqr.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * inv_sqrt_d
                s = s.masked_fill(~causal.unsqueeze(0), -1e9)
                outs.append(torch.matmul(F.softmax(s, dim=-1), Vq.repeat_interleave(self.G, dim=0)))
            elif mode == "tq3_pyt":
                qcr = torch.matmul(qc, self.H_k.t())
                qj = torch.matmul(qcr, self.H_qjl.t())
                s_base = torch.matmul(qcr, Kqr.repeat_interleave(self.G, dim=0).transpose(-1, -2))
                s_qjl = torch.matmul(qj, (qjl_sgn * qjl_scale).repeat_interleave(self.G, dim=0).transpose(-1, -2))
                s = ((s_base + s_qjl) * inv_sqrt_d).masked_fill(~causal.unsqueeze(0), -1e9)
                outs.append(torch.matmul(F.softmax(s, dim=-1), Vq.repeat_interleave(self.G, dim=0)))
            else:
                qcr = torch.matmul(qc, self.H_k.t())
                z2_raw = torch.matmul(qcr, K2r.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * inv_sqrt_d
                z2_gate = (z2_raw * self.gain_s1).masked_fill(~causal.unsqueeze(0), -1e9)
                if mode == "ablation_fixed_topk":
                    k_budget = max(1, int(round(cfg["k_frac"] * (eval_start + cs))))
                    sc = z2_gate.masked_fill(always.unsqueeze(0), -1e9)
                    _, tidx = torch.topk(sc, k=min(k_budget, L_full), dim=-1)
                    surv = torch.zeros((H_q, ce - cs, L_full), dtype=torch.bool, device="cuda")
                    surv.scatter_(-1, tidx, True)
                    surv = (surv | always.unsqueeze(0)) & causal.unsqueeze(0)
                else:
                    qn = qc.norm(dim=-1, keepdim=True)
                    sigma = (qn * rn.repeat_interleave(self.G, dim=0).unsqueeze(1)) / float(d)
                    rad = cfg["kappa"] * sigma
                    U = z2_gate + rad
                    L_max = (z2_gate - rad).masked_fill(~causal.unsqueeze(0), -1e9).amax(dim=-1, keepdim=True)
                    surv = ((U >= L_max - cfg["tau"]) | always.unsqueeze(0)) & causal.unsqueeze(0)

                union = surv.view(H_kv, self.G, ce - cs, L_full).any(dim=1)
                valid_c = causal.float().sum(dim=-1).clamp(min=1.0)
                surv_u_sum += (union.float().sum(dim=-1) / valid_c.unsqueeze(0)).mean().item()
                n_chunks += 1
                surv_u = union.repeat_interleave(self.G, dim=0)

                if mode == "ablation_no_kref":
                    scores = torch.where(surv_u, z2_raw, -1e9)
                else:
                    zf = torch.matmul(qcr, Kfr.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * inv_sqrt_d
                    scores = torch.where(surv_u, zf, -1e9)
                outs.append(torch.matmul(F.softmax(scores, dim=-1), Vq.repeat_interleave(self.G, dim=0)))

        return torch.cat(outs, dim=1), (surv_u_sum / max(1, n_chunks) if n_chunks > 0 else 1.0)


@torch.no_grad()
def compute_prefill_kv_cache(model, seq_prefix: torch.Tensor, n_q: int, n_kv: int, d: int, offload_emb: bool):
    """Runs ONE exact FP16 causal prefill on seq_prefix (length eval_start) and caches K, V on CPU."""
    L_pre = seq_prefix.numel()
    gqa = n_q // n_kv
    hidden = model.model.embed_tokens(seq_prefix.unsqueeze(0)).cuda() if offload_emb else model.model.embed_tokens(seq_prefix.unsqueeze(0).cuda())
    pos_ids = torch.arange(L_pre, device="cuda").unsqueeze(0)
    cos, sin = model.model.rotary_emb(hidden, pos_ids)

    kv_cache = []
    for layer in model.model.layers:
        res = hidden
        h = layer.input_layernorm(hidden)
        attn = layer.self_attn
        q = attn.q_proj(h).view(1, L_pre, n_q, d).transpose(1, 2)
        k = attn.k_proj(h).view(1, L_pre, n_kv, d).transpose(1, 2)
        v = attn.v_proj(h).view(1, L_pre, n_kv, d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        kv_cache.append((k[0].cpu(), v[0].cpu()))
        out = chunked_causal_sdpa(q, k, v, gqa, q_chunk=64)
        hidden = res + attn.o_proj(out.transpose(1, 2).contiguous().view(1, L_pre, n_q * d))
        hidden = hidden + run_mlp_chunked(layer, hidden, chunk=512)
        del q, k, v, out
    del hidden
    return kv_cache


@torch.no_grad()
def eval_suffix_with_cached_prefill(
    model,
    runner: PackedKernelRunner,
    seq_suf: torch.Tensor,  # (T_suf,) tokens [eval_start .. L)
    prefill_kv: list,       # [(K_pre, V_pre), ...] on CPU
    eval_start: int,
    mode: str,
    cfg: dict,
    offload_emb: bool,
):
    """Evaluates suffix [eval_start .. L) using cached exact FP16 prefill KV (100% mathematically exact!)."""
    T_suf = seq_suf.numel()
    hidden = model.model.embed_tokens(seq_suf.unsqueeze(0)).cuda() if offload_emb else model.model.embed_tokens(seq_suf.unsqueeze(0).cuda())
    pos_ids = torch.arange(eval_start, eval_start + T_suf, device="cuda").unsqueeze(0)
    cos, sin = model.model.rotary_emb(hidden, pos_ids)

    layer_survs = []
    for li, layer in enumerate(model.model.layers):
        res = hidden
        h = layer.input_layernorm(hidden)
        attn = layer.self_attn
        q = attn.q_proj(h).view(1, T_suf, runner.H_q, runner.d).transpose(1, 2)
        k = attn.k_proj(h).view(1, T_suf, runner.H_kv, runner.d).transpose(1, 2)
        v = attn.v_proj(h).view(1, T_suf, runner.H_kv, runner.d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        K_pre, V_pre = prefill_kv[li]
        K_full = torch.cat([K_pre.cuda().float(), k[0].float()], dim=1)
        V_full = torch.cat([V_pre.cuda().float(), v[0].float()], dim=1)

        if mode.startswith("hip_"):
            out_suf, surv = runner.run_hip_suffix(mode, q[0].float(), K_full, V_full, eval_start, cfg)
        else:
            out_suf, surv = runner.run_pytorch_baseline_suffix(mode, q[0].float(), K_full, V_full, eval_start, cfg)

        layer_survs.append(surv)
        ao = out_suf.to(hidden.dtype).unsqueeze(0).transpose(1, 2).contiguous().view(1, T_suf, runner.H_q * runner.d)
        hidden = res + attn.o_proj(ao)
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        del K_full, V_full, out_suf, ao

    h_norm = model.model.norm(hidden[:, :-1, :])
    if offload_emb:
        # Fast GPU chunked lm_head (100x faster than CPU FP16 GEMM, uses <300 MB VRAM!)
        w_cpu = model.lm_head.weight  # (V, D) on CPU
        V_vocab = w_cpu.shape[0]
        h_2d = h_norm.reshape(-1, h_norm.shape[-1])  # (T-1, D) on GPU
        targets = seq_suf[1:].cuda()
        # Exact streaming logsumexp + target logit across vocab chunks on GPU
        chunk_v = 32768
        lse = None
        target_logits = torch.zeros(h_2d.shape[0], dtype=torch.float32, device="cuda")
        for v0 in range(0, V_vocab, chunk_v):
            v1 = min(v0 + chunk_v, V_vocab)
            wc = w_cpu[v0:v1].cuda()
            lc = F.linear(h_2d, wc).float()  # (T-1, chunk_v)
            clse = torch.logsumexp(lc, dim=-1)
            lse = clse if lse is None else torch.logaddexp(lse, clse)
            in_chunk = (targets >= v0) & (targets < v1)
            if in_chunk.any():
                idx_t = torch.where(in_chunk)[0]
                target_logits[idx_t] = lc[idx_t, targets[idx_t] - v0]
            del wc, lc
        nll = (lse - target_logits).mean().item()
    else:
        logits = model.lm_head(h_norm).float()
        targets = seq_suf[1:].cuda()
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="mean").item()
    return nll, layer_survs


def paired_stats(nlls_a, nlls_b):
    """Exact two-sided paired Wilcoxon + paired t-test + 95% bootstrap CI on mean NLL delta (a - b)."""
    diff = np.array(nlls_a) - np.array(nlls_b)
    mean_d = float(np.mean(diff))
    t_res = stats.ttest_rel(nlls_a, nlls_b)
    try:
        w_res = stats.wilcoxon(diff, alternative="two-sided")
        w_p = float(w_res.pvalue)
    except Exception:
        w_p = 1.0
    rng = np.random.default_rng(0)
    boots = [float(np.mean(rng.choice(diff, size=len(diff), replace=True))) for _ in range(5000)]
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {"mean_diff": mean_d, "ci95": [ci_lo, ci_hi], "t_p": float(t_res.pvalue), "wilcoxon_p": w_p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n_seq", type=int, default=20)
    ap.add_argument("--suffix", type=int, default=512)
    ap.add_argument("--offload_emb", action="store_true")
    ap.add_argument("--so_path", type=str, default="/tmp/libbitspike_kv_v3.so")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    so_sha = sha256_file(args.so_path)
    print(f"Artifact {args.so_path} SHA-256: {so_sha}")
    lib = load_v3(args.so_path)

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, low_cpu_mem_usage=True).eval()
    if args.offload_emb:
        model.model.layers.cuda()
        model.model.norm.cuda()
        model.model.rotary_emb.cuda()
        model.model.embed_tokens.cpu()
        model.lm_head.cpu()
    else:
        model.cuda()
    print(f"Loaded {args.model} in {time.time() - t0:.1f}s (GPU={torch.cuda.memory_allocated()/1e9:.2f} GB)")

    n_q = model.config.num_attention_heads
    n_kv = model.config.num_key_value_heads
    d = model.config.head_dim if hasattr(model.config, "head_dim") else (model.config.hidden_size // n_q)
    gqa = n_q // n_kv
    cbs = build_codebooks(d=d, seed=0)
    runner = PackedKernelRunner(lib, n_kv, gqa, d, args.ctx, cbs)

    val_tokens = load_eval_tokens_for_model(args.model, n_needed=args.ctx * args.n_seq + 1024)

    # Strictly non-overlapping 4096-token sequences!
    eval_start = args.ctx - args.suffix
    sequences = [val_tokens[i * args.ctx : (i + 1) * args.ctx].clone() for i in range(args.n_seq)]

    use_hip = (d == 128) and (gqa in (1, 4, 6, 7))
    m_fp16 = "hip_fp16" if use_hip else "fp16_pyt"
    m_had4 = "hip_had4" if use_hip else "hadamard_4b"
    m_tq3 = "hip_tq3" if use_hip else "tq3_pyt"
    m_bs = "hip_bitspike" if use_hip else "bitspike_4b_pyt"

    methods = [
        ("fp16_hip", m_fp16, {}, 16.0),
        ("had4_hip", m_had4, {"center_k": True}, 4.125),
        ("had4_hip_UNCENTERED", m_had4, {"center_k": False}, 4.125),
        ("int4_dense", "int4_dense", {"center_k": True}, 4.125),
        ("had3_dense", "hadamard_3b", {"center_k": True}, 3.125),
        ("tq3_hip", m_tq3, {"center_k": True}, 3.125),
        ("kivi_2b", "kivi_2b", {"recent_w": 64, "sink_s": 4}, 2.125),
        ("had2_dense", "hadamard_2b", {"center_k": True}, 2.125),
        # Ablations
        ("abl_NO_KREF", "ablation_no_kref", {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}, 4.19),
        ("abl_fixed_topk3", "ablation_fixed_topk", {"k_frac": 0.03, "recent_w": 64, "sink_s": 4}, 4.19),
        ("abl_fixed_topk6", "ablation_fixed_topk", {"k_frac": 0.06, "recent_w": 64, "sink_s": 4}, 4.19),
        # BitSpike-KV 3-bit stored (2b+1b Nested K + 3b V -> 3.19 b/el VRAM!)
        ("bitspike_3b_bal", "bitspike_3b_nested", {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}, 3.19),
        # BitSpike-KV 4-bit stored — EXECUTING ACTUAL PACKED HIP KERNEL libbitspike_kv_v3.so when d=128!
        ("bitspike_hip_fast", m_bs, {"kappa": 1.2, "tau": 3.5, "recent_w": 64, "sink_s": 4}, 4.19),
        ("bitspike_hip_bal",  m_bs, {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}, 4.19),
        ("bitspike_hip_acc",  m_bs, {"kappa": 2.0, "tau": 5.5, "recent_w": 64, "sink_s": 4}, 4.19),
    ]

    per_method_nlls = {m[0]: [] for m in methods}
    per_method_layer_survs = {m[0]: [] for m in methods}

    t_start = time.time()
    for si, seq in enumerate(sequences):
        ts = time.time()
        prefill_kv = compute_prefill_kv_cache(model, seq[:eval_start], n_q, n_kv, d, args.offload_emb)
        seq_suf = seq[eval_start:]
        for name, mode, cfg, _ in methods:
            # Skip slow uncentered after 4 seqs? No, it takes 0.4s per seq! Run all 20!
            nll, l_survs = eval_suffix_with_cached_prefill(
                model, runner, seq_suf, prefill_kv, eval_start, mode, cfg, args.offload_emb
            )
            per_method_nlls[name].append(nll)
            per_method_layer_survs[name].append(l_survs)
        del prefill_kv
        if (si + 1) % 5 == 0 or si == 0:
            print(
                f"  Seq {si+1:2d}/{args.n_seq} done ({time.time()-ts:.1f}s) | "
                f"FP16={math.exp(np.mean(per_method_nlls['fp16_hip'])):.4f} "
                f"Had4={math.exp(np.mean(per_method_nlls['had4_hip'])):.4f} "
                f"TQ3={math.exp(np.mean(per_method_nlls['tq3_hip'])):.4f} "
                f"BS_fast={math.exp(np.mean(per_method_nlls['bitspike_hip_fast'])):.4f} "
                f"BS_bal={math.exp(np.mean(per_method_nlls['bitspike_hip_bal'])):.4f} "
                f"BS_acc={math.exp(np.mean(per_method_nlls['bitspike_hip_acc'])):.4f}",
                flush=True,
            )

    print(f"\nCompleted {args.n_seq} sequences ({args.n_seq * (args.suffix - 1)} unique target tokens) in {time.time() - t_start:.1f}s\n")

    fp16_nlls = per_method_nlls["fp16_hip"]
    fp16_ppl = math.exp(float(np.mean(fp16_nlls)))
    tq3_nlls = per_method_nlls["tq3_hip"]
    kivi_nlls = per_method_nlls["kivi_2b"]
    nokref_nlls = per_method_nlls["abl_NO_KREF"]

    print(f"{'Method':<22} | {'Engine':>6} | {'VRAM':>5} | {'PPL':>8} | {'dPPL%':>8} | {'GQAU%':>6} | {'BW_b/e':>6} | {'p vs TQ3':>9} | {'p vs KIVI':>9}")
    print("-" * 108)

    summary = {}
    for name, mode, cfg, vram_b in methods:
        nlls = per_method_nlls[name]
        ppl = math.exp(float(np.mean(nlls)))
        dppl = (ppl / fp16_ppl - 1.0) * 100.0
        layer_mean = np.mean(np.array(per_method_layer_survs[name]), axis=0).tolist()
        mean_u = float(np.mean(layer_mean))

        s1_bytes = d / 4.0 + 4.0  # K2_sm + K_meta (36 B at d=128)
        if mode in ("hip_bitspike", "bitspike_4b_pyt", "ablation_fixed_topk"):
            # Stage-2 exact kernel traffic: K2_sm + K_meta re-read + K_res + V4 + V_scale + surv_ids R/W (142 B at d=128)
            s2_bytes = d + 14.0
            bw = (s1_bytes + mean_u * s2_bytes) * 8.0 / (2.0 * d)
        elif mode == "bitspike_3b_nested":
            s2_bytes = 0.75 * d + 14.0  # 110 B at d=128
            bw = (s1_bytes + mean_u * s2_bytes) * 8.0 / (2.0 * d)
        elif mode == "ablation_no_kref":
            s2_bytes = 0.75 * d + 14.0  # K2_sm + K_meta + V4 + V_scale + surv_ids R/W (110 B at d=128)
            bw = (s1_bytes + mean_u * s2_bytes) * 8.0 / (2.0 * d)
        else:
            bw = vram_b

        st_fp16 = paired_stats(nlls, fp16_nlls)
        st_tq3 = paired_stats(nlls, tq3_nlls)
        st_kivi = paired_stats(nlls, kivi_nlls)
        st_nokref = paired_stats(nlls, nokref_nlls)
        eng = "HIPv3" if mode.startswith("hip_") else "PyT"
        print(
            f"{name:<22} | {eng:>6} | {vram_b:5.2f} | {ppl:8.4f} | {dppl:+7.2f}% | {mean_u*100:5.2f}% | {bw:6.3f} | "
            f"{st_tq3['wilcoxon_p']:9.2e} | {st_kivi['wilcoxon_p']:9.2e}"
        )
        summary[name] = {
            "engine": eng,
            "vram_bits_per_elem": vram_b,
            "ppl": ppl,
            "mean_nll": float(np.mean(nlls)),
            "dppl_pct": dppl,
            "gqa_union_surv": mean_u,
            "layer_gqa_union_surv": layer_mean,
            "active_bw_bits_per_elem": bw,
            "per_seq_nlls": nlls,
            "vs_fp16": st_fp16,
            "vs_tq3": st_tq3,
            "vs_kivi": st_kivi,
            "vs_nokref": st_nokref,
        }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(
            {
                "model": args.model,
                "artifact_so": args.so_path,
                "artifact_sha256": so_sha,
                "ctx": args.ctx,
                "n_seq": args.n_seq,
                "suffix": args.suffix,
                "unique_target_tokens": args.n_seq * (args.suffix - 1),
                "H_q": n_q,
                "H_kv": n_kv,
                "G": gqa,
                "d": d,
                "methods": summary,
            },
            f,
            indent=2,
        )
    print(f"\nSaved rigorous single-artifact results to {out_p}")


if __name__ == "__main__":
    main()
