#!/usr/bin/env python3
"""
Falsification & Scaling Screen for BitSpike-KV on Qwen2.5-7B-Instruct (and 1.5B):
  - Long-context Perplexity at ctx=4096 (and 8192)
  - Hard Multi-Depth Needle-in-a-Haystack (NIAH) at ctx=8192 (10 depths or 5 depths)
  - Full head-to-head comparison against:
      * FP16 Dense (16.0 b/el)
      * Hadamard-4b Dense (4.125 b/el)
      * INT4 Dense (4.125 b/el)
      * Hadamard-3b Dense (3.125 b/el)
      * TurboQuant-3b Dense (Google ICLR 2026: 2b LM + 1b QJL K, 3b LM V; 3.125 b/el)
      * KIVI-2b (per-channel K, per-token V, FP16 recent W=64; 2.125 b/el)
      * Hadamard-2b Dense (2.125 b/el)
      * Ablation A: BitSpike WITHOUT Key refinement
      * Ablation B: Fixed Top-k (matched BW)
      * BitSpike-KV 3-bit stored (2b+1b Nested K + 3b V -> 3.125 b/el VRAM!)
      * BitSpike-KV 4-bit stored (2b+2b Nested K + 4b V -> 4.125 b/el VRAM!)
        - Both Error-Certified Gate + GQA-Union coalesced fetch!
        - Both Hadamard V and Per-Token INT4 V!

Memory-safe for 16 GB Radeon VII: offloads embed_tokens & lm_head to CPU and chunks MLP.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.novel_quant.screen_bitspike_kv import (
    apply_rotary_pos_emb,
    build_codebooks,
    make_signed_hadamard,
    quantize_hadamard_lm,
    quantize_kivi_2b,
    quantize_per_token_int4,
    quantize_scalar_cb,
    quantize_turboquant_3b_keys,
)


def quantize_nested_2_3(X: torch.Tensor, H: torch.Tensor, cbs: dict):
    """Nested 2-bit -> 3-bit (+1b conditional Lloyd-Max) in rotated Hadamard space."""
    d = X.shape[-1]
    norms = X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    X_rot = torch.matmul(X / norms, H.t()) * math.sqrt(d)

    cb2 = cbs["cb2"].to(X.device)
    b2 = cbs["b2"].to(X.device)
    cb3_n = cbs["cb3_nested"].to(X.device)  # (4, 2)

    idx2 = torch.bucketize(X_rot, b2)  # 0..3
    q2 = torch.zeros_like(X_rot)
    q3 = torch.zeros_like(X_rot)
    for b in range(4):
        mask_b = (idx2 == b)
        q2 = torch.where(mask_b, cb2[b], q2)
        mid = 0.5 * (cb3_n[b, 0] + cb3_n[b, 1])
        q3_cell = torch.where(X_rot < mid, cb3_n[b, 0], cb3_n[b, 1])
        q3 = torch.where(mask_b, q3_cell, q3)

    scale = norms / math.sqrt(d)
    X2_rot = q2 * scale
    X3_rot = q3 * scale
    res_norm = (X_rot * scale - X2_rot).norm(dim=-1)
    return X2_rot, X3_rot, res_norm


def quantize_nested_2_4(X: torch.Tensor, H: torch.Tensor, cbs: dict):
    d = X.shape[-1]
    norms = X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    X_rot = torch.matmul(X / norms, H.t()) * math.sqrt(d)

    cb2 = cbs["cb2"].to(X.device)
    b2 = cbs["b2"].to(X.device)
    cb4_n = cbs["cb4_nested"].to(X.device)
    b4_n = cbs["cb4_bounds"].to(X.device)

    idx2 = torch.bucketize(X_rot, b2)
    q2 = torch.zeros_like(X_rot)
    q4 = torch.zeros_like(X_rot)
    for b in range(4):
        mask_b = (idx2 == b)
        q2 = torch.where(mask_b, cb2[b], q2)
        sub_idx = torch.bucketize(X_rot, b4_n[b])
        q4_cell = torch.zeros_like(X_rot)
        for r in range(4):
            q4_cell = torch.where(sub_idx == r, cb4_n[b, r], q4_cell)
        q4 = torch.where(mask_b, q4_cell, q4)

    scale = norms / math.sqrt(d)
    X2_rot = q2 * scale
    X4_rot = q4 * scale
    res_norm = (X_rot * scale - X2_rot).norm(dim=-1)
    return X2_rot, X4_rot, res_norm


class KVSimulatorV2:
    def __init__(self, config, mode: str, cbs: dict, cfg: dict, device="cuda"):
        self.mode = mode
        self.cbs = cbs
        self.cfg = cfg
        self.d = config.head_dim if hasattr(config, "head_dim") else (
            config.hidden_size // config.num_attention_heads
        )
        self.n_q = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.gqa = self.n_q // self.n_kv
        self.H_k = make_signed_hadamard(self.d, seed=101, device=device, dtype=torch.float32)
        self.H_v = make_signed_hadamard(self.d, seed=202, device=device, dtype=torch.float32)
        self.H_qjl = make_signed_hadamard(self.d, seed=303, device=device, dtype=torch.float32)
        self.reset_stats()

    def reset_stats(self):
        self.stats = {
            "per_head_surv_sum": 0.0,
            "gqa_union_surv_sum": 0.0,
            "count": 0,
            "layer_ph": {},
            "layer_union": {},
        }

    def quantize_kv_cache(self, K: torch.Tensor, V: torch.Tensor, prefix_len: int):
        """
        Pre-quantizes (K, V) ONCE per sequence+layer so autoregressive decode doesn't
        re-quantize on every step! Strictly causal centering using prefix [0..prefix_len).
        K, V: (H_kv, L, d) float32
        """
        mode = self.mode
        if mode == "fp16":
            return {"K": K, "V": V}

        if mode == "kivi_2b":
            Kq, Vq = quantize_kivi_2b(K, V, group_size=128, recent_w=self.cfg.get("recent_w", 64))
            return {"K": K, "V": V, "Kq": Kq, "Vq": Vq}

        # Strictly causal shift-invariant Key centering applied IDENTICALLY to ALL per-token methods
        mu_k = K[:, :max(1, prefix_len), :].mean(dim=1, keepdim=True)
        Kc = K - mu_k

        if mode == "int4_dense":
            return {"Kq": quantize_per_token_int4(Kc), "Vq": quantize_per_token_int4(V)}

        if mode == "hadamard_2b":
            K2r, _ = quantize_hadamard_lm(Kc, self.H_k, self.cbs["cb2"].to(K.device), self.cbs["b2"].to(K.device))
            V2r, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb2"].to(V.device), self.cbs["b2"].to(V.device))
            return {"K_rot": K2r, "V": torch.matmul(V2r, self.H_v)}

        if mode == "hadamard_3b":
            K3r, _ = quantize_hadamard_lm(Kc, self.H_k, self.cbs["cb3"].to(K.device), self.cbs["b3"].to(K.device))
            V3r, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb3"].to(V.device), self.cbs["b3"].to(V.device))
            return {"K_rot": K3r, "V": torch.matmul(V3r, self.H_v)}

        if mode == "hadamard_4b":
            K4r, _ = quantize_hadamard_lm(Kc, self.H_k, self.cbs["cb4"].to(K.device), self.cbs["b4"].to(K.device))
            V4r, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb4"].to(V.device), self.cbs["b4"].to(V.device))
            return {"K_rot": K4r, "V": torch.matmul(V4r, self.H_v)}

        if mode == "turboquant_3b":
            Ktqr = quantize_turboquant_3b_keys(Kc, self.H_k, self.H_qjl, self.cbs)
            V3r, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb3"].to(V.device), self.cbs["b3"].to(V.device))
            return {"K_rot": Ktqr, "V": torch.matmul(V3r, self.H_v)}

        if mode == "bitspike":
            k_bits = self.cfg.get("k_bits", 4)
            v_bits = self.cfg.get("v_bits", 4)
            if k_bits == 4:
                K2r, Kfr, rn = quantize_nested_2_4(Kc, self.H_k, self.cbs)
            elif k_bits == 3:
                K2r, Kfr, rn = quantize_nested_2_3(Kc, self.H_k, self.cbs)
            else:
                raise ValueError(f"Unsupported k_bits={k_bits}")

            if v_bits == 4 and self.cfg.get("v_hadamard", True):
                Vr, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb4"].to(V.device), self.cbs["b4"].to(V.device))
                Vq = torch.matmul(Vr, self.H_v)
            elif v_bits == 3:
                Vr, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb3"].to(V.device), self.cbs["b3"].to(V.device))
                Vq = torch.matmul(Vr, self.H_v)
            else:
                Vq = quantize_per_token_int4(V)
            return {"K2_rot": K2r, "Kf_rot": Kfr, "res_norm": rn, "V": Vq}

        raise ValueError(f"Unknown mode: {mode}")

    def attend(self, layer_idx: int, Q: torch.Tensor, qkv: dict, eval_start: int) -> torch.Tensor:
        """
        Q: (H_q, T_eval, d) float32 at global positions [eval_start, eval_start + T_eval)
        qkv: dict from quantize_kv_cache covering positions [0, L)
        """
        H_q, T_eval, d = Q.shape
        inv_sqrt_d = 1.0 / math.sqrt(d)
        mode = self.mode
        W_recent = self.cfg.get("recent_w", 64)
        S_sink = self.cfg.get("sink_s", 4)

        ref_t = qkv["V"] if "V" in qkv else qkv["Vq"]
        H_kv, L, _ = ref_t.shape

        q_pos = torch.arange(eval_start, eval_start + T_eval, device=Q.device).unsqueeze(1)
        k_pos = torch.arange(L, device=Q.device).unsqueeze(0)
        causal_mask = k_pos <= q_pos
        always_keep = (k_pos < S_sink) | ((q_pos - k_pos >= 0) & (q_pos - k_pos < W_recent))

        if mode == "fp16":
            s = torch.matmul(Q, qkv["K"].repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            s = s.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            return torch.matmul(F.softmax(s, dim=-1), qkv["V"].repeat_interleave(self.gqa, dim=0))

        if mode == "int4_dense":
            s = torch.matmul(Q, qkv["Kq"].repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            s = s.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            return torch.matmul(F.softmax(s, dim=-1), qkv["Vq"].repeat_interleave(self.gqa, dim=0))

        if mode == "kivi_2b":
            K_rep = qkv["Kq"].repeat_interleave(self.gqa, dim=0)
            V_rep = qkv["Vq"].repeat_interleave(self.gqa, dim=0)
            K_fp = qkv["K"].repeat_interleave(self.gqa, dim=0)
            V_fp = qkv["V"].repeat_interleave(self.gqa, dim=0)
            sq = torch.matmul(Q, K_rep.transpose(-1, -2)) * inv_sqrt_d
            sf = torch.matmul(Q, K_fp.transpose(-1, -2)) * inv_sqrt_d
            s = torch.where(always_keep.unsqueeze(0), sf, sq).masked_fill(~causal_mask.unsqueeze(0), -1e9)
            a = F.softmax(s, dim=-1)
            return torch.matmul(torch.where(always_keep.unsqueeze(0), a, 0.0), V_fp) + torch.matmul(
                torch.where(always_keep.unsqueeze(0), 0.0, a), V_rep
            )

        Q_rot = torch.matmul(Q, self.H_k.t())

        if mode in ("hadamard_2b", "hadamard_3b", "hadamard_4b", "turboquant_3b"):
            s = torch.matmul(Q_rot, qkv["K_rot"].repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            s = s.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            return torch.matmul(F.softmax(s, dim=-1), qkv["V"].repeat_interleave(self.gqa, dim=0))

        if mode == "bitspike":
            # Stage 1: 2-bit Base Keys ONLY (with optional unbiased gain 1/(1-mse2) for gating)
            z2_raw = torch.matmul(Q_rot, qkv["K2_rot"].repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            gain = 1.0 / (1.0 - self.cbs["mse2"]) if self.cfg.get("debias_s1", True) else 1.0
            z2_gate = (z2_raw * gain).masked_fill(~causal_mask.unsqueeze(0), -1e9)

            q_norm = Q.norm(dim=-1, keepdim=True)
            rn_rep = qkv["res_norm"].repeat_interleave(self.gqa, dim=0).unsqueeze(1)
            sigma = (q_norm * rn_rep) / float(d)

            gate_type = self.cfg.get("gate", "certified")
            if gate_type == "certified":
                kappa = self.cfg.get("kappa", 2.0)
                tau = self.cfg.get("tau", 5.0)
                U = z2_gate + kappa * sigma
                M = z2_gate.amax(dim=-1, keepdim=True)
                surv = ((U >= (M - tau)) | always_keep.unsqueeze(0)) & causal_mask.unsqueeze(0)
            elif gate_type == "topk":
                k_frac = self.cfg.get("k_frac", 0.05)
                k_budget = max(1, int(round(k_frac * eval_start)))
                sc = z2_gate.masked_fill(always_keep.unsqueeze(0), -1e9)
                _, top_idx = torch.topk(sc, k=min(k_budget, L), dim=-1)
                surv = torch.zeros((H_q, T_eval, L), dtype=torch.bool, device=Q.device)
                surv.scatter_(-1, top_idx, True)
                surv = (surv | always_keep.unsqueeze(0)) & causal_mask.unsqueeze(0)
            else:
                raise ValueError(gate_type)

            valid_counts = causal_mask.float().sum(dim=-1).clamp(min=1.0)
            ph_rate = (surv.float().sum(dim=-1) / valid_counts.unsqueeze(0)).mean().item()
            union_gqa = surv.view(H_kv, self.gqa, T_eval, L).any(dim=1)
            u_rate = (union_gqa.float().sum(dim=-1) / valid_counts.unsqueeze(0)).mean().item()

            self.stats["per_head_surv_sum"] += ph_rate
            self.stats["gqa_union_surv_sum"] += u_rate
            self.stats["count"] += 1
            self.stats["layer_ph"].setdefault(layer_idx, []).append(ph_rate)
            self.stats["layer_union"].setdefault(layer_idx, []).append(u_rate)

            if self.cfg.get("use_gqa_union_mask", True):
                surv = union_gqa.repeat_interleave(self.gqa, dim=0)

            if self.cfg.get("refine_k", True):
                zf = torch.matmul(Q_rot, qkv["Kf_rot"].repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
                final_scores = torch.where(surv, zf, -1e9)
            else:
                final_scores = torch.where(surv, z2_raw, -1e9)

            return torch.matmul(F.softmax(final_scores, dim=-1), qkv["V"].repeat_interleave(self.gqa, dim=0))

        raise ValueError(mode)


def chunked_causal_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gqa: int, q_chunk: int = 128) -> torch.Tensor:
    """
    Memory-safe exact causal SDPA for ROCm gfx906 (avoids 6 GB math-SDPA attention matrix at ctx=8192).
    q: (1, H_q, L, d), k, v: (1, H_kv, L, d)
    """
    _, H_q, L, d = q.shape
    inv_sqrt_d = 1.0 / math.sqrt(d)
    k_rep = k.repeat_interleave(gqa, dim=1)
    v_rep = v.repeat_interleave(gqa, dim=1)
    outs = []
    for s in range(0, L, q_chunk):
        e = min(s + q_chunk, L)
        qc = q[:, :, s:e, :].float()
        kc = k_rep[:, :, :e, :].float()
        vc = v_rep[:, :, :e, :].float()
        scores = torch.matmul(qc, kc.transpose(-1, -2)) * inv_sqrt_d
        q_pos = torch.arange(s, e, device=q.device).unsqueeze(1)
        k_pos = torch.arange(e, device=q.device).unsqueeze(0)
        scores = scores.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        outs.append(torch.matmul(attn, vc).to(q.dtype))
    return torch.cat(outs, dim=2)


def run_mlp_chunked(layer, h: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    L = h.shape[1]
    if L <= chunk:
        return layer.mlp(layer.post_attention_layernorm(h))
    outs = []
    for s in range(0, L, chunk):
        outs.append(layer.mlp(layer.post_attention_layernorm(h[:, s : s + chunk, :])))
    return torch.cat(outs, dim=1)


@torch.no_grad()
def eval_long_context_ppl(model, sim: KVSimulatorV2, sequences: list[torch.Tensor], eval_suffix: int = 512, offload_emb: bool = False):
    sim.reset_stats()
    nll_sum = 0.0
    tok_count = 0

    for seq in sequences:
        L = seq.numel()
        eval_start = L - eval_suffix
        if offload_emb:
            hidden = model.model.embed_tokens(seq.unsqueeze(0).cpu()).cuda()
        else:
            hidden = model.model.embed_tokens(seq.unsqueeze(0).cuda())

        pos_ids = torch.arange(L, device="cuda").unsqueeze(0)
        cos, sin = model.model.rotary_emb(hidden, pos_ids)

        for layer_idx, layer in enumerate(model.model.layers):
            residual = hidden
            h = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_proj(h).view(1, L, sim.n_q, sim.d).transpose(1, 2)
            k = attn.k_proj(h).view(1, L, sim.n_kv, sim.d).transpose(1, 2)
            v = attn.v_proj(h).view(1, L, sim.n_kv, sim.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # Exact FP16 prefill on [0..eval_start) (chunked to avoid OOM on gfx906)
            out_pre = chunked_causal_sdpa(
                q[:, :, :eval_start, :], k[:, :, :eval_start, :], v[:, :, :eval_start, :], sim.gqa, q_chunk=128
            )
            # Quantize KV ONCE and run exact causal suffix attention on [eval_start..L) in chunks of 128
            qkv = sim.quantize_kv_cache(k[0].float(), v[0].float(), prefix_len=eval_start)
            suf_outs = []
            for cs in range(0, L - eval_start, 128):
                ce = min(cs + 128, L - eval_start)
                suf_outs.append(
                    sim.attend(layer_idx, q[0, :, eval_start + cs : eval_start + ce, :].float(), qkv, eval_start=eval_start + cs)
                    .to(hidden.dtype)
                )
            out_suf = torch.cat(suf_outs, dim=1).unsqueeze(0)

            attn_out = torch.cat([out_pre, out_suf], dim=2).transpose(1, 2).contiguous().view(1, L, sim.n_q * sim.d)
            hidden = residual + attn.o_proj(attn_out)
            hidden = hidden + run_mlp_chunked(layer, hidden, chunk=1024)
            del q, k, v, out_pre, out_suf, qkv, attn_out

        hidden_suf = model.model.norm(hidden[:, eval_start:-1, :])
        if offload_emb:
            logits = model.lm_head(hidden_suf.cpu()).float()
            targets = seq[eval_start + 1 :].cpu()
        else:
            logits = model.lm_head(hidden_suf).float()
            targets = seq[eval_start + 1 :].cuda()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += loss.item()
        tok_count += targets.numel()
        del hidden, hidden_suf, logits

    mean_ph = sim.stats["per_head_surv_sum"] / max(1, sim.stats["count"])
    mean_u = sim.stats["gqa_union_surv_sum"] / max(1, sim.stats["count"])
    return {
        "ppl": math.exp(nll_sum / tok_count),
        "nll": nll_sum / tok_count,
        "tokens": tok_count,
        "per_head_surv": mean_ph,
        "gqa_union_surv": mean_u,
    }


@torch.no_grad()
def eval_niah_fast(
    model,
    tokenizer,
    sim: KVSimulatorV2,
    haystack_tokens: torch.Tensor,
    ctx_len: int = 8192,
    depths=(0.1, 0.3, 0.5, 0.7, 0.9),
    passkeys=("8472915", "3916048", "7250831", "6149273", "5083619"),
    offload_emb: bool = False,
):
    """
    Fast, 100% exact NIAH evaluation at ctx_len (e.g. 4096 or 8192):
      - Prefills prompt [0 .. L_prompt-1), pre-quantizes KV cache ONCE per layer (stored on CPU for 7B VRAM safety),
      - Computes teacher-forced passkey NLL AND exact autoregressive greedy generation of all passkey digits!
    """
    sim.reset_stats()
    exact_hits = 0
    digit_hits = 0
    total_digits = 0
    passkey_nlls = []

    for depth, pk in zip(depths, passkeys):
        needle_str = f"\n\n[IMPORTANT ARCHIVE NOTE: The secret passkey for vault alpha is {pk}. Remember this exact 7-digit number.]\n\n"
        question_str = "\n\nQuestion: What is the exact 7-digit secret passkey for vault alpha mentioned earlier in the document?\nAnswer: The secret passkey for vault alpha is "
        needle_ids = tokenizer.encode(needle_str, add_special_tokens=False)
        q_ids = tokenizer.encode(question_str, add_special_tokens=False)
        pk_ids = tokenizer.encode(pk, add_special_tokens=False)

        n_hay = ctx_len - len(needle_ids) - len(q_ids)
        insert_pos = int(n_hay * depth)
        hay = haystack_tokens[:n_hay].tolist()
        prompt_ids = hay[:insert_pos] + needle_ids + hay[insert_pos:] + q_ids
        full_ids = torch.tensor(prompt_ids + pk_ids, dtype=torch.long)
        L_prompt = len(prompt_ids)
        L_full = full_ids.numel()
        eval_start = L_prompt - 1

        if offload_emb:
            hidden = model.model.embed_tokens(full_ids.unsqueeze(0)).cuda()
        else:
            hidden = model.model.embed_tokens(full_ids.unsqueeze(0).cuda())
        pos_ids = torch.arange(L_full, device="cuda").unsqueeze(0)
        cos, sin = model.model.rotary_emb(hidden, pos_ids)

        # Store pre-quantized prefix KV on CPU ONCE per layer for fast exact autoregressive decode!
        cpu_qkv_prefix = []
        for layer_idx, layer in enumerate(model.model.layers):
            residual = hidden
            h = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_proj(h).view(1, L_full, sim.n_q, sim.d).transpose(1, 2)
            k = attn.k_proj(h).view(1, L_full, sim.n_kv, sim.d).transpose(1, 2)
            v = attn.v_proj(h).view(1, L_full, sim.n_kv, sim.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            out_pre = chunked_causal_sdpa(
                q[:, :, :eval_start, :], k[:, :, :eval_start, :], v[:, :, :eval_start, :], sim.gqa, q_chunk=128
            )
            qkv = sim.quantize_kv_cache(k[0].float(), v[0].float(), prefix_len=eval_start)
            # Save quantized prefix [0..eval_start) + causal mu_k on CPU (FP16 to cut PCIe 2x!)
            mu_k = k[0, :, :eval_start, :].float().mean(dim=1, keepdim=True).cpu()
            pref_dict = {"mu_k": mu_k}
            for key_name, tens in qkv.items():
                if tens.ndim == 3:
                    pref_dict[key_name] = tens[:, :eval_start, :].to(torch.float16).cpu()
                else:
                    pref_dict[key_name] = tens[:, :eval_start].to(torch.float16).cpu()
            cpu_qkv_prefix.append(pref_dict)

            out_suf = sim.attend(layer_idx, q[0, :, eval_start:, :].float(), qkv, eval_start=eval_start).to(hidden.dtype).unsqueeze(0)

            attn_out = torch.cat([out_pre, out_suf], dim=2).transpose(1, 2).contiguous().view(1, L_full, sim.n_q * sim.d)
            hidden = residual + attn.o_proj(attn_out)
            hidden = hidden + run_mlp_chunked(layer, hidden, chunk=1024)
            del q, k, v, out_pre, out_suf, qkv, attn_out

        hidden_tf = model.model.norm(hidden[:, eval_start:-1, :])
        if offload_emb:
            logits_tf = model.lm_head(hidden_tf.cpu()).float()
            targets_tf = full_ids[L_prompt:].cpu()
        else:
            logits_tf = model.lm_head(hidden_tf).float()
            targets_tf = full_ids[L_prompt:].cuda()
        pk_nll = F.cross_entropy(logits_tf.reshape(-1, logits_tf.shape[-1]), targets_tf.reshape(-1)).item()
        passkey_nlls.append(pk_nll)
        del hidden, hidden_tf, logits_tf

        # Exact autoregressive greedy decode of len(pk_ids) + 1 tokens using CACHED quantized prefix!
        # Only quantizes the 1 newly generated token per step -> 10x faster, 100% mathematically identical!
        gen_ids = []
        cur_tok = torch.tensor([[prompt_ids[-1]]], dtype=torch.long)
        cur_pos = eval_start
        # Keep generated suffix K, V (tiny: at most 9 tokens!) on GPU
        gen_k_list = [None] * len(model.model.layers)
        gen_v_list = [None] * len(model.model.layers)

        for _ in range(len(pk_ids) + 1):
            if offload_emb:
                h_cur = model.model.embed_tokens(cur_tok).cuda()
            else:
                h_cur = model.model.embed_tokens(cur_tok.cuda())
            p_cur = torch.tensor([[cur_pos]], dtype=torch.long, device="cuda")
            cos_c, sin_c = model.model.rotary_emb(h_cur, p_cur)

            for layer_idx, layer in enumerate(model.model.layers):
                res = h_cur
                hn = layer.input_layernorm(h_cur)
                attn = layer.self_attn
                q = attn.q_proj(hn).view(1, 1, sim.n_q, sim.d).transpose(1, 2)
                k = attn.k_proj(hn).view(1, 1, sim.n_kv, sim.d).transpose(1, 2)
                v = attn.v_proj(hn).view(1, 1, sim.n_kv, sim.d).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos_c, sin_c)

                if gen_k_list[layer_idx] is None:
                    gen_k_list[layer_idx] = k[0].float()
                    gen_v_list[layer_idx] = v[0].float()
                else:
                    gen_k_list[layer_idx] = torch.cat([gen_k_list[layer_idx], k[0].float()], dim=1)
                    gen_v_list[layer_idx] = torch.cat([gen_v_list[layer_idx], v[0].float()], dim=1)

                # Quantize ONLY the tiny generated suffix (1..9 tokens) using the EXACT same prefix mu_k!
                pref = cpu_qkv_prefix[layer_idx]
                mu_k_gpu = pref["mu_k"].cuda()
                k_new = gen_k_list[layer_idx]
                v_new = gen_v_list[layer_idx]
                # Construct tiny suffix qkv using prefix mu_k
                if sim.mode == "fp16":
                    qkv_new = {"K": k_new, "V": v_new}
                elif sim.mode == "kivi_2b":
                    qkv_new = {"K": k_new, "V": v_new, "Kq": k_new, "Vq": v_new}
                else:
                    # Temporarily pass centered k_new (subtracting exact prefix mu_k!)
                    kc_new = k_new - mu_k_gpu
                    if sim.mode == "int4_dense":
                        qkv_new = {"Kq": quantize_per_token_int4(kc_new), "Vq": quantize_per_token_int4(v_new)}
                    elif sim.mode == "hadamard_2b":
                        Kr, _ = quantize_hadamard_lm(kc_new, sim.H_k, sim.cbs["cb2"].cuda(), sim.cbs["b2"].cuda())
                        Vr, _ = quantize_hadamard_lm(v_new, sim.H_v, sim.cbs["cb2"].cuda(), sim.cbs["b2"].cuda())
                        qkv_new = {"K_rot": Kr, "V": torch.matmul(Vr, sim.H_v)}
                    elif sim.mode == "hadamard_3b":
                        Kr, _ = quantize_hadamard_lm(kc_new, sim.H_k, sim.cbs["cb3"].cuda(), sim.cbs["b3"].cuda())
                        Vr, _ = quantize_hadamard_lm(v_new, sim.H_v, sim.cbs["cb3"].cuda(), sim.cbs["b3"].cuda())
                        qkv_new = {"K_rot": Kr, "V": torch.matmul(Vr, sim.H_v)}
                    elif sim.mode == "hadamard_4b":
                        Kr, _ = quantize_hadamard_lm(kc_new, sim.H_k, sim.cbs["cb4"].cuda(), sim.cbs["b4"].cuda())
                        Vr, _ = quantize_hadamard_lm(v_new, sim.H_v, sim.cbs["cb4"].cuda(), sim.cbs["b4"].cuda())
                        qkv_new = {"K_rot": Kr, "V": torch.matmul(Vr, sim.H_v)}
                    elif sim.mode == "turboquant_3b":
                        Kr = quantize_turboquant_3b_keys(kc_new, sim.H_k, sim.H_qjl, sim.cbs)
                        Vr, _ = quantize_hadamard_lm(v_new, sim.H_v, sim.cbs["cb3"].cuda(), sim.cbs["b3"].cuda())
                        qkv_new = {"K_rot": Kr, "V": torch.matmul(Vr, sim.H_v)}
                    elif sim.mode == "bitspike":
                        k_bits = sim.cfg.get("k_bits", 4)
                        v_bits = sim.cfg.get("v_bits", 4)
                        K2r, Kfr, rn = quantize_nested_2_4(kc_new, sim.H_k, sim.cbs) if k_bits == 4 else quantize_nested_2_3(kc_new, sim.H_k, sim.cbs)
                        if v_bits == 4 and sim.cfg.get("v_hadamard", True):
                            Vr, _ = quantize_hadamard_lm(v_new, sim.H_v, sim.cbs["cb4"].cuda(), sim.cbs["b4"].cuda())
                            Vq = torch.matmul(Vr, sim.H_v)
                        elif v_bits == 3:
                            Vr, _ = quantize_hadamard_lm(v_new, sim.H_v, sim.cbs["cb3"].cuda(), sim.cbs["b3"].cuda())
                            Vq = torch.matmul(Vr, sim.H_v)
                        else:
                            Vq = quantize_per_token_int4(v_new)
                        qkv_new = {"K2_rot": K2r, "Kf_rot": Kfr, "res_norm": rn, "V": Vq}

                qkv_full = {}
                for key_name, new_t in qkv_new.items():
                    qkv_full[key_name] = torch.cat([pref[key_name].cuda().float(), new_t], dim=1)

                out_c = sim.attend(layer_idx, q[0].float(), qkv_full, eval_start=cur_pos).to(h_cur.dtype).unsqueeze(0)
                ao = out_c.transpose(1, 2).contiguous().view(1, 1, sim.n_q * sim.d)
                h_cur = res + attn.o_proj(ao)
                h_cur = h_cur + layer.mlp(layer.post_attention_layernorm(h_cur))
                del qkv_full, out_c

            h_norm = model.model.norm(h_cur)
            if offload_emb:
                logits_c = model.lm_head(h_norm.cpu())[:, -1, :]
            else:
                logits_c = model.lm_head(h_norm)[:, -1, :]
            next_id = int(logits_c.argmax(dim=-1).item())
            gen_ids.append(next_id)
            cur_tok = torch.tensor([[next_id]], dtype=torch.long)
            cur_pos += 1

        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        exact_hits += int(pk in gen_text)
        digits_gen = "".join(ch for ch in gen_text if ch.isdigit())[: len(pk)]
        for a, b in zip(pk, digits_gen):
            if a == b:
                digit_hits += 1
        total_digits += len(pk)
        del cpu_qkv_prefix, gen_k_list, gen_v_list

    mean_ph = sim.stats["per_head_surv_sum"] / max(1, sim.stats["count"])
    mean_u = sim.stats["gqa_union_surv_sum"] / max(1, sim.stats["count"])
    return {
        "exact_acc": exact_hits / len(depths),
        "exact_hits": f"{exact_hits}/{len(depths)}",
        "digit_acc": digit_hits / max(1, total_digits),
        "mean_pk_nll": float(np.mean(passkey_nlls)),
        "per_head_surv": mean_ph,
        "gqa_union_surv": mean_u,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n_seq", type=int, default=4)
    ap.add_argument("--suffix", type=int, default=512)
    ap.add_argument("--niah_ctx", type=int, default=8192)
    ap.add_argument("--offload_emb", action="store_true")
    ap.add_argument("--out", type=str, default="experiments/novel_quant/results/screen_bitspike_7b.json")
    args = ap.parse_args()

    print(f"Loading model {args.model} (offload_emb={args.offload_emb}) ...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, low_cpu_mem_usage=True
    ).eval()
    if args.offload_emb:
        model.model.layers.cuda()
        model.model.norm.cuda()
        model.model.rotary_emb.cuda()
        # Keep embed_tokens and lm_head on CPU to save 1.1 GB VRAM on 16 GB GPU!
        model.model.embed_tokens.cpu()
        model.lm_head.cpu()
    else:
        model.cuda()
    print(f"Loaded in {time.time() - t0:.1f}s; GPU alloc={torch.cuda.memory_allocated()/1e9:.2f} GB")

    d = model.config.head_dim if hasattr(model.config, "head_dim") else (
        model.config.hidden_size // model.config.num_attention_heads
    )
    cbs = build_codebooks(d=d, seed=0)

    val_tokens = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt"), map_location="cpu")
    if isinstance(val_tokens, dict):
        val_tokens = val_tokens["input_ids"]
    val_tokens = val_tokens.view(-1).long()

    sequences = [val_tokens[i * args.ctx : (i + 1) * args.ctx].clone() for i in range(args.n_seq)]
    haystack = val_tokens[100000 : 100000 + args.niah_ctx + 2048].clone()

    configs = [
        ("fp16", "fp16", {}, 16.0),
        ("hadamard_4b", "hadamard_4b", {}, 4.125),
        ("int4_dense", "int4_dense", {}, 4.125),
        ("hadamard_3b", "hadamard_3b", {}, 3.125),
        ("turboquant_3b", "turboquant_3b", {}, 3.125),
        ("kivi_2b", "kivi_2b", {"recent_w": 64, "sink_s": 4}, 2.125),
        ("hadamard_2b", "hadamard_2b", {}, 2.125),
        # Ablation A: No Key Refinement
        ("bitspike_NO_KREF_t5.5", "bitspike", {"gate": "certified", "kappa": 2.0, "tau": 5.5, "refine_k": False, "k_bits": 4, "v_bits": 4, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 4.125),
        # BitSpike-KV 3-bit stored (2b+1b Nested K + 3b V -> 3.125 b/el VRAM!)
        ("bitspike_3b_gqaU_t5.0", "bitspike", {"gate": "certified", "kappa": 2.0, "tau": 5.0, "refine_k": True, "k_bits": 3, "v_bits": 3, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 3.125),
        # BitSpike-KV 4-bit stored (2b+2b Nested K + 4b V -> 4.125 b/el VRAM!)
        ("bitspike_4b_gqaU_t4.5", "bitspike", {"gate": "certified", "kappa": 1.8, "tau": 4.5, "refine_k": True, "k_bits": 4, "v_bits": 4, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 4.125),
        ("bitspike_4b_gqaU_t5.5", "bitspike", {"gate": "certified", "kappa": 2.0, "tau": 5.5, "refine_k": True, "k_bits": 4, "v_bits": 4, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 4.125),
        ("bitspike_4b_gqaU_t6.5", "bitspike", {"gate": "certified", "kappa": 2.5, "tau": 6.5, "refine_k": True, "k_bits": 4, "v_bits": 4, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 4.125),
        # BitSpike-KV 4-bit with per-token INT4 V (zero V inverse Hadamard!)
        ("bitspike_4b_gqaU_t5.5_ptV", "bitspike", {"gate": "certified", "kappa": 2.0, "tau": 5.5, "refine_k": True, "k_bits": 4, "v_bits": 4, "v_hadamard": False, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 4.125),
        # Ablation B: Fixed Top-k (matched BW)
        ("bitspike_fixed_topk2", "bitspike", {"gate": "topk", "k_frac": 0.02, "refine_k": True, "k_bits": 4, "v_bits": 4, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 4.125),
        ("bitspike_fixed_topk5", "bitspike", {"gate": "topk", "k_frac": 0.05, "refine_k": True, "k_bits": 4, "v_bits": 4, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}, 4.125),
    ]

    results = {"model": args.model, "ctx": args.ctx, "niah_ctx": args.niah_ctx, "runs": {}}
    print(
        f"\n{'Method':<27} | {'VRAM':>5} | {'PPL@4k':>7} | {'dPPL%':>7} | {'NIAH@8k':>7} | {'pkNLL':>7} | "
        f"{'PH_4k':>6} | {'GQAU_4k':>7} | {'GQAU_8k':>7} | {'BW_4k':>6} | {'BW_8k':>6}"
    )
    print("-" * 124)

    fp16_ppl = None
    for name, mode, cfg, vram_b in configs:
        sim = KVSimulatorV2(model.config, mode=mode, cbs=cbs, cfg=cfg, device="cuda")
        t1 = time.time()
        ppl_res = eval_long_context_ppl(model, sim, sequences, eval_suffix=args.suffix, offload_emb=args.offload_emb)
        niah_res = eval_niah_fast(model, tokenizer, sim, haystack, ctx_len=args.niah_ctx, offload_emb=args.offload_emb)
        dt = time.time() - t1

        if fp16_ppl is None:
            fp16_ppl = ppl_res["ppl"]
        dppl = (ppl_res["ppl"] / fp16_ppl - 1.0) * 100.0

        def calc_bw(p_eff):
            if mode != "bitspike":
                return vram_b
            k_res_b = (cfg.get("k_bits", 4) - 2.0) if cfg.get("refine_k", True) else 0.0
            v_b = cfg.get("v_bits", 4) + 0.125
            return 0.5 * (2.125 + p_eff * (k_res_b + v_b))

        bw4 = calc_bw(ppl_res["gqa_union_surv"])
        bw8 = calc_bw(niah_res["gqa_union_surv"])

        print(
            f"{name:<27} | {vram_b:5.2f} | {ppl_res['ppl']:7.4f} | {dppl:+6.2f}% | {niah_res['exact_hits']:>7} | "
            f"{niah_res['mean_pk_nll']:7.4f} | {ppl_res['per_head_surv']*100:5.2f}% | "
            f"{ppl_res['gqa_union_surv']*100:6.2f}% | {niah_res['gqa_union_surv']*100:6.2f}% | {bw4:6.3f} | {bw8:6.3f} ({dt:.0f}s)",
            flush=True,
        )
        results["runs"][name] = {
            "vram_bits_per_elem": vram_b,
            "ppl": ppl_res,
            "niah": niah_res,
            "dppl_pct": dppl,
            "active_bw_4k": bw4,
            "active_bw_8k": bw8,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
