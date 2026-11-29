#!/usr/bin/env python3
"""
Fast Falsification Screen for BitSpike-KV:
  Error-Certified Progressive Nested Bit-Plane KV-Cache (2b->4b Key Refinement + Sparse 4b Value Fetch)

Tests BOTH:
  1. Long-context Perplexity (ctx=4096, suffix=512 causal decode evaluation on real text from val.pt)
  2. Multi-Depth Needle-in-a-Haystack (NIAH) retrieval at ctx=4096 & 8192 (exact match + passkey NLL)
  3. Exact per-head AND GQA-group union survival rates across all layers!

Baselines compared head-to-head on the EXACT same sequences:
  - FP16 Dense (upper bound)
  - Hadamard-4b Dense (same ~4.1b VRAM as BitSpike-KV, 100% dense reads)
  - TurboQuant-3b (Google ICLR 2026: Hadamard 2b Lloyd-Max + 1b QJL on K, 3b Hadamard Lloyd-Max V)
  - Hadamard-2b Dense (2b Lloyd-Max K & V)
  - KIVI-2b (per-channel g=128 K, per-token V, W=64 recent FP16)
  - Ablation A: BitSpike-KV WITHOUT +2b Key Refinement (2b K + gate + sparse 4b V)
  - Ablation B: Fixed Top-k (matched survival rate, WITH +2b Key Refinement + sparse 4b V)
  - BitSpike-KV (Error-Certified Gate + 2b->4b Nested Key Refinement + Sparse 4b V, both per-head & GQA-union)
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Exact Walsh-Hadamard & Nested Conditional 2-bit -> 4-bit Lloyd-Max
# ---------------------------------------------------------------------------

def make_hadamard(d: int, device="cpu", dtype=torch.float32) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(d)
    return H.to(device=device, dtype=dtype)


def make_signed_hadamard(d: int, seed: int = 42, device="cpu", dtype=torch.float32) -> torch.Tensor:
    """Deterministic Rademacher-signed Walsh-Hadamard orthogonal matrix H @ diag(s)."""
    g = torch.Generator().manual_seed(seed)
    signs = torch.randint(0, 2, (d,), generator=g, dtype=torch.float32) * 2.0 - 1.0
    H = make_hadamard(d, device="cpu", dtype=torch.float32)
    return (H * signs.unsqueeze(0)).to(device=device, dtype=dtype)


def solve_1d_lloyd_max(samples: np.ndarray, k: int, n_iter: int = 60):
    """Exact 1D Lloyd-Max on empirical samples from the target marginal."""
    qs = np.linspace(0.5 / k, 1.0 - 0.5 / k, k)
    c = np.quantile(samples, qs).astype(np.float64)
    for _ in range(n_iter):
        bounds = 0.5 * (c[:-1] + c[1:])
        idx = np.searchsorted(bounds, samples)
        new_c = np.empty_like(c)
        for i in range(k):
            m = samples[idx == i]
            new_c[i] = m.mean() if m.size > 0 else c[i]
        if np.max(np.abs(new_c - c)) < 1e-7:
            c = new_c
            break
        c = new_c
    bounds = 0.5 * (c[:-1] + c[1:])
    idx = np.searchsorted(bounds, samples)
    mse = float(np.mean((samples - c[idx]) ** 2))
    return c, bounds, mse


def build_codebooks(d: int = 128, seed: int = 0):
    """
    Build exact data-oblivious codebooks for coordinates of a uniformly random
    unit sphere vector scaled by sqrt(d) (exact Beta/sphere marginal for dim d!).
    Returns:
      - cb2: (4,) symmetric 2-bit Lloyd-Max centroids
      - cb3: (8,) 3-bit Lloyd-Max centroids
      - cb4: (16,) unconstrained 4-bit Lloyd-Max centroids
      - cb4_nested: (4, 4) conditional 4-bit centroids inside each 2-bit Voronoi cell
      - cb4_res: (4, 4) residual deltas cb4_nested[b, r] - cb2[b]
    """
    rng = np.random.default_rng(seed)
    # Exact random unit sphere coordinates scaled by sqrt(d)
    z = rng.standard_normal((200000, d))
    z = z / np.linalg.norm(z, axis=1, keepdims=True) * math.sqrt(d)
    samples = z[:, :4].reshape(-1)  # 800k exact sphere-marginal samples

    # Enforce exact symmetry on samples by mirroring
    sym_samples = np.concatenate([samples, -samples])

    cb2, b2, mse2 = solve_1d_lloyd_max(sym_samples, 4)
    cb3, b3, mse3 = solve_1d_lloyd_max(sym_samples, 8)
    cb4, b4, mse4 = solve_1d_lloyd_max(sym_samples, 16)

    # Nested conditional 4-bit inside each of the 4 Voronoi cells of cb2!
    idx2 = np.searchsorted(b2, sym_samples)
    cb4_nested = np.zeros((4, 4), dtype=np.float64)
    cb4_bounds = np.zeros((4, 3), dtype=np.float64)
    nested_err_sq = 0.0
    for b in range(4):
        cell_s = sym_samples[idx2 == b]
        c_sub, b_sub, _ = solve_1d_lloyd_max(cell_s, 4)
        cb4_nested[b] = c_sub
        cb4_bounds[b] = b_sub
        sub_idx = np.searchsorted(b_sub, cell_s)
        nested_err_sq += np.sum((cell_s - c_sub[sub_idx]) ** 2)
    mse4_nested = float(nested_err_sq / sym_samples.size)

    # Also build 2b + 1b nested (3-bit nested) for comparison
    cb3_nested = np.zeros((4, 2), dtype=np.float64)
    nested3_err_sq = 0.0
    for b in range(4):
        cell_s = sym_samples[idx2 == b]
        c_sub, b_sub, _ = solve_1d_lloyd_max(cell_s, 2)
        cb3_nested[b] = c_sub
        sub_idx = np.searchsorted(b_sub, cell_s)
        nested3_err_sq += np.sum((cell_s - c_sub[sub_idx]) ** 2)
    mse3_nested = float(nested3_err_sq / sym_samples.size)

    print(
        f"[Codebooks d={d}] MSE: 2b={mse2:.5f}, 3b={mse3:.5f} (nested 2+1b={mse3_nested:.5f}), "
        f"4b={mse4:.5f} (nested 2+2b={mse4_nested:.5f}, ratio={mse4_nested/mse4:.4f}x)"
    )
    return {
        "cb2": torch.tensor(cb2, dtype=torch.float32),
        "b2": torch.tensor(b2, dtype=torch.float32),
        "cb3": torch.tensor(cb3, dtype=torch.float32),
        "b3": torch.tensor(b3, dtype=torch.float32),
        "cb4": torch.tensor(cb4, dtype=torch.float32),
        "b4": torch.tensor(b4, dtype=torch.float32),
        "cb4_nested": torch.tensor(cb4_nested, dtype=torch.float32),
        "cb4_bounds": torch.tensor(cb4_bounds, dtype=torch.float32),
        "cb3_nested": torch.tensor(cb3_nested, dtype=torch.float32),
        "mse2": mse2,
        "mse3": mse3,
        "mse4": mse4,
        "mse4_nested": mse4_nested,
    }


def quantize_scalar_cb(x: torch.Tensor, cb: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    """
    Safe ROCm-compatible scalar codebook quantization (avoids large index_select bugs).
    x: (..., d) normalized so coordinates have unit variance (~N(0,1)).
    """
    # Use bucketize on boundaries -> integer indices in [0, K-1]
    idx = torch.bucketize(x, bounds)
    out = torch.zeros_like(x)
    for k in range(cb.numel()):
        out = torch.where(idx == k, cb[k], out)
    return out


def quantize_hadamard_lm(X: torch.Tensor, H: torch.Tensor, cb: torch.Tensor, bounds: torch.Tensor):
    """
    Rotate X (..., d) by H, unit-normalize per token, quantize coordinates with cb.
    Returns (X_hat_rot, norms) where X_hat_rot is in rotated space (still scaled by norms).
    """
    d = X.shape[-1]
    norms = X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    X_rot = torch.matmul(X / norms, H.t()) * math.sqrt(d)
    q = quantize_scalar_cb(X_rot, cb, bounds)
    return q * (norms / math.sqrt(d)), norms.squeeze(-1)


def quantize_nested_2_4(X: torch.Tensor, H: torch.Tensor, cbs: dict):
    """
    Nested 2-bit -> 4-bit conditional Lloyd-Max in rotated Hadamard space.
    Returns:
      X2_rot: 2-bit reconstructed rotated vector (..., d)
      X4_rot: 4-bit nested reconstructed rotated vector (..., d)
      res_norm: exact L2 residual norm ||X_rot - X2_rot||_2 (...,)
    """
    d = X.shape[-1]
    norms = X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    X_rot = torch.matmul(X / norms, H.t()) * math.sqrt(d)

    cb2 = cbs["cb2"].to(X.device)
    b2 = cbs["b2"].to(X.device)
    cb4_n = cbs["cb4_nested"].to(X.device)
    b4_n = cbs["cb4_bounds"].to(X.device)

    idx2 = torch.bucketize(X_rot, b2)  # 0..3
    q2 = torch.zeros_like(X_rot)
    q4 = torch.zeros_like(X_rot)
    for b in range(4):
        mask_b = (idx2 == b)
        q2 = torch.where(mask_b, cb2[b], q2)
        sub_idx = torch.bucketize(X_rot, b4_n[b])  # 0..3
        q4_cell = torch.zeros_like(X_rot)
        for r in range(4):
            q4_cell = torch.where(sub_idx == r, cb4_n[b, r], q4_cell)
        q4 = torch.where(mask_b, q4_cell, q4)

    scale = norms / math.sqrt(d)
    X2_rot = q2 * scale
    X4_rot = q4 * scale
    X_rot_scaled = X_rot * scale
    res_norm = (X_rot_scaled - X2_rot).norm(dim=-1)
    return X2_rot, X4_rot, res_norm


def quantize_turboquant_3b_keys(X: torch.Tensor, H: torch.Tensor, H_qjl: torch.Tensor, cbs: dict):
    """
    TurboQuant-3b (Google ICLR 2026) on Keys:
      2-bit Lloyd-Max in Hadamard space + 1-bit QJL unbiased inner-product correction on residual!
      For dot product <q, k>: <H q, X2_rot> + sqrt(pi/2)/d * ||r||_2 * <S q, sign(S r)>
      Equivalently, represent k_hat_rot = X2_rot + (sqrt(pi/2)/d * ||r||_2) * H_rot_back(sign(S r))
    Returns effective reconstructed key in H-rotated space so <H q, k_eff> is EXACT TurboQuant-3b inner product!
    """
    d = X.shape[-1]
    norms = X.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    X_rot = torch.matmul(X / norms, H.t()) * math.sqrt(d)

    cb2 = cbs["cb2"].to(X.device)
    b2 = cbs["b2"].to(X.device)
    q2 = quantize_scalar_cb(X_rot, cb2, b2)
    scale = norms / math.sqrt(d)
    X2_rot = q2 * scale
    r_rot = X_rot * scale - X2_rot
    r_norm = r_rot.norm(dim=-1, keepdim=True)

    # 1-bit QJL projection using independent Gaussian / signed-Hadamard matrix S = H_qjl * sqrt(d)
    # Using orthogonal signed Hadamard S (normalized rows of norm sqrt(d), entries +-1):
    # E[<S q, sign(S r)>] * sqrt(pi/2) / d = <q, r> / ||r||_2
    proj = torch.matmul(r_rot, H_qjl.t())
    sgn = torch.where(proj >= 0, 1.0, -1.0)
    # Map back to H-rotated space: S^T sgn * (sqrt(pi/2) / sqrt(d)) * r_norm
    # Wait: check exact scaling! If H_qjl is orthonormal (||row||=1), then for Gaussian S = sqrt(d)*H_qjl,
    # for unit u,v: E[sum_j (S u)_j sign((S v)_j)] = sqrt(2/pi) * d * <u, v>
    # Since H_qjl = S / sqrt(d): E[sum_j (H_qjl u)_j sign((H_qjl v)_j)] = sqrt(2/pi) * sqrt(d) * <u, v>
    # Therefore unbiased estimator of <q_rot, r_rot> is:
    #   r_norm * sqrt(pi/2) / sqrt(d) * <H_qjl q_rot, sign(H_qjl r_rot)>
    #   = <q_rot, (r_norm * sqrt(pi/2) / sqrt(d)) * (sign(H_qjl r_rot) @ H_qjl)>
    qjl_corr = torch.matmul(sgn, H_qjl) * (r_norm * math.sqrt(math.pi / 2.0) / math.sqrt(d))
    return X2_rot + qjl_corr


def quantize_kivi_2b(K: torch.Tensor, V: torch.Tensor, group_size: int = 128, recent_w: int = 64):
    """
    KIVI-2b causal simulation:
      - Keys: per-channel asymmetric 2-bit in causal groups of `group_size` tokens.
      - Values: per-token asymmetric 2-bit.
      - Last `recent_w` tokens kept in FP16 (we handle recent window causally per query or on prefix).
    K, V: (H_kv, L, d) float32
    """
    H_kv, L, d = K.shape
    K_q = K.clone()
    n_groups = L // group_size
    if n_groups > 0:
        Kg = K[:, : n_groups * group_size, :].view(H_kv, n_groups, group_size, d)
        k_min = Kg.amin(dim=2, keepdim=True)
        k_max = Kg.amax(dim=2, keepdim=True)
        scale = (k_max - k_min).clamp(min=1e-6) / 3.0
        q = torch.round((Kg - k_min) / scale).clamp(0, 3)
        K_q[:, : n_groups * group_size, :] = (q * scale + k_min).view(H_kv, n_groups * group_size, d)

    # Values: per-token 2-bit asymmetric
    v_min = V.amin(dim=-1, keepdim=True)
    v_max = V.amax(dim=-1, keepdim=True)
    v_scale = (v_max - v_min).clamp(min=1e-6) / 3.0
    vq = torch.round((V - v_min) / v_scale).clamp(0, 3)
    V_q = vq * v_scale + v_min
    return K_q, V_q


def quantize_per_token_int4(X: torch.Tensor):
    """Standard per-token asymmetric 4-bit (16 levels)."""
    x_min = X.amin(dim=-1, keepdim=True)
    x_max = X.amax(dim=-1, keepdim=True)
    scale = (x_max - x_min).clamp(min=1e-6) / 15.0
    q = torch.round((X - x_min) / scale).clamp(0, 15)
    return q * scale + x_min


# ---------------------------------------------------------------------------
# 2. Exact Causal Suffix Attention Simulator for All KV Modes
# ---------------------------------------------------------------------------

class KVAttentionSimulator:
    """
    Hooks Qwen2Attention layers to evaluate exact causal decode attention over
    quantized KV caches.
    Supports:
      - Prefill+Suffix mode (for fast exact long-context PPL on suffix tokens)
      - Full autoregressive decode mode (for exact NIAH generation!)
    """

    def __init__(self, model, mode: str, cbs: dict, cfg: dict):
        self.model = model
        self.mode = mode
        self.cbs = cbs
        self.cfg = cfg
        self.d = model.config.head_dim if hasattr(model.config, "head_dim") else (
            model.config.hidden_size // model.config.num_attention_heads
        )
        self.n_q = model.config.num_attention_heads
        self.n_kv = model.config.num_key_value_heads
        self.gqa = self.n_q // self.n_kv

        device = next(model.parameters()).device
        self.H_k = make_signed_hadamard(self.d, seed=101, device=device, dtype=torch.float32)
        self.H_v = make_signed_hadamard(self.d, seed=202, device=device, dtype=torch.float32)
        self.H_qjl = make_signed_hadamard(self.d, seed=303, device=device, dtype=torch.float32)

        # Stats trackers
        self.stats = {
            "per_head_surv_sum": 0.0,
            "gqa_union_surv_sum": 0.0,
            "count": 0,
            "layer_per_head": {},
            "layer_gqa_union": {},
        }

    def reset_stats(self):
        self.stats = {
            "per_head_surv_sum": 0.0,
            "gqa_union_surv_sum": 0.0,
            "count": 0,
            "layer_per_head": {},
            "layer_gqa_union": {},
        }

    def compute_attention_single_layer(
        self,
        layer_idx: int,
        Q: torch.Tensor,  # (H_q, T_eval, d) float32
        K: torch.Tensor,  # (H_kv, L, d) float32
        V: torch.Tensor,  # (H_kv, L, d) float32
        eval_start: int,  # global position of Q[:, 0]
    ) -> torch.Tensor:
        """
        Computes exact causal attention output (H_q, T_eval, d) for queries at
        positions [eval_start, eval_start + T_eval) attending to KV [0, L).
        """
        H_q, T_eval, d = Q.shape
        H_kv, L, _ = K.shape
        inv_sqrt_d = 1.0 / math.sqrt(d)
        mode = self.mode
        W_recent = self.cfg.get("recent_w", 64)
        S_sink = self.cfg.get("sink_s", 4)

        # Causal mask: query t (global pos eval_start + t) can attend to j <= eval_start + t
        q_pos = torch.arange(eval_start, eval_start + T_eval, device=Q.device).unsqueeze(1)  # (T_eval, 1)
        k_pos = torch.arange(L, device=Q.device).unsqueeze(0)  # (1, L)
        causal_mask = k_pos <= q_pos  # (T_eval, L)
        always_keep = (k_pos < S_sink) | ((q_pos - k_pos >= 0) & (q_pos - k_pos < W_recent))

        # Strictly causal shift-invariant Key centering (softmax(q^T(k - mu)) == softmax(q^T k)!)
        # Applied identically to ALL per-token KV methods (INT4, Hadamard-4b, TurboQuant-3b,
        # Hadamard-2b, BitSpike-KV) for 100% fair comparison!
        if self.cfg.get("center_k", True) and mode not in ("fp16", "kivi_2b"):
            mu_k = K[:, :max(1, eval_start), :].mean(dim=1, keepdim=True)
            K = K - mu_k

        if mode == "fp16":
            K_rep = K.repeat_interleave(self.gqa, dim=0)
            V_rep = V.repeat_interleave(self.gqa, dim=0)
            scores = torch.matmul(Q, K_rep.transpose(-1, -2)) * inv_sqrt_d
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            return torch.matmul(attn, V_rep)

        if mode == "int4_dense":
            Kq = quantize_per_token_int4(K)
            Vq = quantize_per_token_int4(V)
            K_rep = Kq.repeat_interleave(self.gqa, dim=0)
            V_rep = Vq.repeat_interleave(self.gqa, dim=0)
            scores = torch.matmul(Q, K_rep.transpose(-1, -2)) * inv_sqrt_d
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            return torch.matmul(attn, V_rep)

        if mode == "kivi_2b":
            Kq, Vq = quantize_kivi_2b(K, V, group_size=128, recent_w=W_recent)
            K_rep = Kq.repeat_interleave(self.gqa, dim=0)
            V_rep = Vq.repeat_interleave(self.gqa, dim=0)
            K_fp = K.repeat_interleave(self.gqa, dim=0)
            V_fp = V.repeat_interleave(self.gqa, dim=0)
            scores_q = torch.matmul(Q, K_rep.transpose(-1, -2)) * inv_sqrt_d
            scores_fp = torch.matmul(Q, K_fp.transpose(-1, -2)) * inv_sqrt_d
            scores = torch.where(always_keep.unsqueeze(0), scores_fp, scores_q)
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            # Mix recent FP16 V and quantized V cleanly
            attn_recent = torch.where(always_keep.unsqueeze(0), attn, 0.0)
            attn_old = torch.where(always_keep.unsqueeze(0), 0.0, attn)
            return torch.matmul(attn_recent, V_fp) + torch.matmul(attn_old, V_rep)

        # Rotate Q into Hadamard-K space for all Hadamard-based methods
        Q_rot = torch.matmul(Q, self.H_k.t())

        if mode == "hadamard_2b":
            K2_rot, _ = quantize_hadamard_lm(K, self.H_k, self.cbs["cb2"].to(K.device), self.cbs["b2"].to(K.device))
            V2_rot, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb2"].to(V.device), self.cbs["b2"].to(V.device))
            V2 = torch.matmul(V2_rot, self.H_v)
            scores = torch.matmul(Q_rot, K2_rot.repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            return torch.matmul(attn, V2.repeat_interleave(self.gqa, dim=0))

        if mode == "hadamard_4b":
            K4_rot, _ = quantize_hadamard_lm(K, self.H_k, self.cbs["cb4"].to(K.device), self.cbs["b4"].to(K.device))
            V4_rot, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb4"].to(V.device), self.cbs["b4"].to(V.device))
            V4 = torch.matmul(V4_rot, self.H_v)
            scores = torch.matmul(Q_rot, K4_rot.repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            return torch.matmul(attn, V4.repeat_interleave(self.gqa, dim=0))

        if mode == "turboquant_3b":
            # Google ICLR 2026: 2b Lloyd-Max + 1b QJL on K; 3b Hadamard Lloyd-Max on V
            Ktq_rot = quantize_turboquant_3b_keys(K, self.H_k, self.H_qjl, self.cbs)
            V3_rot, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb3"].to(V.device), self.cbs["b3"].to(V.device))
            V3 = torch.matmul(V3_rot, self.H_v)
            scores = torch.matmul(Q_rot, Ktq_rot.repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            scores = scores.masked_fill(~causal_mask.unsqueeze(0), -1e9)
            attn = F.softmax(scores, dim=-1)
            return torch.matmul(attn, V3.repeat_interleave(self.gqa, dim=0))

        if mode.startswith("bitspike"):
            # Nested 2b -> 4b Hadamard Keys + 4b Values (per-token or Hadamard)
            K2_rot, K4_rot, res_norm = quantize_nested_2_4(K, self.H_k, self.cbs)
            if self.cfg.get("v_hadamard", True):
                V4_rot, _ = quantize_hadamard_lm(V, self.H_v, self.cbs["cb4"].to(V.device), self.cbs["b4"].to(V.device))
                V4 = torch.matmul(V4_rot, self.H_v)
            else:
                V4 = quantize_per_token_int4(V)

            # Stage 1: Full scan using ONLY 2-bit base Keys!
            z2 = torch.matmul(Q_rot, K2_rot.repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
            z2_masked = z2.masked_fill(~causal_mask.unsqueeze(0), -1e9)

            # Compute exact isotropic uncertainty std: sigma_i = ||q|| * res_norm_i / d
            q_norm = Q.norm(dim=-1, keepdim=True)  # (H_q, T_eval, 1)
            rn_rep = res_norm.repeat_interleave(self.gqa, dim=0).unsqueeze(1)  # (H_q, 1, L)
            sigma = (q_norm * rn_rep) / float(d)  # (H_q, T_eval, L)

            gate_type = self.cfg.get("gate", "certified")
            if gate_type == "certified":
                kappa = self.cfg.get("kappa", 3.0)
                tau = self.cfg.get("tau", 7.0)
                # Upper confidence bound on each token's logit
                U = z2_masked + kappa * sigma
                # Reference maximum (robust lower bound of peak logit, or raw max)
                M = z2_masked.amax(dim=-1, keepdim=True)
                surv = (U >= (M - tau)) | always_keep.unsqueeze(0)
                surv = surv & causal_mask.unsqueeze(0)
            elif gate_type == "topk":
                k_frac = self.cfg.get("k_frac", 0.05)
                # Causal top-k on Stage-1 2-bit scores
                k_budget = max(1, int(round(k_frac * eval_start)))
                # Exclude always_keep from top-k competition or just union with always_keep
                scores_for_topk = z2_masked.masked_fill(always_keep.unsqueeze(0), -1e9)
                k_actual = min(k_budget, L)
                _, top_idx = torch.topk(scores_for_topk, k=k_actual, dim=-1)
                surv = torch.zeros_like(causal_mask.unsqueeze(0).expand(H_q, -1, -1))
                surv.scatter_(-1, top_idx, True)
                surv = (surv | always_keep.unsqueeze(0)) & causal_mask.unsqueeze(0)
            else:
                raise ValueError(f"Unknown gate: {gate_type}")

            # Track exact per-head AND GQA-group union survival rates (excluding causal-masked future!)
            valid_counts = causal_mask.float().sum(dim=-1).clamp(min=1.0)  # (T_eval,)
            per_head_rate = (surv.float().sum(dim=-1) / valid_counts.unsqueeze(0)).mean().item()

            # GQA union: (H_kv, gqa, T_eval, L) -> any over gqa dim
            surv_gqa = surv.view(H_kv, self.gqa, T_eval, L)
            union_gqa = surv_gqa.any(dim=1)  # (H_kv, T_eval, L)
            gqa_union_rate = (union_gqa.float().sum(dim=-1) / valid_counts.unsqueeze(0)).mean().item()

            self.stats["per_head_surv_sum"] += per_head_rate
            self.stats["gqa_union_surv_sum"] += gqa_union_rate
            self.stats["count"] += 1
            self.stats["layer_per_head"].setdefault(layer_idx, []).append(per_head_rate)
            self.stats["layer_gqa_union"].setdefault(layer_idx, []).append(gqa_union_rate)

            # Optional: if gqa_union mode is enabled, each head in a GQA group gets exact 4-bit
            # scores on the entire union (since we already loaded K_res & V for the union!)
            if self.cfg.get("use_gqa_union_mask", False):
                surv = union_gqa.repeat_interleave(self.gqa, dim=0)

            # Stage 2: Selective +2-bit Key Re-Scoring + Sparse 4-bit Value Fetch!
            if self.cfg.get("refine_k", True):
                z4 = torch.matmul(Q_rot, K4_rot.repeat_interleave(self.gqa, dim=0).transpose(-1, -2)) * inv_sqrt_d
                final_scores = torch.where(surv, z4, -1e9)
            else:
                # Ablation A: NO +2-bit Key refinement — use Stage-1 2-bit scores directly!
                final_scores = torch.where(surv, z2, -1e9)

            attn = F.softmax(final_scores, dim=-1)
            return torch.matmul(attn, V4.repeat_interleave(self.gqa, dim=0))

        raise ValueError(f"Unknown mode: {mode}")


# ---------------------------------------------------------------------------
# 3. Clean Layer-by-Layer Forward Evaluator (Zero HF Cache Overhead!)
# ---------------------------------------------------------------------------

def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


@torch.no_grad()
def eval_long_context_ppl(
    model,
    sim: KVAttentionSimulator,
    sequences: list[torch.Tensor],
    eval_suffix: int = 512,
):
    """
    Exact causal forward pass on long sequences where:
      - Prefix [0 .. eval_start) is computed densely (exact prefill, just like real LLM serving!)
      - Suffix [eval_start .. L) attends causally using `sim.compute_attention_single_layer(...)`!
      Wait: during real LLM decode, prefix tokens attend densely during prefill, and then each
      decoded token t in [eval_start .. L) attends over the quantized KV cache [0 .. t]!
      So running exact FP16 prefill on [0 .. eval_start) and quantized-KV attention on [eval_start .. L)
      is 100% MATHEMATICALLY IDENTICAL to real prefill + autoregressive decoding!
    """
    device = next(model.parameters()).device
    sim.reset_stats()
    nll_sum = 0.0
    tok_count = 0

    for seq in sequences:
        input_ids = seq.unsqueeze(0).to(device)  # (1, L)
        L = input_ids.shape[1]
        eval_start = L - eval_suffix

        hidden = model.model.embed_tokens(input_ids)  # (1, L, D)
        pos_ids = torch.arange(L, device=device).unsqueeze(0)
        pos_emb = model.model.rotary_emb(hidden, pos_ids)
        cos, sin = pos_emb

        for layer_idx, layer in enumerate(model.model.layers):
            residual = hidden
            h = layer.input_layernorm(hidden)
            attn = layer.self_attn

            q = attn.q_proj(h).view(1, L, sim.n_q, sim.d).transpose(1, 2)  # (1, H_q, L, d)
            k = attn.k_proj(h).view(1, L, sim.n_kv, sim.d).transpose(1, 2)
            v = attn.v_proj(h).view(1, L, sim.n_kv, sim.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # 1) Exact dense FP16 prefill for prefix [0 .. eval_start)
            q_pre = q[:, :, :eval_start, :]
            k_pre = k[:, :, :eval_start, :].repeat_interleave(sim.gqa, dim=1)
            v_pre = v[:, :, :eval_start, :].repeat_interleave(sim.gqa, dim=1)
            out_pre = F.scaled_dot_product_attention(q_pre, k_pre, v_pre, is_causal=True)

            # 2) Exact quantized-KV causal attention for suffix [eval_start .. L)
            out_suf = sim.compute_attention_single_layer(
                layer_idx,
                q[0, :, eval_start:, :].float(),
                k[0].float(),
                v[0].float(),
                eval_start=eval_start,
            ).to(hidden.dtype).unsqueeze(0)

            attn_out = torch.cat([out_pre, out_suf], dim=2)  # (1, H_q, L, d)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, L, sim.n_q * sim.d)
            hidden = residual + attn.o_proj(attn_out)

            # MLP
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden = model.model.norm(hidden)
        # Compute NLL strictly on suffix predictions: logits[eval_start-1 .. L-2] -> targets[eval_start .. L-1]
        # Wait: logits at pos eval_start..L-2 use quantized-KV attention! Let's score targets[eval_start+1 .. L-1]
        # so EVERY single predicted token's representation went through quantized-KV attention!
        logits = model.lm_head(hidden[:, eval_start:-1, :]).float()
        targets = input_ids[:, eval_start + 1 :]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += loss.item()
        tok_count += targets.numel()

    ppl = math.exp(nll_sum / tok_count)
    mean_ph = sim.stats["per_head_surv_sum"] / max(1, sim.stats["count"])
    mean_union = sim.stats["gqa_union_surv_sum"] / max(1, sim.stats["count"])
    return {
        "ppl": ppl,
        "nll": nll_sum / tok_count,
        "tokens": tok_count,
        "per_head_surv": mean_ph,
        "gqa_union_surv": mean_union,
    }


@torch.no_grad()
def eval_niah_passkey(
    model,
    tokenizer,
    sim: KVAttentionSimulator,
    haystack_tokens: torch.Tensor,
    ctx_len: int = 4096,
    depths=(0.1, 0.3, 0.5, 0.7, 0.9),
    passkeys=("8472915", "3916048", "7250831", "6149273", "5083619"),
):
    """
    Exact Needle-in-a-Haystack passkey retrieval evaluation!
    Prefills prompt of length ~ctx_len with needle inserted at depth d,
    then greedily decodes 12 tokens using quantized-KV attention on EVERY decode step,
    and also records exact passkey token NLL!
    """
    device = next(model.parameters()).device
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

        # Run exact prefill on prompt_ids[:-1], then evaluate quantized-KV decode on the last prompt token
        # + autoregressive generation of len(pk_ids) tokens!
        # Also evaluate teacher-forced NLL on pk_ids using quantized-KV attention!
        full_ids = torch.tensor(prompt_ids + pk_ids, dtype=torch.long, device=device).unsqueeze(0)
        L_prompt = len(prompt_ids)
        L_full = full_ids.shape[1]

        # Prefill prompt [0 .. L_prompt-1), then quantize KV and decode token-by-token!
        # Step A: Teacher-forced passkey NLL (1 fast forward pass where suffix = [L_prompt-1 .. L_full))
        hidden = model.model.embed_tokens(full_ids)
        pos_ids = torch.arange(L_full, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(hidden, pos_ids)

        # Save K, V caches for autoregressive greedy decode!
        kv_cache = []
        eval_start = L_prompt - 1
        for layer_idx, layer in enumerate(model.model.layers):
            residual = hidden
            h = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_proj(h).view(1, L_full, sim.n_q, sim.d).transpose(1, 2)
            k = attn.k_proj(h).view(1, L_full, sim.n_kv, sim.d).transpose(1, 2)
            v = attn.v_proj(h).view(1, L_full, sim.n_kv, sim.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            # Save prefix KV [0 .. L_prompt-1) for greedy generation below
            kv_cache.append((k[0, :, :eval_start, :].clone(), v[0, :, :eval_start, :].clone()))

            out_pre = F.scaled_dot_product_attention(
                q[:, :, :eval_start, :],
                k[:, :, :eval_start, :].repeat_interleave(sim.gqa, dim=1),
                v[:, :, :eval_start, :].repeat_interleave(sim.gqa, dim=1),
                is_causal=True,
            )
            out_suf = sim.compute_attention_single_layer(
                layer_idx,
                q[0, :, eval_start:, :].float(),
                k[0].float(),
                v[0].float(),
                eval_start=eval_start,
            ).to(hidden.dtype).unsqueeze(0)

            attn_out = torch.cat([out_pre, out_suf], dim=2).transpose(1, 2).contiguous().view(1, L_full, sim.n_q * sim.d)
            hidden = residual + attn.o_proj(attn_out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden_norm = model.model.norm(hidden)
        logits_tf = model.lm_head(hidden_norm[:, eval_start:-1, :]).float()
        targets_tf = full_ids[:, L_prompt:]
        pk_nll = F.cross_entropy(logits_tf.reshape(-1, logits_tf.shape[-1]), targets_tf.reshape(-1)).item()
        passkey_nlls.append(pk_nll)

        # Step B: True autoregressive greedy decode of len(pk_ids) + 2 tokens using quantized-KV!
        gen_ids = []
        cur_tok = torch.tensor([[prompt_ids[-1]]], dtype=torch.long, device=device)
        cur_pos = eval_start
        # Mutable KV lists
        k_list = [kv[0] for kv in kv_cache]
        v_list = [kv[1] for kv in kv_cache]
        for step in range(len(pk_ids) + 2):
            h_cur = model.model.embed_tokens(cur_tok)  # (1, 1, D)
            p_cur = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
            cos_c, sin_c = model.model.rotary_emb(h_cur, p_cur)
            for layer_idx, layer in enumerate(model.model.layers):
                res = h_cur
                hn = layer.input_layernorm(h_cur)
                attn = layer.self_attn
                q = attn.q_proj(hn).view(1, 1, sim.n_q, sim.d).transpose(1, 2)
                k = attn.k_proj(hn).view(1, 1, sim.n_kv, sim.d).transpose(1, 2)
                v = attn.v_proj(hn).view(1, 1, sim.n_kv, sim.d).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos_c, sin_c)

                k_list[layer_idx] = torch.cat([k_list[layer_idx], k[0]], dim=1)
                v_list[layer_idx] = torch.cat([v_list[layer_idx], v[0]], dim=1)

                out_c = sim.compute_attention_single_layer(
                    layer_idx,
                    q[0].float(),
                    k_list[layer_idx].float(),
                    v_list[layer_idx].float(),
                    eval_start=cur_pos,
                ).to(h_cur.dtype).unsqueeze(0)
                ao = out_c.transpose(1, 2).contiguous().view(1, 1, sim.n_q * sim.d)
                h_cur = res + attn.o_proj(ao)
                h_cur = h_cur + layer.mlp(layer.post_attention_layernorm(h_cur))

            logits_c = model.lm_head(model.model.norm(h_cur))[:, -1, :]
            next_id = int(logits_c.argmax(dim=-1).item())
            gen_ids.append(next_id)
            cur_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
            cur_pos += 1

        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        hit = pk in gen_text
        exact_hits += int(hit)
        # Count matching digits
        digits_gen = "".join(ch for ch in gen_text if ch.isdigit())[: len(pk)]
        for a, b in zip(pk, digits_gen):
            if a == b:
                digit_hits += 1
        total_digits += len(pk)

    mean_ph = sim.stats["per_head_surv_sum"] / max(1, sim.stats["count"])
    mean_union = sim.stats["gqa_union_surv_sum"] / max(1, sim.stats["count"])
    return {
        "exact_acc": exact_hits / len(depths),
        "exact_hits": f"{exact_hits}/{len(depths)}",
        "digit_acc": digit_hits / max(1, total_digits),
        "mean_pk_nll": float(np.mean(passkey_nlls)),
        "per_head_surv": mean_ph,
        "gqa_union_surv": mean_union,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n_seq", type=int, default=4)
    ap.add_argument("--suffix", type=int, default=512)
    ap.add_argument("--niah_ctx", type=int, default=4096)
    ap.add_argument("--out", type=str, default="experiments/novel_quant/results/screen_bitspike_kv.json")
    args = ap.parse_args()

    print(f"Loading model {args.model} ...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, low_cpu_mem_usage=True
    ).cuda().eval()
    print(f"Loaded in {time.time() - t0:.1f}s")

    d = model.config.head_dim if hasattr(model.config, "head_dim") else (
        model.config.hidden_size // model.config.num_attention_heads
    )
    cbs = build_codebooks(d=d, seed=0)

    # Load real contiguous long-context validation tokens
    val_tokens = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt"), map_location="cpu")
    if isinstance(val_tokens, dict):
        val_tokens = val_tokens["input_ids"]
    val_tokens = val_tokens.view(-1).long()

    sequences = [val_tokens[i * args.ctx : (i + 1) * args.ctx].clone() for i in range(args.n_seq)]
    # Separate slice for haystack so zero overlap
    haystack = val_tokens[100000 : 100000 + args.niah_ctx + 2048].clone()

    configs = [
        ("fp16", "fp16", {}),
        ("hadamard_4b", "hadamard_4b", {}),
        ("int4_dense", "int4_dense", {}),
        ("turboquant_3b", "turboquant_3b", {}),
        ("hadamard_2b", "hadamard_2b", {}),
        ("kivi_2b", "kivi_2b", {"recent_w": 64, "sink_s": 4}),
        # Ablation A: BitSpike WITHOUT +2b Key refinement (tau=6, kappa=2.5)
        ("bitspike_NO_KREF_t6", "bitspike", {"gate": "certified", "kappa": 2.5, "tau": 6.0, "refine_k": False, "recent_w": 64, "sink_s": 4}),
        # BitSpike-KV (Error-Certified Gate + 2b->4b Nested Key Refinement + Sparse 4b V)
        ("bitspike_cert_k2.0_t5", "bitspike", {"gate": "certified", "kappa": 2.0, "tau": 5.0, "refine_k": True, "recent_w": 64, "sink_s": 4}),
        ("bitspike_cert_k2.5_t6", "bitspike", {"gate": "certified", "kappa": 2.5, "tau": 6.0, "refine_k": True, "recent_w": 64, "sink_s": 4}),
        ("bitspike_cert_k2.5_t7", "bitspike", {"gate": "certified", "kappa": 2.5, "tau": 7.0, "refine_k": True, "recent_w": 64, "sink_s": 4}),
        ("bitspike_cert_k3.0_t8", "bitspike", {"gate": "certified", "kappa": 3.0, "tau": 8.0, "refine_k": True, "recent_w": 64, "sink_s": 4}),
        # GQA-union variant (single coalesced Stage-2 fetch shared across all GQA query heads!)
        ("bitspike_gqaU_k2.0_t5", "bitspike", {"gate": "certified", "kappa": 2.0, "tau": 5.0, "refine_k": True, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}),
        ("bitspike_gqaU_k2.5_t6", "bitspike", {"gate": "certified", "kappa": 2.5, "tau": 6.0, "refine_k": True, "use_gqa_union_mask": True, "recent_w": 64, "sink_s": 4}),
        # Ablation B: Fixed top-k at 2%, 5%, 10% (with +2b K refinement)
        ("bitspike_fixed_topk2", "bitspike", {"gate": "topk", "k_frac": 0.02, "refine_k": True, "recent_w": 64, "sink_s": 4}),
        ("bitspike_fixed_topk5", "bitspike", {"gate": "topk", "k_frac": 0.05, "refine_k": True, "recent_w": 64, "sink_s": 4}),
        ("bitspike_fixed_topk10", "bitspike", {"gate": "topk", "k_frac": 0.10, "refine_k": True, "recent_w": 64, "sink_s": 4}),
        # Per-token INT4 V (no Hadamard on V -> zero V inverse transform!)
        ("bitspike_cert_k2.5_t6_ptV", "bitspike", {"gate": "certified", "kappa": 2.5, "tau": 6.0, "refine_k": True, "v_hadamard": False, "recent_w": 64, "sink_s": 4}),
    ]

    results = {"model": args.model, "ctx": args.ctx, "niah_ctx": args.niah_ctx, "runs": {}}
    print(f"\n{'Method':<28} | {'PPL@4k':>8} | {'dPPL%':>7} | {'NIAH':>6} | {'pkNLL':>7} | {'PH_surv':>7} | {'GQA_U':>7} | {'BW_b/el':>7}")
    print("-" * 102)

    fp16_ppl = None
    for name, mode, cfg in configs:
        sim = KVAttentionSimulator(model, mode=mode, cbs=cbs, cfg=cfg)
        t1 = time.time()
        ppl_res = eval_long_context_ppl(model, sim, sequences, eval_suffix=args.suffix)
        niah_res = eval_niah_passkey(model, tokenizer, sim, haystack, ctx_len=args.niah_ctx)
        dt = time.time() - t1

        if fp16_ppl is None:
            fp16_ppl = ppl_res["ppl"]
        dppl = (ppl_res["ppl"] / fp16_ppl - 1.0) * 100.0

        # Active KV HBM bandwidth (bits per KV element = average over K and V)
        if mode == "fp16":
            bw = 16.0
        elif mode in ("hadamard_4b", "int4_dense"):
            bw = 4.125
        elif mode == "turboquant_3b":
            bw = 3.125
        elif mode in ("hadamard_2b", "kivi_2b"):
            bw = 2.125
        else:
            # Stage 1: 2.0b K_base (100% tokens) + Stage 2: (2.0b K_res + 4.0b V) * gqa_union_surv
            # Average per KV element (divide by 2 since K and V are 2 vectors):
            p_eff = ppl_res["gqa_union_surv"]
            k_res_bits = 2.0 if cfg.get("refine_k", True) else 0.0
            bw = 0.5 * (2.125 + p_eff * (k_res_bits + 4.125))

        print(
            f"{name:<28} | {ppl_res['ppl']:8.4f} | {dppl:+6.2f}% | {niah_res['exact_hits']:>6} | "
            f"{niah_res['mean_pk_nll']:7.4f} | {ppl_res['per_head_surv']*100:6.2f}% | "
            f"{ppl_res['gqa_union_surv']*100:6.2f}% | {bw:7.3f}  ({dt:.1f}s)"
        )
        results["runs"][name] = {
            "ppl": ppl_res,
            "niah": niah_res,
            "dppl_pct": dppl,
            "active_bw_bits_per_elem": bw,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
