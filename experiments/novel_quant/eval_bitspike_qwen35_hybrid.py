#!/usr/bin/env python3
"""
BitSpike-KV D=256 Evaluation on Hybrid Gated-DeltaNet + Full-Attention Models (Qwen3.5-4B / 9B):
  - Leaves all 24 Gated DeltaNet linear-attention layers 100% native/exact in transformers!
  - Intercepts ONLY the 8 full-attention layers (head_dim=256, G=4, attention_bias=False)
    via a clean attention callback executing the ACTUAL compiled libbitspike_kv_v4.so (D=256)!
  - Evaluates:
      --mode ppl      : 20 strictly non-overlapping 4096-tok windows (10,220 unique targets)
      --mode niah     : Hard 5-vault concurrent multi-needle NIAH at ctx=8192 (10 trials)
      --mode real_gpu : 100%-real-activation 8-full-layer D=256 GPU latency at L=4k,8k,16k; B=1,4,8
"""
import argparse
import copy
import ctypes
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.novel_quant.screen_bitspike_kv import (
    build_codebooks,
    make_signed_hadamard,
    quantize_hadamard_lm,
    quantize_kivi_2b,
)
from experiments.novel_quant.screen_bitspike_7b import quantize_nested_2_4
from experiments.novel_quant.bench_bitspike_kv_gpu import bench_kernel
from experiments.novel_quant.eval_bitspike_rigorous import load_eval_tokens_for_model, paired_stats, sha256_file


def load_v4_d256(so_path="/tmp/libbitspike_kv_v4.so"):
    lib = ctypes.CDLL(so_path)
    lib.launch_fp16_d256.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_had4_d256.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_bitspike_d256.argtypes = (
        [ctypes.c_void_p] * 15
        + [ctypes.c_int] * 7
        + [ctypes.c_float] * 4
        + [ctypes.c_int] * 2
        + [ctypes.c_uint16] * 2
    )
    return lib


def pack_had4_d256(X, H, cb4, b4):
    B, Hkv, L, D = X.shape
    Xr = torch.matmul(X, H.t())
    sc = (Xr.norm(dim=-1, keepdim=True) / math.sqrt(D)).clamp(min=1e-6)
    idx = torch.bucketize(Xr / sc, b4).to(torch.uint32).view(B, Hkv, L, D // 8, 8)
    packed = torch.zeros((B, Hkv, L, D // 8), dtype=torch.int32, device=X.device)
    for k in range(8):
        packed |= (idx[..., k].to(torch.int32) << (4 * k))
    return packed.contiguous(), sc.squeeze(-1).half().contiguous()


def pack_bs_d256(K, V, H_k, H_v, cbs):
    B, Hkv, L, D = K.shape
    b2, cb2, cb4b = cbs["b2"].cuda(), cbs["cb2"].cuda(), cbs["cb4_bounds"].cuda()
    Kr = torch.matmul(K, H_k.t())
    ks = (Kr.norm(dim=-1, keepdim=True) / math.sqrt(D)).clamp(min=1e-6)
    Kn = Kr / ks
    c2 = torch.bucketize(Kn, b2)
    sm = torch.tensor([3, 2, 0, 1], device="cuda", dtype=torch.int32)[c2].view(B, Hkv, L, D // 16, 16)
    K2_sm = torch.zeros((B, Hkv, L, D // 16), dtype=torch.int32, device="cuda")
    for k in range(16):
        K2_sm |= (sm[..., k] << (2 * k))
    r2 = (Kn.unsqueeze(-1) > cb4b[c2]).sum(dim=-1).to(torch.int32).view(B, Hkv, L, D // 16, 16)
    K_res32 = torch.zeros((B, Hkv, L, D // 16), dtype=torch.int32, device="cuda")
    for k in range(16):
        K_res32 |= (r2[..., k] << (2 * k))
    rn = (Kr - cb2[c2] * ks).norm(dim=-1) / float(D)
    K_meta = torch.stack([ks.squeeze(-1).half(), rn.half()], dim=-1).contiguous()
    V4, Vs = pack_had4_d256(V, H_v, cbs["cb4"].cuda(), cbs["b4"].cuda())
    return K2_sm.contiguous(), K_meta, K_res32.view(torch.int16).contiguous(), V4, Vs


class D256BitSpikeController:
    """Global hook controller invoked by ALL_ATTENTION_FUNCTIONS['bitspike_d256'] on full-attention layers."""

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
        self.c0_b = int(np.float16(cbs["cb2"][2].item()).view(np.uint16))
        self.c1_b = int(np.float16(cbs["cb2"][3].item()).view(np.uint16))

        self.S = max(8, min(32, 128 // H_kv))
        self.pO = torch.empty((1, self.H_q, self.S, d), dtype=torch.float32, device="cuda")
        self.pm = torch.empty((1, self.H_q, self.S), dtype=torch.float32, device="cuda")
        self.pl = torch.empty((1, self.H_q, self.S), dtype=torch.float32, device="cuda")
        self.oO = torch.empty((1, self.H_q, d), dtype=torch.float32, device="cuda")
        self.sids = torch.empty((H_kv, L_max), dtype=torch.int32, device="cuda")
        self.scnt = torch.zeros((H_kv,), dtype=torch.int32, device="cuda")

        # Active state for current forward pass
        self.active = False
        self.capture_mode = False
        self.captured = []
        self.mode = "hip_fp16"
        self.cfg = {}
        self.eval_start = 0
        self.layer_survs = []

    def attention_forward(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        # query: (B=1, H_q, T_q, d), key/value: (B=1, H_kv, L_full, d)
        B, H_q, T_q, d = query.shape
        L_full = key.shape[2]
        if self.capture_mode:
            self.captured.append((query[0, :, -1, :].detach().cpu(), key[0].detach().cpu(), value[0].detach().cpu()))
        if not self.active:
            # Exact chunked causal SDPA for prefill (VRAM-safe on gfx906 at 8k/16k!)
            out = torch.empty_like(query)
            k_rep = key.repeat_interleave(self.G, dim=1)
            v_rep = value.repeat_interleave(self.G, dim=1)
            past_len = L_full - T_q
            k_pos = torch.arange(L_full, device=query.device).unsqueeze(0)
            q_chunk = 64
            for qs in range(0, T_q, q_chunk):
                qe = min(qs + q_chunk, T_q)
                q_pos = torch.arange(past_len + qs, past_len + qe, device=query.device).unsqueeze(1)
                sc = torch.matmul(query[:, :, qs:qe, :].float(), k_rep.float().transpose(-1, -2)) * scaling
                sc = sc.masked_fill((k_pos > q_pos).unsqueeze(0).unsqueeze(0), -1e9)
                attn = F.softmax(sc, dim=-1)
                out[:, :, qs:qe, :] = torch.matmul(attn, v_rep.float()).to(query.dtype)
            return out.transpose(1, 2).contiguous(), None

        # Active quantized/BitSpike causal suffix decode!
        Q_suf = query[0].float()
        K_full = key[0].float()
        V_full = value[0].float()
        eval_start = self.eval_start
        mode, cfg = self.mode, self.cfg

        center_k = cfg.get("center_k", True)
        Kc = K_full - K_full[:, :eval_start, :].mean(dim=1, keepdim=True) if (mode not in ("hip_fp16", "kivi_2b") and center_k) else K_full
        out_all = torch.empty((H_q, T_q, d), dtype=torch.float32, device="cuda")

        if mode == "hip_fp16":
            Kh, Vh = K_full.unsqueeze(0).half().contiguous(), V_full.unsqueeze(0).half().contiguous()
            Qh = Q_suf.transpose(0, 1).half().contiguous()
            for s in range(T_q):
                self.lib.launch_fp16_d256(
                    Qh[s].data_ptr(), Kh.data_ptr(), Vh.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.oO.data_ptr(),
                    1, self.H_kv, self.G, eval_start + s + 1, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.oO[0]
            self.layer_survs.append(1.0)
        elif mode == "hip_had4":
            Qrh = torch.matmul(Q_suf, self.H_k.t()).transpose(0, 1).half().contiguous()
            K4, Ks = pack_had4_d256(Kc.unsqueeze(0), self.H_k, self.cb4_g, self.cbs["b4"].cuda())
            V4, Vs = pack_had4_d256(V_full.unsqueeze(0), self.H_v, self.cb4_g, self.cbs["b4"].cuda())
            for s in range(T_q):
                self.lib.launch_had4_d256(
                    Qrh[s].data_ptr(), K4.data_ptr(), Ks.data_ptr(), V4.data_ptr(), Vs.data_ptr(), self.cb4_g.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.oO.data_ptr(),
                    1, self.H_kv, self.G, eval_start + s + 1, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.oO[0]
            out_all = torch.matmul(out_all, self.H_v)
            self.layer_survs.append(1.0)
        elif mode == "hip_bitspike":
            Qrh = torch.matmul(Q_suf, self.H_k.t()).transpose(0, 1).half().contiguous()
            Qn = Q_suf.norm(dim=-1).transpose(0, 1).contiguous()
            K2s, Km, Kr, V4b, Vsb = pack_bs_d256(Kc.unsqueeze(0), V_full.unsqueeze(0), self.H_k, self.H_v, self.cbs)
            kappa, tau = cfg["kappa"], cfg["tau"]
            sink_s, recent_w = cfg.get("sink_s", 4), cfg.get("recent_w", 64)
            surv_sum = 0.0
            for s in range(T_q):
                L_cur = eval_start + s + 1
                self.lib.launch_bitspike_d256(
                    Qrh[s].data_ptr(), Qn[s].data_ptr(), K2s.data_ptr(), Km.data_ptr(), Kr.data_ptr(),
                    V4b.data_ptr(), Vsb.data_ptr(), self.sids.data_ptr(), self.scnt.data_ptr(),
                    self.cb4n_g.data_ptr(), self.cb4_g.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.oO.data_ptr(),
                    1, self.H_kv, self.G, L_cur, L_full, self.S, self.S,
                    self.inv_sqrt_d, self.gain_s1, kappa, tau, sink_s, recent_w, self.c0_b, self.c1_b
                )
                out_all[:, s, :] = self.oO[0]
                if (s & 31) == 0:
                    surv_sum += self.scnt.float().sum().item() / float(self.H_kv * L_cur)
            out_all = torch.matmul(out_all, self.H_v)
            self.layer_survs.append(surv_sum / ((T_q + 31) // 32))
        else:
            # PyTorch baselines (tq3, kivi_2b, had3, had2, abl_NO_KREF)
            W_rec, S_sink = cfg.get("recent_w", 64), cfg.get("sink_s", 4)
            if mode == "kivi_2b":
                Kq, Vq = quantize_kivi_2b(K_full, V_full, group_size=128, recent_w=W_rec)
            elif mode == "hadamard_3b":
                Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb3_g, self.cbs["b3"].cuda())
                Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb3_g, self.cbs["b3"].cuda())
                Vq = torch.matmul(Vqr, self.H_v)
            elif mode == "hadamard_2b":
                Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb2_g, self.cbs["b2"].cuda())
                Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb2_g, self.cbs["b2"].cuda())
                Vq = torch.matmul(Vqr, self.H_v)
            elif mode == "tq3_pyt":
                Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb2_g, self.cbs["b2"].cuda())
                rk = torch.matmul(Kc, self.H_k.t()) - Kqr
                qjl_sgn = torch.where(torch.matmul(rk, self.H_qjl.t()) >= 0, 1.0, -1.0)
                qjl_sc = rk.norm(dim=-1, keepdim=True) * math.sqrt(math.pi / 2.0) / math.sqrt(float(d))
                Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb3_g, self.cbs["b3"].cuda())
                Vq = torch.matmul(Vqr, self.H_v)
            elif mode == "ablation_no_kref":
                K2r, _, rn = quantize_nested_2_4(Kc, self.H_k, self.cbs)
                Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb4_g, self.cbs["b4"].cuda())
                Vq = torch.matmul(Vqr, self.H_v)
            else:
                raise ValueError(mode)

            k_pos = torch.arange(L_full, device="cuda").unsqueeze(0)
            surv_sum, nc = 0.0, 0
            for cs in range(0, T_q, 64):
                ce = min(cs + 64, T_q)
                qc = Q_suf[:, cs:ce, :]
                q_pos = torch.arange(eval_start + cs, eval_start + ce, device="cuda").unsqueeze(1)
                causal = k_pos <= q_pos
                always = (k_pos < S_sink) | ((q_pos - k_pos >= 0) & (q_pos - k_pos < W_rec))
                if mode == "kivi_2b":
                    sq = torch.matmul(qc, Kq.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d
                    sf = torch.matmul(qc, K_full.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d
                    a = F.softmax(torch.where(always.unsqueeze(0), sf, sq).masked_fill(~causal.unsqueeze(0), -1e9), dim=-1)
                    o_c = torch.matmul(torch.where(always.unsqueeze(0), a, 0.0), V_full.repeat_interleave(self.G, dim=0)) + torch.matmul(torch.where(always.unsqueeze(0), 0.0, a), Vq.repeat_interleave(self.G, dim=0))
                elif mode in ("hadamard_2b", "hadamard_3b"):
                    qcr = torch.matmul(qc, self.H_k.t())
                    s = (torch.matmul(qcr, Kqr.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d).masked_fill(~causal.unsqueeze(0), -1e9)
                    o_c = torch.matmul(F.softmax(s, dim=-1), Vq.repeat_interleave(self.G, dim=0))
                elif mode == "tq3_pyt":
                    qcr = torch.matmul(qc, self.H_k.t())
                    qj = torch.matmul(qcr, self.H_qjl.t())
                    sb = torch.matmul(qcr, Kqr.repeat_interleave(self.G, dim=0).transpose(-1, -2))
                    sq = torch.matmul(qj, (qjl_sgn * qjl_sc).repeat_interleave(self.G, dim=0).transpose(-1, -2))
                    o_c = torch.matmul(F.softmax(((sb + sq) * self.inv_sqrt_d).masked_fill(~causal.unsqueeze(0), -1e9), dim=-1), Vq.repeat_interleave(self.G, dim=0))
                else:
                    qcr = torch.matmul(qc, self.H_k.t())
                    z2r = torch.matmul(qcr, K2r.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d
                    z2g = (z2r * self.gain_s1).masked_fill(~causal.unsqueeze(0), -1e9)
                    rad = cfg["kappa"] * (qc.norm(dim=-1, keepdim=True) * rn.repeat_interleave(self.G, dim=0).unsqueeze(1)) / float(d)
                    Lmax = (z2g - rad).masked_fill(~causal.unsqueeze(0), -1e9).amax(dim=-1, keepdim=True)
                    surv = (((z2g + rad) >= Lmax - cfg["tau"]) | always.unsqueeze(0)) & causal.unsqueeze(0)
                    u = surv.view(self.H_kv, self.G, ce - cs, L_full).any(dim=1)
                    surv_sum += (u.float().sum(dim=-1) / causal.float().sum(dim=-1).clamp(min=1.0).unsqueeze(0)).mean().item()
                    nc += 1
                    o_c = torch.matmul(F.softmax(torch.where(u.repeat_interleave(self.G, dim=0), z2r, -1e9), dim=-1), Vq.repeat_interleave(self.G, dim=0))
                out_all[:, cs:ce, :] = o_c
            self.layer_survs.append(surv_sum / max(1, nc) if nc > 0 else 1.0)

        return out_all.to(query.dtype).unsqueeze(0).transpose(1, 2).contiguous(), None


def clone_hybrid_cache(cache):
    """Deep-clones Qwen3_5DynamicCache (24 DeltaNet states + 8 full-attn KV caches)."""
    c = copy.deepcopy(cache)
    return c


@torch.no_grad()
def eval_suffix_loss_chunked(model, hidden_last, targets):
    # hidden_last: (1, T-1, H) on cuda; lm_head weight may be huge (248k vocab -> chunk!)
    w = model.lm_head.weight  # (V, H)
    V = w.shape[0]
    h2d = hidden_last.reshape(-1, hidden_last.shape[-1])
    t = targets.cuda()
    lse = None
    tlog = torch.zeros(h2d.shape[0], dtype=torch.float32, device="cuda")
    for v0 in range(0, V, 32768):
        v1 = min(v0 + 32768, V)
        wc = w[v0:v1].cuda() if w.device.type == "cpu" else w[v0:v1]
        lc = F.linear(h2d, wc).float()
        cl = torch.logsumexp(lc, dim=-1)
        lse = cl if lse is None else torch.logaddexp(lse, cl)
        inc = (t >= v0) & (t < v1)
        if inc.any():
            idx = torch.where(inc)[0]
            tlog[idx] = lc[idx, t[idx] - v0]
        del lc
    return (lse - tlog).mean().item()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--mode", choices=["ppl", "niah", "real_gpu"], required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n_seq", type=int, default=20)
    ap.add_argument("--suffix", type=int, default=512)
    ap.add_argument("--lengths", type=str, default="4096,8192,16384")
    ap.add_argument("--batches", type=str, default="1,4,8")
    ap.add_argument("--so_path", type=str, default="/tmp/libbitspike_kv_v4.so")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    so_sha = sha256_file(args.so_path)
    lib = load_v4_d256(args.so_path)

    # Load Qwen3.5 text causal LM (loads cleanly from Qwen3_5ForConditionalGeneration weights via AutoModelForCausalLM or Qwen3_5ForConditionalGeneration!)
    from transformers import Qwen3_5ForCausalLM
    t0 = time.time()
    model = Qwen3_5ForCausalLM.from_pretrained(args.model, dtype=torch.float16, low_cpu_mem_usage=True).eval().cuda()
    tc = model.config
    H_q, H_kv, d = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
    G = H_q // H_kv
    n_full = sum(1 for lt in tc.layer_types if lt == "full_attention")
    n_lin = len(tc.layer_types) - n_full
    print(f"[Qwen3.5] Loaded {Path(args.model).name} in {time.time()-t0:.1f}s | {len(tc.layer_types)}L ({n_lin} DeltaNet + {n_full} Full-Attn H_q={H_q}, H_kv={H_kv}, G={G}, d={d}) | GPU={torch.cuda.memory_allocated()/1e9:.2f} GB")

    cbs = build_codebooks(d=d, seed=0)
    ctrl = D256BitSpikeController(lib, H_kv, G, d, max(args.ctx + 256, 16384), cbs)
    ALL_ATTENTION_FUNCTIONS["bitspike_d256"] = ctrl.attention_forward
    model.config._attn_implementation = "bitspike_d256"

    val_tokens = load_eval_tokens_for_model(args.model, n_needed=350000)

    if args.mode == "ppl":
        eval_start = args.ctx - args.suffix
        seqs = [val_tokens[i * args.ctx : (i + 1) * args.ctx].clone() for i in range(args.n_seq)]
        methods = [
            ("fp16_hip",          "hip_fp16",         {}, 16.0),
            ("had4_hip",          "hip_had4",         {"center_k": True}, 4.0625),
            ("had4_hip_UNCENTERED","hip_had4",        {"center_k": False}, 4.0625),
            ("had3_dense",        "hadamard_3b",      {"center_k": True}, 3.0625),
            ("tq3_pyt",           "tq3_pyt",          {"center_k": True}, 3.0625),
            ("kivi_2b",           "kivi_2b",          {"recent_w": 64, "sink_s": 4}, 2.0625),
            ("had2_dense",        "hadamard_2b",      {"center_k": True}, 2.0625),
            ("abl_NO_KREF",       "ablation_no_kref", {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}, 4.094),
            ("bitspike_hip_fast", "hip_bitspike",     {"kappa": 1.2, "tau": 3.5, "recent_w": 64, "sink_s": 4}, 4.094),
            ("bitspike_hip_bal",  "hip_bitspike",     {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}, 4.094),
            ("bitspike_hip_acc",  "hip_bitspike",     {"kappa": 2.0, "tau": 5.5, "recent_w": 64, "sink_s": 4}, 4.094),
        ]
        per_nll = {m[0]: [] for m in methods}
        per_surv = {m[0]: [] for m in methods}

        for si, seq in enumerate(seqs):
            ts = time.time()
            ctrl.active = False
            out_pre = model.model(input_ids=seq[:eval_start].unsqueeze(0).cuda(), use_cache=True)
            base_cache = out_pre.past_key_values
            del out_pre

            suf = seq[eval_start:]
            suf_in = suf.unsqueeze(0).cuda()
            for name, mode, cfg, _ in methods:
                c_run = clone_hybrid_cache(base_cache)
                ctrl.active = True
                ctrl.mode = mode
                ctrl.cfg = cfg
                ctrl.eval_start = eval_start
                ctrl.layer_survs = []
                out_s = model.model(input_ids=suf_in, past_key_values=c_run, use_cache=True)
                nll = eval_suffix_loss_chunked(model, out_s.last_hidden_state[:, :-1, :], suf[1:])
                per_nll[name].append(nll)
                per_surv[name].append(list(ctrl.layer_survs))
                del c_run, out_s
            del base_cache
            if (si + 1) % 5 == 0 or si == 0:
                print(f"  Seq {si+1:2d}/{args.n_seq} ({time.time()-ts:.1f}s) | FP16={math.exp(np.mean(per_nll['fp16_hip'])):.4f} Had4={math.exp(np.mean(per_nll['had4_hip'])):.4f} TQ3={math.exp(np.mean(per_nll['tq3_pyt'])):.4f} BS_fast={math.exp(np.mean(per_nll['bitspike_hip_fast'])):.4f} BS_bal={math.exp(np.mean(per_nll['bitspike_hip_bal'])):.4f} BS_acc={math.exp(np.mean(per_nll['bitspike_hip_acc'])):.4f}", flush=True)

        fp16_n = per_nll["fp16_hip"]; fp16_p = math.exp(float(np.mean(fp16_n)))
        tq3_n, kivi_n, nr_n = per_nll["tq3_pyt"], per_nll["kivi_2b"], per_nll["abl_NO_KREF"]
        summary = {}
        print(f"\n{'Method':<22} | {'PPL':>8} | {'dPPL%':>8} | {'GQAU%':>6} | {'BW_b/e':>6} | {'p vs TQ3':>9} | {'p vs KIVI':>9}")
        print("-" * 82)
        for name, mode, cfg, vb in methods:
            nlls = per_nll[name]; ppl = math.exp(float(np.mean(nlls))); dppl = (ppl/fp16_p - 1.0)*100.0
            lm = np.mean(np.array(per_surv[name]), axis=0).tolist(); mu = float(np.mean(lm))
            s1_b = d / 4.0 + 4.0
            bw = (s1_b + mu * (d + 14.0)) * 8.0 / (2.0 * d) if mode == "hip_bitspike" else ((s1_b + mu * (0.75 * d + 14.0)) * 8.0 / (2.0 * d) if mode == "ablation_no_kref" else vb)
            st_tq3, st_kivi, st_nr = paired_stats(nlls, tq3_n), paired_stats(nlls, kivi_n), paired_stats(nlls, nr_n)
            print(f"{name:<22} | {ppl:8.4f} | {dppl:+7.2f}% | {mu*100:5.2f}% | {bw:6.3f} | {st_tq3['wilcoxon_p']:9.2e} | {st_kivi['wilcoxon_p']:9.2e}")
            summary[name] = {
                "ppl": ppl, "mean_nll": float(np.mean(nlls)), "dppl_pct": dppl, "gqa_union_surv": mu,
                "layer_gqa_union_surv": lm, "active_bw_bits_per_elem": bw, "per_seq_nlls": nlls,
                "vs_fp16": paired_stats(nlls, fp16_n), "vs_tq3": st_tq3, "vs_kivi": st_kivi, "vs_nokref": st_nr,
            }
        payload = {"model": args.model, "arch": f"Qwen3.5 Hybrid ({n_lin}L DeltaNet + {n_full}L Full-Attn D=256)", "artifact_sha256": so_sha, "ctx": args.ctx, "n_seq": args.n_seq, "suffix": args.suffix, "unique_target_tokens": args.n_seq*(args.suffix-1), "H_q": H_q, "H_kv": H_kv, "G": G, "d": d, "methods": summary}

    elif args.mode == "niah":
        tok = AutoTokenizer.from_pretrained(args.model)
        vaults = [("alpha", 0.10), ("beta", 0.30), ("gamma", 0.50), ("delta", 0.70), ("epsilon", 0.90)]
        key_sets = [["8472915", "3916048", "7250831", "6149273", "5083619"], ["2940176", "9385204", "4167829", "8531942", "1726485"]]
        hay_offsets = [120000, 220000]
        methods = [
            ("fp16_hip", "hip_fp16", {}), ("had4_hip", "hip_had4", {"center_k": True}),
            ("tq3_pyt", "tq3_pyt", {"center_k": True}), ("kivi_2b", "kivi_2b", {"recent_w": 64, "sink_s": 4}),
            ("abl_NO_KREF", "ablation_no_kref", {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}),
            ("bitspike_hip_fast", "hip_bitspike", {"kappa": 1.2, "tau": 3.5, "recent_w": 64, "sink_s": 4}),
            ("bitspike_hip_bal", "hip_bitspike", {"kappa": 1.5, "tau": 4.5, "recent_w": 64, "sink_s": 4}),
            ("bitspike_hip_acc", "hip_bitspike", {"kappa": 2.0, "tau": 5.5, "recent_w": 64, "sink_s": 4}),
        ]
        stats_m = {m[0]: {"exact": 0, "digits": 0, "total_digits": 0, "nlls": [], "survs": []} for m in methods}
        for off, keys in zip(hay_offsets, key_sets):
            ntoks = [tok.encode(f"\n\n[ARCHIVE RECORD: The secret 7-digit passkey for vault {vn} is {pk}.]\n\n", add_special_tokens=False) for (vn, _), pk in zip(vaults, keys)]
            n_hay = args.ctx - sum(len(x) for x in ntoks) - 64
            hay = val_tokens[off : off + n_hay].tolist()
            doc_ids, prev = [], 0
            for (_, depth), nt in zip(vaults, ntoks):
                pos = int(n_hay * depth); doc_ids.extend(hay[prev:pos]); doc_ids.extend(nt); prev = pos
            doc_ids.extend(hay[prev:])
            doc_t = torch.tensor(doc_ids, dtype=torch.long)
            L_doc = doc_t.numel()
            ctrl.active = False
            base_cache = model.model(input_ids=doc_t.unsqueeze(0).cuda(), use_cache=True).past_key_values
            for (vn, _), pk in zip(vaults, keys):
                q_str = f"\n\nQuestion: Look back through the archive records. What is the exact 7-digit secret passkey for vault {vn}?\nAnswer: The secret passkey for vault {vn} is "
                q_ids = tok.encode(q_str, add_special_tokens=False)
                full_ids = tok.encode(q_str + pk, add_special_tokens=False)
                pk_ids = full_ids[len(q_ids):] if full_ids[:len(q_ids)] == q_ids else tok.encode(pk, add_special_tokens=False)
                suf_ids = torch.tensor(q_ids + pk_ids, dtype=torch.long)
                T_q = len(q_ids)
                for mname, mode, cfg in methods:
                    c_run = clone_hybrid_cache(base_cache)
                    ctrl.active = True; ctrl.mode = mode; ctrl.cfg = cfg; ctrl.eval_start = L_doc; ctrl.layer_survs = []
                    h_out = model.model(input_ids=suf_ids.unsqueeze(0).cuda(), past_key_values=c_run, use_cache=True).last_hidden_state
                    logits = model.lm_head(h_out[:, T_q - 1 : -1, :]).float()
                    targets = suf_ids[T_q:].cuda()
                    pk_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item()
                    preds = logits[0].argmax(dim=-1).cpu().tolist()
                    pred_str = tok.decode(preds, skip_special_tokens=True)
                    dig_pred = "".join(c for c in pred_str if c.isdigit())[:len(pk)]
                    stats_m[mname]["exact"] += int((preds == pk_ids) or (pk in pred_str))
                    stats_m[mname]["digits"] += sum(1 for a, b in zip(pk, dig_pred) if a == b)
                    stats_m[mname]["total_digits"] += len(pk)
                    stats_m[mname]["nlls"].append(pk_nll)
                    stats_m[mname]["survs"].append(float(np.mean(ctrl.layer_survs)))
                    del c_run, h_out, logits
            del base_cache
        print(f"\n=== Qwen3.5 Hybrid D=256 Hard 5-Vault Multi-Needle NIAH (ctx={args.ctx}) ===")
        out = {}
        for mname, _, _ in methods:
            st = stats_m[mname]
            ex, dacc, mnll, msurv = st["exact"], st["digits"]/max(1, st["total_digits"]), float(np.mean(st["nlls"])), float(np.mean(st["survs"]))
            print(f"  {mname:<20} | {ex:2d}/10 | dig={dacc*100:6.2f}% | pkNLL={mnll:.5f} | GQAU={msurv*100:5.2f}%")
            out[mname] = {"exact_hits": ex, "total_trials": 10, "exact_acc": ex/10.0, "digit_acc": dacc, "mean_pk_nll": mnll, "gqa_union_surv": msurv}
        payload = {"model": args.model, "artifact_sha256": so_sha, "ctx": args.ctx, "niah": out}

    else:
        lengths = [int(x) for x in args.lengths.split(",")]
        batches = [int(x) for x in args.batches.split(",")]
        all_res = {}
        for L in lengths:
            print(f"\n[Qwen3.5 Real Activations] Capturing native L={L} across {n_full} D=256 full-attention layers...")
            seq = val_tokens[300000 : 300000 + L].clone()
            ctrl.active = False; ctrl.capture_mode = True; ctrl.captured = []
            _ = model.model(input_ids=seq.unsqueeze(0).cuda(), use_cache=False)
            ctrl.capture_mode = False
            captured = list(ctrl.captured); ctrl.captured = []
            model.cpu(); torch.cuda.empty_cache()

            for B in batches:
                S = max(8, min(64, 128 // (B * H_kv)))
                pO = torch.empty((B, H_q, S, d), dtype=torch.float32, device="cuda")
                pm = torch.empty((B, H_q, S), dtype=torch.float32, device="cuda")
                pl = torch.empty((B, H_q, S), dtype=torch.float32, device="cuda")
                oO = torch.empty((B, H_q, d), dtype=torch.float32, device="cuda")
                sids = torch.empty((B * H_kv, L), dtype=torch.int32, device="cuda")
                scnt = torch.zeros((B * H_kv,), dtype=torch.int32, device="cuda")
                s_fp16 = s_had4 = 0.0
                s_bs = {"fast": 0.0, "bal": 0.0, "acc": 0.0}
                l_survs = {"fast": [], "bal": [], "acc": []}
                for qc, kc, vc in captured:
                    Q = qc.cuda().float().unsqueeze(0).expand(B, -1, -1).contiguous()
                    Kr = kc.cuda().float().unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                    V = vc.cuda().float().unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                    K = Kr - Kr[:, :, : L - 1, :].mean(dim=2, keepdim=True)
                    Qh, Kh, Vh = Q.half().contiguous(), Kr.half().contiguous(), V.half().contiguous()
                    Qrh = torch.matmul(Q, ctrl.H_k.t()).half().contiguous()
                    Qn = Q.norm(dim=-1).contiguous()
                    tf, _, _ = bench_kernel(lambda: lib.launch_fp16_d256(Qh.data_ptr(), Kh.data_ptr(), Vh.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, H_kv, G, L, L, S, ctrl.inv_sqrt_d), warmup=3, iters=15)
                    del Kh, Vh
                    K4, Ks = pack_had4_d256(K, ctrl.H_k, ctrl.cb4_g, cbs["b4"].cuda())
                    V4, Vs = pack_had4_d256(V, ctrl.H_v, ctrl.cb4_g, cbs["b4"].cuda())
                    th4, _, _ = bench_kernel(lambda: lib.launch_had4_d256(Qrh.data_ptr(), K4.data_ptr(), Ks.data_ptr(), V4.data_ptr(), Vs.data_ptr(), ctrl.cb4_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, H_kv, G, L, L, S, ctrl.inv_sqrt_d), warmup=3, iters=15)
                    del K4, Ks, V4, Vs
                    K2s, Km, Kr_p, V4b, Vsb = pack_bs_d256(K, V, ctrl.H_k, ctrl.H_v, cbs)
                    for tag_bs, kappa, tau in [("fast", 1.2, 3.5), ("bal", 1.5, 4.5), ("acc", 2.0, 5.5)]:
                        tb, _, _ = bench_kernel(lambda: lib.launch_bitspike_d256(Qrh.data_ptr(), Qn.data_ptr(), K2s.data_ptr(), Km.data_ptr(), Kr_p.data_ptr(), V4b.data_ptr(), Vsb.data_ptr(), sids.data_ptr(), scnt.data_ptr(), ctrl.cb4n_g.data_ptr(), ctrl.cb4_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, H_kv, G, L, L, S, S, ctrl.inv_sqrt_d, ctrl.gain_s1, kappa, tau, 4, 64, ctrl.c0_b, ctrl.c1_b), warmup=3, iters=15)
                        torch.cuda.synchronize()
                        s_bs[tag_bs] += tb
                        l_survs[tag_bs].append(scnt.float().sum().item() / float(B * H_kv * L))
                    s_fp16 += tf; s_had4 += th4
                    del K2s, Km, Kr_p, V4b, Vsb, Q, Kr, K, V
                tag = f"B={B}_L={L}"
                print(f"  {tag:<12} ({n_full} full-attn L, D=256): FP16={s_fp16/1000:.3f}ms | Had4={s_had4/1000:.3f}ms | BS_fast={s_bs['fast']/1000:.3f}ms ({np.mean(l_survs['fast'])*100:4.1f}% surv, {s_fp16/s_bs['fast']:.2f}x FP16, {s_had4/s_bs['fast']:.2f}x Had4) | BS_bal={s_bs['bal']/1000:.3f}ms ({s_fp16/s_bs['bal']:.2f}x FP16)")
                all_res[tag] = {
                    "B": B, "L": L, "n_full_layers": n_full, "d": d,
                    "fp16_total_ms": s_fp16/1000.0, "had4_total_ms": s_had4/1000.0,
                    "bitspike": {
                        t: {"total_ms": s_bs[t]/1000.0, "mean_surv": float(np.mean(l_survs[t])), "layer_survs": l_survs[t], "speedup_vs_fp16": s_fp16/s_bs[t], "speedup_vs_had4": s_had4/s_bs[t]}
                        for t in ("fast", "bal", "acc")
                    },
                }
            if L != lengths[-1]:
                model.cuda()
            del captured; torch.cuda.empty_cache()
        payload = {"model": args.model, "artifact_sha256": so_sha, "real_gpu": all_res}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
