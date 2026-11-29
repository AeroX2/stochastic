#!/usr/bin/env python3
"""
Pure-PyTorch ROCm-Native AWQ W4 + BitSpike-KV Single-Artifact HIPv4 Evaluator!
Runs large W4-quantized LLMs (Qwen2.5-14B-Instruct-AWQ, Qwen2.5-32B-Instruct-AWQ)
directly on a 16 GB AMD Radeon VII (gfx906) using ZERO CUDA-only dependencies!

Supports:
  --mode ppl      : 20 strictly non-overlapping 4096-tok windows (10,220 unique targets)
  --mode niah     : Hard 5-vault concurrent multi-needle NIAH at ctx=8192 (10 trials)
  --mode real_gpu : 100%-real-activation full-model (48L / 64L) GPU latency at L=4k,8k,16k; B=1,4,8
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
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.novel_quant.screen_bitspike_kv import (
    apply_rotary_pos_emb,
    build_codebooks,
    make_signed_hadamard,
    quantize_hadamard_lm,
    quantize_kivi_2b,
    quantize_per_token_int4,
)
from experiments.novel_quant.screen_bitspike_7b import (
    chunked_causal_sdpa,
    quantize_nested_2_3,
    quantize_nested_2_4,
)
from experiments.novel_quant.bench_bitspike_kv_gpu import bench_kernel, pack_had4_tensor, pack_tq3_tensors
from experiments.novel_quant.bench_bitspike_v2 import pack_bitspike_v2_tensors
from experiments.novel_quant.eval_bitspike_rigorous import load_eval_tokens_for_model, paired_stats, sha256_file


AWQ_SHIFTS = None


def get_awq_shifts(device):
    global AWQ_SHIFTS
    if AWQ_SHIFTS is None or AWQ_SHIFTS.device != device:
        AWQ_SHIFTS = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=torch.int32, device=device)
    return AWQ_SHIFTS


class AWQLinear:
    """Packs standard AutoAWQ GEMM (qweight, qzeros, scales, optional bias) & unpacks on-the-fly on GPU."""

    def __init__(self, qweight, qzeros, scales, bias=None, group_size=128):
        self.qweight = qweight
        self.qzeros = qzeros
        self.scales = scales
        self.bias = bias
        self.group_size = group_size
        self.in_f = qweight.shape[0]
        self.out_f = scales.shape[1]

    def to(self, device):
        self.qweight = self.qweight.to(device, non_blocking=True)
        self.qzeros = self.qzeros.to(device, non_blocking=True)
        self.scales = self.scales.to(device, non_blocking=True)
        if self.bias is not None:
            self.bias = self.bias.to(device, non_blocking=True)
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        qw = self.qweight if self.qweight.device == dev else self.qweight.to(dev, non_blocking=True)
        qz = self.qzeros if self.qzeros.device == dev else self.qzeros.to(dev, non_blocking=True)
        sc = self.scales if self.scales.device == dev else self.scales.to(dev, non_blocking=True)
        shifts = get_awq_shifts(dev)
        w = ((qw.unsqueeze(-1) >> shifts) & 0xF).reshape(self.in_f, self.out_f).to(torch.float16)
        z = ((qz.unsqueeze(-1) >> shifts) & 0xF).reshape(self.in_f // self.group_size, self.out_f).to(torch.float16)
        w = (w - z.repeat_interleave(self.group_size, dim=0)) * sc.repeat_interleave(self.group_size, dim=0)
        y = torch.matmul(x, w)
        if self.bias is not None:
            b = self.bias if self.bias.device == dev else self.bias.to(dev, non_blocking=True)
            y = y + b
        return y


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


class PureAWQQwen2Model:
    """Zero-dependency pure-PyTorch ROCm Qwen2 AWQ runner (fits 14B 100% on GPU, 32B with partial CPU streaming)."""

    def __init__(self, model_dir: str, max_gpu_layers: int = 999):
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
        wm = idx["weight_map"]
        # Open all shard handles once
        shards = {fn: safe_open(str(self.dir / fn), framework="pt", device="cpu") for fn in set(wm.values())}

        def get(name):
            return shards[wm[name]].get_tensor(name)

        self.embed_weight = get("model.embed_tokens.weight")  # CPU FP16
        self.lm_head_weight = get("lm_head.weight")           # CPU FP16
        self.final_norm = get("model.norm.weight").cuda()

        # Precompute RoPE inv_freq
        self.inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.d, 2, dtype=torch.float32, device="cuda") / self.d))

        self.layers = []
        n_gpu = min(self.n_layers, max_gpu_layers)
        for i in range(self.n_layers):
            p = f"model.layers.{i}"
            dev = "cuda" if i < n_gpu else "cpu"
            layer = {
                "in_norm": get(f"{p}.input_layernorm.weight").cuda(),
                "post_norm": get(f"{p}.post_attention_layernorm.weight").cuda(),
            }
            for proj, sub in [
                ("q_proj", "self_attn.q_proj"),
                ("k_proj", "self_attn.k_proj"),
                ("v_proj", "self_attn.v_proj"),
                ("o_proj", "self_attn.o_proj"),
                ("gate_proj", "mlp.gate_proj"),
                ("up_proj", "mlp.up_proj"),
                ("down_proj", "mlp.down_proj"),
            ]:
                bk = f"{p}.{sub}.bias"
                b = get(bk) if bk in wm else None
                lin = AWQLinear(
                    get(f"{p}.{sub}.qweight"),
                    get(f"{p}.{sub}.qzeros"),
                    get(f"{p}.{sub}.scales"),
                    bias=b,
                    group_size=self.group_size,
                ).to(dev)
                layer[proj] = lin
            self.layers.append(layer)
        self.n_gpu_layers = n_gpu
        print(
            f"[AWQ] Loaded {self.dir.name}: {self.n_layers}L ({n_gpu} GPU / {self.n_layers - n_gpu} CPU-stream), "
            f"H_q={self.H_q}, H_kv={self.H_kv}, G={self.G}, d={self.d}, GPU={torch.cuda.memory_allocated()/1e9:.2f} GB"
        )

    def rope_cos_sin(self, pos_ids: torch.Tensor, dtype=torch.float16):
        # pos_ids: (1, L) on cuda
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

    def move_all_layers_to_cpu(self):
        for layer in self.layers:
            for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                layer[k].to("cpu")
        torch.cuda.empty_cache()

    def restore_gpu_layers(self):
        for i in range(self.n_gpu_layers):
            for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                self.layers[i][k].to("cuda")


def load_v4(so_path="/tmp/libbitspike_kv_v4.so"):
    lib = ctypes.CDLL(so_path)
    lib.launch_fp16_v4.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_had4_v4.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_tq3_v4.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_int] * 6 + [ctypes.c_float]
    lib.launch_bitspike_v4.argtypes = (
        [ctypes.c_void_p] * 15
        + [ctypes.c_int] * 7
        + [ctypes.c_float] * 4
        + [ctypes.c_int] * 2
        + [ctypes.c_uint16] * 2
    )
    return lib


class PackedRunnerV4:
    """Runs libbitspike_kv_v4.so (supports G=1,4,5,6,7 at d=128) + PyTorch baselines."""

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

    def run_hip_suffix(self, mode, Q_suf, K_full, V_full, eval_start, cfg):
        H_q, T_suf, d = Q_suf.shape
        H_kv, L_full, _ = K_full.shape
        out_all = torch.empty((H_q, T_suf, d), dtype=torch.float32, device="cuda")

        center_k = cfg.get("center_k", True)
        if mode != "hip_fp16" and center_k:
            K_use = K_full - K_full[:, :eval_start, :].mean(dim=1, keepdim=True)
        else:
            K_use = K_full

        K4d = K_use.unsqueeze(0)
        V4d = V_full.unsqueeze(0)

        if mode == "hip_fp16":
            K_h, V_h = K4d.half().contiguous(), V4d.half().contiguous()
            Q_h = Q_suf.transpose(0, 1).half().contiguous()
            for s in range(T_suf):
                self.lib.launch_fp16_v4(
                    Q_h[s].data_ptr(), K_h.data_ptr(), V_h.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.out_step.data_ptr(),
                    1, H_kv, self.G, eval_start + s + 1, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.out_step[0]
            return out_all, 1.0

        Q_rot = torch.matmul(Q_suf, self.H_k.t())
        Qr_h = Q_rot.transpose(0, 1).half().contiguous()

        if mode == "hip_had4":
            K4, Ks, _ = pack_had4_tensor(K4d, self.H_k, self.cb4_g, self.cbs["b4"].cuda())
            V4, Vs, _ = pack_had4_tensor(V4d, self.H_v, self.cb4_g, self.cbs["b4"].cuda())
            for s in range(T_suf):
                self.lib.launch_had4_v4(
                    Qr_h[s].data_ptr(), K4.data_ptr(), Ks.data_ptr(), V4.data_ptr(), Vs.data_ptr(), self.cb4_g.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.out_step.data_ptr(),
                    1, H_kv, self.G, eval_start + s + 1, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.out_step[0]
            return torch.matmul(out_all, self.H_v), 1.0

        if mode == "hip_tq3":
            Qj_h = torch.matmul(Q_rot, self.H_qjl.t()).transpose(0, 1).half().contiguous()
            k2p, kqjlp, km, v3p, v3s, _, _ = pack_tq3_tensors(K4d, V4d, self.H_k, self.H_qjl, self.H_v, self.cbs)
            for s in range(T_suf):
                self.lib.launch_tq3_v4(
                    Qr_h[s].data_ptr(), Qj_h[s].data_ptr(), k2p.data_ptr(), kqjlp.data_ptr(), km.data_ptr(),
                    v3p.data_ptr(), v3s.data_ptr(), self.cb2_g.data_ptr(), self.cb3_g.data_ptr(),
                    self.pO.data_ptr(), self.pm.data_ptr(), self.pl.data_ptr(), self.out_step.data_ptr(),
                    1, H_kv, self.G, eval_start + s + 1, L_full, self.S, self.inv_sqrt_d
                )
                out_all[:, s, :] = self.out_step[0]
            return torch.matmul(out_all, self.H_v), 1.0

        if mode == "hip_bitspike":
            K2s, Kmeta, Kres, V4b, Vsb, _, _, _, _ = pack_bitspike_v2_tensors(K4d, V4d, self.H_k, self.H_v, self.cbs)
            Qn = Q_suf.norm(dim=-1).transpose(0, 1).contiguous()
            kappa, tau = cfg["kappa"], cfg["tau"]
            sink_s, recent_w = cfg.get("sink_s", 4), cfg.get("recent_w", 64)
            surv_sum = 0.0
            for s in range(T_suf):
                L_cur = eval_start + s + 1
                self.lib.launch_bitspike_v4(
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
            return torch.matmul(out_all, self.H_v), surv_sum / ((T_suf + 31) // 32)

        raise ValueError(mode)

    def run_pytorch_baseline_suffix(self, mode, Q_suf, K_full, V_full, eval_start, cfg):
        H_q, T_suf, d = Q_suf.shape
        H_kv, L_full, _ = K_full.shape
        W_recent, S_sink = cfg.get("recent_w", 64), cfg.get("sink_s", 4)
        Kc = K_full - K_full[:, :eval_start, :].mean(dim=1, keepdim=True) if (mode != "kivi_2b" and cfg.get("center_k", True)) else K_full

        if mode == "kivi_2b":
            Kq, Vq = quantize_kivi_2b(K_full, V_full, group_size=128, recent_w=W_recent)
        elif mode == "hadamard_3b":
            Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb3_g, self.cbs["b3"].cuda())
            Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb3_g, self.cbs["b3"].cuda())
            Vq = torch.matmul(Vqr, self.H_v)
        elif mode == "hadamard_2b":
            Kqr, _ = quantize_hadamard_lm(Kc, self.H_k, self.cb2_g, self.cbs["b2"].cuda())
            Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb2_g, self.cbs["b2"].cuda())
            Vq = torch.matmul(Vqr, self.H_v)
        elif mode == "ablation_no_kref":
            K2r, Kfr, rn = quantize_nested_2_4(Kc, self.H_k, self.cbs)
            Vqr, _ = quantize_hadamard_lm(V_full, self.H_v, self.cb4_g, self.cbs["b4"].cuda())
            Vq = torch.matmul(Vqr, self.H_v)
        else:
            raise ValueError(mode)

        outs = []
        surv_sum, n_chunks = 0.0, 0
        k_pos = torch.arange(L_full, device="cuda").unsqueeze(0)
        for cs in range(0, T_suf, 128):
            ce = min(cs + 128, T_suf)
            qc = Q_suf[:, cs:ce, :]
            q_pos = torch.arange(eval_start + cs, eval_start + ce, device="cuda").unsqueeze(1)
            causal = k_pos <= q_pos
            always = (k_pos < S_sink) | ((q_pos - k_pos >= 0) & (q_pos - k_pos < W_recent))
            if mode == "kivi_2b":
                sq = torch.matmul(qc, Kq.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d
                sf = torch.matmul(qc, K_full.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d
                a = F.softmax(torch.where(always.unsqueeze(0), sf, sq).masked_fill(~causal.unsqueeze(0), -1e9), dim=-1)
                outs.append(
                    torch.matmul(torch.where(always.unsqueeze(0), a, 0.0), V_full.repeat_interleave(self.G, dim=0))
                    + torch.matmul(torch.where(always.unsqueeze(0), 0.0, a), Vq.repeat_interleave(self.G, dim=0))
                )
            elif mode in ("hadamard_2b", "hadamard_3b"):
                qcr = torch.matmul(qc, self.H_k.t())
                s = (torch.matmul(qcr, Kqr.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d).masked_fill(~causal.unsqueeze(0), -1e9)
                outs.append(torch.matmul(F.softmax(s, dim=-1), Vq.repeat_interleave(self.G, dim=0)))
            else:
                qcr = torch.matmul(qc, self.H_k.t())
                z2_raw = torch.matmul(qcr, K2r.repeat_interleave(self.G, dim=0).transpose(-1, -2)) * self.inv_sqrt_d
                z2_gate = (z2_raw * self.gain_s1).masked_fill(~causal.unsqueeze(0), -1e9)
                rad = cfg["kappa"] * (qc.norm(dim=-1, keepdim=True) * rn.repeat_interleave(self.G, dim=0).unsqueeze(1)) / float(d)
                L_max = (z2_gate - rad).masked_fill(~causal.unsqueeze(0), -1e9).amax(dim=-1, keepdim=True)
                surv = (((z2_gate + rad) >= L_max - cfg["tau"]) | always.unsqueeze(0)) & causal.unsqueeze(0)
                union = surv.view(H_kv, self.G, ce - cs, L_full).any(dim=1)
                surv_sum += (union.float().sum(dim=-1) / causal.float().sum(dim=-1).clamp(min=1.0).unsqueeze(0)).mean().item()
                n_chunks += 1
                scores = torch.where(union.repeat_interleave(self.G, dim=0), z2_raw, -1e9)
                outs.append(torch.matmul(F.softmax(scores, dim=-1), Vq.repeat_interleave(self.G, dim=0)))
        return torch.cat(outs, dim=1), (surv_sum / max(1, n_chunks) if n_chunks > 0 else 1.0)


@torch.no_grad()
def awq_prefill_kv(model: PureAWQQwen2Model, seq_prefix: torch.Tensor):
    L_pre = seq_prefix.numel()
    hidden = F.embedding(seq_prefix.unsqueeze(0), model.embed_weight).cuda()
    cos, sin = model.rope_cos_sin(torch.arange(L_pre, device="cuda").unsqueeze(0), hidden.dtype)
    kv_cache = []
    for layer in model.layers:
        res = hidden
        h = rms_norm(hidden, layer["in_norm"], model.eps)
        q = layer["q_proj"](h).view(1, L_pre, model.H_q, model.d).transpose(1, 2)
        k = layer["k_proj"](h).view(1, L_pre, model.H_kv, model.d).transpose(1, 2)
        v = layer["v_proj"](h).view(1, L_pre, model.H_kv, model.d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        kv_cache.append((k[0].cpu(), v[0].cpu()))
        out = chunked_causal_sdpa(q, k, v, model.G, q_chunk=64)
        hidden = res + layer["o_proj"](out.transpose(1, 2).contiguous().view(1, L_pre, model.H_q * model.d))
        hidden = hidden + model.mlp_chunked(layer, hidden, chunk=512)
        del q, k, v, out
    del hidden
    return kv_cache


@torch.no_grad()
def awq_eval_suffix(model: PureAWQQwen2Model, runner: PackedRunnerV4, seq_suf: torch.Tensor, prefill_kv, eval_start: int, mode: str, cfg: dict):
    T_suf = seq_suf.numel()
    hidden = F.embedding(seq_suf.unsqueeze(0), model.embed_weight).cuda()
    cos, sin = model.rope_cos_sin(torch.arange(eval_start, eval_start + T_suf, device="cuda").unsqueeze(0), hidden.dtype)
    layer_survs = []
    for li, layer in enumerate(model.layers):
        res = hidden
        h = rms_norm(hidden, layer["in_norm"], model.eps)
        q = layer["q_proj"](h).view(1, T_suf, model.H_q, model.d).transpose(1, 2)
        k = layer["k_proj"](h).view(1, T_suf, model.H_kv, model.d).transpose(1, 2)
        v = layer["v_proj"](h).view(1, T_suf, model.H_kv, model.d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        K_pre, V_pre = prefill_kv[li]
        K_full = torch.cat([K_pre.cuda().float(), k[0].float()], dim=1)
        V_full = torch.cat([V_pre.cuda().float(), v[0].float()], dim=1)
        if mode.startswith("hip_"):
            out_s, surv = runner.run_hip_suffix(mode, q[0].float(), K_full, V_full, eval_start, cfg)
        else:
            out_s, surv = runner.run_pytorch_baseline_suffix(mode, q[0].float(), K_full, V_full, eval_start, cfg)
        layer_survs.append(surv)
        ao = out_s.to(hidden.dtype).unsqueeze(0).transpose(1, 2).contiguous().view(1, T_suf, model.H_q * model.d)
        hidden = res + layer["o_proj"](ao)
        hidden = hidden + model.mlp_chunked(layer, hidden, chunk=512)
        del K_full, V_full, out_s, ao

    h_norm = rms_norm(hidden[:, :-1, :], model.final_norm, model.eps).reshape(-1, model.hidden_size)
    targets = seq_suf[1:].cuda()
    V_vocab = model.lm_head_weight.shape[0]
    chunk_v = 32768
    lse = None
    target_logits = torch.zeros(h_norm.shape[0], dtype=torch.float32, device="cuda")
    for v0 in range(0, V_vocab, chunk_v):
        v1 = min(v0 + chunk_v, V_vocab)
        wc = model.lm_head_weight[v0:v1].cuda()
        lc = F.linear(h_norm, wc).float()
        clse = torch.logsumexp(lc, dim=-1)
        lse = clse if lse is None else torch.logaddexp(lse, clse)
        in_c = (targets >= v0) & (targets < v1)
        if in_c.any():
            idx_t = torch.where(in_c)[0]
            target_logits[idx_t] = lc[idx_t, targets[idx_t] - v0]
        del wc, lc
    return (lse - target_logits).mean().item(), layer_survs


@torch.no_grad()
def run_awq_niah(model: PureAWQQwen2Model, tokenizer, runner: PackedRunnerV4, val_tokens, ctx: int):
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
            pos = int(n_hay * depth)
            doc_ids.extend(hay[prev:pos]); doc_ids.extend(nt); prev = pos
        doc_ids.extend(hay[prev:])
        doc_t = torch.tensor(doc_ids, dtype=torch.long)
        L_doc = doc_t.numel()
        prefill_kv = awq_prefill_kv(model, doc_t)

        for (vn, _), pk in zip(vaults, keys):
            q_str = f"\n\nQuestion: Look back through the archive records. What is the exact 7-digit secret passkey for vault {vn}?\nAnswer: The secret passkey for vault {vn} is "
            q_ids = tokenizer.encode(q_str, add_special_tokens=False)
            full_ids = tokenizer.encode(q_str + pk, add_special_tokens=False)
            pk_ids = full_ids[len(q_ids):] if full_ids[:len(q_ids)] == q_ids else tokenizer.encode(pk, add_special_tokens=False)
            suf_ids = torch.tensor(q_ids + pk_ids, dtype=torch.long)
            T_q, T_full = len(q_ids), suf_ids.numel()

            for mname, mode, cfg in methods:
                hidden = F.embedding(suf_ids.unsqueeze(0), model.embed_weight).cuda()
                cos, sin = model.rope_cos_sin(torch.arange(L_doc, L_doc + T_full, device="cuda").unsqueeze(0), hidden.dtype)
                tsurvs = []
                for li, layer in enumerate(model.layers):
                    res = hidden
                    h = rms_norm(hidden, layer["in_norm"], model.eps)
                    q = layer["q_proj"](h).view(1, T_full, model.H_q, model.d).transpose(1, 2)
                    k = layer["k_proj"](h).view(1, T_full, model.H_kv, model.d).transpose(1, 2)
                    v = layer["v_proj"](h).view(1, T_full, model.H_kv, model.d).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    Kp, Vp = prefill_kv[li]
                    Kf = torch.cat([Kp.cuda().float(), k[0].float()], dim=1)
                    Vf = torch.cat([Vp.cuda().float(), v[0].float()], dim=1)
                    if mode.startswith("hip_"):
                        osuf, sr = runner.run_hip_suffix(mode, q[0].float(), Kf, Vf, L_doc, cfg)
                    else:
                        osuf, sr = runner.run_pytorch_baseline_suffix(mode, q[0].float(), Kf, Vf, L_doc, cfg)
                    tsurvs.append(sr)
                    ao = osuf.to(hidden.dtype).unsqueeze(0).transpose(1, 2).contiguous().view(1, T_full, model.H_q * model.d)
                    hidden = res + layer["o_proj"](ao)
                    hidden = hidden + model.mlp_chunked(layer, hidden, chunk=512)
                    del Kf, Vf, osuf, ao

                h_pk = rms_norm(hidden[:, T_q - 1 : -1, :], model.final_norm, model.eps).cpu()
                logits = F.linear(h_pk, model.lm_head_weight).float()
                targets = suf_ids[T_q:]
                pk_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item()
                preds = logits[0].argmax(dim=-1).tolist()
                pred_str = tokenizer.decode(preds, skip_special_tokens=True)
                dig_pred = "".join(c for c in pred_str if c.isdigit())[:len(pk)]
                stats_m[mname]["exact"] += int((preds == pk_ids) or (pk in pred_str))
                stats_m[mname]["digits"] += sum(1 for a, b in zip(pk, dig_pred) if a == b)
                stats_m[mname]["total_digits"] += len(pk)
                stats_m[mname]["nlls"].append(pk_nll)
                stats_m[mname]["survs"].append(float(np.mean(tsurvs)))
        del prefill_kv

    print(f"\n=== AWQ W4 Hard 5-Vault Multi-Needle NIAH (ctx={ctx}, 10 Trials) ===")
    out = {}
    for mname, _, _ in methods:
        st = stats_m[mname]
        ex, dacc, mnll, msurv = st["exact"], st["digits"]/max(1, st["total_digits"]), float(np.mean(st["nlls"])), float(np.mean(st["survs"]))
        print(f"  {mname:<20} | {ex:2d}/10 | dig={dacc*100:6.2f}% | pkNLL={mnll:.5f} | GQAU={msurv*100:5.2f}%")
        out[mname] = {"exact_hits": ex, "total_trials": 10, "exact_acc": ex/10.0, "digit_acc": dacc, "mean_pk_nll": mnll, "gqa_union_surv": msurv}
    return out


@torch.no_grad()
def run_awq_real_gpu(model: PureAWQQwen2Model, lib, cbs, val_tokens, lengths, batches):
    H_k = make_signed_hadamard(model.d, seed=101, device="cuda")
    H_v = make_signed_hadamard(model.d, seed=202, device="cuda")
    H_qjl = make_signed_hadamard(model.d, seed=303, device="cuda")
    cb2_g, cb3_g, cb4_g = cbs["cb2"].cuda().contiguous(), cbs["cb3"].cuda().contiguous(), cbs["cb4"].cuda().contiguous()
    cb4n_g = cbs["cb4_nested"].reshape(16).cuda().contiguous()
    gain_s1 = 1.0 / (1.0 - cbs["mse2"])
    c0_b = int(np.float16(cbs["cb2"][2].item()).view(np.uint16))
    c1_b = int(np.float16(cbs["cb2"][3].item()).view(np.uint16))
    inv_sqrt_d = 1.0 / math.sqrt(model.d)

    all_res = {}
    for L in lengths:
        print(f"\n[Real W4 Activations] Capturing native L={L} across {model.n_layers} layers...")
        seq = val_tokens[300000 : 300000 + L].clone()
        hidden = F.embedding(seq.unsqueeze(0), model.embed_weight).cuda()
        cos, sin = model.rope_cos_sin(torch.arange(L, device="cuda").unsqueeze(0), hidden.dtype)
        captured = []
        for layer in model.layers:
            res = hidden
            h = rms_norm(hidden, layer["in_norm"], model.eps)
            q = layer["q_proj"](h).view(1, L, model.H_q, model.d).transpose(1, 2)
            k = layer["k_proj"](h).view(1, L, model.H_kv, model.d).transpose(1, 2)
            v = layer["v_proj"](h).view(1, L, model.H_kv, model.d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            captured.append((q[0, :, -1, :].cpu(), k[0].cpu(), v[0].cpu()))
            out = chunked_causal_sdpa(q, k, v, model.G, q_chunk=64)
            hidden = res + layer["o_proj"](out.transpose(1, 2).contiguous().view(1, L, model.H_q * model.d))
            hidden = hidden + model.mlp_chunked(layer, hidden, chunk=512)
            del q, k, v, out
        del hidden
        model.move_all_layers_to_cpu()

        for B in batches:
            S = max(1, min(64, max(8, 128 // (B * model.H_kv))))
            pO = torch.empty((B, model.H_q, S, model.d), dtype=torch.float32, device="cuda")
            pm = torch.empty((B, model.H_q, S), dtype=torch.float32, device="cuda")
            pl = torch.empty((B, model.H_q, S), dtype=torch.float32, device="cuda")
            oO = torch.empty((B, model.H_q, model.d), dtype=torch.float32, device="cuda")
            sids = torch.empty((B * model.H_kv, L), dtype=torch.int32, device="cuda")
            scnt = torch.zeros((B * model.H_kv,), dtype=torch.int32, device="cuda")
            s_fp16 = s_had4 = s_tq3 = 0.0
            s_bs = {"fast": 0.0, "bal": 0.0, "acc": 0.0}
            l_survs = {"fast": [], "bal": [], "acc": []}

            for qc, kc, vc in captured:
                Q = qc.cuda().float().unsqueeze(0).expand(B, -1, -1).contiguous()
                Kr = kc.cuda().float().unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                V = vc.cuda().float().unsqueeze(0).expand(B, -1, -1, -1).contiguous()
                K = Kr - Kr[:, :, : L - 1, :].mean(dim=2, keepdim=True)
                Qh, Kh, Vh = Q.half().contiguous(), Kr.half().contiguous(), V.half().contiguous()
                Qrh = torch.matmul(Q, H_k.t()).half().contiguous()
                Qjh = torch.matmul(torch.matmul(Q, H_k.t()), H_qjl.t()).half().contiguous()
                Qn = Q.norm(dim=-1).contiguous()

                tf, _, _ = bench_kernel(lambda: lib.launch_fp16_v4(Qh.data_ptr(), Kh.data_ptr(), Vh.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, inv_sqrt_d), warmup=3, iters=12)
                del Kh, Vh
                K4, Ks, _ = pack_had4_tensor(K, H_k, cb4_g, cbs["b4"].cuda())
                V4, Vs, _ = pack_had4_tensor(V, H_v, cb4_g, cbs["b4"].cuda())
                th4, _, _ = bench_kernel(lambda: lib.launch_had4_v4(Qrh.data_ptr(), K4.data_ptr(), Ks.data_ptr(), V4.data_ptr(), Vs.data_ptr(), cb4_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, inv_sqrt_d), warmup=3, iters=12)
                del K4, Ks, V4, Vs
                k2p, kqp, km, v3p, v3s, _, _ = pack_tq3_tensors(K, V, H_k, H_qjl, H_v, cbs)
                ttq, _, _ = bench_kernel(lambda: lib.launch_tq3_v4(Qrh.data_ptr(), Qjh.data_ptr(), k2p.data_ptr(), kqp.data_ptr(), km.data_ptr(), v3p.data_ptr(), v3s.data_ptr(), cb2_g.data_ptr(), cb3_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, inv_sqrt_d), warmup=3, iters=12)
                del k2p, kqp, km, v3p, v3s
                K2s, Kmeta, Kres, V4b, Vsb, _, _, _, _ = pack_bitspike_v2_tensors(K, V, H_k, H_v, cbs)
                for tag_bs, kappa, tau in [("fast", 1.2, 3.5), ("bal", 1.5, 4.5), ("acc", 2.0, 5.5)]:
                    tb, _, _ = bench_kernel(lambda: lib.launch_bitspike_v4(Qrh.data_ptr(), Qn.data_ptr(), K2s.data_ptr(), Kmeta.data_ptr(), Kres.data_ptr(), V4b.data_ptr(), Vsb.data_ptr(), sids.data_ptr(), scnt.data_ptr(), cb4n_g.data_ptr(), cb4_g.data_ptr(), pO.data_ptr(), pm.data_ptr(), pl.data_ptr(), oO.data_ptr(), B, model.H_kv, model.G, L, L, S, S, inv_sqrt_d, gain_s1, kappa, tau, 4, 64, c0_b, c1_b), warmup=3, iters=12)
                    torch.cuda.synchronize()
                    s_bs[tag_bs] += tb
                    l_survs[tag_bs].append(scnt.float().sum().item() / float(B * model.H_kv * L))
                s_fp16 += tf; s_had4 += th4; s_tq3 += ttq
                del K2s, Kmeta, Kres, V4b, Vsb, Q, Kr, K, V

            tag = f"B={B}_L={L}"
            print(f"  {tag:<12} ({model.n_layers}L sum ms): FP16={s_fp16/1000:6.3f}ms | Had4={s_had4/1000:6.3f}ms | TQ3={s_tq3/1000:6.3f}ms | BS_fast={s_bs['fast']/1000:6.3f}ms ({np.mean(l_survs['fast'])*100:4.1f}% surv, {s_fp16/s_bs['fast']:.2f}x FP16, {s_had4/s_bs['fast']:.2f}x Had4, {s_tq3/s_bs['fast']:.2f}x TQ3) | BS_bal={s_bs['bal']/1000:6.3f}ms ({s_fp16/s_bs['bal']:.2f}x FP16)")
            all_res[tag] = {
                "B": B, "L": L, "n_layers": model.n_layers,
                "fp16_total_ms": s_fp16/1000.0, "had4_total_ms": s_had4/1000.0, "tq3_total_ms": s_tq3/1000.0,
                "bitspike": {
                    t: {
                        "total_ms": s_bs[t]/1000.0, "mean_surv": float(np.mean(l_survs[t])),
                        "layer_survs": l_survs[t],
                        "speedup_vs_fp16": s_fp16/s_bs[t], "speedup_vs_had4": s_had4/s_bs[t], "speedup_vs_tq3": s_tq3/s_bs[t],
                    } for t in ("fast", "bal", "acc")
                },
            }
        if L != lengths[-1]:
            model.restore_gpu_layers()
        del captured
        torch.cuda.empty_cache()
    return all_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--mode", choices=["ppl", "niah", "real_gpu"], required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--n_seq", type=int, default=20)
    ap.add_argument("--suffix", type=int, default=512)
    ap.add_argument("--max_gpu_layers", type=int, default=999)
    ap.add_argument("--lengths", type=str, default="4096,8192,16384")
    ap.add_argument("--batches", type=str, default="1,4,8")
    ap.add_argument("--so_path", type=str, default="/tmp/libbitspike_kv_v4.so")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    so_sha = sha256_file(args.so_path)
    lib = load_v4(args.so_path)
    model = PureAWQQwen2Model(args.model, max_gpu_layers=args.max_gpu_layers)
    cbs = build_codebooks(d=model.d, seed=0)
    val_tokens = load_eval_tokens_for_model(args.model, n_needed=350000)

    if args.mode == "ppl":
        runner = PackedRunnerV4(lib, model.H_kv, model.G, model.d, args.ctx, cbs)
        eval_start = args.ctx - args.suffix
        seqs = [val_tokens[i * args.ctx : (i + 1) * args.ctx].clone() for i in range(args.n_seq)]
        methods = [
            ("fp16_hip",          "hip_fp16",         {}, 16.0),
            ("had4_hip",          "hip_had4",         {"center_k": True}, 4.125),
            ("had4_hip_UNCENTERED","hip_had4",        {"center_k": False}, 4.125),
            ("had3_dense",        "hadamard_3b",      {"center_k": True}, 3.125),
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
        for si, seq in enumerate(seqs):
            t0 = time.time()
            pkv = awq_prefill_kv(model, seq[:eval_start])
            for name, mode, cfg, _ in methods:
                nll, ls = awq_eval_suffix(model, runner, seq[eval_start:], pkv, eval_start, mode, cfg)
                per_nll[name].append(nll); per_surv[name].append(ls)
            del pkv
            if (si + 1) % 5 == 0 or si == 0:
                print(f"  Seq {si+1:2d}/{args.n_seq} ({time.time()-t0:.1f}s) | FP16={math.exp(np.mean(per_nll['fp16_hip'])):.4f} Had4={math.exp(np.mean(per_nll['had4_hip'])):.4f} TQ3={math.exp(np.mean(per_nll['tq3_hip'])):.4f} BS_fast={math.exp(np.mean(per_nll['bitspike_hip_fast'])):.4f} BS_bal={math.exp(np.mean(per_nll['bitspike_hip_bal'])):.4f} BS_acc={math.exp(np.mean(per_nll['bitspike_hip_acc'])):.4f}", flush=True)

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
        payload = {"model": args.model, "weight_quant": "AWQ-W4-g128", "artifact_sha256": so_sha, "ctx": args.ctx, "n_seq": args.n_seq, "suffix": args.suffix, "unique_target_tokens": args.n_seq*(args.suffix-1), "H_q": model.H_q, "H_kv": model.H_kv, "G": model.G, "d": model.d, "methods": summary}
    elif args.mode == "niah":
        tok = AutoTokenizer.from_pretrained(args.model)
        runner = PackedRunnerV4(lib, model.H_kv, model.G, model.d, args.ctx + 256, cbs)
        res = run_awq_niah(model, tok, runner, val_tokens, args.ctx)
        payload = {"model": args.model, "weight_quant": "AWQ-W4-g128", "artifact_sha256": so_sha, "ctx": args.ctx, "niah": res}
    else:
        res = run_awq_real_gpu(model, lib, cbs, val_tokens, [int(x) for x in args.lengths.split(",")], [int(x) for x in args.batches.split(",")])
        payload = {"model": args.model, "weight_quant": "AWQ-W4-g128", "artifact_sha256": so_sha, "real_gpu": res}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
