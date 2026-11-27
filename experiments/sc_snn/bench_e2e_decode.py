"""Real End-to-End Full-Model Autoregressive Decode Benchmark (tokens/sec) on Radeon VII.

Measures ACTUAL wall-clock tokens/sec generating 128 tokens (batch=1, KV cache enabled)
through ALL 36 layers of Qwen2.5-3B (Attention + KV Cache + RoPE + RMSNorm + MLP + LM Head),
avoiding any single-matrix Amdahl's-law illusion!

Compares:
  1. Dense FP32
  2. Dense FP16
  3. ALL HipSobolLinear K=32 (100% multiplier-free across all 252 linear layers, 1B/wt!)
  4. ALL HipSobolLinear K=64 (100% multiplier-free across all 252 linear layers, 1B/wt!)
  5. Bi-Spiking 80% FP16 (column-skipping down_proj inside full 36-layer decode!)
"""

import gc
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.hip_sobol import HipSobolLinear
from experiments.sc_snn.ops import get_transformer_blocks


class SparseDecodeMLP(nn.Module):
    """Real column-skipping Bi-Spiking MLP for batch-1 GPU decode."""
    def __init__(self, orig_mlp, sparsity=0.80):
        super().__init__()
        self.gate_proj = orig_mlp.gate_proj
        self.up_proj = orig_mlp.up_proj
        self.W_down_T = nn.Parameter(orig_mlp.down_proj.weight.detach().t().contiguous(), requires_grad=False)
        self.sparsity = sparsity
        self.k_keep = max(1, int(round(self.W_down_T.shape[0] * (1.0 - sparsity))))

    @torch.no_grad()
    def forward(self, x):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        if x.shape[0] == 1 and x.shape[1] == 1:
            h_flat = h.view(-1)
            vals, idx = torch.topk(h_flat.abs(), self.k_keep, sorted=False)
            h_sub = h_flat.index_select(0, idx).unsqueeze(0)  # (1, k)
            W_sub = self.W_down_T.index_select(0, idx)        # (k, H)
            return torch.mm(h_sub, W_sub).view(1, 1, -1)
        # Prefill fallback: mask and dense matmul
        thr = h.abs().topk(self.k_keep, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
        h = h * (h.abs() >= thr)
        return torch.matmul(h, self.W_down_T)


@torch.no_grad()
def bench_decode(model, prompt_ids, n_new=128, warmup_new=16):
    # Warmup
    _ = model.generate(prompt_ids, max_new_tokens=warmup_new, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    peak_before = torch.cuda.memory_allocated() / 1e9

    # Measure prefill + n_new decode tokens separately!
    t0 = time.perf_counter()
    out = model(prompt_ids, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    torch.cuda.synchronize()
    t_prefill = time.perf_counter() - t0

    t1 = time.perf_counter()
    gen = [int(next_tok.item())]
    for _ in range(n_new - 1):
        out = model(next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        gen.append(int(next_tok.item()))
    torch.cuda.synchronize()
    t_decode = time.perf_counter() - t1

    tok_s = (n_new - 1) / t_decode
    ms_per_tok = (t_decode / (n_new - 1)) * 1000.0
    vram_gb = torch.cuda.memory_allocated() / 1e9
    return {
        "tok_per_s": round(tok_s, 2),
        "ms_per_tok": round(ms_per_tok, 2),
        "prefill_ms": round(t_prefill * 1000.0, 2),
        "vram_gb": round(vram_gb, 2),
        "sample_ids": gen[:12],
    }


def main():
    model_id = "Qwen/Qwen2.5-3B"
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = "Explain why stochastic computing uses 1-bit AND gates instead of floating-point multipliers:"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"].to("cuda")

    variants = [
        ("Dense FP32",             torch.float32, "dense",   0),
        ("Dense FP16",             torch.float16, "dense",   0),
        ("ALL HIP-Sobol K=32",     torch.float16, "sobol",  32),
        ("ALL HIP-Sobol K=64",     torch.float16, "sobol",  64),
        ("Bi-Spike 80% (FP16)",    torch.float16, "bispike",80),
        ("Unified: BiSpike80+S32", torch.float16, "unified",32),
    ]

    results = {"model": model_id, "gpu": torch.cuda.get_device_name(0), "prompt_tokens": int(prompt_ids.numel()), "runs": {}}
    print(f"=== END-TO-END FULL 36-LAYER DECODE BENCHMARK: {model_id} on {results['gpu']} ===")
    fp32_tps = None
    fp16_tps = None

    for name, dt, kind, val in variants:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).to("cuda").eval()
        if kind == "sobol":
            for i, layer in enumerate(get_transformer_blocks(model)):
                for j, (parent, attr) in enumerate([
                    (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj"),
                    (layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
                    (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
                ]):
                    setattr(parent, attr, HipSobolLinear(getattr(parent, attr), K=val, block_size=128, rotate=True, seed=42 + i * 17 + j))
        elif kind == "bispike":
            for layer in get_transformer_blocks(model):
                layer.mlp = SparseDecodeMLP(layer.mlp, sparsity=val / 100.0)
        elif kind == "unified":
            for i, layer in enumerate(get_transformer_blocks(model)):
                for j, (parent, attr) in enumerate([
                    (layer.mlp, "gate_proj"), (layer.mlp, "up_proj"),
                    (layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"),
                    (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"),
                ]):
                    setattr(parent, attr, HipSobolLinear(getattr(parent, attr), K=val, block_size=128, rotate=True, seed=42 + i * 17 + j))
                layer.mlp = SparseDecodeMLP(layer.mlp, sparsity=0.80)

        torch.cuda.empty_cache()
        r = bench_decode(model, prompt_ids, n_new=128, warmup_new=16)
        r["sample_text"] = tok.decode(r["sample_ids"])
        if name == "Dense FP32": fp32_tps = r["tok_per_s"]
        if name == "Dense FP16": fp16_tps = r["tok_per_s"]
        r["speedup_vs_fp32"] = round(r["tok_per_s"] / fp32_tps, 2) if fp32_tps else 1.0
        r["speedup_vs_fp16"] = round(r["tok_per_s"] / fp16_tps, 2) if fp16_tps else 1.0
        results["runs"][name] = r
        print(f"  {name:24s} | {r['tok_per_s']:6.2f} tok/s ({r['ms_per_tok']:6.2f} ms/tok) | "
              f"{r['speedup_vs_fp32']:4.2f}x FP32 | {r['speedup_vs_fp16']:4.2f}x FP16 | VRAM={r['vram_gb']:4.2f} GB | '{r['sample_text']}'")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    out_p = "experiments/sc_snn/results/e2e_decode_qwen3b.json"
    json.dump(results, open(out_p, "w"), indent=2)
    print("\nSaved", out_p)


if __name__ == "__main__":
    main()
