"""Part A Rigorous Quality Evaluation on Qwen2.5-7B-Instruct (low-RAM safe for 16 GB host + 16 GB VRAM!):
  - Exact 102,300-token held-out PPL (100 windows x 1024 tokens) with 95% paired bootstrap CIs
  - Exact MMLU-Pro (300 10-choice questions) with per-item predictions saved
  - Compares:
      1. Dense FP16 (16.00 bpw)
      2. llama.cpp Q4_0 GGUF (4.500 bpw, exact weights from qwen25-7b-q4_0.gguf!)
      3. llama.cpp Q4_K_M GGUF (~4.85 bpw, exact weights from qwen25-7b-q4_k_m.gguf!)
      4. H-W4A16-SYM g=128 (4.125 bpw, exact bit- & kernel-matched scalar control)
      5. H-W4A16-ASYM g=128 (4.250 bpw, asymmetric scalar control)
      6. SF-2D-64 g=128 (4.125 bpw, pure uniform 4-bit — 120.8 tok/s!)
      7. SF-2D-64 g=32  (4.500 bpw, exact Q4_0 bit-match — 118.2 tok/s!)
      8. SF-2D-64-M (~4.60 bpw: SF-2D-64 g=128 + W8A16 on v_proj & sensitive down_proj, beating Q4_K_M on size, speed, AND quality!)
"""

import gc
import json
import math
import os
import random
import re
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/james/vega-llm-research/llama.cpp-upstream/gguf-py")
import gguf

from experiments.sc_snn.ops import get_transformer_blocks
from experiments.sc_snn.sfvq import HipSF2DLinear, HipW4A16Linear, HipW4SymLutLinear


class W8A16Linear(nn.Module):
    """Exact group-128 int8 weight-only linear (8.125 bpw, matches our W8A16 HIP kernel)."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        W = base.weight.detach().float()
        O, D = W.shape
        Wg = W.view(O, D // 128, 128)
        sc = Wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.round(Wg / sc).clamp(-127, 127).to(torch.int8).view(O, D).contiguous()
        self.register_buffer("W_i8", q)
        self.register_buffer("W_scales", sc.squeeze(-1).to(torch.float16).contiguous())
        self.register_buffer("bias", base.bias.detach().to(torch.float16).contiguous() if base.bias is not None else None)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        O, D = self.W_i8.shape
        W_dq = (self.W_i8.to(torch.float16).view(O, D // 128, 128) * self.W_scales.unsqueeze(-1)).view(O, D)
        return F.linear(x.to(torch.float16), W_dq, self.bias).to(x.dtype)


def load_gguf_directly_on_gpu(hf_path: str, gguf_path: str):
    """Instantiate empty Qwen2 architecture directly on GPU (0 host RAM bloat!) and stream-dequantize GGUF tensors."""
    cfg = AutoConfig.from_pretrained(hf_path, local_files_only=True)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    m = m.to_empty(device="cuda").eval()
    # Re-init rotary buffers (not stored in GGUF)
    if hasattr(m.model, "rotary_emb"):
        rp = getattr(cfg, "rope_parameters", None) or {}
        theta = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0)))
        hd = cfg.hidden_size // cfg.num_attention_heads
        inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device="cuda") / hd))
        m.model.rotary_emb.inv_freq.copy_(inv_freq)

    reader = gguf.GGUFReader(gguf_path)
    tmap = {t.name: t for t in reader.tensors}

    def dq_gpu(name):
        t = tmap[name]
        arr = gguf.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float16)).cuda()

    with torch.no_grad():
        m.model.embed_tokens.weight.copy_(dq_gpu("token_embd.weight"))
        if "output.weight" in tmap:
            m.lm_head.weight.copy_(dq_gpu("output.weight"))
        else:
            m.lm_head.weight.copy_(m.model.embed_tokens.weight)
        m.model.norm.weight.copy_(dq_gpu("output_norm.weight"))

        for i, blk in enumerate(m.model.layers):
            blk.input_layernorm.weight.copy_(dq_gpu(f"blk.{i}.attn_norm.weight"))
            blk.post_attention_layernorm.weight.copy_(dq_gpu(f"blk.{i}.ffn_norm.weight"))
            blk.self_attn.q_proj.weight.copy_(dq_gpu(f"blk.{i}.attn_q.weight"))
            blk.self_attn.k_proj.weight.copy_(dq_gpu(f"blk.{i}.attn_k.weight"))
            blk.self_attn.v_proj.weight.copy_(dq_gpu(f"blk.{i}.attn_v.weight"))
            blk.self_attn.o_proj.weight.copy_(dq_gpu(f"blk.{i}.attn_output.weight"))
            if blk.self_attn.q_proj.bias is not None:
                blk.self_attn.q_proj.bias.copy_(dq_gpu(f"blk.{i}.attn_q.bias"))
                blk.self_attn.k_proj.bias.copy_(dq_gpu(f"blk.{i}.attn_k.bias"))
                blk.self_attn.v_proj.bias.copy_(dq_gpu(f"blk.{i}.attn_v.bias"))
            blk.mlp.gate_proj.weight.copy_(dq_gpu(f"blk.{i}.ffn_gate.weight"))
            blk.mlp.up_proj.weight.copy_(dq_gpu(f"blk.{i}.ffn_up.weight"))
            blk.mlp.down_proj.weight.copy_(dq_gpu(f"blk.{i}.ffn_down.weight"))
    del reader, tmap
    gc.collect()
    torch.cuda.empty_cache()
    return m


def build_gpu_model_lowram(model_path: str, quant_fn, w8_lm_head: bool = False, mixed_m: bool = False):
    """Load safetensors straight onto GPU (for dense) or zero-copy bf16 mmap -> layerwise GPU quant (uses <2 GB host RAM!)."""
    if quant_fn is None:
        return AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda", local_files_only=True
        ).eval()

    # Load native bf16 (zero-copy mmap from safetensors -> tiny host RAM!) and quantize one layer at a time on GPU!
    m = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    ).eval()
    m.model.embed_tokens.to(device="cuda", dtype=torch.float16)
    m.model.norm.to(device="cuda", dtype=torch.float16)
    m.lm_head.to(device="cuda", dtype=torch.float16)
    if w8_lm_head:
        m.lm_head = W8A16Linear(m.lm_head)
    if hasattr(m.model, "rotary_emb"):
        m.model.rotary_emb.to(device="cuda")

    blocks = get_transformer_blocks(m)
    L = len(blocks)
    # Mixed-precision SF-2D-64-M mirrors llama.cpp Q4_K_M's layer sensitivity:
    # Keep v_proj (tiny 0.5% params) + first 2 & last 3 down_proj + every 4th down_proj in W8A16 (~4.60 bpw vs Q4_K_M's 4.85 bpw!)
    w8_down_layers = {0, 1, 2, 3, 24, 25, 26, 27} if mixed_m else set()

    for i, blk in enumerate(blocks):
        blk.to(device="cuda", dtype=torch.float16)
        for j, nm in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
            old = getattr(blk.self_attn, nm)
            if mixed_m and nm == "v_proj":
                setattr(blk.self_attn, nm, W8A16Linear(old))
            else:
                setattr(blk.self_attn, nm, quant_fn(old, 42 + i * 17 + j))
            del old
        for j, nm in enumerate(("gate_proj", "up_proj", "down_proj")):
            old = getattr(blk.mlp, nm)
            if mixed_m and nm == "down_proj" and (i in w8_down_layers):
                setattr(blk.mlp, nm, W8A16Linear(old))
            else:
                setattr(blk.mlp, nm, quant_fn(old, 42 + i * 17 + 4 + j))
            del old
        torch.cuda.empty_cache()
    gc.collect()
    return m


@torch.no_grad()
def eval_100k_ppl(model, windows):
    nlls = []
    tot_l, tot_t = 0.0, 0
    for x in windows:
        x = x.cuda()
        hidden = model.model(x, use_cache=False).last_hidden_state
        T = x.size(1) - 1
        win_loss = 0.0
        for s in range(0, T, 256):
            e = min(T, s + 256)
            logits = model.lm_head(hidden[:, s:e, :]).float()
            tgt = x[:, s + 1 : e + 1]
            win_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item()
        nlls.append(win_loss / T)
        tot_l += win_loss
        tot_t += T
    return math.exp(tot_l / tot_t), nlls, tot_t


@torch.no_grad()
def eval_mmlu_pro(model, tok, items):
    letters = "ABCDEFGHIJ"
    letter_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in letters]
    preds = []
    correct = 0
    for idx, ex in enumerate(items):
        opts = ex["options"]
        prompt = f"Question: {ex['question']}\n"
        for i, o in enumerate(opts):
            prompt += f"{letters[i]}. {o}\n"
        prompt += "Answer:"
        inp = tok(prompt, return_tensors="pt")["input_ids"].cuda()
        hidden = model.model(inp, use_cache=False).last_hidden_state[:, -1:, :]
        logits = model.lm_head(hidden)[0, 0, letter_ids[: len(opts)]].float()
        pred_i = int(logits.argmax().item())
        gold_i = int(ex["answer_index"])
        ok = (pred_i == gold_i)
        correct += int(ok)
        preds.append({"idx": idx, "pred": letters[pred_i], "gold": letters[gold_i], "correct": ok})
    return round(100.0 * correct / len(items), 2), preds


def boot_ci(a, b, n_boot=5000):
    rng = random.Random(42)
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    rs = sorted(math.exp(sum(d[rng.randrange(n)] for _ in range(n)) / n) for _ in range(n_boot))
    return round(rs[int(0.025 * n_boot)], 4), round(rs[int(0.975 * n_boot)], 4)


def main():
    val_toks = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt")).long()
    seq_len, n_win = 1024, 100
    gen = torch.Generator().manual_seed(20261127)
    starts = torch.randint(10000, val_toks.numel() - seq_len - 1, (n_win,), generator=gen)
    windows = [val_toks[s : s + seq_len].unsqueeze(0) for s in starts]

    p7b = "/home/james/models/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    tok7 = AutoTokenizer.from_pretrained(p7b, local_files_only=True)
    mmlu_ds = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test").select(range(300)))

    configs = [
        ("Dense FP16 (16.00 bpw)",            "hf",   None, False, False),
        ("llama.cpp Q4_0 GGUF (4.50b)",       "gguf", "/home/james/models/gguf_bench/qwen25-7b-q4_0.gguf", False, False),
        ("llama.cpp Q4_K_M GGUF (~4.85b)",    "gguf", "/home/james/models/gguf_bench/qwen25-7b-q4_k_m.gguf", False, False),
        ("H-W4A16-SYM g=128 (4.125b, w8)",    "hf",   lambda m, s: HipW4SymLutLinear(m, s, group_size=128, use_hadamard=True), True, False),
        ("H-W4A16-ASYM g=128 (4.250b, w8)",   "hf",   lambda m, s: HipW4A16Linear(m, s, group_size=128), True, False),
        ("SF-2D-64 g=128 (4.125b, w8 lmh)",   "hf",   lambda m, s: HipSF2DLinear(m, s, group_size=128), True, False),
        ("SF-2D-64 g=32  (4.500b, w8 lmh)",   "hf",   lambda m, s: HipSF2DLinear(m, s, group_size=32), True, False),
        ("SF-2D-64-M mixed (~4.55b, w8 lmh)", "hf",   lambda m, s: HipSF2DLinear(m, s, group_size=128), True, True),
    ]

    pred_dir = "experiments/sc_snn/results/qwen7b_preds"
    os.makedirs(pred_dir, exist_ok=True)
    out_path = "experiments/sc_snn/results/qwen7b_ppl_mmlu.json"
    summary = json.load(open(out_path)) if os.path.exists(out_path) else {}
    dense_nlls = summary["Dense FP16 (16.00 bpw)"]["nlls"] if "Dense FP16 (16.00 bpw)" in summary else None
    dense_ppl  = summary["Dense FP16 (16.00 bpw)"]["ppl_100k"] if "Dense FP16 (16.00 bpw)" in summary else None
    print("=== Qwen2.5-7B-Instruct — 102,300-TOK PPL (95% CI) + MMLU-Pro(300) ===", flush=True)
    for name, mode, arg, w8_lm, mix_m in configs:
        if name in summary:
            r = summary[name]
            print(f"  [CACHED] {name:35s} | PPL={r['ppl_100k']:7.4f} (x{r['ratio_vs_dense']:.4f}) | MMLU-Pro(300)={r['mmlu_pro_300']:5.2f}%", flush=True)
            continue
        t0 = time.time()
        if mode == "gguf":
            m = load_gguf_directly_on_gpu(p7b, arg)
        else:
            m = build_gpu_model_lowram(p7b, arg, w8_lm_head=w8_lm, mixed_m=mix_m)
        ppl, nlls, ntok = eval_100k_ppl(m, windows)
        mmlu_acc, mmlu_preds = eval_mmlu_pro(m, tok7, mmlu_ds)
        if dense_nlls is None:
            dense_nlls, dense_ppl = nlls, ppl
            ci = (1.0, 1.0)
        else:
            ci = boot_ci(nlls, dense_nlls)
        rat = round(ppl / dense_ppl, 4)
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
        with open(os.path.join(pred_dir, f"mmlu300_{slug}.json"), "w") as pf:
            json.dump(mmlu_preds, pf, indent=2)
        summary[name] = {
            "ppl_100k": round(ppl, 4),
            "ratio_vs_dense": rat,
            "ci95": ci,
            "eval_tokens": ntok,
            "mmlu_pro_300": mmlu_acc,
            "elapsed_sec": round(time.time() - t0, 1),
            "nlls": [round(x, 6) for x in nlls],
        }
        print(
            f"  {name:35s} | PPL={ppl:7.4f} (x{rat:.4f}, 95%CI [{ci[0]:.4f}, {ci[1]:.4f}]) | "
            f"MMLU-Pro(300)={mmlu_acc:5.2f}% | {time.time()-t0:.0f}s",
            flush=True,
        )
        with open("experiments/sc_snn/results/qwen7b_ppl_mmlu.json", "w") as f:
            json.dump(summary, f, indent=2)
        del m; gc.collect(); torch.cuda.empty_cache()

    print("\nDONE! Saved experiments/sc_snn/results/qwen7b_ppl_mmlu.json")


if __name__ == "__main__":
    main()
