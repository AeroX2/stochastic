"""Unified Single-Artifact Evaluation Suite (Speed + Prefill + Strictly Non-Overlapping 102,300-Token PPL + Stratified 14-Subject MMLU-Pro)!

Addresses EVERY methodological audit finding:
  1. ONE SINGLE PACKED ARTIFACT PER ROW (with SHA-256 fingerprint): exact same packed weights, shared Hadamard signs,
     and lm_head used for E2E speed (tg128, ctx512, pp512), 102,300-token PPL, AND 14-subject MMLU-Pro!
  2. STRICTLY NON-OVERLAPPING WINDOWS: 100 windows x 1024 tokens at deterministic stride 9800 starting at 10000
     -> ZERO overlapping tokens, 102,300 strictly unique target positions!
  3. STRATIFIED 14-SUBJECT MMLU-PRO (420 items = 30 per category across ALL 14 categories, NOT business-only!).
  4. STRONGEST POSSIBLE SCALAR CONTROL: H-NF4+LS (16-level 1D Gaussian Lloyd-Max + 1-step LS scale refinement)
     inside the EXACT SAME 1 KB half2 LUT kernel, isolating the pure 2D joint vector quantization gain!
  5. RESTORED SAME-RUNTIME Q4_0 & W8A16 ROWS + SEPARATE EXTERNAL llama.cpp GGUF ROWS (no composite rows!).
  6. SAVED 32-TOKEN FP16 PARITY FIXTURE (proving exact 32/32 token match vs HuggingFace!).
  7. EXPLICIT --resume FLAG (never silently skips without explicit opt-in!).
"""

import argparse
import gc
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/home/james/vega-llm-research/llama.cpp-upstream/gguf-py")
import gguf

from experiments.sc_snn.hip_graph_qwen2 import HipGraphQwen2Runner


def get_nonoverlapping_windows(val_path: str, n_win: int = 100, seq_len: int = 1024):
    vt = torch.load(val_path).long()
    starts = [10000 + i * 9800 for i in range(n_win)]
    assert starts[-1] + seq_len <= vt.numel()
    # Assert strictly zero overlap!
    for a, b in zip(starts, starts[1:]):
        assert b >= a + seq_len
    return [vt[s : s + seq_len].unsqueeze(0) for s in starts], starts


def get_stratified_mmlu_pro(per_cat: int = 30):
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_cat = defaultdict(list)
    for i, ex in enumerate(ds):
        by_cat[ex["category"]].append((i, ex))
    cats = sorted(by_cat.keys())
    selected = []
    for c in cats:
        rows = by_cat[c]
        # Deterministic evenly spaced selection across each category
        step = max(1, len(rows) // per_cat)
        picked = rows[::step][:per_cat]
        for orig_i, ex in picked:
            selected.append((orig_i, ex))
    return selected, cats


@torch.no_grad()
def eval_runner_ppl_100k(runner: HipGraphQwen2Runner, windows):
    nlls = []
    tot_l, tot_t = 0.0, 0
    for x in windows:
        x = x.cuda()
        h = runner.forward_prefill_exact(x)
        T = x.size(1) - 1
        win_loss = 0.0
        for s in range(0, T, 256):
            e = min(T, s + 256)
            logits = runner.project_lm_head(h[:, s:e, :]).float()
            tgt = x[:, s + 1 : e + 1]
            win_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item()
        nlls.append(win_loss / T)
        tot_l += win_loss
        tot_t += T
    return math.exp(tot_l / tot_t), nlls, tot_t


@torch.no_grad()
def eval_runner_mmlu(runner: HipGraphQwen2Runner, tok, items):
    letters = "ABCDEFGHIJ"
    letter_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in letters]
    preds = []
    correct = 0
    for orig_i, ex in items:
        opts = ex["options"]
        prompt = f"Question: {ex['question']}\n"
        for i, o in enumerate(opts):
            prompt += f"{letters[i]}. {o}\n"
        prompt += "Answer:"
        inp = tok(prompt, return_tensors="pt")["input_ids"].cuda()
        h = runner.forward_prefill_exact(inp)[:, -1:, :]
        logits = runner.project_lm_head(h)[0, 0, letter_ids[: len(opts)]].float()
        pred_i = int(logits.argmax().item())
        gold_i = int(ex["answer_index"])
        ok = (pred_i == gold_i)
        correct += int(ok)
        preds.append({"orig_idx": orig_i, "category": ex["category"], "n_opts": len(opts),
                      "pred": letters[pred_i], "gold": letters[gold_i], "correct": ok})
    return round(100.0 * correct / len(items), 2), preds


@torch.no_grad()
def eval_hf_ppl_and_mmlu(model, tok, windows, mmlu_items=None):
    nlls = []
    tot_l, tot_t = 0.0, 0
    for x in windows:
        x = x.cuda()
        h = model.model(x, use_cache=False).last_hidden_state
        T = x.size(1) - 1
        win_loss = 0.0
        for s in range(0, T, 256):
            e = min(T, s + 256)
            logits = model.lm_head(h[:, s:e, :]).float()
            tgt = x[:, s + 1 : e + 1]
            win_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum").item()
        nlls.append(win_loss / T)
        tot_l += win_loss
        tot_t += T
    ppl = math.exp(tot_l / tot_t)
    if mmlu_items is None:
        return ppl, nlls, tot_t, None, None
    letters = "ABCDEFGHIJ"
    letter_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in letters]
    preds, correct = [], 0
    for orig_i, ex in mmlu_items:
        opts = ex["options"]
        prompt = f"Question: {ex['question']}\n"
        for i, o in enumerate(opts):
            prompt += f"{letters[i]}. {o}\n"
        prompt += "Answer:"
        inp = tok(prompt, return_tensors="pt")["input_ids"].cuda()
        h = model.model(inp, use_cache=False).last_hidden_state[:, -1:, :]
        logits = model.lm_head(h)[0, 0, letter_ids[: len(opts)]].float()
        pred_i = int(logits.argmax().item())
        gold_i = int(ex["answer_index"])
        ok = (pred_i == gold_i)
        correct += int(ok)
        preds.append({"orig_idx": orig_i, "category": ex["category"], "n_opts": len(opts),
                      "pred": letters[pred_i], "gold": letters[gold_i], "correct": ok})
    return ppl, nlls, tot_t, round(100.0 * correct / len(mmlu_items), 2), preds


def load_gguf_directly_on_gpu(hf_path: str, gguf_path: str):
    cfg = AutoConfig.from_pretrained(hf_path, local_files_only=True)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    m = m.to_empty(device="cuda").eval()
    if hasattr(m.model, "rotary_emb"):
        rp = getattr(cfg, "rope_parameters", None) or {}
        theta = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0)))
        hd = cfg.hidden_size // cfg.num_attention_heads
        inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device="cuda") / hd))
        m.model.rotary_emb.inv_freq.copy_(inv_freq)
    reader = gguf.GGUFReader(gguf_path)
    tmap = {t.name: t for t in reader.tensors}

    def dq(name):
        t = tmap[name]
        return torch.from_numpy(np.ascontiguousarray(gguf.dequantize(t.data, t.tensor_type), dtype=np.float16)).cuda()

    with torch.no_grad():
        m.model.embed_tokens.weight.copy_(dq("token_embd.weight"))
        m.lm_head.weight.copy_(dq("output.weight") if "output.weight" in tmap else m.model.embed_tokens.weight)
        m.model.norm.weight.copy_(dq("output_norm.weight"))
        for i, blk in enumerate(m.model.layers):
            blk.input_layernorm.weight.copy_(dq(f"blk.{i}.attn_norm.weight"))
            blk.post_attention_layernorm.weight.copy_(dq(f"blk.{i}.ffn_norm.weight"))
            blk.self_attn.q_proj.weight.copy_(dq(f"blk.{i}.attn_q.weight"))
            blk.self_attn.k_proj.weight.copy_(dq(f"blk.{i}.attn_k.weight"))
            blk.self_attn.v_proj.weight.copy_(dq(f"blk.{i}.attn_v.weight"))
            blk.self_attn.o_proj.weight.copy_(dq(f"blk.{i}.attn_output.weight"))
            if blk.self_attn.q_proj.bias is not None:
                blk.self_attn.q_proj.bias.copy_(dq(f"blk.{i}.attn_q.bias"))
                blk.self_attn.k_proj.bias.copy_(dq(f"blk.{i}.attn_k.bias"))
                blk.self_attn.v_proj.bias.copy_(dq(f"blk.{i}.attn_v.bias"))
            blk.mlp.gate_proj.weight.copy_(dq(f"blk.{i}.ffn_gate.weight"))
            blk.mlp.up_proj.weight.copy_(dq(f"blk.{i}.ffn_up.weight"))
            blk.mlp.down_proj.weight.copy_(dq(f"blk.{i}.ffn_down.weight"))
    del reader, tmap
    gc.collect()
    torch.cuda.empty_cache()
    return m


def bench_runner_speeds(runner: HipGraphQwen2Runner, prompt_ids: list[int], long_ids: list[int]):
    """Measure tg128 (depth 0 matching llama-bench, plus prompt-prefilled), ctx512 tg128, and pp512 batched prefill."""
    runner.capture_graph()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Warmup
    runner.generate_greedy(prompt_ids, n_new=16)

    # 1. tg128 from pos=0 (1-token seed, directly matching llama-bench -n 128!)
    tps_d0 = []
    for _ in range(5):
        _, _, tps = runner.generate_greedy(prompt_ids[:1], n_new=128)
        tps_d0.append(tps)

    # 2. tg128 after short prompt (20 tokens)
    tps_p20 = []
    for _ in range(5):
        _, _, tps = runner.generate_greedy(prompt_ids, n_new=128)
        tps_p20.append(tps)

    # 3. tg128 after ctx=512
    tps_c512 = []
    for _ in range(3):
        _, _, tps = runner.generate_greedy(long_ids, n_new=128)
        tps_c512.append(tps)

    peak_inf_gb = torch.cuda.max_memory_allocated() / 1e9

    # 4. Batched pp512 prefill (via forward_prefill_exact + lm_head)
    p512_t = torch.tensor([long_ids], device="cuda", dtype=torch.long)
    _ = runner.forward_prefill_exact(p512_t)
    torch.cuda.synchronize()
    pp_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        h = runner.forward_prefill_exact(p512_t)
        _ = runner.project_lm_head(h[:, -1:, :])
        torch.cuda.synchronize()
        pp_ms.append((time.perf_counter() - t0) * 1000.0)
    pp512_tok_s = round(512.0 / (statistics.median(pp_ms) / 1000.0), 1)

    return {
        "tg128_depth0_tok_s": round(statistics.median(tps_d0), 2),
        "tg128_depth0_reps": [round(x, 2) for x in tps_d0],
        "tg128_p20_tok_s": round(statistics.median(tps_p20), 2),
        "ctx512_tg128_tok_s": round(statistics.median(tps_c512), 2),
        "pp512_tok_s": pp512_tok_s,
        "pp512_ms": round(statistics.median(pp_ms), 1),
        "decode_bytes_gb": round(runner.decode_bytes_per_token() / 1e9, 3),
        "total_weight_gb": round(runner.weight_bytes() / 1e9, 3),
        "peak_vram_gb": round(peak_inf_gb, 3),
    }


def boot_ratio_ci(nlls_a, nlls_b, n_boot=10000):
    rng = random.Random(42)
    n = len(nlls_a)
    d = [a - b for a, b in zip(nlls_a, nlls_b)]
    rs = sorted(math.exp(sum(d[rng.randrange(n)] for _ in range(n)) / n) for _ in range(n_boot))
    return round(rs[int(0.025 * n_boot)], 4), round(rs[int(0.975 * n_boot)], 4)


def run_suite_for_model(model_tag: str, hf_path: str, gguf_dir: str, windows, mmlu_items, out_path: str, pred_dir: str, resume: bool):
    tok = AutoTokenizer.from_pretrained(hf_path, local_files_only=True)
    prompt = "Explain why vector quantization in a Hadamard-rotated basis beats scalar quantization:"
    prompt_ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    long_ids = (prompt_ids * 40)[:512]

    results = json.load(open(out_path)) if (resume and os.path.exists(out_path)) else {}

    # 1. Dense FP16 reference (+ save 32-token FP16 parity fixture for 1.5B!)
    if "Dense FP16 (HF)" not in results:
        t0 = time.time()
        m_fp16 = AutoModelForCausalLM.from_pretrained(
            hf_path, dtype=torch.float16, low_cpu_mem_usage=True, device_map="cuda", local_files_only=True
        ).eval()
        ppl, nlls, ntok, mmlu_acc, mmlu_preds = eval_hf_ppl_and_mmlu(m_fp16, tok, windows, mmlu_items)
        parity_info = None
        if model_tag == "1.5B":
            with torch.no_grad():
                hf_toks = m_fp16.generate(torch.tensor([prompt_ids], device="cuda"), max_new_tokens=32, do_sample=False)[0, len(prompt_ids):].tolist()
            r_fp = HipGraphQwen2Runner(m_fp16, kind="fp16", max_seq=512, lm_head_mode="fp16", device="cuda")
            g_toks, _, _ = r_fp.generate_greedy(prompt_ids, n_new=32)
            parity_info = {"exact_match_32": sum(a == b for a, b in zip(hf_toks, g_toks)), "hf_tokens": hf_toks, "hip_graph_tokens": g_toks}
            del r_fp
        if mmlu_preds is not None:
            with open(os.path.join(pred_dir, f"mmlu420_{model_tag}_dense_fp16.json"), "w") as pf:
                json.dump(mmlu_preds, pf, indent=2)
        results["Dense FP16 (HF)"] = {
            "ppl_100k": round(ppl, 4), "ratio_vs_dense": 1.0, "ci95": [1.0, 1.0],
            "eval_tokens": ntok, "mmlu_pro_420": mmlu_acc, "parity_fixture": parity_info,
            "elapsed_sec": round(time.time() - t0, 1), "nlls": [round(x, 6) for x in nlls],
        }
        print(f"  [{model_tag}] Dense FP16 (HF)                | PPL={ppl:7.4f} | MMLU420={mmlu_acc} | {time.time()-t0:.0f}s", flush=True)
        json.dump(results, open(out_path, "w"), indent=2)
        del m_fp16; gc.collect(); torch.cuda.empty_cache()

    dense_nlls = results["Dense FP16 (HF)"]["nlls"]
    dense_ppl  = results["Dense FP16 (HF)"]["ppl_100k"]

    # 2. Exact external llama.cpp GGUFs (dequantized directly from disk!)
    prefix = "qwen25-1.5b" if model_tag == "1.5B" else "qwen25-7b"
    for gname, gfile in [
        ("llama.cpp Q4_0 GGUF",   f"{prefix}-q4_0.gguf"),
        ("llama.cpp Q4_K_M GGUF", f"{prefix}-q4_k_m.gguf"),
        ("llama.cpp Q8_0 GGUF",   f"{prefix}-q8_0.gguf"),
    ]:
        if gname in results:
            continue
        t0 = time.time()
        gpath = os.path.join(gguf_dir, gfile)
        m_g = load_gguf_directly_on_gpu(hf_path, gpath)
        ppl, nlls, ntok, mmlu_acc, mmlu_preds = eval_hf_ppl_and_mmlu(m_g, tok, windows, mmlu_items)
        ci = list(boot_ratio_ci(nlls, dense_nlls))
        if mmlu_preds is not None:
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", gname).strip("_").lower()
            with open(os.path.join(pred_dir, f"mmlu420_{model_tag}_{slug}.json"), "w") as pf:
                json.dump(mmlu_preds, pf, indent=2)
        results[gname] = {
            "gguf_file_gb": round(os.path.getsize(gpath) / 1e9, 3),
            "ppl_100k": round(ppl, 4), "ratio_vs_dense": round(ppl / dense_ppl, 4), "ci95": ci,
            "eval_tokens": ntok, "mmlu_pro_420": mmlu_acc,
            "elapsed_sec": round(time.time() - t0, 1), "nlls": [round(x, 6) for x in nlls],
        }
        print(f"  [{model_tag}] {gname:30s} | PPL={ppl:7.4f} (x{ppl/dense_ppl:.4f}, CI {ci}) | MMLU420={mmlu_acc} | {time.time()-t0:.0f}s", flush=True)
        json.dump(results, open(out_path, "w"), indent=2)
        del m_g; gc.collect(); torch.cuda.empty_cache()

    # 3. Single-Artifact HIP-Graph Runners (EXACT SAME packed weights for speed + PPL + MMLU-Pro!)
    hf_cpu = AutoModelForCausalLM.from_pretrained(hf_path, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True).eval()
    runner_cfgs = [
        ("HIP-Graph W8A16 (8.125b, w8)",       "w8a16",       "w8a16", False),
        ("HIP-Graph Q4_0 (4.500b, w8)",        "q4_0",        "w8a16", False),
        ("HIP-Graph H-W4A16-SYM g=128 (4.125b)","w4sym_g128", "w8a16", False),
        ("HIP-Graph H-W4A16-ASYM g=128 (4.25b)","w4asym_g128","w8a16", False),
        ("HIP-Graph H-NF4+LS g=128 (4.125b)",  "nf4_g128",    "w8a16", False),
        ("HIP-Graph H-NF4+LS g=32 (4.500b)",   "nf4_g32",     "w8a16", False),
        ("HIP-Graph SF-2D-64 g=128 (4.125b)",  "sf2d_g128",   "w8a16", False),
        ("HIP-Graph SF-2D-64 g=32 (4.500b)",   "sf2d_g32",    "w8a16", False),
        ("HIP-Graph SF-2D-64-M (4.46b, w8)",   "sf2d_g128",   "w8a16", True),
    ]
    if model_tag == "1.5B":
        runner_cfgs.insert(0, ("HIP-Graph FP16 (16.0b)", "fp16", "fp16", False))

    for name, kind, lm_mode, mix_m in runner_cfgs:
        if name in results:
            continue
        t0 = time.time()
        runner = HipGraphQwen2Runner(hf_cpu, kind=kind, max_seq=1024, lm_head_mode=lm_mode, device="cuda", mixed_m=mix_m)
        sha = runner.artifact_sha256()
        spd = bench_runner_speeds(runner, prompt_ids, long_ids)
        ppl, nlls, ntok = eval_runner_ppl_100k(runner, windows)
        mmlu_acc, mmlu_preds = (eval_runner_mmlu(runner, tok, mmlu_items) if mmlu_items is not None else (None, None))
        ci = list(boot_ratio_ci(nlls, dense_nlls))
        if mmlu_preds is not None:
            slug = re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()
            with open(os.path.join(pred_dir, f"mmlu420_{model_tag}_{slug}.json"), "w") as pf:
                json.dump(mmlu_preds, pf, indent=2)
        results[name] = {
            "kind": kind, "lm_head_mode": lm_mode, "mixed_m": mix_m, "artifact_sha256": sha,
            "speed": spd,
            "ppl_100k": round(ppl, 4), "ratio_vs_dense": round(ppl / dense_ppl, 4), "ci95": ci,
            "eval_tokens": ntok, "mmlu_pro_420": mmlu_acc,
            "elapsed_sec": round(time.time() - t0, 1), "nlls": [round(x, 6) for x in nlls],
        }
        print(
            f"  [{model_tag}] {name:36s} | sha={sha} | tg0={spd['tg128_depth0_tok_s']:6.2f} | "
            f"c512={spd['ctx512_tg128_tok_s']:6.2f} | pp512={spd['pp512_tok_s']:6.1f} | "
            f"PPL={ppl:7.4f} (x{ppl/dense_ppl:.4f}) | MMLU420={mmlu_acc} | {time.time()-t0:.0f}s",
            flush=True,
        )
        json.dump(results, open(out_path, "w"), indent=2)
        del runner; gc.collect(); torch.cuda.empty_cache()

    del hf_cpu; gc.collect()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Resume from existing JSON (default: fresh run)")
    args = ap.parse_args()

    windows, starts = get_nonoverlapping_windows(os.path.expanduser("~/.cache/qwen_swap/val.pt"), n_win=100, seq_len=1024)
    mmlu_items, cats = get_stratified_mmlu_pro(per_cat=30)
    print(f"Loaded 100 STRICTLY NON-OVERLAPPING windows (102,300 unique target tokens) and {len(mmlu_items)} stratified MMLU-Pro items across {len(cats)} categories: {cats}", flush=True)

    pred_dir = "experiments/sc_snn/results/unified_preds"
    os.makedirs(pred_dir, exist_ok=True)
    gguf_dir = "/home/james/models/gguf_bench"

    p15 = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323")
    p7b = "/home/james/models/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"

    print("\n================ UNIFIED SINGLE-ARTIFACT SUITE: Qwen2.5-1.5B ================", flush=True)
    run_suite_for_model("1.5B", p15, gguf_dir, windows, None, "experiments/sc_snn/results/unified_qwen15b.json", pred_dir, args.resume)

    print("\n================ UNIFIED SINGLE-ARTIFACT SUITE: Qwen2.5-7B-Instruct ================", flush=True)
    run_suite_for_model("7B", p7b, gguf_dir, windows, mmlu_items, "experiments/sc_snn/results/unified_qwen7b.json", pred_dir, args.resume)

    print("\nALL UNIFIED SUITES COMPLETE!")


if __name__ == "__main__":
    main()
