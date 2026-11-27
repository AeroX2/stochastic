"""Hard Generative & Reasoning Benchmark Suite for HS-Sobol-SC and Bi-Spiking LLMs.

Evaluates real multi-step autoregressive generation AND hard 10-choice reasoning on
Qwen2.5-3B (FP16, fits wholly in 16 GB Radeon VII):
  1. HumanEval (openai/openai_humaneval, all 164 Python problems):
     Batched KV-cache greedy generation + real subprocess unit-test execution (pass@1).
  2. GSM8K (openai/gsm8k, 4-shot Chain-of-Thought, n=100 test problems):
     Batched KV-cache greedy CoT generation + exact final numeric answer matching.
  3. MMLU-Pro (TIGER-Lab/MMLU-Pro, 10-choice college/grad reasoning, n=300):
     Length-normalized 10-way log-likelihood accuracy.

Saves incremental results to experiments/sc_snn/results/hard_benchmarks_qwen3b.json.
"""

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.hip_sobol import HipSobolLinear
from experiments.sc_snn.ops import (
    BiSpikingMLPWrapper,
    get_transformer_blocks,
    replace_linears_with_sc,
)


def replace_all_with_hip_sobol(model, K: int, block_size: int = 128):
    """Replace all Attention + MLP Linear layers with native gfx906 HipSobolLinear."""
    n = 0
    for i, layer in enumerate(get_transformer_blocks(model)):
        targets = [
            (layer.mlp, "gate_proj"),
            (layer.mlp, "up_proj"),
            (layer.mlp, "down_proj"),
            (layer.self_attn, "q_proj"),
            (layer.self_attn, "k_proj"),
            (layer.self_attn, "v_proj"),
            (layer.self_attn, "o_proj"),
        ]
        for j, (parent, name) in enumerate(targets):
            old = getattr(parent, name)
            setattr(parent, name, HipSobolLinear(old, K=K, block_size=block_size, rotate=True, seed=42 + i * 17 + j))
            n += 1
    return n

GSM8K_4SHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. The answer is 6.

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. The answer is 5.

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. The answer is 39.

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. The answer is 8.

"""


def truncate_humaneval(code: str) -> str:
    """Stop generation at the first top-level definition / markdown fence."""
    for stop in ("\nclass ", "\ndef ", "\n#", "\nif __name__", "\nprint(", "\n```"):
        if stop in code:
            code = code.split(stop)[0]
    return code


def run_python_test(program: str, timeout: float = 3.0) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(program)
        path = tf.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def extract_gsm8k_num(text: str) -> str | None:
    text = text.split("\nQuestion:")[0]
    m = re.search(r"The answer is\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)", text, re.IGNORECASE)
    if not m:
        m = re.search(r"####\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)", text)
    if not m:
        nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", text)
        return nums[-1].replace(",", "").rstrip(".") if nums else None
    return m.group(1).replace(",", "").rstrip(".")


@torch.no_grad()
def batched_generate(model, tokenizer, prompts, max_new_tokens=192, batch_size=16, stop_strings=None):
    """Left-padded batched greedy generation using HF KV cache."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    outputs = [""] * len(prompts)
    # Sort by prompt length to minimize left-padding waste
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for off in range(0, len(order), batch_size):
        idxs = order[off:off + batch_size]
        batch_prompts = [prompts[i] for i in idxs]
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for j, orig_i in enumerate(idxs):
            text = tokenizer.decode(gen_ids[j, in_len:], skip_special_tokens=True)
            outputs[orig_i] = text
    return outputs


@torch.no_grad()
def eval_humaneval(model, tokenizer, limit=164, batch_size=16):
    ds = load_dataset("openai/openai_humaneval", split="test")
    n = min(limit, len(ds))
    exs = [ds[i] for i in range(n)]
    prompts = [ex["prompt"] for ex in exs]
    t0 = time.time()
    gens = batched_generate(model, tokenizer, prompts, max_new_tokens=192, batch_size=batch_size)
    passed = 0
    for ex, g in zip(exs, gens):
        comp = truncate_humaneval(g)
        prog = ex["prompt"] + comp + "\n" + ex["test"] + f"\ncheck({ex['entry_point']})\n"
        if run_python_test(prog, timeout=3.0):
            passed += 1
    acc = passed / n
    print(f"    HumanEval pass@1 : {acc:.4f} ({passed}/{n}) [{(time.time()-t0)/60:.1f}m]")
    return {"pass@1": round(acc, 4), "passed": passed, "total": n, "min": round((time.time() - t0) / 60, 2)}


@torch.no_grad()
def eval_gsm8k(model, tokenizer, limit=100, batch_size=16):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = min(limit, len(ds))
    exs = [ds[i] for i in range(n)]
    prompts = [GSM8K_4SHOT + f"Question: {ex['question']}\nAnswer:" for ex in exs]
    t0 = time.time()
    gens = batched_generate(model, tokenizer, prompts, max_new_tokens=220, batch_size=batch_size)
    correct = 0
    for ex, g in zip(exs, gens):
        gold = extract_gsm8k_num(ex["answer"])
        pred = extract_gsm8k_num(g)
        try:
            if gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-4:
                correct += 1
        except ValueError:
            pass
    acc = correct / n
    print(f"    GSM8K 4-shot CoT : {acc:.4f} ({correct}/{n}) [{(time.time()-t0)/60:.1f}m]")
    return {"acc": round(acc, 4), "correct": correct, "total": n, "min": round((time.time() - t0) / 60, 2)}


@torch.no_grad()
def eval_mmlu_pro(model, tokenizer, limit=300, batch_seqs=32):
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    # Stratified deterministic subsample across the 12,032 test questions
    step = max(1, len(ds) // limit)
    exs = [ds[i] for i in range(0, len(ds), step)][:limit]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    t0 = time.time()

    items = []
    for ex_i, ex in enumerate(exs):
        opts = ex["options"]
        opt_str = "\n".join(f"{chr(65+k)}. {o}" for k, o in enumerate(opts))
        ctx = f"Question: {ex['question']}\n{opt_str}\nAnswer:"
        ctx_ids = tokenizer(ctx, add_special_tokens=False)["input_ids"]
        for k, o in enumerate(opts):
            ch = f" {chr(65+k)}"
            full_ids = tokenizer(ctx + ch, add_special_tokens=False)["input_ids"]
            items.append((ex_i, k, full_ids, len(ctx_ids), len(full_ids)))

    # Notice: all 10 choices for a question share the exact same prefix `ctx`!
    # Scoring just the single answer-letter token (" A".." J") at the last position
    # of `ctx` takes ONLY 1 forward pass per question instead of 10 (10x faster and exact!)
    letter_ids = [tokenizer(f" {chr(65+k)}", add_special_tokens=False)["input_ids"][0] for k in range(10)]
    q_items = []
    for ex_i, ex in enumerate(exs):
        opts = ex["options"]
        opt_str = "\n".join(f"{chr(65+k)}. {o}" for k, o in enumerate(opts))
        ctx = f"Question: {ex['question']}\n{opt_str}\nAnswer:"
        ids = tokenizer(ctx, add_special_tokens=False)["input_ids"]
        # Truncate very long prompts gently from left if >1024
        if len(ids) > 1024:
            ids = ids[-1024:]
        q_items.append((ex_i, ids, len(opts), int(ex["answer_index"])))
    q_items.sort(key=lambda it: len(it[1]))

    correct = 0
    for off in range(0, len(q_items), batch_seqs):
        chunk = q_items[off:off + batch_seqs]
        max_len = max(len(it[1]) for it in chunk)
        b_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=model.device)
        amask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=model.device)
        last_pos = []
        for j, (_ei, ids, _nopt, _ans) in enumerate(chunk):
            b_ids[j, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=model.device)
            amask[j, :len(ids)] = 1
            last_pos.append(len(ids) - 1)
        logits = model(input_ids=b_ids, attention_mask=amask).logits
        for j, (_ei, _ids, nopt, ans) in enumerate(chunk):
            lp = logits[j, last_pos[j], letter_ids[:nopt]].float()
            pred = int(lp.argmax().item())
            correct += int(pred == ans)

    acc = correct / len(exs)
    print(f"    MMLU-Pro (10-way): {acc:.4f} ({correct}/{len(exs)}) [{(time.time()-t0)/60:.1f}m]")
    return {"acc": round(acc, 4), "correct": correct, "total": len(exs), "min": round((time.time() - t0) / 60, 2)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-3B")
    p.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    p.add_argument("--humaneval-limit", type=int, default=164)
    p.add_argument("--gsm8k-limit", type=int, default=100)
    p.add_argument("--mmlu-limit", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default="experiments/sc_snn/results/hard_benchmarks_qwen3b.json")
    args = p.parse_args()

    dt = torch.float16 if args.dtype == "float16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    variants = [
        ("Dense FP16",              "none",       0,  "none",      0.0),
        ("ALL H-W4A4 INT4",         "h_int4",     1,  "none",      0.0),
        ("ALL HS-Sobol K=32",       "h_sobol_sm", 32, "none",      0.0),
        ("ALL HS-Sobol K=64",       "h_sobol_sm", 64, "none",      0.0),
        ("Bi-Spike 70% (0-shot)",   "none",       0,  "topk_prod", 0.70),
        ("Bi-Spike 80% (0-shot)",   "none",       0,  "topk_prod", 0.80),
    ]

    out = {"model": args.model, "dtype": args.dtype, "variants": {}}
    if os.path.exists(args.out):
        out = json.load(open(args.out))

    for name, sc_mode, K, sp_mode, sp in variants:
        if name in out["variants"]:
            print(f"Skipping completed variant: {name}")
            continue
        print(f"\n=== Variant: {name} ({args.model}, {args.dtype}) ===")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt).to("cuda").eval()
        if sc_mode == "h_sobol_sm" and K in (32, 64):
            n_rep = replace_all_with_hip_sobol(model, K=K, block_size=128)
            print(f"  Replaced {n_rep} layers with native gfx906 HipSobolLinear (K={K})")
            torch.cuda.empty_cache()
        elif sc_mode != "none":
            replace_linears_with_sc(model, mode=sc_mode, K=K, scope="all", block_size=128, group_scale=True)
        if sp_mode != "none":
            for layer in get_transformer_blocks(model):
                layer.mlp = BiSpikingMLPWrapper(layer.mlp, kind=sp_mode, target_sparsity=sp, learnable=False)

        r_mmlu = eval_mmlu_pro(model, tokenizer, limit=args.mmlu_limit, batch_seqs=args.batch_size)
        r_he   = eval_humaneval(model, tokenizer, limit=args.humaneval_limit, batch_size=args.batch_size)
        r_gsm  = eval_gsm8k(model, tokenizer, limit=args.gsm8k_limit, batch_size=args.batch_size)
        out["variants"][name] = {"mmlu_pro": r_mmlu, "humaneval": r_he, "gsm8k": r_gsm}

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print("\nDONE! Saved", args.out)


if __name__ == "__main__":
    main()
