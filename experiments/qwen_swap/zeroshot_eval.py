"""Zero-shot multiple-choice evaluation for the neuron-swap models.

Scores each choice by its length-normalised log-probability under the model and
reports accuracy. Build with the same --mode used for fine-tuning, then load the
saved state dict.

Usage:
  python -m experiments.qwen_swap.zeroshot_eval --mode=dense --tasks piqa
  python -m experiments.qwen_swap.zeroshot_eval --mode=spike --ckpt=...
"""

import argparse
import json
import os

import torch

from experiments.qwen_swap.layers import AdaptiveSpikeSiLU, swap_mlp


def _load_dataset(name, config=None):
    from datasets import load_dataset

    try:
        if config:
            return load_dataset(name, config, split="validation")
        return load_dataset(name, split="validation")
    except Exception as e:
        print(f"  could not load {name} {config}: {str(e)[:100]}")
        return None


def get_examples(task, limit):
    """Return list of (context, [choices], label_index) for a supported task."""
    if task == "piqa":
        ds = _load_dataset("lighteval/piqa")
        if ds is None:
            return []
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            ctx = f"Question: {ex['goal']}\nAnswer:"
            out.append((ctx, [f" {ex['sol1']}", f" {ex['sol2']}"], int(ex["label"])))
        return out
    if task == "arc_easy":
        ds = _load_dataset("allenai/ai2_arc", "ARC-Easy")
        if ds is None:
            return []
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            ans = labels.index(ex["answerKey"]) if ex["answerKey"] in labels else 0
            ctx = f"Question: {ex['question']}\nAnswer:"
            out.append((ctx, [f" {t}" for t in texts], ans))
        return out
    if task == "arc_challenge":
        ds = _load_dataset("allenai/ai2_arc", "ARC-Challenge")
        if ds is None:
            return []
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            ans = labels.index(ex["answerKey"]) if ex["answerKey"] in labels else 0
            out.append((f"Question: {ex['question']}\nAnswer:", [f" {t}" for t in texts], ans))
        return out
    if task == "hellaswag":
        ds = _load_dataset("Rowan/hellaswag")
        if ds is None:
            return []
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            ctx = ex.get("ctx") or f"{ex['ctx_a']} {ex['ctx_b']}"
            out.append((ctx.strip() + "\n", [f" {e}" for e in ex["endings"]], int(ex["label"])))
        return out
    if task == "winogrande":
        ds = _load_dataset("winogrande", "winogrande_xl")
        if ds is None:
            return []
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            ctx = ex["sentence"].replace("_", "")
            out.append((ctx, [f" {ex['option1']}", f" {ex['option2']}"], int(ex["answer"]) - 1))
        return out
    if task == "openbookqa":
        ds = _load_dataset("openbookqa", "main")
        if ds is None:
            return []
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            labels = ex["choices"]["label"]
            texts = ex["choices"]["text"]
            ans = labels.index(ex["answerKey"]) if ex["answerKey"] in labels else 0
            ctx = f"Question: {ex['question_stem']}\nAnswer:"
            out.append((ctx, [f" {t}" for t in texts], ans))
        return out
    raise ValueError(f"unknown task {task}")


@torch.no_grad()
def score_choice(model, tokenizer, device, context, choice):
    ctx_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(context + choice, add_special_tokens=False)["input_ids"]
    cont_ids = full_ids[len(ctx_ids):]
    if not cont_ids:
        return -1e9
    ids = torch.tensor([full_ids], device=device)
    logits = model(input_ids=ids).logits[0]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    total = 0.0
    for i, tok in enumerate(cont_ids):
        pos = len(ctx_ids) + i - 1
        total += logprobs[pos, tok].item()
    return total / len(cont_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="dense",
                        choices=["dense", "relu", "spike", "spike_fixed", "stochastic", "both"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--tasks", nargs="+", default=["piqa", "arc_easy", "hellaswag", "winogrande"])
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--bitstream-length", type=int, default=256)
    parser.add_argument("--outlier-fraction", type=float, default=0.5)
    parser.add_argument("--stochastic-stride", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    swap_mlp(
        model, args.mode,
        bitstream_length=args.bitstream_length,
        outlier_fraction=args.outlier_fraction,
        stochastic_stride=args.stochastic_stride,
    )
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(state)
        print(f"loaded checkpoint {args.ckpt}")
    model.to(args.device).eval()

    results = {}
    for task in args.tasks:
        examples = get_examples(task, args.limit)
        if not examples:
            print(f"{task}: skipped")
            continue
        correct = 0
        for ctx, choices, label in examples:
            scores = [score_choice(model, tokenizer, args.device, ctx, c) for c in choices]
            pred = max(range(len(scores)), key=lambda i: scores[i])
            correct += int(pred == label)
        acc = correct / len(examples)
        results[task] = acc
        print(f"{task}: acc={acc:.4f} (n={len(examples)})")

    if results:
        results["mean"] = sum(results.values()) / len(results)
        print(f"mean: {results['mean']:.4f}")
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
