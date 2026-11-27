"""Zero-shot downstream multiple-choice evaluation (PIQA, ARC-Easy, ARC-Challenge, HellaSwag)
for HS-Sobol-SC, W4A4, Bi-Spiking, and Unified Stochastic-Spiking LLMs.
"""

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.sc_snn.ops import (
    BiSpikingMLPWrapper,
    get_transformer_blocks,
    replace_linears_with_sc,
)


def _load_dataset(name, config=None):
    from datasets import load_dataset
    try:
        return load_dataset(name, config, split="validation") if config else load_dataset(name, split="validation")
    except Exception as e:
        print(f"  could not load {name} {config}: {str(e)[:100]}")
        return None


def get_examples(task, limit):
    """Return list of (context, [choices], label_index) for a supported task."""
    if task == "piqa":
        ds = _load_dataset("lighteval/piqa")
        if ds is None:
            return []
        return [(f"Question: {ex['goal']}\nAnswer:", [f" {ex['sol1']}", f" {ex['sol2']}"], int(ex["label"]))
                for ex in ds.select(range(min(limit, len(ds))))]
    if task in ("arc_easy", "arc_challenge"):
        cfg = "ARC-Easy" if task == "arc_easy" else "ARC-Challenge"
        ds = _load_dataset("allenai/ai2_arc", cfg)
        if ds is None:
            return []
        out = []
        for ex in ds.select(range(min(limit, len(ds)))):
            labels, texts = ex["choices"]["label"], ex["choices"]["text"]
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
    raise ValueError(f"unknown task {task}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--spike-mode", default="none", choices=["none", "one_sided", "two_sided_prod", "topk_prod"])
    p.add_argument("--target-sparsity", type=float, default=0.80)
    p.add_argument("--tau", type=float, default=0.15)
    p.add_argument("--sc-mode", default="none", choices=["none", "h_sobol_sm", "h_int4", "h_int6"])
    p.add_argument("--sc-K", type=int, default=32)
    p.add_argument("--sc-scope", default="all", choices=["mlp", "all", "mlp_gate_up"])
    p.add_argument("--down-no-rotate", action="store_true")
    p.add_argument("--tasks", nargs="+", default=["piqa", "arc_easy", "arc_challenge", "hellaswag"])
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--batch-seqs", type=int, default=32,
                   help="max sequences per batched forward pass (huge speedup for literal SC)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)

    # If loading a fine-tuned bi-spiking checkpoint, wrap first if ckpt has wrapped keys
    if args.spike_mode != "none" and args.ckpt is not None:
        for layer in get_transformer_blocks(model):
            layer.mlp = BiSpikingMLPWrapper(
                layer.mlp, kind=args.spike_mode, tau=args.tau,
                target_sparsity=args.target_sparsity, learnable=False,
            )
        state = torch.load(args.ckpt, map_location="cpu")
        model.load_state_dict(state)
        print(f"Loaded fine-tuned checkpoint: {args.ckpt}")
        if args.sc_mode != "none":
            # Apply SC inside the wrapped MLPs + attn!
            for i, layer in enumerate(get_transformer_blocks(model)):
                # unwrap temporarily to replace linears, then keep wrapper
                w = layer.mlp
                layer.mlp = w.mlp
            replace_linears_with_sc(
                model, mode=args.sc_mode, K=args.sc_K, scope=args.sc_scope,
                block_size=128, group_scale=True, trainable=False,
                down_rotate=not args.down_no_rotate,
            )
            # Note: need to re-wrap cleanly!
    else:
        if args.ckpt is not None:
            state = torch.load(args.ckpt, map_location="cpu")
            model.load_state_dict(state)
            print(f"Loaded checkpoint: {args.ckpt}")
        if args.sc_mode != "none":
            replace_linears_with_sc(
                model, mode=args.sc_mode, K=args.sc_K, scope=args.sc_scope,
                block_size=128, group_scale=True, trainable=False,
                down_rotate=not args.down_no_rotate,
            )
        if args.spike_mode != "none":
            for layer in get_transformer_blocks(model):
                layer.mlp = BiSpikingMLPWrapper(
                    layer.mlp, kind=args.spike_mode, tau=args.tau,
                    target_sparsity=args.target_sparsity, learnable=False,
                )

    # Fix re-wrapping if both ckpt and sc_mode were given above
    if args.spike_mode != "none" and args.ckpt is not None and args.sc_mode != "none":
        # Reload cleanly via state dict onto unwrapped -> SC -> wrap
        del model
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
        wrappers = []
        for layer in get_transformer_blocks(model):
            w = BiSpikingMLPWrapper(
                layer.mlp, kind=args.spike_mode, tau=args.tau,
                target_sparsity=args.target_sparsity, learnable=False,
            )
            layer.mlp = w
            wrappers.append(w)
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        # Temporarily expose inner mlp, apply SC, re-attach wrapper
        for layer, w in zip(get_transformer_blocks(model), wrappers):
            layer.mlp = w.mlp
        replace_linears_with_sc(
            model, mode=args.sc_mode, K=args.sc_K, scope=args.sc_scope,
            block_size=128, group_scale=True, trainable=False,
            down_rotate=not args.down_no_rotate,
        )
        for layer, w in zip(get_transformer_blocks(model), wrappers):
            w.mlp = layer.mlp
            layer.mlp = w

    model.eval()
    t0 = time.time()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @torch.no_grad()
    def eval_task_batched(examples):
        # Flatten all (example_idx, choice_idx, full_ids, start, end) and process in batches
        items = []
        for ex_i, (ctx, choices, _label) in enumerate(examples):
            ctx_ids = tokenizer(ctx, add_special_tokens=False)["input_ids"]
            for ch_i, c in enumerate(choices):
                full_ids = tokenizer(ctx + c, add_special_tokens=False)["input_ids"]
                items.append((ex_i, ch_i, full_ids, len(ctx_ids), len(full_ids)))
        # Sort by sequence length to minimize padding waste!
        items.sort(key=lambda it: len(it[2]))
        scores_by_ex = [[0.0] * len(examples[i][1]) for i in range(len(examples))]

        bs = args.batch_seqs
        for offset in range(0, len(items), bs):
            chunk = items[offset:offset + bs]
            max_len = max(len(it[2]) for it in chunk)
            batch_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for idx, (_ex_i, _ch_i, ids, _s, _e) in enumerate(chunk):
                batch_ids[idx, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                attn_mask[idx, :len(ids)] = 1
            logits = model(input_ids=batch_ids, attention_mask=attn_mask).logits
            logprobs = torch.log_softmax(logits.float(), dim=-1)
            for idx, (ex_i, ch_i, _ids, start, end) in enumerate(chunk):
                if end <= start:
                    scores_by_ex[ex_i][ch_i] = -1e9
                    continue
                toks = batch_ids[idx, start:end]
                lp = logprobs[idx, start - 1:end - 1].gather(-1, toks.unsqueeze(-1)).squeeze(-1)
                scores_by_ex[ex_i][ch_i] = float(lp.mean().item())

        correct = 0
        for ex_i, (_ctx, _choices, label) in enumerate(examples):
            sc = scores_by_ex[ex_i]
            pred = max(range(len(sc)), key=lambda i: sc[i])
            correct += int(pred == label)
        return correct / len(examples)

    results = {}
    for task in args.tasks:
        examples = get_examples(task, args.limit)
        if not examples:
            print(f"  {task}: skipped")
            continue
        acc = eval_task_batched(examples)
        results[task] = round(acc, 4)
        print(f"  {task:15s}: {acc:.4f} (n={len(examples)})")

    if results:
        results["mean"] = round(sum(results.values()) / len(results), 4)
        print(f"  {'mean':15s}: {results['mean']:.4f}  [{(time.time()-t0)/60:.1f}m]")

    payload = {
        "model": args.model, "ckpt": args.ckpt,
        "spike_mode": args.spike_mode, "target_sparsity": args.target_sparsity,
        "sc_mode": args.sc_mode, "sc_K": args.sc_K, "sc_scope": args.sc_scope,
        "down_no_rotate": args.down_no_rotate, "limit": args.limit,
        "results": results,
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
