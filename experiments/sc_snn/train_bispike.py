"""Fine-tuning script for Two-Sided Magnitude Bi-Spiking & Unified HS-Sobol-SC LLMs.

Compares:
  - dense control
  - one_sided spiking (old ReLU-equivalent baseline)
  - two_sided_prod (magnitude bi-spiking with learnable threshold STE)
  - topk_prod (exact per-token sparsity bi-spiking STE)
  - optional literal HS-Sobol-SC STE fine-tuning (K=16 or K=32) alone or combined
    with bi-spiking!

Matches the exact Qwen2.5-0.5B / SmolLM2-360M fine-tuning protocol in qwen_swap/
(fp32, AdamW lr=2e-5, 50-step warmup, cosine to 10%, 1024 steps x 4 x 512 = 2.1M tokens).
"""

import argparse
import json
import math
import os
import time

import torch
from transformers import AutoModelForCausalLM

from experiments.sc_snn.ops import (
    BiSpikingMLPWrapper,
    LiteralSCLinear,
    get_transformer_blocks,
    replace_linears_with_sc,
)


def load_split(data_dir, split):
    return torch.load(os.path.join(data_dir, f"{split}.pt"))


def make_batch(tokens, batch_size, seq_len, gen):
    starts = torch.randint(0, tokens.numel() - seq_len - 1, (batch_size,), generator=gen)
    idx = starts[:, None] + torch.arange(seq_len)[None, :]
    return tokens[idx.long()].long()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    p.add_argument("--data-dir", default=os.path.expanduser("~/.cache/qwen_swap"))
    p.add_argument("--spike-mode", default="none",
                   choices=["none", "one_sided", "two_sided_prod", "topk_prod"])
    p.add_argument("--target-sparsity", type=float, default=0.80)
    p.add_argument("--tau", type=float, default=0.15)
    p.add_argument("--freeze-tau", action="store_true")
    p.add_argument("--sc-mode", default="none",
                   choices=["none", "h_sobol_sm", "h_int4"])
    p.add_argument("--sc-K", type=int, default=16)
    p.add_argument("--sc-scope", default="mlp", choices=["mlp", "all", "mlp_gate_up"])
    p.add_argument("--down-no-rotate", action="store_true",
                   help="keep down_proj unrotated so Bi-Spiking sparsity zeros out bitstreams")
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=128)
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-ckpt", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    train_tokens = load_split(args.data_dir, "train")
    val_tokens = load_split(args.data_dir, "val")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if args.sc_mode != "none":
        n_sc = replace_linears_with_sc(
            model, mode=args.sc_mode, K=args.sc_K, scope=args.sc_scope,
            block_size=128, group_scale=True, trainable=True,
            down_rotate=not args.down_no_rotate,
        )
        print(f"Replaced {n_sc} linears with {args.sc_mode} (K={args.sc_K}, scope={args.sc_scope})")

    wrappers = []
    if args.spike_mode != "none":
        for layer in get_transformer_blocks(model):
            w = BiSpikingMLPWrapper(
                layer.mlp,
                kind=args.spike_mode,
                tau=args.tau,
                target_sparsity=args.target_sparsity,
                learnable=(not args.freeze_tau and args.spike_mode != "topk_prod"),
            )
            layer.mlp = w
            wrappers.append(w)
        print(f"Wrapped {len(wrappers)} MLPs with {args.spike_mode} (sp={args.target_sparsity}, tau={args.tau})")

    trainable = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)

    def set_lr(step):
        if step < args.warmup:
            frac = (step + 1) / max(1, args.warmup)
        else:
            t = (step - args.warmup) / max(1, args.steps - args.warmup)
            frac = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * t))
        for g in optimizer.param_groups:
            g["lr"] = args.lr * frac

    @torch.no_grad()
    def evaluate():
        model.eval()
        for w in wrappers:
            w.track_sparsity = True
            w.reset_sparsity()
        gen = torch.Generator(device="cpu").manual_seed(1234)
        total, count = 0.0, 0
        for _ in range(args.val_batches):
            x = make_batch(val_tokens, args.batch_size, args.seq_len, gen).to(device)
            loss = model(input_ids=x, labels=x).loss
            total += loss.item() * x.numel()
            count += x.numel()
        ppl = math.exp(total / count)
        sp = (sum(w._zeros for w in wrappers) / sum(w._total for w in wrappers)) if wrappers else None
        for w in wrappers:
            w.track_sparsity = False
        model.train()
        return total / count, ppl, sp

    # Step 0 zero-shot eval
    vloss0, ppl0, sp0 = evaluate()
    print(f"step    0/{args.steps} (zero-shot) val_ppl={ppl0:.3f} sparsity={sp0}")

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    model.train()
    t0 = time.time()
    tokens_seen = 0
    hist = [{"step": 0, "val_loss": vloss0, "val_ppl": ppl0, "sparsity": sp0}]

    for step in range(1, args.steps + 1):
        set_lr(step - 1)
        x = make_batch(train_tokens, args.batch_size, args.seq_len, gen).to(device)
        out = model(input_ids=x, labels=x)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tokens_seen += x.numel()

        if step % args.eval_every == 0 or step == args.steps:
            vl, ppl, sp = evaluate()
            el = time.time() - t0
            sp_s = f" sparsity={sp:.4f}" if sp is not None else ""
            print(f"step {step:4d}/{args.steps} train_loss={loss.item():.4f} val_ppl={ppl:.3f}{sp_s} elapsed={el/60:.1f}m")
            hist.append({"step": step, "val_loss": vl, "val_ppl": ppl, "sparsity": sp})

    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt), exist_ok=True)
        torch.save(model.state_dict(), args.save_ckpt)
        print(f"saved {args.save_ckpt}")

    summary = {
        "model": args.model,
        "spike_mode": args.spike_mode,
        "target_sparsity": args.target_sparsity,
        "tau": args.tau,
        "sc_mode": args.sc_mode,
        "sc_K": args.sc_K,
        "sc_scope": args.sc_scope,
        "down_no_rotate": args.down_no_rotate,
        "steps": args.steps,
        "seed": args.seed,
        "tokens_seen": tokens_seen,
        "zero_shot_ppl": ppl0,
        "zero_shot_sparsity": sp0,
        "final_val_ppl": hist[-1]["val_ppl"],
        "final_sparsity": hist[-1]["sparsity"],
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "history": hist,
    }
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"wrote {args.out}")
    print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "history"}))


if __name__ == "__main__":
    main()
