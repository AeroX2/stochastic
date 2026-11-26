"""Full fine-tune Qwen2.5-0.5B with MLP neurons replaced by spiking/stochastic parts.

Usage (from repo root, env active):
  python -m experiments.qwen_swap.data
  python -m experiments.qwen_swap.finetune --mode=dense
  python -m experiments.qwen_swap.finetune --mode=spike
  python -m experiments.qwen_swap.finetune --mode=stochastic
  python -m experiments.qwen_swap.finetune --mode=both
"""

import argparse
import json
import math
import os
import time

import torch

from experiments.qwen_swap.layers import (
    AdaptiveSpikeSiLU, StochasticLinear, StochasticConv1D, swap_mlp, apply_lora,
)

DEFAULT_DATA = os.path.expanduser("~/.cache/qwen_swap")


def load_split(data_dir, split):
    path = os.path.join(data_dir, f"{split}.pt")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}; run: python -m experiments.qwen_swap.data")
    return torch.load(path)


def make_batch(tokens, batch_size, seq_len, generator):
    n = tokens.numel()
    starts = torch.randint(0, n - seq_len - 1, (batch_size,), generator=generator)
    idx = starts[:, None] + torch.arange(seq_len)[None, :]
    return tokens[idx.long()].long()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        default="dense",
        choices=["dense", "relu", "spike", "spike_fixed", "stochastic", "both"],
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--min-lr-frac", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=64)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-token-limit", type=int, default=0,
                        help="if >0, restrict training data to the first N tokens (overfitting regime)")
    parser.add_argument("--bitstream-length", type=int, default=64)
    parser.add_argument("--outlier-fraction", type=float, default=0.2)
    parser.add_argument("--scale-mode", choices=["max", "rms"], default="max",
                        help="encoding scale for the stochastic variance (rms = bounded, quantisation-like)")
    parser.add_argument("--noise-model", choices=["gaussian", "uniform"], default="gaussian",
                        help="shape of the injected noise (uniform = variance-matched, quantisation-like)")
    parser.add_argument("--antithetic-noise", action="store_true",
                        help="use antithetic pairs (+z, -z) for the injected noise (halves variance)")
    parser.add_argument("--scale-multiplier", type=float, default=1.0,
                        help="multiplier on the encoding scale (larger = less clipping, more noise)")
    parser.add_argument(
        "--stochastic-stride",
        type=int,
        default=1,
        help="apply stochastic linears to every Nth MLP (1 = all layers)",
    )
    parser.add_argument("--log-norms", action="store_true", help="log parameter norm at eval steps")
    parser.add_argument(
        "--detach-variance",
        action="store_true",
        help="stop gradient through the injected noise variance (noise treated as constant)",
    )
    parser.add_argument("--progressive-convert", action="store_true",
                        help="convert stochastic layers one at a time (Bit-by-Bit style), keeping converted layers noisy")
    parser.add_argument("--stochastic-targets", nargs="+", default=["gate_proj", "up_proj"],
                        help="which linear projections to make stochastic (MLP: gate/up/down; attn: q/k/v/o)")
    parser.add_argument("--stochastic-first-n", type=int, default=None,
                        help="if set, make only the first N MLPs stochastic")
    parser.add_argument("--stochastic-last-n", type=int, default=None,
                        help="if set, make only the last N MLPs stochastic")
    parser.add_argument("--lora-r", type=int, default=0, help="if >0, wrap projections with LoRA rank r")
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--save-dir", default=None, help="optional dir to save the final state dict")
    parser.add_argument("--tag", default=None, help="name for the saved checkpoint")
    parser.add_argument("--initial-threshold", type=float, default=0.0)
    parser.add_argument(
        "--noise-clip-sigma",
        type=float,
        default=0.0,
        help="if >0, clamp injected noise to +/- this many std (bounded, bitstream-like)",
    )
    parser.add_argument(
        "--noise-anneal-steps",
        type=int,
        default=0,
        help="if >0, linearly anneal injected stochastic variance to 0 over this many steps",
    )
    parser.add_argument(
        "--variance-schedule",
        choices=["linear", "cosine", "step", "ramp"],
        default="linear",
        help="shape of the injected-variance anneal",
    )
    parser.add_argument("--no-fixed-learnable", action="store_true", help="freeze spike thresholds")
    parser.add_argument("--per-channel-threshold", action="store_true",
                        help="use a per-channel spike threshold vector (ProSparse-style)")
    parser.add_argument("--sparsity-lambda", type=float, default=0.0,
                        help="L1 penalty on spiking activations (encourages sparsity)")
    parser.add_argument("--sparsity-warmup", type=int, default=0,
                        help="linearly ramp the sparsity penalty over this many steps")
    parser.add_argument("--threshold-start", type=float, default=None,
                        help="if set, add a scheduled offset to the spike threshold")
    parser.add_argument("--threshold-end", type=float, default=None)
    parser.add_argument("--threshold-anneal-steps", type=int, default=512)
    parser.add_argument("--threshold-schedule", choices=["linear", "cosine"], default="linear")
    parser.add_argument(
        "--threshold-sweep",
        type=float,
        nargs="*",
        default=None,
        help="post-hoc spike threshold scales to sweep (evaluates sparsity and PPL)",
    )
    parser.add_argument("--no-checkpointing", action="store_true")
    parser.add_argument("--out", default=None, help="optional json output path")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    train_tokens = load_split(args.data_dir, "train")
    if args.train_token_limit > 0:
        train_tokens = train_tokens[: args.train_token_limit]
    val_tokens = load_split(args.data_dir, "val")
    print(f"mode={args.mode} train_tokens={train_tokens.numel():,} val_tokens={val_tokens.numel():,}")

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.to(device)
    model.config.use_cache = False
    if not args.no_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    if args.lora_r > 0:
        for p in model.parameters():
            p.requires_grad_(False)
    n_swapped = swap_mlp(
        model,
        args.mode,
        bitstream_length=args.bitstream_length,
        outlier_fraction=args.outlier_fraction,
        initial_threshold=args.initial_threshold,
        learnable_threshold=not args.no_fixed_learnable,
        stochastic_stride=args.stochastic_stride,
        scale_mode=args.scale_mode,
        scale_multiplier=args.scale_multiplier,
        per_channel_threshold=args.per_channel_threshold,
        stochastic_first_n=args.stochastic_first_n,
        stochastic_last_n=args.stochastic_last_n,
        stochastic_targets=tuple(args.stochastic_targets),
    )

    if args.lora_r > 0:
        n_lora = apply_lora(model, args.lora_r, args.lora_alpha)
        print(f"LoRA: wrapped {n_lora} projections (r={args.lora_r}, alpha={args.lora_alpha})")
    print(f"swapped MLPs: {n_swapped} (mode={args.mode})")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_params/1e6:.1f}M")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "muon":
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "nanochat"))
        from nanochat.optim import MuonAdamW
        matrix_params = [p for p in trainable if p.ndim >= 2]
        other_params = [p for p in trainable if p.ndim < 2]
        groups = [dict(kind="adamw", params=other_params or [torch.zeros(1, requires_grad=True)],
                       lr=args.lr, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)]
        # Muon stacks params of equal shape, so split by shape (nanochat-style).
        for shape in sorted({tuple(p.shape) for p in matrix_params}):
            group_params = [p for p in matrix_params if tuple(p.shape) == shape]
            groups.append(dict(kind="muon", params=group_params, lr=args.lr * 5.0,
                               momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=args.weight_decay))
        optimizer = MuonAdamW(groups)
        print(f"optimizer: MuonAdamW ({len(matrix_params)} matrix, {len(other_params)} other)")
    else:
        optimizer = torch.optim.AdamW(
            trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
        )

    def set_lr(step):
        if step < args.warmup:
            frac = (step + 1) / args.warmup
        else:
            t = (step - args.warmup) / max(1, args.steps - args.warmup)
            frac = args.min_lr_frac + (1 - args.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * t))
        for g in optimizer.param_groups:
            g["lr"] = args.lr * frac
        return args.lr * frac

    spike_modules = [m for m in model.modules() if isinstance(m, AdaptiveSpikeSiLU)]
    stochastic_modules = [m for m in model.modules()
                          if isinstance(m, (StochasticLinear, StochasticConv1D))]
    # Progressive conversion: hold the noise at zero, then switch on one layer
    # group at a time during training.
    if args.progressive_convert and stochastic_modules:
        for m in stochastic_modules:
            m.set_variance_scale(0.0)
        print(f"progressive conversion: {len(stochastic_modules)} stochastic modules, staged")
    if args.noise_model != "gaussian":
        for m in stochastic_modules:
            m.noise_model = args.noise_model
        print(f"noise model: {args.noise_model}")
    if args.antithetic_noise:
        for m in stochastic_modules:
            m.antithetic = True
        print("antithetic noise: enabled")
    if args.noise_clip_sigma > 0:
        for m in stochastic_modules:
            m.noise_clip_sigma = args.noise_clip_sigma
        print(f"bounded noise: clipping to +/-{args.noise_clip_sigma} std")
    if args.detach_variance:
        for m in stochastic_modules:
            m.detach_variance = True
        print("detaching gradient through the noise variance")
    if args.sparsity_lambda > 0:
        for m in spike_modules:
            m.track_l1 = True
        print(f"sparsity L1 penalty: lambda={args.sparsity_lambda} warmup={args.sparsity_warmup}")

    @torch.no_grad()
    def evaluate():
        model.eval()
        for m in spike_modules:
            m.track_sparsity = True
            m.reset_sparsity()
        gen = torch.Generator(device="cpu").manual_seed(1234)
        total, count = 0.0, 0
        for _ in range(args.val_batches):
            x = make_batch(val_tokens, args.batch_size, args.seq_len, gen).to(device)
            loss = model(input_ids=x, labels=x).loss
            total += loss.item() * x.numel()
            count += x.numel()
        ppl = math.exp(total / count)
        spars = [m.sparsity for m in spike_modules]
        for m in spike_modules:
            m.track_sparsity = False
        model.train()
        return total / count, ppl, (sum(spars) / len(spars) if spars else None)

    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    model.train()
    t_start = time.time()
    tokens_seen = 0
    hist = []
    for step in range(args.steps):
        lr = set_lr(step)
        if args.noise_anneal_steps > 0:
            p = min(1.0, step / args.noise_anneal_steps)
            if args.variance_schedule == "linear":
                frac = max(0.0, 1.0 - p)
            elif args.variance_schedule == "cosine":
                frac = 0.5 * (1.0 + math.cos(math.pi * p))
            elif args.variance_schedule == "ramp":
                frac = p  # start clean, gently ramp noise up to full
            else:  # step: keep full noise, then switch it off at the boundary
                frac = 0.0 if step >= args.noise_anneal_steps else 1.0
            for m in stochastic_modules:
                m.set_variance_scale(frac)
        if args.progressive_convert and stochastic_modules:
            # Reveal one stochastic module at a time over the first 75% of training.
            n = len(stochastic_modules)
            revealed = int(1 + (n - 1) * min(1.0, step / max(1, 0.75 * args.steps)))
            for i, m in enumerate(stochastic_modules):
                m.set_variance_scale(1.0 if i < revealed else 0.0)
        if args.threshold_start is not None and args.threshold_end is not None and spike_modules:
            p = min(1.0, step / max(1, args.threshold_anneal_steps))
            if args.threshold_schedule == "cosine":
                p = 0.5 * (1.0 - math.cos(math.pi * p))
            off = args.threshold_start + (args.threshold_end - args.threshold_start) * p
            for m in spike_modules:
                m.threshold_offset = off
        x = make_batch(train_tokens, args.batch_size, args.seq_len, gen).to(device)
        out = model(input_ids=x, labels=x)
        loss = out.loss
        if args.sparsity_lambda > 0 and spike_modules:
            terms = [m._l1_tensor for m in spike_modules if m._l1_tensor is not None]
            if terms:
                lam = args.sparsity_lambda
                if args.sparsity_warmup > 0:
                    lam *= min(1.0, step / args.sparsity_warmup)
                loss = loss + lam * torch.stack(terms).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tokens_seen += x.numel()
        if step % args.eval_every == 0 or step == args.steps - 1:
            val_loss, ppl, sparsity = evaluate()
            el = time.time() - t_start
            sp = f" sparsity={sparsity:.3f}" if sparsity is not None else ""
            norm = ""
            if args.log_norms:
                with torch.no_grad():
                    pnorm = sum(float(p.detach().float().pow(2).sum()) for p in model.parameters()) ** 0.5
                    pmax = max(float(p.detach().abs().max()) for p in model.parameters())
                norm = f" pnorm={pnorm:.2f} pmax={pmax:.2f}"
            print(
                f"step {step:4d}/{args.steps} train_loss={out.loss.item():.4f} "
                f"val_loss={val_loss:.4f} val_ppl={ppl:.2f}{sp}{norm} tokens={tokens_seen:,} "
                f"tok/s={tokens_seen/el:,.0f} elapsed={el/60:.1f}m"
            )
            hist.append({"step": step, "val_loss": val_loss, "val_ppl": ppl, "sparsity": sparsity})

    val_loss, ppl, sparsity = evaluate()
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        tag = args.tag or f"{args.mode}_seed{args.seed}"
        path = os.path.join(args.save_dir, f"{tag}.pt")
        torch.save(model.state_dict(), path)
        print(f"saved {path}")
    learned_thresholds = [
        round(float(m.threshold_param.detach().float().mean()), 5) for m in spike_modules
    ]
    sweep = []
    if args.threshold_sweep is not None and spike_modules:
        originals = [float(m.threshold_param.detach()) for m in spike_modules]
        for s in args.threshold_sweep:
            with torch.no_grad():
                for m in spike_modules:
                    m.threshold_param.fill_(float(s))
                    m.threshold_scale = 1.0
            _, sp_ppl, sp_sparsity = evaluate()
            sweep.append({"threshold": float(s), "val_ppl": sp_ppl, "sparsity": sp_sparsity})
            print(f"threshold_sweep threshold={s} val_ppl={sp_ppl:.3f} sparsity={sp_sparsity:.4f}")
        with torch.no_grad():
            for m, t in zip(spike_modules, originals):
                m.threshold_param.fill_(t)

    summary = {
        "mode": args.mode,
        "seed": args.seed,
        "steps": args.steps,
        "tokens_seen": tokens_seen,
        "lr": args.lr,
        "noise_anneal_steps": args.noise_anneal_steps,
        "variance_schedule": args.variance_schedule,
        "initial_threshold": args.initial_threshold,
        "per_channel_threshold": args.per_channel_threshold,
        "sparsity_lambda": args.sparsity_lambda,
        "sparsity_warmup": args.sparsity_warmup,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "bitstream_length": args.bitstream_length,
        "outlier_fraction": args.outlier_fraction,
        "scale_mode": args.scale_mode,
        "scale_multiplier": args.scale_multiplier,
        "stochastic_stride": args.stochastic_stride,
        "final_val_loss": val_loss,
        "final_val_ppl": ppl,
        "final_sparsity": sparsity,
        "learned_thresholds": learned_thresholds,
        "threshold_sweep": sweep,
        "history": hist,
    }
    print("SUMMARY " + json.dumps(summary))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
