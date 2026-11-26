"""Fine-tune a masked-diffusion LM (MDLM-OWT) with spiking/stochastic MLP swaps.

Tests whether the diffusion setting (noise-trained denoiser + a built-in
high->low noise schedule) tolerates spiking/stochastic neuron swaps better than
autoregressive fine-tuning did.

Absorbing (masked) diffusion objective: sample t~U(0,1) per example, mask each
token with probability t, predict the originals at masked positions with the
1/t NELBO weight.

Usage:
  python -m experiments.qwen_swap.mdlm_diffusion --mode=dense --steps=1500
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

STUBS = "/tmp/opencode/stubs"
MDLM_DIR = "/tmp/opencode/mdlm"
DEFAULT_DATA = os.path.expanduser("~/.cache/gpt2_swap")


class _NullAutocast:
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False

    def __call__(self, *a, **k):
        return self


def load_mdlm():
    sys.path.insert(0, STUBS)
    sys.path.insert(0, os.path.dirname(MDLM_DIR))
    torch.cuda.amp.autocast = _NullAutocast()  # gfx906 has no fast bf16
    import mdlm as M
    from safetensors.torch import load_file

    cfg = M.MDLMConfig(**json.load(open(os.path.join(MDLM_DIR, "config.json"))))
    model = M.MDLM(cfg)
    model.load_state_dict(load_file(os.path.join(MDLM_DIR, "model.safetensors")), strict=False)
    return model, cfg


def swap_mdlm(model, mode, bitstream_length=64, outlier_fraction=0.5,
              scale_mode="max", scale_multiplier=1.0, initial_threshold=0.0):
    from experiments.qwen_swap.layers import AdaptiveSpikeSiLU, StochasticLinear

    n = 0
    for blk in model.backbone.blocks:
        mlp = blk.mlp
        if mode in ("spike", "both"):
            dev = mlp[0].weight.device
            mlp[1] = AdaptiveSpikeSiLU(initial_threshold=initial_threshold).to(dev, mlp[0].weight.dtype)
        if mode in ("stochastic", "both"):
            for i in (0, 2):
                old = mlp[i]
                new = StochasticLinear(
                    old.in_features, old.out_features, bias=old.bias is not None,
                    bitstream_length=bitstream_length, outlier_fraction=outlier_fraction,
                    scale_mode=scale_mode, scale_multiplier=scale_multiplier,
                ).to(old.weight.device, old.weight.dtype)
                new.weight.data.copy_(old.weight.data)
                if old.bias is not None:
                    new.bias.data.copy_(old.bias.data)
                mlp[i] = new
        n += 1
    return n


def make_batch(tokens, batch, seq, gen):
    starts = torch.randint(0, tokens.numel() - seq - 1, (batch,), generator=gen)
    idx = starts[:, None] + torch.arange(seq)[None, :]
    return tokens[idx.long()].long()


def diffusion_loss(model, x, mask_id, t_min=0.02):
    B, T = x.shape
    t = torch.rand(B, device=x.device).clamp_min(t_min)
    mask = torch.rand(B, T, device=x.device) < t[:, None]
    masked = torch.where(mask, torch.full_like(x, mask_id), x)
    logits = model(input_ids=masked, timesteps=torch.zeros(B, device=x.device))
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1),
                         reduction="none").view(B, T)
    loss = (ce * mask * (1.0 / t)[:, None]).sum() / mask.sum().clamp_min(1)
    return loss


@torch.no_grad()
def evaluate(model, tokens, mask_id, batch, seq, val_batches, device):
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    nelbo, accs = [], []
    for _ in range(val_batches):
        x = make_batch(tokens, batch, seq, gen).to(device)
        # NELBO averaged over a t grid
        B, T = x.shape
        ts = [0.25, 0.5, 0.75]
        parts = []
        for tt in ts:
            t = torch.full((B,), tt, device=device)
            mask = torch.rand(B, T, device=device) < tt
            masked = torch.where(mask, torch.full_like(x, mask_id), x)
            logits = model(input_ids=masked, timesteps=torch.zeros(B, device=device))
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1),
                                 reduction="none").view(B, T)
            parts.append(((ce * mask).sum() / mask.sum().clamp_min(1)).item())
        nelbo.append(sum(parts) / len(parts))
        # masked accuracy at t=0.5
        mask = torch.rand(B, T, device=device) < 0.5
        masked = torch.where(mask, torch.full_like(x, mask_id), x)
        logits = model(input_ids=masked, timesteps=torch.zeros(B, device=device))
        pred = logits.argmax(-1)
        acc = ((pred == x) & mask).sum().item() / mask.sum().clamp_min(1).item()
        accs.append(acc)
    model.train()
    return sum(nelbo) / len(nelbo), sum(accs) / len(accs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="dense", choices=["dense", "spike", "stochastic", "both"])
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale-mode", choices=["max", "rms"], default="max")
    parser.add_argument("--bitstream-length", type=int, default=64)
    parser.add_argument("--outlier-fraction", type=float, default=0.5)
    parser.add_argument("--noise-anneal-steps", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    train_tokens = torch.load(os.path.join(args.data_dir, "train.pt"))
    val_tokens = torch.load(os.path.join(args.data_dir, "val.pt"))
    model, cfg = load_mdlm()
    mask_id = cfg.vocab_size - 1
    n_swapped = swap_mdlm(model, args.mode, bitstream_length=args.bitstream_length,
                          outlier_fraction=args.outlier_fraction, scale_mode=args.scale_mode)
    model.to(device)
    print(f"mode={args.mode} swapped={n_swapped} mask_id={mask_id} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    from experiments.qwen_swap.layers import StochasticLinear
    stoch = [m for m in model.modules() if isinstance(m, StochasticLinear)]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95))
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    model.train()
    t0 = time.time()
    hist = []
    for step in range(args.steps):
        if args.noise_anneal_steps > 0:
            frac = max(0.0, 1.0 - step / args.noise_anneal_steps)
            for m in stoch:
                m.set_variance_scale(frac)
        x = make_batch(train_tokens, args.batch_size, args.seq_len, gen).to(device)
        loss = diffusion_loss(model, x, mask_id)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = args.lr * (min(1.0, (step + 1) / args.warmup) if step < args.warmup
                                 else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup))))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.eval_every == 0 or step == args.steps - 1:
            nelbo, acc = evaluate(model, val_tokens, mask_id, args.batch_size,
                                  args.seq_len, args.val_batches, device)
            print(f"step {step:5d} train_nelbo={loss.item():.4f} val_nelbo={nelbo:.4f} "
                  f"mask_acc={acc:.4f} tok/s={step*args.batch_size*args.seq_len/(time.time()-t0):.0f}")
            hist.append({"step": step, "val_nelbo": nelbo, "mask_acc": acc})
    nelbo, acc = evaluate(model, val_tokens, mask_id, args.batch_size, args.seq_len,
                          args.val_batches, device)
    res = {"mode": args.mode, "scale_mode": args.scale_mode, "K": args.bitstream_length,
           "steps": args.steps, "val_nelbo": nelbo, "mask_acc": acc, "history": hist}
    print("SUMMARY " + json.dumps(res))
    if args.out:
        json.dump(res, open(args.out, "w"))


if __name__ == "__main__":
    main()
