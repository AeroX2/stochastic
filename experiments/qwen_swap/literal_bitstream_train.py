"""Tiny LM training with a LITERAL bipolar bitstream linear (CPU).

Checks whether real Bernoulli XNOR/count streams behave like the moment-matched
Gaussian surrogate used in training. Tiny char-level model so it runs on CPU
while the GPU is busy.

Usage:
  python -m experiments.qwen_swap.literal_bitstream_train --K 64 --steps 400
"""

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LiteralBitstreamLinear(nn.Module):
    """y = exact mean + (bitstream estimator - exact mean), with STE."""

    def __init__(self, in_f, out_f, K=64, scale_mode="max"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, std=0.02)
        self.K = K
        self.scale_mode = scale_mode

    def _scale(self, t):
        if self.scale_mode == "rms":
            return t.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        return t.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(self, x):
        W = self.weight
        xs = self._scale(x.detach())
        ws = self._scale(W.detach())
        xu = (x / xs).clamp(-1, 1)
        wu = (W / ws).clamp(-1, 1)
        mean = F.linear(x, W)
        if not self.training:
            return mean
        px = (1 + xu) / 2
        pw = (1 + wu) / 2
        # One literal bit per stream position: bx (K, B, T, in), bw (K, out, in).
        # XNOR over the in-feature axis, then average over K positions.
        bx = (torch.rand(self.K, *x.shape) < px).float()  # (K,B,T,in)
        bw = (torch.rand(self.K, *W.shape) < pw).float()  # (K,out,in)
        # bipolar XNOR: +1 if bits equal, -1 if different, contracted over 'in'.
        # (K,out,1,1,in) vs (K,1,B,T,in) -> (K,out,B,T,in)
        in_f = W.shape[1]
        xnor = (bw.view(self.K, W.shape[0], 1, 1, in_f)
                == bx.view(self.K, 1, *x.shape)).float() * 2 - 1
        # sum over in -> (K,out,B,T). xs: (B,T,1), ws: (out,1) -> scale (out,B,T).
        scale = ws.squeeze(-1).view(W.shape[0], 1, 1) * xs.squeeze(-1).view(1, *x.shape[:2])
        est = (xnor.sum(dim=-1) * scale.unsqueeze(0)).mean(dim=0)  # (out,B,T)
        est = est.permute(1, 2, 0)  # (B,T,out) to match F.linear output
        # straight-through: use the literal estimate in forward, gradient from mean
        return mean + (est - mean).detach()


class TinyLM(nn.Module):
    def __init__(self, vocab, d=64, K=64, scale_mode="max"):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.fc1 = LiteralBitstreamLinear(d, 4 * d, K=K, scale_mode=scale_mode)
        self.fc2 = LiteralBitstreamLinear(4 * d, d, K=K, scale_mode=scale_mode)
        self.head = nn.Linear(d, vocab)
        self.act = nn.ReLU()

    def forward(self, x, y):
        h = self.emb(x)
        h = h + self.fc2(self.act(self.fc1(h)))
        logits = self.head(h)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq", type=int, default=64)
    parser.add_argument("--vocab", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--scale-mode", choices=["max", "rms"], default="max")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    d = args.vocab
    model = TinyLM(d, K=args.K, scale_mode=args.scale_mode)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # Deterministic synthetic task: predict next token from a fixed rule.
    gen = torch.Generator().manual_seed(123)
    # Harder task: predict the running parity (sum mod d), which requires memory.
    X = torch.randint(0, d, (args.batch * 8, args.seq), generator=gen)
    Y = X.cumsum(dim=1) % d
    losses = []
    for step in range(args.steps):
        i = torch.randint(0, X.size(0), (args.batch,), generator=gen)
        loss = model(X[i], Y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % 50 == 0 or step == args.steps - 1:
            print(f"step {step:4d} loss {loss.item():.4f}")
    res = {"K": args.K, "scale_mode": args.scale_mode, "steps": args.steps,
           "final_loss": losses[-1], "mean_loss": sum(losses[-20:]) / 20}
    print("SUMMARY", res)
    if args.out:
        import json
        json.dump(res, open(args.out, "w"))


if __name__ == "__main__":
    main()
