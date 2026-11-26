"""Validate the moment-matched estimator against literal bipolar bitstreams.

Compares, for random inputs/weights, the exact dot product, the analytic
variance used by StochasticLinear.moments, and the empirical mean/variance of a
literal Bernoulli bipolar bitstream product (XNOR + count).
"""

import argparse
import math

import torch

from experiments.qwen_swap.layers import StochasticLinear


def literal_bitstream(x, w, x_scale, w_scale, K, trials, generator):
    """Return (mean, var) of the literal bipolar estimator over `trials`."""
    n = x.numel()
    xu = (x / x_scale).clamp(-1, 1)
    wu = (w / w_scale).clamp(-1, 1)
    px = (1 + xu) / 2
    pw = (1 + wu) / 2
    est = []
    for _ in range(trials):
        bx = (torch.rand((K, n), generator=generator) < px).float()
        bw = (torch.rand((K, n), generator=generator) < pw).float()
        xn = (bx == bw).float()  # XNOR
        per_bit = (2 * xn - 1)  # bipolar product per input per bit
        s = (x_scale * w_scale) * per_bit.mean(dim=0).sum()
        est.append(s)
    e = torch.stack(est)
    return e.mean(), e.var(unbiased=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--K", type=int, default=32)
    parser.add_argument("--trials", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    g = torch.Generator().manual_seed(args.seed)
    x = torch.randn(args.n, generator=g)
    w = torch.randn(args.n, generator=g) * 0.1

    sl = StochasticLinear(args.n, 1, bias=False, bitstream_length=args.K, outlier_fraction=0.0)
    # moments() expects a batch; use x as a single row of a (1, n) input and a
    # weight matrix of shape (1, n) so the analytic per-output variance matches.
    sl.weight.data = w.reshape(1, -1).clone()
    mean, var = sl.moments(x.reshape(1, -1))
    exact = float((x * w).sum())
    x_scale = sl._scale(x.reshape(1, -1)).squeeze()
    w_scale = sl._scale(w.reshape(1, -1)).squeeze()

    bmean, bvar = literal_bitstream(x, w, x_scale, w_scale, args.K, args.trials, g)
    print(f"n={args.n} K={args.K} trials={args.trials}")
    print(f"exact dot              = {exact:.5f}")
    print(f"analytic mean          = {float(mean):.5f}")
    print(f"bitstream empirical mean= {float(bmean):.5f}  (bias {float(bmean)-exact:+.5f})")
    print(f"analytic variance      = {float(var):.6f}")
    print(f"bitstream empirical var = {float(bvar):.6f}  (ratio {float(bvar)/float(var):.3f})")


if __name__ == "__main__":
    main()
