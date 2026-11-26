"""Inference-time cost of finite bitstreams.

Training used a deterministic mean; real SC inference averages noisy bitstream
estimators. For a trained checkpoint, evaluate held-out perplexity as a function
of the bitstream length K and the number of averaged samples N (N=0 is the
deterministic mean, i.e. textbook inference-time bitstream length).

Usage:
  python -m experiments.qwen_swap.inference_eval --mode=stochastic --ckpt=.../rmsK8.pt \
      --scale-mode=rms --ks 8 16 64 256 --samples 0 1 4 16 64
"""

import argparse
import json
import os

import torch

from experiments.qwen_swap.layers import StochasticLinear, swap_mlp
from experiments.qwen_swap.finetune import load_split
from experiments.qwen_swap.quantize_eval import evaluate

DEFAULT_DATA = os.path.expanduser("~/.cache/qwen_swap")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="stochastic",
                        choices=["dense", "relu", "spike", "stochastic", "both"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--scale-mode", choices=["max", "rms"], default="max")
    parser.add_argument("--scale-multiplier", type=float, default=1.0)
    parser.add_argument("--outlier-fraction", type=float, default=0.5)
    parser.add_argument("--ks", type=int, nargs="+", default=[8, 16, 64, 256])
    parser.add_argument("--samples", type=int, nargs="+", default=[0, 1, 4, 16, 64])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    tokens = load_split(args.data_dir, "val")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    swap_mlp(model, args.mode, scale_mode=args.scale_mode,
             scale_multiplier=args.scale_multiplier,
             outlier_fraction=args.outlier_fraction)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        print(f"loaded {args.ckpt}")
    model.to("cuda").eval()
    modules = [m for m in model.modules() if isinstance(m, StochasticLinear)]

    results = {}
    for k in args.ks:
        for m in modules:
            m.bitstream_length = k
        for n in args.samples:
            for m in modules:
                m.eval_samples = n
            _, ppl = evaluate(model, tokens, args.batch_size, args.seq_len, args.val_batches, "cuda")
            results[f"K{k}_N{n}"] = ppl
            print(f"K={k:4d} samples={n:3d} ppl={ppl:.3f}")
    if args.out:
        json.dump(results, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
