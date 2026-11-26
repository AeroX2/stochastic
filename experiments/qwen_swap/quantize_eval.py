"""Post-hoc weight-quantization robustness of the fine-tuned checkpoints.

Loads a saved state dict for a given mode, optionally quantizes every linear
weight (symmetric, per-output-channel or per-tensor) to N bits, and reports
held-out perplexity. Tests whether training with (annealed) stochastic-neuron
noise produces weights that survive quantization better than dense training.

Usage:
  python -m experiments.qwen_swap.quantize_eval --mode=dense --ckpt=.../dense.pt --bits 8 4
"""

import argparse
import math
import os

import torch

from experiments.qwen_swap.layers import swap_mlp
from experiments.qwen_swap.finetune import load_split, make_batch

DEFAULT_DATA = os.path.expanduser("~/.cache/qwen_swap")


def quantize_(model, bits, granularity):
    """In-place symmetric weight quantization of all >=2D parameters."""
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim < 2:
                continue
            if granularity == "per_channel":
                scale = p.abs().amax(dim=-1, keepdim=True) / qmax
            else:
                scale = p.abs().max() / qmax
            scale = scale.clamp_min(1e-12)
            p.copy_(torch.round(p / scale).clamp(-qmax - 1, qmax) * scale)


@torch.no_grad()
def evaluate(model, tokens, batch_size, seq_len, val_batches, device):
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    total, count = 0.0, 0
    for _ in range(val_batches):
        x = make_batch(tokens, batch_size, seq_len, gen).to(device)
        loss = model(input_ids=x, labels=x).loss
        total += loss.item() * x.numel()
        count += x.numel()
    return total / count, math.exp(total / count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="dense",
                        choices=["dense", "relu", "spike", "stochastic", "both"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--bits", type=int, nargs="+", default=[8, 4, 3])
    parser.add_argument("--granularity", default="per_channel", choices=["per_channel", "per_tensor"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--bitstream-length", type=int, default=64)
    parser.add_argument("--outlier-fraction", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    tokens = load_split(args.data_dir, "val")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    swap_mlp(model, args.mode, bitstream_length=args.bitstream_length,
             outlier_fraction=args.outlier_fraction)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        print(f"loaded {args.ckpt}")
    model.to(args.device)

    loss, ppl = evaluate(model, tokens, args.batch_size, args.seq_len, args.val_batches, args.device)
    print(f"fp32: ppl={ppl:.3f}")

    for bits in args.bits:
        m2 = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
        swap_mlp(m2, args.mode, bitstream_length=args.bitstream_length,
                 outlier_fraction=args.outlier_fraction)
        if args.ckpt:
            m2.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        m2.to(args.device)
        quantize_(m2, bits, args.granularity)
        _, qppl = evaluate(m2, tokens, args.batch_size, args.seq_len, args.val_batches, args.device)
        print(f"int{bits} ({args.granularity}): ppl={qppl:.3f}  (x{qppl/ppl:.2f} vs fp32)")
        del m2


if __name__ == "__main__":
    main()
