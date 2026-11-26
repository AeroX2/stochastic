"""Activation-quantisation robustness of the fine-tuned checkpoints.

Per-row symmetric quantisation of every linear layer's input at inference.
Tests whether stochastic-neuron training yields a model more robust to the
activation quantisation that an efficient inference stack would apply.

Usage:
  python -m experiments.qwen_swap.activation_quant_eval --mode=dense --ckpt=.../dense.pt --bits 8 4
"""

import argparse
import os

import torch

from experiments.qwen_swap.layers import swap_mlp
from experiments.qwen_swap.finetune import load_split
from experiments.qwen_swap.quantize_eval import evaluate

DEFAULT_DATA = os.path.expanduser("~/.cache/qwen_swap")


def make_hook(bits):
    qmax = 2 ** (bits - 1) - 1

    def hook(module, inputs):
        x = inputs[0]
        scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
        xq = torch.round(x / scale) * scale
        return (xq,) + tuple(inputs[1:])

    return hook


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="dense", choices=["dense", "relu", "spike", "stochastic", "both"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--bits", type=int, nargs="+", default=[8, 4])
    parser.add_argument("--scale-mode", choices=["max", "rms"], default="max")
    parser.add_argument("--bitstream-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--val-batches", type=int, default=16)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    tokens = load_split(args.data_dir, "val")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    swap_mlp(model, args.mode, bitstream_length=args.bitstream_length, scale_mode=args.scale_mode)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        print(f"loaded {args.ckpt}")
    model.to("cuda").eval()

    _, base = evaluate(model, tokens, args.batch_size, args.seq_len, args.val_batches, "cuda")
    print(f"fp32: ppl={base:.3f}")
    for bits in args.bits:
        handles = [m.register_forward_pre_hook(make_hook(bits)) for m in model.modules()
                   if isinstance(m, torch.nn.Linear)]
        _, ppl = evaluate(model, tokens, args.batch_size, args.seq_len, args.val_batches, "cuda")
        for h in handles:
            h.remove()
        print(f"act int{bits}: ppl={ppl:.3f} (x{ppl/base:.2f})")


if __name__ == "__main__":
    main()
