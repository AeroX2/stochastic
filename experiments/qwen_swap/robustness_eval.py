"""Input-corruption robustness of the fine-tuned checkpoints.

Does training with (annealed) stochastic-neuron noise act as a regulariser that
makes the model more robust to corrupted inputs? Evaluates held-out perplexity
under random token corruption for dense vs stochastic-annealed checkpoints.

Usage:
  python -m experiments.qwen_swap.robustness_eval --mode=dense --ckpt=.../dense.pt
"""

import argparse
import math
import os

import torch

from experiments.qwen_swap.layers import swap_mlp
from experiments.qwen_swap.finetune import load_split, make_batch

DEFAULT_DATA = os.path.expanduser("~/.cache/qwen_swap")


def corrupt(x, vocab_size, frac, generator):
    if frac <= 0:
        return x
    mask = torch.rand(x.shape, generator=generator) < frac
    rand = torch.randint(0, vocab_size, x.shape, generator=generator)
    return torch.where(mask, rand, x)


@torch.no_grad()
def evaluate(model, tokens, vocab_size, batch_size, seq_len, val_batches, fracs, device):
    model.eval()
    out = {}
    for frac in fracs:
        gen = torch.Generator(device="cpu").manual_seed(1234)
        corr_gen = torch.Generator(device="cpu").manual_seed(999)
        total, count = 0.0, 0
        for _ in range(val_batches):
            x = make_batch(tokens, batch_size, seq_len, gen)
            x = corrupt(x, vocab_size, frac, corr_gen).to(device)
            loss = model(input_ids=x, labels=x).loss
            total += loss.item() * x.numel()
            count += x.numel()
        out[frac] = math.exp(total / count)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="dense", choices=["dense", "relu", "spike", "stochastic", "both"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--fracs", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--bitstream-length", type=int, default=64)
    parser.add_argument("--outlier-fraction", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokens = load_split(args.data_dir, "val")
    tok = AutoTokenizer.from_pretrained(args.model)
    vocab_size = tok.vocab_size
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    swap_mlp(model, args.mode, bitstream_length=args.bitstream_length,
             outlier_fraction=args.outlier_fraction)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        print(f"loaded {args.ckpt}")
    model.to(args.device)
    res = evaluate(model, tokens, vocab_size, args.batch_size, args.seq_len,
                   args.val_batches, args.fracs, args.device)
    for frac, ppl in res.items():
        print(f"corrupt={frac:.2f}: ppl={ppl:.3f}")


if __name__ == "__main__":
    main()
