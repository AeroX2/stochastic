"""Measure the signal-to-noise ratio of the injected bitstream variance.

For real pretrained gate_proj inputs, compare the standard deviation of the
stochastic linear's mean output with the standard deviation of the injected
Gaussian noise (sqrt of the mean variance) across bitstream lengths K.
"""

import argparse
import os

import torch

from experiments.qwen_swap.layers import StochasticLinear

DEFAULT_DATA = os.path.expanduser("~/.cache/qwen_swap")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--data-dir", default=DEFAULT_DATA)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 8, 16])
    parser.add_argument("--ks", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--outlier-fraction", type=float, default=0.5)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    device = "cuda"
    tokens = torch.load(os.path.join(args.data_dir, "val.pt"))
    idx = torch.randint(0, tokens.numel() - args.seq_len - 1, (args.batch_size,))
    ids = (idx[:, None] + torch.arange(args.seq_len)[None, :]).long().to(device)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.eval()

    print(f"{'layer':>5} {'K':>6} {'signal_std':>12} {'noise_std':>12} {'SNR':>8}")
    for layer_idx in args.layers:
        gate = model.model.layers[layer_idx].mlp.gate_proj
        holder = {}

        def capture(module, inputs, output, h=holder):
            if not h:
                h["x"] = inputs[0].detach()

        handle = gate.register_forward_hook(capture)
        with torch.no_grad():
            model(input_ids=ids)
        handle.remove()
        x = holder["x"].reshape(-1, gate.in_features)

        for k in args.ks:
            sl = StochasticLinear(
                gate.in_features,
                gate.out_features,
                bias=False,
                bitstream_length=k,
                outlier_fraction=args.outlier_fraction,
            ).to(device)
            with torch.no_grad():
                sl.weight.copy_(gate.weight)
                mean, variance = sl.moments(x)
                signal_std = mean.std().item()
                noise_std = variance.mean().sqrt().item()
            print(
                f"{layer_idx:>5} {k:>6} {signal_std:>12.4f} {noise_std:>12.4f} "
                f"{signal_std/noise_std:>8.3f}"
            )


if __name__ == "__main__":
    main()
