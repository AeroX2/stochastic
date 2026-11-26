"""Measure adaptive-spike firing rates on real validation batches."""

import argparse

import torch

from experiments.models.gpt_adaptive import GPTAdaptiveSpiking
import nanochat.gpt as nanochat_gpt

# checkpoint_manager imports GPT by name, so patch before importing it.
nanochat_gpt.GPT = GPTAdaptiveSpiking

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--device-batch-size", type=int, default=16)
    parser.add_argument("--threshold-scale", type=float, default=1.0)
    args = parser.parse_args()

    device_type = autodetect_device_type()
    _, _, _, _, device = compute_init(device_type)
    model, tokenizer, meta = load_model(
        "base", device, phase="eval", model_tag=args.model_tag, step=args.step
    )
    model.eval()

    totals = {"elements": 0, "dense_active": 0, "spike_active": 0}
    hooks = []

    def count_activity(module, inputs):
        x = inputs[0]
        threshold = module.threshold.to(dtype=x.dtype)
        totals["elements"] += x.numel()
        totals["dense_active"] += (x > 0).sum().item()
        totals["spike_active"] += (x >= threshold).sum().item()

    for block in model.transformer.h:
        if hasattr(block.mlp, "spike_act"):
            block.mlp.spike_act.threshold_scale = args.threshold_scale
            hooks.append(block.mlp.spike_act.register_forward_pre_hook(count_activity))

    sequence_len = meta["model_config"]["sequence_len"]
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer,
        args.device_batch_size,
        sequence_len,
        "val",
        device=device,
    )
    with torch.no_grad():
        for _ in range(args.batches):
            x, y = next(loader)
            model(x, y)

    for hook in hooks:
        hook.remove()

    dense_rate = totals["dense_active"] / totals["elements"]
    spike_rate = totals["spike_active"] / totals["elements"]
    removed = 1.0 - spike_rate / dense_rate
    print(f"checkpoint_step: {meta['step']}")
    print(f"elements: {totals['elements']:,}")
    print(f"baseline_relu2_active: {dense_rate:.4%}")
    print(f"adaptive_spike_active: {spike_rate:.4%}")
    print(f"positive_activations_removed: {removed:.4%}")
    print(f"overall_sparsity: {1.0 - spike_rate:.4%}")
    compute_cleanup()


if __name__ == "__main__":
    main()
