"""Inspect learned thresholds in an adaptive-spiking checkpoint."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()

    checkpoint = (
        Path.home()
        / ".cache"
        / "nanochat"
        / "base_checkpoints"
        / args.model_tag
        / f"model_{args.step:06d}.pt"
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    threshold_items = [
        (name, value.float().item(), F.softplus(value.float()).item())
        for name, value in state.items()
        if name.endswith("spike_act.raw_threshold")
    ]
    if not threshold_items:
        raise RuntimeError(f"No adaptive thresholds found in {checkpoint}")

    print(f"Checkpoint: {checkpoint}")
    for name, raw, threshold in threshold_items:
        print(f"{name}: raw={raw:.9f} value={threshold:.9f}")
    mean_threshold = (
        sum(threshold for _, _, threshold in threshold_items)
        / len(threshold_items)
    )
    print(f"mean_threshold: {mean_threshold:.9f}")

    amplitude_items = [
        (name, value.float().item(), F.softplus(value.float()).item())
        for name, value in state.items()
        if name.endswith("spike_act.raw_amplitude")
    ]
    for name, raw, amplitude in amplitude_items:
        print(f"{name}: raw={raw:.9f} value={amplitude:.9f}")
    if amplitude_items:
        mean_amplitude = (
            sum(amplitude for _, _, amplitude in amplitude_items)
            / len(amplitude_items)
        )
        print(f"mean_amplitude: {mean_amplitude:.9f}")


if __name__ == "__main__":
    main()
