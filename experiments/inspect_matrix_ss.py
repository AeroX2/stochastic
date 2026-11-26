"""Inspect learned parameters and spike-rate diagnostics in a matrix_ss checkpoint."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NANOCHAT_DIR = ROOT / "nanochat"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NANOCHAT_DIR))

import torch

from nanochat.gpt import GPTConfig
from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument(
        "--variant",
        choices=("matrix_ss", "matrix_ss_v5", "matrix_ss_v5_rms"),
        default="matrix_ss",
    )
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--check-gradients", action="store_true")
    args = parser.parse_args()

    if args.variant == "matrix_ss_v5":
        os.environ["MATRIX_SS_OUTLIER_FRACTION"] = "0.2"
        os.environ["MATRIX_SS_OUTLIER_MODE"] = "topk"
    elif args.variant == "matrix_ss_v5_rms":
        os.environ["MATRIX_SS_OUTLIER_FRACTION"] = "0.2"
        os.environ["MATRIX_SS_OUTLIER_MODE"] = "rms"
        os.environ.setdefault("MATRIX_SS_OUTLIER_RMS_MULTIPLIER", "1.2")

    checkpoint_dir = (
        Path.home()
        / ".cache"
        / "nanochat"
        / "base_checkpoints"
        / args.model_tag
    )
    metadata = json.loads(
        (checkpoint_dir / f"meta_{args.step:06d}.json").read_text()
    )
    config = GPTConfig(**metadata["model_config"])
    model = GPTMatrixStochasticSpiking(config)
    state = torch.load(
        checkpoint_dir / f"model_{args.step:06d}.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()

    generator = torch.Generator().manual_seed(1234)
    x = torch.randn(args.samples, config.n_embd, generator=generator)
    x = x / x.square().mean(dim=-1, keepdim=True).sqrt()

    print(f"Checkpoint: {checkpoint_dir / f'model_{args.step:06d}.pt'}")
    with torch.no_grad():
        for layer_idx, block in enumerate(model.transformer.h):
            if not hasattr(block.mlp, "spike_act"):
                continue
            mean, variance = block.mlp.c_fc.moments(
                x,
                bitstream_length=block.mlp.chunk_length,
            )
            activation = block.mlp.spike_act(mean, variance)
            neuron = block.mlp.spike_act
            amplitude = neuron.amplitude.item()
            rate = activation.sqrt() / amplitude
            stochastic = block.mlp.c_fc
            weight = stochastic.weight
            if stochastic.outlier_fraction > 0:
                if stochastic.outlier_mode == "rms":
                    threshold = (
                        weight.square().mean(dim=-1, keepdim=True).sqrt()
                        * stochastic.outlier_rms_multiplier
                    )
                else:
                    outlier_count = max(
                        1,
                        round(stochastic.in_features * stochastic.outlier_fraction),
                    )
                    threshold = (
                        weight.abs()
                        .topk(outlier_count, dim=-1, sorted=False)
                        .values.amin(dim=-1, keepdim=True)
                    )
                bulk = weight.clamp(-threshold, threshold)
                actual_outliers = (
                    weight.abs() >= threshold
                ).float().mean().item()
                bulk_energy = (
                    bulk.square().sum() / weight.square().sum().clamp_min(1e-12)
                ).item()
            else:
                actual_outliers = 0.0
                bulk_energy = 1.0
            print(
                f"layer={layer_idx} threshold={neuron.threshold.item():.6f} "
                f"amplitude={amplitude:.6f} current_std={mean.std().item():.6f} "
                f"noise_std={variance.mean().sqrt().item():.6f} "
                f"outliers={actual_outliers:.4f} "
                f"bulk_weight_energy={bulk_energy:.4f} "
                f"active={(rate > 0).float().mean().item():.4f} "
                f"mean_spike_rate={rate.mean().item():.4f} "
                f"saturated={(rate >= 1).float().mean().item():.4f}"
            )

    if args.check_gradients:
        model.train()
        tokens = torch.randint(0, config.vocab_size, (2, 16), generator=generator)
        targets = torch.randint(0, config.vocab_size, (2, 16), generator=generator)
        loss = model(tokens, targets=targets)
        loss.backward()
        print(f"diagnostic_loss={loss.item():.6f}")
        for layer_idx, block in enumerate(model.transformer.h):
            if not hasattr(block.mlp, "spike_act"):
                continue
            values = {}
            for name in ("raw_threshold", "raw_amplitude"):
                gradient = getattr(block.mlp.spike_act, name).grad
                values[f"{name}_grad"] = (
                    None if gradient is None else gradient.item()
                )
            for name in ("c_fc", "c_proj"):
                gradient = getattr(block.mlp, name).weight.grad
                values[f"{name}_grad_norm"] = (
                    None if gradient is None else gradient.norm().item()
                )
            print(f"layer={layer_idx} gradients={values}")


if __name__ == "__main__":
    main()
