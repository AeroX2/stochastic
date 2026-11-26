"""
Probe a cheap deterministic outlier scaffold plus stochastic residual current.

Naive bipolar stochastic dot products scale every product by the largest
weight in an output row. A few outliers therefore set the variance of all 384
terms. This probe removes a small per-row fraction into a deterministic sparse
lane and measures the remaining K=32 stochastic current and LIF spike error.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NANOCHAT_DIR = ROOT / "nanochat"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NANOCHAT_DIR))

os.environ.setdefault("MATRIX_SS_STOCHASTIC_EVAL", "1")

import torch
import torch.nn.functional as F

from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking
from experiments.probe_structured_streams import (
    _capture_real_inputs,
    _lif_counts,
)
import nanochat.gpt as nanochat_gpt

nanochat_gpt.GPT = GPTMatrixStochasticSpiking

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init


def _split_outliers(weight, fraction):
    if fraction <= 0:
        return torch.zeros_like(weight), weight
    count = max(1, round(weight.shape[1] * fraction))
    indices = weight.abs().topk(count, dim=-1, sorted=False).indices
    scaffold = torch.zeros_like(weight)
    scaffold.scatter_(1, indices, weight.gather(1, indices))
    return scaffold, weight - scaffold


def _exact_residual_moments(x, weight, stream_chunk_length, scale_floor):
    x_scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(scale_floor)
    w_scale = (
        weight.abs().amax(dim=-1, keepdim=True).clamp_min(scale_floor)
    )
    x_unit = (x / x_scale).clamp(-1, 1)
    w_unit = (weight / w_scale).clamp(-1, 1)
    output_scale = x_scale * w_scale.squeeze(-1)
    mean = F.linear(x_unit, w_unit) * output_scale
    product_energy = F.linear(x_unit.square(), w_unit.square())
    variance = (
        (weight.shape[1] - product_energy).clamp_min(0)
        * output_scale.square()
        / stream_chunk_length
    )
    return mean, variance


def _sample_antithetic_currents(mean, variance, timesteps, trials, generator):
    pair_count = (timesteps + 1) // 2
    noise = torch.randn(
        trials,
        pair_count,
        *mean.shape,
        generator=generator,
        device=mean.device,
    )
    std = variance.clamp_min(1e-12).sqrt()
    currents = []
    for timestep in range(timesteps):
        direction = 1 if timestep % 2 == 0 else -1
        currents.append(
            mean[None, :, :]
            + direction * noise[:, timestep // 2] * std[None, :, :]
        )
    return torch.stack(currents, dim=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", default="rx9070-d6-matrix_ss")
    parser.add_argument("--step", type=int, default=929)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[0.0, 0.005, 0.01, 0.02, 0.05, 0.10],
    )
    parser.add_argument(
        "--rms-multipliers",
        type=float,
        nargs="*",
        default=[],
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    device_type = autodetect_device_type()
    _, _, _, _, device = compute_init(device_type)
    model, tokenizer, meta = load_model(
        "base",
        device,
        phase="eval",
        model_tag=args.model_tag,
        step=args.step,
    )
    model.eval()
    block = model.transformer.h[args.layer]
    if not hasattr(block.mlp, "spike_act"):
        raise ValueError(f"layer {args.layer} is not a matrix_ss block")

    x = _capture_real_inputs(
        model,
        tokenizer,
        meta,
        args.layer,
        args.tokens,
        device,
    )
    weight = block.mlp.c_fc.weight.float()
    neuron = block.mlp.spike_act
    reference_mean = F.linear(x, weight)
    reference_currents = reference_mean[
        None, None, :, :
    ].expand(1, neuron.timesteps, -1, -1)
    reference_counts = _lif_counts(
        reference_currents,
        neuron.beta,
        neuron.threshold.float(),
    )
    stream_chunk_length = (
        block.mlp.c_fc.bitstream_length // neuron.timesteps
    )

    print(
        f"checkpoint={args.model_tag}@{args.step} layer={args.layer} "
        f"tokens={x.shape[0]} outputs={weight.shape[0]} "
        f"fanin={weight.shape[1]} K={block.mlp.c_fc.bitstream_length} "
        f"T={neuron.timesteps} signal_std={reference_mean.std().item():.6f}"
    )
    print(
        f"mean_current_lif active="
        f"{(reference_counts > 0).float().mean().item():.4%} "
        f"saturated="
        f"{(reference_counts >= neuron.timesteps).float().mean().item():.4%}"
    )

    for index, fraction in enumerate(args.fractions):
        scaffold_weight, residual_weight = _split_outliers(weight, fraction)
        scaffold_mean = F.linear(x, scaffold_weight)
        residual_mean, residual_variance = _exact_residual_moments(
            x,
            residual_weight,
            stream_chunk_length,
            block.mlp.c_fc.scale_floor,
        )
        combined_mean = scaffold_mean + residual_mean
        generator = torch.Generator(device=device).manual_seed(
            args.seed + 1009 * index
        )
        residual_currents = _sample_antithetic_currents(
            residual_mean,
            residual_variance,
            neuron.timesteps,
            args.trials,
            generator,
        )
        currents = residual_currents + scaffold_mean[None, None, :, :]
        counts = _lif_counts(
            currents,
            neuron.beta,
            neuron.threshold.float(),
        )
        mean_error = (combined_mean - reference_mean).abs().max().item()
        mismatch = (counts != reference_counts).float().mean().item()
        rate_error = (
            (counts - reference_counts).abs().mean().item()
            / neuron.timesteps
        )
        noise_std = residual_variance.mean().sqrt().item()
        residual_ratio = (
            residual_weight.norm() / weight.norm()
        ).item()
        residual_max_ratio = (
            residual_weight.abs().amax() / weight.abs().amax()
        ).item()
        print(
            f"outliers={fraction:7.3%} "
            f"deterministic_macs={fraction:7.3%} "
            f"residual_l2={residual_ratio:.4f} "
            f"residual_max={residual_max_ratio:.4f} "
            f"mean_exact_error={mean_error:.2e} "
            f"chunk_noise_std={noise_std:.6f} "
            f"spike_count_mismatch={mismatch:.4%} "
            f"mean_rate_error={rate_error:.6f} "
            f"active={(counts > 0).float().mean().item():.4%} "
            f"saturated="
            f"{(counts >= neuron.timesteps).float().mean().item():.4%}"
        )

    for offset, multiplier in enumerate(args.rms_multipliers):
        threshold = (
            weight.square().mean(dim=-1, keepdim=True).sqrt() * multiplier
        )
        residual_weight = weight.clamp(-threshold, threshold)
        scaffold_weight = weight - residual_weight
        actual_fraction = (
            scaffold_weight != 0
        ).float().mean().item()
        scaffold_mean = F.linear(x, scaffold_weight)
        residual_mean, residual_variance = _exact_residual_moments(
            x,
            residual_weight,
            stream_chunk_length,
            block.mlp.c_fc.scale_floor,
        )
        combined_mean = scaffold_mean + residual_mean
        generator = torch.Generator(device=device).manual_seed(
            args.seed + 1009 * (len(args.fractions) + offset)
        )
        residual_currents = _sample_antithetic_currents(
            residual_mean,
            residual_variance,
            neuron.timesteps,
            args.trials,
            generator,
        )
        currents = residual_currents + scaffold_mean[None, None, :, :]
        counts = _lif_counts(
            currents,
            neuron.beta,
            neuron.threshold.float(),
        )
        noise_std = residual_variance.mean().sqrt().item()
        mismatch = (counts != reference_counts).float().mean().item()
        rate_error = (
            (counts - reference_counts).abs().mean().item()
            / neuron.timesteps
        )
        print(
            f"rms_mult={multiplier:5.2f} "
            f"actual_outliers={actual_fraction:7.3%} "
            f"residual_l2="
            f"{(residual_weight.norm() / weight.norm()).item():.4f} "
            f"residual_max="
            f"{(residual_weight.abs().amax() / weight.abs().amax()).item():.4f} "
            f"mean_exact_error="
            f"{(combined_mean - reference_mean).abs().max().item():.2e} "
            f"chunk_noise_std={noise_std:.6f} "
            f"spike_count_mismatch={mismatch:.4%} "
            f"mean_rate_error={rate_error:.6f} "
            f"active={(counts > 0).float().mean().item():.4%} "
            f"saturated="
            f"{(counts >= neuron.timesteps).float().mean().item():.4%}"
        )

    compute_cleanup()


if __name__ == "__main__":
    main()
