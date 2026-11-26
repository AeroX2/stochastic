"""
Compare literal independent and low-discrepancy bipolar streams on real currents.

This is deliberately a layer-level gate before another training run. It loads a
matrix_ss checkpoint, captures real validation inputs to one c_fc layer, and
measures K=32 literal bitstream current error plus resulting LIF spike error.
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NANOCHAT_DIR = ROOT / "nanochat"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NANOCHAT_DIR))

# Layer 3 must see the stochastic operating mode used during training.
os.environ.setdefault("MATRIX_SS_STOCHASTIC_EVAL", "1")

import torch

from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking
import nanochat.gpt as nanochat_gpt

nanochat_gpt.GPT = GPTMatrixStochasticSpiking

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit


class _InputCaptured(Exception):
    pass


def _capture_real_inputs(model, tokenizer, meta, layer_idx, sample_count, device):
    captured = {}
    block = model.transformer.h[layer_idx]

    def capture(_module, inputs):
        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        captured["x"] = x[:sample_count].float()
        raise _InputCaptured

    hook = block.mlp.register_forward_pre_hook(capture)
    loader = tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer,
        1,
        meta["model_config"]["sequence_len"],
        "val",
        device=device,
    )
    tokens, _ = next(loader)
    try:
        with torch.no_grad():
            model(tokens)
    except _InputCaptured:
        pass
    finally:
        hook.remove()
    if "x" not in captured:
        raise RuntimeError("failed to capture MLP inputs")
    return captured["x"]


def _lif_counts(currents, beta, threshold):
    # currents: trials, timesteps, tokens, outputs
    membrane = torch.zeros_like(currents[:, 0])
    counts = torch.zeros_like(membrane)
    for timestep in range(currents.shape[1]):
        membrane = beta * membrane + currents[:, timestep]
        spike = (membrane >= threshold).to(currents.dtype)
        counts = counts + spike
        membrane = membrane - spike * threshold
    return counts


def _stream_indices(
    mode,
    batch_trials,
    stream_length,
    in_features,
    out_features,
    generator,
    device,
):
    k = torch.arange(stream_length, device=device)
    if mode == "permuted":
        # Randomized Latin-hypercube coordinates for the two operands.
        # Every stream consumes each threshold exactly once, but x and w use
        # independent permutations so their product is a randomized 2-D rule.
        x_index = torch.rand(
            batch_trials,
            in_features,
            stream_length,
            generator=generator,
            device=device,
        ).argsort(dim=-1).permute(0, 2, 1)
        w_index = torch.rand(
            batch_trials,
            out_features,
            in_features,
            stream_length,
            generator=generator,
            device=device,
        ).argsort(dim=-1).permute(0, 3, 1, 2)
        return x_index, w_index

    if mode == "stratified":
        x_shift = torch.randint(
            stream_length,
            (batch_trials, in_features),
            generator=generator,
            device=device,
        )
        w_shift = torch.randint(
            stream_length,
            (batch_trials, out_features, in_features),
            generator=generator,
            device=device,
        )
        x_index = (k[None, :, None] + x_shift[:, None, :]) % stream_length
        w_index = (
            k[None, :, None, None] + w_shift[:, None, :, :]
        ) % stream_length
        return x_index, w_index

    # Fixed channel/output phases with only a trial-level digital rotation.
    # Odd multipliers permute all K positions when K is a power of two.
    channel = torch.arange(in_features, device=device)
    output = torch.arange(out_features, device=device)
    x_phase = (channel * 17 + channel.square() * 3) % stream_length
    w_phase = (
        output[:, None] * 11
        + channel[None, :] * 7
        + output[:, None] * channel[None, :] * 3
    ) % stream_length
    multiplier = (
        2
        * (
            output[:, None] * 5
            + channel[None, :] * 11
            + output[:, None] * channel[None, :] * 7
        )
        % (stream_length // 2)
        + 1
    )
    x_rotation = torch.randint(
        stream_length,
        (batch_trials,),
        generator=generator,
        device=device,
    )
    w_rotation = torch.randint(
        stream_length,
        (batch_trials,),
        generator=generator,
        device=device,
    )
    x_index = (
        k[None, :, None]
        + x_phase[None, None, :]
        + x_rotation[:, None, None]
    ) % stream_length
    w_index = (
        multiplier[None, None, :, :] * k[None, :, None, None]
        + w_phase[None, None, :, :]
        + w_rotation[:, None, None, None]
    ) % stream_length
    return x_index, w_index


def _sample_currents(
    mode,
    x_probability,
    w_probability,
    output_scale,
    trials,
    stream_length,
    timesteps,
    trial_batch,
    generator,
):
    device = x_probability.device
    tokens, in_features = x_probability.shape
    out_features = w_probability.shape[0]
    chunk_length = stream_length // timesteps
    results = []

    for start in range(0, trials, trial_batch):
        batch_trials = min(trial_batch, trials - start)
        if mode in {"independent", "mixed"}:
            x_bits = (
                torch.rand(
                    batch_trials,
                    stream_length,
                    tokens,
                    in_features,
                    generator=generator,
                    device=device,
                )
                < x_probability[None, None, :, :]
            )
            w_bits = (
                torch.rand(
                    batch_trials,
                    stream_length,
                    out_features,
                    in_features,
                    generator=generator,
                    device=device,
                )
                < w_probability[None, None, :, :]
            )
            if mode == "mixed":
                x_index, _ = _stream_indices(
                    "stratified",
                    batch_trials,
                    stream_length,
                    in_features,
                    out_features,
                    generator,
                    device,
                )
                x_threshold = (x_index.float() + 0.5) / stream_length
                x_bits = (
                    x_threshold[:, :, None, :]
                    < x_probability[None, None, :, :]
                )
        else:
            x_index, w_index = _stream_indices(
                mode,
                batch_trials,
                stream_length,
                in_features,
                out_features,
                generator,
                device,
            )
            x_threshold = (x_index.float() + 0.5) / stream_length
            w_threshold = (w_index.float() + 0.5) / stream_length
            x_bits = (
                x_threshold[:, :, None, :]
                < x_probability[None, None, :, :]
            )
            w_bits = (
                w_threshold
                < w_probability[None, None, :, :]
            )

        x_bipolar = x_bits.to(torch.float32).mul_(2).sub_(1)
        w_bipolar = w_bits.to(torch.float32).mul_(2).sub_(1)
        bit_dot = torch.einsum(
            "rkni,rkoi->rkno",
            x_bipolar,
            w_bipolar,
        )
        currents = (
            bit_dot.reshape(
                batch_trials,
                timesteps,
                chunk_length,
                tokens,
                out_features,
            ).mean(dim=2)
            * output_scale[None, None, :, :]
        )
        results.append(currents)
    return torch.cat(results, dim=0)


def _report(name, currents, reference_mean, reference_counts, neuron):
    aggregate = currents.mean(dim=1)
    error = aggregate - reference_mean
    noise = currents - reference_mean[None, None, :, :]
    counts = _lif_counts(currents, neuron.beta, neuron.threshold.float())
    mismatch = (counts != reference_counts).float().mean()
    rate_error = (
        (counts - reference_counts).abs().mean() / neuron.timesteps
    )
    print(
        f"{name:12s} "
        f"bias={error.mean().item():+.6f} "
        f"rmse={error.square().mean().sqrt().item():.6f} "
        f"chunk_noise_std={noise.std().item():.6f} "
        f"spike_count_mismatch={mismatch.item():.4%} "
        f"mean_rate_error={rate_error.item():.6f} "
        f"active={(counts > 0).float().mean().item():.4%} "
        f"saturated={(counts >= neuron.timesteps).float().mean().item():.4%}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", default="rx9070-d6-matrix_ss")
    parser.add_argument("--step", type=int, default=929)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--outputs", type=int, default=64)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--trial-batch", type=int, default=4)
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
    output_indices = torch.linspace(
        0,
        block.mlp.c_fc.out_features - 1,
        args.outputs,
        device=device,
    ).round().long()
    weight = block.mlp.c_fc.weight[output_indices].float()
    neuron = block.mlp.spike_act
    stream_length = block.mlp.c_fc.bitstream_length
    timesteps = neuron.timesteps
    if stream_length % timesteps:
        raise ValueError("stream length must be divisible by timesteps")

    scale_floor = block.mlp.c_fc.scale_floor
    x_scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(scale_floor)
    w_scale = (
        weight.abs().amax(dim=-1, keepdim=True).clamp_min(scale_floor)
    )
    x_unit = (x / x_scale).clamp(-1, 1)
    w_unit = (weight / w_scale).clamp(-1, 1)
    x_probability = (x_unit + 1) * 0.5
    w_probability = (w_unit + 1) * 0.5
    output_scale = x_scale * w_scale.squeeze(-1)
    reference_mean = torch.nn.functional.linear(x, weight)
    reference_currents = reference_mean[
        None, None, :, :
    ].expand(1, timesteps, -1, -1)
    reference_counts = _lif_counts(
        reference_currents,
        neuron.beta,
        neuron.threshold.float(),
    )

    print(
        f"checkpoint={args.model_tag}@{args.step} layer={args.layer} "
        f"tokens={x.shape[0]} outputs={weight.shape[0]} "
        f"fanin={weight.shape[1]} K={stream_length} T={timesteps} "
        f"signal_std={reference_mean.std().item():.6f}"
    )
    print(
        f"mean_current_lif active="
        f"{(reference_counts > 0).float().mean().item():.4%} "
        f"saturated="
        f"{(reference_counts >= timesteps).float().mean().item():.4%}"
    )

    for index, mode in enumerate(
        ("independent", "mixed", "stratified", "permuted", "fixed_phase")
    ):
        generator = torch.Generator(device=device).manual_seed(
            args.seed + 1009 * index
        )
        with torch.no_grad():
            currents = _sample_currents(
                mode,
                x_probability,
                w_probability,
                output_scale,
                args.trials,
                stream_length,
                timesteps,
                args.trial_batch,
                generator,
            )
        _report(
            mode,
            currents,
            reference_mean,
            reference_counts,
            neuron,
        )
        del currents

    compute_cleanup()


if __name__ == "__main__":
    main()
