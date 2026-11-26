"""Numerical checks for the matrix-native stochastic-spiking components."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NANOCHAT_DIR = ROOT / "nanochat"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NANOCHAT_DIR))

import torch
import torch.nn.functional as F

from experiments.layers.matrix_stochastic import MatrixStochasticLinear
from experiments.layers.stochastic_lif import MatrixStochasticLIF


def test_linear_moments():
    torch.manual_seed(1234)
    layer = MatrixStochasticLinear(
        7,
        5,
        bias=True,
        bitstream_length=16,
        variance_mode="exact",
    )
    with torch.no_grad():
        layer.weight.normal_(mean=0.0, std=0.4)
        layer.bias.normal_(mean=0.0, std=0.1)
    x = torch.randn(3, 7)

    mean, variance = layer.moments(x)
    reference = F.linear(x, layer.weight, layer.bias)
    torch.testing.assert_close(mean, reference, rtol=2e-6, atol=2e-6)
    assert torch.isfinite(variance).all()
    assert (variance >= 0).all()

    # Compare the analytic moments with literal independent bipolar streams.
    samples = 50_000
    x_scale = x.abs().amax(dim=-1, keepdim=True)
    w_scale = layer.weight.abs().amax(dim=-1, keepdim=True)
    x_unit = x / x_scale
    w_unit = layer.weight / w_scale
    x_probability = (x_unit + 1) * 0.5
    w_probability = (w_unit + 1) * 0.5
    x_bits = (
        torch.rand(samples, *x_probability.shape) < x_probability
    ).to(x.dtype).mul_(2).sub_(1)
    w_bits = (
        torch.rand(samples, *w_probability.shape) < w_probability
    ).to(x.dtype).mul_(2).sub_(1)
    one_bit_estimate = torch.einsum("sbi,soi->sbo", x_bits, w_bits)
    one_bit_estimate *= x_scale.unsqueeze(0) * w_scale.squeeze(-1)

    expected_without_bias = mean - layer.bias
    empirical_mean = one_bit_estimate.mean(dim=0)
    empirical_variance = one_bit_estimate.var(dim=0, unbiased=True)
    torch.testing.assert_close(
        empirical_mean,
        expected_without_bias,
        rtol=0.04,
        atol=0.025,
    )
    torch.testing.assert_close(
        empirical_variance / layer.bitstream_length,
        variance,
        rtol=0.04,
        atol=0.025,
    )

    layer.eval()
    torch.testing.assert_close(layer(x), reference, rtol=2e-6, atol=2e-6)


def test_factorized_variance_and_lif_gradients():
    torch.manual_seed(5678)
    layer = MatrixStochasticLinear(
        8,
        6,
        bias=False,
        bitstream_length=32,
        variance_mode="factorized",
    )
    x = torch.randn(4, 8, requires_grad=True)
    mean, variance = layer.moments(x, bitstream_length=8)
    assert mean.shape == variance.shape == (4, 6)
    assert torch.isfinite(variance).all()
    assert (variance >= 0).all()

    neuron = MatrixStochasticLIF(timesteps=4)
    neuron.train()
    output = neuron(mean, variance)
    loss = output.square().mean()
    loss.backward()

    assert output.shape == mean.shape
    assert torch.isfinite(output).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert neuron.raw_threshold.grad is not None
    assert torch.isfinite(neuron.raw_threshold.grad)
    assert neuron.raw_amplitude.grad is not None
    assert torch.isfinite(neuron.raw_amplitude.grad)


def test_zero_initialized_projection_is_trainable():
    torch.manual_seed(9012)
    layer = MatrixStochasticLinear(
        6,
        4,
        bias=False,
        bitstream_length=32,
        variance_mode="factorized",
    ).to(dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.zero_()
    x = torch.randn(5, 6, dtype=torch.bfloat16)
    target = torch.randn(5, 4, dtype=torch.bfloat16)
    output = layer(x)
    loss = (output - target).float().square().mean()
    loss.backward()

    gradient = layer.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert gradient.float().norm().item() > 0


def test_outlier_lane_preserves_mean_and_reduces_variance():
    torch.manual_seed(3456)
    baseline = MatrixStochasticLinear(
        32,
        12,
        bias=False,
        bitstream_length=32,
        variance_mode="exact",
    )
    outlier = MatrixStochasticLinear(
        32,
        12,
        bias=False,
        bitstream_length=32,
        variance_mode="exact",
    )
    outlier.outlier_fraction = 0.2
    outlier.outlier_mode = "rms"
    outlier.outlier_rms_multiplier = 1.2
    with torch.no_grad():
        baseline.weight.normal_(std=0.1)
        baseline.weight[:, :2] *= 8
        outlier.weight.copy_(baseline.weight)
    x = torch.randn(16, 32)

    baseline_mean, baseline_variance = baseline.moments(x)
    outlier_mean, outlier_variance = outlier.moments(x)
    reference = F.linear(x, baseline.weight)
    torch.testing.assert_close(baseline_mean, reference)
    torch.testing.assert_close(outlier_mean, reference)
    assert outlier_variance.mean() < baseline_variance.mean()


def main():
    test_linear_moments()
    print("  exact bipolar moments: ok")
    test_factorized_variance_and_lif_gradients()
    print("  factorized variance + multi-step LIF backward: ok")
    test_zero_initialized_projection_is_trainable()
    print("  zero-initialized bf16 projection backward: ok")
    test_outlier_lane_preserves_mean_and_reduces_variance()
    print("  sparse outlier lane mean + variance reduction: ok")
    print("Matrix stochastic-spiking tests passed.")


if __name__ == "__main__":
    main()
