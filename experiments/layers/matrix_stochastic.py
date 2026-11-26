"""
Matrix-native surrogate for bipolar stochastic bitstream multiplication.

The deterministic mean is exactly the ordinary linear operation. During
training, Gaussian local reparameterization adds the first two moments of a
finite bipolar bitstream estimator without materializing its K bit planes.
"""

import os

import torch
import torch.nn.functional as F

from nanochat.gpt import Linear


class MatrixStochasticLinear(Linear):
    """Unbiased stochastic linear whose expensive operation remains a GEMM."""

    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        device=None,
        dtype=None,
        bitstream_length=None,
        variance_mode=None,
    ):
        super().__init__(in_features, out_features, bias, device, dtype)
        self.bitstream_length = int(
            bitstream_length
            or os.environ.get("MATRIX_SS_BITSTREAM_LENGTH", "32")
        )
        self.variance_mode = (
            variance_mode
            or os.environ.get("MATRIX_SS_VARIANCE_MODE", "factorized")
        )
        self.stochastic_eval = os.environ.get("MATRIX_SS_STOCHASTIC_EVAL", "0") == "1"
        self.scale_floor = float(
            os.environ.get("MATRIX_SS_SCALE_FLOOR", "1e-4")
        )
        self.outlier_fraction = float(
            os.environ.get("MATRIX_SS_OUTLIER_FRACTION", "0")
        )
        self.outlier_mode = os.environ.get(
            "MATRIX_SS_OUTLIER_MODE",
            "topk",
        )
        self.outlier_rms_multiplier = float(
            os.environ.get("MATRIX_SS_OUTLIER_RMS_MULTIPLIER", "1.2")
        )
        # "max" (outlier-sensitive) or "rms" (bounded, quantisation-like).
        self.scale_mode = os.environ.get("MATRIX_SS_SCALE_MODE", "max")
        self.scale_multiplier = float(
            os.environ.get("MATRIX_SS_SCALE_MULTIPLIER", "1.0")
        )
        if self.scale_mode not in {"max", "rms"}:
            raise ValueError("MATRIX_SS_SCALE_MODE must be max or rms")
        if self.bitstream_length < 1:
            raise ValueError("bitstream_length must be positive")
        if self.variance_mode not in {"exact", "factorized"}:
            raise ValueError("variance_mode must be exact or factorized")
        if self.scale_floor <= 0:
            raise ValueError("scale_floor must be positive")
        if not 0 <= self.outlier_fraction < 1:
            raise ValueError("outlier_fraction must be in [0, 1)")
        if self.outlier_mode not in {"topk", "rms"}:
            raise ValueError("outlier_mode must be topk or rms")
        if self.outlier_rms_multiplier <= 0:
            raise ValueError("outlier_rms_multiplier must be positive")

    def moments(self, x, bitstream_length=None):
        """
        Return mean and variance of a bipolar stochastic linear estimator.

        Per input row and output channel, max-absolute scaling maps values into
        [-1, 1]. The separate input/weight scales make the returned mean exactly
        equal to F.linear(x, weight, bias).
        """
        stream_length = int(bitstream_length or self.bitstream_length)
        if stream_length < 1:
            raise ValueError("bitstream_length must be positive")

        weight = self.weight.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        # TinyGPT zero-initialises projection matrices. A dtype-tiny scale is
        # algebraically valid but makes the divide/multiply cancellation
        # numerically vanish in bf16 backward. A modest encoding scale floor
        # preserves the exact mean and keeps zero-initialised GEMMs trainable.
        if self.scale_mode == "rms":
            x_base = x.detach().square().mean(dim=-1, keepdim=True).sqrt()
        else:
            x_base = x.detach().abs().amax(dim=-1, keepdim=True)
        x_scale = (x_base * self.scale_multiplier).clamp_min(self.scale_floor)
        variance_weight = weight
        if self.outlier_fraction > 0:
            # Hardware interpretation: the bounded bulk is stochastic and
            # only the sparse excess beyond this per-output threshold uses a
            # deterministic correction lane. The full mean below already
            # includes both, while variance belongs only to the clipped bulk.
            if self.outlier_mode == "rms":
                threshold = (
                    weight.detach().square()
                    .mean(dim=-1, keepdim=True).sqrt()
                    * self.outlier_rms_multiplier
                )
            else:
                outlier_count = max(
                    1,
                    round(self.in_features * self.outlier_fraction),
                )
                threshold = (
                    weight.detach().abs()
                    .topk(outlier_count, dim=-1, sorted=False)
                    .values.amin(dim=-1, keepdim=True)
                )
            variance_weight = weight.clamp(-threshold, threshold)

        if self.scale_mode == "rms":
            w_base = variance_weight.detach().square().mean(dim=-1, keepdim=True).sqrt()
        else:
            w_base = variance_weight.detach().abs().amax(dim=-1, keepdim=True)
        w_scale = (w_base * self.scale_multiplier).clamp_min(self.scale_floor)
        x_unit = (x / x_scale).clamp(-1, 1)
        w_unit = (variance_weight / w_scale).clamp(-1, 1)

        output_scale = x_scale * w_scale.squeeze(-1)
        # Local reparameterization computes the exact combined mean with one
        # ordinary GEMM. A future packed kernel obtains the same mean from the
        # stochastic bulk plus sparse deterministic outlier excess.
        mean = F.linear(x, weight, None)
        if bias is not None:
            mean = mean + bias

        if self.variance_mode == "exact":
            product_energy = F.linear(x_unit.square(), w_unit.square(), None)
        else:
            # Matrix-friendly approximation of sum_j x_j^2 w_j^2. It retains
            # one primary GEMM and replaces the second with reductions + outer
            # broadcasting.
            x_energy = x_unit.square().mean(dim=-1, keepdim=True)
            w_energy = w_unit.square().sum(dim=-1)
            product_energy = x_energy * w_energy

        variance_unit = (self.in_features - product_energy).clamp_min(0)
        variance = variance_unit * output_scale.square() / stream_length
        return mean, variance

    def forward(self, x):
        mean, variance = self.moments(x)
        if self.training or self.stochastic_eval:
            # sqrt has an infinite derivative at zero. Zero-variance channels
            # are common after a spiking layer, so keep the backward pass away
            # from that singularity while adding only negligible noise.
            variance_floor = 1e-6 if variance.dtype == torch.float16 else 1e-12
            std = variance.clamp_min(variance_floor).sqrt()
            return mean + torch.randn_like(mean) * std
        return mean
