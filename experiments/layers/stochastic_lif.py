"""Multi-step elastic LIF neuron driven by stochastic current moments."""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inverse_softplus(value):
    return math.log(math.expm1(value))


class MatrixStochasticLIF(nn.Module):
    """
    Integrate stochastic current chunks, emit hard spikes, and encode magnitude
    through the squared elastic spike rate.
    """

    def __init__(
        self,
        timesteps=None,
        beta=0.5,
        initial_threshold=0.5,
        initial_amplitude=2.0,
        surrogate_slope=8.0,
        stochastic_eval=None,
    ):
        super().__init__()
        self.timesteps = int(
            timesteps or os.environ.get("MATRIX_SS_TIMESTEPS", "4")
        )
        self.beta = float(beta)
        self.initial_threshold = float(initial_threshold)
        self.initial_amplitude = float(initial_amplitude)
        self.surrogate_slope = float(surrogate_slope)
        self.stochastic_eval = (
            os.environ.get("MATRIX_SS_STOCHASTIC_EVAL", "0") == "1"
            if stochastic_eval is None
            else bool(stochastic_eval)
        )
        self.antithetic = os.environ.get("MATRIX_SS_ANTITHETIC", "1") == "1"
        if self.timesteps < 1:
            raise ValueError("timesteps must be positive")
        if not 0 <= self.beta < 1:
            raise ValueError("beta must be in [0, 1)")
        if self.initial_threshold <= 0 or self.initial_amplitude <= 0:
            raise ValueError("threshold and amplitude must be positive")

        self.raw_threshold = nn.Parameter(
            torch.tensor(_inverse_softplus(self.initial_threshold))
        )
        self.raw_amplitude = nn.Parameter(
            torch.tensor(_inverse_softplus(self.initial_amplitude))
        )

    @property
    def threshold(self):
        return F.softplus(self.raw_threshold)

    @property
    def amplitude(self):
        return F.softplus(self.raw_amplitude)

    @torch.no_grad()
    def reset_parameters(self):
        self.raw_threshold.fill_(_inverse_softplus(self.initial_threshold))
        self.raw_amplitude.fill_(_inverse_softplus(self.initial_amplitude))

    def forward(self, current_mean, current_variance):
        membrane = torch.zeros_like(current_mean)
        spike_count = torch.zeros_like(current_mean)
        threshold = self.threshold.to(dtype=current_mean.dtype)
        sample_currents = self.training or self.stochastic_eval
        variance_floor = (
            1e-6 if current_variance.dtype == torch.float16 else 1e-12
        )
        current_std = current_variance.clamp_min(variance_floor).sqrt()

        noise = None
        if sample_currents and self.antithetic:
            # Pair z and -z chunks. This is the Gaussian moment equivalent of
            # antithetic stochastic streams: individual chunks still fluctuate,
            # while their aggregate current has much lower sampling error.
            pair_count = (self.timesteps + 1) // 2
            noise = torch.randn(
                (pair_count,) + current_mean.shape,
                device=current_mean.device,
                dtype=current_mean.dtype,
            )

        for step in range(self.timesteps):
            current = current_mean
            if sample_currents:
                if noise is None:
                    current = current + torch.randn_like(current) * current_std
                else:
                    direction = 1 if step % 2 == 0 else -1
                    current = (
                        current
                        + direction * noise[step // 2] * current_std
                    )
            membrane = self.beta * membrane + current

            hard = (membrane >= threshold).to(dtype=current_mean.dtype)
            soft = torch.sigmoid(
                (membrane - threshold) * self.surrogate_slope
            )
            spike = hard + soft - soft.detach()
            spike_count = spike_count + spike

            # Hard reset in the state path; surrogate gradients flow through
            # the emitted spike path.
            membrane = membrane - hard.detach() * threshold

        elastic_rate = spike_count * (
            self.amplitude.to(dtype=current_mean.dtype) / self.timesteps
        )
        return elastic_rate.square()
