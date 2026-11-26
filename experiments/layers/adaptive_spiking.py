"""
Magnitude-preserving sparse activation for parameter-matched GPT ablations.

The dense nanochat MLP uses ReLU squared. This layer keeps that magnitude
function for activations which fire, but removes small positive activations
with a hard, learnable threshold. A sigmoid straight-through estimator gives
the threshold a useful gradient while keeping the forward pass genuinely
sparse.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveSpikingActivation(nn.Module):
    """ReLU-squared with a learnable hard threshold and sigmoid STE."""

    def __init__(self, initial_threshold=0.1, surrogate_slope=8.0):
        super().__init__()
        if initial_threshold <= 0:
            raise ValueError("initial_threshold must be positive")
        self.initial_threshold = float(initial_threshold)
        self.surrogate_slope = float(surrogate_slope)
        self.threshold_scale = float(os.environ.get("ADAPTIVE_THRESHOLD_SCALE", "1.0"))
        self.raw_threshold = nn.Parameter(torch.tensor(self._inverse_softplus(self.initial_threshold)))

    @staticmethod
    def _inverse_softplus(value):
        return math.log(math.expm1(value))

    @property
    def threshold(self):
        return F.softplus(self.raw_threshold)

    @torch.no_grad()
    def reset_parameters(self):
        self.raw_threshold.fill_(self._inverse_softplus(self.initial_threshold))

    def forward(self, x):
        positive = F.relu(x)
        dense = positive.square()
        threshold = (self.threshold * self.threshold_scale).to(dtype=x.dtype)

        # Forward with a hard spike. Backpropagate through the smooth sigmoid,
        # including a useful gradient for the learned threshold.
        hard_gate = (positive >= threshold).to(dtype=x.dtype)
        soft_gate = torch.sigmoid((positive - threshold) * self.surrogate_slope)
        spike_gate = hard_gate + soft_gate - soft_gate.detach()
        return dense * spike_gate
