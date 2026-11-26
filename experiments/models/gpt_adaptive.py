"""
Parameter-matched adaptive-spiking GPT.

Every third MLP replaces ReLU-squared with a magnitude-preserving sparse
spike gate. MLP width remains 4x, identical to the nanochat baseline.
"""

import os

import torch
import torch.nn as nn

from nanochat.gpt import GPT, Linear, norm, CausalSelfAttention

from experiments.layers.adaptive_spiking import AdaptiveSpikingActivation


class ScaledLinear(Linear):
    """Linear layer with a parameter-free output scale for logit calibration."""

    def __init__(self, *args, output_scale=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.output_scale = float(output_scale)

    def forward(self, x):
        return super().forward(x) * self.output_scale


class AdaptiveSpikingMLP(nn.Module):
    """Baseline-width MLP with a learnable sparse activation threshold."""

    def __init__(self, config):
        super().__init__()
        initial_threshold = float(os.environ.get("ADAPTIVE_INITIAL_THRESHOLD", "0.1"))
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.spike_act = AdaptiveSpikingActivation(
            initial_threshold=initial_threshold,
            surrogate_slope=8.0,
        )
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(self.spike_act(self.c_fc(x)))


class AdaptiveSpikingBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = AdaptiveSpikingMLP(config)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class GPTAdaptiveSpiking(GPT):
    """GPT with baseline-width adaptive-spiking MLPs every third block."""

    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__(config, pad_vocab_size_to)
        output_scale = float(os.environ.get("ADAPTIVE_LOGIT_SCALE", "1.0"))
        self.lm_head = ScaledLinear(
            self.lm_head.in_features,
            self.lm_head.out_features,
            bias=False,
            output_scale=output_scale,
        )
        # Default: gate every third block (the parameter-matched density that
        # passed the local baseline). ADAPTIVE_ALL_BLOCKS=1 gates every block,
        # which tests whether more activation sparsity monotonically helps.
        stride = 1 if os.environ.get("ADAPTIVE_ALL_BLOCKS", "0") == "1" else 3
        for layer_idx in range(0, config.n_layer, stride):
            self.transformer.h[layer_idx] = AdaptiveSpikingBlock(config, layer_idx)

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        for block in self.transformer.h:
            if hasattr(block.mlp, "spike_act"):
                block.mlp.spike_act.reset_parameters()
