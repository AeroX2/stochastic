"""Parameter-matched matrix-native stochastic-spiking GPT."""

import os

import torch
import torch.nn as nn

from nanochat.gpt import GPT, Linear, norm, CausalSelfAttention

from experiments.layers.matrix_stochastic import MatrixStochasticLinear
from experiments.layers.stochastic_lif import MatrixStochasticLIF


class MatrixStochasticSpikingMLP(nn.Module):
    """Baseline-width stochastic MLP with a multi-step elastic LIF neuron."""

    def __init__(self, config):
        super().__init__()
        bitstream_length = int(os.environ.get("MATRIX_SS_BITSTREAM_LENGTH", "32"))
        timesteps = int(os.environ.get("MATRIX_SS_TIMESTEPS", "4"))
        if bitstream_length % timesteps != 0:
            raise ValueError("bitstream length must be divisible by LIF timesteps")

        hidden_dim = 4 * config.n_embd
        self.c_fc = MatrixStochasticLinear(
            config.n_embd,
            hidden_dim,
            bias=False,
            bitstream_length=bitstream_length,
        )
        initial_threshold = float(
            os.environ.get("MATRIX_SS_INITIAL_THRESHOLD", "0.1")
        )
        self.spike_act = MatrixStochasticLIF(
            timesteps=timesteps,
            initial_threshold=initial_threshold,
        )
        stochastic_projection = (
            os.environ.get("MATRIX_SS_STOCHASTIC_PROJECTION", "0") == "1"
        )
        projection_class = (
            MatrixStochasticLinear if stochastic_projection else Linear
        )
        projection_kwargs = (
            {"bitstream_length": bitstream_length}
            if stochastic_projection
            else {}
        )
        self.c_proj = projection_class(
            hidden_dim,
            config.n_embd,
            bias=False,
            **projection_kwargs,
        )
        self.chunk_length = bitstream_length // timesteps

    def forward(self, x):
        mean, variance = self.c_fc.moments(
            x,
            bitstream_length=self.chunk_length,
        )
        x = self.spike_act(mean, variance)
        return self.c_proj(x)


class MatrixStochasticSpikingBlock(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MatrixStochasticSpikingMLP(config)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.mlp(norm(x))
        return x


class GPTMatrixStochasticSpiking(GPT):
    """GPT with matrix-native stochastic-spiking MLPs every third block."""

    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__(config, pad_vocab_size_to)
        for layer_idx in range(0, config.n_layer, 3):
            self.transformer.h[layer_idx] = MatrixStochasticSpikingBlock(
                config,
                layer_idx,
            )

    @torch.no_grad()
    def init_weights(self):
        super().init_weights()
        for block in self.transformer.h:
            if hasattr(block.mlp, "spike_act"):
                block.mlp.spike_act.reset_parameters()
