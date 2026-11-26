"""Neuron replacements for the Qwen2.5 fine-tuning study."""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveSpikeSiLU(nn.Module):
    """Magnitude-preserving sparse SiLU neuron with a learnable hard threshold.

    Forward keeps ``silu(x)`` for pre-activations above a learned threshold and
    zeroes the rest, so the neuron fires sparsely. The gate uses a sigmoid
    straight-through estimator so the threshold stays differentiable.
    """

    def __init__(self, initial_threshold=0.0, slope=8.0, threshold_scale=1.0, learnable=True, dim=None):
        super().__init__()
        self.initial_threshold = float(initial_threshold)
        self.slope = float(slope)
        self.threshold_scale = float(threshold_scale)
        # Threshold is unconstrained (pre-activations are signed). If dim is
        # given, use a per-channel threshold vector (ProSparse-style FATReLU).
        if dim is not None:
            self.threshold_param = nn.Parameter(torch.full((int(dim),), self.initial_threshold))
        else:
            self.threshold_param = nn.Parameter(torch.tensor(self.initial_threshold))
        if not learnable:
            self.threshold_param.requires_grad_(False)
        self.track_sparsity = False
        self._fire = 0.0
        self._count = 0.0
        # Optional schedule offset added to the threshold (sparsity curriculum).
        self.threshold_offset = 0.0
        self.track_l1 = False
        self._l1_tensor = None

    @property
    def threshold(self):
        return self.threshold_param * self.threshold_scale + self.threshold_offset

    @torch.no_grad()
    def reset_parameters(self):
        self.threshold_param.fill_(self.initial_threshold)

    @torch.no_grad()
    def reset_sparsity(self):
        self._fire = 0.0
        self._count = 0.0

    @property
    def sparsity(self):
        return 1.0 - (self._fire / self._count) if self._count else 0.0

    def forward(self, x):
        base = F.silu(x)
        t = self.threshold.to(dtype=x.dtype)
        hard = (x >= t).to(dtype=x.dtype)
        soft = torch.sigmoid((x - t) * self.slope)
        gate = hard + soft - soft.detach()
        if self.track_sparsity:
            with torch.no_grad():
                self._fire += float(hard.mean().item()) * x.numel()
                self._count += x.numel()
        out = base * gate
        if self.track_l1:
            self._l1_tensor = out.abs().mean()
        return out


class StochasticLinear(nn.Linear):
    """Linear whose finite-bitstream Gaussian noise is added during training.

    The mean is the exact ordinary linear (local reparameterisation). The added
    variance is that of a K-step bipolar bitstream estimator, optionally
    attributed only to a clipped bulk after removing the largest weights into a
    deterministic sparse excess lane (the V5 design).
    """

    def __init__(
        self,
        in_features,
        out_features,
        bias=False,
        bitstream_length=64,
        outlier_fraction=0.2,
        outlier_mode="topk",
        scale_floor=1e-4,
        scale_mode="max",
        scale_multiplier=1.0,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.bitstream_length = int(bitstream_length)
        self.outlier_fraction = float(outlier_fraction)
        self.outlier_mode = outlier_mode
        self.scale_floor = float(scale_floor)
        # "max" (unbounded, outlier-sensitive) or "rms" (bounded encoding that
        # clips outliers, quantization-like).
        self.scale_mode = scale_mode
        if self.scale_mode not in {"max", "rms"}:
            raise ValueError("scale_mode must be max or rms")
        self.scale_multiplier = float(scale_multiplier)
        # Multiplier on the injected variance, used for noise annealing.
        self.variance_scale = 1.0
        # If > 0, clamp sampled noise to +/- this many standard deviations. The
        # true bitstream estimator is bounded; Gaussian noise is not, so this
        # tests whether rare large samples drive divergence.
        self.noise_clip_sigma = 0.0
        # If True, treat the injected noise as a constant (stop gradient through
        # the variance). Tests whether the instability comes from the
        # weight-dependent noise magnitude rather than the noise itself.
        self.detach_variance = False
        # At inference: 0 = deterministic mean; N>0 = average N sampled
        # bitstream estimators (ensemble), which is how real SC inference works.
        self.eval_samples = 0
        # Noise shape: "gaussian" (CLT/bitstream) or "uniform" (quantisation-like,
        # variance-matched). Tests whether the distribution matters or only Var.
        self.noise_model = "gaussian"
        # Antithetic sampling: draw a pair of independent z's and use their mean
        # (z1 + z2)/2, which has half the variance of a single draw. This is a
        # genuine variance-reduction scheme, unlike averaging (+z, -z).
        self.antithetic = False
        # Unipolar encoding: scale by row max but use only non-negative inputs,
        # shifting by the row min so the estimator variance is smaller.
        self.unipolar = False
        if self.bitstream_length < 1:
            raise ValueError("bitstream_length must be positive")
        if not 0 <= self.outlier_fraction < 1:
            raise ValueError("outlier_fraction must be in [0, 1)")

    def set_variance_scale(self, scale):
        self.variance_scale = float(scale)

    def _scale(self, t):
        if self.scale_mode == "rms":
            base = t.detach().square().mean(dim=-1, keepdim=True).sqrt()
        else:
            base = t.detach().abs().amax(dim=-1, keepdim=True)
        return (base * self.scale_multiplier).clamp_min(self.scale_floor)

    def moments(self, x):
        k = self.bitstream_length
        weight = self.weight.to(dtype=x.dtype)
        x_scale = self._scale(x)
        variance_weight = weight
        if self.outlier_fraction > 0:
            if self.outlier_mode == "rms":
                threshold = weight.detach().square().mean(dim=-1, keepdim=True).sqrt() * 1.2
            else:
                n_out = max(1, round(self.in_features * self.outlier_fraction))
                threshold = (
                    weight.detach().abs().topk(n_out, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
                )
            variance_weight = weight.clamp(-threshold, threshold)

        w_scale = self._scale(variance_weight)
        x_unit = (x / x_scale).clamp(-1, 1)
        w_unit = (variance_weight / w_scale).clamp(-1, 1)
        out_scale = x_scale * w_scale.squeeze(-1)

        mean = F.linear(x, weight, self.bias)
        x_energy = x_unit.square().mean(dim=-1, keepdim=True)
        w_energy = w_unit.square().sum(dim=-1)
        variance = ((self.in_features - x_energy * w_energy).clamp_min(0) * out_scale.square() / k)
        return mean, variance

    def forward(self, x):
        if self.detach_variance:
            with torch.no_grad():
                _, variance = self.moments(x)
            mean = F.linear(x, self.weight.to(dtype=x.dtype), self.bias)
        else:
            mean, variance = self.moments(x)
        if self.training and self.variance_scale > 0:
            std = (variance * self.variance_scale).clamp_min(1e-12).sqrt()
            if self.noise_model == "uniform":
                # Uniform(-a, a) with a = sqrt(3) * std has the same variance.
                z = (torch.rand_like(mean) * 2 - 1) * math.sqrt(3.0)
            else:
                z = torch.randn_like(mean)
            if self.noise_clip_sigma > 0:
                z = z.clamp(-self.noise_clip_sigma, self.noise_clip_sigma)
            if self.antithetic:
                # Average two independent draws: variance of the mean is halved.
                z = (z + torch.randn_like(mean)) * 0.5
            return mean + z * std
        if (not self.training) and self.eval_samples > 0:
            std = variance.clamp_min(1e-12).sqrt()
            acc = torch.zeros_like(mean)
            for _ in range(self.eval_samples):
                acc = acc + torch.randn_like(mean) * std
            return mean + acc / self.eval_samples
        return mean


def _get_blocks(model):
    """Return the list of transformer blocks across architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers  # Qwen2, Llama, SmolLM2
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h  # GPT-2
    raise TypeError(f"cannot find transformer blocks on {type(model)}")


class StochasticConv1D(nn.Module):
    """Stochastic linear for transformers' Conv1D layout (weight shape (in, out))."""

    def __init__(self, base, bitstream_length=64, outlier_fraction=0.5,
                 scale_mode="max", scale_multiplier=1.0):
        super().__init__()
        self.weight = nn.Parameter(base.weight.detach().clone())
        self.bias = nn.Parameter(base.bias.detach().clone()) if base.bias is not None else None
        self.nx, self.nf = self.weight.shape
        self.bitstream_length = int(bitstream_length)
        self.outlier_fraction = float(outlier_fraction)
        self.scale_mode = scale_mode
        self.scale_multiplier = float(scale_multiplier)
        self.scale_floor = 1e-4
        self.variance_scale = 1.0
        self.noise_clip_sigma = 0.0
        self.detach_variance = False
        self.eval_samples = 0
        self.noise_model = "gaussian"
        self.antithetic = False

    def set_variance_scale(self, s):
        self.variance_scale = float(s)

    def _scale(self, t, dim):
        if self.scale_mode == "rms":
            base = t.detach().square().mean(dim=dim, keepdim=True).sqrt()
        else:
            base = t.detach().abs().amax(dim=dim, keepdim=True)
        return (base * self.scale_multiplier).clamp_min(self.scale_floor)

    def moments(self, x):
        k = self.bitstream_length
        W = self.weight.to(dtype=x.dtype)
        x_scale = self._scale(x, -1)  # (..., 1) over in-features
        varW = W
        if self.outlier_fraction > 0:
            n_out = max(1, round(self.nx * self.outlier_fraction))
            thr = W.detach().abs().topk(n_out, dim=0, sorted=False).values.amin(dim=0, keepdim=True)
            varW = W.clamp(-thr, thr)
        w_scale = self._scale(varW, 0).squeeze(0)  # (nf,)
        x_unit = (x / x_scale).clamp(-1, 1)
        w_unit = (varW / w_scale).clamp(-1, 1)
        mean = F.linear(x, W.t(), self.bias)
        out_scale = x_scale * w_scale  # (..., nf)
        x_energy = x_unit.square().mean(dim=-1, keepdim=True)  # (..., 1)
        w_energy = w_unit.square().sum(dim=0)  # (nf,)
        variance = (self.nx - x_energy * w_energy).clamp_min(0) * out_scale.square() / k
        return mean, variance

    def forward(self, x):
        mean, variance = self.moments(x)
        if self.training and self.variance_scale > 0:
            std = (variance * self.variance_scale).clamp_min(1e-12).sqrt()
            z = torch.randn_like(mean)
            if self.antithetic:
                z = (z + torch.randn_like(mean)) * 0.5
            return mean + z * std
        return mean


class LoRALinear(nn.Module):
    """Minimal frozen-base LoRA wrapper: y = base(x) + B A x * alpha/r."""

    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scaling = alpha / r

    def forward(self, x):
        out = self.base(x)
        A = self.A.to(dtype=x.dtype)
        B = self.B.to(dtype=x.dtype)
        return out + (x @ A.t() @ B.t()) * self.scaling


def apply_lora(model, r=8, alpha=16):
    """Wrap attention/MLP projections with LoRA adapters (base frozen)."""
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    n = 0
    for layer in _get_blocks(model):
        for parent in (layer.self_attn, layer.mlp):
            for name in targets:
                if hasattr(parent, name):
                    mod = getattr(parent, name)
                    if not isinstance(mod, LoRALinear):
                        dev = next(mod.parameters()).device
                        dt = next(mod.parameters()).dtype
                        setattr(parent, name, LoRALinear(mod, r, alpha).to(dev, dt))
                        n += 1
    return n


@torch.no_grad()
def swap_mlp(
    model,
    mode,
    bitstream_length=64,
    outlier_fraction=0.2,
    initial_threshold=0.0,
    learnable_threshold=True,
    stochastic_stride=1,
    scale_mode="max",
    scale_multiplier=1.0,
    per_channel_threshold=False,
    stochastic_first_n=None,
    stochastic_last_n=None,
    stochastic_targets=("gate_proj", "up_proj"),
):
    """Rewrite every block's MLP in place according to ``mode``.

    mode:
      dense        - unchanged control
      relu         - dense control with silu replaced by a plain relu
      spike        - adaptive hard-threshold spike gate as the MLP activation
      spike_fixed  - spike gate with a frozen (non-learned) threshold
      stochastic   - gate_proj/up_proj become finite-bitstream stochastic linears
      both         - spike gate + stochastic input projections
    """
    from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

    mlp_types = [Qwen2MLP]
    try:
        from transformers.models.llama.modeling_llama import LlamaMLP

        mlp_types.append(LlamaMLP)
    except Exception:
        pass
    try:
        from transformers.models.gpt2.modeling_gpt2 import GPT2MLP

        mlp_types.append(GPT2MLP)
    except Exception:
        pass

    valid = {"dense", "relu", "spike", "spike_fixed", "stochastic", "both"}
    if mode not in valid:
        raise ValueError(f"unknown mode: {mode}")

    swapped = 0
    for idx, layer in enumerate(_get_blocks(model)):
        mlp = layer.mlp
        if not isinstance(mlp, tuple(mlp_types)):
            raise TypeError(f"unexpected MLP type: {type(mlp)}")
        # Architecture-agnostic: gated MLPs have gate_proj (Qwen/Llama) and
        # non-gated MLPs like GPT-2 have c_fc (a Conv1D). Find the input
        # projection and the activation attribute.
        first = next(mlp.parameters())
        dev, dt = first.device, first.dtype
        in_proj = mlp.gate_proj if hasattr(mlp, "gate_proj") else mlp.c_fc
        in_dim = (in_proj.out_features if hasattr(in_proj, "out_features")
                  else in_proj.weight.shape[1])
        act_attr = "act_fn" if hasattr(mlp, "act_fn") else "act"
        if mode == "relu":
            setattr(mlp, act_attr, nn.ReLU())
        if mode in ("spike", "both", "spike_fixed"):
            setattr(mlp, act_attr, AdaptiveSpikeSiLU(
                initial_threshold=initial_threshold,
                learnable=(learnable_threshold and mode != "spike_fixed"),
                dim=(in_dim if per_channel_threshold else None),
            ).to(dev, dt))
        n_layers = len(_get_blocks(model))
        use_stochastic = idx % stochastic_stride == 0
        if stochastic_first_n is not None:
            use_stochastic = idx < int(stochastic_first_n)
        if stochastic_last_n is not None:
            use_stochastic = idx >= n_layers - int(stochastic_last_n)
        if mode in ("stochastic", "both") and use_stochastic:
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
            for parent in (mlp, attn):
                if parent is None:
                    continue
                for name in stochastic_targets:
                    if not hasattr(parent, name):
                        continue
                    old = getattr(parent, name)
                    if isinstance(old, nn.Linear):
                        new = StochasticLinear(
                            old.in_features,
                            old.out_features,
                            bias=old.bias is not None,
                            bitstream_length=bitstream_length,
                            outlier_fraction=outlier_fraction,
                            scale_mode=scale_mode,
                            scale_multiplier=scale_multiplier,
                        ).to(old.weight.device, old.weight.dtype)
                        new.weight.copy_(old.weight)
                        if old.bias is not None:
                            new.bias.copy_(old.bias)
                    else:  # transformers Conv1D (GPT-2)
                        new = StochasticConv1D(
                            old,
                            bitstream_length=bitstream_length,
                            outlier_fraction=outlier_fraction,
                            scale_mode=scale_mode,
                            scale_multiplier=scale_multiplier,
                        ).to(old.weight.device, old.weight.dtype)
                    setattr(parent, name, new)
        swapped += 1
    return swapped
