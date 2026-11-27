"""Core hardware-honest Stochastic Computing and Bi-Spiking operators.

Implements:
1. Block-diagonal Fast Walsh-Hadamard Transform (FWHT) — O(d log B) add/sub,
   algebraically exact, zero extra parameters, eliminates LLM outlier channels.
2. Extensible 2D Sobol / Hammersley / Halton / Bernoulli bitstreams with
   Sign-Magnitude Unipolar Dual-Rail (ON/OFF) encoding — literal bit-plane
   AND + popcount execution with ZERO hidden FP outlier lanes.
3. Hardware-honest clipped-RMS Bernoulli SC (with explicit, accounted FP
   outlier lane budget) for auditing hidden-FP-lane surrogates.
4. Standard Hadamard-rotated WbAb integer quantization baselines (W3A3..W8A8).
5. Two-sided Magnitude Bi-Spiking SwiGLU / GELU activations (learnable
   threshold STE and exact top-k STE) preserving negative-lobe signal.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def block_fwht(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Normalized orthogonal block-diagonal Fast Walsh-Hadamard Transform."""
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % block_size == 0, f"dim {d} not divisible by block_size {block_size}"
    h = x.reshape(-1, d // block_size, block_size)
    step = 1
    while step < block_size:
        h = h.view(-1, d // block_size, block_size // (2 * step), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack([a + b, a - b], dim=-2).reshape(-1, d // block_size, block_size)
        step *= 2
    return (h * (1.0 / math.sqrt(block_size))).reshape(orig_shape)


def largest_pow2_divisor(n: int, max_block: int = 128) -> int:
    bs = max_block
    while bs > 1 and (n % bs != 0):
        bs //= 2
    return bs


def _bit_reverse(k: int, bits: int) -> int:
    r = 0
    for _ in range(bits):
        r = (r << 1) | (k & 1)
        k >>= 1
    return r


def make_2d_thresholds(kind: str, K: int, seed: int = 42, max_K: int = 64, device="cpu"):
    """Return 2D threshold sequences (t1, t2) of shape (K,) in (0, 1)."""
    if kind == "sobol_prefix":
        draw_k = max(K, max_K)
        eng = torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
        pts = eng.draw(draw_k)[:K]
        return pts[:, 0].to(device), pts[:, 1].to(device)
    if kind == "sobol_centered":
        eng = torch.quasirandom.SobolEngine(dimension=2, scramble=False)
        pts = eng.draw(K) + 0.5 / K
        return pts[:, 0].to(device), pts[:, 1].to(device)
    if kind == "hammersley":
        bits = int(round(math.log2(K)))
        assert (1 << bits) == K, "hammersley requires power-of-2 K"
        t1 = torch.tensor([(k + 0.5) / K for k in range(K)], dtype=torch.float32)
        t2 = torch.tensor([(_bit_reverse(k, bits) + 0.5) / K for k in range(K)], dtype=torch.float32)
        return t1.to(device), t2.to(device)
    if kind == "halton":
        def _vdc(n, base):
            v, denom = 0.0, 1.0
            while n > 0:
                denom *= base
                v += (n % base) / denom
                n //= base
            return v
        t1 = torch.tensor([_vdc(k + 1, 2) for k in range(K)], dtype=torch.float32)
        t2 = torch.tensor([_vdc(k + 1, 3) for k in range(K)], dtype=torch.float32)
        return t1.to(device), t2.to(device)
    raise ValueError(f"Unknown 2D threshold kind: {kind}")


class LiteralSCLinear(nn.Module):
    """Hardware-honest literal bitstream SC or matched-quantization Linear.

    Supports both zero-shot evaluation and STE fine-tuning through the exact
    literal bit-plane AND/XNOR + popcount forward pass (no Gaussian surrogate).

    Modes:
      - 'h_sobol_sm'      : Block-Hadamard + Sign-Mag Unipolar extensible Sobol-2D
      - 'sobol_sm'        : Unrotated Sign-Mag Unipolar Sobol-2D (sparsity-preserving!)
      - 'h_hammersley_sm' : Block-Hadamard + Sign-Mag Hammersley-2D
      - 'h_bern_sm'       : Block-Hadamard + Sign-Mag Bernoulli
      - 'bern_sm'         : Unrotated Sign-Mag Bernoulli
      - 'h_bern_bipolar'  : Block-Hadamard + Bipolar Bernoulli
      - 'bern_bipolar'    : Unrotated Bipolar Bernoulli
      - 'honest_rms_bipolar': Unrotated Bipolar Bernoulli with HONEST RMS clipping
                              and explicit sparse FP outlier lane (outlier_frac).
      - 'h_int4', 'h_int5', 'h_int6', 'h_int8' : Hadamard-rotated symmetric WbAb
      - 'int4', 'int8'    : Unrotated symmetric WbAb
    """

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        mode: str = "h_sobol_sm",
        K: int = 32,
        block_size: int = 128,
        group_scale: bool = True,
        rms_c: float = 0.0,
        outlier_frac: float = 0.0,
        seed: int = 42,
        trainable: bool = False,
    ):
        super().__init__()
        out_features, in_features = weight.shape
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.K = int(K)
        self.block_size = largest_pow2_divisor(in_features, block_size)
        self.group_scale = bool(group_scale)
        self.rms_c = float(rms_c)
        self.outlier_frac = float(outlier_frac)
        self.rotate = mode.startswith("h_")
        self.trainable = bool(trainable)

        if trainable:
            self.weight = nn.Parameter(weight.detach().clone())
            self.bias = nn.Parameter(bias.detach().clone()) if bias is not None else None
        else:
            self.weight = None
            self.register_buffer("bias", bias.detach().clone() if bias is not None else None)

        g = torch.Generator().manual_seed(seed + in_features * 13 + out_features)
        sign = (torch.randint(0, 2, (in_features,), generator=g).float() * 2.0 - 1.0).to(weight.device)
        self.register_buffer("sign", sign)

        if "sobol" in mode:
            t1, t2 = make_2d_thresholds("sobol_prefix", max(K, 64), seed=seed, max_K=max(K, 64), device=weight.device)
            self.register_buffer("t1", t1)
            self.register_buffer("t2", t2)
        elif "hammersley" in mode:
            t1, t2 = make_2d_thresholds("hammersley", K, seed=seed, device=weight.device)
            self.register_buffer("t1", t1)
            self.register_buffer("t2", t2)
        else:
            self.t1 = None
            self.t2 = None

        # Pre-cache rotated weights when frozen for low-VRAM fast evaluation
        self._cached_w = None
        if not trainable:
            self._cached_w = self._encode_weight(weight.detach())

        # Optional activity tracking (for energy / switching analysis)
        self.track_activity = False
        self.bit_ones_x = 0.0
        self.bit_ones_w = 0.0
        self.bit_ands = 0.0
        self.bit_total = 0.0

    @classmethod
    def from_linear(cls, mod: nn.Module, **kwargs):
        if hasattr(mod, "weight") and isinstance(mod, nn.Linear):
            return cls(mod.weight, mod.bias, **kwargs)
        # HuggingFace GPT-2 Conv1D has weight shape (in, out)
        if hasattr(mod, "weight") and mod.weight.ndim == 2:
            return cls(mod.weight.t().contiguous(), getattr(mod, "bias", None), **kwargs)
        raise TypeError(f"Unsupported linear module: {type(mod)}")

    def _scale(self, t: torch.Tensor) -> torch.Tensor:
        if self.rms_c > 0:
            s = t.square().mean(dim=-1, keepdim=True).sqrt() * self.rms_c
        else:
            s = t.abs().amax(dim=-1, keepdim=True)
        return s.clamp_min(1e-8)

    @torch.no_grad()
    def _encode_weight(self, W: torch.Tensor):
        orig_dt = W.dtype
        Wf = W.float()
        O, D = Wf.shape
        W_rot = block_fwht(Wf * self.sign.float(), self.block_size) if self.rotate else Wf

        # Explicit sparse FP outlier lane (only when outlier_frac > 0)
        W_excess = None
        W_bulk = W_rot
        if self.outlier_frac > 0:
            n_out = max(1, round(D * self.outlier_frac))
            thr = W_rot.abs().topk(n_out, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
            W_bulk = W_rot.clamp(-thr, thr)
            W_excess = (W_rot - W_bulk).to(orig_dt)

        if self.group_scale:
            G = D // self.block_size
            Wg = W_bulk.view(O, G, self.block_size)
            ws = self._scale(Wg)  # (O, G, 1)
            wu = (Wg / ws).clamp(-1.0, 1.0).view(O, D)
            return wu.to(orig_dt), ws.squeeze(-1).to(orig_dt), W_excess
        else:
            ws = self._scale(W_bulk)  # (O, 1)
            wu = (W_bulk / ws).clamp(-1.0, 1.0)
            return wu.to(orig_dt), ws.squeeze(-1).to(orig_dt), W_excess

    @torch.no_grad()
    def _build_weight_cache(self):
        self._cached_w = self._encode_weight(self.weight.data)

    @torch.no_grad()
    def _literal_forward(self, X: torch.Tensor, W: torch.Tensor | None) -> torch.Tensor:
        orig_dt = X.dtype
        N, D = X.shape
        O = self.out_features
        Xf = X.float()
        Xr = block_fwht(Xf * self.sign.float(), self.block_size) if self.rotate else Xf

        if self._cached_w is not None and not self.trainable:
            wu, ws, W_excess = self._cached_w
        else:
            wu, ws, W_excess = self._encode_weight(W)

        if self.group_scale:
            G = D // self.block_size
            Xg = Xr.view(N, G, self.block_size)
            xs = self._scale(Xg)
            xu = (Xg / xs).clamp(-1.0, 1.0).view(N, D)
            xs_e = xs.expand(N, G, self.block_size).reshape(N, D).to(orig_dt)
            ws_e = ws.unsqueeze(-1).expand(O, G, self.block_size).reshape(O, D).to(orig_dt)
        else:
            xs = self._scale(Xr)
            xu = (Xr / xs).clamp(-1.0, 1.0)
            xs_e = xs.to(orig_dt)  # (N, 1)
            ws_e = ws.to(orig_dt)  # (O,)

        xu_d = xu.to(orig_dt)
        wu_d = wu.to(orig_dt)

        # Quantization baselines (WbAb symmetric)
        if "int" in self.mode:
            bits = int(self.mode.split("int")[-1])
            qmax = float((1 << (bits - 1)) - 1)
            xq = (torch.round(xu_d * qmax).clamp(-qmax, qmax) / qmax).to(orig_dt)
            wq = (torch.round(wu_d * qmax).clamp(-qmax, qmax) / qmax).to(orig_dt)
            if self.group_scale:
                out = F.linear(xq * xs_e, wq * ws_e, None)
            else:
                out = F.linear(xq, wq) * (xs_e * ws_e.unsqueeze(0))
            if W_excess is not None:
                out = out + F.linear(Xr.to(orig_dt), W_excess.to(orig_dt))
            if self.bias is not None:
                out = out + self.bias.to(orig_dt)
            return out

        # Literal K-bit stochastic / low-discrepancy AND/XNOR + popcount
        acc = torch.zeros((N, O), device=X.device, dtype=torch.float32)
        is_sm = self.mode.endswith("_sm")
        is_det = self.t1 is not None
        K = self.K

        if is_sm:
            xu_abs, xu_sgn = xu.abs(), xu.sign().to(orig_dt)
            wu_abs, wu_sgn = wu_d.float().abs(), wu_d.sign().to(orig_dt)
        else:
            px = (1.0 + xu) * 0.5
            pw = (1.0 + wu_d.float()) * 0.5

        for k in range(K):
            if is_sm:
                if is_det:
                    bx_bit = (self.t1[k] < xu_abs)
                    bw_bit = (self.t2[k] < wu_abs)
                else:
                    bx_bit = (torch.rand_like(xu_abs) < xu_abs)
                    bw_bit = (torch.rand_like(wu_abs) < wu_abs)
                if self.track_activity:
                    self.bit_ones_x += float(bx_bit.float().mean().item())
                    self.bit_ones_w += float(bw_bit.float().mean().item())
                    self.bit_total += 1.0
                bx = bx_bit.to(orig_dt) * xu_sgn
                bw = bw_bit.to(orig_dt) * wu_sgn
            else:
                if is_det:
                    bx_bit = (self.t1[k] < px)
                    bw_bit = (self.t2[k] < pw)
                else:
                    bx_bit = (torch.rand_like(px) < px)
                    bw_bit = (torch.rand_like(pw) < pw)
                if self.track_activity:
                    self.bit_ones_x += float(bx_bit.float().mean().item())
                    self.bit_ones_w += float(bw_bit.float().mean().item())
                    self.bit_total += 1.0
                bx = bx_bit.to(orig_dt) * 2.0 - 1.0
                bw = bw_bit.to(orig_dt) * 2.0 - 1.0

            if self.group_scale:
                acc.add_(torch.mm(bx * xs_e, (bw * ws_e).t()).float())
            else:
                acc.add_(torch.mm(bx, bw.t()).float())

        acc.div_(K)
        if not self.group_scale:
            acc.mul_(xs_e.float() * ws_e.float().unsqueeze(0))

        # Explicit sparse FP outlier excess (ONLY for weight outliers; activation
        # clipping bias is NOT hidden!)
        if W_excess is not None:
            x_for_excess = (xu_d * xs_e) if (self.rms_c > 0 and self.mode == "honest_rms_bipolar") else Xr.to(orig_dt)
            acc = acc + F.linear(x_for_excess, W_excess.to(orig_dt)).float()

        out = acc.to(orig_dt)
        if self.bias is not None:
            out = out + self.bias.to(orig_dt)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        X = x.reshape(-1, self.in_features)
        sc_out = self._literal_forward(X.detach(), self.weight.detach() if self.weight is not None else None)
        if self.training and self.trainable:
            exact = F.linear(X, self.weight, self.bias)
            out = exact + (sc_out - exact).detach()
        else:
            out = sc_out
        return out.reshape(*orig_shape[:-1], self.out_features)


class BiSpikingMLPWrapper(nn.Module):
    """Wraps a SwiGLU (Qwen/Llama/SmolLM) or GELU (GPT-2) MLP with two-sided
    magnitude bi-spiking (or one-sided ReLU-like spiking control).

    For SwiGLU:
      h = silu(gate_proj(x)) * up_proj(x)
      - 'one_sided'      : mask = (gate >= tau)
      - 'two_sided_prod' : mask = (|h| >= tau), learnable tau via sigmoid STE
      - 'topk_prod'      : exact per-token top-(1-sparsity) by |h|, STE
    """

    def __init__(
        self,
        mlp: nn.Module,
        kind: str = "two_sided_prod",
        tau: float = 0.15,
        target_sparsity: float = 0.80,
        learnable: bool = True,
        slope: float = 16.0,
        per_channel: bool = False,
    ):
        super().__init__()
        self.mlp = mlp
        self.kind = kind
        self.target_sparsity = float(target_sparsity)
        self.slope = float(slope)
        self.is_swiglu = hasattr(mlp, "gate_proj")

        if self.is_swiglu:
            inter_dim = mlp.gate_proj.out_features
            ref_t = mlp.gate_proj.weight if getattr(mlp.gate_proj, "weight", None) is not None else next(mlp.gate_proj.buffers())
            dev, dt = ref_t.device, (ref_t.dtype if ref_t.is_floating_point() else torch.float32)
        else:
            inter_dim = mlp.c_fc.weight.shape[1] if hasattr(mlp.c_fc, "nf") else mlp.c_fc.out_features
            ref_t = mlp.c_fc.weight if getattr(mlp.c_fc, "weight", None) is not None else next(mlp.c_fc.buffers())
            dev, dt = ref_t.device, (ref_t.dtype if ref_t.is_floating_point() else torch.float32)

        if per_channel:
            self.tau_param = nn.Parameter(torch.full((inter_dim,), float(tau), device=dev, dtype=dt))
        else:
            self.tau_param = nn.Parameter(torch.tensor(float(tau), device=dev, dtype=dt))
        if not learnable or kind == "topk_prod":
            self.tau_param.requires_grad_(False)

        self.track_sparsity = False
        self._zeros = 0
        self._total = 0
        self.last_l1 = None
        self.track_l1 = False

    def reset_sparsity(self):
        self._zeros = 0
        self._total = 0

    @property
    def sparsity(self) -> float:
        return (self._zeros / self._total) if self._total > 0 else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_swiglu:
            g = self.mlp.gate_proj(x)
            u = self.mlp.up_proj(x)
            a = F.silu(g)
            if self.kind == "one_sided":
                t = self.tau_param.to(dtype=g.dtype)
                hard = (g >= t).to(g.dtype)
                soft = torch.sigmoid((g - t) * self.slope)
                mask = hard + soft - soft.detach()
                h = (a * mask) * u
            elif self.kind == "two_sided_prod":
                prod = a * u
                t = self.tau_param.abs().to(dtype=prod.dtype)
                mag = prod.abs()
                hard = (mag >= t).to(prod.dtype)
                soft = torch.sigmoid((mag - t) * self.slope)
                mask = hard + soft - soft.detach()
                h = prod * mask
            elif self.kind == "topk_prod":
                prod = a * u
                k = max(1, int(round(prod.shape[-1] * (1.0 - self.target_sparsity))))
                thr = prod.detach().abs().topk(k, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
                mask = (prod.abs() >= thr).to(prod.dtype)
                # Straight-through: active channels pass exact gradient, inactive zeroed
                h = prod * mask
            else:
                raise ValueError(f"Unknown bi-spiking kind: {self.kind}")
            if self.track_sparsity:
                with torch.no_grad():
                    self._zeros += int((mask == 0).sum().item())
                    self._total += mask.numel()
            if self.track_l1:
                self.last_l1 = h.abs().mean()
            return self.mlp.down_proj(h)
        else:
            # GPT-2 style (c_fc -> act -> c_proj)
            g = self.mlp.c_fc(x)
            a = self.mlp.act(g)
            if self.kind == "one_sided":
                t = self.tau_param.to(dtype=g.dtype)
                hard = (g >= t).to(g.dtype)
                soft = torch.sigmoid((g - t) * self.slope)
                mask = hard + soft - soft.detach()
                h = a * mask
            elif self.kind == "two_sided_prod":
                t = self.tau_param.abs().to(dtype=a.dtype)
                mag = a.abs()
                hard = (mag >= t).to(a.dtype)
                soft = torch.sigmoid((mag - t) * self.slope)
                mask = hard + soft - soft.detach()
                h = a * mask
            elif self.kind == "topk_prod":
                k = max(1, int(round(a.shape[-1] * (1.0 - self.target_sparsity))))
                thr = a.detach().abs().topk(k, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
                mask = (a.abs() >= thr).to(a.dtype)
                h = a * mask
            else:
                raise ValueError(f"Unknown bi-spiking kind: {self.kind}")
            if self.track_sparsity:
                with torch.no_grad():
                    self._zeros += int((mask == 0).sum().item())
                    self._total += mask.numel()
            if self.track_l1:
                self.last_l1 = h.abs().mean()
            out = self.mlp.c_proj(h)
            return self.mlp.dropout(out) if hasattr(self.mlp, "dropout") else out


def get_transformer_blocks(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise TypeError(f"Cannot locate transformer blocks on {type(model)}")


def replace_linears_with_sc(
    model,
    mode: str = "h_sobol_sm",
    K: int = 32,
    scope: str = "mlp",  # 'mlp', 'all', 'attn', 'mlp_gate_up'
    block_size: int = 128,
    group_scale: bool = True,
    rms_c: float = 0.0,
    outlier_frac: float = 0.0,
    trainable: bool = False,
    mixed_k_fn=None,
    down_rotate: bool = True,
):
    """Replace target Linear/Conv1D modules in transformer blocks with LiteralSCLinear."""
    blocks = get_transformer_blocks(model)
    n_blocks = len(blocks)
    replaced = 0
    for i, layer in enumerate(blocks):
        mlp = layer.mlp
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)

        targets = []
        if scope in ("mlp", "all", "mlp_gate_up"):
            if hasattr(mlp, "gate_proj"):
                targets.append((mlp, "gate_proj", True))
                targets.append((mlp, "up_proj", True))
                if scope != "mlp_gate_up":
                    targets.append((mlp, "down_proj", down_rotate))
            elif hasattr(mlp, "c_fc"):
                targets.append((mlp, "c_fc", True))
                if scope != "mlp_gate_up":
                    targets.append((mlp, "c_proj", down_rotate))
        if scope in ("attn", "all") and attn is not None:
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "c_attn", "c_proj"):
                if hasattr(attn, name):
                    targets.append((attn, name, True))

        for j, (parent, name, use_rot) in enumerate(targets):
            old = getattr(parent, name)
            eff_mode = mode
            if not use_rot and eff_mode.startswith("h_"):
                eff_mode = eff_mode[2:]
            k_layer = mixed_k_fn(i, n_blocks, name) if mixed_k_fn is not None else K
            new = LiteralSCLinear.from_linear(
                old,
                mode=eff_mode,
                K=k_layer,
                block_size=block_size,
                group_scale=group_scale,
                rms_c=rms_c,
                outlier_frac=outlier_frac,
                seed=42 + i * 17 + j,
                trainable=trainable,
            )
            setattr(parent, name, new)
            replaced += 1
    return replaced
