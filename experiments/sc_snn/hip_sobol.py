"""Python ctypes wrapper for the native AMD gfx906 HIP HS-Sobol-SC kernel.

Provides `HipSobolLinear` — drop-in replacement for `nn.Linear` that executes
100% bit-exact literal K=32 / K=64 dual-rail Sobol-2D AND+popcount on AMD
Radeon VII (gfx906) using native 1-cycle `__popc` / `__popcll` (`v_bcnt_u32_b32`),
storing weights in 1 byte/weight (4x smaller than FP32, 2x smaller than FP16).
"""

import ctypes
import os
import torch
import torch.nn as nn

from experiments.sc_snn.ops import largest_pow2_divisor, make_2d_thresholds

_LIB_PATH = os.path.join(os.path.dirname(__file__), "kernels", "libsobol_hip.so")
_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        if not os.path.exists(_LIB_PATH):
            raise FileNotFoundError(
                f"Missing {_LIB_PATH}; compile with: "
                "hipcc --offload-arch=gfx906 -O3 -shared -fPIC experiments/sc_snn/kernels/sobol_hip.hip -o experiments/sc_snn/kernels/libsobol_hip.so"
            )
        lib = ctypes.CDLL(_LIB_PATH)
        lib.hip_pack_weights.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hip_sobol_linear.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hip_rank_int_linear.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hip_pack_w8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hip_w8a8_linear.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


def build_exact_rank_lut(t: torch.Tensor, K: int):
    """Given threshold tensor t of shape (K,) in (0, 1), return:
      - t_sorted: float32[K] ascending thresholds
      - lut: int32[K+1] (if K==32) or int64[K+1] (if K==64) where lut[r] has
             bit k=1 iff t[k] < t_sorted[r] (for r=0..K; lut[0]=0, lut[K]=all 1s).
    Guarantees 100% BIT-EXACT match with `(t[k] < |u|)` for every k=0..K-1!
    """
    t_cpu = t.detach().cpu().float()[:K]
    order = torch.argsort(t_cpu)
    t_sorted = t_cpu[order].contiguous()
    lut_list = [0]
    mask = 0
    for idx in order.tolist():
        mask |= (1 << idx)
        lut_list.append(mask)
    if K == 32:
        # Pack uint32 bits into int32 tensor (raw bit pattern identical in memory)
        import numpy as np
        lut = torch.from_numpy(np.array(lut_list, dtype=np.uint32).view(np.int32).copy())
    elif K == 64:
        import numpy as np
        lut = torch.from_numpy(np.array(lut_list, dtype=np.uint64).view(np.int64).copy())
    else:
        raise ValueError("HIP Sobol kernel supports K=32 or K=64")
    return t_sorted, lut


# Reusable scratch workspace to avoid per-call GPU allocations
_SCRATCH = {}


def _get_scratch(device, N, D, G, K):
    key = (device, K)
    buf = _SCRATCH.get(key)
    elem_dt = torch.int32 if K == 32 else torch.int64
    need_bits = N * D
    need_sc = N * G
    if buf is None or buf[0].numel() < need_bits or buf[2].numel() < need_sc:
        sz_b = max(need_bits, buf[0].numel() if buf else 0)
        sz_s = max(need_sc, buf[2].numel() if buf else 0)
        xp = torch.empty(sz_b, dtype=elem_dt, device=device)
        xn = torch.empty(sz_b, dtype=elem_dt, device=device)
        xs = torch.empty(sz_s, dtype=torch.float32, device=device)
        _SCRATCH[key] = (xp, xn, xs)
    return _SCRATCH[key]


class HipSobolLinear(nn.Module):
    """Native gfx906 HIP HS-Sobol-SC Linear (K=32 or K=64, 1 byte/weight!)."""

    def __init__(self, base_linear: nn.Linear, K: int = 32, block_size: int = 128,
                 rotate: bool = True, seed: int = 42):
        super().__init__()
        assert K in (32, 64), f"HipSobolLinear supports K in (32, 64), got {K}"
        W = base_linear.weight.detach().contiguous()
        self.out_features, self.in_features = W.shape
        self.K = K
        self.rotate = bool(rotate)
        bs = largest_pow2_divisor(self.in_features, min(block_size, 128))
        assert bs in (64, 128), f"in_features={self.in_features} must divide by 64 or 128 (got bs={bs})"
        self.block_size = bs
        self.G = self.in_features // bs
        self.out_dtype = W.dtype
        assert W.dtype in (torch.float16, torch.float32)

        dev = W.device
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.detach().contiguous())
        else:
            self.bias = None

        g = torch.Generator().manual_seed(seed + self.in_features * 13 + self.out_features)
        sign = (torch.randint(0, 2, (self.in_features,), generator=g).float() * 2.0 - 1.0).to(dev)
        self.register_buffer("sign", sign)

        t1, t2 = make_2d_thresholds("sobol_prefix", max(K, 64), seed=seed, max_K=64, device="cpu")
        t1_sorted, lut_x = build_exact_rank_lut(t1, K)
        t2_sorted, lut_w = build_exact_rank_lut(t2, K)
        self.register_buffer("t1_sorted", t1_sorted.to(dev))
        self.register_buffer("lut_x", lut_x.to(dev))
        self.register_buffer("lut_w", lut_w.to(dev))

        # Pack weights on GPU into 1-byte W_codes + float32 W_scales (frees original FP weights!)
        W_codes = torch.empty((self.out_features, self.in_features), dtype=torch.uint8, device=dev)
        W_scales = torch.empty((self.out_features, self.G), dtype=torch.float32, device=dev)
        t2_s_dev = t2_sorted.to(dev)
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        lib.hip_pack_weights(
            ctypes.c_void_p(W.data_ptr()),
            ctypes.c_void_p(self.sign.data_ptr()),
            ctypes.c_void_p(t2_s_dev.data_ptr()),
            ctypes.c_void_p(W_codes.data_ptr()),
            ctypes.c_void_p(W_scales.data_ptr()),
            self.out_features, self.in_features, self.block_size, self.K,
            int(self.rotate), int(W.dtype == torch.float16), stream,
        )
        self.register_buffer("W_codes", W_codes)
        self.register_buffer("W_scales", W_scales)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        X = x.reshape(-1, self.in_features).contiguous()
        N = X.shape[0]
        is_fp16 = int(X.dtype == torch.float16)
        assert X.dtype in (torch.float16, torch.float32)

        Y = torch.empty((N, self.out_features), dtype=X.dtype, device=X.device)
        xp, xn, xs = _get_scratch(X.device, N, self.in_features, self.G, self.K)
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(X.device).cuda_stream)
        b_ptr = ctypes.c_void_p(self.bias.data_ptr()) if self.bias is not None else ctypes.c_void_p(0)

        lib.hip_sobol_linear(
            ctypes.c_void_p(X.data_ptr()),
            ctypes.c_void_p(self.sign.data_ptr()),
            ctypes.c_void_p(self.t1_sorted.data_ptr()),
            ctypes.c_void_p(self.lut_x.data_ptr()),
            ctypes.c_void_p(self.lut_w.data_ptr()),
            ctypes.c_void_p(self.W_codes.data_ptr()),
            ctypes.c_void_p(self.W_scales.data_ptr()),
            b_ptr,
            ctypes.c_void_p(xp.data_ptr()),
            ctypes.c_void_p(xn.data_ptr()),
            ctypes.c_void_p(xs.data_ptr()),
            ctypes.c_void_p(Y.data_ptr()),
            N, self.out_features, self.in_features, self.block_size, self.K,
            int(self.rotate), is_fp16, stream,
        )
        return Y.reshape(*orig_shape[:-1], self.out_features)


_SCRATCH_I8 = {}


def _get_scratch_i8(device, N, D, G):
    buf = _SCRATCH_I8.get(device)
    need_q = N * D
    need_s = N * G
    if buf is None or buf[0].numel() < need_q or buf[1].numel() < need_s:
        xq = torch.empty(max(need_q, buf[0].numel() if buf else 0), dtype=torch.int8, device=device)
        xs = torch.empty(max(need_s, buf[1].numel() if buf else 0), dtype=torch.float32, device=device)
        _SCRATCH_I8[device] = (xq, xs)
    return _SCRATCH_I8[device]


class HipRankIntLinear(HipSobolLinear):
    """Exact same-code integer control: identical 1-byte W_codes, Sobol ranks, FWHT, and
    group-128 scales as HipSobolLinear, replacing ONLY AND+popcount with exact r_x * r_w."""

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        X = x.reshape(-1, self.in_features).contiguous()
        N = X.shape[0]
        is_fp16 = int(X.dtype == torch.float16)
        Y = torch.empty((N, self.out_features), dtype=X.dtype, device=X.device)
        xq, xs = _get_scratch_i8(X.device, N, self.in_features, self.G)
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(X.device).cuda_stream)
        b_ptr = ctypes.c_void_p(self.bias.data_ptr()) if self.bias is not None else ctypes.c_void_p(0)
        lib.hip_rank_int_linear(
            ctypes.c_void_p(X.data_ptr()),
            ctypes.c_void_p(self.sign.data_ptr()),
            ctypes.c_void_p(self.t1_sorted.data_ptr()),
            ctypes.c_void_p(self.W_codes.data_ptr()),
            ctypes.c_void_p(self.W_scales.data_ptr()),
            b_ptr,
            ctypes.c_void_p(xq.data_ptr()),
            ctypes.c_void_p(xs.data_ptr()),
            ctypes.c_void_p(Y.data_ptr()),
            N, self.out_features, self.in_features, self.block_size, self.K,
            int(self.rotate), is_fp16, stream,
        )
        return Y.reshape(*orig_shape[:-1], self.out_features)


class HipW8A8Linear(nn.Module):
    """Uniform Hadamard W8A8 INT8 linear in the exact same 1-byte/weight HIP harness."""

    def __init__(self, base_linear: nn.Linear, block_size: int = 128, rotate: bool = True, seed: int = 42):
        super().__init__()
        W = base_linear.weight.detach().contiguous()
        self.out_features, self.in_features = W.shape
        self.rotate = bool(rotate)
        bs = largest_pow2_divisor(self.in_features, min(block_size, 128))
        assert bs in (64, 128)
        self.block_size = bs
        self.G = self.in_features // bs
        dev = W.device
        if base_linear.bias is not None:
            self.register_buffer("bias", base_linear.bias.detach().contiguous())
        else:
            self.bias = None
        g = torch.Generator().manual_seed(seed + self.in_features * 13 + self.out_features)
        sign = (torch.randint(0, 2, (self.in_features,), generator=g).float() * 2.0 - 1.0).to(dev)
        self.register_buffer("sign", sign)

        W_q = torch.empty((self.out_features, self.in_features), dtype=torch.int8, device=dev)
        W_scales = torch.empty((self.out_features, self.G), dtype=torch.float32, device=dev)
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        lib.hip_pack_w8(
            ctypes.c_void_p(W.data_ptr()),
            ctypes.c_void_p(self.sign.data_ptr()),
            ctypes.c_void_p(W_q.data_ptr()),
            ctypes.c_void_p(W_scales.data_ptr()),
            self.out_features, self.in_features, self.block_size,
            int(self.rotate), int(W.dtype == torch.float16), stream,
        )
        self.register_buffer("W_q", W_q)
        self.register_buffer("W_scales", W_scales)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        X = x.reshape(-1, self.in_features).contiguous()
        N = X.shape[0]
        is_fp16 = int(X.dtype == torch.float16)
        Y = torch.empty((N, self.out_features), dtype=X.dtype, device=X.device)
        xq, xs = _get_scratch_i8(X.device, N, self.in_features, self.G)
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(X.device).cuda_stream)
        b_ptr = ctypes.c_void_p(self.bias.data_ptr()) if self.bias is not None else ctypes.c_void_p(0)
        lib.hip_w8a8_linear(
            ctypes.c_void_p(X.data_ptr()),
            ctypes.c_void_p(self.sign.data_ptr()),
            ctypes.c_void_p(self.W_q.data_ptr()),
            ctypes.c_void_p(self.W_scales.data_ptr()),
            b_ptr,
            ctypes.c_void_p(xq.data_ptr()),
            ctypes.c_void_p(xs.data_ptr()),
            ctypes.c_void_p(Y.data_ptr()),
            N, self.out_features, self.in_features, self.block_size,
            int(self.rotate), is_fp16, stream,
        )
        return Y.reshape(*orig_shape[:-1], self.out_features)
