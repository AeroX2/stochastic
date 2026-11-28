"""Python wrapper for Ultra-High-Bandwidth Hadamard Sign-Factored Gaussian VQ (SF-2D-64 & SF-4D-256),
fair bit-matched & kernel-matched scalar controls (H-W4A16-SYM, H-W4A16-ASYM, Q4_0), and
zero-overhead HIP-Graph full-model decode primitives on AMD Radeon VII (gfx906).
"""

import ctypes
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.sc_snn.ops import block_fwht

_LIB_PATH = os.path.join(os.path.dirname(__file__), "kernels", "libsfvq_hip.so")
_CB_PATH = os.path.join(os.path.dirname(__file__), "codebooks", "universal_gaussian_vq.pt")
_LIB = None
_CBS = None
_CB_DEV_CACHE = {}
_SCRATCH_X = {}


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_LIB_PATH)
        vp = ctypes.c_void_p
        ci = ctypes.c_int
        cf = ctypes.c_float
        lib.hip_fwht128_fp16.argtypes = [vp, vp, vp, ci, ci, vp]
        lib.hip_rmsnorm_fwht128_n1.argtypes = [vp, vp, vp, vp, vp, ci, cf, vp]
        lib.hip_sf2d_linear.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
        lib.hip_sf2d_linear_g.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, vp]
        lib.hip_sf2d_gate_up_silu_n1.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
        lib.hip_w4a16_linear.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
        lib.hip_w4a16_gate_up_silu_n1.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, vp]
        lib.hip_sf4d_linear.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
        lib.hip_w8a16_gemv_n1.argtypes = [vp, vp, vp, vp, ci, ci, vp]
        lib.hip_fp16_gemv_n1.argtypes = [vp, vp, vp, ci, ci, vp]
        lib.hip_qwen2_rope_kv_gqa_n1.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, cf, vp]
        lib.hip_residual_add_fp16.argtypes = [vp, vp, ci, vp]
        lib.hip_argmax_and_step.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, vp]
        _LIB = lib
    return _LIB


def get_codebooks():
    global _CBS
    if _CBS is None:
        _CBS = torch.load(_CB_PATH, map_location="cpu")
    return _CBS


def get_device_codebooks(device):
    if device not in _CB_DEV_CACHE:
        cbs = get_codebooks()
        # Expand SF-2D-64 (64 positive pairs) into 256 signed half2 uint32 entries (1 KB)
        # Put sign bits in LOW 2 bits: code = (idx << 2) | (s1 << 1) | s0
        c2_pos = cbs["sf2d_64"].float().numpy()  # (64, 2)
        cb256 = np.zeros((256, 2), dtype=np.float16)
        for idx in range(64):
            for s1 in (0, 1):
                for s0 in (0, 1):
                    code = (idx << 2) | (s1 << 1) | s0
                    cb256[code, 0] = (-c2_pos[idx, 0]) if s0 else c2_pos[idx, 0]
                    cb256[code, 1] = (-c2_pos[idx, 1]) if s1 else c2_pos[idx, 1]
        cb256_u32 = torch.from_numpy(cb256.view(np.int32).reshape(256).copy()).to(device)

        # Pack SF-4D-256 (256 positive quads) into 256 uint64 entries (2 KB)
        c4_pos = cbs["sf4d_256"].float().numpy().astype(np.float16)  # (256, 4)
        cb4_u64 = torch.from_numpy(c4_pos.view(np.int64).reshape(256).copy()).to(device)

        # Pack uniform symmetric 4-bit [-7..+7] x [-7..+7] into identical 256-entry half2 LUT (1 KB)
        # Gives a 100% kernel-matched, bit-matched scalar INT4 control!
        cb_w4sym = np.zeros((256, 2), dtype=np.float16)
        for lo in range(16):
            for hi in range(16):
                code = (hi << 4) | lo
                cb_w4sym[code, 0] = float(lo - 8)
                cb_w4sym[code, 1] = float(hi - 8)
        cb_w4sym_u32 = torch.from_numpy(cb_w4sym.view(np.int32).reshape(256).copy()).to(device)

        # Pack 16-level optimal 1D Gaussian Lloyd-Max scalar codebook (Max 1960, exact N(0,1) 4-bit scalar!)
        # Gives the strongest possible separable 1D Gaussian scalar control (H-NF4+LS) inside the EXACT SAME 1 KB LUT kernel!
        lloyd16 = np.array([
            -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284,
             0.1284,  0.3880,  0.6568,  0.9423,  1.2562,  1.6180,  2.0690,  2.7326,
        ], dtype=np.float32)
        cb_nf4 = np.zeros((256, 2), dtype=np.float16)
        for lo in range(16):
            for hi in range(16):
                code = (hi << 4) | lo
                cb_nf4[code, 0] = lloyd16[lo]
                cb_nf4[code, 1] = lloyd16[hi]
        cb_nf4_u32 = torch.from_numpy(cb_nf4.view(np.int32).reshape(256).copy()).to(device)

        _CB_DEV_CACHE[device] = {
            "sf2d_pos": cbs["sf2d_64"].to(device=device, dtype=torch.float32),
            "sf2d_u32": cb256_u32,
            "w4sym_u32": cb_w4sym_u32,
            "nf4_levels": torch.from_numpy(lloyd16).to(device=device, dtype=torch.float32),
            "nf4_u32": cb_nf4_u32,
            "sf4d_pos": cbs["sf4d_256"].to(device=device, dtype=torch.float32),
            "sf4d_u64": cb4_u64,
        }
    return _CB_DEV_CACHE[device]


def _get_xrot_buf(device, need):
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    buf = _SCRATCH_X.get(key)
    if buf is None or buf.numel() < need:
        buf = torch.empty(max(need, buf.numel() if buf is not None else 0), dtype=torch.float16, device=device)
        _SCRATCH_X[key] = buf
    return buf


def _make_sign(D, seed, device):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (D,), generator=g).float() * 2.0 - 1.0).to(device=device, dtype=torch.float16)


def _pack_sf2d_matrix(W_fp: torch.Tensor, c2_pos: torch.Tensor, group_size: int = 128):
    """Quantize already-rotated matrix W_fp (O, D) into uint8[O, D/2] + half[O, D/group_size].
    Uses 1-step exact closed-form scale refinement (optimal LS scale given assigned codewords)
    for ZERO calibration data and strictly lower MSE!
    """
    O, D = W_fp.shape
    assert D % group_size == 0 and group_size in (128, 64, 32)
    G = D // group_size
    Wg = W_fp.float().view(O, G, group_size)
    sc = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)  # (O, G, 1)
    Wn = (Wg / sc).reshape(-1, 2)  # (O*D/2, 2)
    s0 = (Wn[:, 0] < 0).to(torch.uint8)
    s1 = (Wn[:, 1] < 0).to(torch.uint8)
    mag = Wn.abs()
    idxs = []
    for off in range(0, mag.shape[0], 262144):
        ch = mag[off:off + 262144]
        idxs.append(torch.cdist(ch, c2_pos).argmin(dim=-1).to(torch.uint8))
    idx = torch.cat(idxs, dim=0)
    # 1-step exact least-squares scale refinement per group: s* = <w, q> / <q, q>
    q_mag = c2_pos[idx.long()]
    q_signed = torch.stack([
        torch.where(s0.bool(), -q_mag[:, 0], q_mag[:, 0]),
        torch.where(s1.bool(), -q_mag[:, 1], q_mag[:, 1]),
    ], dim=-1).view(O, G, group_size)
    sc_opt = (Wg * q_signed).sum(dim=-1) / q_signed.pow(2).sum(dim=-1).clamp(min=1e-8)
    codes = ((idx << 2) | (s1 << 1) | s0).view(O, D // 2).contiguous()
    scales = sc_opt.to(torch.float16).contiguous()
    return codes, scales


def _pack_nf4_ls_matrix(W_fp: torch.Tensor, levels16: torch.Tensor, group_size: int = 128):
    """16-level optimal 1D Gaussian Lloyd-Max scalar quantization + 1-step exact LS scale refinement!
    Exact same bit budget (4.125 bpw g=128 / 4.500 bpw g=32) and exact same 1 KB half2 LUT kernel as SF-2D-64.
    Isolates the pure 2D joint vector quantization gain cleanly!
    """
    O, D = W_fp.shape
    assert D % group_size == 0 and group_size in (128, 64, 32)
    G = D // group_size
    Wg = W_fp.float().view(O, G, group_size)
    sc = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    Wn = (Wg / sc).reshape(-1)
    # Nearest 1D Lloyd-Max centroid via midpoints (fast & exact)
    mids = 0.5 * (levels16[:-1] + levels16[1:])
    idx = torch.bucketize(Wn, mids).to(torch.uint8)
    q = levels16[idx.long()].view(O, G, group_size)
    sc_opt = (Wg * q).sum(dim=-1) / q.pow(2).sum(dim=-1).clamp(min=1e-8)
    idx2 = idx.view(O, D // 2, 2)
    codes = (idx2[..., 0] | (idx2[..., 1] << 4)).contiguous()
    return codes, sc_opt.to(torch.float16).contiguous()


def _pack_sf4d_matrix(W_fp: torch.Tensor, c4_pos: torch.Tensor):
    """Quantize already-rotated matrix W_fp (O, D) into W_idx uint8[O, D/4], W_sgn uint8[O, D/8], W_scales half[O, G]."""
    O, D = W_fp.shape
    assert D % 128 == 0
    G = D // 128
    Wg = W_fp.float().view(O, G, 128)
    sc = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    Wn = (Wg / sc).reshape(-1, 4)
    sg = (Wn < 0).to(torch.uint8)
    mag = Wn.abs()
    idxs = []
    for off in range(0, mag.shape[0], 131072):
        ch = mag[off:off + 131072]
        idxs.append(torch.cdist(ch, c4_pos).argmin(dim=-1).to(torch.uint8))
    idx = torch.cat(idxs, dim=0)
    q_mag = c4_pos[idx.long()]
    q_signed = torch.where(sg.bool(), -q_mag, q_mag).view(O, G, 128)
    sc_opt = (Wg * q_signed).sum(dim=-1) / q_signed.pow(2).sum(dim=-1).clamp(min=1e-8)
    w_idx = idx.view(O, D // 4).contiguous()
    sg8 = sg.view(O, D // 8, 8)
    shifts = torch.arange(8, device=W_fp.device, dtype=torch.uint8)
    w_sgn = (sg8 << shifts).sum(dim=-1).to(torch.uint8).contiguous()
    scales = sc_opt.to(torch.float16).contiguous()
    return w_idx, w_sgn, scales


def _pack_w4a16_matrix(W_fp: torch.Tensor, group_size: int = 128):
    """Asymmetric 4-bit quantization: uint8[O, D/2] + half[O, G] scales + half[O, G] zeros."""
    O, D = W_fp.shape
    assert D % group_size == 0
    G = D // group_size
    Wg = W_fp.float().view(O, G, group_size)
    lo = Wg.amin(dim=-1, keepdim=True)
    hi = Wg.amax(dim=-1, keepdim=True)
    sc = (hi - lo).clamp(min=1e-8) / 15.0
    q = torch.round((Wg - lo) / sc).clamp(0, 15).to(torch.uint8).view(O, D // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, sc.squeeze(-1).to(torch.float16).contiguous(), lo.squeeze(-1).to(torch.float16).contiguous()


class HipSF2DLinear(nn.Module):
    """Hadamard + Universal 2D-Gaussian VQ (4.125 bpw g=128, 4.25 bpw g=64, 4.50 bpw g=32)."""

    def __init__(self, base: nn.Linear, seed: int = 42, group_size: int = 128, pre_rotated_input: bool = False):
        super().__init__()
        W = base.weight.detach().contiguous()
        self.out_features, self.in_features = W.shape
        self.group_size = int(group_size)
        self.pre_rotated_input = pre_rotated_input
        dev = W.device
        self.register_buffer("bias", base.bias.detach().to(torch.float16).contiguous() if base.bias is not None else None)
        sign = _make_sign(self.in_features, seed, dev)
        self.register_buffer("sign", sign)
        W_rot = block_fwht(W.float() * sign.float(), 128)
        dcb = get_device_codebooks(dev)
        codes, scales = _pack_sf2d_matrix(W_rot, dcb["sf2d_pos"], group_size=self.group_size)
        self.register_buffer("W_codes", codes)
        self.register_buffer("W_scales", scales)
        self.register_buffer("_cb256", dcb["sf2d_u32"].clone())

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        X = x.reshape(-1, self.in_features).to(torch.float16).contiguous()
        N = X.shape[0]
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(X.device).cuda_stream)
        if self.pre_rotated_input:
            X_rot = X
        else:
            X_rot = _get_xrot_buf(X.device, N * self.in_features)
            lib.hip_fwht128_fp16(ctypes.c_void_p(X.data_ptr()), ctypes.c_void_p(self.sign.data_ptr()),
                                 ctypes.c_void_p(X_rot.data_ptr()), N, self.in_features, stream)
        if N > 8:
            cb_h2 = self._cb256.view(torch.float16).view(256, 2)
            W_dq = cb_h2[self.W_codes.long()].view(self.out_features, self.in_features // self.group_size, self.group_size)
            W_dq = (W_dq * self.W_scales.unsqueeze(-1)).view(self.out_features, self.in_features)
            Y = F.linear(X_rot[:N * self.in_features].view(N, self.in_features), W_dq, self.bias)
            return Y.to(x.dtype).reshape(*orig_shape[:-1], self.out_features)
        Y = torch.empty((N, self.out_features), dtype=torch.float16, device=X.device)
        b_ptr = ctypes.c_void_p(self.bias.data_ptr()) if self.bias is not None else ctypes.c_void_p(0)
        lib.hip_sf2d_linear_g(
            ctypes.c_void_p(X_rot.data_ptr()), ctypes.c_void_p(self.W_codes.data_ptr()),
            ctypes.c_void_p(self.W_scales.data_ptr()), b_ptr, ctypes.c_void_p(self._cb256.data_ptr()),
            ctypes.c_void_p(Y.data_ptr()), N, self.out_features, self.in_features, self.group_size, stream,
        )
        return Y.to(x.dtype).reshape(*orig_shape[:-1], self.out_features)


class HipW4SymLutLinear(HipSF2DLinear):
    """Bit-matched & kernel-matched uniform symmetric 4-bit [-7..+7] scalar control!
    Executes the EXACT SAME HIP kernel as HipSF2DLinear (4.125 bpw g=128, 4.25 bpw g=64, 4.50 bpw g=32).
    """

    def __init__(self, base: nn.Linear, seed: int = 42, group_size: int = 128, use_hadamard: bool = True, pre_rotated_input: bool = False):
        nn.Module.__init__(self)
        W = base.weight.detach().contiguous()
        self.out_features, self.in_features = W.shape
        self.group_size = int(group_size)
        self.use_hadamard = use_hadamard
        self.pre_rotated_input = pre_rotated_input or (not use_hadamard)
        dev = W.device
        self.register_buffer("bias", base.bias.detach().to(torch.float16).contiguous() if base.bias is not None else None)
        if use_hadamard:
            sign = _make_sign(self.in_features, seed, dev)
            self.register_buffer("sign", sign)
            W_eff = block_fwht(W.float() * sign.float(), 128)
        else:
            self.register_buffer("sign", None)
            W_eff = W.float()
        G = self.in_features // self.group_size
        Wg = W_eff.view(self.out_features, G, self.group_size)
        # llama.cpp Q4_0 uses [-8..+7] with max_abs / 7.5 or amax / 7.0; match exact Q4_0 when !use_hadamard
        if use_hadamard:
            sc = Wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 7.0
            q = (torch.round(Wg / sc).clamp(-7, 7) + 8).to(torch.uint8)
        else:
            # Exact llama.cpp ggml Q4_0: scale = max_abs_signed / -8.0, q = clamp(round(w/d) + 8, 0, 15)
            idx_max = Wg.abs().argmax(dim=-1, keepdim=True)
            max_signed = torch.gather(Wg, -1, idx_max)
            d = max_signed / (-8.0)
            inv_d = torch.where(d.abs() > 1e-12, 1.0 / d, torch.zeros_like(d))
            q = torch.clamp(torch.trunc(Wg * inv_d + 8.5), 0, 15).to(torch.uint8)
            sc = d
        q2 = q.view(self.out_features, self.in_features // 2, 2)
        codes = (q2[..., 0] | (q2[..., 1] << 4)).contiguous()
        self.register_buffer("W_codes", codes)
        self.register_buffer("W_scales", sc.squeeze(-1).to(torch.float16).contiguous())
        self.register_buffer("_cb256", get_device_codebooks(dev)["w4sym_u32"].clone())


class HipNF4LutLinear(HipSF2DLinear):
    """Bit-matched & kernel-matched 16-level 1D Gaussian Lloyd-Max scalar + LS scale control!
    Executes the EXACT SAME 1 KB half2 LUT HIP kernel as HipSF2DLinear (isolates pure 2D VQ gain)."""

    def __init__(self, base: nn.Linear, seed: int = 42, group_size: int = 128, pre_rotated_input: bool = False):
        nn.Module.__init__(self)
        W = base.weight.detach().contiguous()
        self.out_features, self.in_features = W.shape
        self.group_size = int(group_size)
        self.pre_rotated_input = pre_rotated_input
        dev = W.device
        self.register_buffer("bias", base.bias.detach().to(torch.float16).contiguous() if base.bias is not None else None)
        sign = _make_sign(self.in_features, seed, dev)
        self.register_buffer("sign", sign)
        W_rot = block_fwht(W.float() * sign.float(), 128)
        dcb = get_device_codebooks(dev)
        codes, scales = _pack_nf4_ls_matrix(W_rot, dcb["nf4_levels"], group_size=self.group_size)
        self.register_buffer("W_codes", codes)
        self.register_buffer("W_scales", scales)
        self.register_buffer("_cb256", dcb["nf4_u32"].clone())


class HipSF4DLinear(nn.Module):
    """Hadamard + Universal 4D-Gaussian VQ (3.125 bpw, 3 bytes/8 weights, 2 KB LDS half4 LUT)."""

    def __init__(self, base: nn.Linear, seed: int = 42, pre_rotated_input: bool = False):
        super().__init__()
        W = base.weight.detach().contiguous()
        self.out_features, self.in_features = W.shape
        self.pre_rotated_input = pre_rotated_input
        dev = W.device
        self.register_buffer("bias", base.bias.detach().to(torch.float16).contiguous() if base.bias is not None else None)
        sign = _make_sign(self.in_features, seed, dev)
        self.register_buffer("sign", sign)
        W_rot = block_fwht(W.float() * sign.float(), 128)
        dcb = get_device_codebooks(dev)
        w_idx, w_sgn, scales = _pack_sf4d_matrix(W_rot, dcb["sf4d_pos"])
        self.register_buffer("W_idx", w_idx)
        self.register_buffer("W_sgn", w_sgn)
        self.register_buffer("W_scales", scales)
        self._cb64 = dcb["sf4d_u64"]

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        X = x.reshape(-1, self.in_features).to(torch.float16).contiguous()
        N = X.shape[0]
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(X.device).cuda_stream)
        if self.pre_rotated_input:
            X_rot = X
        else:
            X_rot = _get_xrot_buf(X.device, N * self.in_features)
            lib.hip_fwht128_fp16(ctypes.c_void_p(X.data_ptr()), ctypes.c_void_p(self.sign.data_ptr()),
                                 ctypes.c_void_p(X_rot.data_ptr()), N, self.in_features, stream)
        if N > 8:
            cb_h4 = self._cb64.view(torch.float16).view(256, 4)
            W_mag = cb_h4[self.W_idx.long()].view(self.out_features, self.in_features)
            shifts = torch.arange(8, device=X.device, dtype=torch.uint8)
            sgn_bits = ((self.W_sgn.unsqueeze(-1) >> shifts) & 1).view(self.out_features, self.in_features)
            W_dq = torch.where(sgn_bits.bool(), -W_mag, W_mag).view(self.out_features, self.in_features // 128, 128)
            W_dq = (W_dq * self.W_scales.unsqueeze(-1)).view(self.out_features, self.in_features)
            Y = F.linear(X_rot[:N * self.in_features].view(N, self.in_features), W_dq, self.bias)
            return Y.to(x.dtype).reshape(*orig_shape[:-1], self.out_features)
        Y = torch.empty((N, self.out_features), dtype=torch.float16, device=X.device)
        b_ptr = ctypes.c_void_p(self.bias.data_ptr()) if self.bias is not None else ctypes.c_void_p(0)
        lib.hip_sf4d_linear(
            ctypes.c_void_p(X_rot.data_ptr()), ctypes.c_void_p(self.W_idx.data_ptr()),
            ctypes.c_void_p(self.W_sgn.data_ptr()), ctypes.c_void_p(self.W_scales.data_ptr()),
            b_ptr, ctypes.c_void_p(self._cb64.data_ptr()),
            ctypes.c_void_p(Y.data_ptr()), N, self.out_features, self.in_features, stream,
        )
        return Y.to(x.dtype).reshape(*orig_shape[:-1], self.out_features)


class HipW4A16Linear(nn.Module):
    """High-bandwidth Hadamard + Asymmetric Group-128 4-bit baseline (4.25 bpw) in same HIP harness."""

    def __init__(self, base: nn.Linear, seed: int = 42, group_size: int = 128, pre_rotated_input: bool = False):
        super().__init__()
        W = base.weight.detach().contiguous()
        self.out_features, self.in_features = W.shape
        self.group_size = int(group_size)
        self.pre_rotated_input = pre_rotated_input
        dev = W.device
        self.register_buffer("bias", base.bias.detach().to(torch.float16).contiguous() if base.bias is not None else None)
        sign = _make_sign(self.in_features, seed, dev)
        self.register_buffer("sign", sign)
        W_rot = block_fwht(W.float() * sign.float(), 128)
        w_q, scales, zeros = _pack_w4a16_matrix(W_rot, group_size=self.group_size)
        self.register_buffer("W_q", w_q)
        self.register_buffer("W_scales", scales)
        self.register_buffer("W_zeros", zeros)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        X = x.reshape(-1, self.in_features).to(torch.float16).contiguous()
        N = X.shape[0]
        lib = _get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(X.device).cuda_stream)
        if self.pre_rotated_input:
            X_rot = X
        else:
            X_rot = _get_xrot_buf(X.device, N * self.in_features)
            lib.hip_fwht128_fp16(ctypes.c_void_p(X.data_ptr()), ctypes.c_void_p(self.sign.data_ptr()),
                                 ctypes.c_void_p(X_rot.data_ptr()), N, self.in_features, stream)
        if N > 8 or self.group_size != 128:
            lo = (self.W_q & 0x0F).to(torch.float16)
            hi = (self.W_q >> 4).to(torch.float16)
            W_q = torch.stack([lo, hi], dim=-1).view(self.out_features, self.in_features // self.group_size, self.group_size)
            W_dq = (W_q * self.W_scales.unsqueeze(-1) + self.W_zeros.unsqueeze(-1)).view(self.out_features, self.in_features)
            Y = F.linear(X_rot[:N * self.in_features].view(N, self.in_features), W_dq, self.bias)
            return Y.to(x.dtype).reshape(*orig_shape[:-1], self.out_features)
        Y = torch.empty((N, self.out_features), dtype=torch.float16, device=X.device)
        b_ptr = ctypes.c_void_p(self.bias.data_ptr()) if self.bias is not None else ctypes.c_void_p(0)
        lib.hip_w4a16_linear(
            ctypes.c_void_p(X_rot.data_ptr()), ctypes.c_void_p(self.W_q.data_ptr()),
            ctypes.c_void_p(self.W_scales.data_ptr()), ctypes.c_void_p(self.W_zeros.data_ptr()),
            b_ptr, ctypes.c_void_p(Y.data_ptr()), N, self.out_features, self.in_features, stream,
        )
        return Y.to(x.dtype).reshape(*orig_shape[:-1], self.out_features)
