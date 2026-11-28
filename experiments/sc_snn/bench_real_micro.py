"""Real-Weight Single-Layer N=1 Microbenchmark on AMD Radeon VII (gfx906).
Fixes the 0x5a memset flaw in earlier scratch tuning by benchmarking libsfvq_hip.so
directly on REAL packed Qwen2.5-1.5B and Qwen2.5-7B-Instruct weights (true LDS bank distribution!).
Saves verified results to experiments/sc_snn/results/real_weight_microbench.json.
"""

import ctypes
import gc
import json
import os
import statistics
import time
import torch
from transformers import AutoModelForCausalLM

from experiments.sc_snn.sfvq import (
    HipNF4LutLinear,
    HipSF2DLinear,
    HipW4A16Linear,
    HipW4SymLutLinear,
    _get_lib,
)


def bench_hip_events_us(fn, warmup=30, iters=120, reps=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(reps):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.cuda.synchronize()
        vals.append(e0.elapsed_time(e1) * 1000.0 / iters)
    return round(statistics.median(vals), 2), [round(v, 2) for v in vals]


@torch.no_grad()
def bench_real_layer(label: str, lin: torch.nn.Linear, lin_up: torch.nn.Linear | None = None):
    O, D = lin.weight.shape
    x = torch.randn(1, D, device="cuda", dtype=torch.float16)
    lib = _get_lib()
    vp = ctypes.c_void_p
    stream = vp(torch.cuda.current_stream().cuda_stream)
    y = torch.empty(O, device="cuda", dtype=torch.float16)

    m_q4  = HipW4SymLutLinear(lin, seed=42, group_size=32, use_hadamard=False, pre_rotated_input=True)
    m_sym = HipW4SymLutLinear(lin, seed=42, group_size=128, use_hadamard=True, pre_rotated_input=True)
    m_nf4 = HipNF4LutLinear(lin, seed=42, group_size=128, pre_rotated_input=True)
    m_as  = HipW4A16Linear(lin, seed=42, group_size=128, pre_rotated_input=True)
    m_sf1 = HipSF2DLinear(lin, seed=42, group_size=128, pre_rotated_input=True)
    m_sf3 = HipSF2DLinear(lin, seed=42, group_size=32, pre_rotated_input=True)

    # Also test fused Gate+Up+SiLU on real weights if lin_up is provided!
    b_128 = O * D * 0.515625
    b_as  = O * D * 0.53125
    b_32  = O * D * 0.5625

    res = {}
    for nm, fn, nbytes in [
        ("Q4_0 (4.500b, real wts)",          lambda: lib.hip_sf2d_linear_g(vp(x.data_ptr()), vp(m_q4.W_codes.data_ptr()), vp(m_q4.W_scales.data_ptr()), vp(0), vp(m_q4._cb256.data_ptr()), vp(y.data_ptr()), 1, O, D, 32, stream), b_32),
        ("H-W4A16-SYM (4.125b, real wts)",   lambda: lib.hip_sf2d_linear_g(vp(x.data_ptr()), vp(m_sym.W_codes.data_ptr()), vp(m_sym.W_scales.data_ptr()), vp(0), vp(m_sym._cb256.data_ptr()), vp(y.data_ptr()), 1, O, D, 128, stream), b_128),
        ("H-NF4+LS (4.125b, real wts)",      lambda: lib.hip_sf2d_linear_g(vp(x.data_ptr()), vp(m_nf4.W_codes.data_ptr()), vp(m_nf4.W_scales.data_ptr()), vp(0), vp(m_nf4._cb256.data_ptr()), vp(y.data_ptr()), 1, O, D, 128, stream), b_128),
        ("H-W4A16-ASYM (4.250b, real wts)",  lambda: lib.hip_w4a16_linear(vp(x.data_ptr()), vp(m_as.W_q.data_ptr()), vp(m_as.W_scales.data_ptr()), vp(m_as.W_zeros.data_ptr()), vp(0), vp(y.data_ptr()), 1, O, D, stream), b_as),
        ("SF-2D-64 g=128 (4.125b, real wts)",lambda: lib.hip_sf2d_linear_g(vp(x.data_ptr()), vp(m_sf1.W_codes.data_ptr()), vp(m_sf1.W_scales.data_ptr()), vp(0), vp(m_sf1._cb256.data_ptr()), vp(y.data_ptr()), 1, O, D, 128, stream), b_128),
        ("SF-2D-64 g=32 (4.500b, real wts)", lambda: lib.hip_sf2d_linear_g(vp(x.data_ptr()), vp(m_sf3.W_codes.data_ptr()), vp(m_sf3.W_scales.data_ptr()), vp(0), vp(m_sf3._cb256.data_ptr()), vp(y.data_ptr()), 1, O, D, 32, stream), b_32),
    ]:
        us, reps = bench_hip_events_us(fn)
        gbs = round(nbytes / us / 1e3, 1)
        res[nm] = {"us": us, "gbs": gbs, "reps_us": reps}
        print(f"  [{label:26s}] {nm:34s} | {us:6.2f} us | {gbs:5.1f} GB/s")

    if lin_up is not None:
        m_sf1_u = HipSF2DLinear(lin_up, seed=42, group_size=128, pre_rotated_input=True)
        m_as_u  = HipW4A16Linear(lin_up, seed=42, group_size=128, pre_rotated_input=True)
        for nm, fn, nbytes in [
            ("Fused SF-2D Gate+Up+SiLU (2x)", lambda: lib.hip_sf2d_gate_up_silu_n1(vp(x.data_ptr()), vp(m_sf1.W_codes.data_ptr()), vp(m_sf1.W_scales.data_ptr()), vp(m_sf1_u.W_codes.data_ptr()), vp(m_sf1_u.W_scales.data_ptr()), vp(m_sf1._cb256.data_ptr()), vp(y.data_ptr()), O, D, 128, stream), 2 * b_128),
            ("Fused W4A16 Gate+Up+SiLU (2x)", lambda: lib.hip_w4a16_gate_up_silu_n1(vp(x.data_ptr()), vp(m_as.W_q.data_ptr()), vp(m_as.W_scales.data_ptr()), vp(m_as.W_zeros.data_ptr()), vp(m_as_u.W_q.data_ptr()), vp(m_as_u.W_scales.data_ptr()), vp(m_as_u.W_zeros.data_ptr()), vp(y.data_ptr()), O, D, stream), 2 * b_as),
        ]:
            us, reps = bench_hip_events_us(fn)
            gbs = round(nbytes / us / 1e3, 1)
            res[nm] = {"us": us, "gbs": gbs, "reps_us": reps}
            print(f"  [{label:26s}] {nm:34s} | {us:6.2f} us | {gbs:5.1f} GB/s")
    return res


def main():
    out = {"gpu": torch.cuda.get_device_name(0), "layers": {}}
    p15 = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323")
    m15 = AutoModelForCausalLM.from_pretrained(p15, dtype=torch.float16, local_files_only=True).eval()
    l12 = m15.model.layers[12].cuda()
    out["layers"]["1.5B L12 gate (8960x1536)"] = bench_real_layer("1.5B L12 gate (8960x1536)", l12.mlp.gate_proj, l12.mlp.up_proj)
    out["layers"]["1.5B L12 down (1536x8960)"] = bench_real_layer("1.5B L12 down (1536x8960)", l12.mlp.down_proj)
    del m15, l12; gc.collect(); torch.cuda.empty_cache()

    p7b = "/home/james/models/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"
    m7 = AutoModelForCausalLM.from_pretrained(p7b, dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True).eval()
    l14 = m7.model.layers[14].to(device="cuda", dtype=torch.float16)
    out["layers"]["7B L14 gate (18944x3584)"] = bench_real_layer("7B L14 gate (18944x3584)", l14.mlp.gate_proj, l14.mlp.up_proj)
    out["layers"]["7B L14 down (3584x18944)"] = bench_real_layer("7B L14 down (3584x18944)", l14.mlp.down_proj)
    out["layers"]["7B L14 q_proj (3584x3584)"] = bench_real_layer("7B L14 q_proj (3584x3584)", l14.self_attn.q_proj)
    del m7, l14; gc.collect(); torch.cuda.empty_cache()

    p = "experiments/sc_snn/results/real_weight_microbench.json"
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved", p)


if __name__ == "__main__":
    main()
