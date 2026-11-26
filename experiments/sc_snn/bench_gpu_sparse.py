"""Real wall-clock GPU (Radeon VII ROCm) batch-1 decode speedup benchmark
for Bi-Spiking column-skipping down_proj vs dense FP32 MLP.
"""

import json
import os
import time
import torch
import torch.nn.functional as F

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def bench_gpu(fn, warmup=50, iters=300):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


@torch.no_grad()
def main():
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    results = {"gpu": torch.cuda.get_device_name(0), "shapes": {}}

    for name, O, D in [
        ("Qwen2.5-0.5B down_proj (896x4864)", 896, 4864),
        ("Qwen2.5-1.5B down_proj (1536x8960)", 1536, 8960),
        ("Llama-8B down_proj (4096x14336)", 4096, 14336),
    ]:
        W_row = torch.randn(O, D, device=device, dtype=torch.float32) * 0.02
        W_col = W_row.t().contiguous()  # (D, O) contiguous columns!
        h = torch.randn(1, D, device=device, dtype=torch.float32)

        us_dense = bench_gpu(lambda: F.linear(h, W_row))
        print(f"\n{name} — Dense FP32 GEMV: {us_dense:.1f} us")
        rows = []
        for sp in (0.0, 0.50, 0.70, 0.80, 0.85, 0.90):
            k = max(1, int(round(D * (1.0 - sp))))
            idx = torch.topk(h.abs().squeeze(0), k, sorted=False).indices
            h_active = h[:, idx]  # (1, k)

            # Method 1: Pre-indexed gather + small GEMV (models fused sparse kernel memory traffic)
            def sparse_gather_mm():
                W_sub = W_col.index_select(0, idx)
                return torch.mm(h_active, W_sub)

            # Method 2: Full dynamic Bi-Spiking threshold + nonzero + index_select + mm
            tau = torch.quantile(h.abs(), sp).item()
            def full_dynamic_bispike():
                mask = h.abs().squeeze(0) >= tau
                nz = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                return torch.mm(h[:, nz], W_col.index_select(0, nz))

            us_gmm = bench_gpu(sparse_gather_mm)
            us_dyn = bench_gpu(full_dynamic_bispike)
            # Check numerical exactness vs dense on thresholded h
            h_masked = h * (h.abs() >= tau)
            ref = F.linear(h_masked, W_row)
            got = full_dynamic_bispike()
            err = (ref - got).abs().max().item()
            rows.append({
                "sparsity": sp, "k": k, "us_dense": round(us_dense, 2),
                "us_sparse_mm": round(us_gmm, 2), "speedup_sparse_mm": round(us_dense / us_gmm, 2),
                "us_dynamic": round(us_dyn, 2), "speedup_dynamic": round(us_dense / us_dyn, 2),
                "max_err": err,
            })
            print(
                f"  sp={sp*100:4.0f}% (k={k:5d}) | gather+mm={us_gmm:6.1f} us ({us_dense/us_gmm:4.2f}x) "
                f"| full_dyn={us_dyn:6.1f} us ({us_dense/us_dyn:4.2f}x) | err={err:.1e}"
            )
        results["shapes"][name] = {"us_dense": round(us_dense, 2), "rows": rows}

    out_path = os.path.join(RESULTS_DIR, "gpu_sparse_bench.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
