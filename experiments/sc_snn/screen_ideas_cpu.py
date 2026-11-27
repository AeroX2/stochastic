"""Fast CPU Screening of Two High-Upside Inference Acceleration Ideas on Real Qwen2.5-0.5B Weights & Activations.

Screen 1 (Sparsity — Codex #3, #17, #19, #20 & Claude D1, D2):
  - Token-to-token active-set overlap (Claude D2)
  - 6-way mask ablation at matched 50% / 62.5% / 75% sparsity:
      1) g (signed gate)
      2) |SiLU(g)| (gate-only magnitude -> skips BOTH up_proj AND down_proj!)
      3) |SiLU(g)| * ||W_up[j]||_2 * ||W_down[:,j]||_2 (output-weighted gate-first -> skips BOTH up_proj AND down_proj!)
      4) h (signed product)
      5) |h| (unstructured Bi-Spike / TEAL)
      6) |h| * ||W_down[:,j]||_2 (output-weighted Bi-Spike)
  - Contiguous block-16 & block-32 skipping: Original order vs Offline Co-Activation Clustered permutation (Codex #19)!

Screen 2 (Sub-4-bit Quantization — Claude B1 & A3):
  - Same real rotated layer weights (block-128 Hadamard, group-128 scales):
      - Scalar W8A16, W4A16, W3A16, W2A16
      - Scalar W4A4, W4A8
      - 2D / 4D Product Quantization (k-means codebook, 2.0 / 2.5 / 3.0 bits/weight!)
      - E8 Lattice Vector Quantization (exact 8D E8 nearest-lattice-point, 2.0 bits/weight — QuIP# style, zero training!)

Runs 100% on CPU (zero GPU contention) and saves results/cpu_idea_screening.json.
"""

import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from experiments.sc_snn.ops import block_fwht as fwht_block


def snr_db_and_lin(y_hat: torch.Tensor, y_true: torch.Tensor):
    sig = y_true.float().pow(2).mean().sqrt().item()
    err = (y_hat.float() - y_true.float()).pow(2).mean().sqrt().item()
    rel = err / max(sig, 1e-12)
    return round(sig / max(err, 1e-12), 2), round(rel * 100.0, 3)


def screen_sparsity(model, val_toks):
    print("\n================ SCREEN 1: BLOCK-SPARSE MLP & GATE-FIRST SKIPPING (CPU) ================")
    # Capture real inputs to MLP layers 0, 6, 12, 18, 23 on 1024 tokens (512 calib + 512 held-out!)
    layer_ids = [0, 6, 12, 18, 23]
    mlp_inputs = {i: [] for i in layer_ids}
    hooks = []
    for i in layer_ids:
        def make_hk(idx):
            def hk(_m, inp, _out):
                mlp_inputs[idx].append(inp[0].detach().float().cpu())
            return hk
        hooks.append(model.model.layers[i].mlp.register_forward_hook(make_hk(i)))

    with torch.no_grad():
        # 2 separate 512-token documents: doc 0 = calibration, doc 1 = held-out test!
        _ = model(val_toks[0:512].unsqueeze(0))
        _ = model(val_toks[10000:10512].unsqueeze(0))
    for h in hooks:
        h.remove()

    results = {}
    for i in layer_ids:
        mlp = model.model.layers[i].mlp
        W_g = mlp.gate_proj.weight.detach().float()   # (I, H)
        W_u = mlp.up_proj.weight.detach().float()     # (I, H)
        W_d = mlp.down_proj.weight.detach().float()   # (H, I)
        I = W_g.shape[0]

        X_cal = mlp_inputs[i][0].squeeze(0)  # (512, H)
        X_tst = mlp_inputs[i][1].squeeze(0)  # (512, H)

        def forward_parts(X):
            g = F.linear(X, W_g)
            a = F.silu(g)
            u = F.linear(X, W_u)
            h = a * u
            y = F.linear(h, W_d)
            return g, a, u, h, y

        g_c, a_c, u_c, h_c, _ = forward_parts(X_cal)
        g_t, a_t, u_t, h_t, y_t = forward_parts(X_tst)

        # Precompute channel norms (offline constants!)
        norm_d = W_d.norm(dim=0)  # (I,)
        norm_u = W_u.norm(dim=1)  # (I,)
        # Empirical RMS of u_j on calibration set (offline constant!)
        rms_u = u_c.pow(2).mean(dim=0).sqrt().clamp(min=1e-6)

        # 1. Token-to-token Jaccard overlap of top-20% active neurons (Claude D2)
        k20 = int(round(I * 0.20))
        top_idx = h_t.abs().topk(k20, dim=-1).indices  # (512, k20)
        mask20 = torch.zeros_like(h_t, dtype=torch.bool)
        mask20.scatter_(1, top_idx, True)
        inter = (mask20[:-1] & mask20[1:]).sum(dim=-1).float()
        union = (mask20[:-1] | mask20[1:]).sum(dim=-1).float()
        overlap_recall = (inter / k20).mean().item()
        jaccard = (inter / union).mean().item()

        # 2. Offline Co-Activation Clustering Permutation (Codex #19)
        # Fast greedy correlation-based block packing using calibration binary top-25% activity!
        k25 = int(round(I * 0.25))
        act_c = torch.zeros_like(h_c)
        act_c.scatter_(1, h_c.abs().topk(k25, dim=-1).indices, 1.0)
        # Rank neurons by mean energy, then greedily pack highly co-active neighbors into blocks of 16!
        # Use fast SVD / top-8 co-activation embedding + 1D sort (or spectral/greedy):
        # Greedy exact cosine similarity on GPU/CPU for I=4864 takes <0.3s via matrix multiply!
        act_norm = F.normalize(act_c.T, dim=1)  # (I, 512)
        # Sort by firing frequency first, then greedy block-16 formation
        sim = act_norm @ act_norm.T  # (I, I)
        sim.fill_diagonal_(-1.0)
        # Pick unassigned neuron with highest total firing energy, add its 15 most co-active unassigned neighbors
        energy_c = (h_c.pow(2) * (norm_d.pow(2)[None, :])).mean(dim=0)
        order_seed = torch.argsort(energy_c, descending=True).tolist()
        used = np.zeros(I, dtype=bool)
        perm_list = []
        sim_np = sim.numpy()
        for seed in order_seed:
            if used[seed]:
                continue
            used[seed] = True
            blk = [seed]
            # Mask out already used
            row = sim_np[seed].copy()
            row[used] = -2.0
            n_need = min(15, I - len(perm_list) - 1)
            if n_need > 0:
                nbrs = np.argpartition(row, -n_need)[-n_need:]
                nbrs = nbrs[np.argsort(-row[nbrs])]
                for nb in nbrs:
                    if not used[nb]:
                        used[nb] = True
                        blk.append(int(nb))
            perm_list.extend(blk)
        perm = torch.tensor(perm_list, dtype=torch.long)

        # Evaluate masks at 50%, 62.5%, 75% sparsity on HELD-OUT doc X_tst!
        layer_res = {
            "tok2tok_top20_overlap": round(overlap_recall * 100, 1),
            "tok2tok_top20_jaccard": round(jaccard * 100, 1),
            "sparsities": {},
        }
        print(f"\n  Layer {i:2d} | Tok-to-tok top-20% overlap={overlap_recall*100:.1f}% (Jaccard={jaccard*100:.1f}%)")
        for sp in (0.50, 0.625, 0.75):
            keep_frac = 1.0 - sp
            k = int(round(I * keep_frac))

            def eval_unstruct(score):
                thr = score.topk(k, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
                y_hat = F.linear(h_t * (score >= thr), W_d)
                return snr_db_and_lin(y_hat, y_t)

            def eval_blocks(score, blk_sz, perm_idx=None):
                s = score[:, perm_idx] if perm_idx is not None else score
                h_p = h_t[:, perm_idx] if perm_idx is not None else h_t
                W_dp = W_d[:, perm_idx] if perm_idx is not None else W_d
                n_blk = I // blk_sz
                k_blk = max(1, int(round(n_blk * keep_frac)))
                b_sc = s.view(-1, n_blk, blk_sz).pow(2).sum(dim=-1)  # (T, n_blk)
                thr = b_sc.topk(k_blk, dim=-1, sorted=False).values.amin(dim=-1, keepdim=True)
                b_mask = (b_sc >= thr).unsqueeze(-1).expand(-1, -1, blk_sz).reshape(-1, I)
                y_hat = F.linear(h_p * b_mask, W_dp)
                return snr_db_and_lin(y_hat, y_t)

            # Unstructured controls
            s_g         = g_t                                           # old one-sided gate
            s_gate_mag  = a_t.abs()                                     # CATS (gate magnitude -> skips up+down!)
            s_gate_wtd  = a_t.abs() * rms_u[None, :] * norm_d[None, :]  # output+calib-weighted gate -> skips up+down!
            s_h_signed  = h_t                                           # signed product
            s_h_mag     = h_t.abs()                                     # Bi-Spike / TEAL (skips down)
            s_h_wtd     = h_t.abs() * norm_d[None, :]                   # output-weighted Bi-Spike (Codex #17)

            row = {
                "unstruct_g_signed":       eval_unstruct(s_g),
                "unstruct_gate_mag":       eval_unstruct(s_gate_mag),
                "unstruct_gate_weighted":  eval_unstruct(s_gate_wtd),
                "unstruct_h_signed":       eval_unstruct(s_h_signed),
                "unstruct_h_mag_bispike":  eval_unstruct(s_h_mag),
                "unstruct_h_weighted":     eval_unstruct(s_h_wtd),
                "blk16_h_wtd_orig":        eval_blocks(s_h_wtd, 16, None),
                "blk16_h_wtd_clustered":   eval_blocks(s_h_wtd, 16, perm),
                "blk32_h_wtd_clustered":   eval_blocks(s_h_wtd, 32, perm),
                "blk16_gate_wtd_orig":     eval_blocks(s_gate_wtd, 16, None),
                "blk16_gate_wtd_clustered":eval_blocks(s_gate_wtd, 16, perm),
            }
            layer_res["sparsities"][str(sp)] = row
            print(f"    sp={sp*100:4.1f}% | relRMSE%: "
                  f"g={row['unstruct_g_signed'][1]:5.1f}% | "
                  f"gate_wtd={row['unstruct_gate_weighted'][1]:5.1f}% | "
                  f"|h|={row['unstruct_h_mag_bispike'][1]:5.1f}% | "
                  f"|h|*Wd={row['unstruct_h_weighted'][1]:5.1f}% | "
                  f"blk16_orig={row['blk16_h_wtd_orig'][1]:5.1f}% -> "
                  f"blk16_clust={row['blk16_h_wtd_clustered'][1]:5.1f}% | "
                  f"blk16_gate_clust={row['blk16_gate_wtd_clustered'][1]:5.1f}%")
        results[f"layer_{i}"] = layer_res
    return results


# --- Exact E8 Lattice Nearest-Point Decoder (Conway & Sloane 1982, 10 lines!) ---
def quantize_e8(x: torch.Tensor) -> torch.Tensor:
    """Nearest point in E8 = D8 U (D8 + 1/2) for tensor of shape (..., 8)."""
    def quant_d8(v):
        f = torch.round(v)
        # Sum of integer coordinates must be even; if odd, flip coordinate with largest rounding error
        parity = (f.sum(dim=-1).long() & 1).bool()
        if parity.any():
            diff = v - f
            idx = diff.abs().argmax(dim=-1, keepdim=True)
            step = torch.where(diff.gather(-1, idx) >= 0, 1.0, -1.0)
            f_alt = f.clone()
            f_alt.scatter_add_(-1, idx, step)
            f = torch.where(parity.unsqueeze(-1), f_alt, f)
        return f

    p1 = quant_d8(x)
    p2 = quant_d8(x - 0.5) + 0.5
    d1 = (x - p1).pow(2).sum(dim=-1, keepdim=True)
    d2 = (x - p2).pow(2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, p1, p2)


def screen_quantization(model, val_toks):
    print("\n================ SCREEN 2: SUB-4-BIT QUANTIZATION & VQ/LUT (CPU) ================")
    # Real layer-12 gate_proj & q_proj from Qwen2.5-0.5B
    caps = {}
    def _hk_gate(_m, inp, _o): caps["gate"] = inp[0].detach().float().cpu()
    def _hk_q(_m, inp, _o): caps["q"] = inp[0].detach().float().cpu()
    h1 = model.model.layers[12].mlp.gate_proj.register_forward_hook(_hk_gate)
    h2 = model.model.layers[12].self_attn.q_proj.register_forward_hook(_hk_q)
    with torch.no_grad():
        _ = model(val_toks[10000:10256].unsqueeze(0))
    h1.remove(); h2.remove()

    results = {}
    for name, lin, X in [
        ("L12_gate_proj (4864x896)", model.model.layers[12].mlp.gate_proj, caps["gate"].squeeze(0)),
        ("L12_q_proj (896x896)",     model.model.layers[12].self_attn.q_proj, caps["q"].squeeze(0)),
    ]:
        W = lin.weight.detach().float()
        y_true = F.linear(X, W)
        O, D = W.shape
        B = 128
        g = torch.Generator().manual_seed(42)
        sign = torch.randint(0, 2, (D,), generator=g).float() * 2.0 - 1.0
        W_rot = fwht_block(W * sign, B)
        X_rot = fwht_block(X * sign, B)

        def quant_scalar_grp(T, bits, grp=128):
            qmax = (1 << (bits - 1)) - 1
            Tg = T.view(*T.shape[:-1], -1, grp)
            sc = Tg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
            Tq = torch.round(Tg / sc).clamp(-qmax, qmax) * sc
            return Tq.reshape_as(T)

        def quant_scalar_asym_grp(T, bits, grp=128):
            qmax = (1 << bits) - 1
            Tg = T.view(*T.shape[:-1], -1, grp)
            tmin = Tg.amin(dim=-1, keepdim=True)
            tmax = Tg.amax(dim=-1, keepdim=True)
            sc = (tmax - tmin).clamp(min=1e-8) / qmax
            Tq = torch.round((Tg - tmin) / sc).clamp(0, qmax) * sc + tmin
            return Tq.reshape_as(T)

        # 4D Vector Quantization via fast mini-batch k-means on rotated normalized weight blocks (1 byte per 4 weights = 2.0 bpw!)
        def quant_pq_4d(W_r, n_codes=256, grp=128, iters=12):
            Wg = W_r.view(O, D // grp, grp)
            sc = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
            Wn = (Wg / sc).reshape(-1, 4)  # (N4, 4)
            # Fit shared 256-entry 4D codebook on subsample (fits in 4 KB LDS!)
            rng = torch.Generator().manual_seed(0)
            perm_sub = torch.randperm(Wn.shape[0], generator=rng)[:min(65536, Wn.shape[0])]
            sub = Wn[perm_sub]
            C = sub[torch.randperm(sub.shape[0], generator=rng)[:n_codes]].clone()
            for _ in range(iters):
                # Chunked nearest centroid
                dists = torch.cdist(sub, C)
                assign = dists.argmin(dim=-1)
                for c_idx in range(n_codes):
                    m = (assign == c_idx)
                    if m.any():
                        C[c_idx] = sub[m].mean(dim=0)
            # Encode all W blocks
            out_chunks = []
            for off in range(0, Wn.shape[0], 65536):
                ch = Wn[off:off + 65536]
                idx = torch.cdist(ch, C).argmin(dim=-1)
                out_chunks.append(C[idx])
            Wq = torch.cat(out_chunks, dim=0).view(O, D // grp, grp) * sc
            return Wq.reshape(O, D)

        # 2D Product Quantization (1 byte per 2 weights = 4.0 bpw, OR 6b = 3.0 bpw!)
        def quant_pq_2d(W_r, n_codes=64, grp=128, iters=12):
            Wg = W_r.view(O, D // grp, grp)
            sc = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
            Wn = (Wg / sc).reshape(-1, 2)
            rng = torch.Generator().manual_seed(1)
            sub = Wn[torch.randperm(Wn.shape[0], generator=rng)[:min(65536, Wn.shape[0])]]
            C = sub[torch.randperm(sub.shape[0], generator=rng)[:n_codes]].clone()
            for _ in range(iters):
                assign = torch.cdist(sub, C).argmin(dim=-1)
                for c_idx in range(n_codes):
                    m = (assign == c_idx)
                    if m.any():
                        C[c_idx] = sub[m].mean(dim=0)
            out_chunks = []
            for off in range(0, Wn.shape[0], 65536):
                ch = Wn[off:off + 65536]
                out_chunks.append(C[torch.cdist(ch, C).argmin(dim=-1)])
            return (torch.cat(out_chunks, dim=0).view(O, D // grp, grp) * sc).reshape(O, D)

        # E8 Lattice quantization (zero codebook storage! Scale tuned by 1D grid search for 2-bit / 3-bit shells)
        def quant_e8_scaled(W_r, scale_mult, grp=128):
            Wg = W_r.view(O, D // grp, grp)
            sc = Wg.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
            Wn = (Wg / sc).reshape(-1, 8)
            Q = quantize_e8(Wn * scale_mult) / scale_mult
            # Estimate empirical entropy bits/weight of unique lattice points
            uniq, counts = torch.unique(torch.round(Q * scale_mult * 2).to(torch.int16), dim=0, return_counts=True)
            probs = counts.float() / counts.sum()
            ent_bpw = float(-(probs * probs.log2()).sum().item() / 8.0)
            return (Q.view(O, D // grp, grp) * sc).reshape(O, D), len(uniq), round(ent_bpw, 2)

        row = {}
        print(f"\n  [{name}]")
        # Scalar baselines (symmetric & asymmetric, FP16 activations vs quantized activations!)
        for lbl, Wq, Xq, bpw in [
            ("H-W8A16 (8.1 bpw)",      quant_scalar_grp(W_rot, 8),      X_rot, 8.125),
            ("H-W4A4 sym (4.1 bpw)",   quant_scalar_grp(W_rot, 4),      quant_scalar_grp(X_rot, 4), 4.125),
            ("H-W4A8 sym (4.1 bpw)",   quant_scalar_grp(W_rot, 4),      quant_scalar_grp(X_rot, 8), 4.125),
            ("H-W4A16 sym (4.1 bpw)",  quant_scalar_grp(W_rot, 4),      X_rot, 4.125),
            ("H-W4A16 asym (4.2 bpw)", quant_scalar_asym_grp(W_rot, 4), X_rot, 4.25),
            ("H-W3A16 asym (3.2 bpw)", quant_scalar_asym_grp(W_rot, 3), X_rot, 3.25),
            ("H-W2A16 asym (2.2 bpw)", quant_scalar_asym_grp(W_rot, 2), X_rot, 2.25),
        ]:
            s, r = snr_db_and_lin(F.linear(Xq, Wq), y_true)
            row[lbl] = {"bpw": bpw, "snr": s, "rel_rmse_pct": r}
            print(f"    {lbl:28s} | {bpw:4.2f} bpw | SNR={s:6.2f} | relRMSE={r:5.2f}%")

        # Product quantization LUTs (multiplier-free LUT decode!)
        for lbl, Wq, bpw in [
            ("PQ-2D K=64  (3.1 bpw LUT)",  quant_pq_2d(W_rot, 64),  3.125),
            ("PQ-4D K=256 (2.1 bpw LUT)",  quant_pq_4d(W_rot, 256), 2.125),
            ("PQ-4D K=64  (1.6 bpw LUT)",  quant_pq_4d(W_rot, 64),  1.625),
        ]:
            s, r = snr_db_and_lin(F.linear(X_rot, Wq), y_true)
            row[lbl] = {"bpw": bpw, "snr": s, "rel_rmse_pct": r}
            print(f"    {lbl:28s} | {bpw:4.2f} bpw | SNR={s:6.2f} | relRMSE={r:5.2f}%")

        # E8 lattice at 2b-ish and 3b-ish scales
        for sm in (0.75, 1.0, 1.35):
            Wq, n_u, ent = quant_e8_scaled(W_rot, sm)
            s, r = snr_db_and_lin(F.linear(X_rot, Wq), y_true)
            lbl = f"E8 lattice s={sm} (~{ent}b, U={n_u})"
            row[lbl] = {"bpw": ent, "unique_pts": n_u, "snr": s, "rel_rmse_pct": r}
            print(f"    {lbl:28s} | {ent:4.2f} bpw | SNR={s:6.2f} | relRMSE={r:5.2f}%")

        results[name] = row
    return results


def main():
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).eval()
    val_toks = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt")).long()
    out = {
        "sparsity_screen": screen_sparsity(model, val_toks),
        "quant_screen": screen_quantization(model, val_toks),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = "experiments/sc_snn/results/cpu_idea_screening.json"
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    with open(out_p, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s! Saved {out_p}")


if __name__ == "__main__":
    main()
