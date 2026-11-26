"""Comprehensive zero-shot hardware-honest SC & Bi-Spiking benchmark suite.

Runs:
1. Hidden-FP-lane audit (honest RMS clipping with explicit weight outlier frac).
2. Component ablation ladder on Qwen2.5-0.5B (with bit-switching activity factor).
3. Multi-model full-network (Attn + MLP) & MLP-only zero-shot evaluation across:
     Qwen2.5-0.5B, Qwen2.5-1.5B, SmolLM2-360M, GPT-2 124M
   comparing HS-Sobol-SC (K=16, 32, 64, Mixed-K) vs Hadamard W4A4/W5A5/W6A6.
4. Unified HS-Sobol-SC + Two-Sided Bi-Spiking zero-shot evaluation (testing
   sparsity-preserving unrotated down_proj vs rotated down_proj + activity).

Saves structured JSON to experiments/sc_snn/results/zeroshot_suite.json.
"""

import gc
import json
import math
import os
import time

import torch
from transformers import AutoModelForCausalLM

from experiments.sc_snn.ops import (
    BiSpikingMLPWrapper,
    LiteralSCLinear,
    get_transformer_blocks,
    replace_linears_with_sc,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_PATH = os.path.join(RESULTS_DIR, "zeroshot_suite.json")


def make_batch(tokens, batch_size, seq_len, gen):
    starts = torch.randint(0, tokens.numel() - seq_len - 1, (batch_size,), generator=gen)
    idx = starts[:, None] + torch.arange(seq_len)[None, :]
    return tokens[idx.long()].long()


@torch.no_grad()
def eval_ppl(model, tokens, val_batches=8, batch_size=4, seq_len=512, device="cuda"):
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    total, count = 0.0, 0
    for _ in range(val_batches):
        x = make_batch(tokens, batch_size, seq_len, gen).to(device)
        loss = model(input_ids=x, labels=x).loss
        total += loss.item() * x.numel()
        count += x.numel()
    return math.exp(total / count)


def snapshot_linears(model):
    snap = []
    for layer in get_transformer_blocks(model):
        d = {}
        for parent_name in ("mlp", "self_attn", "attn"):
            parent = getattr(layer, parent_name, None)
            if parent is None:
                continue
            d[parent_name] = {}
            for name in ("gate_proj", "up_proj", "down_proj", "c_fc", "c_proj",
                         "q_proj", "k_proj", "v_proj", "o_proj", "c_attn"):
                if hasattr(parent, name):
                    d[parent_name][name] = getattr(parent, name)
        snap.append((layer.mlp, d))
    return snap


def restore_linears(model, snap):
    for layer, (orig_mlp, d) in zip(get_transformer_blocks(model), snap):
        layer.mlp = orig_mlp
        for parent_name, mods in d.items():
            parent = getattr(layer, parent_name)
            for name, mod in mods.items():
                setattr(parent, name, mod)


def collect_activity(model):
    mods = [m for m in model.modules() if isinstance(m, LiteralSCLinear) and m.bit_total > 0]
    if not mods:
        return None
    px = sum(m.bit_ones_x / m.bit_total for m in mods) / len(mods)
    pw = sum(m.bit_ones_w / m.bit_total for m in mods) / len(mods)
    return {"mean_bit_ones_x": round(px, 4), "mean_bit_ones_w": round(pw, 4),
            "approx_and_activity": round(px * pw, 4)}


def run_ablation_and_audit(device="cuda"):
    print("\n================ PART 1: AUDIT & ABLATION (Qwen2.5-0.5B) ================")
    tokens = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt"))
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).to(device)
    dense_ppl = eval_ppl(model, tokens, val_batches=8, device=device)
    print(f"Dense FP32 PPL (8 batches): {dense_ppl:.4f}")
    snap = snapshot_linears(model)

    out = {"dense_ppl": dense_ppl, "audit": [], "ablation": [], "unified": []}

    # 1A. Audit of honest clipped RMS bipolar Bernoulli SC with explicit weight outlier fraction
    print("\n--- 1A. Honest Clipped RMS Bipolar Bernoulli Audit (MLP, K=64, 0% hidden act FP lane) ---")
    for ofrac in (0.0, 0.05, 0.20, 0.50):
        for rms_c in (1.0, 2.0):
            t0 = time.time()
            replace_linears_with_sc(
                model, mode="honest_rms_bipolar", K=64, scope="mlp",
                group_scale=False, rms_c=rms_c, outlier_frac=ofrac,
            )
            ppl = eval_ppl(model, tokens, val_batches=4, device=device)
            dt = time.time() - t0
            rec = {"outlier_frac": ofrac, "rms_c": rms_c, "K": 64, "ppl": ppl, "ratio": ppl / dense_ppl}
            out["audit"].append(rec)
            print(f"  honest_rms_bipolar K=64 rms_c={rms_c} w_outlier={ofrac:.2f} | PPL={ppl:11.2f} (x{ppl/dense_ppl:8.2f}) [{dt:.1f}s]")
            restore_linears(model, snap)

    # 1B. Clean Component Ablation Ladder (MLP, K=32, 0% FP outlier lane!)
    print("\n--- 1B. Component Ablation Ladder (Qwen2.5-0.5B ALL MLPs, K=32, 0% FP lane) ---")
    ablation_cfgs = [
        ("1. Unrot Bipolar Bernoulli (per-row)",         "bern_bipolar",    32, False),
        ("2. Unrot Sign-Mag Bernoulli (per-row)",        "bern_sm",         32, False),
        ("3. Hadamard + Bipolar Bernoulli (per-row)",    "h_bern_bipolar",  32, False),
        ("4. Hadamard + Sign-Mag Bernoulli (per-row)",   "h_bern_sm",       32, False),
        ("5. Hadamard + Sign-Mag Hammersley (per-row)",  "h_hammersley_sm", 32, False),
        ("6. Hadamard + Sign-Mag Sobol-2D (per-row)",    "h_sobol_sm",      32, False),
        ("7. Hadamard + Sign-Mag Sobol-2D (grp128)",     "h_sobol_sm",      32, True),
        ("8. Hadamard + Sign-Mag Sobol-2D K=64 (grp128)","h_sobol_sm",      64, True),
    ]
    for label, mode, K, grp in ablation_cfgs:
        t0 = time.time()
        replace_linears_with_sc(model, mode=mode, K=K, scope="mlp", group_scale=grp)
        for m in model.modules():
            if isinstance(m, LiteralSCLinear):
                m.track_activity = True
        ppl = eval_ppl(model, tokens, val_batches=4, device=device)
        act = collect_activity(model)
        dt = time.time() - t0
        rec = {"label": label, "mode": mode, "K": K, "group_scale": grp,
               "ppl": ppl, "ratio": ppl / dense_ppl, "activity": act}
        out["ablation"].append(rec)
        print(f"  {label:46s} | PPL={ppl:11.3f} (x{ppl/dense_ppl:7.3f}) | act={act} [{dt:.1f}s]")
        restore_linears(model, snap)

    # 1C. Unified HS-Sobol-SC + Two-Sided Bi-Spiking (Zero-Shot!)
    print("\n--- 1C. Unified HS-Sobol-SC + Bi-Spiking SwiGLU (Qwen2.5-0.5B Zero-Shot) ---")
    for sp in (0.50, 0.70, 0.80):
        for K in (32, 64):
            for down_rot in (False, True):
                t0 = time.time()
                replace_linears_with_sc(
                    model, mode="h_sobol_sm", K=K, scope="mlp",
                    group_scale=True, down_rotate=down_rot,
                )
                # Wrap MLPs with Bi-Spiking topk_prod
                wrappers = []
                for layer in get_transformer_blocks(model):
                    w = BiSpikingMLPWrapper(layer.mlp, kind="topk_prod", target_sparsity=sp, learnable=False)
                    w.track_sparsity = True
                    layer.mlp = w
                    wrappers.append(w)
                # Track down_proj activity specifically
                down_mods = [w.mlp.down_proj for w in wrappers]
                for dm in down_mods:
                    dm.track_activity = True
                ppl = eval_ppl(model, tokens, val_batches=4, device=device)
                actual_sp = sum(w._zeros for w in wrappers) / sum(w._total for w in wrappers)
                px_down = sum(m.bit_ones_x / m.bit_total for m in down_mods) / len(down_mods)
                pw_down = sum(m.bit_ones_w / m.bit_total for m in down_mods) / len(down_mods)
                dt = time.time() - t0
                rec = {
                    "sparsity": round(actual_sp, 4), "K": K, "down_rotate": down_rot,
                    "ppl": ppl, "ratio": ppl / dense_ppl,
                    "down_bit_ones_x": round(px_down, 4),
                    "down_bit_ones_w": round(pw_down, 4),
                    "down_and_activity": round(px_down * pw_down, 5),
                }
                out["unified"].append(rec)
                print(
                    f"  sp={actual_sp*100:4.1f}% K={K:2d} down_rot={str(down_rot):5s} | "
                    f"PPL={ppl:7.3f} (x{ppl/dense_ppl:.3f}) | down_x_ones={px_down:.4f} AND_act={px_down*pw_down:.5f} [{dt:.1f}s]"
                )
                restore_linears(model, snap)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_multimodel_suite(device="cuda"):
    print("\n================ PART 2: MULTI-MODEL FULL-NETWORK SUITE ================")
    models_spec = [
        ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B",         "~/.cache/qwen_swap/val.pt",   4, 8),
        ("SmolLM2-360M", "HuggingFaceTB/SmolLM2-360M", "~/.cache/smollm_swap/val.pt", 4, 8),
        ("GPT-2-124M",   "openai-community/gpt2",      "~/.cache/gpt2_swap/val.pt",   4, 8),
        ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B",         "~/.cache/qwen_swap/val.pt",   2, 4),
    ]

    # Mixed-K schedule: early 1/4 layers K=64 (MLP) / 32 (Attn); remaining MLPs K=32, Attn K=16
    def mixed_k_fn(layer_idx, n_layers, name):
        is_attn = name in ("q_proj", "k_proj", "v_proj", "o_proj", "c_attn") or (name == "c_proj" and False)
        is_early = layer_idx < max(2, n_layers // 4)
        if name in ("q_proj", "k_proj", "v_proj", "o_proj", "c_attn"):
            return 32 if is_early else 16
        return 64 if is_early else 32

    all_models = {}
    for tag, model_id, val_path, bs, vb in models_spec:
        print(f"\n--- Model: {tag} ({model_id}) ---")
        tokens = torch.load(os.path.expanduser(val_path))
        eval_vb = min(vb, 4)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device)
        dense_ppl = eval_ppl(model, tokens, val_batches=eval_vb, batch_size=bs, device=device)
        print(f"  Dense FP32 PPL ({eval_vb} batches x bs={bs}): {dense_ppl:.4f}")
        # Keep original state on CPU to avoid holding 2x model weights on GPU for 1.5B!
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        snap = None if tag == "Qwen2.5-1.5B" else snapshot_linears(model)
        res = {"model_id": model_id, "dense_ppl": dense_ppl, "eval_batches": eval_vb, "batch_size": bs, "runs": []}

        cfgs = [
            ("MLP  H-Sobol-SM K=16",     "h_sobol_sm", 16, "mlp", None),
            ("MLP  H-Sobol-SM K=32",     "h_sobol_sm", 32, "mlp", None),
            ("MLP  H-Sobol-SM K=64",     "h_sobol_sm", 64, "mlp", None),
            ("MLP  H-W4A4 INT4",         "h_int4",      1, "mlp", None),
            ("MLP  H-W5A5 INT5",         "h_int5",      1, "mlp", None),
            ("MLP  H-W6A6 INT6",         "h_int6",      1, "mlp", None),
            ("ALL  H-Sobol-SM K=16",     "h_sobol_sm", 16, "all", None),
            ("ALL  H-Sobol-SM K=32",     "h_sobol_sm", 32, "all", None),
            ("ALL  H-Sobol-SM K=64",     "h_sobol_sm", 64, "all", None),
            ("ALL  H-Sobol-SM Mixed-K",  "h_sobol_sm", 32, "all", mixed_k_fn),
            ("ALL  H-W4A4 INT4",         "h_int4",      1, "all", None),
            ("ALL  H-W5A5 INT5",         "h_int5",      1, "all", None),
            ("ALL  H-W6A6 INT6",         "h_int6",      1, "all", None),
        ]
        for label, mode, K, scope, mkfn in cfgs:
            t0 = time.time()
            if snap is None:
                # Reload clean weights on GPU for 1.5B so VRAM stays ~6 GB!
                del model
                gc.collect()
                torch.cuda.empty_cache()
                model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device)
            replace_linears_with_sc(
                model, mode=mode, K=K, scope=scope,
                block_size=128, group_scale=True, mixed_k_fn=mkfn,
            )
            torch.cuda.empty_cache()
            sc_mods = [m for m in model.modules() if isinstance(m, LiteralSCLinear)]
            tot_p = sum(m.in_features * m.out_features for m in sc_mods)
            avg_k = sum(m.K * m.in_features * m.out_features for m in sc_mods) / max(1, tot_p)
            ppl = eval_ppl(model, tokens, val_batches=eval_vb, batch_size=bs, device=device)
            dt = time.time() - t0
            rec = {
                "label": label, "mode": mode, "K": K, "avg_K": round(avg_k, 1),
                "scope": scope, "ppl": ppl, "ratio": ppl / dense_ppl,
            }
            res["runs"].append(rec)
            print(f"  {label:28s} (avgK={avg_k:4.1f}) | PPL={ppl:8.3f} (x{ppl/dense_ppl:.3f}) [{dt:.1f}s]")
            if snap is not None:
                restore_linears(model, snap)

        all_models[tag] = res
        del model, cpu_state
        gc.collect()
        torch.cuda.empty_cache()

    return all_models


def main():
    t0 = time.time()
    if os.path.exists(OUT_PATH):
        prev = json.load(open(OUT_PATH))
        part1 = prev.get("part1")
        if part1 is not None:
            print(f"Loaded existing Part 1 from {OUT_PATH}; running Part 2 only.")
        else:
            part1 = run_ablation_and_audit()
    else:
        part1 = run_ablation_and_audit()
        with open(OUT_PATH, "w") as fh:
            json.dump({"part1": part1}, fh, indent=2)
    part2 = run_multimodel_suite()
    with open(OUT_PATH, "w") as fh:
        json.dump({"part1": part1, "part2": part2}, fh, indent=2)
    print(f"\nDONE! Saved {OUT_PATH} in {(time.time()-t0)/60:.1f}m")


if __name__ == "__main__":
    main()
