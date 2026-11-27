"""Streaming 1-layer-at-a-time FP32 evaluator for Qwen3.8-27B & Qwen3.5-9B
(Qwen3_5ForConditionalGeneration: hybrid Gated DeltaNet linear_attention + full_attention).

Decodes the shared ClimbMix validation text from ~/.cache/qwen_swap/val.pt and
re-tokenizes with the target model's tokenizer (vocab 248,320) so all models are
evaluated on the exact same validation corpus.

Replaces ALL linear projections in every layer:
  - MLP: gate_proj, up_proj, down_proj
  - full_attention: q_proj, k_proj, v_proj, o_proj
  - linear_attention (Gated DeltaNet): in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj
"""

import argparse
import gc
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

from experiments.sc_snn.eval_large_streaming import SafetensorsLoader, build_causal_mask
from experiments.sc_snn.ops import BiSpikingMLPWrapper, LiteralSCLinear


def prepare_val_batches(model_id: str, n_batches: int = 4, batch_size: int = 2, seq_len: int = 512):
    """Decode a chunk of ClimbMix val text via Qwen2.5 tokenizer and re-tokenize for Qwen3.8."""
    cache_dir = os.path.expanduser("~/.cache/qwen38_swap")
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, "val.pt")
    if os.path.exists(cache_file):
        tokens = torch.load(cache_file)
    else:
        t_old = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        t_new = AutoTokenizer.from_pretrained(model_id)
        old_ids = torch.load(os.path.expanduser("~/.cache/qwen_swap/val.pt"))[:200_000].tolist()
        text = t_old.decode(old_ids, skip_special_tokens=False)
        new_ids = t_new(text, add_special_tokens=False)["input_ids"]
        tokens = torch.tensor(new_ids, dtype=torch.int32)
        torch.save(tokens, cache_file)
        print(f"Cached {tokens.numel():,} re-tokenized val tokens at {cache_file}")

    gen = torch.Generator(device="cpu").manual_seed(1234)
    batches = []
    for _ in range(n_batches):
        starts = torch.randint(0, tokens.numel() - seq_len - 1, (batch_size,), generator=gen)
        idx = starts[:, None] + torch.arange(seq_len)[None, :]
        batches.append(tokens[idx.long()].long())
    return batches


def replace_qwen35_layer_sc(layer, mode: str, K: int, layer_idx: int, block_size: int = 128):
    """Replace all MLP + full_attention/linear_attention Linear projections in one Qwen3.5/3.8 layer."""
    targets = [
        (layer.mlp, "gate_proj"),
        (layer.mlp, "up_proj"),
        (layer.mlp, "down_proj"),
    ]
    if layer.block_type == "full_attention":
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            targets.append((layer.self_attn, name))
    elif layer.block_type == "linear_attention":
        # Replace all major linear projections inside Gated DeltaNet
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
            if hasattr(layer.linear_attn, name):
                targets.append((layer.linear_attn, name))

    orig = {}
    for j, (parent, name) in enumerate(targets):
        old = getattr(parent, name)
        if not isinstance(old, nn.Linear):
            continue
        orig[(parent, name)] = old
        new = LiteralSCLinear.from_linear(
            old, mode=mode, K=K, block_size=block_size,
            group_scale=True, seed=42 + layer_idx * 17 + j, trainable=False,
        )
        setattr(parent, name, new)
    return orig


def restore_layer(orig):
    for (parent, name), mod in orig.items():
        setattr(parent, name, mod)


@torch.no_grad()
def evaluate_qwen38_streaming(model_id: str, n_batches: int = 4, batch_size: int = 2, seq_len: int = 512, device="cuda"):
    t_start = time.time()
    print(f"\n================ STREAMING FP32 EVAL: {model_id} ================")
    model_dir = snapshot_download(
        repo_id=model_id,
        allow_patterns=["config.json", "model.safetensors.index.json", "*.safetensors"],
    )
    full_cfg = AutoConfig.from_pretrained(model_dir)
    tc = full_cfg.text_config if hasattr(full_cfg, "text_config") else full_cfg
    tc._attn_implementation = "sdpa"
    loader = SafetensorsLoader(model_dir)
    batches = prepare_val_batches(model_id, n_batches=n_batches, batch_size=batch_size, seq_len=seq_len)

    n_layers = tc.num_hidden_layers
    prefix_root = "model.language_model." if loader.has("model.language_model.embed_tokens.weight") else "model."
    print(f"Loaded text_config: layers={n_layers}, hidden={tc.hidden_size}, inter={tc.intermediate_size}, vocab={tc.vocab_size}")
    print(f"Layer mix: linear_attention={tc.layer_types.count('linear_attention')}, full_attention={tc.layer_types.count('full_attention')}")

    configs = [
        ("Dense FP32",             "dense",     0,  0.0),
        ("ALL H-W4A4 INT4",        "h_int4",    1,  0.0),
        ("ALL H-W5A5 INT5",        "h_int5",    1,  0.0),
        ("ALL H-W6A6 INT6",        "h_int6",    1,  0.0),
        ("ALL HS-Sobol K=16",      "h_sobol_sm",16, 0.0),
        ("ALL HS-Sobol K=32",      "h_sobol_sm",32, 0.0),
        ("ALL HS-Sobol K=64",      "h_sobol_sm",64, 0.0),
        ("Bi-Spike 50% (0-shot)",  "bispike",   0,  0.50),
        ("Bi-Spike 70% (0-shot)",  "bispike",   0,  0.70),
        ("Bi-Spike 80% (0-shot)",  "bispike",   0,  0.80),
        ("One-Sided 0.0 (0-shot)", "onesided",  0,  0.0),
    ]

    # Initial embeddings
    embed_w = loader.get(f"{prefix_root}embed_tokens.weight", dtype=torch.float32, device=device)
    init_states = [F.embedding(x.to(device), embed_w).cpu() for x in batches]
    del embed_w
    torch.cuda.empty_cache()

    states = {name: [h.clone() for h in init_states] for name, *_ in configs}
    del init_states

    # Build rotary embeddings for Qwen3.5/3.8 (mrope / 3D position_ids support)
    rotary = Qwen3_5TextRotaryEmbedding(config=tc).to(device)
    pos_ids_1d = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    # Qwen3_5TextRotaryEmbedding expects (3, B, T) for mRoPE or (B, T)
    dummy_h = torch.zeros((batch_size, seq_len, tc.hidden_size), device=device, dtype=torch.float32)
    try:
        position_embeddings = rotary(dummy_h, pos_ids_1d)
    except Exception:
        pos_ids_3d = pos_ids_1d.unsqueeze(0).expand(3, -1, -1)
        position_embeddings = rotary(dummy_h, pos_ids_3d)
    del dummy_h
    causal_mask = build_causal_mask(seq_len, dtype=torch.float32, device=device)

    for i in range(n_layers):
        tl = time.time()
        layer = Qwen3_5DecoderLayer(tc, layer_idx=i).to(device=device, dtype=torch.float32)
        sd = loader.load_prefix_state(f"{prefix_root}layers.{i}.", dtype=torch.float32, device=device)
        layer.load_state_dict(sd, strict=True)
        layer.eval()
        del sd

        orig_mlp = layer.mlp
        # linear_attention takes attention_mask=None for unpadded causal sequences; full_attention takes 4D causal_mask
        l_mask = None if layer.block_type == "linear_attention" else causal_mask

        for name, kind, K, sp in configs:
            orig_lin = None
            if kind in ("h_int4", "h_int5", "h_int6", "h_sobol_sm"):
                orig_lin = replace_qwen35_layer_sc(layer, mode=kind, K=K, layer_idx=i, block_size=128)
            elif kind == "bispike":
                layer.mlp = BiSpikingMLPWrapper(orig_mlp, kind="topk_prod", target_sparsity=sp, learnable=False)
            elif kind == "onesided":
                layer.mlp = BiSpikingMLPWrapper(orig_mlp, kind="one_sided", tau=0.0, learnable=False)

            new_b = []
            for b_idx in range(n_batches):
                h_in = states[name][b_idx].to(device)
                h_out = layer(
                    h_in,
                    position_embeddings=position_embeddings,
                    attention_mask=l_mask,
                    position_ids=pos_ids_1d,
                    past_key_values=None,
                )
                if isinstance(h_out, tuple):
                    h_out = h_out[0]
                new_b.append(h_out.cpu())
            states[name] = new_b

            if orig_lin is not None:
                restore_layer(orig_lin)
            layer.mlp = orig_mlp

        del layer
        gc.collect()
        torch.cuda.empty_cache()
        if (i + 1) % 4 == 0 or i == n_layers - 1:
            print(f"  layer {i+1:2d}/{n_layers} ({tc.layer_types[i][:6]}) done ({time.time()-tl:.1f}s/layer, elapsed {(time.time()-t_start)/60:.1f}m)")

    norm = Qwen3_5RMSNorm(tc.hidden_size, eps=tc.rms_norm_eps).to(device=device, dtype=torch.float32)
    norm.load_state_dict(loader.load_prefix_state(f"{prefix_root}norm.", dtype=torch.float32, device=device))
    if loader.has("lm_head.weight"):
        lm_w = loader.get("lm_head.weight", dtype=torch.float32, device=device)
    else:
        lm_w = loader.get(f"{prefix_root}embed_tokens.weight", dtype=torch.float32, device=device)

    results = {"model_id": model_id, "num_layers": n_layers, "hidden_size": tc.hidden_size,
               "intermediate_size": tc.intermediate_size, "n_batches": n_batches,
               "batch_size": batch_size, "seq_len": seq_len, "runs": []}
    dense_ppl = None
    for name, kind, K, sp in configs:
        tot_loss, tot_tok = 0.0, 0
        for b_idx in range(n_batches):
            h = norm(states[name][b_idx].to(device))
            x_tgt = batches[b_idx].to(device)
            # Chunk sequence by 128 to keep huge 248K vocab logits small in VRAM
            for s0 in range(0, seq_len - 1, 128):
                s1 = min(seq_len - 1, s0 + 128)
                logits = F.linear(h[:, s0:s1, :], lm_w)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x_tgt[:, s0 + 1:s1 + 1].reshape(-1), reduction="sum")
                tot_loss += loss.item()
                tot_tok += x_tgt[:, s0 + 1:s1 + 1].numel()
                del logits
            del h
        ppl = math.exp(tot_loss / tot_tok)
        if name == "Dense FP32":
            dense_ppl = ppl
        ratio = ppl / dense_ppl if dense_ppl else 1.0
        results["runs"].append({"label": name, "kind": kind, "K": K, "sparsity": sp,
                                "ppl": round(ppl, 4), "ratio": round(ratio, 4)})
        print(f"  {name:26s} | PPL={ppl:10.3f} (x{ratio:7.3f})")

    del norm, lm_w, states, rotary, position_embeddings, causal_mask
    gc.collect()
    torch.cuda.empty_cache()
    results["dense_ppl"] = dense_ppl
    results["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--tag", default="Qwen3.8-27B")
    p.add_argument("--out", default="experiments/sc_snn/results/large_models_suite.json")
    args = p.parse_args()

    res = evaluate_qwen38_streaming(args.model)
    all_out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    all_out[args.tag] = res
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(all_out, fh, indent=2)
    print("Saved", args.tag, "to", args.out)


if __name__ == "__main__":
    main()
