"""
Temperature-calibrate a trained base model's logits on a chosen BPB split.

This is the control for the adaptive-spike calibration: the adaptive variant
was reported to "pass" the baseline using a parameter-free ADAPTIVE_LOGIT_SCALE
of 1.02 selected on training BPB. If an ordinary baseline improves by a similar
amount under the same post-hoc logit scaling, then the win is a calibration
artifact rather than an effect of activation sparsity.

Usage (from repo root):
  python -m experiments.calibrate_logits --variant=baseline \
      --model-tag=gfx906-d6-baseline --step=929 \
      --logit-scales 0.98 0.99 1.0 1.01 1.02 1.03 1.04
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
NANOCHAT_DIR = ROOT / "nanochat"
SCRIPTS_DIR = NANOCHAT_DIR / "scripts"
for p in (ROOT, NANOCHAT_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class ScaledHead(nn.Module):
    """Wrap a language-model head and multiply its logits by a constant."""

    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.scale = float(scale)

    def forward(self, x, *args, **kwargs):
        return self.base(x, *args, **kwargs) * self.scale


def patch_variant(variant):
    if variant == "baseline":
        return
    if variant == "adaptive":
        from experiments.models.gpt_adaptive import GPTAdaptiveSpiking

        ModelClass = GPTAdaptiveSpiking
    elif variant == "matrix_ss":
        from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking

        ModelClass = GPTMatrixStochasticSpiking
    else:
        raise ValueError(f"unsupported variant: {variant}")
    import nanochat.gpt as nanochat_gpt

    nanochat_gpt.GPT = ModelClass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument(
        "--logit-scales", type=float, nargs="+", default=[0.98, 0.99, 1.0, 1.01, 1.02, 1.03]
    )
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--split-tokens", type=int, default=5 * 524288)
    parser.add_argument("--device-batch-size", type=int, default=8)
    args = parser.parse_args()

    if any(s <= 0 for s in args.logit_scales):
        parser.error("all logit scales must be positive")
    if not 0 < args.device_batch_size:
        parser.error("device batch size must be positive")

    patch_variant(args.variant)

    from nanochat.checkpoint_manager import load_model
    from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
    from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
    from nanochat.loss_eval import evaluate_bpb
    from nanochat.tokenizer import get_token_bytes

    device_type = autodetect_device_type()
    _, _, _, _, device = compute_init(device_type)
    model, tokenizer, meta = load_model(
        "base", device, phase="eval", model_tag=args.model_tag, step=args.step
    )
    model.eval()
    token_bytes = get_token_bytes(device=device)
    sequence_len = meta["model_config"]["sequence_len"]
    tokens_per_step = args.device_batch_size * sequence_len
    steps = args.split_tokens // tokens_per_step
    if steps < 1:
        parser.error("--split-tokens is smaller than one device batch")

    original_head = model.lm_head
    has_output_scale = hasattr(original_head, "output_scale")
    head_weight = getattr(original_head, "weight", None)
    base_weight = head_weight.detach().clone() if head_weight is not None else None
    print(f"variant: {args.variant}")
    print(f"checkpoint_step: {meta['step']}")
    print(f"native_output_scale: {getattr(original_head, 'output_scale', 1.0)}")
    print(f"split: {args.split} ({steps * tokens_per_step:,} tokens)")

    results = []
    for scale in args.logit_scales:
        # Scale the logits without materialising a second (B, T, vocab) tensor:
        # fold the temperature into the head weight in place.
        if has_output_scale:
            original_head.output_scale = scale
        elif base_weight is not None:
            with torch.no_grad():
                head_weight.copy_(base_weight).mul_(scale)
        else:
            model.lm_head = ScaledHead(original_head, scale).to(device)
        loader = tokenizing_distributed_data_loader_bos_bestfit(
            tokenizer, args.device_batch_size, sequence_len, args.split, device=device
        )
        with torch.no_grad():
            bpb = evaluate_bpb(model, loader, steps, token_bytes)
        results.append((scale, bpb))
        print(f"logit_scale={scale:.4f} {args.split}_bpb={bpb:.6f}")

    best = min(results, key=lambda r: r[1])
    print(f"BEST logit_scale={best[0]:.4f} {args.split}_bpb={best[1]:.6f}")

    compute_cleanup()


if __name__ == "__main__":
    main()
