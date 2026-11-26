"""
Evaluate a trained model (same variant as training) by patching nanochat.gpt.GPT then running base_eval.

Usage (from repo root):
  python -m experiments.eval --variant=baseline --model-tag d12 --device-batch-size=16
  torchrun --nproc_per_node=8 -m experiments.eval --variant=baseline --model-tag d24 --device-batch-size=16

All args other than --variant are passed to nanochat's base_eval (--model-tag, --device-batch-size, etc.).
"""

import sys
import argparse
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
NANOCHAT_DIR = ROOT / "nanochat"
SCRIPTS_DIR = NANOCHAT_DIR / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(NANOCHAT_DIR) not in sys.path:
    sys.path.insert(0, str(NANOCHAT_DIR))

parser = argparse.ArgumentParser()
parser.add_argument(
    "--variant",
    type=str,
    default="baseline",
    choices=[
        "baseline",
        "spiking",
        "stochastic",
        "both",
        "adaptive",
        "matrix_ss",
        "matrix_ss_v5",
        "matrix_ss_v5_rms",
    ],
)
parser.add_argument("--adaptive-threshold-scale", type=float, default=1.0)
parser.add_argument("--adaptive-logit-scale", type=float, default=1.0)
# Generic post-hoc temperature scale for any variant (baseline control for the
# adaptive logit calibration). None = leave the checkpoint's own scaling alone.
parser.add_argument("--logit-scale", type=float, default=None)
args, rest = parser.parse_known_args()
variant = args.variant
if args.adaptive_threshold_scale <= 0:
    parser.error("--adaptive-threshold-scale must be positive")
if args.adaptive_logit_scale <= 0:
    parser.error("--adaptive-logit-scale must be positive")
if args.logit_scale is not None and args.logit_scale <= 0:
    parser.error("--logit-scale must be positive")
os.environ["ADAPTIVE_THRESHOLD_SCALE"] = str(args.adaptive_threshold_scale)
os.environ["ADAPTIVE_LOGIT_SCALE"] = str(args.adaptive_logit_scale)
sys.argv = [sys.argv[0]] + rest

# Patch GPT so load_model builds the same variant as was trained
if variant != "baseline":
    if variant == "spiking":
        from experiments.models.gpt_spiking import GPTSpiking
        ModelClass = GPTSpiking
    elif variant == "stochastic":
        from experiments.models.gpt_stochastic import GPTStochastic
        ModelClass = GPTStochastic
    elif variant == "adaptive":
        from experiments.models.gpt_adaptive import GPTAdaptiveSpiking
        ModelClass = GPTAdaptiveSpiking
    elif variant == "both":
        from experiments.models.gpt_spiking_stochastic import GPTSpikingStochastic
        ModelClass = GPTSpikingStochastic
    elif variant == "matrix_ss":
        from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking
        ModelClass = GPTMatrixStochasticSpiking
    elif variant == "matrix_ss_v5":
        os.environ.setdefault("MATRIX_SS_OUTLIER_FRACTION", "0.2")
        os.environ.setdefault("MATRIX_SS_OUTLIER_MODE", "topk")
        from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking
        ModelClass = GPTMatrixStochasticSpiking
    elif variant == "matrix_ss_v5_rms":
        os.environ.setdefault("MATRIX_SS_OUTLIER_FRACTION", "0.2")
        os.environ.setdefault("MATRIX_SS_OUTLIER_MODE", "rms")
        os.environ.setdefault("MATRIX_SS_OUTLIER_RMS_MULTIPLIER", "1.2")
        from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking
        ModelClass = GPTMatrixStochasticSpiking
    import nanochat.gpt as nanochat_gpt
    nanochat_gpt.GPT = ModelClass
    print(f"Using model variant: {variant}")

sys.path.insert(0, str(SCRIPTS_DIR))
import base_eval


class _ScaledHead(torch.nn.Module):
    """Wrap lm_head to multiply logits by a constant temperature scale."""

    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.scale = float(scale)

    def forward(self, x, *args, **kwargs):
        return self.base(x, *args, **kwargs) * self.scale


if args.logit_scale is not None:
    _orig_load_model = base_eval.load_model

    def _load_model_with_scale(*load_args, **load_kwargs):
        model, tokenizer, meta = _orig_load_model(*load_args, **load_kwargs)
        # Fold the temperature into the head weight when possible: multiplying
        # the huge (B, T, vocab) logits tensor allocates a second copy that
        # OOMs the CORE eval on a 16 GB card.
        if hasattr(model.lm_head, "output_scale"):
            model.lm_head.output_scale = args.logit_scale
        elif hasattr(model.lm_head, "weight"):
            with torch.no_grad():
                model.lm_head.weight.mul_(args.logit_scale)
        else:
            model.lm_head = _ScaledHead(model.lm_head, args.logit_scale)
        print(f"Applied logit scale {args.logit_scale}")
        return model, tokenizer, meta

    base_eval.load_model = _load_model_with_scale

base_eval.main()
