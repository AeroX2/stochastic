"""Choose an adaptive-spike inference threshold using training BPB only."""

import argparse

import torch

from experiments.models.gpt_adaptive import GPTAdaptiveSpiking
import nanochat.gpt as nanochat_gpt

nanochat_gpt.GPT = GPTAdaptiveSpiking

from nanochat.checkpoint_manager import load_model
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit
from nanochat.loss_eval import evaluate_bpb
from nanochat.tokenizer import get_token_bytes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-tag", required=True)
    parser.add_argument("--step", type=int)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--logit-scales", type=float, nargs="+", default=[1.0])
    parser.add_argument("--split-tokens", type=int, default=5 * 524288)
    parser.add_argument("--device-batch-size", type=int, default=16)
    args = parser.parse_args()

    if any(scale <= 0 for scale in args.scales):
        parser.error("all scales must be positive")
    if any(scale <= 0 for scale in args.logit_scales):
        parser.error("all logit scales must be positive")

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

    spike_activations = [
        block.mlp.spike_act
        for block in model.transformer.h
        if hasattr(block.mlp, "spike_act")
    ]

    print(f"checkpoint_step: {meta['step']}")
    print(f"train_tokens_per_scale: {steps * tokens_per_step:,}")
    for threshold_scale in args.scales:
        for activation in spike_activations:
            activation.threshold_scale = threshold_scale
        for logit_scale in args.logit_scales:
            model.lm_head.output_scale = logit_scale
            loader = tokenizing_distributed_data_loader_bos_bestfit(
                tokenizer,
                args.device_batch_size,
                sequence_len,
                "train",
                device=device,
            )
            with torch.no_grad():
                bpb = evaluate_bpb(model, loader, steps, token_bytes)
            print(
                f"threshold_scale={threshold_scale:.4f} "
                f"logit_scale={logit_scale:.4f} train_bpb={bpb:.6f}"
            )

    compute_cleanup()


if __name__ == "__main__":
    main()
