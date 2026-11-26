"""
Minimal smoke test: build each variant (depth=2, tiny size), run one forward + backward.
Run from repo root: python -m experiments.run_smoke_test
"""

import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
NANOCHAT_DIR = ROOT / "nanochat"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NANOCHAT_DIR))

import torch

def main():
    from nanochat.gpt import GPT, GPTConfig
    from experiments.models.gpt_spiking import GPTSpiking
    from experiments.models.gpt_stochastic import GPTStochastic
    from experiments.models.gpt_spiking_stochastic import GPTSpikingStochastic
    from experiments.models.gpt_adaptive import GPTAdaptiveSpiking
    from experiments.models.gpt_matrix_ss import GPTMatrixStochasticSpiking

    config = GPTConfig(sequence_len=128, vocab_size=1000, n_layer=2, n_head=2, n_kv_head=2, n_embd=64, window_pattern="L")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T = 2, 16

    for name, ModelClass, environment in [
        ("baseline", GPT, {}),
        ("spiking", GPTSpiking, {}),
        ("stochastic", GPTStochastic, {}),
        ("both", GPTSpikingStochastic, {}),
        ("adaptive", GPTAdaptiveSpiking, {}),
        ("matrix_ss", GPTMatrixStochasticSpiking, {}),
        (
            "matrix_ss_v5",
            GPTMatrixStochasticSpiking,
            {
                "MATRIX_SS_OUTLIER_FRACTION": "0.2",
                "MATRIX_SS_OUTLIER_MODE": "topk",
            },
        ),
        (
            "matrix_ss_v5_rms",
            GPTMatrixStochasticSpiking,
            {
                "MATRIX_SS_OUTLIER_FRACTION": "0.2",
                "MATRIX_SS_OUTLIER_MODE": "rms",
                "MATRIX_SS_OUTLIER_RMS_MULTIPLIER": "1.2",
            },
        ),
    ]:
        try:
            os.environ.update(environment)
            with torch.device("meta"):
                model = ModelClass(config)
            model.to_empty(device=device)
            model.init_weights()
            model.train()
            idx = torch.randint(0, config.vocab_size, (B, T), device=device)
            targets = torch.randint(0, config.vocab_size, (B, T), device=device)
            loss = model(idx, targets=targets)
            loss.backward()
            bad_gradients = [
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
                and not torch.isfinite(parameter.grad).all()
            ]
            assert not bad_gradients, f"non-finite gradients: {bad_gradients}"

            optimizer = model.setup_optimizer()
            muon_params = [
                p
                for group in optimizer.param_groups
                if group["kind"] == "muon"
                for p in group["params"]
            ]
            assert all(p.ndim >= 2 for p in muon_params), "Muon received a scalar parameter"
            assert all(torch.isfinite(p).all() for p in model.parameters()), "model contains uninitialized values"

            optimizer.step()
            bad_parameters = [
                name
                for name, parameter in model.named_parameters()
                if not torch.isfinite(parameter).all()
            ]
            assert not bad_parameters, f"optimizer produced non-finite parameters: {bad_parameters}"
            print(f"  {name}: ok (loss={loss.item():.4f}, optimizer step passed)")
        except Exception as e:
            print(f"  {name}: FAILED — {e}")
            raise
        finally:
            for key in environment:
                os.environ.pop(key, None)

    print("Smoke test passed.")

if __name__ == "__main__":
    main()
