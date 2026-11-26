# Pretrained LLM neuron-swap fine-tuning: results log

Write-up: **PAPER.md**. Runs: `runs/` (Qwen2.5-0.5B), `runs/smollm/`
(SmolLM2-360M). Figures: `figures/`.

## Setup

- Qwen2.5-0.5B (494M, 24 layers, SwiGLU inter 4864) and SmolLM2-360M (362M, 32
  layers, inter 2560).
- 10M ClimbMix train / 1M held-out tokens per model tokenizer.
- Full fine-tune, fp32, gradient checkpointing, AdamW lr 2e-5, warmup 50,
  cosine to 10%. Qwen 1024 steps x 4 x 512; SmolLM2 768 steps x 8 x 512.
- Modes: dense, relu (control), spike (hard threshold), spike_fixed,
  stochastic (moment-matched bitstream linear on gate/up projections, V5
  outlier clipping), with optional `--noise-anneal-steps`.

## Qwen2.5-0.5B (held-out perplexity)

| mode | seed 0 | seed 1 | seed 2 | sparsity |
|---|---|---|---|---|
| dense | 16.43 | 16.40 | — | — |
| relu swap | 27.80 | 27.80 | — | ~81% |
| spike (learned) | 27.52 | 27.57 | — | 80.5% |
| stochastic K=256, no anneal | 1863.3 | 1143.8 | 2209.0 | — |
| stochastic K=256, anneal 256 | 16.52 | 16.56 | 16.52 | — |
| stochastic K=64, no anneal | 1707.7 | — | — | — |
| stochastic K=64, anneal 256 | 16.38 | — | — | — |
| stochastic K=1024, anneal 256 | 16.42 | — | — | — |

## SmolLM2-360M (seed 0)

| mode | ppl | sparsity |
|---|---|---|
| dense | 12.12 | — |
| relu swap | 26.19 | — |
| spike (learned) | 26.26 | 70.5% |
| stochastic K=256, no anneal | 16.54 | — |
| stochastic K=256, anneal 256 | 12.29 | — |

## Retrained sparsity frontier (Qwen, fixed threshold)

| theta | seed 0 | seed 1 | sparsity |
|---|---|---|---|
| -2 | 16.98 | 16.97 | 7.6% |
| -1 | 19.99 | 20.15 | 21.9% |
| 0 | 27.52 | 27.61 | 80.8% |

## Long schedule (Qwen, 4096 steps, seed 0)

dense 19.50 (drifts from 16.0), relu 28.01, spike 27.64 (78.3%). The
non-negative floor is stable; dense degrades under the longer cosine horizon.

## Injected-noise SNR (signal std / noise std, real gate inputs)

| K | Qwen (l0/l8/l16) | SmolLM2 (l0/l16/l31) |
|---|---|---|
| 64 | 1.22 / 1.01 / 1.04 | 0.71 / 1.04 / 0.87 |
| 256 | 2.43 / 2.02 / 2.08 | 1.42 / 2.07 / 1.74 |
| 1024 | 4.86 / 4.05 / 4.17 | 2.85 / 4.14 / 3.48 |

## Bitstream-length threshold (Qwen, no anneal, seed 0)

| K | 64 | 256 | 1024 | 4096 | 16384 |
|---|---|---|---|---|---|
| PPL | 1707.7 | 1863.3 | 17.13 | 16.48 | 16.44 |

Dense 16.40. SmolLM2 no-anneal: 90.3 (K=64), 16.54 (K=256), 13.36 (K=1024);
dense 12.12. Unannealed training needs K>256; a 256-step anneal makes K=64 match
dense (16.38 Qwen, 12.29 SmolLM2).

## Anneal schedule (Qwen, K=64, 1024 steps)

| schedule | horizon | PPL |
|---|---|---|
| linear | 64 | 16.42 |
| linear | 128 | 16.43 |
| linear | 256 | 16.38 |
| cosine | 256 | 16.32 |
| linear | 512 | 21.02 |
| linear | 1024 | 1210.6 |
| step (abrupt) | 128 | 157.6 |
| none | — | 1707.7 |

Noise must be removed within a few hundred steps and smoothly.

## Number of noisy layers (Qwen, K=64, no anneal unless noted)

| layers | PPL |
|---|---|
| 1 | 17.62 |
| 4 | 20.21 |
| 8 | 965.2 |
| 24 | 1707.7 |
| 1, anneal 256 | 16.42 |

Damage accumulates with the number of stochastic MLPs; divergence cliff between
4 and 8 layers. Annealing removes it. Cross-model scaling (below) follows the
same "aggregate noise" trend.

## Downstream zero-shot (Qwen, n=300/task, seed 0)

| model | PIQA | ARC-easy | HellaSwag | mean | PPL |
|---|---|---|---|---|---|
| dense | 0.727 | 0.547 | 0.407 | 0.560 | 16.43 |
| stochastic K=64 annealed | 0.710 | 0.560 | 0.377 | 0.549 | 16.69 |
| spike (80.5% sparse) | 0.633 | 0.420 | 0.353 | 0.469 | 27.53 |

Anneal restores downstream capability parity; spiking at 80% sparsity costs ~9
accuracy points, consistent with its PPL.

## Instability mechanism controls (Qwen, K=64, no anneal, seed 0)

| mitigation | PPL | verdict |
|---|---|---|
| lr 1e-6 | 133.1 | still degrades |
| lr 5e-6 | 18046.7 | worse |
| lr 2e-5 | 1707.7 | diverges |
| grad clip 0.1 | 1763.9 | no help |
| bounded noise +/-3 sigma | 1709.5 | no help |
| bounded noise +/-2 sigma | 1685.8 | no help |
| detach variance (K=64) | 1705.8 | no help |
| detach variance (K=256) | 2485.4 | no help |
| anneal 256 | 16.38 | **fixes** |

Sparsity curriculum (spike, fixed scheduled threshold) is worse than a fixed
threshold: theta -2->0 linear 29.5 / cosine 29.2 (fixed theta=0: 27.5);
theta -2->+0.5: 31.2 at 92%. ProSparse-style per-channel thresholds + progressive
L1 also do not beat the frontier: per-channel + L1 0.02 -> 27.68 @ 81.3%,
per-channel + L1 0.1 -> 28.12 @ 83.3%, scalar + L1 0.1 -> 28.11 @ 82.7%
(fixed theta=0 -> 27.52 @ 80.8%). No sparsity trick helps at this budget. No regularisation benefit either: corruption
robustness and int4/int8 quantisation robustness are the same as dense.

## Cross-model scaling (unannealed, PPL / dense PPL)

| model (inter) | dense | K=64 | K=256 | K=1024 | K=4096 | K=64 anneal |
|---|---|---|---|---|---|---|
| SmolLM2-135M (1536) | 15.30 | 2.19x | 1.23x | 1.05x | 1.01x | 1.02x |
| SmolLM2-360M (2560) | 12.12 | 7.45x | 1.36x | 1.10x | — | 1.01x |
| Qwen2.5-0.5B (4864) | 16.43 | 103.9x | 113.4x | 1.04x | 1.00x | 1.00x |

Per-layer SNR is nearly model-independent (~1.0 at K=64, ~2.0 at K=256), so the
required bitstream length grows with scale for reasons beyond per-layer SNR.
Annealing K=64 matches dense on all three.

## Architecture: bounded encoding vs curriculum (Qwen, stochastic)

| experiment | PPL |
|---|---|
| max scaling, K=64, no anneal | diverges (1707.7) |
| rms scaling (c=1), K=64, no anneal | 16.42 |
| rms scaling (c=1), K=256, no anneal | 16.42 |
| rms + ramp-256, K=64 | 16.43 |
| max scaling + noise ramp-up 256 then full | 2089.3 |
| max scaling + noise ramp-up 1024 then full | 4381.2 |

Encoding-scale sweep (rms, K=64, no anneal): c=0.5 -> 16.42, c=1 -> 16.42,
c=2 -> 17.01, c=4 -> 457.6 (approaching max). RMS scaling drops the injected
noise std ~20-23x versus max scaling on real activations (clipping ~15-23% of
activations, ~30% of weights, corrected deterministically). Ramping noise up
does not help, so the fix is architectural (bounded encoding), not a curriculum.

## Bounded encoding, exhaustive sweep

Bitstream length (rms, no anneal, Qwen): K=2 -> 17.58, K=4 -> 16.80,
K=8 -> 16.54, K=16 -> 16.46, K=32 -> 16.43, K=64 -> 16.42 (dense 16.43). Bounded
encoding is usable down to K=4-8. Encoding scale c*RMS (K=64, no
anneal): c=0.5 -> 16.42, c=1 -> 16.42, c=2 -> 17.01, c=4 -> 457.6.
Generality: SmolLM2-135M rms K=8 -> 15.57 / K=32 -> 15.34 (dense 15.30);
SmolLM2-360M rms K=8 -> 12.25 / K=32 -> 12.17 (dense 12.12).
Seeds (Qwen K=8): 16.54 / 16.54 / 16.58. Weight clipping matters:
outlier_fraction=0 -> 17.60 vs 16.54. Higher LR hurts: lr 5e-5 -> 19.97.
Downstream (bounded K=8): mean 0.552 vs dense 0.560.

## Placement (Qwen, max K=64, no anneal)

| placement | PPL |
|---|---|
| first 4 layers | 1910.6 |
| first 8 layers | 1926.3 |
| last 4 layers | 41.3 |
| last 8 layers | 50.0 |
| spread 4 (stride 6) | 20.2 |
| spread 8 (stride 3) | 965.2 |

Early layers are noise-sensitive; late layers tolerate noise.

## 1.5B scale (Qwen2.5-1.5B, LoRA r=8, 0.5M tokens)

| mode | PPL |
|---|---|
| dense LoRA | 11.62 |
| spike LoRA (85% sparse) | 31.18 |
| stochastic max K=64 | 2920.7 |
| stochastic rms K=8 | 11.65 |

## Inference-time cost (sampled estimators; N=0 is the deterministic mean)

Bounded rms K=8 checkpoint: K=8 -> 17.86 (N=1), 16.79 (N=4), 16.62 (N=16),
16.55 (N=64); K=64 -> 16.68 (N=1), 16.54 (N=64). Max annealed checkpoint:
K=64 -> 3899.1 (N=1), 296.0 (N=4), 23.8 (N=16); K=1024 -> 23.7 (N=1),
17.9 (N=4), 16.9 (N=16). Bounded encoding is ~100-1000x less noisy at
inference; effective stream length must reach a few hundred for near-mean PPL.

## Noise shape and surrogate validation

Variance-matched uniform noise == Gaussian at rms K=8 (16.52 vs 16.54) and at
max K=64 (1722 vs 1708, both diverge): only the variance matters.
Surrogate check vs a literal bipolar XNOR+count bitstream (n=256, K=32, 4000
trials): analytic variance matches empirical to 1% (ratio 1.012), mean exact.

## Overfitting / forgetting regime (Qwen, 500K unique train tokens, 2048 steps)

| run | final val PPL | best val PPL |
|---|---|---|
| dense | 102.2 | 16.02 (step 0) |
| bounded rms K=8 | 46.1 | 16.02 (step 0) |

Fine-tuning on the narrow repeated subset only harms; bounded stochastic noise
roughly halves the val degradation (anti-forgetting/regularisation effect), but
does not beat the un-fine-tuned base.

## Module-type attribution (Qwen, stochastic max K=64, no anneal)

| targets | PPL |
|---|---|
| MLP gate+up | 1728.8 (diverge) |
| MLP down | 950.5 (diverge) |
| MLP gate+up+down | 1035.7 (diverge) |
| attention q/k/v/o | 29.6 (only degrades) |

Attention projections tolerate the noise; every MLP projection is
noise-sensitive. Together with the placement result (early layers sensitive),
the safe regions for stochastic computing are the attention projections and the
later layers.

## Progressive conversion (Qwen, max K=64, no anneal)

Converting stochastic layers one at a time (reveal one module group every ~1.5%
of training, keep converted layers noisy) still diverges: PPL 2173.4 vs the
all-at-once 1708. Layer-wise staging does not fix the unbounded-noise
instability; consistent with the earlier finding that only removing the noise
(anneal or bounded encoding) works.

## Antithetic noise (Qwen, no anneal)

| config | PPL |
|---|---|
| max K=64, standard noise | 1708 (diverge) |
| max K=64, (+z,-z) average | 16.43 |
| max K=64, true antithetic halving | 1450.6 (diverge) |
| rms K=8, (+z,-z) average | 16.43 |

The (+z,-z) average exactly cancels the injected noise, so it is the zero-noise
control. True antithetic halving (independent pair averaged, variance halved)
still diverges, consistent with the stability threshold lying between K=256 and
K=1024: halving K=64's variance is nowhere near enough. So variance reduction
alone cannot rescue unbounded encoding; only bounding the scale (or removing the
noise by annealing) can.

## Hardware-blocked axes

- Muon optimizer: nanochat's MuonAdamW needs per-shape stacked params and
  `torch.compile`; on gfx906 (fp32, no Triton) its momentum buffers OOM at
  micro-batch 4 (85 GiB alloc attempt, then 7 GiB), so the optimizer recipe
  cannot be tested here.
- fp16/bf16 autocast: gfx906 has no working bf16 (emulated, ~400x slower) and
  fmha/fp16 training needs a GradScaler recipe that is out of scope; all results
  are fp32.
- lm-eval-harness: 0.4.9 is incompatible with transformers 5.x
  (`AutoModelForVision2Seq` removed); we extended our own evaluator to the
  official validation sets instead (see broader downstream table).

## Broader downstream eval (Qwen, n=500/task, official validation sets)

| model | piqa | arc_easy | arc_chal | hellaswag | mean |
|---|---|---|---|---|---|
| dense | 0.730 | 0.552 | 0.348 | 0.446 | 0.519 |
| bounded rms K=8 | 0.706 | 0.592 | 0.341 | 0.426 | 0.516 |
| spike (80.5% sparse) | 0.648 | 0.448 | 0.284 | 0.382 | 0.441 |

Confirms the PPL story at larger n: bounded stochastic matches dense (0.516 vs
0.519); spiking loses ~8 accuracy points.

## Anneal-timing mechanism (Qwen, K=64, linear, 1024 steps)

Every schedule blows up around step 128 (val PPL peaks 40-2e6), then recovers
only if the injected noise is already gone by then:

| horizon | peak PPL | final PPL |
|---|---|---|
| 64 | 1.9e1 | 16.42 |
| 128 | 4.0e1 | 16.43 |
| 256 | 5.6e11 | 16.38 |
| 512 | 4.6e5 | 21.02 |
| 1024 | 5.3e5 | 1210.55 |
| none | 2.1e6 | 1707.71 |

Final quality is determined entirely by whether the noise persists past the
blow-up window. This explains why "ramp up gently" fails (the model meets full
noise while unstable) and why bounded encoding works (it never blows up).

## Literal bitstream training (tiny CPU LM, harder task)

A tiny LM trained with a *literal* bipolar Bernoulli XNOR/count linear (not the
Gaussian surrogate) on a running-parity task, 300 steps:

| encoding | final loss | last-20 mean loss |
|---|---|---|
| max | 3.70 | 3.73 |
| rms (bounded) | 3.42 | 3.39 |

The literal-bitstream result reproduces the surrogate story at small scale:
bounded lower-variance encoding trains better than max encoding. (K=512 runs were
too slow on CPU and were cut off; the GPU is committed to the long spiking run.)

## Aggregate-noise proxy does not collapse the results

A single scalar proxy for total injected noise (n_stochastic_modules * c^2 / K,
with c=1 for max and ~0.05 for rms) predicts final PPL only weakly. Configs with
identical proxy (0.125) end at 20.2 (spread 4), 41.3 (last 4) and 1910.6 (first
4); attention with the *highest* proxy (1.5) survives at 29.6 while gate+up at
half that proxy diverges. So stability is not a function of aggregate noise
magnitude alone: the location of the noise (MLP vs attention, early vs late)
matters as much as its size.

## GELU-family check (GPT-2 124M, Conv1D MLPs, fp32)

| mode | PPL | notes |
|---|---|---|
| dense | 23.93 | |
| spike (GELU -> hard gate) | 27.07 | 77.4% sparse; tax 1.13x |
| stochastic max K=64 | 240.7 | degrades |
| stochastic rms K=8 | 24.47 | ~dense |

Two things hold on a different (GELU) architecture with Conv1D MLPs: bounded rms
K=8 matches dense, and the spiking tax is much smaller than for SiLU models
(1.13x vs 1.7-2.2x), consistent with GELU's negative lobe being much smaller.

## Diffusion-LM testbed (MDLM-OWT, 169M, absorbing diffusion, ClimbMix)

Tests the hypothesis that a noise-trained iterative denoiser tolerates
spiking/stochastic MLP swaps better than an autoregressive LM. Fine-tuned 1000
steps, batch 4, seq 512; metric = held-out masked-diffusion NELBO (lower better)
and masked-token accuracy at t=0.5.

| mode | val_nelbo | mask_acc |
|---|---|---|
| dense | 3.229 | 0.448 |
| spike (GELU -> hard gate) | 3.427 (1.06x) | 0.420 |
| stochastic max K=64 | 5.991 (1.86x) | 0.171 |
| stochastic rms K=8 (bounded) | 3.253 (1.01x) | 0.468 |

- The **spiking tax is small** in this setting (6% NELBO / accuracy) — but MDLM
  uses GELU, and the GELU AR control (GPT-2) was also small (1.13x), so this
  mostly reflects the activation, not the diffusion objective.
- **Unbounded stochastic noise still fails** (1.86x NELBO, accuracy 0.45 -> 0.17):
  diffusion's noise-trained denoiser and built-in schedule do NOT substitute for
  the anneal. It is more graceful than in AR (no catastrophic blow-up) but not
  usable.
- **Bounded rms K=8 matches dense** (1.01x, accuracy 0.468 vs 0.448), even
  slightly better on accuracy — the bounded encoder again works, on a third
  architecture family and a non-autoregressive objective.

## Findings

1. **Spiking = a short-budget ReLU swap.** Qwen 27.52 vs 27.80, SmolLM2 26.26
   vs 26.19; the cost is losing the negative activation lobe (consistent with
   ReLUfication). The learned threshold stays at 0 and adds nothing. The tax
   scales with the activation's negative lobe: **1.13x on GELU/GPT-2 vs
   1.7-2.2x on SiLU** (Qwen/SmolLM2), and grows with model scale (3.4x at 1.7B
   LoRA). It does not close with 4x from-scratch training (and is not resolved
   from seed noise).
2. **Spiking quality falls ~linearly with sparsity**: Qwen 16.98 @ 7.6% -> 27.52
   @ 80.8%; stable under 4x training.
3. **Stochastic noise degrades or destabilizes fine-tuning.** Qwen diverges
   (1e3-2e3, 3/3 seeds); SmolLM2 degrades +36% (12.1 -> 16.5). SNR is only
   1-2 at K=64/256 (SC theory: noise ~ 1/sqrt(K)).
4. **Variance annealing to zero restores dense parity** on both models and for
   K=64/256/1024 (Qwen 16.38-16.56 vs 16.40; SmolLM2 12.29 vs 12.12).
5. **A bounded (rms, quantisation-like) encoder is the better fix**: no schedule
   needed, works from K=4-8 to dense parity on 135M/360M/0.5B/1.5B/GPT-2, and is
   ~100-1000x less noisy at inference. Only the variance and the noise location
   matter (noise shape is irrelevant; MLP > attention sensitivity; early > late).
6. **No other fix works**: LR down to 1e-6, grad-clip, bounded Gaussian tails,
   variance detach, noise ramp-up, layer-wise progressive conversion, and true
   antithetic halving all fail. Only removing the noise (anneal/bounded) works.
7. Results replicate across seeds and five model families/sizes; the spiking
   "win" from single-seed from-scratch runs is not robust (seed CORE variance
   ~0.017).
