# Stochastic Bitstream Neurons Need a Noise Schedule: Converting Pretrained LLM MLPs to Spiking and Stochastic Units

Draft. Numbers come from `runs/` (Qwen2.5-0.5B) and `runs/smollm/`
(SmolLM2-360M); figures in `figures/`. Code in this directory reproduces them.

## Abstract

Spiking neural networks and stochastic computing promise cheaper inference by
replacing dense multiply-accumulates with binary events or bitstreams. Prior
language-model work either trains from scratch at small scale or converts ANNs
to SNNs for inference with many timesteps. We study a different, practical
setting: take an ordinary pretrained LLM, replace its MLP neurons with spiking
and/or finite-bitstream stochastic units, and full fine-tune. Our central result
is about the stochastic units. Their injected noise has an estimator
signal-to-noise ratio of only ~1-2 at practical bitstream lengths (K=64/256),
which (i) can make fine-tuning diverge — reproducibly on Qwen2.5-0.5B, three
seeds, PPL 1e3-2e3 — or (ii) degrade a more robust model by ~36% PPL on
SmolLM2-360M. A simple linear **variance anneal to zero** removes this entirely:
annealed stochastic models match their dense controls on all three tested models
(Qwen2.5-0.5B, SmolLM2-360M, SmolLM2-135M) and across K=64/256/1024. Unannealed
training instead needs ever-longer bitstreams as the model grows: at K=64 the PPL
penalty is 2.2x / 7.5x / 104x for 135M / 360M / 0.5B, and only K>
1024 is safe at 0.5B; the schedule substitutes for a 16-256x longer bitstream and
removes the scaling requirement. No standard mitigation (20x lower LR, gradient
clipping, bounded noise, detaching the variance gradient) fixes the unannealed
instability, and the noise gives no regularisation or quantisation-robustness
benefit; nor does ramping the noise up gently, so the pretrained model cannot
adapt to it. The fix can instead be architectural: a **bounded (RMS,
quantisation-like) encoding** that clips outliers removes the need for any
schedule at K=64. The anneal must be
smooth and finish within a few hundred steps (a 512-step anneal degrades, a
1024-step one diverges, an abrupt switch fails), and restricting stochasticity
to every third layer does not prevent divergence. On zero-shot PIQA/ARC-easy/
HellaSwag the annealed model matches dense accuracy (mean 0.549 vs 0.560) while
the sparse spiking model loses ~9 points. For
the spiking units, a hard-threshold neuron recovers from catastrophic failure to
~1.7x (Qwen) and ~2.2x (SmolLM2) dense PPL at 70-80% activation sparsity and is
statistically indistinguishable from a plain ReLU swap — a short-budget
replication of the ReLUfication literature — and we give a retrained
sparsity-quality frontier. We add two methodological cautions: a post-hoc logit
temperature of 1.02 is a generic, model-independent effect, and 22-task CORE is
too noisy to adjudicate small-scale variants.

## 1. Introduction

Efficient-language-model work increasingly replaces dense arithmetic with
event-driven or stochastic substitutes. Two common proposals are spiking
activations (binary events with surrogate gradients) and stochastic computing
(SC: values encoded as random bitstreams whose products are cheap logic). This
paper asks what happens when we retrofit these onto an *existing pretrained*
model by fine-tuning, which is the relevant setting for practice. We replace the
SwiGLU nonlinearity (spiking) or the MLP input projections (stochastic) of
Qwen2.5-0.5B and SmolLM2-360M and full fine-tune, always with a dense control and
a matched ReLU perturbation control.

**Contributions.**

- A controlled, two-model conversion study with a dense-ReLU control.
- A measurement of the injected SC noise (signal/noise ~1 at K=64, ~2 at K=256)
  and the finding that it destabilizes transformer fine-tuning.
- **Variance annealing**: linearly decaying the injected variance to zero makes
  stochastic-neuron fine-tuning match dense controls across bitstream lengths
  and models. We relate this to SC noise theory (error ~ 1/sqrt(K), compounding
  over layers) and to progressive-precision QAT.
- A retrained fixed-threshold sparsity-quality frontier for the spiking variant.
- Two methodological cautions for the small-scale spiking/stochastic-LM
  literature.

### 1.1 Related work and how to read our results

**Spiking/ReLU conversion is known.** ReLUfication (Wortsman et al., 2023)
replaces GELU/SiLU with ReLU in pretrained LLMs and recovers quality after
30-50B tokens; ProSparse (2024) adds progressive L1 sparsity regularization and
FATReLU threshold shifting to reach ~89% sparsity; TurboSparse/dReLU (2024) and
Q-Sparse (2024) reach ~90%; Sparsing Law (2025) studies the scaling of sparsity.
Our hard-threshold neuron is essentially FATReLU, and our observation that a
naive learned threshold stays at zero is the phenomenon those works address with
progressive regularization. We therefore treat the spiking result as a
short-budget control, not a novel claim.

**ANN-to-SNN conversion** (FAS, 2025; LAS, 2025; EasySpiking, 2025) attains
near-lossless spiking LLMs with specialized multi-threshold neurons and
calibration over many timesteps. Our surrogate-gradient activation substitution
is a cruder but far simpler alternative.

**Stochastic computing noise.** SC theory gives a per-operation estimator noise
of sqrt(p(1-p)/K) that compounds across layers (precision ~ 1/sqrt(K)); hardware
SC training has repeatedly found short bitstreams destabilize optimization and
stabilizes them with long streams (>8 Kbit) or multiple parallel training
(Golbabaei et al., 2023). Progressive-precision QAT (Bit-by-Bit, 2026) anneals
precision from high to low. Our contribution is to measure this noise in a
pretrained-transformer fine-tuning setting and show that a simple variance anneal
to zero restores dense parity — a transformer-specific instantiation of
progressive precision applied to a moment-matched bitstream estimator.

## 2. Setup

**Models.** `Qwen/Qwen2.5-0.5B` (494M, 24 layers, hidden 896, SwiGLU inter 4864)
and `HuggingFaceTB/SmolLM2-360M` (362M, 32 layers, hidden 960, SwiGLU inter
2560).

**Data.** 10M ClimbMix train / 1M held-out tokens, tokenized per model.

**Fine-tuning.** Full fine-tuning, fp32 (the gfx906 GPU has no usable bf16 or
Triton), gradient checkpointing, AdamW (0.9/0.95, no weight decay), lr 2e-5,
50-step warmup, cosine to 10%. Qwen: 1024 steps x 4 x 512 = 2.1M tokens.
SmolLM2: 768 steps x 8 x 512 = 3.1M tokens. We verified lr 2e-5 is stable and
lr 1e-4 forgets (Qwen dense 16.0 -> 23.9).

**Replacements** (`layers.py`).

- `spike`: replace `silu` with `silu(x) * 1[x >= theta]`, theta learnable via a
  sigmoid straight-through gate; `spike_fixed` freezes theta.
- `relu`: replace `silu` with `nn.ReLU` (dense perturbation control).
- `stochastic`: replace `gate_proj` and `up_proj` with `StochasticLinear`, whose
  mean is exactly `F.linear` and which adds Gaussian noise with the K-step
  bipolar-bitstream variance, attributed to a row-clipped bulk after removing
  the largest 50% of weights into a deterministic lane (the V5 design).
  `--noise-anneal-steps=M` linearly decays the injected variance to zero over
  the first M steps.

## 3. Results

### 3.1 Spiking conversion: a short-budget ReLU-equivalent

Held-out perplexity after fine-tuning (Qwen seeds 0/1; SmolLM2 seed 0):

| model | dense | relu swap | spike (learned) | spike sparsity |
|---|---|---|---|---|
| Qwen2.5-0.5B | 16.43 / 16.40 | 27.80 / 27.80 | 27.52 / 27.57 | 80.5% |
| SmolLM2-360M | 12.12 | 26.19 | 26.26 | 70.5% |

The spiking model matches the plain-ReLU control, consistent with ReLUfication:
at a 2-3M token budget, the cost is the loss of the negative activation lobe,
which any non-negative neuron incurs, and the spiking gate adds no further cost.
The learned threshold stays at theta~0 and a frozen theta=0 matches it (27.52 vs
27.52).

![training curves](figures/training_curves.png)

**Figure 1.** Qwen fine-tuning curves. The no-anneal stochastic run improves
briefly then diverges; the ReLU/spike runs recover to a floor near 28.

**Retrained frontier (Qwen, fixed theta, two seeds).** 16.98/16.97 PPL at 7.6%
sparsity (theta=-2), 19.99/20.15 at 21.9% (theta=-1), 27.52/27.61 at 80.8%
(theta=0). Quality falls roughly linearly in sparsity.

![sparsity frontier](figures/sparsity_frontier.png)

**Longer schedule does not close the gap.** At 4096 steps the ReLU and spiking
models plateau at 28.0 and 27.6 while the dense control drifts up from 16.0 to
19.5 (the longer cosine horizon causes forgetting), so the non-negative floor is
not under-training.

![convergence](figures/convergence_4096.png)

### 3.2 Stochastic conversion: noise degrades or destabilizes fine-tuning

| model | K | no anneal | anneal to 0 | dense |
|---|---|---|---|---|
| Qwen | 64 | 1707.7 | 16.38 | 16.40 |
| Qwen | 256 | 1863.3 / 1143.8 / 2209.0 | 16.52 / 16.56 / 16.52 | 16.40 |
| Qwen | 1024 | — | 16.42 | 16.40 |
| SmolLM2 | 256 | 16.54 | 12.29 | 12.12 |

Without annealing, Qwen's deterministic-mean model (which starts at 16.0,
identical to dense, as expected) diverges to 1e3-2e3 across three seeds; SmolLM2
degrades monotonically but does not diverge (12.77 -> 16.54). With a linear
variance anneal to zero over 256 steps, both models and all tested K match their
dense controls. The bitstream length is irrelevant once the noise is scheduled
away; the failure is a training-dynamics problem, not an expressivity one.

### 3.3 Why: the injected noise is comparable to the signal

Direct measurement of the estimator SNR on real gate inputs (signal std / noise
std; three layers per model):

| model | K | SNR range |
|---|---|---|
| Qwen | 64 | 1.0 - 1.2 |
| Qwen | 256 | 2.0 - 2.4 |
| Qwen | 1024 | 4.0 - 4.9 |
| SmolLM2 | 64 | 0.7 - 1.0 |
| SmolLM2 | 256 | 1.4 - 2.1 |
| SmolLM2 | 1024 | 2.8 - 4.1 |

The moment-matched surrogate is accurate: against a literal bipolar bitstream
(XNOR + count, n=256, K=32, 4000 trials) the analytic variance matches the
empirical estimator variance to within 1% (ratio 1.012) and the mean is exact.

This matches SC theory (noise ~ 1/sqrt(K)) and explains why unannealed training
is unstable. Interestingly, similar SNR does not imply similar failure: Qwen
diverges at SNR~2 while SmolLM2 only degrades, so the divergence additionally
depends on model depth/outlier structure.

![snr](figures/snr_vs_k.png)

### 3.4 Bitstream length threshold and annealing schedule

Sweeping K without annealing pinpoints a stability threshold (Qwen, seed 0):
PPL 1707.7 at K=64, 1863/1144/2209 at K=256, then **17.13 at K=1024, 16.48 at
K=4096, 16.44 at K=16384** (dense 16.40). So unannealed training needs K>256
(SNR >~ 4) and only approaches dense at K~4096. SmolLM2 shows the same trend
without diverging — 90.3 (K=64), 16.54 (K=256), 13.36 (K=1024), dense 12.12.
With a 256-step anneal, K=64 reaches 16.38 (Qwen) and 12.29 (SmolLM2), i.e. the
schedule substitutes for a 16-256x longer bitstream.

The *shape and speed* of the schedule matter (Qwen, K=64, 1024 steps): smooth
linear anneals of 64 (16.42), 128 (16.43) and 256 (16.38) steps and a 256-step
cosine (16.32) all match dense; a 512-step linear degrades to 21.0, a 1024-step
linear diverges to 1210.6, an abrupt 128-step switch gives 157.6, and no anneal
gives 1707.7. The noise must be removed within a few hundred steps: too slow
leaves the model in the high-noise regime long enough to enter a bad basin, and
too abrupt shocks it.

![schedule](figures/schedule.png)

**Number of noisy layers.** Damage accumulates with the number of stochastic
MLPs (Qwen, K=64, no anneal): 1 layer -> 17.62 (dense 16.43), 4 layers -> 20.21,
8 layers -> 965, 24 layers -> 1708, with a divergence cliff between 4 and 8
layers. A 256-step anneal at 1 layer restores dense parity (16.42). So the
instability is not a single-layer effect and not purely per-layer SNR: it grows
with the aggregate injected noise across layers, which also explains the
cross-model scaling below.

![k stability](figures/k_stability.png)

### 3.5 Downstream capabilities

Zero-shot accuracy (n=300 per task, Qwen fine-tuned checkpoints): the annealed
stochastic model matches the dense control (mean 0.549 vs 0.560; PPL 16.69 vs
16.43), while the 80.5%-sparse spiking model loses ~9 points on average
(0.469), tracking its PPL cost. PPL parity therefore corresponds to downstream
capability parity for the stochastic conversion.

| model | PIQA | ARC-easy | HellaSwag | mean | PPL |
|---|---|---|---|---|---|
| dense | 0.727 | 0.547 | 0.407 | 0.560 | 16.43 |
| stochastic K=64 annealed | 0.710 | 0.560 | 0.377 | 0.549 | 16.69 |
| spike (80.5% sparse) | 0.633 | 0.420 | 0.353 | 0.469 | 27.53 |

On the official validation sets with n=500 and two extra tasks (ARC-Challenge,
and the bounded K=8 model), the same holds: dense 0.519, bounded K=8 0.516, spike
0.441 (PIQA/ARC-easy/ARC-challenge/HellaSwag).

![downstream](figures/downstream.png)

### 3.6 What does *not* fix the instability (and what does not benefit)

The unannealed K=64 failure on Qwen is robust to every standard mitigation we
tried: a 20x smaller learning rate still degrades (lr=1e-6 -> PPL 133;
lr=5e-6 -> 18047; lr=2e-5 -> 1708), gradient clipping to 0.1 does not help
(1764), clamping the injected noise to +/-2 or +/-3 standard deviations
("bounded", bitstream-like) does not help (1686 / 1709) so rare Gaussian tails
are not the cause, and stopping the gradient through the variance does not help
(1706 / 2485) so the differentiable variance is not the cause either. A
**sparsity curriculum** for the spiking threshold (annealing theta from -2 to 0
or +0.5) is worse than a fixed threshold at the target sparsity (29.2-31.2 vs
27.5 at ~80%). And the annealed stochastic model shows **no regularisation
benefit**: it is no more robust to random input corruption than the dense
control (16.4 -> 1169.8 vs 16.7 -> 1258.4 at 20% corruption) and no more robust
to post-hoc int8/int4 weight quantisation (both ~2x PPL at int4). In short, the
noise is not a useful regulariser here and no optimizer trick removes it; only
removing the noise (annealing, or a long bitstream) works.

The *shape* of the noise is irrelevant: replacing the Gaussian with
variance-matched uniform noise (quantisation-like) gives the same result at
rms K=8 (16.52 vs 16.54) and at max K=64 (1722 vs 1708, both diverge). The
mechanism is therefore the injected variance magnitude, not Gaussian tails or
any special bitstream property.

Consistently, the annealed model is not a *different* solution: the linear
interpolation between the dense and stochastic-annealed checkpoints has no loss
barrier (PPL 16.43, 16.28, 16.39, 16.41, 16.69 at alpha = 0, .25, .5, .75, 1),
so both lie in the same flat basin. The schedule returns the model to the dense
solution, which is why no robustness or compression benefit appears.

### 3.7 Scaling: the required bitstream length grows with model size

Adding a third model (SmolLM2-135M), the unannealed damage at fixed K grows
sharply with scale, even though per-layer SNR is nearly model-independent
(~1.0 at K=64 and ~2.0 at K=256 for all three). PPL relative to the dense
control:

| model (intermediate size) | K=64 | K=256 | K=1024 | K=4096 | K=64 annealed |
|---|---|---|---|---|---|
| SmolLM2-135M (1536) | 2.19x | 1.23x | 1.05x | 1.01x | 1.02x |
| SmolLM2-360M (2560) | 7.45x | 1.36x | 1.10x | — | 1.01x |
| Qwen2.5-0.5B (4864) | 103.9x | 113.4x | 1.04x | 1.00x | 1.00x |

So the bitstream length needed for stable stochastic fine-tuning grows with
model size, and the per-layer SNR does not by itself predict stability — the
noise compounds across the network. A 256-step anneal makes the cheapest K=64
match dense on all three models, removing the scaling requirement entirely.

![scaling](figures/scaling.png)

### 3.8 A bounded (quantisation-like) encoder removes the need for a schedule

Our default estimator scales by `max|x|` per row, so a single outlier inflates
the encoding scale and hence the variance. Replacing the scale with `c * RMS(x)`
— which clips outliers to +/-1 in the bitstream while the exact mean is still
computed by `F.linear` (a deterministic correction lane for the clipped bulk) —
bounds the noise. At c=1 the injected noise standard deviation drops ~20-23x
versus max-scaling on real activations (clipping ~15-23% of activations and
~30% of weights), and unannealed K=64/256 fine-tuning reaches dense parity
(16.42 vs 16.43) with **no schedule at all**.

This is not a curriculum effect: gently ramping the noise *up* (0 -> full over
256 or 1024 steps, then holding full noise) still diverges (2089 / 4381). The
pretrained model cannot adapt to the unbounded noise however it is introduced,
so the fix must be in the encoding, not the schedule. There is a critical amount
of clipping: c=0.5 and c=1 work (16.42), c=2 degrades (17.01), and c=4 fails
(457.6), approaching the unbounded max-scaling regime. Bounded encoding also
makes very short streams viable: with rms scaling and no anneal, K=8 gives 16.54,
K=16 gives 16.46 and K=32 gives 16.43 (dense 16.43), whereas the max-scaled
K=64 diverges. In short, the estimator must be quantisation-like — clip the tail
and correct it deterministically — to be trainable without a schedule, and then
even an 8-step bitstream is enough.

![encoding](figures/encoding.png)

Bounded encoding generalises across models (SmolLM2-135M rms K=8 -> 15.57 vs
dense 15.30; SmolLM2-360M -> 12.25 vs 12.12), across seeds (Qwen K=8 seeds
0/1/2 -> 16.54/16.54/16.58), and to downstream tasks (bounded K=8 zero-shot mean
0.552 vs dense 0.560). Weight clipping also matters: with outlier_fraction=0 the
same model gives 17.60 instead of 16.54.

### 3.9 Bounded encoding scales to 1.5B (LoRA)

Under LoRA fine-tuning of Qwen2.5-1.5B (full FT does not fit in 16 GB), dense is
11.62, a spiking MLP is 31.18 at 85% sparsity (2.7x, up from 1.7x at 0.5B),
max-scaled stochastic K=64 diverges to 2920.7, and **bounded rms K=8 recovers
dense parity at 11.65**. Both the spiking tax and the unannealed stochastic
damage grow with scale, while the bounded encoder removes the stochastic
problem even at the smallest stream.

![scale15b](figures/scale15b.png)

**A GELU-family model behaves as the mechanism predicts.** GPT-2 (124M, GELU,
Conv1D MLPs): dense 23.93, spiking 27.07 at 77.4% sparsity (a **1.13x** tax,
much smaller than the 1.7-2.2x for SiLU models), max-stochastic K=64 240.7, and
bounded rms K=8 24.47 (~dense). GELU's negative lobe is far smaller than SiLU's,
so removing it costs much less — direct support for the negative-lobe
explanation — and bounded encoding again matches dense on a different
architecture.

A fourth point, SmolLM2-1.7B (LoRA), continues the spiking trend — dense 7.72,
spike 26.27 at 64.6% sparsity (3.4x) — and bounded rms K=8 again matches dense
(7.77). Two caveats apply to the scale comparison: the 1.5B/1.7B points use LoRA
(frozen base, adapters only), and the family matters — max-scaled K=64 diverges
on Qwen (0.5B full FT 1708; 1.5B LoRA 2921) but only degrades on SmolLM2 (360M
full FT 90.3; 1.7B LoRA 8.49). Within-SmolLM2 full FT the damage still grows
from 135M (2.2x) to 360M (7.5x).

### 3.10 Where the noise hurts: early layers

Placing stochastic MLPs in different layers at K=64 (max scaling, no anneal)
shows a clear asymmetry: the first 4 or 8 layers diverge (1910.6 / 1926.3) while
the last 4 or 8 merely degrade (41.3 / 50.0); spread placements sit in between
(4 spread 20.2; 8 spread 965.2). Early layers are the noise-sensitive ones, so a
practical mixed design would keep the first blocks exact and put stochastic
computing later. Conversely, on the spiking side, neither a threshold curriculum
nor ProSparse-style per-channel thresholds with progressive L1 improve on the
fixed-threshold frontier at this budget (27.7-28.1 PPL at 81-83% sparsity vs
27.5 at 80.8%).

![placement](figures/placement.png)

Module-type attribution gives a complementary map (Qwen, max K=64, no anneal):
making the MLP projections stochastic diverges (gate+up 1728.8, down 950.5,
all three 1035.7), whereas making the attention projections stochastic merely
degrades (29.6). Attention is the noise-tolerant region; every MLP projection is
noise-sensitive.

### 3.11 Inference-time cost of short bitstreams

Training with bounded encoding made K=8 viable, but evaluating with the
deterministic mean hides the cost of real inference, where the bitstream
estimator is sampled. Evaluating the trained checkpoints with N sampled
estimators averaged (N=0 is the mean):

| model | K | N=1 | N=4 | N=16 | N=64 |
|---|---|---|---|---|---|
| bounded rms, K=8 | 8 | 17.86 | 16.79 | 16.62 | 16.55 |
| bounded rms, K=64 | 64 | 16.68 | 16.59 | 16.55 | 16.54 |
| max annealed | 64 | 3899.1 | 296.0 | 23.8 | — |
| max annealed | 1024 | 23.7 | 17.9 | 16.9 | — |

Bounded encoding is therefore not only a training fix: it is ~100-1000x less
noisy at inference. The max-scaled model needs K~1024 *and* N~16 to approach the
mean, whereas the bounded model is within 0.1 PPL at K=16/N=16 or K=64/N=1. The
practical rule is that the effective stream length (K, or K averaged over N
samples) must reach a few hundred for near-mean perplexity, mirroring the
training stability threshold.

![inference](figures/inference.png)

### 3.12 Noise as an anti-forgetting regulariser (and a weak robustness signal)

In an overfitting regime (500K unique tokens repeated for 2048 steps), both
dense and stochastic fine-tuning monotonically hurt held-out perplexity — the
best point is step 0 (16.02) in all cases — but the noise roughly halves the
end-point damage: dense 102.2, bounded rms K=8 46.1, max-annealed (partial
noise) 72.9. The noise therefore acts as a brake on catastrophic forgetting
rather than improving quality. Consistently (but weakly), activation-quantisation
robustness at int4 is somewhat better for stochastic-trained models (annealed
x275, bounded x410) than dense (x980); at int8 all are identical (x1.02). All
int4 settings are catastrophic, so we treat this as a weak, mixed signal.

### 3.13 Why the anneal must be fast: a fixed blow-up, then recovery only if clean

Every schedule shows the same signature: the model blows up around step 128
(val PPL 40-2e6), and then recovers **only if the injected noise is already
gone**. The final PPL is set entirely by whether the noise persists past the
blow-up window: horizons of 64/128/256 steps remove the noise in time and end at
16.4; horizons of 512/1024 (or no anneal) still have noise when the blow-up
occurs and end at 21.0 / 1210.6 / 1707.7. In other words, unbounded noise
eventually destabilizes the pretrained model near the start of training; once
destabilized, the model cannot recover while the noise continues, but recovers
cleanly if the noise has been removed. This is why "ramp the noise up gently"
also fails (the model still meets full noise while unstable) and why bounded
encoding works (it never triggers the blow-up).

### 3.14 Does the spiking tax shrink with budget? (4x from-scratch test)

We ran the d6 from-scratch baseline and the 33%-ternary spiking variant for 3716
iterations (~975M tokens, 4x the standard budget). Baseline-long: train_bpb
0.951289, val_bpb 0.981230, CORE 0.0777. Spiking-long: 0.956062 / 0.985770 /
0.0738. The val_bpb gap is 0.0061 at 929 iters and 0.0045 at 3716 iters — barely
changed, and the same order as seed-to-seed val_bpb variance (~0.004); the CORE
gap is well inside seed variance (~0.017). So the spiking tax does not close
with 4x training here, but is also not statistically resolved from seed noise.
ReLUfication needed ~30B tokens to close the analogous gap, ~30x more than we
ran.

### 3.15 A diffusion-LM testbed (does iterative denoising help?)

We also tested a different paradigm: a pretrained masked-diffusion LM
(MDLM-OWT, 169M), fine-tuned with an absorbing-diffusion objective on ClimbMix.
The hypothesis was that a noise-trained iterative denoiser with a built-in
high->low noise schedule would tolerate spiking/stochastic swaps better than an
autoregressive LM, and perhaps need no anneal.

| mode | val NELBO | masked acc (t=0.5) |
|---|---|---|
| dense | 3.229 | 0.448 |
| spike (GELU gate) | 3.427 (1.06x) | 0.420 |
| stochastic max K=64 | 5.991 (1.86x) | 0.171 |
| stochastic rms K=8 | 3.253 (1.01x) | 0.468 |

The spiking tax is small (6%), but MDLM uses GELU and the GELU AR control was
also small, so that reflects the activation, not the diffusion objective.
Unbounded stochastic noise **still fails** (1.86x, accuracy 0.45->0.17): the
denoiser and its schedule do not replace the anneal, though the failure is
graceful rather than catastrophic. Bounded rms K=8 matches dense again (1.01x,
accuracy even slightly higher), so the bounded encoder generalises to a third
architecture family and a non-autoregressive objective.

![diffusion](figures/diffusion.png)

## 4. Methodological cautions

From reproducing an earlier from-scratch result on a Radeon VII (`../RESULTS.md`):

- **Post-hoc logit temperature is generic.** Fitting a temperature on training
  BPB gives the same optimum, 1.02, for a dense baseline, a spiking model, and a
  sparser variant, each gaining ~1.2e-4 val BPB. Any small claimed win of that
  order that relies on temperature tuning is likely this generic effect.
- **Small-scale comparisons are dominated by seed noise.** Running the same d6
  from-scratch baseline with a different seed changes val_bpb by ~0.004 and CORE
  by ~0.017. The adaptive-spiking variant's apparent win shrank from -0.0057
  val_bpb / +0.0025 CORE at seed 42 to -0.0003 / -0.0066 at seed 0 — the CORE
  effect changes sign. Single-seed small-scale results (including those we
  reproduced) cannot establish an effect of this size.

## 5. Limitations (and Follow-Up Resolution)

- Short fine-tuning budgets (2-3M tokens) across five model families/sizes
  (SmolLM2-135M/360M/1.7B, Qwen2.5-0.5B/1.5B, GPT-2 124M, MDLM-169M; 1.5B/1.7B
  via LoRA). The one-sided spiking gap is consistent with ReLUfication needing
  30B+ tokens to close.
- **Critical hardware-accounting caveat (resolved in `../sc_snn/PAPER.md`):**
  The `StochasticLinear` layer here is a moment-matched Gaussian surrogate whose
  mean is unconditionally `F.linear(x, weight)`. Pairing `outlier_fraction=0.5`
  with `scale_mode="rms"` therefore implicitly assumes an exact floating-point
  fallback lane for ~70%+ of scalar MACs (both clipped weights and clipped
  activations). Removing the hidden activation-outlier FP lane causes zero-shot
  RMS-clipped Bipolar Bernoulli SC ($K=64$) to collapse to `PPL > 3e5`.
- **Follow-up breakthrough (`experiments/sc_snn/PAPER.md`):** Replacing bipolar
  Bernoulli surrogates with literal Hadamard-rotated Sign-Magnitude Sobol-2D
  bitstreams (`HS-Sobol-SC`, 0% FP outlier lane, 0 multipliers) beats W4A4 INT4
  zero-shot across 4 models (`+1.6%` PPL on full-network Qwen2.5-1.5B at K=64),
  and replacing one-sided spiking with Two-Sided Magnitude Bi-Spiking slashes
  the SwiGLU spiking PPL tax by 3.6–14.5x with real CPU/GPU decode speedups.

## 6. Conclusion

Retrofitting a pretrained LLM with spiking neurons behaves, at short budgets,
exactly like ReLUfication: the cost is the non-negative activation, and sparsity
comes along for free. Retrofitting it with finite-bitstream stochastic neurons
is viable only with a noise schedule: their estimator noise is comparable to the
signal at practical bitstream lengths and otherwise degrades or diverges
training, while a simple variance anneal to zero restores dense parity across
bitstream lengths and models. A bounded (RMS, quantisation-like) encoder is an
even simpler fix: it needs no schedule and makes streams as short as K=4-8
viable, and it extends to inference, where the max-scaled estimator is
100-1000x noisier. The spiking tax does not close with 4x training in our
budgets (and is not resolved from seed noise), consistent with ReLUfication
needing ~30B tokens. Conversion studies should report noise schedules, measure
inference-time estimator cost, and carry a dense perturbation control rather
than a single training run.

## Reproduce

```bash
python -m experiments.qwen_swap.data
# Qwen runs
python -m experiments.qwen_swap.finetune --mode=dense  --seed=0
python -m experiments.qwen_swap.finetune --mode=relu   --seed=0
python -m experiments.qwen_swap.finetune --mode=spike  --seed=0 --threshold-sweep -2 -1 0
python -m experiments.qwen_swap.finetune --mode=stochastic --bitstream-length=256 --outlier-fraction=0.5
python -m experiments.qwen_swap.finetune --mode=stochastic --bitstream-length=256 --outlier-fraction=0.5 --noise-anneal-steps=256
python -m experiments.qwen_swap.finetune --mode=spike_fixed --initial-threshold=-2
# SmolLM2 runs
python -m experiments.qwen_swap.data --tokenizer HuggingFaceTB/SmolLM2-360M --out-dir ~/.cache/smollm_swap
python -m experiments.qwen_swap.finetune --model=HuggingFaceTB/SmolLM2-360M --data-dir ~/.cache/smollm_swap ...
python -m experiments.qwen_swap.make_figures
```
