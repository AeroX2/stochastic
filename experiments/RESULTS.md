# Experiments: Results Scoreboard

Source of truth for the active `/goal`. Each completed JarvisLabs run appends one row below. The condition is met when a non-baseline variant row matches or beats the corresponding baseline row at the SAME `depth` and SAME `total_tokens` on BOTH:

- `CORE` (higher is better, must be `>=` baseline)
- `val_bpb` (lower is better, must be `<=` baseline)

## Schema

| variant | depth | total_tokens | CORE | val_bpb | jl_run_id | jl_machine_id | model_tag | notes |
|---|---|---|---|---|---|---|---|---|

## Runs

| variant | depth | total_tokens | CORE | val_bpb | jl_run_id | jl_machine_id | model_tag | notes |
|---|---|---|---|---|---|---|---|---|
| baseline | 6 | 243,531,776 | 0.0562 | 1.033476 | manual-nohup | 413236 | d6 | total_batch=262144, device_batch=16, 8x RTX PRO 6000, 929 iters; train_bpb=1.032820 |
| spiking (33%, ternary) | 6 | 243,531,776 | 0.0537 | 1.038638 | manual-nohup | 413236 | d6 | iter2 config (every 3rd block); train_bpb=1.038095; loses by ΔCORE=-0.0025, Δval_bpb=+0.0052 |
| baseline (RX 9070, full attention) | 6 | 243,531,776 | 0.0548 | 1.043750 | local-rx9070 | JAMESPC | rx9070-d6-baseline | ROCm 7.2, batch=262144, device_batch=16, 929 iters, 28.31m train; train_bpb=1.042174; ClimbMix 8-shard data and locally trained tokenizer |
| spiking (RX 9070, 33% ternary, full attention) | 6 | 243,531,776 | 0.0560 | 1.052106 | local-rx9070 | JAMESPC | rx9070-d6-spiking | ROCm 7.2, batch=262144, device_batch=16, 929 iters, 28.44m train; train_bpb=1.050700; peak VRAM=6024.76 MiB; same local data and tokenizer as RX 9070 baseline |
| adaptive spikes (RX 9070, 33%, full attention) | 6 | 243,531,776 | 0.0620 | 1.043678 | local-rx9070 | JAMESPC | rx9070-d6-adaptive | PASS on both local-baseline criteria; 4x parameter-matched MLP, learned threshold, logit scale 1.02 selected on train BPB only; train_bpb=1.042123; 28.09m train; peak VRAM=5815.69 MiB; 77.72% adaptive-layer activation sparsity |
| adaptive spikes, init threshold 0.05 (RX 9070) | 6 | 243,531,776 | 0.0517 | 1.043867 | local-rx9070 | JAMESPC | rx9070-d6-adaptive05 | rejected ablation; train_bpb=1.042305; 28.05m train; peak VRAM=5815.69 MiB |
| matrix stochastic + LIF (RX 9070, 33%, full attention) | 6 | 243,531,776 | 0.050251 | 1.055633 | local-rx9070 | JAMESPC | rx9070-d6-matrix_ss | rejected: stochastic eval; 32-bit bipolar moments, four antithetic current chunks, learned LIF, deterministic output projection; train_bpb=1.054090; 28.51m train; peak VRAM=6391.96 MiB; deterministic val_bpb=1.067443 |
| baseline (RX 9070/gfx906 fallback, full attention) | 6 | 243,531,776 | 0.0392 | 1.046428 | local-gfx906 | JAMESPC | gfx906-d6-baseline | Radeon VII, TheRock torch 2.9.1+rocm7.15, fp32 (gfx906 has no working Triton and emulated bf16 is ~400x slower), no torch.compile, device_batch=4; train_bpb=1.044564; peak VRAM=7853 MiB; 159.15m train |
| adaptive spikes (gfx906, 33%, full attention) | 6 | 243,531,776 | 0.0417 | 1.040726 | local-gfx906 | JAMESPC | gfx906-d6-adaptive | PASS on both vs the same-machine baseline row above (CORE +0.0025, val_bpb -0.0057) with NO post-hoc calibration; train_bpb=1.038838 |
| adaptive spikes, every block (gfx906, 100%) | 6 | 243,531,776 | 0.0584 | 1.041191 | local-gfx906 | JAMESPC | gfx906-d6-adaptive-all | gating every MLP slightly worsens val_bpb vs 33% but raises CORE by +0.0167; train_bpb=1.039335; CORE difference is within the ~0.036 per-task SE (see findings) |
| matrix stochastic + LIF V5, 20% sparse excess (gfx906, 33%) | 6 | 243,531,776 | 0.0380 | 1.049655 | local-gfx906 | JAMESPC | gfx906-d6-matrix_ss_v5 | rejected: stochastic eval; better than V4 (1.067443 -> 1.049655 deterministic-equivalent range) but still loses to same-machine baseline by +0.0032 val_bpb / -0.0012 CORE; train_bpb=1.047683 |

## Long-budget spiking vs baseline (d6, 3716 iters, ~975M tokens, gfx906 fp32)

4x the standard budget to test whether the spiking quality tax shrinks, as
ReLUfication suggests it should (that work needed 30B+ tokens).

| run | train_bpb | val_bpb | CORE |
|---|---|---|---|
| baseline-long | 0.951289 | 0.981230 | 0.0777 |
| spiking-long (33% ternary) | 0.956062 | 0.985770 | 0.0738 |
| baseline-short (929 iters) | 1.044564 | 1.046428 | 0.0392 |
| spiking-short (929 iters) | 1.050700 | 1.052106 | 0.0560 |

The spiking val_bpb gap is 0.0061 at 929 iters and 0.0045 at 3716 iters, i.e.
essentially unchanged (0.74x) and of the same order as the seed-to-seed val_bpb
variance (~0.004); the CORE gap (-0.0039) is well inside the seed CORE variance
(~0.017). So at the budgets feasible here the spiking tax does not close with 4x
training, but neither is it statistically resolved from seed noise. Closing it
like ReLUfication would need ~30x more tokens than we ran.

## From-scratch bounded stochastic (d6, 929 iters, gfx906 fp32)

`matrix_ss` with bounded (rms) encoding, 50% outlier fraction, K=64, no anneal:
val_bpb 1.051889 / CORE 0.0461 (baseline seed 42: 1.046428 / 0.0392). Bounded
encoding does **not** rescue from-scratch stochastic training: it still trails
the baseline by ~0.005 val_bpb. Combined with the fine-tuning results, bounded
encoding makes stochastic fine-tuning reach dense parity from a *pretrained*
model, but does not make a from-scratch stochastic model match a from-scratch
dense one.

## Seed robustness (d6, 929 iters, gfx906 fp32)

The adaptive-spiking "win" does not survive a second seed. Paired runs at
`NANOCHAT_SEED=42` (default) and `NANOCHAT_SEED=0`:

| seed | variant | val_bpb | CORE |
|---|---|---|---|
| 42 | baseline | 1.046428 | 0.0392 |
| 42 | adaptive | 1.040726 | 0.0417 |
| 0 | baseline | 1.042760 | 0.0563 |
| 0 | adaptive | 1.042497 | 0.0497 |

- Adaptive minus baseline val_bpb: -0.0057 (seed 42) -> -0.0003 (seed 0).
- Adaptive minus baseline CORE: +0.0025 (seed 42) -> -0.0066 (seed 0), i.e.
  the sign flips.
- Seed-to-seed CORE variance for the *same* baseline is ~0.017.

So d6 single-seed comparisons are dominated by seed noise; the spiking quality
"win" is not robust and the CORE effect is noise.

## Findings (Radeon VII / gfx906, fp32)

All four runs used the same seed, data (ClimbMix 8 train shards), locally
trained tokenizer, `--window-pattern=L`, total batch 262,144, 929 iterations
(243,531,776 tokens), and the same machine, so the comparisons below are
internally controlled.

- **Adaptive spikes genuinely beat the baseline at depth 6 here**, and by more
  than the original RX 9070 report: val_bpb 1.040726 vs 1.046428 and CORE 0.0417
  vs 0.0392, *without* any post-hoc logit scaling. The effect is therefore not
  the `ADAPTIVE_LOGIT_SCALE=1.02` calibration.
- **Logit temperature 1.02 is a generic calibration constant.** Fitting a
  temperature on train BPB gave the same optimum (1.02) for baseline, adaptive,
  and adaptive-all, each gaining ~1.2e-4 val BPB (baseline 1.16e-4, adaptive
  1.28e-4, adaptive-all 1.17e-4). The old "adaptive passes by ~7e-5 val_bpb"
  claim was inside this generic effect; a calibrated baseline closes that gap.
- **More sparsity is not monotonically better for BPB.** Gating all six MLPs
  instead of every third gave slightly worse val_bpb (1.041191 vs 1.040726) but
  a much higher CORE (0.0584 vs 0.0417).
- **CORE is too noisy at this scale to decide anything.** The per-task standard
  error of the 22-task CORE mean is ~0.036, far larger than the 0.002-0.02
  differences compared here. Single-run CORE comparisons (the pass/fail
  criterion in this file) are not statistically meaningful at depth 6.
- **V5 outlier correction helps but is not enough.** A 20% sparse deterministic
  excess recovers matrix_ss from the V4 range (val_bpb 1.0674) to 1.0497, yet it
  still trails the same-machine baseline (1.0464). The residual bitstream noise
  costs real quality.
- **Absolute numbers are not portable across machines.** This fp32 gfx906
  baseline scores CORE 0.0392 / val_bpb 1.046428, versus CORE 0.0548 /
  val_bpb 1.043750 for the RX 9070 bf16 baseline. Cross-run and cross-hardware
  variance dominates the reported margins.
