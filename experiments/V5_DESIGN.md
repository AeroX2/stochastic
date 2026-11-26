# V5 design search

## Brief

V4's K=32 bipolar current had noise standard deviation 4.3–4.5 against
signal near 0.97 at fan-in 384. The V5 search targeted lower variance without
longer streams, extra learned parameters, or a dishonest software speed claim.

Scores are novelty, viability, and fit on a 0–10 scale.

## Wide set

### Packed and structured-stream plays

- Wavefront-sized bit-major XOR/popcount-to-membrane kernel. `[N8 V5 F9]`
- Fixed orthogonal/low-discrepancy phase per input channel. `[N8 V7 F10]`
- Cyclically rotate one packed tile into four LIF phases. `[N7 V8 F8]`
- Hadamard sign-scramble shared activation streams per output. `[N8 V6 F8]`
- Paired lanes with explicit common-mode spike cancellation. `[N7 V7 F8]`
- Fuse packed LIF spikes directly into `c_proj`. `[N8 V5 F8]`

### Residual and control-variate plays

- Low-rank deterministic coarse projection plus stochastic residual. `[N7 V8 F9]`
- Exact mean plus a clipped stochastic residual current. `[N6 V9 F9]`
- Sparse deterministic outlier excess plus clipped stochastic bulk. `[N8 V9 F10]`
- Frozen rank-8 bypass with a learned stochastic-branch gate. `[N5 V9 F7]`
- Alternate deterministic and stochastic microbatches for distillation. `[N6 V7 F7]`
- Hot-swap stochastic LIF late, then distil frozen dense logits. `[N6 V7 F7]`

### Dendritic, opponent, and population plays

- Twenty-four 16-wide dendritic stochastic tiles feeding a LIF soma. `[N7 V7 F9]`
- Separate positive/negative packed currents and subtract at the soma. `[N6 V7 F8]`
- Opponent ON/OFF LIF populations with learned subtractive readout. `[N6 V7 F7]`
- Four interleaved neuron banks, one per bitstream chunk. `[N5 V6 F6]`
- Antithetic populations with sign-reversed shared randomness. `[N6 V8 F8]`
- Learned dendritic masks consolidated periodically into block matrices. `[N8 V3 F5]`

### Temporal error-shaping and homeostasis plays

- Sigma-delta carry of stochastic dot-product error across tokens. `[N9 V5 F8]`
- Deterministic residual-error cache carried into the next stream. `[N8 V5 F8]`
- Homeostatic threshold/leak updates from target firing-rate EMAs. `[N5 V9 F7]`
- Refractory two-compartment soma with adaptation current. `[N6 V7 F6]`
- Preserve membrane state across sequence chunks and boundary tokens. `[N7 V4 F5]`
- Allocate K dynamically to near-threshold membranes and stop early. `[N7 V6 F8]`

### Basis, routing, and magnitude-channel plays

- Fold a signed Hadamard rotation into `c_fc`/`c_proj`. `[N7 V8 F7]`
- Learn a near-Hadamard energy-equalising basis. `[N6 V6 F7]`
- Treat the LIF as a block-floating exponent and encode magnitude in latency. `[N8 V4 F6]`
- Route residual outliers through a sparse deterministic correction. `[N7 V9 F10]`
- Permute channels into tiles using weight-derived rankings. `[N6 V6 F7]`
- Carry clipped charge packets through a systolic LIF tile schedule. `[N8 V4 F6]`

## Converge

1. **★ Sparse deterministic excess + stochastic clipped bulk.** It attacks
   max-scale variance directly, keeps the mean exact, adds no learned
   parameters, and has a plausible sparse-MAC plus packed-bit implementation.
2. **Randomised low-discrepancy packed streams.** It could reduce variance and
   unlock literal XOR/popcount execution without adding conventional MACs.
3. **Dendritic fan-in tiles.** It moves threshold decisions away from one
   noise-dominated 384-wide accumulator while retaining batched operations.
4. **Low-rank coarse projection + stochastic residual.** Strong fallback if a
   cheap scaffold explains enough current to justify its deterministic cost.

### Traps

- **Longer K:** lowers variance by buying proportionally more bit cycles.
- **Lower threshold only:** converts inactivity into all-timestep saturation.
- **Fixed reusable phases without measurement:** learned probabilities destroy
  ideal orthogonality and can create systematic fan-in covariance.
- **Full exact-mean control variate in production:** recovers quality by doing
  the dense GEMM whose cost the bitstream path was meant to replace.
- **Persistent membrane across unrelated tokens:** changes language-model
  semantics and leaks state across sequence boundaries.

## Focus

### Structured packed streams

Use separate low-discrepancy coordinates for activation and weight streams,
pack K planes bit-major, and accumulate XOR/popcount chunks directly into four
LIF updates. The load-bearing risk is probability-dependent covariance when 32
phases are reused across 384 inputs. The first step was a literal-stream
checkpoint probe comparing bias, current variance, and spike disagreement.
Random permutations reduced aggregate RMSE only 7.1%; fixed phases were much
worse, so this branch was rejected before training.

Child directions: trained phase assignment; sequence-position phase hashing;
near-threshold adaptive K; packed-spike `c_proj`; fused stream generation.

### Sparse outlier excess

Split each weight into a clipped bulk and sparse excess. Encode the bounded bulk
as K=32 bipolar streams, compute only the excess with deterministic sparse
MACs, add both currents, and drive the existing LIF. The load-bearing risk is
that enough outliers may be required to erase the eventual speed advantage.
The first checkpoint probe found a knee at 20%: noise fell 4.52→1.39 and spike
disagreement 72.4%→32.7%. This became `matrix_ss_v5`.

Child directions: RMS threshold instead of top-k; baked masks between optimizer
steps; per-layer outlier budgets; block-sparse excess; sparse/HIP kernel fusion.

### Dendritic tiles

Partition fan-in into local stochastic coincidence branches, spike locally,
then combine tile evidence at a soma before `c_proj`. The load-bearing risk is
losing signed cross-tile cancellation before weak distributed evidence reaches
the soma. The first implementation step would be a `tiled_moments` probe that
proves summed means equal `F.linear` and measures spike information loss.

Child directions: signed dendrites; 12×32 versus 24×16 tiles; variance-budgeted
K; soma-only stochasticity; weight-derived channel routing.

## Provocation

Would a useful stochastic matrix engine look less like unary multiplication
and more like an INT8 tensor core whose rounding residue is carried by
sigma-delta spike state across matrix tiles?
