# Slay the ShearNet: score-projected training targets

Branch `slay-the-shearnet`. It tests one idea from Lin, Li & Liu (2026),
*Slay the Shear* ([arXiv:2606.25596](https://arxiv.org/abs/2606.25596)):
**train ShearNet on the likelihood score instead of the ellipticity.** All
other settings stay the same, so the training target is the only change.

## The idea, in the paper's terms

For any spin-2 estimator `e(I)`, the ensemble shear response is an inner
product with the score `s = d ln L(I|g)/dg` at `g = 0` (their Eq. 11):

    R_ij = E[e_i s_j]

So the response-normalised shape noise is the Cramér–Rao floor, inflated by the
misalignment angle Θ between `e` and `s` in `L²` (their Eq. 16):

    Var(e_i / R_ii) = F_ii^-1 / cos²Θ

ShearNet regresses `e`, so it learns `E[e | I]`. Nothing makes that the score
direction. The paper's fix is two-stage:

1. **Stage 1: learn the score in a low-dimensional measurement space.** Take
   noiseless measurements `M` of the unlensed population and their per-object
   responses `R = dM/dg`. Add controlled noise `M~ = M + ε`, `ε ~ N(0, σ²)`, and
   regress `s_θ(M~)` on `Rᵀε/σ²` (RDSM, their Eq. 31). The minimiser is the
   score of the smoothed likelihood.
2. **Stage 2: retrain the image network on the labels `s_θ(M)`** in place of
   the ellipticity, with everything else unchanged. Calibrate as before.

At LSST Y10 depth this cut σ_e by about 17.5% relative to their moment-based baseline, with |m| < 2e-3.

## How it maps onto ShearNet

| Paper | Here |
|---|---|
| `M` = noiseless D4CNN ellipticity of unlensed stamps | the **true intrinsic ellipticity** from the truth table |
| `R(I₀)` from their analytic calibration | **analytic**: `d compose_shear / dg` at `g = 0`, i.e. `1 - ε²`. This is the same derivative `gamma_target: analytic` already uses. |
| 10⁶ DC1 galaxies | the training split of `training.nobj` (validation rows never inform their own labels) |
| Stage 2 labels `s_θ(ê)` | `ScoreModel.label_map(truth params)` evaluated at the stamp's observed shape |
| their response calibration `ê/R` | unchanged: `shearnet-eval` with metacal |
| Case 1 (intrinsic mag, r½) | `training.score.condition: [hlr, flux]` (intrinsic, zero shear response) |

The key engineering point: **the label is now a differentiable function of the
truth parameters.** The in-loop trainer used to hard-wire
`labels = compose_shear(...)`. It now takes a `label_map`. As a result:

- `gamma_target: analytic` becomes the exact per-object derivative of the
  *score label*, by the chain rule through the score network.
- All six response regularisers keep their meaning with no code of their own.
- The response report's `target_diag` reports the score label's response.

### Deliberate departures from the paper

- **Stage 1 runs on truth, not on a network's noiseless predictions.** This is
  the idealised score projected onto the *true* shape, in the Bernstein & Jarvis
  (2002) setting. It needs no rendering, so it runs in seconds. The paper's
  version is closer to what the network can measure; see "Next steps".
- **The label is response-normalised.** The raw score has units of `1/g` and an
  ensemble response `F`, of order 10–100 for |e| ~ 0.2. The label is divided by
  its own measured ensemble response, so it is the paper's `F⁻¹s` (their Eq. 5)
  and `<label> = g` to first order. ShearNet's raw outputs, the evaluation
  catalogue and metacal therefore keep their meaning, and the `R^γ` targets stay
  O(1). This is one global scalar: it cannot rotate or shear anything.
  `normalize: none` turns it off.
- **Default `form: scalar`**, `s = e · ψ(|e|², m)`. Their Sec. 2.3 and App. B.2
  show this is the general SO(2)-covariant form, and that `ψ(0) ≠ 0` is needed
  for a finite response. The paper's own network multiplies element-wise by two
  weights (`form: hadamard`). That is covariant only under 90° rotations. It is
  available for replication.
- **The network starts at the Gaussian proxy.** The last layer is
  zero-initialised, so the untrained network is `ψ₀ e` with
  `ψ₀ = r̄ / (e_scale (1+σ²))`, the inverse-variance answer. The warmup then
  blends the target from that proxy into the DSM target, which is the paper's
  stabilisation trick (their Sec. 3.3). The log shows the held-out RDSM loss
  against the proxy's loss on the same noise. The DSM loss has a large
  irreducible floor, so only that gap is informative.

## What is in the branch

| File | What |
|---|---|
| `shearnet/core/score.py` | `ScoreTarget` (config), the score network, `fit_score_target` (Stage 1), `ScoreModel.label_map`, save/load, diagnostics |
| `shearnet/core/inloop.py` | `label_map` threaded through `InLoopGenerator.labels`, `make_fused_train_step` (the `R^γ` target) and `make_response_report` |
| `shearnet/core/train_inloop.py`, `shearnet/training/service.py` | `training.score` wiring; Stage 1 saved to `<run>/score/` |
| `shearnet/config/schema.py`, `docs/config.md` | `training.score.*` keys and their validation |
| `configs/slay/ut4_rdsm.yaml` | UT4 + shape-only score, σ = 0.5 |
| `configs/slay/ut4_rdsm_hlr_flux.yaml` | UT4 + score conditioned on (hlr, flux), σ = 0.6 |
| `research/slay_the_shear/stage1_scan.py` | Stage 1 alone over σ / conditioning / form, with no rendering and no training |
| `tests/test_score.py` (+1 slow CLI test) | theory checks and wiring |

The control is `configs/paper/unit_tests/fourth.yaml`, unchanged. The two slay
configs differ from it only in `run_options` and `training.score`.

## Running it

```bash
export JAX_ENABLE_X64=1
# 1. Stage 1 alone, on the real COSMOS truth catalogue (cheap; do this first)
python research/slay_the_shear/stage1_scan.py --config configs/slay/ut4_rdsm.yaml \
    --sigma 0.3 0.4 0.5 0.6 --condition none hlr,flux --out stage1_scan.json
# 2. Stage 2: the real experiment, against the UT4 control
shearnet-pipeline submit configs/slay/ut4_rdsm.yaml
shearnet-pipeline submit configs/slay/ut4_rdsm_hlr_flux.yaml
```

### What to look at

**Stage 1** (the log, `<run>/score/score.json`, or the scan table) reports
noiseless numbers on held-out truth rows:

- `sigma_e`: shape noise of the plain ellipticity (the paper's moment-based row).
- `sigma_score`: shape noise of the score label.
- `neff_gain = (sigma_e / sigma_score)²`: the gain in effective number density.
- `cos_theta`: the alignment of the label with `e`.
- `R_score`: the label's ensemble response. It should be ≈ I; off-diagonals
  are calibration leakage.

`neff_gain` is an **upper bound** on what Stage 2 can deliver. Pixel noise
Gaussianises the observed shape distribution (their Sec. 4.3).

On synthetic populations (see `tests/test_score.py`):

| Population | `neff_gain` | `cos_theta` |
|---|---|---|
| Narrow Gaussian | 1.00 (score ∝ e, nothing to gain) | 0.999 |
| Heavy-tailed mixture | ≈ 5.7 | 0.63 |

COSMOS will sit between these.

The paper's two monotonicity cuts (Spearman ρ(|s|,|e|) > 0.7 and bulk
log-log slope − 1 > −0.01) are logged as a warning, not enforced. **Even an
exact Gaussian population fails the slope cut here** (slope ≈ 0.97, from the
Möbius response), so the cut was evidently tuned to their population. The
quantity it protects is the `R_score` off-diagonals and the Stage 2 m₁/m₂.
Check those instead.

**Stage 2**: compare `ut4_rdsm` with UT4 on the same evaluation scenes:

- Response-normalised shape noise `std(ĝ)/R` (from metacal `R`), and
  `(σ_UT4/σ_rdsm)²`. This is the headline, as in their Fig. 3.
- m₁, m₂, c₁, c₂ after metacal. The paper's bar is |m| < 2e-3 at the lower σ_e.
- `R^PSF` and the training-log response report. The score label changes what
  `gamma_weight` pulls toward, so check that the PSF leakage did not grow.

### Things that change meaning on this branch

- With `training.score` on, the `g1`/`g2` columns of the evaluation catalogue
  are **response-normalised score values, not galaxy ellipticities.** They are
  calibrated shear estimates (`<ĝ> = g`), but per object they are reweighted
  shapes. Don't use them where a physical shape is needed, such as intrinsic
  alignments or per-object shape cuts.
- `gamma_weight` with `gamma_target: analytic` pulls the network's response
  toward the noiseless response of the *score label*. The existing caveat still
  applies: under noise the Bayes-optimal response is shrunk, so this trades
  variance for bias.

## Fixed along the way

`InLoopGenerator.labels` read `params["g1"]`, the **intrinsic** shape. With
`training.base_shear_range > 0` in-loop, that labelled a sheared stamp with its
unsheared shape, while `gamma_target: analytic` differentiated the *composed*
shape. On this branch the labels go through the label map, which is
`compose_shear` by default, so they are the observed shape. **This bug is also
on `main`.** The paper configs use zero applied shear, so their results are
unaffected. It is covered by
`test_inloop_labels_are_the_observed_shape_under_applied_shear`.

A note on the existing docstring, not changed here: `ResponseRegularization.batch`
says every response term is "an ensemble statistic (a 2x2 matrix averaged over
the batch)". The code (`jnp.mean((gamma - target) ** 2)`) averages the
*squared per-object* residual. That is a per-object penalty, which the analytic
per-object target makes the right choice, but the docstring overstates it.

## Deliberately not done (yet)

- **Pixel-space score target** `J_γᵀ n / σ_pix²`. By the Fisher identity it is
  unbiased for the marginal image score. But its variance grows as (S/N)² while
  the signal does not, so it is close to unlearnable for bright galaxies. The
  paper's controlled σ in measurement space exists to avoid exactly this.
- **Nuisance-orthogonal (efficient) score** against PSF-model uncertainty. This
  is principled, but needs a model of the PSF-error distribution first. A known
  PSF is a conditioning variable, not a nuisance.
- **Ensemble-efficiency loss** `tr(R⁻¹ V R⁻ᵀ)`. It is invariant to the
  output scale and needs a stable per-minibatch `R` inverse. RDSM reaches the
  same optimum through a plain per-object MSE, which is the paper's point.
- **The Euclid halo-flattening paper** (Csizi et al. 2026). Its `f₄₅`
  cancellation acts on a downstream observable and works for any shape
  catalogue. Nothing in it changes ShearNet's loss. The transferable lesson, to
  test PSF leakage with coherent mock fields, is a validation step for later.

## Next steps

1. Run `stage1_scan.py` on the COSMOS catalogue. If `neff_gain` is ≈ 1 there,
   the truth-label score cannot help, and step 3 is the version to try.
2. Train `ut4_rdsm` and compare it with UT4. If it helps, add the conditioned
   variant.
3. **The paper-faithful Stage 1:** use a trained ShearNet's *noiseless*
   predictions as `M`, with their per-object JVP response as `R`
   (`make_response_report` already computes it). The score is then projected
   onto what the network can actually measure rather than onto the truth.
4. Their App. D: project the score onto a finite basis via
   `E[φ_k s] = d E[φ_k]/dg`. This is a non-neural, self-calibrating cross-check
   of Stage 1.
