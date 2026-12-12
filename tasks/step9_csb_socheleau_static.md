# Step 9: the Socheleau CSB estimator as a baseline (static Doppler first)

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md` and the
Step 4–8 task files first. Run `git pull` first: the latest commit should be
e78ee0c (Step 8 final-stage bandwidth study).

## Why this step (advisor emails, Dec 2026)

The literature survey found no blind, single-sensor method that tracks the
Doppler scale. The advisor chose the **cyclostationary-based (CSB) estimator
of Socheleau** as the comparison method:

> F.-X. Socheleau, "Cyclostationarity of communication signals in underwater
> acoustic channels," IEEE J. Ocean. Eng., vol. 50, no. 2, pp. 425–447,
> Apr. 2025. Single-scale estimator: Sec. IV-B-1, eqs. (20)–(23);
> implementation: Appendix D, eqs. (89)–(92).

The advisor asked for the comparison **without motion first** (constant
Doppler scale). The motion scenario (Socheleau's, already used in Step 8
Part C) comes in a later step, after the advisor has seen the static
results. Do **not** run the motion scenario in this step.

The CB-SFS open-loop grid baseline is **not** needed (advisor: less
relevant).

## Principles (unchanged)

1. **Generic.** The CSB module works with any waveform in the repo, any
   channel and any constant or time-varying Doppler profile, even though
   this step only uses constant Doppler.
2. **Add, do not change.** New files only. Allowed edits:
   `ocdm_doppler/__init__.py` (exports), `README.md`,
   `ocdm_doppler/CLAUDE.md`. If something cannot be done without changing
   an existing module, **stop and ask me first**.
3. **Runtime.** Before each long run, time a `--quick` version and give an
   estimate; if the total exceeds ~35 min, ask first. Memory rule: at least
   3 GB free → 4 processes, otherwise 3; stop if a worker exceeds
   ~400 ms/block or free memory drops below 1 GB. Always run with
   `.venv\Scripts\python.exe`.
4. **Report honestly**, with valid standard errors (for the loop: batches
   of at least 10 loop time constants, or the autocorrelation correction;
   for CSB: independent Monte-Carlo trials, bootstrap SE of the RMSE).

Signal, SNR definition and channel: the same as Steps 7–8 (OCDM, N = 16
chirps + 4-zero guard, P = N_sym = 20, the repo's SNR definition, working
point WP = 4 dB). Single-scale channel model (advisor approved): all paths
share one Doppler scale.

## The estimator (what Socheleau does)

With the time-warping function `psi(t) = mu1·t + mu2·t²` and the cyclic
period `Ts` (for us: the OCDM block period, `P` samples), the cost is the
projection of `|r|²` on a chirp at the fundamental cycle frequency, eq. (89):

    J(mu1, mu2) = | (1/N_obs) · sum_k |r(k/fs)|² · exp(-i·2π/(Ts·fs) · (mu1·k + mu2·k²/fs)) |²

and `(mu1_hat, mu2_hat) = argmax J` over a bounded region. Steps:

1. **Coarse grid.** For each `mu2` on the grid, all `mu1` grid values in
   one chirp Z-transform (eq. (90)), `O(N_obs log N_obs)` per `mu2` value.
2. **Refinement.** Gradient ascent from the best grid point, with the
   analytic gradient (91) and the Barzilai–Borwein step (92). Socheleau
   reports about 20 iterations on average. Use a maximum number of
   iterations and a tolerance as parameters; record the number of
   iterations per trial.

Mapping to our model `r(t) = x((1+a)t)·e^{j2π a f_c t}`: `psi(t) = (1+a)·t`,
so `mu1 = 1 + a` and, with acceleration, `mu2 = ȧ/2` in our time unit.
Socheleau's sign convention (`v = 1500(1 − mu1)`) may differ from ours:
**define everything through `psi` in our convention and verify the sign
and scale on a noiseless signal** (Part A).

Parameters (generic, derived from the observation length, not hard-coded):

- Search bounds: Socheleau's physical bounds, |v| ≤ 10 m/s and
  |acc| ≤ 1 m/s² at c = 1500 m/s, i.e. |mu1 − 1| ≤ 6.67e-3 and the
  corresponding `mu2` bound in our time unit.
- Grid steps: Socheleau's steps (1/6 m/s and 1/2 m/s² at T_obs = 1 s)
  correspond to about 1/3 of the main-lobe width in `mu1` (`Ts/T_obs`) and
  1/2 of the main-lobe width in `mu2` (`Ts/T_obs²`). Use
  `d_mu1 = Ts/(3·T_obs)` and `d_mu2 = Ts/(2·T_obs²)` by default, as
  parameters; check on the noiseless cost (Part A) that the grid never
  misses the main lobe.
- Sampling: Socheleau requires `fs ≥ 4B` so that `|r|²` does not alias in
  cycle frequency. Use the same `|r|²` sample stream that the CB-SFS
  detector uses. If that stream does not meet the condition, **stop and
  tell me** before changing anything.

Two variants, both reported:

- **CSB-2D (as published):** searches `(mu1, mu2)`; the estimator does not
  know the Doppler is constant. This is the fair "Socheleau" baseline.
- **CSB-1D:** `mu2 = 0` fixed (static Doppler known). This is the best case
  for CSB in the static scenario. Label it clearly as our restriction, not
  Socheleau's method.

Only the fundamental cycle frequency is used, as in the paper. Do not add
harmonics or DC removal to the published variant. If you think either one
matters, add it as a clearly labelled extra variant and report it
separately.

## Part A: implementation and checks

New module `ocdm_doppler/csb_socheleau.py` and `verify_csb.py`.

Checks (all must pass before Part B; report the numbers):

1. **CZT = direct sum.** The grid of eq. (90) equals eq. (89) evaluated
   directly, to numerical precision.
2. **Gradient.** The analytic gradient (91) matches finite differences of
   (89) at random points.
3. **Noiseless sign and scale.** For several `a_true` across the bounds
   (both signs, including near the bounds), noiseless, single-scale
   channel and the Step 7 multipath channels: `mu1_hat − 1 = a_true` with
   the error far below the noisy RMSE at the WP. Do this for CSB-2D and
   CSB-1D, for each observation length used in Part B.
4. **Grid coverage.** Plot the noiseless `J(mu1)` (cut at the true `mu2`)
   with the grid points marked, for the shortest and the longest `T_obs`:
   the main lobe holds at least 2 grid points.
5. **Barzilai–Borwein.** Histogram of the number of iterations at the WP;
   fraction of trials that stopped at the iteration cap (should be ~0).

**Stop after Part A**, show me the check results, and wait for my approval
before Part B.

## Part B: static comparison (RMSE vs SNR)

Constant `a_true`, drawn uniformly within the bounds per trial (so that no
grid alignment helps either method). Same signal and noise realisations for
CSB and the loop wherever possible.

**Matching the observation length.** CSB gives one estimate from `T_obs`.
The loop, in steady state, averages with an effective window. For the
first-order loop the variance factor is `g/(2 − g)`, i.e. `N_c/L` when
`g = 2/(1 + M)` with `L = M·N_c`. So compare:

| CSB observation | Loop (final stage: N_seg = 2048, N_c = 24000, first order) |
|---|---|
| `L = M·N_c` samples | `g = 2/(1 + M)`, steady state, started locked at `a_true` |

for `M ∈ {1, 4, 10}` (M = 1 means g = 1, i.e. single-block measurements).
Also give CSB with `T_obs` equal to Socheleau's 1 s in our sample units if
that differs from these, as a reference point.

SNR grid: from −4 dB to 16 dB in 2 dB steps, plus the WP. Trials: at least
300 per point for CSB (Socheleau uses 300); for the loop, enough steady-state
blocks for an SE below 10% of the RMSE.

Report for each `M` and SNR:

- RMSE of `a` (CSB-2D, CSB-1D, loop), with SE.
- For CSB-2D also Socheleau's normalised metric, eq. (24), with
  `psi` over `[0, T_obs]`, so that our numbers can be set against his
  Fig. 6 (state clearly that the signal, channel and SNR definitions
  differ).
- Bias of each method.
- Outlier rate (|error| beyond the main lobe) for CSB, and the RMSE with
  and without outliers; for the loop, the fraction of blocks out of lock.
- The loop's linear-model prediction `(σ_e/K_d)·sqrt(g/(2 − g))` next to
  the measured loop RMSE.

Figures: RMSE vs SNR, one panel per `M`, three curves plus the loop
prediction, log y-axis, no symlog. Mark the WP.

## Part C: complexity

Count complex multiplications per estimate and per second of signal, for:

- CSB-2D: CZT grid (number of `mu2` values × CZT cost) + BB iterations
  (measured mean number × cost of one gradient and one cost evaluation).
- CSB-1D: one CZT + BB.
- The loop: per block, 2 cost evaluations of the CB-SFS detector (use the
  existing operation count from `count_ops_lag0.py`).

Express both as formulas in `N_obs`, the grid sizes and the iteration
count, then give the numbers for each `M`. Also give measured wall-clock
time per estimate, as a sanity check only (not the main metric).

Note: CSB produces one estimate per `T_obs`; the loop produces one per
block. State the cost both per estimate and per second of signal.

## Part D: report and docs

- `results/csb_static.md`: setup, the checks, the RMSE tables and figures,
  the complexity table, and a short plain conclusion (which method is more
  accurate at which SNR and `M`, and at what cost). Include a
  "differences from Socheleau's setup" paragraph (signal, SNR definition,
  channel, cycle period).
- `README.md` and `ocdm_doppler/CLAUDE.md`: add the new module and results,
  plus open items.
- Commit after each part with a clear message.
