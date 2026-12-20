# Step 13: time-varying Doppler at an acoustic sampling rate, and a three-point (parabolic) detector

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md`,
`tasks/step8_acquisition_gearshift.md`, `tasks/step9_csb_socheleau_static.md`,
`tasks/step12_equal_complexity.md`, `results/gearshift3.md`,
`results/equal_complexity.md` and `results/analytic_sigma.md` first. Start
with `git pull` (latest: 2bc908b).

## Why this step

The advisor asked for two things:

1. **Acceleration.** With a Doppler factor that changes, Socheleau's
   estimator needs a two-dimensional search (velocity and acceleration),
   while a loop does not. He expects a second-order loop to be needed, and
   asked for an experiment.
2. **A better detector from a Taylor expansion of the cost.** A quadratic
   approximation of the cost around its peak gives a three-point detector:
   fit a parabola to C at (alpha_p − delta, alpha_p, alpha_p + delta) and use
   its vertex as the error estimate.

He also asked that every observation comes with an **intuitive
explanation** (why it happens), not only the numbers. Each result section
of the reports below must have a short "why" paragraph.

**The time-scale problem.** All motion results so far (Steps 5, 6, 8 Part C,
gearshift3) use `f_samp_syn = 4 MHz`, inherited from the radio setup: one
block of N_c = 24000 samples lasts 6 ms. An acoustic receiver samples at
tens of kHz, where the same block lasts about 1 s, so a given physical
acceleration changes `a` about 200 times more per block. Constant-Doppler
results are unaffected (they depend only on sample counts); motion results
are not, and must be redone here.

## Part A: the acoustic preset and checks (do first, report before Part B)

- **Preset.** `f_samp_syn = 20e3`, `f_Tx = 20e3` (Socheleau's carrier),
  everything else as the WP preset. Use the **band-limited** signal model
  (Step 10). Build the preset by constructing `SystemParams` with these
  values (no change to `params.py`). The carrier and the CFO cancel in
  |y|², so they should not matter; check it.
- **Find every place that assumes 4 MHz or 1 GHz** (constants, tolerances,
  closed-form integrals with f_Tx, time units in profiles, noise seeding,
  anything in seconds). List them in the report. If an existing module
  must change, **stop and ask**.
- **Invariance check (constant Doppler).** At 20 kHz and at 4 MHz, same
  sample counts (N_c = 20000, N_seg = 2048), same seeds: K_d0, the S-curve
  and sigma_e/K_d at the WP must agree to within Monte-Carlo error (they
  should be identical up to the carrier phase). Compare sigma_e/K_d also
  with `analytic_sigma.predict`.
- **The numbers that set the problem.** For each scenario of Part B and
  each block length considered: the largest change of `a` per block, the
  change of `a` within one block, sigma_e/K_d at the WP (measured or from
  `analytic_sigma`), and the main-lobe half-widths of our cost (P/N_seg)
  and of CSB's J over the block (P/L). Put them in one table. The within-
  block change compared with P/L shows why CSB needs mu2 at this rate;
  say so in the "why" paragraph.

## Part B: motion at the acoustic rate

### Scenarios (all at 20 kHz)

- **S1, Socheleau's motion (constant acceleration).**
  a(t) = (v0 + vdot·t)/c, v0 ~ U[−10, 10] m/s, vdot ~ U[−1, 1] m/s²,
  c = 1500 m/s (as Step 8 Part C),
  40 profiles, run length 20 s, starting from a_hat0 = 0 (acquisition
  included).
- **S2, wave motion.** v(t) = v0 + V_w·sin(2π t / T_w + φ), v0 ~
  U[−5, 5] m/s, φ ~ U[0, 2π), V_w ∈ {0.5, 1} m/s, T_w ∈ {4, 8} s (swell),
  20 profiles per (V_w, T_w), run length 60 s, starting from a_hat0 = 0.
  Use `CallableDoppler` with the closed-form integral.

### Block length and loop design

The block length N_c is now a design choice: a longer block lowers the
detector noise (roughly as N_c^−1 at high SNR, `analytic_sigma`) but
increases the change of `a` per block. **Choose N_c and the loop gains
from the linear model** (sigma_e/K_d from `analytic_sigma` or from a short
open-loop measurement, the ramp lag of the first- and second-order loops,
the frequency response H for the waves), over N_c ∈ {4000, 10000, 20000}
(multiples of P; N_seg ≤ N_c/2 − margin), and report the predicted RMSE of
each choice before simulating. Then simulate the best one or two per
scenario. Acquisition: the Step 8 gear-shift schedule (512 → 1024 → final
N_seg), indicator 2 + 3, re-designed per N_c; the final stage second-order
(critically damped, Step 6), b_hat initialised as in gearshift3.

### Methods

1. **CSB-2D as published** (Algorithm 2 of the report /
   `csb_socheleau.csb_estimate`), one independent estimate per window of
   L samples (L = N_c of the loop, and also L = 20000 = 1 s, Socheleau's
   T_obs, if different). Report the estimate at the window centre.
2. **Our loop**: gear-shift acquisition, second-order final stage (as
   above). Also the first-order final stage, to show what the second order
   buys.
3. **Hybrid (our framework with Socheleau's cost, label it so)**:
   acquisition as method 2; after lock, hand over to an early-late
   detector on CSB's J over the block, J evaluated at
   (mu1 = 1 + a_hat ± delta_J, mu2 = mu2_hat), with mu2_hat taken from the
   loop's slope state b_hat (a1 = b_hat / T_block, mu2 = a1 / 2, see the
   `csb_socheleau` docstring for the convention), and a second-order loop
   filter on its output (K_J = 2(4 − π)L/P, as Step 12). So no 2-D search.
   Hand-over rule: propose one (e.g. the final-stage lock indicator held
   for W blocks), report it, and report what happens if the hand-over is
   early (error outside J's capture range).
4. (Optional, only if cheap) **CSB-2D tracking**: one 2-D gradient step
   on (mu1, mu2) from the previous estimate per window (our extension of
   Step 12's method 3 to 2-D).

### Metrics (per method, scenario, SNR: noiseless and the WP)

- RMSE of a_hat against a(t) at the block (window) centre, after lock;
  and against the block mean for the loop methods (say which is which).
- Socheleau's eq. (24) metric per window, for comparability with Step 11.
- Time to lock (s and blocks) and the fraction of profiles that lock;
  loss-of-lock events during tracking.
- Cost in real multiplications per sample (Step 9 Part C conventions),
  including the 2-D grid of CSB-2D.
- For S2: RMSE against V_w and T_w, and the measured gain/phase against H
  of the chosen loop, with the intuition (the loop follows only motion
  slower than its bandwidth).

Report SNR as the repo label and as received SNR (CLAUDE.md note).

## Part C: the three-point (parabolic) detector (constant Doppler; can run first)

At the Section 4 settings (N_c = 24000, N_seg = 2048, delta = 0.25/N_seg,
DC-removed, band-limited model) evaluate C at three points, alpha_p and
alpha_p ± delta, and form

    x_hat = delta · (C+ − C−) / (2 · (2·C0 − C+ − C−))    (alpha units)
    e_par = P · x_hat                                     (a units)

(the vertex of the parabola through the three points; reject the update
when the curvature has the wrong sign, and report how often that happens).

- **Open loop**, as Step 4: S-curve over the pull-in range, the gain
  (slope; ideally 1 in a units, by construction up to the sinc² shape),
  linear range, and sigma_e/K_d, for SNR labels {−5, 0, 2.5, 4, 10, 20, ∞}.
  Compare with the early-late detector on the same blocks. Expected:
  the gain is much less SNR-dependent (a constant noise floor added to
  the three values cancels in both differences; in the early-late
  detector it inflates the denominator, so its gain falls to 0.55 at
  −5 dB), and the same accuracy (the early-late detector already reaches
  the accuracy of the cost's maximum, Step 9). Confirm or refute both.
- Also the bias of x_hat when the peak is off-centre (the sinc² main lobe
  is not a parabola), and whether a known correction removes it.
- **Closed loop**: g = 1 − p with the parabolic detector (no K_d needed),
  steady-state RMSE vs the prediction, and the acquisition time of the
  N_seg = 512 stage from |a| up to the pull-in range.
- Cost: one more evaluation of C per update (report RM/sample).
- If cheap: the same three-point detector on CSB's J (Step 12 setting
  M = 1), against method 3 of Step 12, which already uses a Newton step
  with the analytic curvature.

## Order and reports

1. Part C (short), report `results/parabolic_detector.md`.
2. Part A, report `results/acoustic_preset.md`; **stop and show me the
   Part A table and the Part B design (N_c, gains, predicted RMSE, run-time
   estimate) before running Part B.**
3. Part B, report `results/acoustic_motion.md`.

Each report: setup, tables, and for each observation a short "why"
paragraph in plain words.

Rules as usual: new files only (allowed edits: `__init__`, README,
CLAUDE.md; stop and ask before changing an existing module), `--quick`
timing first, ask if the total exceeds ~35 min, memory rule (≥ 3 GB free →
4 processes, else 3; stop if a worker exceeds the per-block time limits in
CLAUDE.md or free memory falls below 1 GB), honest SEs. Commit after each
part.
