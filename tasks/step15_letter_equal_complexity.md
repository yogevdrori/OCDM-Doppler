# Step 15: equal-complexity comparison in motion, a phase-difference baseline, and the Letter figures

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md`,
`tasks/step14_auv_secondorder_pipeline.md`, `results/equal_complexity.md`,
`results/auv_secondorder.md`, `results/pipeline_checks.md` and
`results/pipeline_motion.md` first. Start with `git pull` (latest: 1d9894f).
Use the acoustic preset (`presets_acoustic.preset_acoustic`, 20 kHz,
band-limited model) throughout, unless a part says otherwise.

## Why this step

The advisor thinks the results fit a 5-page Letter. He asked for:

1. **Performance at equal complexity, same SNR, in a dynamic scenario**,
   against the competitor (Socheleau's CSB).
2. **Figures:** the S-curves of both schemes; the normalised estimation error
   vs SNR and vs the Doppler value in steady state, with the competitor and
   the theory.

A literature check also found the closest relative of our cost function: the
Oerder-Meyr style estimator (Eynard & Laot, OCEANS'08). It uses the same
feature (the spectral line of |r|^2, measured segment by segment) but reads
the time scale **open-loop from the phase progression** of consecutive
segment projections. A reviewer will likely ask for it, so it is added as a
baseline (Part A). In our notation it is the **phase** of the same lag sum
whose **magnitude** is our cost C, so it costs almost nothing extra.

Keep in mind what Step 12 already showed at constant Doppler: at equal
complexity, a loop on Socheleau's cost J (early-late on J, or CSB tracking
from the previous estimate) is about 20% more accurate than our loop,
because its coherent length is the whole window. Our claimed advantages are
therefore (a) a wide pull-in range at the same cost (P/N_seg vs P/L), and
(b) blind acquisition. This step must test (a) honestly in motion, not
assume it.

Every result section needs a short plain-language "why" paragraph, as in
Steps 13-14.

## Rules (unchanged)

- New files only. Allowed edits: `__init__.py`, `README.md`,
  `ocdm_doppler/CLAUDE.md`. Stop and ask before changing an existing module.
- Use `.venv\Scripts\python.exe`.
- `--quick` timing first for every study. If a full run is estimated above
  ~35 min, stop and ask (an overnight run is fine once agreed; put all long
  runs of the step into one overnight batch where possible).
- Memory: >= 3 GB free -> 4 processes, otherwise 3. Stop if a worker exceeds
  the per-block limits in CLAUDE.md or free memory falls below 1 GB. Keep the
  low-memory guard on.
- Honest standard errors (bootstrap over profiles/trials), state n.
- Raw data under `results/*_raw/`, not committed if large (check
  `.gitignore`; never commit more than a few MB of raw data).
- Commit after each part. The user pushes (`! git push`).

## Part 0: correct current-sample estimate of the pipelined loop

`loop_pipeline.run_pipeline` records `cur = a_f + b_hat*(N_c/2)/N_u` for the
second order. Step 14 found that the time reference of the estimates was
wrong and corrected it in the reports, but the code still records the old
`cur`, which counts the slope twice. Do not edit `loop_pipeline.py`. Add a
new module (e.g. `ocdm_doppler/pipeline_estimates.py`) with a function that
returns the correct estimate at a given sample time from the recorded
(filt, b, k) and the update times, with the time reference stated in its
docstring. Check it: (1) noiseless ramp, second order, steady state: error
-> 0 within SE; (2) it reproduces the corrected S3 numbers in
`results/pipeline_motion.md`. Use it for every pipeline result below.
Report in `results/pipeline_estimates.md`.

## Part A: the phase-difference (Oerder-Meyr style) estimator and detector

### Definition

With z = |y|^2 - mean and the segment projections R(alpha, n) already used
by our cost, define

    S = sum_n R(alpha0, n+1) R*(alpha0, n)      (lag one segment, N_seg samples)

at the nominal cyclic frequency alpha0 = 1/P. A residual scale eps moves the
line, and the phase of S rotates by about 2*pi*eps*N_seg/P per segment.
Derive the exact relation with the repo's sign and time conventions (check it
against the noiseless simulation, do not assume the sign), then:

- **A1, feedforward (as Eynard & Laot):** a_hat = (P / (2*pi*N_seg)) *
  arg(S) per window, from the nominal (or a coarse) resampling. Unambiguous
  for |eps| < P/(2*N_seg), half our pull-in range. Also the averaged form of
  their paper (mean of differences of unwrapped per-segment phases) if it
  differs.
- **A2, as a detector in our loop:** e_phi = (P/(2*pi*N_seg)) * arg(S) used
  in place of the early-late error (K_d = 1 by construction; check).

### What to measure (constant Doppler, acoustic preset, N_c and N_seg as in
the Step 13-14 designs; also the Step 12 wide-model setting for continuity)

1. Noiseless S-curves of e_phi vs eps next to the early-late S-curve
   (normalised to K_d): linear range, pull-in, sign.
2. sigma_e/K_d vs SNR (label -10 ... 20 dB, at least 7 points) for e_phi and
   early-late, same trials. Compare with the analytic early-late formula
   (`analytic_sigma`). If you can derive the phase detector's variance with
   the same ingredients (A, D, S_v, Q), do so and check it; if not, say so.
3. Cost per sample of A1 and A2 (RM/sample, same counting rules as
   `rm_per_sample`); note what is shared with our cost.
4. Loop RMSE with A2 vs early-late at the WP SNR, same loop filter.

**Stop point.** Report in `results/phase_detector.md` and stop before
Part B. If the phase detector is clearly better (or clearly worse) than
early-late, the advisor and the user decide how Part B uses it.

## Part B: dynamic comparison at equal complexity

### Methods

- **Ours, block loop** (Step 14 designs: first order g = 1 and designed p;
  second order), with gear-shift acquisition from a_hat0 = 0.
- **Ours, pipelined loop** (Step 14, K = 5, first and second order).
- **CSB-2D as published, rate-limited to our budget.** Its cost per window is
  ~240-360 RM/sample (Step 14), our loops 17 (block) and 46 (pipeline). At
  equal complexity CSB-2D can run one window in every U = ceil(cost_CSB /
  cost_ours) windows. Between runs: (i) hold the last estimate, (ii) linear
  extrapolation from the last two (or its own mu2 estimate of the
  acceleration, if that is cleaner; say which). Report both, at both budgets
  (ours-block and ours-pipeline). Also report unlimited CSB-2D (every window)
  as a reference.
- **Loop on Socheleau's cost (early-late on J, Step 12)** at the same budget,
  with one full CSB-2D search at the start for acquisition (its cost
  amortised over the run and reported). This separates "feedback" from "our
  cost": it is our framework with a narrow-lobe cost.
- **Phase-difference estimator** A1 per window (and A2 in the loop if
  Part A recommends it).

### Scenarios (20 kHz, single path)

- **S3, AUV manoeuvre** (Step 14): v0 ~ U[-3, 3] m/s, one acceleration phase
  |vdot| in {0.1, 0.25, 0.5} m/s^2 until Delta v ~ U[1, 3] m/s, 60 s,
  20 profiles each.
- **Waves** (Step 13 settings, the T_w and V_w values used there).
- **S4, pull-in probe:** S3 at |vdot| = 0.5 m/s^2 with a signal dropout
  (noise only) of D in {1, 2, 4} s starting inside the acceleration phase.
  During the dropout the true scale moves by up to vdot*D/c (about
  3.3e-4 ... 1.3e-3), compare with P/L (J) and P/N_seg (ours). Every tracker
  keeps its last state during the dropout (a loop just sees noise; say what
  each estimator outputs). This scenario is designed to test the pull-in
  claim; report it as such.

SNR: the WP (4 dB label) and one lower SNR (e.g. -2 dB label) plus noiseless.

### Metrics

As Step 14: filtered estimate per block (and the correct current-sample
estimate for the pipeline, Part 0), against a(t) at the same time; RMSE over
profiles with bootstrap SE; separately in the acceleration phase and the
constant-speed phases; loss of lock (|error| > P/(2*N_seg) for ours, the
same absolute threshold for every method, and also > P/(2L)); time to
re-lock after a dropout; RM/sample for every method, with the formula.

### Design and timing

Before simulating, write the plan (U for each budget, run lengths, number
of profiles, estimated time) into `results/equal_complexity_motion_design.md`,
run `--quick`, and stop if the full run exceeds ~35 min unless it is the
agreed overnight batch.

Report in `results/equal_complexity_motion.md`: one table per scenario, a
short "why" for each, and a summary table "RMSE at equal complexity" with
the two budgets.

## Part C: figures for the Letter

All figures in matplotlib, IEEE single column (3.5 in wide, about 2.6 in
high), smallest text >= 7 pt, saved as PDF (vector) plus a PNG preview, into
`results/figures/letter/`. Each figure's data also as CSV next to it, and
one script `make_letter_figures.py` that redraws all of them from the CSVs.
Use one colour and one marker per method, the same in every figure; never
colour alone (marker or line style too).

1. **S-curves.** Noiseless e(eps)/K_d vs eps for our cost (the N_seg of the
   final stage, and one shorter N_seg) and early-late on J (window L), on one
   axis in absolute eps, so the pull-in ratio L/N_seg is visible; mark
   +-P/N_seg and +-P/L. Optionally the phase detector (Part A).
2. **Error vs SNR (steady state, constant Doppler).** RMSE of a_hat (and the
   normalised error RMSE/|a| on a second figure or panel, at a stated |a|)
   vs SNR label (with the received SNR on a top axis or in the caption):
   ours (block loop, and pipeline K = 5), CSB-2D (unlimited and at our
   budget), early-late on J, phase estimator, and the analytic theory curve
   for ours. Mark the WP.
3. **Error vs Doppler value (steady state, WP SNR).** RMSE and RMSE/|a| vs
   |v| from 0.1 to 10 m/s (log axis), same methods; the theory line for
   ours. Expected: absolute RMSE flat in a (Sec. 4.5 of the report), so the
   normalised error falls as 1/|a|; say this in the caption.
4. **Error vs complexity (dynamic, S3 0.25 m/s^2, WP).** RMSE vs RM/sample
   (log x) for every method and budget of Part B. This is the
   "equal complexity" figure.

Check every figure at its printed size (no overlaps, no clipped labels,
text >= 7 pt) before committing. Report the figure list with captions in
`results/letter_figures.md`.

## Stop points

1. After Part 0 + Part A: report and stop (Part A's stop point).
2. Before any run estimated above ~35 min that is not the agreed overnight
   batch.
3. If a method needs a change in an existing module.
