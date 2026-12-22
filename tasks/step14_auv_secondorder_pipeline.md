# Step 14: AUV accelerations, the second-order loop on long ramps, and a pipelined (sample-by-sample) loop

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md`,
`tasks/step13_acoustic_motion_parabolic.md`, `results/acoustic_preset.md`,
`results/acoustic_motion_design.md` and `results/acoustic_motion.md` first.
Start with `git pull` (latest: b0b7264). Use the acoustic preset
(`presets_acoustic.preset_acoustic`, 20 kHz, band-limited model) throughout.

## Why this step

The advisor answered Step 13 with three points:

1. **Accelerations.** For an AUV the base scenario should be
   0.1-0.5 m/s² (Step 13 used Socheleau's up to 1 m/s²).
2. **Theory of the loop order.** A first-order loop suits a constant
   parameter, a second-order loop a parameter that changes linearly, a
   third-order loop a parameter that accelerates. A constant acceleration
   makes the Doppler factor change linearly, so a second-order loop should
   track it with no steady-state error. Step 13 found the first-order loop
   with g = 1 best at 1 s blocks, which he finds odd ("maybe the
   implementation?").
   Our current reading (to be confirmed or refuted here):
   - the theory concerns what the loop tracks, i.e. the **one-block
     prediction**, and there the second order did win on S1 (about 2x);
   - with g = 1 the **filtered** estimate of a block is that block's own
     measurement, with no memory, so it has no lag whatever the motion;
   - at 1 s blocks the S1 runs left only about 9 blocks after lock, and no
     second-order design settles in that time (acoustic_motion_design.md).
3. **Pipeline.** Do not start each update with new samples only: update
   more often on a sliding window. Since the cost is counted per sample,
   this should not change it, and the loop works more continuously.

Every result section needs a short plain-language "why" paragraph, as in
Step 13.

## Part A: AUV accelerations and long ramps (block loop, as in Step 13)

### Scenarios (20 kHz, single path, from a_hat0 = 0)

- **S1-long (theory check).** a(t) = (v0 + vdot·t)/c, v0 ~ U[−3, 3] m/s,
  vdot = ±{0.1, 0.25, 0.5} m/s² (random sign), 20 profiles per |vdot|,
  run length long enough that the second-order final stage settles and
  then has at least 30 blocks of steady state (compute the length from
  the design; report it). CSB-2D with its search region widened to cover
  the profiles (Step 13 fairness fix: the cost does not change).
- **S3, AUV manoeuvre (realistic).** v0 ~ U[−3, 3] m/s; at a random time
  after lock, one acceleration phase with |vdot| ∈ {0.1, 0.25, 0.5} m/s²
  (random sign) until the speed has changed by Δv ~ U[1, 3] m/s, then
  constant speed again. 20 profiles per |vdot|, 60 s or more (enough for
  the phase to fit after lock). Use `CallableDoppler` with the closed-form
  integral.

### Design

As in Step 13: choose N_c ∈ {4000, 10000, 20000} and the poles of the
first- and second-order final stages from the linear model (analytic
sigma_e/K_d, ramp lag, settling time) for each |vdot|, report the predicted
RMSE of each choice before simulating, then simulate the best one or two N_c
per scenario. With smaller accelerations the change per block is smaller
(about 2-9 sigma at 1 s blocks), so memory, short blocks and the second
order may pay; the design must show where.

### Methods

Loop first order (designed p, and g = 1), loop second order (critically
damped, designed p1), CSB-2D per window. No hybrids.

### Metrics (noiseless and the WP)

- RMSE of the **filtered** estimate and of the **one-block prediction**,
  both against a(t) at the block centre, (i) over all blocks after lock,
  (ii) S1-long: over the steady-state blocks only, (iii) S3: during the
  acceleration phase and during the constant-speed phases separately.
- **Theory check on S1-long:** the steady-state mean error (lag) of each
  loop's prediction and filtered estimate against the theory (first order:
  −beta/g for the prediction, where beta is the change of a per block;
  second order: 0). Show the mean error against block index for one |vdot|
  (figure).
- Cost in RM/sample, time to lock, loss-of-lock events.

## Part B: a pipelined (sample-by-sample) loop

### Idea and implementation

Keep the detector of the block loop (DC-removed CB-SFS, N_Delta = {0},
probes at alpha_hat ± delta, early-late), but run it continuously:

- **One NCO per probe.** Each probe's demodulating phasor advances sample
  by sample with the probe's current frequency:
  phi[k+1] = phi[k] + 2π·alpha_probe[k]. When the loop updates alpha_hat,
  only the NCO frequency changes from that sample on; past demodulated
  samples are kept, as in a PLL.
- **Running sums.** The segment projections R(n) (sum of the last N_seg
  demodulated samples) and the sum of the products R(n)·R*(n − N_seg)
  over the last N_c samples are kept as running sums: add the new term,
  subtract the term that leaves the window (store the terms). So the
  per-sample work is the same as in the block detector.
- **Update.** Every N_u = N_c/K samples, form C± from the running sums and
  e = (C+ − C−)/(C+ + C−), and update the loop filter. K = 1 is the block
  loop (same window, same update rate).
- **DC removal.** The mean of |y|² over the sliding window changes with
  the window. Use a running mean over the window (exact) if it fits the
  running-sum structure; otherwise a one-pole high-pass on |y|² with a
  time constant much longer than N_seg. Check that the bias stays as in
  the block detector (Section 6.1 of the report).
- **Loop gains.** Keep the loop's noise bandwidth fixed in Hz when K
  changes (per-update gains scaled accordingly); report the mapping. With
  overlapping windows the detector errors of consecutive updates are
  correlated; account for it in the linear model (the error is a sliding
  average of a per-sample noise) and say how.
- **The estimate to score.** The window of the last N_c samples measures
  the Doppler factor at its centre, N_c/2 samples back. Report (i) the
  estimate referred to the window centre (the pipelined counterpart of the
  filtered estimate) and (ii) the estimate extrapolated to the current
  sample with the second-order slope state (the counterpart of the
  prediction).

Write it as a new module (e.g. `ocdm_doppler/loop_pipeline.py`); stop and
ask before changing an existing one.

### Checks before any motion run

1. **K = 1 reproduces the block loop**: constant Doppler, S-curve, K_d0 and
   sigma_e/K_d at the WP and noiseless, against the block detector on the
   same data (within MC error).
2. **Cost**: count RM/sample (Step 9 Part C conventions) for K = 1, 2, 5,
   10, 20; confirm that it does not grow with K (or say what grows and why).
3. **Constant Doppler with K > 1**: steady-state RMSE against the linear
   model with correlated errors.

**Stop after these checks and show me the results, the gain mapping and a
run-time estimate before the motion runs.**

### Motion runs (after my approval)

S1-long and S3 at the |vdot| of Part A, and the two hardest wave cases of
Step 13 (V_w = 1 m/s, T_w = 4 and 8 s), at the N_c chosen in Part A and
K ∈ {1, 5, 20}; first- and second-order filters. Compare with the block
loop and CSB-2D of Part A / Step 13 on the same profiles and noise.

## Order and reports

1. Part A design: report the design and the run-time estimate, **stop and
   ask**.
2. Part A runs, report `results/auv_secondorder.md`.
3. Part B implementation and checks, `results/pipeline_checks.md`, **stop
   and ask**.
4. Part B motion runs, `results/pipeline_motion.md`.

Rules as usual: new files only (allowed edits: `__init__`, README,
CLAUDE.md); `--quick` timing first, ask if a run exceeds ~35 min; memory
rule (>= 3 GB free -> 4 processes, otherwise 3; stop if a worker exceeds
the per-block time limits in CLAUDE.md or free memory falls below 1 GB);
low-memory guard on; honest SEs; SNR as label and received; commit after
each part.
