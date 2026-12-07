# Step 8: acquisition with a growing segment length (N_seg gear-shifting)

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md` and the
Step 4–7 task files first.

## Why this step (advisor meeting, Dec 2026)

The detector's capture (pull-in) range is about `±N_sym/N_seg` and its slope
is `K_d ≈ 1.72·N_seg/N_sym`, so their product is fixed for a given `N_seg`
(`results/cost_accuracy.md`: ±0.042, ±0.021, ±0.0105, ±0.0053 for
N_seg = 512, 1024, 2048, 4096). A large `N_seg` gives accuracy but a narrow
capture range; the low-cost design (N_c = 48000, N_seg = 4096, M = 4) has
only ±5e-3. The advisor approved the idea of **starting with a small
`N_seg` (wide capture range) and increasing it after the loop has
converged**. A wide range is needed only during acquisition, accuracy only
during tracking.

Target scenario for the larger Doppler values: the literature survey
(advisor email, Dec 2026) proposes the motion scenario of Socheleau 2025
(IEEE JOE): radial velocity uniform in [−10, 10] m/s and acceleration
uniform in [−1, 1] m/s² (c = 1500 m/s, so |a| up to 6.7e-3 and
|da/dt| up to 6.7e-4 per second).

## Principles (unchanged)

1. **Generic.** The schedule works with any waveform, channel, cost
   function (`cbsfs.cost_function`, `cbsfs_dc.cost_function_dc`), loop
   filter (first or second order) and Doppler profile.
2. **Add, do not change.** New files only. Allowed edits:
   `ocdm_doppler/__init__.py` (exports), `README.md`,
   `ocdm_doppler/CLAUDE.md`. `loop_wf2.run_loop_det` takes one fixed
   `N_seg`; write a new runner rather than editing it. If something cannot
   be done without changing an existing module, **stop and ask me first**.
3. **Runtime.** Before each long run, time a `--quick` version and give an
   estimate; if the total exceeds ~35 min, ask first. Memory rule: at least
   3 GB free → 4 processes, otherwise 3; stop if a worker exceeds
   ~400 ms/block or free memory drops below 1 GB. Always run with
   `.venv\Scripts\python.exe`.
4. **Report honestly**, with valid standard errors (batches of at least 10
   loop time constants, or the autocorrelation correction; never the spread
   of 2 realisation means).

Detector for this step: the **DC-removed** cost function, `Delta = {0}`,
OCDM, unless a part says otherwise.

## Part A: the schedule, the lock detectors and the runner

New module, e.g. `ocdm_doppler/gearshift.py`.

### A.1 Stages

- A **stage** = (`N_seg`, loop filter design). `delta = 0.25/N_seg` and the
  detector gain `K_d0(N_seg)` follow from `N_seg`. The filter is designed
  from a pole (first order: `mu = (1 − p)/K_d0(N_seg)`; second order: the
  Step 6 critically damped design) so that the loop gain `g` is the one
  chosen for that stage, whatever `N_seg` is.
- `K_d0(N_seg)`: measure it (noiseless, open loop, small offsets, as in
  Step 4) for every `N_seg` and every `N_c` used, and store it; report it
  next to the analytic value `2(4 − π)·N_seg/N_sym`.
- At a switch only `N_seg`, `delta` and the filter gains change; `a_hat`
  (and `b_hat` for a second-order filter) carry over unchanged.

### A.2 Lock detectors (blind: no SNR, no knowledge of a)

The runner records, per block, `e` and the cost level `L = C+ + C-`.
Implement these indicators, each over a sliding window of `W` blocks
(default `W = n95` of the current stage, my pick):
1. **Sign-change rate** `rho`: the fraction of consecutive blocks in the
   window where `e` changes sign. In lock `e` is noise around zero and
   `rho ≈ 0.5`; while pulling in, `e` keeps one sign and `rho` is small.
   Default threshold `rho ≥ 0.3` (my pick; report the false-alarm and
   miss rates you observe).
2. **Averaged error**: an exponential average of `e` with the stage's time
   constant; locked if `|avg(e)| < eta`. Choose `eta` from the stage's
   noiseless S-curve (e.g. the `e` value at a quarter of the next stage's
   capture half-width) and say what you chose.
3. **Cost level** (needed with either of the above): outside the main lobe
   `C+` and `C-` are both small and noisy, so `e` flips sign at random and
   indicator 1 would wrongly report lock. Require `L` to stay above a
   fraction `kappa` of a reference level: the running maximum of the
   windowed mean of `L` within the current stage (default `kappa = 0.5`,
   my pick). This needs no SNR.

A **lock decision** = (indicator 1 **or** 2, as configured) **and**
indicator 3. Compare indicator 1 with indicator 2 throughout; do not drop
either.

### A.3 Switching rules (implement both, behind one interface)

1. **Time-only** (kept as a comparison): stay in stage `j` for
   `n_j = ceil(2 · n95(stage j))` blocks, then switch.
2. **Time + lock**: stay at least `n95(stage j)` blocks, then switch at the
   first block where the lock decision has held for `W/2` consecutive
   blocks.

### A.4 Runner

Like `run_loop_det` (same block generation, noise stream and
`FilterLoopResult`), plus per block: the stage index, `N_seg`, `e`, `L`,
the lock indicators, and the switch times.

### A.5 Checks before any study

- With a one-stage schedule the runner reproduces `run_loop_det` bit for
  bit.
- Large-Doppler sanity check: noiseless open-loop S-curves at
  `N_seg = 512` for `a_true` = 1e-2 and 2e-2 (`N_c = 24000`, so the signal
  drifts 240 and 480 samples inside one block). Confirm that the S-curve
  is centred on `a_true` with the expected slope, i.e. that the channel
  model and the predicted cycle frequency hold at large `a`. If not, stop
  and report.
- Lock indicators on known cases: their values (a) locked, (b) pulling in,
  (c) outside the main lobe, noiseless and at the WP. Report the
  distributions of `rho` and `L/L_ref` in each case, which justify (or
  correct) the default thresholds.

**Stop after Part A and report** (with a timed `--quick` estimate for
Parts B–C) before running anything else.

## Part B: acquisition from an unknown Doppler (constant a)

Start every run at `a_hat0 = 0`.
- `a_true` ∈ {±2e-3, ±5e-3, ±8e-3, ±1.2e-2, ±1.6e-2, ±2e-2} (avoid values
  with integer `a·N_c`; offset them slightly).
- Schedules:
  - single stage `N_seg = 2048`, `p = 0.99` (current design);
  - single stage `N_seg = 4096`, `p = 0.99`;
  - two stages 512 → 2048;
  - three stages 512 → 1024 → 2048 (or → 4096; say which you ran).
  Acquisition stages use a fast pole (`p = 0.9`, my pick); the final stage
  uses `p = 0.99`. Each multi-stage schedule runs with both switching rules
  (time-only and time + lock), and time + lock with indicator 1 and with
  indicator 2.
- SNR: noiseless and the WP (4 dB).
- Per (schedule, rule, a_true, SNR), over several seeds:
  - **capture probability**: final `|a_hat − a|` below 5 × the final stage's
    steady-state RMSE;
  - **false lock**: converged elsewhere (report the values);
  - **time to lock** (blocks and seconds) and the switch times;
  - **steady-state RMSE and bias** after lock, compared with the
    single-stage design in its own capture range (they should agree).
- **Error per stage**: for each run, the standard deviation of
  `a_hat − a` within each stage (excluding its first `n95` blocks), next to
  the prediction `(sigma_e/K_d)(N_seg) · sqrt(g/(2 − g))` for that stage.
  The error should shrink stage by stage as predicted.

Figures:
- capture probability vs `a_true`, one curve per schedule and rule;
- **error vs time**: `a_hat − a` against time for a few example runs
  (noiseless and WP), with vertical lines at each switch, the stage
  (`N_seg`) labelled in each segment, and the per-stage standard deviation
  (measured and predicted) written in each segment.

## Part C: acquisition under motion (Socheleau scenario)

- Constant-acceleration profiles (ramps in `a`): initial velocity uniform in
  [−10, 10] m/s and acceleration uniform in [−1, 1] m/s², drawn per run;
  duration 3 s; `a_hat0 = 0`.
- Compare the single-stage current design, the low-cost design
  (N_c = 48000, N_seg = 4096, M = 4, if the runner supports M; otherwise
  skip it and say so) and the best gear-shift schedule of Part B, with both
  switching rules. Run the first-order loop and the Step 6 second-order
  loop (zero ramp lag).
- Note: with a ramp, the first-order loop has a steady lag, so `e` has a
  non-zero mean in lock and the sign-change rate may drop although the loop
  is locked. Report how often this happens; the second-order loop should
  not show it.
- Report per configuration: capture probability, time to lock, and the RMSE
  of `a_hat − a_bar` after lock, noiseless and at the WP.
- Check that no switch causes a loss of lock (error just before vs just
  after each switch).

Figures:
- distributions (box plots or CDFs) of time to lock and of the RMSE after
  lock, per configuration;
- error vs time for a few example runs, as in Part B.

## Part D: report

- `results/gearshift.md` with the tables above, the chosen thresholds, the
  measured `K_d0(N_seg)` table, and honest notes on anything unexplained.
- Update `README.md` ("Step 8 results") and the open items in
  `ocdm_doppler/CLAUDE.md`.
- Commit and push.

## Part E (optional, only after B–D): falling back to a wider stage

After the final stage is reached, the narrow capture range can be lost (an
abrupt manoeuvre, or a switch made too early). Add a fall-back rule:
- If the lock decision fails for `2W` consecutive blocks (stricter than the
  switch-up condition: hysteresis), step back one stage (or to the widest
  stage: implement both); after re-lock, switch up again as in A.3.
- Test cases: (a) a fast change of `a` by more than the final stage's
  capture half-width within about 0.1 s (a steep `PiecewiseLinearDoppler`
  segment); (b) the Part C ramps, to count false fall-backs and any
  back-and-forth switching between stages.
- Report: re-acquisition probability and time, false fall-backs per
  minute, and whether stages chatter. Figure: error vs time with the
  switches marked, for case (a).

## Questions to ask me before running (if unclear)

- If the two switching rules or the two lock indicators give clearly
  different results, report both; do not drop one.
- If a part needs a change to an existing profile or runner module, stop
  and ask.
