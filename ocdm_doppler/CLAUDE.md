# Project context for Claude Code

This file exists so a fresh Claude Code session in this repo has the full
background without re-deriving it. Read this before doing anything else here.

## Who this is for

Yogev Drori, EE master's student at BGU (non-thesis track, 3-credit project),
specializing in classical signal processing / communications (modem
algorithms: channel, CFO and baud-rate estimation, synchronization, signal
generation). Works in MATLAB and Python. Strong preference for classical,
model-based approaches over deep learning / black-box ML.

Advisor: Ron Dabora (BGU ECE).

## The project

Ron proposed a Doppler-estimation project for OCDM (Orthogonal Chirp
Division Multiplexing) signals, based on two papers:

- **[OCDM]** Z. Tan, *OCDM Signal Analysis* — the signal model, the
  closed-form ambiguity function (AF), and a Section-4 curve-fitting
  algorithm that estimates the Doppler scaling factor `a` by matching the
  empirical AF magnitude against the analytical one over a grid of
  candidate `a` values.
- **[CBSFS]** M. Kumar and R. Dabora, *A Novel Sampling Frequency Offset
  Estimation Algorithm for OFDM Systems Based on Cyclostationary
  Properties*, IEEE Access 7, 2019 — a cyclostationarity-based SFO
  estimator (CB-SFS), reused here to estimate the Doppler scaling factor
  from cycle-frequency shifts.

Zikun Tan (a previous student) ran both estimators and found: the
curve-fitting approach (Section 4 of [OCDM]) performs badly (NMSE ~4.9,
essentially uninformative), while CB-SFS is far more accurate (NMSE ~0.004
in one 20 dB test case vs curve-fit's ~1.49). Ron's take, after seeing this:
the curve-fitting approach is likely resolution-limited/ill-conditioned, and
he suggested moving to a **closed-loop (tracking-loop) detector** instead —
conceptually like a PLL/DLL/Gardner timing-recovery loop: compensate,
discriminate the sign of the residual error, correct, repeat. This avoids
needing an absolute, well-conditioned cost surface (which curve-fitting
needs and doesn't have) — the loop only needs the *sign* of the error and
integrates over time for precision.

## Why curve-fitting fails (established, not hypothesis)

The Doppler scaling factor `a` is small in this regime (~1e-3 to 5e-4). The
AF's shape (a Dirichlet kernel in the lag `tau`) stretches by a factor
`(1+a)`, i.e. by ~0.05% for `a=5e-4` — far below any practical lag
resolution. The curve-fitting cost surface over candidate `a` is therefore
essentially flat: structurally ill-conditioned, not a bug or a
too-relaxed assumption. This was confirmed by reproducing the empirical AF
and comparing it to the analytical AF (see `verify_infrastructure.py`,
check 4) — they match to <5%, so the failure is in the *inversion*
(candidate-`a` fitting), not in the forward model.

CB-SFS instead works in the cycle-frequency (`alpha`) domain, where the
`k`-th harmonic shifts by `k * a * alpha_1` — an effect that *grows* with
the harmonic index `k`, giving real leverage that the `tau` domain lacks.

## Plan agreed with Ron

Before proposing the closed-loop detector, build a from-scratch simulation
(Ron explicitly prefers this over reusing Zikun's code) to reproduce the
baseline results, so the proposal to Ron is grounded in a working repro
rather than just re-reading the papers:

1. **Step 1 (done)** — simulation infrastructure: signal model, analytical
   AF, CB-SFS. See "Status" below.
2. **Step 2 (done)** — implement the Section-4 curve-fitting estimator on
   top of Step 1 and reproduce Zikun's key numbers: noiseless NMSE ~4.9,
   and the noisy case where CB-SFS strongly outperforms curve-fitting.
3. **Step 3 (done)** — build an early-late discriminator S-curve as a
   proof-of-concept for the loop approach.
4. **Step 4 (done)** — proposal presented; Ron's feedback implemented
   (task file `../tasks/step4_detector_and_loop.md`): SNR working point,
   open-loop characteristic vs the true a for Δ = {0} and {0..15}, loop
   convergence time, closed-loop simulation vs SNR.
5. **Step 5 (done)** — tracking a time-varying Doppler a(t) and the choice
   of loop pole (task file `../tasks/step5_time_varying_doppler.md`), built
   in new modules without changing `signal_model.py`.
6. **Step 6 (paused)** — second-order tracking loop vs first-order
   (task file `../tasks/step6_second_order_loop.md`): Parts A and B done,
   C–E and the robustness check pending.
7. **Step 7 (done)** — other multi-basis waveforms (OTFS) and multipath
   (task file `../tasks/step7_otfs_multipath.md`; advisor's first
   priority). Next priorities from the advisor: complexity reduction and
   the comparison with the literature (`../docs/literature.md`).

## Status: Steps 1–5, 7, 9 (static), 10–15 complete, Step 8 Parts A–D, Step 6 paused after Parts A–B (Step 1 details below)

Package `ocdm_doppler/` (this directory), pure NumPy, no third-party deps
beyond `numpy`. 10/10 sanity checks pass (`python verify_infrastructure.py`;
check 6 is the discriminator).

| module | contents |
|---|---|
| `params.py` | `SystemParams` — one frozen dataclass fully describes an experiment; `preset_noiseless_31jan()` / `preset_noisy_22jan()` mirror the two results documents exactly |
| `signal_model.py` | `OCDMSignal`: transmitter `X(t)`, single-path Doppler receiver `Y(t)` ([OCDM] Eqn. 3), deterministic reproducible block noise |
| `analytical_af.py` | `Pi`, `Theta`, `Gamma`, `c_Y`, `af_magnitude` ([OCDM] Eqns. 8-12) |
| `cbsfs.py` | segmented CAF (27), autocorrelated CAF (28), cost function (29), harmonic-windowed peak location, Doppler estimate (33)-(34) |

Full design rationale, findings, and open questions for Ron: see
`README.md` in this directory — read it, it has details not repeated here
(e.g. why `Delta=0` must be in the CB-SFS lag set, why the `alpha≈0` skirt
must be excluded from peak search, the `N_seg` accuracy sweep, the
harmonic-leverage-vs-decay tradeoff table, and the open question about
whether the AF-magnitude average should take `|.|` inside or outside the
sum).

### Step 2 (new files; Step-1 modules untouched)

| file | contents |
|---|---|
| `af_estimation.py` | results docs' Step 2(a)–(b): time selection, lag grid, empirical AF, window detection. Places the time origin at received symbol K so the ±(N_avg-1)/2 average never runs into negative symbol indices. `WindowedAF.analytical` evaluates at `t_sel` (not `t_abs`) — required for any candidate `a` other than the true one. |
| `curve_fit.py` | results docs' Step 3: `|A0|^2_hat = 4 sigma_hat^2/sigma_D^2`, `tau_p0_hat` from the window edge, MSE fit over `N_a = 2^18` candidates (vectorised in chunks). |
| `../make_figures.py` | every results-doc figure + curve-fit cost surface → `../figures/`, numbers in `figures_log.txt` |
| `../mc_curvefit.py` | Monte-Carlo tables (ours next to the docs') → `../results/mc_curvefit.csv/.md`; incremental, `--resume` |

Outcome: the documents are reproduced — figures match, and the curve-fit
Doppler NMSE is 0.3–4 (docs 0.5–4.9) vs CB-SFS 1e-2–1e-5; noiseless 31-Jan
NMSE 4.24 (docs 4.91) with 107/128 estimates on a grid boundary. The
README's *Step 2 results* section has the table and the three mechanisms
(flat monotone cost → boundary; window-edge `tau_p0` ties the fit to
`a_sr`, making the cost jump there; `|A0|^2_hat` biased by
`4 P_n/sigma_D^2`). The figures also showed that the AF modulus is taken
**outside** the average (README open question 1).

Missing (see README *What is missing, and why*): Monte-Carlo for Setting 5
(`N_is = 64`; runs kept getting killed by the low-memory reaper before a
single ~25-min S5 case finished — resume with `--resume --cases 22jan
--settings 5`), and the docs' 4096-trial bias run (Yogev chose to skip it;
the 128-trial biases are in `results/mc_curvefit.md`). Yogev is writing an
interim summary from the committed state.

### Step 3 (new files only; nothing in Steps 1–2 modified)

| file | contents |
|---|---|
| `discriminator.py` | early-late discriminator on the CB-SFS cost (29): `predicted_alpha`, `early_late` (vectorised over `a_hat`, one `cost_function` call), `s_curve`, `error_from_costs`. **Sign: `e > 0` ⇒ `a_hat` too small; loop update `a_hat += mu e`.** Default `delta = 0.25/N_seg`, the value selected by the study (lowest σ_e/K_d while covering the prior range). |
| `../study_scurve.py` | S-curves (a = 5e-4 N_mc 64, a = 5e-3 N_mc 16 as an offset-only check; noiseless/20/10 dB; δ ∈ {0.25, 0.5, 0.75}/N_seg), metrics, τ-domain contrast, 4 figures `fig_scurve_*.png`, `results/scurve.*`, raw costs `results/scurve_raw/*.npz` (reuse with `--resume`; `--replot` redraws tables and figures from them without any computation). All alphas of one realisation lie on one grid (h = 1/(64 N_seg)), so it is one `cost_function` call per realisation. |
| `../verify_infrastructure.py` | new check 6 (checks 1–5 untouched) |

Outcome (δ = 0.25/N_seg, a = 5e-4): zero crossing at the truth (bias
≤ 2.6e-6, below its standard error), K_d = 174 at every SNR, linear over
a_min..a_max, pull-in ±9.9e-3 (= main-lobe nulls, ±N_sym/N_seg), σ_e/K_d =
2.5e-5 / 2.7e-5 / 4.6e-5 (noiseless / 20 / 10 dB) ≈ CB-SFS RMSE on the same
data — i.e. no steady-state gain over CB-SFS (by design; the loop's case is
tracking + 2 evaluations per update). False-lock points at ±1.41e-2 and
±2.41e-2 (sidelobe peaks ±1.5/N_seg, ±2.5/N_seg): harmless for
|a| < 1e-3, relevant for a_max = 1e-2 (initialise from CB-SFS). τ domain:
the curve-fit cost has a minimum near the truth in 1 of 64 realisations.
Not done by design: a loop simulation over blocks (Step 5).

### Step 4 (new files only; Steps 1–3 untouched)

| file | contents |
|---|---|
| `loop.py` | first-order loop `run_loop` on consecutive blocks of one long signal (`LongSignal`: lazily generated data symbols; per-block CSCG noise from a seeded stream; several SNRs in lockstep); `n95`, `steady_state_var`. Constant a only: a time-varying a raises `NotImplementedError` (needs an integrated Doppler in `signal_model.py`). |
| `../study_snr_definitions.py` | Part A: SNR definitions, simulated SER, working point |
| `../study_characteristic.py` | Part B: open-loop characteristic (â = 0, true a swept), both lag sets on the same blocks; the noisy block = noiseless + √P_n × the same `_BlockNoise` stream OCDMSignal uses (asserted equal) |
| `../study_loop.py` | Part C (`--part C`) and Part D (`--part D`; `--max-real` splits one case into per-realisation part files) |

Outcome:
- Working point: BPSK SER = 10 % at σ_D²/P_n = 4.0 dB (simulated 4.01,
  theory 4.04); Es/N0 = |A0|²/4 · σ_D²/P_n (−4.89 dB).
- K_d0 = 175.5 for both lag sets; constant down to ≈ 0 dB; at −5 dB 0.55
  ({0}) and 0.13 ({0..15}). **Δ = {0} is better at every SNR** (σ_e/K_d
  3.2× lower at the working point, 7× lower closed-loop NMSE) and costs
  20.6 RM/sample vs 300. Recommend Δ = {0}.
- n95 = 298 blocks = 1.79 s at p = 0.99, N_c = 24000. K_d independent of
  N_c, but N_c = 6000 gives a +3.8 % closed-loop bias (too short).
- Closed loop at the working point: RMSE 3.4–5.2e-6, |bias| ≤ 4.2e-6
  (≤ 2 % of a); variance matches (σ_e/K_d)² g/(2 − g) to within 0.84–1.35.
- Unexplained, to investigate: a +1.1e-5 detector offset at a = 0 exactly
  (synchronous sampling); a small, a- and SNR-dependent closed-loop bias.
- The a = 0 offset is reproduced by `../check_detector_offset.py` (~30 s)
  and `../study_characteristic.py --near-zero` (saved data).

Decisions Yogev took during Step 4 (all runs above use them):
- Part B: full spec (79 values of a × 64 blocks × 9 SNRs × 2 lag sets),
  rather than fewer blocks on the wide grid.
- Part D: option A, R = 8 realisations × L = 2000 steady-state blocks
  (NMSE to ±11 %), transient 1633 blocks; D.7 run as a reduced comparison
  (Δ = {0..15}, a ∈ {1e-4, 1e-3}, 20 dB / WP / 0 dB, R = 4, L = 1000).
- The last D.7 case, killed by the memory reaper, was redone in two halves
  (`--max-real 2`) rather than skipped.
- Yogev's `.docx` reports are not committed.

Runtimes (compute): Part A < 1 min; Part B ~20 min (4 processes); Part C
~6 min; Part D ~72 min (8 processes — the loop blocks are CPU-bound and
scale better than Step 3's memory-bound evaluations), against the ~45 min
estimated and approved; ~10 min more lost to the killed D.7 run. Total
~100 min.

### Step 5 (new files only; "add, do not change")

**Rule (Yogev, not negotiable): add, do not change.** New capability goes
into new files that reuse the existing classes. Do not modify `params.py`,
`signal_model.py`, `analytical_af.py`, `cbsfs.py`, `af_estimation.py`,
`curve_fit.py`, `discriminator.py`, or the existing functions of `loop.py`.
Allowed: `__init__.py` exports, docs, and (Step 5) the text of
`loop.run_loop`'s `NotImplementedError`. If something seems to need a change
to an existing module, stop and ask with the reason and the minimal change.
`verify_time_varying.py` check 4 confirms the protected modules are
unchanged (git diff) and that committed raw data recomputes bit-identically.

| file | contents |
|---|---|
| `doppler_profile.py` | `DopplerProfile` (a, closed-form A = ∫a, block_mean); `ConstantDoppler`, `RampDoppler`, `SinusoidalDoppler`, `FlyByDoppler`, `PiecewiseLinearDoppler`, `CallableDoppler`, `as_profile`. A(t) must be closed form (carrier phase 2π·1e9·A): all forms are written without cancellation (≤ 5.6e-17 s error). |
| `signal_tv.py` | `rx_profile`, `rx_nominal_profile`: u = t + A − τ_p0, phase 2π((f_Tx − f_Rx)t + f_Tx A) + Δφ, reusing `sig._decompose`, `sig._chirp_sum`, `sig._noise`; **a `ConstantDoppler` is delegated to `OCDMSignal.rx`** so constant-a results stay bit-identical (the general formula differs from `rx` by the old code's float rounding of (1+a)·f_Tx, and is ~1000× more accurate in phase). |
| `loop_tv.py` | `run_loop_profile`: same signal (`LongSignal`), noise stream and update as `run_loop`; `mu` and `a_hat0` may be arrays (lockstep loops, bit-identical to separate runs); result with `a_bar`, `eps = a_hat − a_bar`. Analytical `H`, `f_3db`, `sigma_ss`, `ramp_lag`, `ramp_rmse`, `optimal_g`, `sine_rmse`. |
| `../verify_time_varying.py` | Part A.4 checks → `../results/verify_time_varying.md` |
| `../study_tracking.py` | `--part B/C/D`; every realisation advanced in checkpointed segments (`results/track_raw/`), `--budget` stops a call cleanly before the 10-min limit, `--resume`, `--seg`, `--replot`, `--quick` |

Outcome (details in README *Step 5 results*):
- Ramp: lag = −β/g (bias-free, from up and down ramps over the same a
  interval); optimal pole simulated = analytical grid choice in all 6
  (r, SNR) cases; WP optimum ≈ 0.9973 / 0.9874 / 0.9425 for r = 0.1 / 1 / 10.
- Sinusoid: gain and phase follow H(z) = g z⁻¹/(1 − p z⁻¹) within ~1 % and 1°.
- Fly-by: RMSE matches the exact linear model within 8 %; the quasi-static
  −β/g fails when 1/g ≈ T_c (p = 0.99, r = 100); no loss of lock.

Decisions Yogev took in Step 5:
- Lockstep μ and checkpointed segments approved; regression check by
  recomputing committed raw data.
- Part B: up AND down ramps for all r (so the a-dependent detector bias
  cancels in the lag); p = 0.998 added for r = 0.1, 1 only; r = 10 uses
  L = 2500 (not 3000) so both directions stay within |a| ≤ 1e-3; optimal
  pole based on the bias-removed RMSE.
- Part C: R = 4, all points kept (no frequency dropped).
- Part D: p = 0.7512 (analytical r = 100 optimum) added; Part B's r = 10
  analytical optimum 0.9425 added (the simulated one, 0.95, already in set).
- The a-dependent detector bias is an open item — **not to be investigated
  in Step 5** (Yogev's instruction).

Runtimes (wall clock, this machine): A ~4 min; B ~120 min (estimated ~56;
contention with 8 processes and low free memory); C ~127 min, of which
~80 min were two stalls (the machine apparently slept / swapped during two
segments) — ~46 min of compute; D ~19 min. Total ~4.5 h wall, ~3.1 h of
compute.

Open items (see the Step 7 note under Step 6's open items: the
SNR-dependent part is DC-line leakage, closed):
- The constant-a detector bias varies with a (+1.3e-6 at a = 5e-4 vs
  −0.56e-6 over [4.35, 5.65]e-4; Part B WP ramp bias −1.1 to −1.6e-6, the
  opposite sign to Step 4's +1.0e-6 at a = 5e-4; fly-by excess of 3e-6 to
  1.2e-5 at a ≈ −9e-5). Probably the same phenomenon as the Step 4 bias floor
  and the a = 0 sampling-phase offset.

Practical notes:
- Throughput: with 8 processes the 10–12 lockstep loops per block ran at
  ~160 ms/block/worker (vs ~50 with 2): 8 processes give only ~25 % more
  than 2–4. Use 4. Time a `--quick` run with the real process count before
  estimating.
- Long background Monte-Carlo runs launched from Claude Code have been
  killed repeatedly by the idle-session low-memory reaper (not by the
  scripts, ~300 MB/process); PyCharm alone used ~4.7 GB of the 15.7 GB.
  Use `--resume`, run in chunks in the foreground (`study_scurve.py
  --max-new`), or run in the user's own terminal.
- `cbsfs.cost_function` throughput is memory-bandwidth-bound: ~9 s per
  realisation for 437 alphas × 24000 samples × 16 lags; 4 processes give
  little more than 2.
- Windows PowerShell 5.1 mangles double quotes inside `git commit -m`
  here-strings; commit with `-F <message file>`.
- **Always run Python with the project venv: `.venv\Scripts\python.exe`**
  (from the repo root). The system Python on PATH (3.13) has no
  matplotlib; the venv has numpy 2.5 and matplotlib 3.11.

### Step 6 (in progress; "add, do not change" as in Step 5)

Allowed edits: `__init__.py` exports, `README.md`, this file. No existing
module (including `loop.py`, `loop_tv.py`, `signal_tv.py`,
`doppler_profile.py`) may change; if something seems to need it, stop and
ask.

| file | contents |
|---|---|
| `loop_filters.py` | `LoopFilter` interface (`update`, `get_state`/`set_state`, `copy`, `gains`); `FirstOrderFilter(mu)`; `SecondOrderFilter(mu1, mu2)`: b̂ += μ2 e, â += b̂ + μ1 e; `make_filter(g1, g2, K_d0, …)` (μ = g/K_d0; g2 = 0 → first order). Design: `gains_from_poles`, `gains_critically_damped` (g1 = 1 − p², g2 = (1 − p)²), `gains_from_zeta_wn` (r = e^{−ζω_n}, θ = ω_n√(1−ζ²)), `design_equal_BL` (bisection on ω_n). Analysis: `H2`, `f_3db` (last −3 dB crossing, allows peaking), `B_L` (exact, discrete Lyapunov), `linear_response`, `step_response`, `impulse`, `n95`, `overshoot`, `ss_error_ramp` (0 for 2nd order), `ss_error_parabola` (−γ/g2), `closed_loop_poles(g1, g2, K_d/K_d0)`. `Design(name, g1, g2)` with `.BL`, `.order`, `.filter()`; `first_order_design(p)`, `equal_BL_design(p1, ζ)` (names "1st p=0.95", "2nd cd ~p1=0.95", "2nd z0.707 ~p1=0.95"). |
| `loop_tv2.py` | `run_loop_filters(params, profile, filters, n_blocks, snrs, …, start_block, states)` → `FilterLoopResult` (`a_hat[m,s,i]`, `b_hat`, `e`, `a_bar`, `eps`, final `states`). Same signal, noise stream ([seed, 0xA015E, block]) and detector call as `run_loop_profile`; filters copied per SNR, all in lockstep. |
| `../verify_second_order.py` | Part A checks → `../results/verify_second_order.md` (all pass, ~7 min) |
| `../study_second_order.py` | `--part B` (C/D/E/R to be added). All unfinished realisations of all cases advance together in rounds of `--seg` blocks (one pool task per realisation), each saved to `results/so_raw/<case>__r<k>.npz`; `--budget` stops between rounds; `--resume`, `--replot`, `--quick` (→ `results/quick/`, git-ignored), `--procs`. |
| `../check_bias_phase.py` | Yogev's check → `../results/bias_phase_check.md`: integer shift a·N_c per block freezes the sampling phase and inflates the detector bias; **use non-integer values** (5.1542e-4, −4.8458e-4, 9.8458e-4, 2.6542e-4, 1.1542e-4). |

Outcome so far (details in README *Step 6 results*):
- Part A: first-order filter == Step 5 loop bit for bit; μ2 = 0 == first
  order; lockstep / segments 0; helpers agree with direct recursion; the
  task file's design table reproduced; noiseless ramp r = 10: second-order
  bias-free lag −1.1e-7 ± 0.7e-7 (vs 0), first order −6.63e-6 (vs −6.51e-6).
- Part B (equal-B_L designs for p1 ∈ {0.9, 0.95, 0.99}, ζ = 1 and 0.707):
  steady-state std and bias identical for both orders (std/pred
  0.94–1.14; bias is a detector property, WP −1.0e-6 at +5.15e-4, −1.9e-6
  at −4.85e-4); transients follow the linear model; lock range identical
  for all designs (captured for |ε0| ≤ 1e-2, false lock at ±1.41e-2 from
  1.1e-2); the second-order loop settles 3–3.5× more slowly, and for
  p1 = 0.99 its overshoot tail needs 984–2427 blocks to stay below 5σ_ss.

Decisions Yogev took in Step 6:
- Part C: second-order loops start at â0 = a(0), b̂0 = β (steady state);
  still discard ≥ 900 blocks; drift check = bias-free lag of the up first
  half vs the down second half (same a sub-interval).
- Acquisition: true a kept in range, â0 = a − Δ, Δ ∈ {3, 6, 8, 9, 9.5,
  10, 11}·1e-3, both signs, first-order loops in the same sweep; lock
  criterion max |ε| < 5σ_ss over the last 500 blocks.
- Part D: â0 = a(0), b̂0 = true slope per block at t = 0.
- Part B run size: **option C** (steady state R = 2 × L = 2000;
  acquisition 2000 blocks, R = 1, steps from 0 R = 2) instead of the spec
  (~140 min measured). Consequence: the p1 = 0.99 second-order loops cannot
  meet the 5σ_ss criterion within 2000 blocks; Yogev chose to add a
  "captured" column (max |ε| < 1e-3 and mean ε within 5σ_ss + 25 % of the
  linear tail) rather than rerun longer.
- `docs/literature.md` (Yogev's literature notes) is in the repo; `*.docx`
  and `results/quick/` are git-ignored.

Pending: Part C (ramps r ∈ {1, 10}), Part D (fly-bys), Part E (sinusoid
for the p1 = 0.99 designs), robustness (K_d = 0.549·K_d0 poles; short
−5 dB runs), then README/CLAUDE.md update. Timed `--quick` estimate before
each part; ask above ~35 min.

Open items:
- The a-dependent detector bias (from Step 5) persists: WP bias −1.0e-6 at
  a = +5.15e-4 and −1.9e-6 at −4.85e-4, identical for both loop orders.
  Not to be investigated unless Yogev asks. **SNR-dependent part closed in
  Step 7** (`results/dc_removal.md`): it is leakage of the DC line of |y|²
  (mean power + noise power) through the rectangular N_seg window into the
  two probes. Removing the block mean of |y|² before the CAF
  (`cbsfs_dc.py`) shifts the OCDM bias by +1.1e-6 / +1.9e-6 at the WP and
  +4.3e-6 / +7.2e-6 at 0 dB (paired, se ≤ 5e-8), after which the bias no
  longer depends on N_seg (2048 vs 1920 consistent with 0 at every SNR).
  The small noiseless a-dependent part (±3e-7) is not explained by this.
- σ_e/K_d (4.59e-5 at the WP) was measured at a = 5e-4; the std ratio at
  a = −4.85e-4 (1.07–1.14) suggests it is slightly larger there.

Practical notes (Step 6):
- Throughput depends strongly on free memory: ~80 ms/block/worker (18
  lockstep loops, 3 processes, ~3 GB free) vs 350–500 ms with < 1.5 GB free
  (PyCharm ~4.4 GB). Check free RAM before a run (Yogev's rule: ≥ 3 GB →
  4 processes, else 3; stop and report if a round exceeds ~400
  ms/block/worker or free memory drops below 1 GB).
- One round stalled for 46 min (machine asleep or swapping); a call that
  outlives 10 min moves to the background but still stops cleanly at the
  budget check.

### Step 7 (done; "add, do not change")

Allowed edits: `__init__.py` exports, `README.md`, this file. The code was
tied to OCDM in three places; each is solved with new code:
- the cycle-frequency period `SystemParams.N_sym` → `wf_params.WaveformParams`
  (`N_sym` returns the waveform's mean-power period `P_samp`), passed **only
  to the detector** (identical integer 20 for OCDM);
- `OCDMSignal._chirp_sum` / `LongSignal` → the waveform layer;
- single-path `rx` → the channel layer, with **OCDM single path delegated
  to the old code** (bit-identical, as Step 5 did for constant Doppler).

| file | contents |
|---|---|
| `wf_params.py` | `WaveformParams(SystemParams)` with field `P_samp`; `detector_params(params, P_samp)` |
| `waveforms.py` | `Waveform` specs → per-realisation signals with `tx(u)` (exact at any time), `P_samp`, `mean_power(u)`, `autocorr(t1, t2)` = E[X(t1)X*(t2)]. `OCDMWaveform` wraps `loop.LongSignal`. `OTFSWaveform(M=16, N=16, N_gi=4, guard="symbol"/"frame")`: X_dd (delay l × Doppler k, BPSK, lazy seeded chunks of 256 frames, stream [seed, 0x07F5, chunk]) → `isfft` (unitary: fft over delay, ifft over Doppler, norm="ortho") → x(t) = (1/√M) Σ_m X_tf[m,n] e^{j2π(m − M/2) r/T_is}; `demod` inverts it (fft of y·(−1)^i, then `sfft`). Guard "symbol": N_gi zeros per slot (P_samp 20); "frame": N·N_gi zeros per frame (P_samp 320). Same per-active-sample power σ_D² as OCDM. |
| `channel.py` | `Path(gain, delay [samples, fractional], profile=None)`, `MultipathChannel(paths)` (gains normalised Σ|c|² = 1), `single_path`, `exponential_pdp(D_max, P=4, decay_db=10, rayleigh, rng)`; Y(t) = Σ_p h_p e^{jφ_p(t)} X(t + A_p(t) − τ_p), h_p = A_p0 c_p e^{−j2πf_Tx τ_p}/2, φ_p = 2π((f_Tx − f_Rx)t + f_Tx A_p(t)) + φ_Tx − φ_Rx; `received`, `rx_block`. |
| `channel_norm.py` | `mean_received_power` (exact, incl. cross terms; diagonal only for per-path Doppler), `power_factor` G = P_ref/P_ch, `normalised_params` (A_p0 × √G). Yogev's rule for Part D: every channel at the single-path received power (fractional delays add partly coherently). |
| `loop_wf.py` | `run_loop_wf(params, waveform, channel, profile, filters, …, ks)` (harmonic per filter), `open_loop_e`; same noise stream and lockstep as `run_loop_filters`, which it reproduces bit for bit for OCDM single path. |
| `loop_wf2.py` | `run_loop_det` / `open_loop_det`: as `loop_wf` with a cost function per filter (`dets`). |
| `cbsfs_dc.py` | `cost_function_dc`: cbsfs cost with the block mean of each lag product (|y|²) subtracted before the segmented CAF; `remove_dc=False` = `cbsfs.cost_function` bit for bit. |
| `../verify_step7.py` | Part A checks → `../results/verify_step7.md` (all pass) |
| `../study_otfs.py` | `--part B/C/D` → `../results/otfs_{B,C,D}.md/.csv`, raw `results/otfs_raw/`; pool tasks save per task / realisation; `--resume`, `--replot`, `--budget`, `--procs`, `--quick` |
| `../check_nseg_leakage.py`, `../check_dc_removal.py` | the leakage checks (paired on the same blocks) |
| `../count_ops_lag0.py` | Yogev's explicit real-multiplication count of one Δ = {0} update (495,244 RM = 20.635 RM/sample, bit-exact vs `early_late`) |

Outcome (details in README *Step 7 results*):
- Verification: OCDM through the new layers bit-identical; OTFS demod exact;
  OTFS WP 4.04 dB = theory = OCDM.
- OTFS-symbol = OCDM in K_d, pull-in and closed loop; lower detector
  self-noise (σ_e/K_d 0.41× noiseless, 0.79× WP).
- OTFS-frame: best k = 2 (predicted from the on/off Fourier coefficients);
  ~10× noisier than OCDM; with N_seg = 2048 a large SNR-growing bias.
- **Detector bias = leakage through the rectangular N_seg window**: N_seg a
  multiple of P_samp (1920) reduces it for OTFS-frame; removing the DC
  line (`cbsfs_dc.py`) removes the SNR-dependent part of the OCDM bias
  (open item since Step 4, closed) and makes the bias independent of N_seg.
- Multipath (power-normalised, μ from the single-path K_d): K_d unchanged
  by delay spread; σ_e/K_d at the WP 0.48–1.72× single path (OCDM),
  1.05–1.55× (OTFS-frame up to D_max = 64); always locked. OCDM fixed gains
  D_max = 2, 4: +3e-6 WP bias (one realisation, to be confirmed).
- Multiscale (Δa = 1e-4): the loop follows the stronger path (2:1); equal
  powers: it wanders.

Decisions Yogev took in Step 7:
- Gains normalised per realisation; then (after check 5) every Part D
  channel scaled to the exact single-path received power (G reported).
- PDP: P = 4, fractional delays uniform over D_max, last path −10 dB;
  μ from the single-path K_d (effective pole reported).
- Multiscale: physical (paths drift apart), short (3 s), which path the
  loop follows; plus a 2:1 power case.
- Part C: μ from the noiseless K_d; k = 5 open loop only (c_5 = 0).
- Part D: OTFS-frame N_seg = 1920, k = 2, DC removed; OCDM N_seg = 2048 with
  DC removal as the main detector, the current one on the same blocks;
  run size option B (fixed × 1 + Rayleigh × 2, 100 + 200 + 600 blocks).

Open items after Step 7:
- OTFS-frame at the WP: 16–22 % non-linearity over the prior range (not
  DC; neighbouring harmonics?) and a residual −3e-5 closed-loop bias.
- OCDM noiseless a-dependent bias (±3e-7) not explained by DC leakage.
- Noiseless, DC-removed, current design (24000/2048): steady ≈ −0.7e-6
  bias around a ≈ 5e-4, absent in the 48000/4096/M=4 design; cause
  unknown (`results/design_validation.md`, part 2).
- (Closed by the follow-ups, `results/step7_followups.md`): the +3e-6 OCDM
  bias in fixed-gain multipath was a single-seed fluctuation (16 batches:
  +0.1e-6 ± 0.5e-6, +0.2e-6 ± 0.7e-6); σ_e/K_d vs delay spread follows the
  k = 1 harmonic strength of the received mean power (≈ strength^−1.5…−1.9
  at the WP); the multiscale behaviour is the capture effect (the loop
  follows the stronger of two unresolved lines).
- **Statistics caveat (audited, `../audit_bias_se.py` →
  `results/bias_se_audit.md`):** the loop output is correlated over
  τ_int ≈ 1/B_L blocks, so the valid std err of a bias is ≈ (σ_e/K_d)/√N.
  Batch means need batches ≥ 10τ; the spread of R = 2 realisation means is
  useless (Step 6 B se were 5× too small in the median, up to 50×). Use
  several seeds, batches ≥ 10τ or the τ_int correction. The DC-leakage
  conclusion (open-loop paired, independent blocks) and the frozen-phase
  conclusion survive the audit; Step 6 B's WP biases drop to ~2σ each.
- Accuracy vs cost (`../study_cost_accuracy.py` → `results/cost_accuracy.md`):
  RM/update = 22 N_c − 16 N_seg + 12 (+1 DC removal); cost ≈ 77–87 M RM/s at
  any (N_c, N_seg), only the duty cycle M reduces it; N_seg is the accuracy
  lever (K_d ∝ N_seg, capture ∝ 1/N_seg). N_c = 48000, N_seg = 4096, M = 4
  matches the current WP accuracy at ~1/4 of the cost — **validated**
  (`../study_design_validation.py` → `results/design_validation.md`): WP
  RMSE 2.71e-6 vs 3.32e-6 (current), no frozen-phase bias > 1e-6 on a fine a
  grid, same ramp lag and RMSE as the current design.
- Report corrections for Sec. 4 (Step 4 Part D + bias-phase table):
  `../report_corrections.py` → `results/report_corrections.md`,
  `figures/fig_loop_bias_vs_snr_corr.png` (original figure kept).
- The machine can sleep during long runs (Step 6, Step 7 validation: ~50 min
  stall). Budget checks run only between pool tasks: keep tasks shorter than
  ~1/3 of the budget.

Practical notes (Step 7):
- **Run with `.venv\Scripts\python.exe`** (see above).
- Multipath block generation dominates the cost (one waveform evaluation
  per path): OCDM 4 paths ~0.1–0.3 s/block, OTFS-frame ~0.29 s/block per
  worker; timings on this machine vary 2–4× between runs.

### Step 8 (Parts A–D done; Part E not done)

Task file `../tasks/step8_acquisition_gearshift.md`. Allowed edits as
before. `gearshift.py`: `Stage(N_seg, pole, order, K_d0)` (second order =
Step 6 equal-B_L critically damped design of the pole), `GearConfig`
(stages, rule `TimeOnly` / `TimeLock`, indicator "rho" / "avg", ρ ≥ 0.3,
κ = 0.5), `run_gearshift` (several configurations in lockstep, own state per
SNR, duty cycle M; one stage == `run_loop_det` bit for bit). K_d0 table:
`results/gearshift_kd0.json`. Scripts: `../verify_gearshift.py` (Part A),
`../study_gearshift.py --part B|C|report` (tasks in waves of --procs,
`--resume`; raw `results/gearshift_raw/`). Results in README *Step 8
results* and `results/gearshift.md`.

Decisions (Yogev): three-stage schedule 512 → 1024 → 2048; reduced runs
(Part B 2 seeds × 1300 blocks, Part C 40 profiles); the two indicators kept
apart throughout; acquisition stages reported as too short to test the
per-stage error.

Follow-ups (Dec 2026): `gearshift2.py` (Stage2 with per-stage duty cycle
M, GearConfig2 with b_init "carry"/"zero"/"slope" and indicator "rho_d" =
lag-tolerant 1', block-driven `run_gearshift2` == `run_gearshift` bit for
bit with M = 1) and `../study_gearshift2.py` → `results/gearshift2.md`.
Part C "time to lock" in `gearshift.md` is the time to *capture*
(|ε| < h/4); the comparable strict definition is in `gearshift2.md`.
Option B run (5 hybrid / first-order configurations at N_c 24000, 3
low-cost gear-shift configurations at 48000, 40 profiles).

Open items after Step 8:
- Indicator 1 (sign-change rate) is blind to lock under a ramp with a
  first-order loop (lag ⇒ e has a non-zero mean); indicator 1' (e minus
  its window mean) fixes that at the WP but not noiseless (e drifts while
  ε settles); indicator 2 works in both.
- (Resolved, `../study_gearshift3.py` → `results/gearshift3.md`): for the
  Socheleau accelerations the final stage must be fast: first order
  p = 0.8 (fixed design, from RMSE² = (β/g)² + σ²g/(2 − g)) or the
  critically damped second order with that B_L (b̂ from the slope; best:
  5.6e-6 noiseless / 1.6e-5 WP, matches the linear model). Indicator 2 is
  the lock indicator from now on (Yogev). Low-cost design (48 ms updates):
  optimum g ≈ 1; its noiseless second-order RMSE is above prediction
  (9.3e-6 vs 5.3e-6, unexplained).
- Part E (fall-back to a wider stage) not done.
- The machine goes into standby during long runs unless disabled (two
  stalls of ~45 min in Steps 7–8).

### Step 9 (Parts A–D done; static Doppler only)

Task file `../tasks/step9_csb_socheleau_static.md`. Allowed edits as
before. `csb_socheleau.py`: Socheleau's CSB estimator (eqs. 89–92) —
`csb_cost`, `csb_grad`, Bluestein `czt`, `csb_grid`, `csb_estimate`
(`CSBConfig`: P, fs, bounds |mu1 − 1| ≤ 10/1500, |mu2| ≤ 1/3000 s⁻¹, steps
d_mu1 = Ts/(3T), d_mu2 = Ts/(2T²), variant "2d" / "1d", max_iter 100, tol
1e-4 grid steps), `received_stream` (= the loop's stream at oversample 1).
Our convention psi(t) = (1 + a)t, mu2 = ȧ/2; for T ≤ 60 ms the mu2 grid is
the single value 0. Scripts: `../verify_csb.py` (Part A),
`../study_csb_static.py --part kd|B` (raw `results/csb_raw/`, `--only
T,L,OS,S1,S2`, `--resume`), `../study_csb_static_report.py` →
`results/csb_static.md`, `../diag_csb_refinement.py`,
`../study_csb_complexity.py`. K_d0 for N_c = L, N_seg up to L/2:
`results/csb_kd0.json`. Results in README *Step 9 results*.

Decisions (Yogev): CSB on the same fs stream as the loop (option 1); CSB-2D
reported at the window centre (main) and start (as published); one-block
refinement (g = 1, N_c = L, N_seg up to L/2) added and labelled as a
one-block refinement from a locked state, not a long-memory loop; S1 100
trials (93 done), S2 (CSB-2D at 1 s) dropped; 5·fs check read at equal noise
density. Memory: an S1 / S2 worker needs ~0.76 GB, an OS worker ~0.43 GB;
the low-memory guard stopped background runs three times in Step 9 (keep it
on; all tasks resume with `--resume`).

Findings: CSB beats the specified loop 1.9× / 8× / 19× at the WP (M = 1 /
4 / 10); CSB-2D centre = CSB-1D; the refinement is within 1.1–1.25× of
CSB-1D and the gap is in our cost function (refinement = argmax C to
0.5 %), not the discriminator; CSB costs 6–20× more real multiplications
per second.

### Open item (found in Step 9, Dec 2026): the OCDM signal exceeds ±fs/2

The continuous-time OCDM model (signal_model.OCDMSignal.tx: chirp k sweeps
from k·fs/N down to (k − N)·fs/N) occupies about ±fs, not ±fs/2, so every
stream sampled at fs = 4 MHz (one sample per chip, the CB-SFS / loop input
of all steps) is aliased, and |r|² even more (Socheleau's CSB requires
fs ≥ 4B). Measured on 2000 symbols, 16× oversampled:

| quantity | value |
|---|---|
| power of x within ±fs/2 / ±fs / ±2fs | 74.7 % / 98.6 % / 99.7 % |
| 99 % band of x | [−1.11, +1.05]·fs → one-sided B ≈ 1.1·fs |
| 99 % band of \|x\|² (DC removed) | ±1.22·fs |
| 4B (Socheleau's condition) | ≈ 4.4·fs |
| fundamental cyclic coefficient of \|x\|² sampled at 1 / 2 / 4 / 16·fs | 0.1845 / 0.1843 / 0.1842 / 0.1842 |

The fundamental line changes by only 0.2 %, but harmonics k = 1 + 20m of the
mean-power pattern fold onto it; with Doppler they land at mu1 − 1 = −19a,
+21a, … (spurious lines, ~5 % of the amplitude). Yogev: do not change the
model now; Step 9 uses the fs stream for CSB (same input as the loop) with a
labelled 5·fs check variant.

Step 9 5·fs check (`results/csb_static.md`): at equal noise density
(filtered to ±1.1·fs, same PSD) the fs stream costs CSB nothing significant
at the WP and up to ~13 % at 12 dB, M = 10 (higher data-pattern floor).
With the in-band noise power set to P_n instead, CSB gains 28–37 % at the
WP, but that is the 3.4 dB lower noise density, not aliasing. **Underlying
issue:** our continuous-time OCDM occupies ~2.2·fs, so the repo SNR
definition (σ_D²/P_n, noise counted in a band of fs) and the signal band do
not match. It affects all results (loop and CSB) equally. Yogev: keep the fs
stream for both methods; to be raised with the advisor, not changed now.

**Status after Step 10 (resolved for OCDM):** `signal_bl.py` gives a
band-limited OCDM (DFnT samples + Nyquist D/A kernel, 99.9 % band
±0.4996·fs). On the same realisations, 33 of 34 key numbers are robust
(`results/bandlimited_validation.md`); the noiseless floors are unchanged,
so the Step 9 data-pattern floor is not an aliasing effect. Only the Step 7
multipath σ_e/K_d at the WP changed (×1.21). The band-limited model is used
from now on; the SNR definition is unchanged (active-sample power σ_D²).

### Step 10 (done): band-limited OCDM model and validation

Task file `../tasks/step10_bandlimited_validation.md`. Allowed edits as
before. `signal_bl.py`: `OCDMBLWaveform(K=128, beta=6, kernel="kaiser" or
"rc", rolloff=0.2, table=256)` / `OCDMBLSignal` — DFnT samples from
`loop.LazySymbols` (same data and seeds as the wide model), interpolated
with a Nyquist kernel (windowed sinc via sin(πf)/(π(f − j)) per output
sample, Kaiser window tabulated; support |x| < K, nearest-sample offsets so
x_bl(nT) = s[n] exactly); `tx`, `mean_power`, `autocorr`, `P_samp`.
`channel.rx_block` does not delegate it (not an `OCDMWaveSignal`), so it
goes through `channel.received`. Cost ~0.36–0.45 s per 24000 samples (per
path). Scripts: `../verify_bl.py` (Part A), `../study_bl_validation.py
--part sens|kd|B` (raw `results/bl_raw/`), `../report_bl_validation.py` →
`results/bandlimited_validation.md`.

Decisions (Yogev): kernel K = 128, β = 6 (sensitivity check vs K = 256:
≤ 4.1 % of the band-limited floors, under the 10 % switch threshold);
per-block limit 800 ms with the band-limited model (2 s for 4-path
multipath); OTFS left wide (open item); the 5–10 % WP shift recorded as an
observation only. Result: 33 of 34 key numbers robust; Step 7 multipath
σ_e/K_d at the WP ×1.21 (changed). The band-limited model is used from now
on (motion scenario, Fig. 6 reproduction). The low-memory guard stopped
one Part B run (resumed; tasks skip finished files).

### Open items (Step 10 Part A, Dec 2026): OTFS bandwidth; wide-model guard rounding

- **OTFS also exceeds ±fs/2** (`results/bl_partA.md`, check 5): 99 % band
  [−0.78, +0.72]·fs, 5 % of the power beyond ±fs/2 (symbol and frame
  guard alike). Yogev: leave it for now; build a band-limited OTFS only if
  OTFS goes into the paper.
- **Wide-model guard-sample rounding quirk** (`signal_model._decompose`,
  not changed): at the first guard sample of a symbol (r = N_is·T exactly)
  floating-point rounding can put r just below T_is, so the instant counts
  as active and x(nT) is the chirp's edge value instead of 0 (~21 % of
  first-guard samples). Only at exact sample instants (a = 0 with integer
  delays); with Doppler the instants are off-grid. The band-limited model
  (`signal_bl.py`) uses the exact discrete definition.

### Step 11 (done): reproduction of Socheleau's Fig. 6

Task file `../tasks/step11_socheleau_fig6.md`. New modules: `qpsk_rrc.py`
(`QPSKRRCWaveform(Ts=0.2e-3, rolloff=0.25, fs=20e3, span=16)`: continuous
RRC-QPSK, lazy seeded symbols, `tx`, `mean_power`, `P_samp` = Ts·fs) and
`channel_image.py` (`Geometry`, `image_paths`, `ImageChannel(geo, v, acc,
R_b, fc, max_db)`: image-method multipath with a moving TX, exact per-path
delays L_p(t)/c; `single_path_received` (r = x(ψ(t))); `ebn0_noise_var`:
σ² = P_rx·Ts·fs/(2·Eb/N0), per-sample SNR = Eb/N0 − 3.01 dB). Script
`../study_socheleau_fig6.py --part A|B|reportB` (raw `results/s11_raw/`).
Sign convention: his ψ = mu1·t + mu2·t² is our `csb_socheleau` ψ; our
a = mu1 − 1 = −v/c. His grid: CSBConfig(P=4, fs=20e3, d1_frac=(1e-3/9)/
(Ts/T), d2_frac=(1e-3/6)/(Ts/T²)) → 121 × 5. Results:
`results/socheleau_fig6.md`. Verdict (Yogev): the single path validates the
implementation (plateau, dummy 3.80e-3, 0 dB value; upper threshold within
~1 dB); the image-method channels are 3–4 dB (R_b 0.3, 0.5) and > 8 dB
(R_b 0.8) later than his Bellhop curve — a channel-model difference,
hypothesis not probed (direct and surface paths of equal amplitude and
opposite sign, ~1 symbol apart, cancelling the cyclic line in |r|²).

### Step 12 (done): one equal-complexity experiment

Task file `../tasks/step12_equal_complexity.md`; `../study_equal_complexity.py`
(+ `../report_equal_complexity.py`) → `results/equal_complexity.md`, raw
`results/eqc_raw/`. At our refinement's budget (16.5 / 19.8 RM/sample) CSB
as published fails (global search with ≤ 2 points: dummy level, 78–98 %
outliers), while CSB-1D tracking (1 ascent step from the previous
estimate, 10 RM/sample) and an early-late loop on CSB's J (δ_J = 0.25·P/L,
K_d = 2(4 − π)·L/P, checked on the S-curve; 14 RM/sample) equal the full
CSB and are ~1.2× better than ours, with a lower noiseless floor: **the
cost advantage is tracking, not the cost function.** Our segmented cost
has the wider capture range (P/N_seg vs P/L). Idea, not run: CB-SFS
acquisition, then early-late on J for tracking (needs a hand-over rule and
a time-varying check). Capture M = 10 with 10 trials per SNR (Yogev).

### Step 13 (done): acoustic rate, motion, parabolic detector

Task file `../tasks/step13_acoustic_motion_parabolic.md`. New:
`presets_acoustic.py` (`preset_acoustic`: f_samp_syn = f_Tx = 20 kHz, Δ =
{0}; use with `OCDMBLWaveform`); scripts `../study_parabolic.py`,
`../study_acoustic_preset.py`, `../study_acoustic_design.py`,
`../study_acoustic_motion.py` (+ report_*.py, `../acoustic_profiles.py`).
Results: `results/parabolic_detector.md`, `acoustic_preset.md`,
`acoustic_motion_design.md`, `acoustic_motion.md`.

Decisions (Yogev): main metric for motion at 0.5–1 s blocks = the
**filtered estimate of block i** (data up to and including block i, like
CSB's per-window estimate); the one-block prediction is also reported (it
lags by one block, 1e-4–9e-4 here). N_c: S1 at 10000 and 20000, S2 at 20000
only; final N_seg = analytic optimum (~0.3 N_c: 3072 / 6144). Per-block
time limit with the band-limited model: 800 ms (2 s for 4-path multipath).
Findings: parabolic detector no better than the DC-removed early-late one
(narrower capture); at 1 s blocks g = 1 is the best loop (memory = lag); the
second order pays on a ramp at 0.5 s; CSB-2D's search region |v| ≤ 10 m/s
is a real limitation for long accelerating runs; early hand-over of the
hybrid is unsafe on fast waves. The closed-loop excess over the linear
prediction at 24000/2048 is a per-run, a-dependent detector bias (~3e-6).

### Step 14 (done): AUV accelerations, second-order and pipelined loops

Task file `../tasks/step14_auv_secondorder_pipeline.md`. New:
`loop_pipeline.py` (`run_pipeline`, `_Probe`, `map_gains`: per-update
gains at the same noise bandwidth in Hz, `rm_per_sample`); scripts
`../study_auv_design.py`, `../study_auv_motion.py`, `../auv_profiles.py`,
`../study_pipeline_checks.py`, `../study_pipeline_motion.py` (+ report_*.py).
Results: `results/auv_design.md`, `auv_secondorder.md`,
`pipeline_checks.md`, `pipeline_motion.md`. Raw `results/pipe_motion_raw/`
is git-ignored (170 MB).

Findings: second order 2–6× better in a ramp's steady state but needs
n95 = 50–101 blocks; in a 2–30 s manoeuvre it gains ≤ 10 %. Pipelined loop
(K updates per window): K = 1 == block loop; at constant Doppler narrow
loops 4.1–4.5× better for K ≥ 5 (the linear and data-pattern error terms
telescope over overlapping windows; the noise × noise term does not); the
one-block refinement with a long N_seg (9 blocks, 32768) is still 2–2.3×
better. Under motion K = 5 gains 1.2–2.1× except on waves at 1 s blocks.
**Time reference:** the pipeline's â refers to the newest sub-block,
(K − 1)/2 updates after the window centre; `run_pipeline`'s recorded `cur`
double-counts the slope — use `pipeline_estimates.py` (Step 15).
Decisions (Yogev): S1-long with p1 = 0.9 / 0.8 (a theory check, not a
physical scenario); raw data of large runs not pushed.

### Step 15 (done): equal complexity, LS-phase detector, Letter figures

Task file `../tasks/step15_letter_equal_complexity.md`. New modules:
`pipeline_estimates.py` (correct time reference of the pipeline's
estimates: `ref_time`, `estimate_at`, `centre_estimate`,
`current_estimate`), `phase_detector.py` (phase of the lag sum e_φ =
P/(2πN) arg A, free from our two probes; analytic σ of e_φ; RM counts),
`phase_ff.py` (feedforward phase slope on non-overlapping segments:
Eynard & Laot's mean of differences and the least-squares slope, analytic
σ), `lsphase_loop.py` (LS-phase detector for the loop, K_d = 1, N_s =
N_seg/4; hybrid with early-late fallback when the phase residual > 0.5
rad), `dropout_freeze.py` (`EnergyGate`: window energy < 0.9 × running
level → hold the loop). Scripts `../study_pipeline_estimates.py`,
`../study_phase_detector.py`, `../study_phase_ff.py`,
`../study_lsphase_loop.py`, `../study_eqc_motion.py`,
`../study_freeze_s4.py`, `../study_letter_data.py`,
`../export_letter_data.py`, `../make_letter_figures.py` (+ report_*.py).
Results: `results/pipeline_estimates.md`, `phase_detector.md`,
`lsphase_loop.md`, `equal_complexity_motion_design.md`,
`equal_complexity_motion.md` (incl. the freeze section),
`letter_batch_design.md`, `letter_figures.md`; figures in
`results/figures/letter/`. Raw: `results/eqc_raw/{S3,S4,W}_*` and
`results/freeze_raw/` git-ignored; Step 12's files in `eqc_raw/` stay
tracked.

Findings: e_φ (A2) is 1.2–1.3× noisier than early-late, with half the
pull-in; the LS phase slope over N_seg/4 segments is 0.83–0.87× early-late
at the WP (8 RM/sample) but breaks ~2 dB earlier; the hybrid keeps the gain
and early-late's robustness (23 RM/sample). In motion (S3, waves, S4,
N_c 20000/10000): CSB-2D rate-limited to our budgets is 4–14× worse;
unlimited CSB-2D (267–355 RM/sample) is matched by the LS-phase loop at
the WP; at −2 dB the CSB family (CSB-2D, early-late on J) is ~1.3× better;
early-late on J diverges with near-deadbeat second-order gains and loses
lock on fast waves. Freeze rule: no false alarm in 16 700 normal windows
per SNR; with it all our loops re-lock after 1–4 s dropouts (up to
7–10/100 lost without), early-late on J does not (its pull-in ±7.5e-4 <
the truth's change 1.3e-3): the pull-in claim.
Decisions (Yogev): Eynard & Laot's own form dropped from Part B (the LS
slope dominates it); early-late stays the loop detector, the LS phase in
the LS-phase loop and the hybrid; the S4 metrics are "out at the first
clean block", "never re-locked" and re-lock time (a tracker is not
frozen unless the freeze rule is on); figures 2–3 use per-window
estimators (g = 1) and omit rate-limited CSB (equal to CSB at constant
Doppler). Fixes during the runs: Step 13's `j_e` divides by zero on an
all-zero window (handled in `study_eqc_motion.j_err`); the J loop's start
slope used a wrong unit at N_c 10000 (start-up only).

### Open item (Step 11, Dec 2026): acoustic multipath can cancel the cyclic line

Realistic acoustic multipath (delay spreads of tens of ms; surface-
reflected paths of opposite sign) can cancel the cyclic line in |r|² for
BOTH methods (CSB and our CB-SFS loop use the same feature). In Step 11 the
image-method channels (delay spread 32.5 ms for R_b 0.5) moved CSB's
threshold 3–8 dB later than single path. Our Step 7 multipath (exponential
PDP, D_max = 8 samples = 2 µs at 4 MHz) did not test this regime. To be
studied when the channel for the time-varying comparison is chosen.

### Open item (Step 11, Dec 2026): f_samp_syn = 4 MHz vs acoustic rates

Our OCDM parameter set uses f_samp_syn = 4 MHz (inherited from the CB-SFS
radio setup); acoustic systems such as Socheleau's run at tens of kHz
(his: complex baseband 20 kHz, symbol rate 5 kHz, fc = 20 kHz).
Static-Doppler results are in samples and do not depend on this.
**Time-varying results do:** a block of N_c samples lasts N_c/fs, so the
Doppler change per block (what the loop has to follow) scales with 1/fs.
With the same N_c at an acoustic receiver rate of 20 kHz every block lasts
200× longer (N_c = 24000: 6 ms → 1.2 s). Results that depend on time in
seconds (no runs; Δa per block = change of a over one block, |acc| in
m/s², a = acc/c per second):

| result | block / update as run (4 MHz) | Δa per block as run | same N_c at 20 kHz | Δa per block at 20 kHz |
|---|---|---|---|---|
| Step 5 B ramp (`results/tracking_ramp.md`) | N_c 24000 = 6 ms | 3.25e-9 / 3.25e-8 / 3.25e-7 (r = 0.1 / 1 / 10; 5.4e-7 … 5.4e-5 per s, acc 8e-4 … 0.08 m/s²) | 1.2 s | 6.5e-7 / 6.5e-6 / 6.5e-5 |
| Step 5 C sinusoid (`tracking_sine.md`), a = 5e-4 sin(2πft), f = 0.027–8.4 Hz | 6 ms | peak 2π f·5e-4·T_blk: 5.0e-7 (0.027 Hz) … 1.6e-4 (8.4 Hz) | 1.2 s | 1.0e-4 (0.027 Hz); f ≥ 0.42 Hz has less than 2 blocks per period (meaningless) |
| Step 5 D fly-by (`tracking_flyby.md`), T_c = 9.22 / 0.922 s | 6 ms | peak 3.25e-7 / 3.25e-6 | 1.2 s | 6.5e-5 / 6.5e-4 |
| Step 6 B constant a, acquisition (`so_constant.md`) | 6 ms | 0 (only acquisition times are quoted in s) | 1.2 s | 0; the times in s ×200 |
| Step 8 C Socheleau motion (`gearshift.md`, `gearshift2.md`), v0 ±10 m/s, \|acc\| ≤ 1 | N_c 24000 = 6 ms; low cost N_c 48000 = 12 ms, M = 4 → 48 ms updates | ≤ 4.0e-6 per block (24000); 8.0e-6 per block, 3.2e-5 per update (low cost) | 1.2 s; 2.4 s, 9.6 s updates | ≤ 8.0e-4; 1.6e-3 per block, 6.4e-3 per update |
| Final-stage bandwidth study (`gearshift3.md`; p = 0.8, oracle p*, second order) | 6 ms; low cost 48 ms updates | ≤ 4.0e-6 per block (p* = 0.88 / 0.82 / 0.72 for \|acc\| 0.25 / 0.5 / 1); 3.2e-5 per update | 1.2 s; 9.6 s | ≤ 8.0e-4; 6.4e-3 |
| Step 10 B4 (Step 8 design (c), 10 profiles, `bandlimited_validation.md`) | 6 ms | ≤ 4.0e-6 | 1.2 s | ≤ 8.0e-4 |

For scale: σ_e/K_d at the WP (N_c 24000, N_seg 2048) is 4.6e-5 and the
capture half-width P/N_seg = 9.8e-3. At 20 kHz with the same N_c the
per-block change in the motion scenario (8e-4) is ~17× the detector noise,
so the Step 8 designs (and p = 0.8) would not carry over: at an acoustic
rate the blocks must be much shorter in samples, and the gear-shift and
final-stage designs redone. A 3 s run of 500 blocks would be 2.5 blocks.

**Proposed acoustic preset (not run, not implemented; a new preset, the
defaults unchanged):**
- carrier f_Tx = f_Rx = 20 kHz (his fc);
- OCDM chip rate 5 kHz (= his symbol rate 1/Ts), N_is = 16, N_gi = 4, so
  one OCDM block = 20 chips = 4 ms;
- band-limited OCDM (`signal_bl.py`) with the raised-cosine kernel,
  roll-off 0.25: occupied band ±3.125 kHz, the same as his RRC-QPSK;
- receiver complex baseband at 20 kHz (4 samples per chip, his fs; cyclic
  period P = 80 samples). This needs the receiver sample rate decoupled
  from the chip rate (today T_samp_ns = T_samp_syn in `params.py`): a new
  parameter or wrapper, i.e. a change to an existing module (ask first).
  Runnable without it: 1 sample per chip (5 kHz, P = 20) with the
  Kaiser-sinc kernel (band ±2.5 kHz; the roll-off 0.25 kernel would alias
  at 1 sample per chip);
- block length, N_seg and the gear-shift schedule to be designed for that
  rate (e.g. blocks of 0.1–0.25 s, 2000–5000 samples at 20 kHz); his CSB
  window 1 s = 20000 samples = 250 OCDM blocks;
- report Eb/N0 next to the repo's σ_D²/P_n.

### Open item (Step 9 Part B, Dec 2026): the loop is 5–12 % above its prediction

The specified loop (N_c = 24000, N_seg = 2048, first order, g = 2/(1 + M),
started at a_true) measures 5–12 % above (σ_e/K_d)·√(g/(2 − g)), with
σ_e/K_d measured on the same stream (e.g. WP, M = 10: 1.51e-5 ± 0.045e-5 vs
1.35e-5; beyond the SE at M = 10; `results/csb_static.md`). Yogev's first
guess: with g = 2/(1 + M) the operating point is off by the previous error,
so the S-curve curvature and the noiseless data-dependent floor add to the
linear prediction. Not investigated yet.

`study_cbsfs_accuracy.py` is the sweep script that produced the numeric
tables in the README (record length `M`, segment length `N_seg`, harmonic
index `k`). Not part of the package; run standalone from the parent
directory.

## IMPORTANT: all SNR labels are transmit-referred (checked Dec 2026)

Every SNR in the repo (the WP = 4 dB, all tables and figures, Steps 4–10)
is σ_D²/P_n: the **transmit** data power over the noise power per sample.
No runner normalises the received power: every signal path (OCDMSignal.rx
/ LongSignal.rx_nominal, signal_tv.rx_nominal_profile, channel.rx_block,
channel.received incl. multipath after normalised_params, the
band-limited model, csb_socheleau.received_stream) delivers
|A_p0|²/4·σ_D² = 0.324·σ_D² on the active part (22-Jan preset, A_p0 =
1.08 + 0.36j), while the noise is σ_D²/10^(SNR/10). **The received SNR is
4.89 dB lower than the label** (5.86 dB averaged over symbol + guard); the
WP is −0.89 dB received. Measured: `results/analytic_sigma.md` section 1
(same offsets as `results/snr_definitions.md`). Step 11 (Socheleau's setup)
is separate: P_rx = 1, Eb/N0. When comparing with the literature, convert.

`analytic_sigma.py` (Yogev's closed form for σ_e/K_d of the DC-removed
detector, Δ = {0}, δ = 0.25/N_seg; `predict(N_c, N_seg, snr_label)`,
`predict_rx`, `closed_form`, `window_constants`): reproduces his reference
code (≤ 2.3e-4, rounded constants); the closed form needs the prefactor
(P/(K·N))². Against all measured values (`results/analytic_sigma.md`,
`../study_analytic_sigma.py`): ratio measured/predicted ≈ 0.95–1.05 at the
WP for N_seg ≤ 2048, ≈ 1.13–1.19 noiseless, up to 1.30 for large N_seg at
high SNR; below 0 dB and for multipath it does not apply.

## Design decisions to preserve (do not silently change)

- **No resampling anywhere.** [OCDM] Eqn. (3) is a closed form for `Y(t)`,
  so it's evaluated directly at whatever instants a caller asks for.
- **Two separate sampling grids.** AF estimation uses the fine `T_s` grid
  (`OCDMSignal.rx_at_grid`); CB-SFS uses the receiver's nominal rate
  (`OCDMSignal.rx_nominal`, which does *not* quantize onto the `T_s` grid —
  doing so introduces a spurious rate error of the same order as the
  Doppler itself). Do not merge these.
- **`cbsfs.cost_function` takes an arbitrary array of cycle frequencies**,
  not necessarily a uniform grid. This is intentional: the planned
  early-late discriminator (Step 3) will call it with exactly two `alpha`
  values straddling a predicted harmonic. Nothing in `cbsfs.py` should need
  to change for that.
- Everything in `ocdm_doppler/` is meant to be a stable base for Steps 2-6
  — Yogev's explicit instruction was to implement Step 1 so that later
  steps build *on top of* it without modifying it. New estimators
  (curve-fitting, the loop) should live in new files that import from this
  package, not edit it, unless a genuine bug is found.

## Working style notes

- Yogev prefers classical/model-based methods; avoid steering the project
  toward deep learning unless he asks.
- He works in both MATLAB and Python; this codebase is Python, but he may
  ask for MATLAB translations of specific pieces for visualization or
  cross-checking.
- He tends to ask for the *reasoning* behind a result (why something fails,
  what a design choice buys you), not just the result — keep explanations
  grounded in the math from [OCDM]/[CBSFS], not hand-wavy.
- Language: conversation with him elsewhere has been in Hebrew; code,
  comments and this file are in English to match the existing codebase.

## Working rules for Claude (set by Yogev, apply in every session)

- **Ask before acting.** Before running any command, changing any code or
  file in the repo, or committing/pushing, describe the action and get
  Yogev's approval. Reading and searching are fine without asking. A task
  file or a fully specified request counts as approval for the work it
  describes (including its commit/push step), not for anything beyond it.
- **Ask before long runs.** Estimate the runtime first (time a `--quick`
  run) and ask before any run longer than ~20 min, with options (fewer
  trials, fewer points) and their precision cost.
- **Never restart a job that Claude Code's low-memory safeguard stopped**
  without asking. Report what was stopped and what is saved.
- **Long runs:** foreground only (a call is capped at 10 min; past that it
  moves to the background, where the reaper can kill it). Every study
  script saves incrementally and has `--quick`, `--resume`, `--max-new`
  (and `--max-real` in `study_loop.py`) so a run can be split into
  < 10-min calls; `--replot` redoes tables and figures from saved data.
- **Report honestly:** say when a run took longer than estimated, when a
  result is unexpected (and investigate it), and do not tune parameters to
  make a figure look good.
- Do not commit Yogev's own documents (e.g. `.docx` reports) unless asked.
- The repo is private (`yogevdrori/OCDM-Doppler`); keep it private.
