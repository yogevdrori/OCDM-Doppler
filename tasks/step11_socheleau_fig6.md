# Step 11: reproduce Socheleau's Fig. 6 (validation of our CSB implementation)

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md` and the
Step 9–10 task files first. Start with `git pull` (latest: 77e7afe).

## Why this step

Step 9 compared our loop with our implementation of Socheleau's CSB
estimator. Part A of Step 9 checked the implementation against the
equations, but we have not reproduced a published result. Before the
time-varying Doppler comparison, reproduce Fig. 6 of

> F.-X. Socheleau, "Cyclostationarity of communication signals in underwater
> acoustic channels," IEEE J. Ocean. Eng., vol. 50, no. 2, pp. 425–447,
> Apr. 2025, Sec. IV-B-1 and Fig. 6.

using **his signal and his parameters** (not OCDM). The goal is to show
that our `csb_socheleau` code, fed with his setup, behaves like his curve.

## His setup (from the paper, p. 430)

- Signal: RRC-filtered QPSK, symbol period `Ts = 0.2 ms`, roll-off 0.25,
  carrier `fc = 20 kHz`, complex baseband sampling rate **20 kHz**
  (so `fs ≥ 4B` holds: B = 3.125 kHz one-sided).
- Observation: `T_obs = 1 s` (20000 baseband samples).
- Geometry: constant sound speed 1500 m/s, water depth 50 m, TX depth 10 m,
  RX depth 35 m, initial range 2 km. The TX moves horizontally with radial
  velocity and acceleration drawn uniformly from [−10, 10] m/s ×
  [−1, 1] m/s², a new draw per trial.
- Channel: Bellhop, 100 impulse responses per second along the trajectory,
  linearly interpolated in time.
- Noise: AWGN at a given `Eb/N0` (Eb = signal energy per information bit,
  N0 = noise PSD). 300 Monte-Carlo trials per Eb/N0.
- Estimator: coarse grid with steps 1/9·10⁻³ in `mu1` and 1/6·10⁻³ in
  `mu2` (1/6 m/s and 1/2 m/s²), then Barzilai–Borwein (about 20 iterations
  on average).
- Metric: eq. (24),
  `RMSE = sqrt( E{∫_0^Tobs (psi_hat − psi)² dt} / E{∫_0^Tobs psi² dt} )`,
  with the true `psi(t) = mu1·t + mu2·t²`, `mu1 = 1 − v/c`,
  `mu2 = −a/(2c)` (his convention: `v = 1500(1 − mu1)`, `a = −3000·mu2`,
  Fig. 4 caption). Check the sign convention against our Step 9 code and
  state it.

## What his Fig. 6 shows (read off the figure, approximate)

| Eb/N0 [dB] | −12 | −10 | −5 | −2.5 | 0 | +2.5 to +12 |
|---|---|---|---|---|---|---|
| CSB RMSE | ≈ 5.5e-3 | ≈ 5.3e-3 | ≈ 4e-3 | ≈ 2e-3 | ≈ 5e-4 | floor ≈ 7–8e-5 |
| Dummy `psi_hat = t` | ≈ 3.8e-3 (flat) | | | | | |

He attributes the floor to "the very rich multipath environment and the
residual Doppler scaling differences between taps". So the floor depends on
his Bellhop channel, which we cannot reproduce exactly; the threshold region
(the drop between about −5 and +2.5 dB) and the dummy level depend mainly on
the signal, `T_obs` and the SNR, and should be reproducible.

## Part A: signal, channel, SNR

New files only (e.g. `ocdm_doppler/qpsk_rrc.py`, `ocdm_doppler/channel_image.py`,
`study_socheleau_fig6.py`). Allowed edits as usual (`__init__`, README,
CLAUDE.md); stop and ask before changing an existing module.

1. **QPSK RRC signal** evaluated in continuous time (sum of symbols × RRC
   pulse, truncated long enough), so it can be evaluated at warped and
   delayed times, as the band-limited OCDM model does.
2. **Channel, two variants:**
   - **Single path:** only the radial motion, `r(t) = x(psi(t))` with the
     polynomial `psi`. The floor should be much lower than his.
   - **Image-method multipath** (our substitute for Bellhop): with a
     constant sound speed and flat surface and bottom, Bellhop's eigenrays
     are the image-method rays. Paths with up to K bounces, path length
     `L_p(t) = sqrt(R(t)² + z_p²)` with `R(t) = R0 + v·t + a·t²/2` and the
     image depths `z_p`; delay `L_p(t)/c` (so each path has its own Doppler,
     as in his channel); amplitude `(−1)^(surface bounces) ·
     R_b^(bottom bounces) / L_p`. Keep paths within 30 dB of the
     strongest. The bottom reflection coefficient is not given in the
     paper: use `R_b` = 0.5 as the default and also 0.3 and 0.8 as a
     sensitivity check. Normalise the channel to unit received power.
     Evaluate the path delays exactly at each sample (no need for 100 IRs/s
     interpolation).
3. **Eb/N0:** QPSK carries 2 bits per symbol, so `Eb = Es/2` with
   `Es = P_rx·Ts`. With complex noise of PSD N0 at fs = 20 kHz the
   per-sample noise variance is `N0·fs`. Derive the per-sample SNR from
   Eb/N0, state the formula, and verify it numerically on a noiseless
   signal.

Checks before Part B (report them):
- noiseless single path, a few (v, a) draws: CSB recovers `mu1`, `mu2`;
- the image-method channel: list the paths (delay, amplitude, per-path
  Doppler at t = 0) for one (v, a), and plot the impulse response over
  time, like his Fig. 5;
- the grid sizes and the average BB iteration count (his: about 20).

**Stop after Part A** and show me the checks.

## Part B: the curve

- Eb/N0 from −12 to +12 dB in 2.5 dB steps (or close), 300 trials per
  point, for: single path; image method with `R_b` = 0.5; and `R_b` = 0.3
  and 0.8 at a few points only.
- CSB-2D as published (start-of-window `psi`), plus the dummy estimator.
- One figure in the style of his Fig. 6 (log y-axis), with his approximate
  values from the table above overlaid as markers, clearly labelled
  "read from Fig. 6 (approximate)".
- Outlier rate per point.

Runtime should be small (20000 samples per trial); give a `--quick` timing
first as usual.

## Part C: report

`results/socheleau_fig6.md`: setup, differences from his (Bellhop vs image
method, unknown bottom, SNR definition details), the curve against his,
and a plain verdict: does the threshold region match (within about 1–2 dB),
is the dummy level right, and is the multipath floor of the same order as
his? If the threshold region does not match, stop and report before
anything else.

## Also record (no runs)

Our OCDM parameter set uses `f_samp_syn = 4 MHz` (inherited from the
CB-SFS radio setup), while acoustic systems such as Socheleau's run at tens
of kHz. Static-Doppler results are in samples and do not depend on this,
but **time-varying results do**: in Step 8 Part C and the final-stage
bandwidth study, a block of 24000 samples lasted 6 ms, whereas at an
acoustic rate it would last about a second, so the Doppler change per block
would be hundreds of times larger. Add this to CLAUDE.md as an open item,
and propose (do not run) an acoustic parameter preset for OCDM that matches
Socheleau's bandwidth and sampling rate, as a new preset rather than a
change to the defaults.
