# Step 11: reproduction of Socheleau's Fig. 6 (validation of our CSB code)

Task file `tasks/step11_socheleau_fig6.md`. Checks: `results/socheleau_fig6_partA.md`;
full curves: `results/socheleau_fig6_partB.md`; figure `figures/fig_s11_fig6.png`.
Code: `ocdm_doppler/qpsk_rrc.py`, `ocdm_doppler/channel_image.py`,
`study_socheleau_fig6.py`; the estimator is our Step 9 `ocdm_doppler/csb_socheleau.py`,
unchanged.

> F.-X. Socheleau, "Cyclostationarity of communication signals in underwater
> acoustic channels," IEEE J. Ocean. Eng., vol. 50, no. 2, pp. 425–447,
> Apr. 2025, Sec. IV-B-1, Fig. 6.

## Verdict

**The single-path curve validates our implementation.** On his signal and
parameters, our CSB-2D reproduces his low-SNR plateau (5.3–5.7e-3 vs his
5.3–5.5e-3), his dummy level (3.80e-3 vs ≈ 3.8e-3) and his value at 0 dB
(4.8e-4 ± 2.3e-4 vs ≈ 5e-4). The upper part of the threshold region is
about 0.6–1 dB later than his (our curve reaches his −2.5 dB and −5 dB
values at about −1.9 dB and −4 dB), which is within the precision of
reading his figure and of Eb/N0 definition details (how Eb and N0 are
counted). The single-path floor (7e-6 at 10 dB) is about 10× below his,
as expected without multipath.

**The image-method channels are later than his curve** (threshold ≈ 3–4 dB
later for R_b = 0.3 and 0.5, > 8 dB later for R_b = 0.8) and do not bracket
it, although their floors (1.5–1.9e-5) are below his (7–8e-5). We record
this as a **channel-model difference** (image method vs Bellhop), not an
estimator problem: the estimator is the same as on the single path.
Hypothesis (not probed): with TX at 10 m and RX at 35 m, the direct and
surface-reflected paths have equal amplitude and opposite sign and arrive
0.23 ms (≈ 1 symbol) apart, so in |r|² they interfere across the band and
can cancel much of the cyclic line at 1/Ts; Bellhop's boundary losses and
denser eigenray set would weaken that.

## Setup (his, p. 430)

| item | value |
|---|---|
| signal | RRC-filtered QPSK, Ts = 0.2 ms, roll-off 0.25 (continuous time, truncated to ±16 symbols, unit power) |
| carrier, sampling | fc = 20 kHz; complex baseband fs = 20 kHz (4 samples per symbol); B = 3.125 kHz one-sided, fs = 6.4·B ≥ 4B |
| observation | T_obs = 1 s (20000 samples) |
| motion | v ~ U[−10, 10] m/s, acc ~ U[−1, 1] m/s² per trial, c = 1500 m/s; same draws for all channels and Eb/N0 points |
| estimator | CSB-2D as published (ψ at the window start), his grid: d_mu1 = 1/9·10⁻³ (121 points over \|mu1 − 1\| ≤ 6.67e-3), d_mu2 = 1/6·10⁻³ (5 values over \|mu2\| ≤ 3.33e-4); Barzilai–Borwein, max 100 iterations |
| metric | eq. (24): √(Σ∫(ψ̂ − ψ)² / Σ∫ψ²) over the trials, ψ = mu1·t + mu2·t², mu1 = 1 − v/c, mu2 = −acc/(2c); dummy ψ̂ = t |
| trials | 300 per point; SE by bootstrap over trials |

**Sign convention.** His ψ(t) = mu1·t + mu2·t² (v = 1500(1 − mu1),
a = −3000·mu2) is exactly the ψ of our `csb_socheleau` cost (phase
(mu1·k + mu2·k²/fs)/P, t = k/fs): our (mu1, mu2) are his, and our Doppler
a = mu1 − 1 = −v/c. Confirmed on noiseless signals (Part A).

**Eb/N0.** QPSK, Eb = Es/2 = P_rx·Ts/2; complex noise of PSD N0 at fs has
per-sample variance N0·fs; so σ² = P_rx·Ts·fs/(2·Eb/N0) and the per-sample
SNR is Eb/N0 − 3.01 dB (Ts·fs = 4). P_rx = 1 (channels normalised).
Measured on the generated signals: 0.000 dB error (Part A).

## Differences from his setup

- **Channel:** Bellhop (100 impulse responses per second, linearly
  interpolated) vs our image method: constant sound speed, flat
  pressure-release surface (coefficient −1) and flat bottom with an
  assumed reflection coefficient R_b (not given in the paper; 0.5 default,
  0.3 and 0.8 as sensitivity), 1/L spreading, paths within 30 dB of the
  strongest (10 / 18 / 58 paths for R_b 0.3 / 0.5 / 0.8; delay spread
  32.5 ms for R_b 0.5), path delays L_p(t)/c evaluated exactly at every
  sample (each path has its own Doppler), channel normalised to unit
  power. No absorption, no bottom loss vs angle, no surface roughness.
- **Single path:** r(t) = x(ψ(t)) with the polynomial ψ, our addition (not
  in his paper) to separate the estimator from the channel.
- **Eb/N0 details:** his exact convention (e.g. Eb from the transmitted or
  received energy, N0 one- or two-sided) is not stated; ours is above.
- **Reading his figure:** his values are read from the plot (approximate);
  his CSB points at −12, −10, −5, −2.5, 0 dB and the floor 7–8e-5 from
  +2.5 dB.
- **BB iterations:** ours 9–13 on average (max 60, none at the cap), his
  "about 20" (stopping rule not stated).

## The curve

![our Fig. 6](../figures/fig_s11_fig6.png)

eq. (24), 300 trials per point (± bootstrap SE); outliers = \|mu1_hat − mu1\|
> Ts/T_obs = 2e-4:

| Eb/N0 [dB] | his (read) | single path | outliers | image R_b 0.5 | outliers | image R_b 0.3 | image R_b 0.8 |
|---|---|---|---|---|---|---|---|
| −12.5 | 5.5e-3 (−12) | 5.34e-3 ± 0.18e-3 | 0.95 | 5.24e-3 | 0.96 | | |
| −10 | 5.3e-3 | 5.70e-3 ± 0.18e-3 | 0.98 | 5.57e-3 | 0.98 | | |
| −7.5 | | 5.58e-3 | 0.96 | 5.60e-3 | 0.97 | | |
| −5 | 4e-3 | 4.68e-3 ± 0.20e-3 | 0.82 | 5.35e-3 | 0.96 | | |
| −2.5 | 2e-3 | 3.08e-3 ± 0.20e-3 | 0.52 | 5.59e-3 | 0.91 | 4.93e-3 | 5.27e-3 |
| 0 | 5e-4 | 4.83e-4 ± 2.3e-4 | 0.023 | 4.91e-3 | 0.80 | 4.30e-3 | 5.05e-3 |
| +2.5 | 7–8e-5 | 2.12e-5 ± 0.08e-5 | 0 | 3.33e-3 | 0.47 | 3.23e-3 | 5.37e-3 |
| +5 | 7–8e-5 | 1.50e-5 | 0 | 1.49e-3 | 0.11 | 9.25e-4 | 4.37e-3 |
| +7.5 | 7–8e-5 | 1.02e-5 | 0 | 3.01e-5 | 0.017 | | |
| +10 | 7–8e-5 | 7.20e-6 | 0 | 1.88e-5 | 0.003 | 1.88e-5 | 3.13e-3 |
| +12.5 | 7–8e-5 | 6.66e-6 | 0 | 1.50e-5 | 0 | | |
| dummy ψ̂ = t | ≈ 3.8e-3 | 3.80e-3 | | 3.80e-3 | | | |

In the threshold region the error is dominated by outliers (grid points
outside the main lobe): without them the single-path RMSE at −2.5 dB is
5.8e-5. The plateau above the dummy level at low Eb/N0 is the
outlier-dominated regime (estimates spread over the whole search region),
as in his figure.

## Answers to the task questions

- **Threshold region:** matches his within about 1 dB for the single path
  (equal at 0 dB, 0.6–1 dB later at −2.5 and −5 dB). The image-method
  channels are 3–4 dB (R_b 0.3, 0.5) and > 8 dB (R_b 0.8) later: a channel
  difference (see the verdict).
- **Dummy level:** right (3.80e-3 vs ≈ 3.8e-3).
- **Multipath floor:** same order of magnitude but lower than his
  (1.5–1.9e-5 for R_b 0.3–0.5 vs 7–8e-5); the single-path floor is 7e-6.
  His floor comes from his richer Bellhop channel ("very rich multipath
  environment and residual Doppler scaling differences between taps").

## Open (recorded in `ocdm_doppler/CLAUDE.md`)

Realistic acoustic multipath (delay spreads of tens of ms, surface-reflected
paths of opposite sign) can cancel the cyclic line in |r|² for both CSB and
our CB-SFS loop; the Step 7 multipath (D_max = 8 samples) did not test this.
To be studied when the channel for the time-varying comparison is chosen.
