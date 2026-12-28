# Step 15 Part C: figures for the Letter

All figures in `results/figures/letter/` as PDF (vector) and PNG (300 dpi
preview), IEEE single column 3.5 × 2.6 in (figure 1: two panels, 3.5 × 4.6
in), smallest text 7 pt. Each figure's
data is in a CSV next to it; `make_letter_figures.py` redraws every figure
from the CSVs only; `export_letter_data.py` writes the CSVs from the raw
data (`study_letter_data.py` → `results/letter_raw/` for figures 1–3; Part B
`results/eqc_raw/` for figure 4; `study_freeze_s4.py` →
`results/freeze_raw/` for figure 5). Checked at printed size: no overlaps,
no clipped labels.

Setting of every figure: 20 kHz acoustic preset (f_s = f_c = 20 kHz),
band-limited OCDM (P = 20 samples), single path, window / block N_c = L =
20000 samples (1 s), N_seg = 6144 (our early-late), N_s = 1536 (our LS
phase, N_seg/4). SNR labels are transmit-referred (σ_D²/P_n); the received
SNR is 4.89 dB lower (WP 4 dB = −0.89 dB received).

One colour, marker and line style per method in every figure:

| method | colour | marker | line |
|---|---|---|---|
| ours, early-late (EL) loop | blue | ● | solid |
| ours, LS-phase loop | orange | ■ | solid |
| ours, hybrid LS/EL loop | green | ◆ | solid |
| ours, pipelined EL loop, K = 5 | purple | ▼ | dash-dot |
| CSB-2D (Socheleau), every window | red | ▲ | dashed |
| CSB-2D at our block budget (one window in U = 16, hold) | brown | × | dashed |
| CSB-2D at our pipeline budget (U = 6, hold; figure 4 only) | brown | + | dotted |
| early-late on Socheleau's cost J | grey | ✚ | dotted |
| analytic σ, early-late / LS phase | black | — | solid / dashed |

## Figure 1 — `fig1_scurves`

**Noiseless S-curves of the three detectors, in absolute ε = a − â:
(a) over ±8e-3, (b) zoomed to ±2e-3.** Early-late on our segmented cost
(N_seg = 6144) and the least-squares phase slope over N_s = 1536 segments
are our detectors; early-late on J (L = 20000) is our loop framework on
Socheleau's cost. Each normalised to unit slope at ε = 0 (e/K_d); mean over
4 seeds × 3 blocks, ε step 1e-4; dotted: e = ε. Dashed verticals: (a) ±P/L
(the main lobe of J), ±P/N_seg (ours), ±P/(2N_s) (the LS-phase unambiguous
range); (b) ±P/(2L) and ±P/L. The zoom shows J's main lobe: linear only up
to ~±0.5·P/L = ±5e-4, its extrema at ±0.75·P/L, and false zero crossings
(with the wrong slope sign beyond them) from ~±P/L on, where our two
detectors are still on their linear part. The pull-in of our early-late is
±1.1·P/N_seg = ±3.6e-3, L/N_seg = 3.3× that of J (±0.75·P/L = ±7.5e-4); the
LS phase is linear up to its wrap at ±P/(2N_s) = ±6.5e-3, 9× J's range.

## Figure 2 — `fig2_error_vs_snr`

**Steady-state RMSE of â vs received SNR at constant Doppler** (left
axis), and the normalised error RMSE/|a| at |v| = 1 m/s, |a| = 6.7e-4
(right axis); the WP (−0.89 dB received, 4 dB transmit-referred label) is
marked. All loops run at **g = 1 (one estimate per window)**, started at
â = a, a ~ U[−1e-3, 1e-3] per seed, 20 seeds × 25 scored windows. **The
pipeline (K = 5) lies below the single-window theory because it is not a
one-window estimate:** it updates 5 times per window on overlapping
windows (at the same noise bandwidth in Hz as g = 1), and the overlapping
windows average out most of the detector noise (Step 14). Black: analytic
σ_e/K_d of a single window for early-late (`analytic_sigma`) and for the LS
phase (`phase_ff.sigma`), each drawn only above its own threshold (dark
grey: early-late has > 1 % outliers, |error| > P/(4N_seg), at ≤ −8.9 dB
received; light grey: the LS phase at ≤ −6.9 dB received). CSB-2D
rate-limited to our budget is not drawn:
at constant Doppler an older estimate is as good as a new one, so it equals
unlimited CSB-2D. At the WP: EL 4.4e-5, LS phase and hybrid 3.5e-5, CSB-2D
3.5e-5, EL on J 3.5e-5, pipeline 2.7e-5 (SE 3–4 %); the measured
early-late and LS phase lie 1.16–1.2× above their analytic curves (the
known data-pattern excess). Below 0 dB the LS phase breaks down (unwrapping
slips) and the hybrid follows early-late; the CSB family degrades most
slowly (no noise × noise term in its coherent window).

## Figure 3 — `fig3a_error_vs_doppler`, `fig3b_normalised_error_vs_doppler`

**Steady-state RMSE (a) and normalised error RMSE/|a| (b) vs the Doppler
value |v| = 0.1–10 m/s at the WP**, constant Doppler, random sign, loops at
**g = 1 (one estimate per window)**, 10 seeds × 25 windows per point;
horizontal black lines: single-window analytic σ of early-late and of the
LS phase. The y-range of (a) is 2–6e-5 so that the gaps between the methods
are visible. **The pipeline (K = 5) lies below the single-window theory
because it uses 5 overlapping windows per window length, i.e. it is not a
one-window estimate** (Step 14). The
absolute RMSE is flat in a (report Sec. 4.5): every estimator measures the
offset of a line near its prediction, whose accuracy does not depend on
where the line is; hence the normalised error falls as 1/|a| (b), from ~0.5
at 0.1 m/s to ~5e-3 at 10 m/s. CSB-2D rate-limited is not drawn (equal to
unlimited CSB-2D at constant Doppler). The LS phase covers 10 m/s from the
previous estimate (its range ±P/(2N_s) is 9.8 m/s from the nominal scale).

## Figure 4 — `fig4a_error_vs_complexity_wp`, `fig4b_error_vs_complexity_m2db`

**RMSE vs cost in real multiplications per sample, AUV manoeuvre (S3) at
(a) the WP and (b) −2 dB label**, N_c = L = 20000, 60 profiles (|vdot| =
0.1, 0.25, 0.5 m/s², 20 each, Δv ~ U[1, 3] m/s, 60 s), pooled; best filter
per family (all second order here); error bars: bootstrap SE over profiles.
Our loops cost 9.8 (LS phase, acquisition blocks at the EL cost included)
to 40 (pipeline) RM/sample; CSB-2D 267 RM/sample. **At equal complexity**,
CSB-2D can run one window in every U = 16 (block budget) or 6 (pipeline
budget) and must hold its estimate in between: 4.3e-4 / 2.0e-4 at the WP,
12× / 7.6× our loops at the same cost (3.7e-5 / 2.6e-5). At the WP our
LS-phase loop matches unlimited CSB-2D (3.35e-5 vs 3.44e-5) at 1/27 of its
cost; at −2 dB the CSB family (unlimited CSB-2D 9.6e-5, EL on J 9.2e-5) is
1.3× better than our EL loop and hybrid, and our pipeline (1.0e-4) is
within 5 % of it.

## Figure 5 — `fig5_s4_relock`

**Fraction of profiles that never re-lock after a signal dropout of D =
1, 2, 4 s during the acceleration phase** (S4: AUV manoeuvre at 0.5 m/s²,
WP, N_c = 20000; never = no 5 s stretch with |error| < P/(2N_seg) =
1.6e-3 before the end of the 60 s run). Our second-order EL and hybrid
loops (the designs of figure 4) and EL on J (g = 1), each without (open
markers, dashed) and with (filled, solid) a blind freeze rule: a window
whose energy falls below 0.9 of its running level is ignored (â held, b̂
extrapolated) — 0 false alarms in 16 700 normal windows, all 400 dropout
windows detected. Brown: CSB-2D at our block budget (hold), from Part B
(50 profiles; it has no state to freeze). 100 profiles per D for the loops;
error bars: SE √(f(1 − f)/n). During a 4 s dropout the truth moves up to
1.3e-3: inside our pull-in (±3.6e-3), outside J's (±7.5e-4). With the
freeze rule our loops re-lock in every profile (EL 6/100 → 0/100, hybrid
1/100 → 0/100 at D = 4 s); EL on J does not improve (5/100 free, 8/100
frozen), because its failures come from its narrow main lobe, not from
the noise walk during the dropout.

## Notes

- Figures 2–3 use per-window estimators (g = 1) so that every method,
  CSB-2D and the analytic curves describe the same quantity; the loops'
  noise reduction with memory is shown in figure 4 (designed filters) and in
  `results/pipeline_checks.md`.
- In figures 2–3 the rate-limited CSB-2D is omitted because it equals
  unlimited CSB-2D at constant Doppler (stated in the captions).
- Figure 4 reports the best filter per family from Part B (S3 pooled,
  N_c = 20000); the full tables are in `results/equal_complexity_motion.md`.
