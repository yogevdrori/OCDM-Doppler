# Step 15: design of the last batch (freeze rule + Part C figures)

## 1. Freeze-on-dropout rule

Module `ocdm_doppler/dropout_freeze.py` (`EnergyGate`), runner
`study_freeze_s4.py` (raw `results/freeze_raw/`).

- **Statistic (blind):** the window energy E = mean |y|² (|y|² is already
  computed by every detector: one addition per sample, no extra
  multiplications), relative to its running level L, an exponential average
  (α = 0.1) of E over the windows not flagged. During a dropout only the
  noise is left, so E/L falls to about 1/(1 + SNR_rx): 0.55 at the WP, 0.83
  at −2 dB label, 0 noiseless.
- **Threshold:** flag the window when E/L < **0.9**. Measured in the
  `--quick` run (3 profiles × 60 windows): on normal windows E/L has a std
  of 0.0004 (noiseless), 0.0068 (WP) and 0.009 (−2 dB), minimum 0.978 at
  −2 dB, i.e. the threshold is ≥ 8 σ below 1; windows fully inside a
  dropout give 0–0.02 (noiseless), 0.60–0.61 (WP) and 0.857–0.869 (−2 dB),
  ≥ 3.5 σ below the threshold at −2 dB. No false alarm on normal windows in
  the quick run; the full run reports the false-alarm rate on all normal
  windows (~17 000 per SNR). Windows only partly in the dropout (ratio
  0.9–0.96 at −2 dB) are not flagged.
- **Freeze:** while a window is flagged the loop ignores its error: first
  order keeps â, second order keeps b̂ and goes on extrapolating (â += b̂);
  EL on J (g = 1) holds its estimate.
- **Run:** S4 at N_c = 20000, D ∈ {1, 2, 4} s, **100 profiles per D** (the
  first 50 are Part B's), noiseless / WP / −2 dB. Loops taken over at lock
  from the shared EL gear-shift acquisition, each twice on the same data
  (free / frozen): EL, hybrid LS/EL and LS-phase loops, first and second
  order; EL on J (g = 1; its second order diverges at N_c 20000, Part B).
  Check in the quick run: the free loops reproduce Part B's estimates
  (max difference ≤ 4e-16).
- **Report:** never-re-locked fraction (with SE √(f(1 − f)/n), and the
  count), re-lock time, RMSE after the dropout, with / without the rule;
  new section in `results/equal_complexity_motion.md`.

## 2. Part C figures

Runner `study_letter_data.py` (raw `results/letter_raw/`), figures by
`make_letter_figures.py` from CSVs in `results/figures/letter/` (PDF +
PNG, IEEE single column 3.5 × 2.6 in, text ≥ 7 pt).

| method (figures 2–5) | colour | marker / line |
|---|---|---|
| ours, EL loop | C0 blue | o, solid |
| ours, LS-phase loop | C1 orange | s, solid |
| ours, hybrid LS/EL | C2 green | D, solid |
| ours, pipeline K = 5 | C4 purple | v, dash-dot |
| CSB-2D unlimited | C3 red | ^, dashed |
| CSB-2D rate-limited (hold, block budget) | C5 brown | x, dashed |
| EL on J | C7 grey | P, dotted |

1. **S-curves** (noiseless, absolute ε from −8e-3 to 8e-3): early-late
   (N_seg 6144), LS-phase detector (N_s 1536, unambiguous ±P/(2N_s) =
   ±6.5e-3), early-late on J (L = 20000); marks at ±P/N_seg, ±P/(2N_s),
   ±P/L. 4 seeds × 3 blocks.
2. **Error vs SNR** (constant Doppler, steady state, per-window estimators
   g = 1, from â = a, N_c 20000): RMSE and RMSE/|a| at a stated |a| (|v| =
   1 m/s) vs SNR label −10…20 dB + noiseless (received SNR on the top axis),
   all seven methods (the rate-limited hold at constant Doppler differs
   from CSB only by its age, so it equals CSB in steady state: drawn and
   said so); analytic curves for early-late (`analytic_sigma`) and the LS
   phase (`phase_ff.sigma`) only above the threshold region; the threshold
   region (outliers > 1 % for EL) shaded; WP marked. 20 seeds × 30 blocks
   (first 5 discarded).
3. **Error vs Doppler value** (WP): RMSE and RMSE/|a| vs |v| = 0.1…10 m/s
   (log x), same methods, analytic lines; caption: absolute RMSE flat in a,
   so the normalised error falls as 1/|a|. 10 seeds × 30 blocks per |v|.
4. **Error vs complexity** (Part B data, S3 pooled, N_c 20000): RMSE vs
   RM/sample (log x), panel (a) WP, panel (b) −2 dB, every method and
   budget of Part B.
5. (optional) **S4 never-re-locked fraction vs D** for our hybrid, our EL
   loop, EL on J and rate-limited CSB, with the freeze rule if item 1 shows
   it helps; error bars = SE of the fraction.

Captions in `results/letter_figures.md`.

## Timing (`--quick`, measured during your video call: CPU ~30 % busy)

| part | work | 2 workers (measured) | 4 workers (estimated) |
|---|---|---|---|
| freeze S4 | 300 profiles × 60 blocks = 18 000 blocks | 0.84 s/block → **~126 min** | ~1.1 s/block (3 workers measured 0.97) → **~83 min** |
| fig 1 S-curves | 12 blocks × 161 ε | < 1 min | < 1 min |
| fig 2 SNR sweep | 600 blocks × 12 SNR | ~1.5 s/block → ~8 min | ~5 min |
| fig 3 Doppler sweep | 2100 blocks | ~0.75 s/block → ~13 min | ~8 min |
| figures + reports | from saved data | ~10 min | ~10 min |
| **total** | | **~2.6 h** | **~1.7 h** |

Generation time per block was 0.59 s (2 workers) and 0.67 s (3 workers)
during the call, against the 0.8 s limit (Part B, with the machine free:
0.36 s at 4 workers). With 4 workers while the call is running the
generation guard may stop the batch; it resumes from saved files. Raw data:
freeze ~30 MB (git-ignored), letter data < 5 MB.
