# Step 15 Part B: design of the equal-complexity motion runs

Runner `study_eqc_motion.py` (raw `results/eqc_raw/`), report
`report_eqc_motion.py` → `results/equal_complexity_motion.md`. Pre-checks:
`results/phase_detector.md` (sections 1–5), `results/lsphase_loop.md`.

## Setting

20 kHz acoustic preset, band-limited OCDM, single path. Main block / window
length **N_c = L = 20000 (1 s)**, N_seg = 6144 (final stage), N_s = 1536 for
the LS phase (section 5's best, N_seg/4: 13 segments, unambiguous ±6.5e-3 =
±9.8 m/s). Optional second length N_c = 10000 (0.5 s; N_seg 3072, N_s 768,
±19.5 m/s). SNR labels: noiseless, **4 dB (WP, −0.89 dB received)** and
**−2 dB (−6.89 dB received)**.

## Methods and cost (RM/sample; Step 9 / `count_ops_lag0` conventions)

| method | how | RM/sample |
|---|---|---|
| ours, EL block loop (1st designed p, 1st g = 1, 2nd order) | gear-shift acquisition from â = 0 (Part A / Step 13 poles) | 17.09 = (22·N_c − 16·N_seg + 13)/N_c |
| ours, EL pipelined loop K = 5 (1st, 2nd) | taken over at lock, same bandwidth in Hz (Step 14), scored with `pipeline_estimates` | 46.0 (exact DC removal) |
| ours, LS-phase loop (same three filters) | EL gear-shift acquisition, LS-phase detector (K_d = 1) from lock on | 8.0 after lock (17.1 during the ~11 acquisition blocks; run average ≈ 9.6) |
| ours, hybrid LS/EL loop (same filters) | LS unless the phase residual > 0.5 rad, then EL on the same window | 23.1 (both every window, \|y\|² shared) |
| LS-phase feedforward "as published style" | from the nominal scale every window, N_s = N_seg/4, no memory | 8.0 |
| CSB-2D unlimited (reference) | every window, region widened to the profile | `rm_csb2d` (≈ 170–260 with the measured iterations) |
| CSB-2D rate-limited, hold / extrapolate | every U-th window of the unlimited run; between runs hold the last estimate, or extrapolate with its own μ2 (a(t) = μ1 − 1 + 2μ2·t: CSB's own acceleration estimate, cleaner than differences) | ≤ budget: U = ⌈cost_CSB / budget⌉, ≈ 10–15 at ours-block (17.1), 4–6 at ours-pipeline (46); final U from the measured iterations |
| EL on J (1st g = 1, 2nd order) | Step 12/13 j_e with μ2 from b̂ (2D J), started from the CSB-2D estimate of the first window | 22 = 2 + 2·10 (2D J), + the first CSB-2D window amortised over the run (≈ 3–4) |

Eynard & Laot's own estimator is dropped: section 5 shows the LS slope
dominates it (1.06–1.35× vs 0.83–0.87× early-late at the WP).

## Scenarios and run sizes (20 kHz, single path, 60 s runs)

| scenario | profiles | blocks (N_c 20000) |
|---|---|---|
| S3 AUV manoeuvre (Part A profiles and seeds; \|vdot\| 0.1/0.25/0.5) | 3 × 20 | 3600 |
| Waves (Step 13: V_w ∈ {0.5, 1} m/s × T_w ∈ {4, 8} s, v0 ~ U[−5, 5]) | 4 × 20 | 4800 |
| S4 pull-in probe (S3 at 0.5 m/s², dropout D ∈ {1, 2, 4} s starting uniformly inside the acceleration phase; noise only during the dropout) | 3 × 50 | 9000 |

S4 truth change during the dropout: up to vdot·D/c = 3.3e-4 / 6.7e-4 /
1.3e-3, against P/(2L) = 5e-4 (J's linear range), P/(2N_seg) = 1.6e-3 (our
EL), P/(2N_s) = 6.5e-3 (LS phase). Every tracker keeps its state through
the dropout (a loop sees only noise: its detector output is noise around 0,
the LS phase a random slope, CSB returns its grid maximum on noise). Metrics
there: loss of lock (|error| > P/(2N_seg) and > P/(2L), the same absolute
thresholds for every method), time to re-lock after the dropout (first
block after which the error stays below the threshold for 5 blocks), RMSE
after the dropout.

## Timing (`--quick`, 4 processes, 4.3 GB free)

1.0–1.2 s per block per worker (generation 0.5–0.6 s, under the 0.8 s
limit; CSB-2D is the largest single cost). Estimated wall time with 4
processes:

| part | blocks | estimate |
|---|---|---|
| N_c 20000: S3 | 3600 | ~17 min |
| N_c 20000: waves | 4800 | ~23 min |
| N_c 20000: S4 | 9000 | ~43 min |
| **N_c 20000 total** | 17400 | **~85 min** |
| N_c 10000 (optional, same scenarios, 2× blocks at ~0.55 s) | 34800 | ~80 min |

Both exceed the ~35 min limit: proposed as one overnight batch (resumable,
one file per profile, the usual memory and generation guards; ~2.8 h with
N_c 10000, ~1.4 h without).
