# Step 12: one equal-complexity experiment (constant Doppler)

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md`,
`tasks/step9_csb_socheleau_static.md`, `results/csb_static.md` and
`results/csb_complexity.md` first. Start with `git pull` (latest: 061b358).

## Why this step

The advisor asked for **one experiment at equal complexity** "to get an
impression". So far we compared at different costs: our one-block
refinement is ~1.2× less accurate than CSB at ~20 real multiplications (RM)
per sample, against 130–400 RM/sample for CSB.

Part of our cost advantage may come from **tracking** (starting from the
previous estimate) rather than from the cost function. The same could be
done with Socheleau's cost function. This experiment separates the two.

## Setup (as Step 9, so the numbers are comparable)

- OCDM, single path, wide model (as Step 9; Step 10 showed it is robust),
  DC-removed CB-SFS detector, constant `a_true` drawn uniformly in
  |a| ≤ 6.67e-3, the WP. Report SNR both as the repo label (4 dB) and as
  received SNR (−0.89 dB), per the new CLAUDE.md note.
- Windows: M = 1 (L = 24000) and M = 10 (L = 240000). Same protocol as
  the Step 9 refinement: block 0 starts from `a_true`, block 1 starts from
  the block-0 estimate, RMSE on block 1. Same trials and noise for all
  methods. 300 trials per M.
- **Budget B** for each M = the cost of our one-block refinement at the
  best N_seg of Step 9 (about 20 RM/sample; take the exact value from
  `results/csb_complexity.md`). Count RM with the Step 9 Part C
  conventions (recursive phasors, radix-2 FFT = 2·Lf·log2 Lf).

## Methods

1. **Ours:** the one-block refinement (best N_seg per M), re-measured on
   these trials.
2. **CSB, global search within B (as published, cut to the budget):**
   the search region is Socheleau's (|a| ≤ 6.67e-3). Spend B on a grid of
   directly evaluated points plus BB iterations; choose the split that
   minimises RMSE, and report it. CSB-1D is enough here (static Doppler);
   say if CSB-2D changes anything. Expect outliers: report the outlier
   rate.
3. **CSB, tracking (our extension, label it so):** no grid. Start from the
   previous estimate and run I iterations of BB/gradient ascent on J,
   for I = 1, 2 and the largest I that fits B; also I to convergence as a
   reference (cost reported, not within B). CSB-1D.
4. **Early-late loop on CSB's cost (our framework with Socheleau's cost,
   label it so):** the same discriminator as ours, e = (J₊ − J₋)/(J₊ + J₋),
   with J evaluated at `mu1 = 1 + a_hat ± delta_J` over the whole window
   (CSB-1D cost, eq. (89)). Take delta_J as a quarter of the main-lobe
   width of J (the analogue of 0.25/N_seg), compute K_d for it
   (analytically from the |sinc|² main lobe, and check it on a noiseless
   S-curve), and update `a_hat += e/K_d` once per block (g = 1, as the
   refinement). Cost: 2 evaluations of J per block.

For each method and M: RMSE (with SE), bias, outlier rate, cost in
RM/sample (formula and the value).

## Capture range

For methods 1, 3 and 4: starting from `a_hat0 = a_true + Δ`, for a range of
offsets Δ (noiseless and at the WP), the largest |Δ| for which the method
converges within a few blocks. Express it also in units of the main-lobe
width. For method 1 give it for the N_seg used and for N_seg = 512 (the
acquisition stage of Step 8), to show what the gear-shift schedule buys.

## Report

`results/equal_complexity.md`: setup, one table (method × M: RMSE, outlier
rate, RM/sample), the capture-range table, and a plain reading:
- at equal cost, which method is most accurate;
- how much of our cost advantage comes from tracking, and how much from
  the cost function;
- what the capture range of each tracking variant implies for
  acquisition.

Rules as usual: new files only (allowed edits: `__init__`, README,
CLAUDE.md; stop and ask before changing an existing module), `--quick`
timing first, ask if the total exceeds ~35 min, memory rule, honest SEs.
Commit and stop after the report.
