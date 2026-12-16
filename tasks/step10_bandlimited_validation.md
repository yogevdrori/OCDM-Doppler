# Step 10: band-limited OCDM model, and validation of the key results

Task file for Claude Code. Read `ocdm_doppler/CLAUDE.md`, `README.md` and the
Step 7–9 task files first. Start with `git pull` (latest: 9ce7cad).

## Why this step

In Step 9 you measured that our continuous-time OCDM signal occupies about
±1.1·fs (99 % band), not ±fs/2. The cause is in `signal_model.py`: the
transmitter evaluates the continuous chirps of [OCDM] Sec. 2,
`exp(−jπ N/T² (r − kT/N)²)`, at any time, and each chirp sweeps a band of
width fs (from k·fs/N to (k − N)·fs/N). The receiver samples at fs, so the
received samples are aliased.

A real transmitter would produce the discrete DFnT samples and pass them
through a band-limited D/A (interpolation) filter. At a = 0 the two models
give the same samples (the aliasing is exactly the discrete chirp
wrap-around); they differ only with Doppler (and with non-integer path
delays), because the out-of-band parts of the wide model scale and fold
differently.

Every result so far (Steps 4–9) uses the wide model. The comparisons are
fair (all methods see the same input), but the absolute numbers may differ
for a real, band-limited OCDM signal. This step adds a band-limited model,
re-measures a small set of key numbers on both models with the same
realisations, and decides whether earlier results need re-running.

From now on (motion scenario, Fig. 6 reproduction), the plan is to use the
band-limited model, whatever this step finds.

## Principles (unchanged)

1. **Generic.** The new signal class plugs into the existing waveform
   interface, so the existing runners, channels and Doppler profiles work
   with it unchanged.
2. **Add, do not change.** New files only. Allowed edits:
   `ocdm_doppler/__init__.py` (exports), `README.md`,
   `ocdm_doppler/CLAUDE.md`. If something cannot be done without changing
   an existing module, **stop and ask me first**.
3. **Runtime.** Before each long run, time a `--quick` version and give an
   estimate; if the total exceeds ~35 min, ask first. Memory rule: at least
   3 GB free → 4 processes, otherwise 3; stop if a worker exceeds
   ~400 ms/block or free memory drops below 1 GB. Always run with
   `.venv\Scripts\python.exe`. Before long runs, remind me to close Chrome
   (three runs in Step 9 were stopped by the low-memory guard).
4. **Report honestly**, with valid standard errors (as in Step 9).

## Part A: the band-limited OCDM signal

New module, e.g. `ocdm_doppler/signal_bl.py`, with a class that has the same
interface as `waveforms.OCDMWaveSignal` (`tx(u)`, `mean_power(u)`,
`autocorr(t1, t2)` if feasible, `P_samp`), so that `channel.received`,
`signal_tv`-style Doppler profiles and the loop/CSB runners can use it.

- **Discrete samples:** the DFnT (IDFnT) of each symbol's data, N_is
  samples, followed by the N_gi zero guard samples, exactly the samples the
  current model gives at a = 0 (use the same data generator and seeds, so
  realisations match the wide model).
- **Interpolation:** `x_bl(t) = Σ_n s[n]·h(t − n·T_samp)`, with `h` a
  Nyquist kernel (h(n·T_samp) = δ[n]) whose spectrum stays within
  ±fs/2: a windowed sinc (e.g. Kaiser) with a narrow transition band. Make
  the kernel half-length and the window parameter arguments; choose
  defaults so that the 99.9 % band is within ±0.5·fs and the
  interpolation error is negligible against the noiseless floors seen in
  Step 9. State the defaults and the reasoning.
  Optional variant (only if cheap): a raised-cosine kernel with roll-off
  0.2, as a "practical D/A" case; label it as such.
- **Doppler, delays, carrier:** exactly as in the current model, i.e.
  `x_bl` evaluated at the warped time `u(t)` (constant `a`, Doppler
  profiles, multipath delays), with the same carrier/phase terms.
- Note: the zero guard is no longer exactly zero (kernel tails). That is
  realistic; mention it.

Checks (report the numbers):

1. **Same samples at a = 0:** `x_bl(n·T_samp)` equals the current model's
   samples to numerical precision (same seed).
2. **Spectrum:** 99 % and 99.9 % bands of `x_bl`, measured as you did in
   Step 9 (16× finer grid), next to the wide model's ±1.1·fs.
3. **Power:** mean sample power equals `sigma_D2` (same SNR definition as
   before, no change needed). Report it.
4. **Interface:** `channel.received` and a time-varying profile run with
   the new class; a one-block loop update and a CSB estimate run end to
   end.
5. **OTFS:** measure the 99 % band of the existing OTFS signal too (no new
   model unless it also exceeds ±fs/2; if it does, tell me).

**Stop after Part A** and show me the checks.

## Part B: key numbers on both models

Same trials, same data and noise realisations, wide model vs band-limited
model. Keep it small; these are spot checks, not full studies.

1. **Detector, noiseless:** K_d0 and the S-curve for N_seg = 2048 and one
   large N_seg (e.g. 32768 at L = 240000).
2. **σ_e/K_d at the WP** (N_c = 24000, N_seg = 2048), and its noiseless
   floor.
3. **Step 9 comparison** at the WP and 12 dB, M = 1 and M = 10: CSB-1D,
   CSB-2D (centre), the specified loop and the one-block refinement (best
   N_seg per M). About 200 trials per point.
4. **Step 8 final design** in the Socheleau motion scenario (the
   recommended design: 512 → 1024 acquisition, second-order final stage
   with the B_L of p = 0.8), RMSE at the WP and noiseless, reduced number
   of runs.
5. **Step 7 multipath:** one OCDM case (exponential PDP, D_max = 8),
   σ_e/K_d at the WP.

Decision rule, per number: if the band-limited value is within
max(10 %, 2 SE) of the wide-model value, mark it "robust"; otherwise mark
it "changed" and give the ratio.

## Part C: report

`results/bandlimited_validation.md`: the model, the checks, a table of
all key numbers (wide, band-limited, ratio, robust/changed), and a short
conclusion: which earlier results stand as they are, and which (if any)
should be re-run with the band-limited model. Do not re-run anything
beyond Part B without asking me.

Update `README.md` and `ocdm_doppler/CLAUDE.md` (the aliasing open item:
its resolution or status). Commit after each part.
