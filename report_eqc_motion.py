"""
Step 15 Part B report -> results/equal_complexity_motion.md from
results/eqc_raw/ (study_eqc_motion.py). "Why" texts in WHY.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ocdm_doppler.loop_pipeline import rm_per_sample as rm_pipe
from ocdm_doppler.lsphase_loop import rm_per_sample as rm_ls
from ocdm_doppler.pipeline_estimates import centre_estimate, current_estimate
from report_acoustic_motion import boot_rms, rm_csb2d
from study_acoustic_preset import nseg_for
from study_eqc_motion import SNRS, DROPS, scenario
from auv_profiles import VDOTS
from acoustic_profiles import WAVES

RES = Path(__file__).parent / "results"
FS, P = 20e3, 20
SNL = {0: "noiseless", 1: "WP", 2: "−2 dB"}
FILT = {"_1": "1st designed p", "_1g": "1st g = 1", "_2": "2nd order"}
WHY = {
    "S3_20000": """### S3 (N_c 20000): observations

**1. At equal complexity CSB-2D is 8–12× worse than our loops.** WP,
pooled: CSB-2D at our block budget (U = 16: one 1 s window every 16 s)
4.35e-4 (hold) against 3.66e-5 for our second-order EL loop; at the
pipeline budget (U = 6) 1.98e-4 against 2.61e-5 for our pipeline; with 12
/ 3 loss-of-lock excursions (P/2N_seg) where our loops have none. *Why:*
the rate-limited CSB estimate is up to U − 1 windows old; in a manoeuvre
the speed changes by vdot·(U − 1)·T in that time — up to the whole
Δv = 1–3 m/s of the manoeuvre (Δa up to 2e-3) — far more than any
estimator's noise. Extrapolating does not help: from the last two runs the slope is
the difference of two noisy estimates U windows apart, which also misses
the start and end of the acceleration phase (4.93e-4); with CSB's own μ2
it is worse still (2.27e-3), because μ2 from a single 1 s window is very
noisy (its error is multiplied by 2·(U − 1)·T).

**2. Unlimited CSB-2D (267 RM/sample) is matched by our loops at a
fraction of its cost.** WP: CSB 3.44e-5; our EL loop 3.66–4.06e-5 (17.1),
LS-phase loop 3.35–3.50e-5 (9.8), pipeline 2.61–2.84e-5 (40). *Why:* at
1 s windows all of them are essentially per-window estimators of similar
noise (Steps 13–14); the LS-phase detector removes 12–16 % of our noise
(Part A), and the pipeline's overlapping windows remove more (Step 14).

**3. Early-late on J (26 RM/sample with its start) equals unlimited CSB
(3.45e-5, g = 1), but its second-order loop diverges here.** The 2nd-order
J loop with these nearly deadbeat gains (p1 = 0–0.2) reaches 4.2e-3 with
loss of lock. *Why:* tracking from the previous estimate is what makes
CSB's cost cheap (Step 12); but J's main lobe is N_seg/L = 0.31× ours
(linear range P/(2L) = 5e-4), and a second-order loop with gains near 1
feeds its noise into b̂, which walks the estimate off that narrow lobe.
Our EL detector survives the same gains with a 3× wider lobe.

**4. At −2 dB (−6.9 dB received) CSB-2D and EL on J are best**: 9.6e-5 /
9.3e-5 against 1.24–1.40e-4 for our EL loops and 1.0e-4 for the pipeline;
the LS-phase loop breaks (2.7–3.1e-4, ~120 excursions above P/(2L)) and the
hybrid falls back to EL (1.21–1.36e-4). *Why:* below the WP the
noise × noise term of our segmented lag product grows as 1/SNR²; J uses
the whole window coherently (a single projection, no lag product), so its
noise grows more slowly — the same ~20–30 % advantage Step 12 found at
constant Doppler, now larger at low SNR. The LS phase fails by
unwrapping slips (`lsphase_loop.md`).

**5. The LS-phase feedforward from the nominal scale (8 RM/sample, no
memory) is as good as unlimited CSB at the WP (3.59e-5) but collapses at
−2 dB (6.5e-4, 70 excursions).** *Why:* with N_s = N_seg/4 its range
(±9.8 m/s) covers S3 from the nominal scale, and at the WP its per-window
noise is below early-late's; it has no memory to fall back on when the
per-segment phase becomes unreliable.
""",
    "W_20000": """### Waves (N_c 20000): observations

**6. On the waves the first-order designs win, and our LS-phase and
hybrid loops equal unlimited CSB at 1/14–1/30 of its cost; the pipeline,
second-order loops and EL on J do not.** WP: LS-phase / hybrid 3.82e-5
(9.9 / 21.8 RM/sample), LS feedforward 3.93e-5, CSB 3.80e-5 (300), our EL
loop 4.56e-5; pipeline 1.23e-4 (1st) / 2.30e-4 (2nd), second-order loops
1.5e-4, EL on J 1.34e-4 (40 excursions above P/(2L)). At −2 dB: CSB
1.01e-4, hybrid 1.46e-4, EL 1.49e-4. Rate-limited CSB 4.9–5.3e-4. *Why:* a
T_w = 4 s wave has only four 1 s blocks per period, so the error is set
by the curvature of a(t) (Step 14): memoryless per-window estimates
(g = 1, feedforward, CSB) follow it, while any loop memory (second order,
the pipeline's response time) lags. EL on J with g = 1 has no memory but
takes its slope from differences of noisy estimates, and its narrow lobe
(5e-4) is crossed by the waves' changes of a per window (up to ~1e-3 at
1.6 m/s²), so it loses lock.
""",
    "S3_10000": """### S3 (N_c 10000): observations

**7. With 0.5 s blocks our pipeline is the best method** (3.89e-5 at the
WP, 42.8 RM/sample), ahead of EL on J (6.34e-5, 2nd order), our LS-phase
loop (6.48e-5, 9.0) and EL loop (7.54e-5, 17.1), and 2.5× better than
CSB-2D on 0.5 s windows (9.56e-5, 350). CSB at our budgets: 3.33e-4 /
1.65e-4. At −2 dB: EL on J 1.55e-4, pipeline 1.88e-4, CSB 4.4e-4, our EL
loop 3.2e-4; the LS-phase loop breaks (8.3e-4). *Why:* at 0.5 s the change
per block is comparable to the detector noise (Step 14), so memory pays
and the pipeline's overlapping windows remove the most noise; CSB on a
0.5 s window has twice the per-window noise of a 1 s window and no memory.
(The J second-order loop here started with half the CSB slope — a unit
slip of mine in the start value, T = 0.5 s — which only affects the
transient before the scored blocks.)
""",
    "W_10000": """### Waves (N_c 10000): observations

**8. On waves at 0.5 s the methods are within ~25 %**: our pipeline (1st
order) 8.91e-5, CSB 9.65e-5, EL on J 9.69e-5, hybrid 9.74e-5, LS-phase
9.96e-5, our EL loop 1.12e-4; second-order designs ~1.6e-4. *Why:* with
twice as many blocks per wave period the curvature per block is 4× smaller
than at 1 s, so short memory is affordable again; at −2 dB the CSB-family
advantage of observation 4 reappears (EL on J 2.6e-4 against 4.3e-4 for
our EL loop).
""",
    "S4_20000": """### S4 (N_c 20000): observations — the pull-in test

**9. After a 4 s dropout (truth moves up to 1.3e-3) our hybrid loop
re-locks in every profile; the EL loops miss 2–4 of 50, EL on J 2 of 50 at
P/(2N_seg) but 8 of 50 at its own scale P/(2L), and rate-limited CSB 4–7
of 50.** Never re-locked (WP, P/2N_seg / P/2L): hybrid 0.00 / 0.00, LS-phase
loop 0.02–0.06, EL loops 0.04–0.08, pipeline 0.10, EL on J 0.04 / 0.16,
CSB at the block budget 0.08 / 0.14; after 1–2 s dropouts all our loops
re-lock, EL on J misses 1–3 of 50. (n = 50 per D: one profile is 0.02, the
SE of a fraction of 0.05 is ~0.03.) *Why:* nobody is frozen during the
dropout: on noise our early-late detector outputs |e| of order 0.5, so a
g = 1 loop takes random steps of ~1e-3 per block — a 4 s dropout can walk
it past our pull-in (±1.1·P/N_seg = 3.6e-3). After the dropout, a loop
re-locks if its error is inside its detector's pull-in: ±1.1·P/N_seg for
EL, ±P/(2N_s) = 6.5e-3 for the LS phase, ±0.75·P/L = 7.5e-4 for J. The
hybrid uses the LS phase whenever the phases are consistent, so it
inherits the widest pull-in, and falls back to EL only on unreliable
windows. J's narrow lobe is the weakest point of the J loop even though
it is the most accurate detector at low SNR. The memoryless methods (CSB
every window, LS feedforward) cannot lose lock; rate-limited CSB holds an
old estimate. A freeze rule for our loops during a detected dropout
(e.g. the LS residual or |A| below threshold) would remove the noise walk
— not tested.
""",
    "S4_10000": """### S4 (N_c 10000): observations

**10. With 0.5 s blocks the dropouts hurt our loops more** (D = 4 s:
never re-locked 0.02–0.22, the second-order loops worst, 0.22; the hybrid
first order 0.00), EL on J 0.02 / 0.04. *Why:* twice as many noise blocks
in the same 4 s, each a random step, while the pull-in in a units is twice
as wide (P/N_seg with N_seg 3072): the walk grows faster than the range;
the second-order loops also integrate the noise into b̂, which keeps
pushing after the dropout. J's lobe at L = 10000 is also twice as wide
(1e-3), which is why it does relatively better here.
""",
    "summary": """**Summary.**
- *At equal complexity CSB-2D is 4–14× worse than our loops* (rate-limited
  to our budgets: its estimate is too old for a manoeuvre or a wave;
  neither extrapolation helps). This is the main result for the Letter.
- *Unlimited CSB-2D* (267–355 RM/sample) is matched at the WP by our
  LS-phase loop (9–10 RM/sample) and beaten by our pipeline at 0.5 s; on
  waves at 1 s our LS-phase/hybrid loops equal it.
- *At −2 dB the CSB family wins* (CSB unlimited, EL on J: ~1.3× better than
  our loops at 1 s): its coherent window has no noise × noise term.
- *EL on J* (our loop framework with Socheleau's cost) equals unlimited CSB
  at 1/10 of its cost where its narrow lobe is not stressed, but loses lock
  on fast waves, diverges with wide second-order gains, and re-locks less
  often after dropouts — the pull-in claim holds against it.
- *Our best all-round loop* is the hybrid LS/EL (first order): the LS-phase
  accuracy at the WP, early-late's robustness at low SNR, and the widest
  pull-in after a dropout, at 22 RM/sample.
- Fixes made during the run: Step 13's j_e divides by zero on an
  all-zero window (noiseless dropout) — handled in the runner (e = 0, the
  convention of our detector); the J loop's start slope used a wrong unit
  at N_c 10000 (start-up only).
""",
}
RELOCK_HOLD = 5


def method_list():
    m = []
    for f, lab in FILT.items():
        m.append((f"el{f}", f"ours EL loop, {lab}"))
    for o, lab in ((1, "1st"), (2, "2nd")):
        m.append((f"pp{o}", f"ours EL pipeline K = 5, {lab} order"))
    for f, lab in FILT.items():
        m.append((f"ls{f}", f"ours LS-phase loop, {lab}"))
    for f, lab in FILT.items():
        m.append((f"hy{f}", f"ours hybrid LS/EL loop, {lab}"))
    m.append(("lsff", "LS-phase feedforward (nominal, every window)"))
    m.append(("csb", "CSB-2D every window (reference)"))
    for b in ("blk", "pipe"):
        for x, xl in (("hold", "hold"), ("ext2", "extrapolate from the "
                       "last two runs"), ("extr", "extrapolate with its own "
                                          "μ2")):
            m.append((f"csb_{b}_{x}", f"CSB-2D at the "
                      f"{'block' if b == 'blk' else 'pipeline'} budget, "
                      f"{xl}"))
    m.append(("j_1", "EL on J, g = 1"))
    m.append(("j_2", "EL on J, 2nd order"))
    return m


def series(z, m, s, U):
    """Centre estimate per block (NaN where none) for method m, SNR s."""
    nb, T, nc = int(z["nb"]), float(z["T"]), int(z["nc"])
    if m.startswith("pp"):
        o = int(m[2])
        k = z.get(f"pp{o}_s{s}_k")
        out = np.full(nb, np.nan)
        cur = np.full(nb, np.nan)
        if k is None or k.size == 0:
            return out, cur
        f, b = z[f"pp{o}_s{s}_filt"], z[f"pp{o}_s{s}_b"]
        ce = centre_estimate(k, f, b, nc, 5, o)
        cu = current_estimate(k, f, b, nc, 5, o)
        al = (k + 1) % nc == 0
        bi = ((k[al] + 1) // nc - 1).astype(int)
        out[bi] = ce[al]
        cur[bi] = cu[al]
        return out, cur
    if m.startswith("csb"):
        c = z["csb"]
        c = c[c[:, 0] == s]
        bi = c[:, 1].astype(int)
        est = np.full(nb, np.nan)
        est[bi] = c[:, 2] - 1 + c[:, 3] * T
        if m == "csb":
            return est, None
        _, bud, how = m.split("_")
        Uu = U[bud]
        out = np.full(nb, np.nan)
        mu2 = np.full(nb, np.nan)
        mu2[bi] = c[:, 3]
        lastj = prevj = None
        for b in range(nb):
            if b % Uu == 0 and np.isfinite(est[b]):
                prevj, lastj = lastj, b
            if lastj is None:
                continue
            if how == "extr":
                out[b] = est[lastj] + 2 * mu2[lastj] * (b - lastj) * T
            elif how == "ext2" and prevj is not None:
                out[b] = est[lastj] + (est[lastj] - est[prevj])                     * (b - lastj) / (lastj - prevj)
            else:
                out[b] = est[lastj]
        return out, None
    return z[f"r_{m}"][s], None


def costs(z_list, nc):
    ns = nseg_for(nc)
    its = np.mean([np.mean(z["csb"][:, 4]) for z in z_list])
    am = max(float(z["amax"]) for z in z_list)
    c_csb = rm_csb2d(nc, its, am)[0]
    nb = int(z_list[0]["nb"])
    hand = np.mean([np.mean(z["hand"][z["hand"] >= 0]) for z in z_list
                    if (z["hand"] >= 0).any()])
    el = rm_ls(nc, ns, ns // 4, "el")
    U = {"blk": math.ceil(c_csb / el),
         "pipe": math.ceil(c_csb / rm_pipe(nc, ns, 5)["total"])}
    ls_avg = (hand * el + (nb - hand) * rm_ls(nc, ns, ns // 4, "ls")) / nb
    c = {}
    for f in FILT:
        c["el" + f] = el
        c["ls" + f] = ls_avg
        c["hy" + f] = (hand * el + (nb - hand)
                       * rm_ls(nc, ns, ns // 4, "hybrid")) / nb
    c["pp1"] = c["pp2"] = (hand * el + (nb - hand)
                           * rm_pipe(nc, ns, 5)["total"]) / nb
    c["lsff"] = rm_ls(nc, ns, ns // 4, "ls")
    c["csb"] = c_csb
    for b in ("blk", "pipe"):
        for x in ("hold", "ext2", "extr"):
            c[f"csb_{b}_{x}"] = c_csb / U[b]
    c["j_1"] = c["j_2"] = 22.0 + c_csb / nb
    return c, U, its


def score(z_list, scen, U):
    """Per method and SNR: dict of per-profile arrays."""
    res = {}
    for m, _ in method_list():
        for s in range(len(SNRS)):
            acc = dict(all=[], acc=[], con=[], cur=[], lol1=0, lol2=0,
                       n=0)
            for z in z_list:
                nc = int(z["nc"])
                ns = nseg_for(nc)
                h = z["hand"][:, s]
                if (h < 0).any():
                    continue
                L0 = int(h.max()) + 1
                est, cur = series(z, m, s, U)
                e = est - z["a_c"]
                T = float(z["T"])
                tc = (np.arange(e.size) + 0.5) * T
                sel = (np.arange(e.size) >= L0) & np.isfinite(e)
                if not sel.any():
                    continue
                acc["n"] += 1
                acc["all"].append(np.mean(e[sel] ** 2))
                if scen == "S3":
                    t_s, D = float(z["info"][2]), float(z["info"][3])
                    a_ = (tc >= t_s) & (tc < t_s + D)
                    if (sel & a_).any():
                        acc["acc"].append(np.mean(e[sel & a_] ** 2))
                    acc["con"].append(np.mean(e[sel & ~a_] ** 2))
                if cur is not None:
                    ec = cur - z["a_end"]
                    acc["cur"].append(np.mean(ec[sel] ** 2))
                for thr, key in ((P / (2 * ns), "lol1"), (P / (2 * nc),
                                                          "lol2")):
                    x = (np.abs(e[sel]) > thr).astype(int)
                    acc[key] += int(np.sum(np.diff(np.concatenate([[0], x]))
                                           == 1))
            res[m, s] = acc
    return res


def s4_score(z_list, U):
    """Per method, SNR, threshold (1 = P/2N_seg, 2 = P/2L): out of lock at
    the first clean block after the dropout, never re-locked within the
    run, re-lock time of those out; RMSE after the dropout (all profiles /
    the profiles that re-lock at P/2N_seg)."""
    res = {}
    for m, _ in method_list():
        for s in range(len(SNRS)):
            r = dict(out1=[], out2=[], nev1=[], nev2=[], t1=[], t2=[],
                     ms=[], ms_ok=[], n=0)
            for z in z_list:
                nc = int(z["nc"])
                ns = nseg_for(nc)
                h = z["hand"][:, s]
                if (h < 0).any():
                    continue
                est, _ = series(z, m, s, U)
                e = est - z["a_c"]
                T = float(z["T"])
                d0, D = float(z["info"][7]), float(z["info"][8])
                tc = (np.arange(e.size) + 0.5) * T
                b0 = int(np.searchsorted(tc, d0))
                b1 = int(np.searchsorted(tc - T / 2, d0 + D))  # first clean
                if b0 <= int(h.max()) or b1 >= e.size - RELOCK_HOLD:
                    continue
                r["n"] += 1
                post = np.arange(e.size) >= b1
                r["ms"].append(np.nanmean(e[post] ** 2))
                for thr, x in ((P / (2 * ns), "1"), (P / (2 * nc), "2")):
                    bad = ~(np.abs(e) <= thr)
                    r["out" + x].append(bool(bad[b1]))
                    tre = np.nan
                    for b in range(b1, e.size - RELOCK_HOLD + 1):
                        if not bad[b:b + RELOCK_HOLD].any():
                            tre = (b - b1) * T
                            break
                    r["nev" + x].append(bool(np.isnan(tre)))
                    if bad[b1] and np.isfinite(tre):
                        r["t" + x].append(tre)
                    if x == "1" and np.isfinite(tre):
                        r["ms_ok"].append(np.nanmean(e[post] ** 2))
            res[m, s] = r
    return res


def _mem(f):
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def load(raw, scen, nc, k):
    return [_mem(f) for f in sorted(
        raw.glob(f"{scen}_N{nc}_k{k}_*.npz"),
        key=lambda f: int(f.stem.split("_")[-1]))]


def fmt(ms):
    r = boot_rms(ms)
    return f"{r[0]:.2e} ± {r[1]:.0e}" if np.isfinite(r[0]) else "—"


def fr(ms):
    return f"{boot_rms(ms)[0]:.2e}" if len(ms) else "—"


def main(q=False):
    raw = RES / ("quick" if q else "") / "eqc_raw"
    out = []
    w = out.append
    ML = method_list()
    w("# Step 15 Part B: equal complexity in motion\n")
    w("Generated by `study_eqc_motion.py` / `report_eqc_motion.py`"
      + (" (--quick)" if q else "") + ". Design and cost formulas: "
      "`results/equal_complexity_motion_design.md`; detectors: "
      "`results/phase_detector.md`, `results/lsphase_loop.md`. 20 kHz "
      "acoustic preset, band-limited OCDM, single path, 60 s runs, "
      "N_c = L = 20000 (1 s) and 10000 (0.5 s). SNR labels "
      "transmit-referred: WP 4 dB = −0.89 dB received, −2 dB = −6.89 dB "
      "received. Eynard & Laot's own estimator is not run: section 5 of "
      "`phase_detector.md` shows the least-squares phase slope dominates "
      "it.\n")
    w("Metrics: the centre estimate of each block (window) against a(t) "
      "at the block centre; for the pipeline the update at the block end "
      "referred to the window centre with `pipeline_estimates` (its "
      "current-sample estimate in the text). Scored from the block after "
      "the last of our EL loops has locked (the same blocks for every "
      "method); RMSE = √(mean over profiles of the per-profile mean "
      "square), SE by bootstrap over profiles. Loss of lock: excursions "
      "of |error| above P/(2N_seg) / P/(2L) (the same absolute thresholds "
      "for every method), summed over profiles. Rate-limited CSB-2D: one "
      "window in every U (U = ⌈cost_CSB / budget⌉, budgets 17.1 = our EL "
      "block loop and 46.0 = our pipeline), between runs hold, or "
      "extrapolate with its own μ2 (a(t) = μ1 − 1 + 2μ2·t). RM/sample per "
      "method in the last column (loops taken over at lock: acquisition "
      "blocks at the EL cost, averaged over the run).\n")
    summary = {}
    for nc in (20000, 10000):
        for scen, title, keys in (("S3", "S3, AUV manoeuvre", VDOTS),
                                  ("W", "Waves", WAVES)):
            groups = [(k, load(raw, scen, nc, k)) for k in range(len(keys))]
            allz = [z for _, ds in groups for z in ds]
            if not allz:
                continue
            c, U, its = costs(allz, nc)
            w(f"## {title}, N_c = {nc} ({nc / FS:g} s)\n")
            w(f"CSB-2D cost {c['csb']:.0f} RM/sample (mean {its:.1f} "
              f"iterations): U = {U['blk']} at the block budget, "
              f"{U['pipe']} at the pipeline budget.\n")
            for k, ds in groups + [(None, allz)]:
                if not ds:
                    continue
                lab = ("all cases pooled" if k is None else
                       f"|vdot| = {keys[k]} m/s²" if scen == "S3" else
                       f"V_w = {keys[k][0]} m/s, T_w = {keys[k][1]:g} s")
                rs = score(ds, scen, U)
                n = rs["el_1", 1]["n"]
                w(f"### {lab} ({n} profiles)\n")
                ph = " | WP accel / const" if scen == "S3" else ""
                w(f"| method | WP: RMSE ± SE{ph} | −2 dB | noiseless | loss"
                  f" of lock WP (P/2N_seg / P/2L) | loss of lock −2 dB | "
                  f"RM/sample |\n|---|---|{'---|' if scen == 'S3' else ''}"
                  f"---|---|---|---|---|")
                for m, mlab in ML:
                    r1, r2, r0 = rs[m, 1], rs[m, 2], rs[m, 0]
                    phs = (f" | {fr(r1['acc'])} / {fr(r1['con'])}"
                           if scen == "S3" else "")
                    w(f"| {mlab} | {fmt(r1['all'])}{phs} | "
                      f"{fr(r2['all'])} | {fr(r0['all'])} | {r1['lol1']} / "
                      f"{r1['lol2']} | {r2['lol1']} / {r2['lol2']} | "
                      f"{c[m]:.1f} |")
                pc = [rs[f"pp{o}", 1]["cur"] for o in (1, 2)]
                w(f"\nPipeline current-sample estimate (WP, vs a at the "
                  f"block end): 1st {fr(pc[0])}, 2nd {fr(pc[1])}.\n")
                if k is None:
                    summary[scen, nc] = (rs, c, U)
            w(WHY.get(f"{scen}_{nc}", ""))
        # S4
        groups = [(k, load(raw, "S4", nc, k)) for k in range(len(DROPS))]
        allz = [z for _, ds in groups for z in ds]
        if allz:
            c, U, its = costs(allz, nc)
            w(f"## S4, pull-in probe (dropout during acceleration), N_c = "
              f"{nc}\n")
            w("This scenario tests the pull-in claim. S3 at |vdot| = 0.5 "
              "m/s²; during the dropout the signal is replaced by noise "
              "(noiseless: zeros) and every tracker keeps running on it "
              "(our loops and the J loop integrate noise; the LS phase "
              "gives a random slope; CSB returns its grid maximum on noise; "
              "the feedforward LS returns a random estimate; the trackers "
              "are not frozen). Out = |error| above the threshold at the "
              "first block after the dropout; never = no stretch of "
              f"{RELOCK_HOLD} blocks below the threshold until the end of "
              "the run; re-lock time = from the dropout end to the start of "
              "that stretch, mean over the profiles that were out and "
              "re-locked (n given); RMSE after = over the blocks after the "
              "dropout, for the profiles that re-lock at P/2N_seg / for "
              "all. The memoryless methods (CSB-2D every window, LS "
              "feedforward) cannot lose lock: their 'out' is only noise at "
              "the first clean block.\n")
            for k, ds in groups:
                if not ds:
                    continue
                D = DROPS[k]
                rs = s4_score(ds, U)
                w(f"### D = {D:g} s (truth moves up to "
                  f"{0.5 * D / 1500:.1e}; P/(2L) = {P / (2 * nc):.1e}, "
                  f"P/(2N_seg) = {P / (2 * nseg_for(nc)):.1e}; "
                  f"{rs['el_1', 1]['n']} profiles)\n")
                w("| method | WP: out at the end (P/2N_seg / P/2L) | WP: "
                  "never re-locked (P/2N_seg / P/2L) | WP: mean re-lock "
                  "time of those out [s] (P/2N_seg) | WP: RMSE after, "
                  "re-locked / all | −2 dB: out | −2 dB: never | −2 dB: "
                  "RMSE after, re-locked / all | RM/sample |\n"
                  "|---|---|---|---|---|---|---|---|---|")
                for m, mlab in ML:
                    cells = []
                    for s in (1, 2):
                        r = rs[m, s]
                        if not r["n"]:
                            cells += ["—"] * (4 if s == 1 else 3)
                            continue
                        cells += [f"{np.mean(r['out1']):.2f} / "
                                  f"{np.mean(r['out2']):.2f}",
                                  f"{np.mean(r['nev1']):.2f} / "
                                  f"{np.mean(r['nev2']):.2f}"]
                        if s == 1:
                            cells.append(f"{np.mean(r['t1']):.1f} "
                                         f"(n {len(r['t1'])})"
                                         if r["t1"] else "—")
                        cells.append(f"{fr(r['ms_ok'])} / {fr(r['ms'])}")
                    w(f"| {mlab} | " + " | ".join(cells) + f" | {c[m]:.1f} |")
                w("")
            w(WHY.get(f"S4_{nc}", ""))
    # summary
    w("## Summary: RMSE at equal complexity (WP and −2 dB, pooled)\n")
    w("Best filter per family. Budget 1 = our EL block loop (17.1 "
      "RM/sample), budget 2 = our pipeline (46.0); methods below the "
      "budget are eligible; the unlimited CSB-2D is the reference.\n")
    w("| scenario | N_c | budget | method | RM/sample | RMSE WP | RMSE −2 dB |"
      "\n|---|---|---|---|---|---|---|")
    for (scen, nc), (rs, c, U) in sorted(summary.items()):
        def best(prefix):
            cand = [m for m, _ in ML if m.startswith(prefix)]
            return min(cand, key=lambda m: boot_rms(rs[m, 1]["all"])[0])
        rows = [("1 (17.1)", best("el"), "ours EL block loop"),
                ("1 (17.1)", best("ls"), "ours LS-phase loop"),
                ("1 (17.1)", "lsff", "LS-phase feedforward"),
                ("1 (17.1)", best("csb_blk"), "CSB-2D rate-limited"),
                ("1 (22 + start)", best("j_"), "EL on J"),
                ("2 (46.0)", best("pp"), "ours EL pipeline"),
                ("2 (46.0)", best("hy"), "ours hybrid LS/EL"),
                ("2 (46.0)", best("csb_pipe"), "CSB-2D rate-limited"),
                ("ref.", "csb", "CSB-2D every window")]
        for bud, m, lab in rows:
            name = dict(ML)[m]
            w(f"| {scen} | {nc} | {bud} | {lab}: {name} | {c[m]:.1f} | "
              f"{fr(rs[m, 1]['all'])} | {fr(rs[m, 2]['all'])} |")
    w("")
    w(WHY.get("summary", ""))
    if not q:
        import report_freeze
        out.extend(report_freeze.section())
    name = RES / ("quick/" if q else "") / "equal_complexity_motion.md"
    name.parent.mkdir(parents=True, exist_ok=True)
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
