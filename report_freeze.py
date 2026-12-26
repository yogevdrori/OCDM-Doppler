"""
Step 15 follow-up: section "Freeze-on-dropout rule" of
results/equal_complexity_motion.md (appended by report_eqc_motion.main),
from results/freeze_raw/ (study_freeze_s4.py). Also used by
export_letter_data.py (figure 5).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from report_acoustic_motion import boot_rms
from study_acoustic_preset import nseg_for
from study_eqc_motion import DROPS
from ocdm_doppler.dropout_freeze import THR, ALPHA

RES = Path(__file__).parent / "results"
P = 20
HOLD = 5
LOOPS = (("el1", "our EL loop, 1st order (g = 1)"),
         ("el2", "our EL loop, 2nd order"),
         ("hy1", "our hybrid LS/EL, 1st order"),
         ("hy2", "our hybrid LS/EL, 2nd order"),
         ("ls1", "our LS-phase loop, 1st order"),
         ("ls2", "our LS-phase loop, 2nd order"),
         ("j1", "EL on J, g = 1"))
SNL = {0: "noiseless", 1: "WP", 2: "−2 dB"}


def _mem(f):
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def load(raw, k):
    return [_mem(f) for f in sorted(raw.glob(f"S4F_N20000_k{k}_*.npz"),
                                    key=lambda f: int(f.stem.split("_")[-1]))]


def s4(zs, m, s):
    """never-re-locked (P/2N_seg, P/2L), out, re-lock times, RMSE after."""
    r = dict(n=0, nev1=[], nev2=[], out1=[], t1=[], ms=[], ms_ok=[])
    for z in zs:
        nc = int(z["nc"])
        ns = nseg_for(nc)
        T = float(z["T"])
        if (z["hand"][:, s] < 0).any():
            continue
        e = z[f"r_{m}"][s] - z["a_c"]
        d0, D = float(z["info"][7]), float(z["info"][8])
        tc = (np.arange(e.size) + 0.5) * T
        b0 = int(np.searchsorted(tc, d0))
        b1 = int(np.searchsorted(tc - T / 2, d0 + D))
        if b0 <= int(z["hand"][:, s].max()) or b1 >= e.size - HOLD:
            continue
        r["n"] += 1
        post = np.arange(e.size) >= b1
        r["ms"].append(np.nanmean(e[post] ** 2))
        for thr, x in ((P / (2 * ns), "1"), (P / (2 * nc), "2")):
            bad = ~(np.abs(e) <= thr)
            tre = np.nan
            for b in range(b1, e.size - HOLD + 1):
                if not bad[b:b + HOLD].any():
                    tre = (b - b1) * T
                    break
            r["nev" + x].append(bool(np.isnan(tre)))
            if x == "1":
                r["out1"].append(bool(bad[b1]))
                if bad[b1] and np.isfinite(tre):
                    r["t1"].append(tre)
                if np.isfinite(tre):
                    r["ms_ok"].append(np.nanmean(e[post] ** 2))
    return r


def frac(x):
    x = np.asarray(x, float)
    if not x.size:
        return float("nan"), float("nan"), 0
    f = x.mean()
    return f, math.sqrt(max(f * (1 - f), 1e-12) / x.size), int(x.sum())


def gate_stats(zs):
    """Per SNR: false alarms on normal windows (not touching the dropout),
    detection on windows fully inside it."""
    out = {}
    for s in SNL:
        fa, nfa, det, ndet = 0, 0, 0, 0
        for z in zs:
            T = float(z["T"])
            d0, D = float(z["info"][7]), float(z["info"][8])
            st = np.arange(z["gflag"].shape[1]) * T
            full = (st >= d0) & (st + T <= d0 + D)
            touch = (st + T > d0) & (st < d0 + D)
            f = z["gflag"][s]
            normal = ~touch
            normal[0] = False
            fa += int(f[normal].sum())
            nfa += int(normal.sum())
            det += int(f[full].sum())
            ndet += int(full.sum())
        out[s] = (fa, nfa, det, ndet)
    return out


def section(raw=RES / "freeze_raw"):
    out = []
    w = out.append
    groups = [(k, load(raw, k)) for k in range(len(DROPS))]
    if not any(zs for _, zs in groups):
        return out
    w("## Freeze-on-dropout rule (S4, N_c = 20000)\n")
    w("Runner `study_freeze_s4.py`, module `ocdm_doppler/dropout_freeze.py`,"
      " design `results/letter_batch_design.md`. **Rule:** a window is "
      f"flagged as a dropout when its energy mean |y|² falls below {THR} × "
      "its running level (exponential average, α = "
      f"{ALPHA}, of the unflagged windows) — blind, no extra "
      "multiplications. While flagged, first-order loops keep â, "
      "second-order loops keep b̂ and extrapolate (â += b̂), EL on J holds "
      "its estimate. Each loop is run without (free) and with the rule "
      "(frozen) on the same data, taken over at lock from the shared EL "
      "gear-shift acquisition; the free loops reproduce Part B (≤ 4e-16). "
      "S4 as in Part B, **100 profiles per D** (the first 50 are Part B's). "
      "Never = no 5-block stretch below the threshold until the end of the "
      "run, ± its SE √(f(1 − f)/n) and (count/n); out = above the threshold "
      "at the first clean block; RMSE after = after the dropout, for the "
      "profiles that re-lock (P/2N_seg) / all.\n")
    allz = [z for _, zs in groups for z in zs]
    g = gate_stats(allz)
    w("Gate on all S4 runs: false alarms on normal windows (not touching a "
      "dropout) / detection of windows fully inside a dropout:\n")
    w("| SNR | false alarms | detected |\n|---|---|---|")
    for s in (1, 2, 0):
        fa, nfa, det, ndet = g[s]
        w(f"| {SNL[s]} | {fa} / {nfa} ({fa / max(nfa, 1):.1e}) | {det} / "
          f"{ndet} ({det / max(ndet, 1):.3f}) |")
    w("")
    for k, zs in groups:
        if not zs:
            continue
        D = DROPS[k]
        w(f"### D = {D:g} s ({len(zs)} profiles)\n")
        w("| loop | SNR | never re-locked (P/2N_seg): free | frozen | never "
          "(P/2L): free / frozen | out at the end: free / frozen | mean "
          "re-lock time of those out [s]: free / frozen | RMSE after "
          "(re-locked / all): free | frozen |\n"
          "|---|---|---|---|---|---|---|---|---|")
        for m, lab in LOOPS:
            for s in (1, 2):
                rn, rf = s4(zs, m + "_n", s), s4(zs, m + "_f", s)

                def nv(r, key="nev1"):
                    f, se, c = frac(r[key])
                    return f"{f:.2f} ± {se:.2f} ({c}/{len(r[key])})"

                def tm(r):
                    return (f"{np.mean(r['t1']):.1f}" if r["t1"] else "—")

                def rm(r):
                    a = boot_rms(r["ms_ok"])[0] if r["ms_ok"] else np.nan
                    return f"{a:.2e} / {boot_rms(r['ms'])[0]:.2e}"
                w(f"| {lab} | {SNL[s]} | {nv(rn)} | {nv(rf)} | "
                  f"{frac(rn['nev2'])[0]:.2f} / {frac(rf['nev2'])[0]:.2f} | "
                  f"{frac(rn['out1'])[0]:.2f} / {frac(rf['out1'])[0]:.2f} | "
                  f"{tm(rn)} / {tm(rf)} | {rm(rn)} | {rm(rf)} |")
        w("")
    w(WHY)
    return out


WHY = """### Freeze rule: observations

**11. With the freeze rule our loops always re-lock; without it they
miss up to 7–10 of 100 after 4 s dropouts. EL on J does not gain.**
Never re-locked at P/(2N_seg), free → frozen, D = 4 s: our EL loop 2 → 0
(1st order) and 6 → 0 / 7 → 0 (2nd order, WP / −2 dB), hybrid 0 → 0 /
2 → 0 (1st) and 1 → 0 / 4 → 0 (2nd), LS-phase loop 1 → 0 (1st) and 7 → 0
/ 10 → 1 (2nd), out of 100 (99 at −2 dB); at D = 1–2 s all our loops
are at 0 frozen (free: up to 2). EL on J: 5 → 8 (WP) and 9 → 6 (−2 dB)
at D = 4 s, 3 → 3 and 5 → 4 at D = 2 s — no significant change (SE ~0.02–
0.03). After the dropout the frozen loops are back to their normal
accuracy (RMSE after, D = 4 s, WP: EL 4.0e-5 / 6.6e-5, hybrid 3.4e-5 /
6.1e-5, LS 3.4e-5 / 6.3e-5 for first / second order, against up to
2.9e-3–6.5e-3 over all profiles without the rule). The gate had **0 false
alarms in 16 700 normal windows per SNR** (noiseless, WP, −2 dB) and
flagged all 400 windows fully inside a dropout. *Why:* without the rule
the loop keeps updating on noise: our early-late error on pure noise is
of order 0.5, a random step of ~1e-3 per window, and the second-order
loops also accumulate it in b̂ — after four such windows the estimate can
be past the pull-in (±1.1·P/N_seg = 3.6e-3). Frozen, the first-order loop
keeps its last estimate and the second order extrapolates the
acceleration, so at the end of the dropout the error is only the truth's
change during it (≤ vdot·D/c = 1.3e-3), well inside our pull-in — the
loop pulls back in. For EL on J the same change exceeds its pull-in
(±0.75·P/L = 7.5e-4) whether or not it is frozen: its failures are the
narrow lobe, not the noise walk. This is the pull-in advantage in its
cleanest form: with a blind, free dropout rule, a detector with the wider
pull-in recovers from every dropout here, the narrow one does not.
"""
