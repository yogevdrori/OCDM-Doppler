"""
Step 13 Part B report -> results/acoustic_motion.md (+ figures/fig_acm_*.png)
from results/acm_raw/ (study_acoustic_motion.py). "Why" paragraphs in WHY.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocdm_doppler import loop_filters as lf
from ocdm_doppler.csb_socheleau import CSBConfig, csb_steps
from acoustic_profiles import s1_profile, s2_profile, WAVES
from study_acoustic_motion import DESIGN, configs, SNRS, FS, P, KJ
from study_acoustic_preset import nseg_for

RES = Path(__file__).parent / "results"
FIG = Path(__file__).parent / "figures"
SNL = {0: "noiseless", 1: "WP (4 dB label, −0.89 dB received)"}
LAB = {"loop2": "loop, 2nd-order final stage",
       "loop1": "loop, 1st-order final stage",
       "loop1b": "loop, 1st order, p = 0.1",
       "hyb": "hybrid (ours, Socheleau's J), 2nd order, hand-over by rule",
       "hyb0": "hybrid, 2nd order, early hand-over",
       "hyb1": "hybrid (ours), 1st order g = 1, μ2 from differences"}
WHY = {}


def prof_of(f):
    st = f.stem.split("_")
    if st[0] == "S1":
        return s1_profile(int(st[2]))[1], None
    w = int(st[2][1:])
    return s2_profile(w, int(st[3]))[1], w


def boot_rms(ms, n=2000):
    """ms: per-profile mean squares -> (rms, SE) by bootstrap."""
    ms = np.asarray(ms, float)
    ms = ms[np.isfinite(ms)]
    if ms.size == 0:
        return float("nan"), float("nan")
    idx = np.random.default_rng(11).integers(0, ms.size, (n, ms.size))
    return math.sqrt(ms.mean()), float(np.std(np.sqrt(ms[idx].mean(1))))


def eq24_block(prof, t0, T, mu1m1, mu2):
    t = np.linspace(0, T, 101)
    psi = t + prof.A(t0 + t) - prof.A(t0)
    ph = (1 + mu1m1) * t + mu2 * t ** 2
    return float(np.trapezoid((ph - psi) ** 2, t)), \
        float(np.trapezoid(psi ** 2, t))


def rm_csb2d(L, iters, a_max=10.0 / 1500):
    d1, d2, m1, mu2s = csb_steps(L, CSBConfig(P=P, fs=FS, variant="2d",
                                              a_max=a_max))
    n2 = len(mu2s)
    Lf = 1 << int(math.ceil(math.log2(L + m1 - 1)))
    czt = 2 * L + 4 * Lf * math.log2(Lf) + 4 * Lf + 6 * m1
    tot = 2 * L + n2 * czt + (iters + 1) * 14 * L + 10 * L
    return tot / L, m1, n2


def analyse(fs):
    """Per method: per-profile records."""
    R = {}
    for f in fs:
        z = np.load(f)
        prof, w = prof_of(f)
        meths = [str(m) for m in z["meths"]]
        nc, T, nb = int(z["nc"]), float(z["T"]), int(z["nb"])
        cf = configs(nc)
        ns = nseg_for(nc)
        last = len(cf["loop2"].stages) - 1
        tb = np.arange(nb) * T
        for mi, m in enumerate(meths):
            for s in range(len(SNRS)):
                filt = z["filt"][mi, s]
                pred = z["pred"][mi, s]
                b = z["b"][mi, s]
                stg = z["stage"][mi, s]
                dec = z["dec"][mi, s]
                ok = np.flatnonzero((stg == last) & dec)
                kL = int(ok[0]) if ok.size else None
                rec = dict(locked=kL is not None, kL=kL, T=T, w=w)
                hi = m.startswith("hyb")
                if hi:
                    hk = ("hyb", "hyb0", "hyb1").index(m)
                    rec["t_on"] = int(z["t_on"][hk, s])
                if kL is not None:
                    k0 = kL + 1
                    if hi and rec["t_on"] >= 0:
                        k0 = max(k0, rec["t_on"])
                    sl = slice(k0, nb)
                    ec = filt[sl] - z["a_c"][sl]
                    rec.update(
                        msc=np.mean(ec ** 2) if ec.size else np.nan,
                        msb=np.mean((filt[sl] - z["a_bar"][sl]) ** 2)
                        if ec.size else np.nan,
                        msp=np.mean((pred[sl] - z["a_c"][sl]) ** 2)
                        if ec.size else np.nan,
                        n=ec.size)
                    thr = (0.5 * P / nc if (hi and rec["t_on"] >= 0)
                           else 0.5 * P / ns)
                    bad = np.abs(filt[kL + 1:] - z["a_c"][kL + 1:]) > thr
                    rec["lol"] = int(np.sum(np.diff(np.concatenate(
                        [[0], bad.astype(int)])) == 1))
                    nm_, dn_ = 0.0, 0.0
                    for k in range(k0, nb):
                        a1 = (b[k] / T) if (m in ("loop2", "hyb", "hyb0")
                                            or m == "hyb1") else 0.0
                        e1, e2 = eq24_block(prof, tb[k], T,
                                            filt[k] - a1 * T / 2, a1 / 2)
                        nm_ += e1
                        dn_ += e2
                    rec["eq24"] = (nm_, dn_)
                    if w is not None:
                        rec["fit"] = (tb[sl] + T / 2, filt[sl],
                                      z["a_c"][sl])
                R.setdefault((nc, w, m, s), []).append(rec)
        # CSB windows
        for L in (nc, 20000):
            k = f"csb_{L}"
            if k not in z.files:
                continue
            c = z[k]
            ac = z[k + "_ac"]
            psi = z[k + "_psi"]
            Tl = L / FS
            tt = np.linspace(0, Tl, psi.shape[1])
            for s in range(len(SNRS)):
                cs = c[c[:, 0] == s]
                nwin = cs.shape[0]
                a_hat = cs[:, 2] + cs[:, 3] * Tl - 1
                e = a_hat - ac[:nwin]
                nm_ = sum(np.trapezoid((cs[j, 2] * tt + cs[j, 3] * tt ** 2
                                        - psi[j]) ** 2, tt)
                          for j in range(nwin))
                dn_ = sum(np.trapezoid(psi[j] ** 2, tt) for j in range(nwin))
                inb = np.abs(ac[:nwin]) <= 10.0 / 1500
                R.setdefault((nc, w, f"csb{L}", s), []).append(dict(
                    msin=float(np.mean(e[inb] ** 2)) if inb.any() else np.nan,
                    oob=float(np.mean(~inb)),
                    outin=float(np.mean(np.abs(e[inb]) > P / L))
                    if inb.any() else np.nan,
                    msc=float(np.mean(e ** 2)), out=float(np.mean(
                        np.abs(e) > P / L)), it=float(cs[:, 4].mean()),
                    sec=float(cs[:, 5].mean()), eq24=(nm_, dn_), n=nwin,
                    locked=True, w=w, T=Tl,
                    fit=(np.arange(nwin) * Tl + Tl / 2, a_hat, ac[:nwin])))
    return R


def sine_gain(recs, Tw):
    """Mean complex ratio of the fitted sinusoid (estimate / truth)."""
    om = 2 * math.pi / Tw
    rs = []
    for r in recs:
        if "fit" not in r:
            continue
        t, x, y = r["fit"]
        if t.size < 6:
            continue
        A = np.stack([np.sin(om * t), np.cos(om * t), np.ones_like(t)], 1)
        cx = np.linalg.lstsq(A, x, rcond=None)[0]
        cy = np.linalg.lstsq(A, y, rcond=None)[0]
        rs.append(complex(cx[0], cx[1]) / complex(cy[0], cy[1]))
    if not rs:
        return float("nan"), float("nan")
    m = np.mean(rs)
    return abs(m), math.degrees(math.atan2(m.imag, m.real))


def main(q=False):
    raw = RES / ("quick" if q else "") / "acm_raw"
    fs = sorted(raw.glob("*.npz"))
    R = analyse(fs)
    out = []
    w = out.append
    w("# Step 13 Part B: motion at the acoustic rate (20 kHz)\n")
    w("Generated by `study_acoustic_motion.py` / `report_acoustic_motion.py`"
      + (" (--quick)" if q else "") + ". Design: "
      "`results/acoustic_motion_design.md`; preset and the numbers that set "
      "the problem: `results/acoustic_preset.md`.\n")
    w("## Setup\n")
    w("Band-limited OCDM at f_samp_syn = 20 kHz, f_Tx = 20 kHz, single "
      "path. SNR: noiseless and the WP (4 dB label = −0.89 dB received). "
      "S1: v = v0 + vdot·t, v0 ~ U[−10, 10] m/s, vdot ~ U[−1, 1] m/s², 40 "
      "profiles, 20 s, at N_c = 10000 (0.5 s blocks) and 20000 (1 s). S2: "
      "v = v0 + V_w sin(2πt/T_w + φ), v0 ~ U[−5, 5], 20 profiles per "
      "(V_w, T_w) ∈ {0.5, 1} m/s × {4, 8} s, 60 s, at N_c = 20000 only "
      "(Yogev). All runs start from â0 = 0 (acquisition included).\n")
    w("Loops: gear-shift acquisition (first-order stages, indicator 2 + 3), "
      "final N_seg = the analytic optimum (3072 / 6144). Final stage: "
      + "; ".join(f"N_c {nc}: acquisition "
                  + " → ".join(f"{n} (p {p})" for n, p in d["acq"])
                  + f", 2nd order cd p1 = {d['p2']}, 1st order p = {d['p1']}"
                  for nc, d in DESIGN.items())
      + "; at N_c 20000 also 1st order p = 0.1 (Yogev). Design pole grid "
      "{0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98} (steps "
      "0.2 below 0.4, 0.1 to 0.8, finer above). Hybrids (ours, with "
      "Socheleau's cost J over the block): `hyb` second-order filter, "
      "hand-over when the final stage's lock decision has held for W "
      "blocks; `hyb0` the same with hand-over at the entry into the final "
      "stage (early); `hyb1` first order g = 1 with a1 from the difference "
      "of the last two estimates (Yogev). CSB-2D as published, one "
      "estimate per window of L = N_c and of 1 s, at the window centre.\n")
    w("**Metrics.** Main: the **filtered estimate of block i** (data up to "
      "and including block i), against a(t) at the block centre, after "
      "lock (lock = first block of the final stage with the lock "
      "decision; for the hybrids also after the hand-over); also against "
      "the block mean, and the **one-block prediction** â(i) used while "
      "block i is received. CSB: all windows (no lock). RMSE = √(mean "
      "over profiles of the per-profile mean square), SE by bootstrap over "
      "profiles. Outlier (CSB): |error| > P/L. Loss of lock: |error| > "
      "half the capture half-width of the final stage (P/(2N_seg)), for "
      "the hybrids after hand-over P/(2L). eq. (24): Socheleau's metric, "
      "∫(ψ̂ − ψ)² / ∫ψ² summed over blocks / windows and profiles, ψ the "
      "true warp over each block or window, ψ̂ from the estimate and its "
      "slope.\n")

    # costs
    cost = {}
    for nc in DESIGN:
        ns = nseg_for(nc)
        cost[nc, "loop"] = (22 * nc - 16 * ns + 13) / nc
    w("## Results\n")
    groups = [("S1", 10000, None), ("S1", 20000, None)] + \
        [(f"S2 V_w {V:g}, T_w {Tw:g} s", 20000, wi)
         for wi, (V, Tw) in enumerate(WAVES)]
    summ = {}
    for gname, nc, wi in groups:
        keys = sorted({k[2] for k in R if k[0] == nc and k[1] == wi})
        if not keys:
            continue
        w(f"### {gname}, N_c = {nc} ({nc / FS:g} s blocks)\n")
        w("| method | RM/sample | SNR | locked | time to lock [s] (median) | "
          "RMSE filtered vs centre ± SE | vs block mean | one-block "
          "prediction | eq. (24) | loss-of-lock events | outliers (CSB) |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|")
        order = ([m for m in ("loop2", "loop1", "loop1b", "hyb", "hyb0",
                              "hyb1") if m in keys]
                 + [k for k in keys if k.startswith("csb")])
        for m in order:
            for s in (1, 0):
                recs = R.get((nc, wi, m, s), [])
                if not recs:
                    continue
                if m.startswith("csb"):
                    L = int(m[3:])
                    it = np.mean([r["it"] for r in recs])
                    c, m1, n2 = rm_csb2d(L, it)
                    lab = (f"CSB-2D per window, L = {L} ({L / FS:g} s; grid "
                           f"{m1}×{n2}, BB {it:.1f} it.)")
                    rc = boot_rms([r["msc"] for r in recs])
                    nm = sum(r["eq24"][0] for r in recs)
                    dn = sum(r["eq24"][1] for r in recs)
                    o = np.mean([r["out"] for r in recs])
                    ri = boot_rms([r["msin"] for r in recs])
                    oob = np.mean([r["oob"] for r in recs])
                    oin = np.nanmean([r["outin"] for r in recs])
                    w(f"| {lab} | {c:.0f} | {SNL[s].split(' (')[0]} | — | — "
                      f"| {rc[0]:.2e} ± {rc[1]:.1e} (in-bound windows: "
                      f"{ri[0]:.2e} ± {ri[1]:.1e}) | — | — | "
                      f"{math.sqrt(nm / dn):.1e} | — | {o:.3f} (in-bound "
                      f"{oin:.3f}; windows outside \|v\| ≤ 10 m/s: "
                      f"{oob:.2f}) |")
                    summ[gname, nc, m, s] = rc[0]
                    continue
                c = cost[nc, "loop"] if m.startswith("loop") else \
                    f"{cost[nc, 'loop']:.0f} → 22"
                lk = [r for r in recs if r["locked"]]
                tl = [r["kL"] * r["T"] for r in lk]
                rc = boot_rms([r.get("msc", np.nan) for r in lk])
                rb = boot_rms([r.get("msb", np.nan) for r in lk])
                rp = boot_rms([r.get("msp", np.nan) for r in lk])
                nm = sum(r["eq24"][0] for r in lk if "eq24" in r)
                dn = sum(r["eq24"][1] for r in lk if "eq24" in r)
                lol = sum(r.get("lol", 0) for r in lk)
                cs = f"{c:.1f}" if isinstance(c, float) else c
                w(f"| {LAB[m]} | {cs} | {SNL[s].split(' (')[0]} | "
                  f"{len(lk)}/{len(recs)} | "
                  f"{np.median(tl) if tl else float('nan'):.1f} | "
                  f"{rc[0]:.2e} ± {rc[1]:.1e} | {rb[0]:.2e} | {rp[0]:.2e} | "
                  f"{math.sqrt(nm / dn) if dn else float('nan'):.1e} | "
                  f"{lol} | — |")
                summ[gname, nc, m, s] = rc[0]
        w("")
        # hand-over per profile
        hl = []
        for m in ("hyb", "hyb0", "hyb1"):
            recs = R.get((nc, wi, m, 1), [])
            if recs:
                hl.append(f"{m}: " + ", ".join(
                    str(r["t_on"]) if r["t_on"] >= 0 else "—" for r in recs))
        if hl:
            w("Hand-over block per profile (WP; — = never): "
              + "; ".join(hl) + ".\n")
    # S2 gain / phase
    w("### S2: response to the waves (WP, N_c = 20000)\n")
    w("Least-squares sinusoid at 1/T_w fitted to the estimate and to the "
      "truth a(t) over the locked blocks of each profile; gain and phase "
      "of their mean ratio. Predicted: the noise-free linear model of the "
      "same estimator (filtered estimate of the block, driven by the block "
      "means), fitted the same way.\n")
    w("| V_w, T_w | method | gain | phase [°] | predicted gain | predicted "
      "phase [°] |\n|---|---|---|---|---|---|")
    for wi, (V, Tw) in enumerate(WAVES):
        for m in ("loop1", "loop1b", "loop2", "hyb1", "csb20000"):
            recs = R.get((20000, wi, m, 1), [])
            if not recs:
                continue
            gmeas, ph = sine_gain(recs, Tw)
            # prediction
            if m.startswith("csb"):
                pg, pp = float("nan"), float("nan")
            else:
                cfg = configs(20000)["loop2" if m == "loop2" else
                                     ("loop1b" if m == "loop1b" else "loop1")]
                g1, g2 = cfg.stages[-1].gains()
                prs = []
                for i in range(20):
                    prof = s2_profile(wi, i)[1]
                    T = 1.0
                    tb = np.arange(60) * T
                    ab = prof.block_mean(tb, tb + T)
                    ah = lf.linear_response(g1, g2, ab, a_hat0=ab[0],
                                            b_hat0=(ab[1] - ab[0]) if g2
                                            else 0.0)
                    af = ah[:60] + g1 * (ab - ah[:60])
                    sl = slice(15, 60)
                    prs.append(dict(fit=(tb[sl] + T / 2, af[sl],
                                         prof.a(tb[sl] + T / 2))))
                pg, pp = sine_gain(prs, Tw)
            w(f"| {V:g} m/s, {Tw:g} s | {LAB.get(m, 'CSB-2D, 1 s')} | "
              f"{gmeas:.3f} | {ph:+.1f} | {pg:.3f} | {pp:+.1f} |")
    w("")
    fair_section(w, q)
    for k in ("design", "s1", "s2", "hybrid", "metric", "csb"):
        w(WHY.get(k, ""))
    name = RES / ("quick/" if q else "") / "acoustic_motion.md"
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")
    return summ


A_WIDE = 30.0 / 1500
A_NARROW = 10.0 / 1500


def fair_section(w, q=False):
    """S1 fairness fix (Yogev): CSB-2D with |v| <= 30 m/s, and every method
    on the same in-bound windows."""
    raw = RES / ("quick" if q else "") / "acm_raw"
    wraw = RES / ("quick" if q else "") / "acm_wide_raw"
    if not any(wraw.glob("S1_*.npz")):
        return
    w("## S1 fairness fix: CSB-2D with the search region widened, and all "
      "methods on the same windows\n")
    w("The S1 runs (20 s, |vdot| ≤ 1 m/s²) take |v| up to 30 m/s, outside "
      "Socheleau's search region |v| ≤ 10 m/s (a fault of the task design, "
      "not of CSB). (1) CSB-2D re-run on the same profiles, data and noise "
      "(checked: the |v| ≤ 10 m/s estimate of each first window equals the "
      "stored one exactly) with |v| ≤ 30 m/s (a_max = 0.02), the same grid "
      "steps (d_mu1 = Ts/(3T), d_mu2 = Ts/(2T²)) and |acc| ≤ 1 m/s². (2) "
      "Common window set: windows (blocks of N_c, or pairs of blocks for "
      "L = 20000 at N_c = 10000) that start after the lock of every loop "
      "method of that profile and SNR and whose centre has |v| ≤ 10 m/s; "
      "loops and hybrids from the existing runs (no re-run), CSB narrow and "
      "wide on the same windows. RMSE against a(t) at the window centre, "
      "SE by bootstrap over profiles.\n")
    for nc in (10000, 20000):
        fs = sorted(raw.glob(f"S1_N{nc}_*.npz"),
                    key=lambda f: int(f.stem.split("_")[-1]))
        if not fs:
            continue
        rows = {}
        for f in fs:
            z = np.load(f)
            zw = np.load(wraw / f.name)
            meths = [str(m) for m in z["meths"]]
            T, nb = float(z["T"]), int(z["nb"])
            cf = configs(nc)
            last = len(cf["loop2"].stages) - 1
            ac = z["a_c"]
            inb = np.abs(ac) <= A_NARROW
            for s in range(len(SNRS)):
                kl = []
                for mi, m in enumerate(meths):
                    if m.startswith("loop"):
                        ok = np.flatnonzero((z["stage"][mi, s] == last)
                                            & z["dec"][mi, s])
                        kl.append(ok[0] if ok.size else nb)
                k0 = max(kl) + 1
                sel = np.zeros(nb, bool)
                sel[k0:] = True
                sel &= inb
                for mi, m in enumerate(meths):
                    e = (z["filt"][mi, s] - ac)[sel]
                    rows.setdefault((m, nc, s), []).append(
                        (np.mean(e ** 2) if e.size else np.nan, e.size))
                for L in sorted({nc, 20000}):
                    Tl = L / FS
                    k = L // nc
                    for tag, src, am in (("narrow", z, A_NARROW),
                                         ("wide", zw, A_WIDE)):
                        c = src[f"csb_{L}"]
                        cs = c[c[:, 0] == s]
                        nw = cs.shape[0]
                        tc = np.arange(nw) * Tl + Tl / 2
                        prof = prof_of(f)[0]
                        acw = prof.a(tc)
                        e = cs[:, 2] + cs[:, 3] * Tl - 1 - acw
                        # windows = blocks [j k, (j + 1) k)
                        wsel = np.array([sel[j * k:(j + 1) * k].all()
                                         for j in range(nw)])
                        rows.setdefault((f"csb{L} {tag}", nc, s), []).append(
                            (np.mean(e[wsel] ** 2) if wsel.any() else np.nan,
                             int(wsel.sum()), float(np.mean(e ** 2)),
                             float(np.mean(np.abs(e) > P / L)),
                             float(np.mean(np.abs(e[wsel]) > P / L))
                             if wsel.any() else np.nan,
                             float(cs[:, 4].mean()), am))
        w(f"### S1, N_c = {nc} ({nc / FS:g} s blocks)\n")
        w("| method | RM/sample | SNR | RMSE, common in-bound windows ± SE "
          "| windows | RMSE, all windows (CSB) | outliers all / common "
          "(CSB) |\n|---|---|---|---|---|---|---|")
        for key in [k for k in rows if k[1] == nc]:
            m, _, s = key
            v = rows[key]
            r = boot_rms([x[0] for x in v])
            nw = sum(x[1] for x in v)
            if m.startswith("csb"):
                L = int(m[3:].split()[0])
                it = np.mean([x[5] for x in v])
                am = v[0][6]
                c, m1, n2 = rm_csb2d(L, it, am)
                ra = boot_rms([x[2] for x in v])
                oa = np.mean([x[3] for x in v])
                oc = np.nanmean([x[4] for x in v])
                lab = (f"CSB-2D, L = {L}, |v| ≤ {am * 1500:.0f} m/s (grid "
                       f"{m1}×{n2}, BB {it:.1f})")
                w(f"| {lab} | {c:.0f} | {SNL[s].split(' (')[0]} | "
                  f"{r[0]:.2e} ± {r[1]:.1e} | {nw} | {ra[0]:.2e} | "
                  f"{oa:.3f} / {oc:.3f} |")
            else:
                c = (22 * nc - 16 * nseg_for(nc) + 13) / nc
                cs = f"{c:.0f}" if m.startswith("loop") else f"{c:.0f} → 22"
                w(f"| {LAB[m]} | {cs} | {SNL[s].split(' (')[0]} | "
                  f"{r[0]:.2e} ± {r[1]:.1e} | {nw} | — | — |")
        w("")
    # cost vs region
    w("### How the cost grows with the search region\n")
    w("CSB-2D's coarse grid covers |mu1 − 1| ≤ |v|max/c with the step "
      "Ts/(3T), and |mu2| ≤ |acc|max/(2c) with the step Ts/(2T²). The "
      "number of mu1 points grows linearly with |v|max, the number of mu2 "
      "values with |acc|max·T². RM per sample (Step 9 Part C conventions; "
      "BB iterations fixed at 11.5, about the measured mean, so that only "
      "the grid changes):\n")
    w("| L | \|v\|max [m/s] | \|acc\|max [m/s²] | mu1 grid points | mu2 "
      "values | grid RM/sample | BB RM/sample | total CSB-2D | loop "
      "(final stage) |\n|---|---|---|---|---|---|---|---|---|")
    it = 11.5
    for L in (10000, 20000):
        for vmax, acc in ((10, 1), (20, 1), (30, 1), (50, 1), (30, 2),
                          (30, 5)):
            am = vmax / 1500
            d1, d2, m1, mu2s = csb_steps(L, CSBConfig(
                P=P, fs=FS, variant="2d", a_max=am, mu2_max=acc / 3000))
            n2 = len(mu2s)
            Lf = 1 << int(math.ceil(math.log2(L + m1 - 1)))
            czt = 2 * L + 4 * Lf * math.log2(Lf) + 4 * Lf + 6 * m1
            grid = (2 * L + n2 * czt) / L
            bb = ((it + 1) * 14 * L + 10 * L) / L
            ns = nseg_for(L)
            w(f"| {L} | {vmax} | {acc} | {m1} | {n2} | {grid:.0f} | "
              f"{bb:.0f} | {grid + bb:.0f} | "
              f"{(22 * L - 16 * ns + 13) / L:.0f} |")
    w("")
    w(WHY.get("fair", ""))


WHY.update({
    "design": (
        "## Why: the main design finding\n\n"
        "**Hypothesis (Yogev): when the Doppler change per block is many "
        "times the detector noise, averaging over blocks mostly adds lag, "
        "so g = 1 wins; the remaining advantage of tracking is starting "
        "from the previous estimate instead of a 2-D search. Confirmed, "
        "with one qualification.**\n\n"
        "- At 1 s blocks the change per block is 7–23× σ_e/K_d "
        "(`results/acoustic_preset.md`). There the first-order loop with "
        "g = 1 (p = 0) is the most accurate loop in all five cases: S1 "
        "4.30e-5 against 6.01e-5 for p = 0.1 and 6.01e-5 for the second "
        "order; S2 4.2–5.2e-5 against 4.5–9.8e-5 (p = 0.1) and 0.8–2.2e-4 "
        "(second order). The response table shows the mechanism: p = 0.1 "
        "already costs 5–7° of phase and 5–16 % of gain at T_w = 4 s, the "
        "second order 18–22° and up to 35 % of gain. With so few updates "
        "per wave period (4–8), any memory is mostly delay. The RMSE is "
        "not flat around the optimum: going from p = 0 to p = 0.1 costs "
        "+5 % (V_w 0.5, T_w 8 s) to +89 % (V_w 1, T_w 4 s) and +40 % on S1 "
        "— the optimum sits at the edge of the pole range (design grid "
        "{0, 0.2, 0.4, 0.5, 0.6, …}, step 0.2 near p = 0, refined here by "
        "p = 0.1).\n"
        "- Qualification: at 0.5 s blocks on S1 (change ≈ 3× σ, a pure "
        "ramp) the second order still wins (8.5e-5 against 1.04e-4): a "
        "constant acceleration is exactly what its slope state predicts, "
        "so its memory removes noise without adding lag. Memory pays when "
        "the motion follows the filter's model and the change per block "
        "is not much larger than the noise.\n"
        "- The remaining advantage of tracking: at g = 1 the loop is a "
        "per-block estimator that starts from the previous estimate. On "
        "the waves it reaches 4.2–5.2e-5 against CSB-2D's 3.5–4.4e-5 (1 s "
        "windows, a 2-D search per window) — CSB 16–18 % better — at "
        "17 RM/sample against 240–360. On S1 the 2-D search is also "
        "bounded: Socheleau's region |v| ≤ 10 m/s, which the S1 profiles "
        "leave (|v| up to 30 m/s after 20 s): 20–25 % of the CSB windows "
        "are outside it and become outliers (RMSE 4e-3; on the in-bound "
        "windows CSB is 3.5e-5 at 1 s, 9.7e-5 at 0.5 s), while every loop "
        "locked on all 40 profiles and never lost lock.\n"),
    "metric": (
        "**Why the filtered estimate and the one-block prediction differ.** "
        "The prediction â(i) is what the receiver has before block i "
        "arrives; it was computed from blocks up to i − 1, so it misses the "
        "change of a over one block. At 6 ms blocks (4 MHz) that change "
        "was ~1e-7 and irrelevant; at 0.5–1 s it is 1e-4–9e-4, and the "
        "prediction error is dominated by it (e.g. S2, V_w 1, T_w 4 s: "
        "6.5e-4 against 5.2e-5 for the filtered estimate). A second-order "
        "loop extrapolates with its slope b̂ and halves the prediction "
        "error on the ramp (S1, 0.5 s: 1.29e-4 against 2.59e-4), but on a "
        "sinusoid sampled 4 times per period the slope itself is stale.\n"),
    "s1": (
        "**Why (S1).** All loops lock on all profiles (6.5 s at 0.5 s "
        "blocks, 11 s at 1 s blocks: the acquisition takes ~11–13 blocks "
        "whatever their length). At 0.5 s the second order buys 18 % in "
        "the filtered estimate and 2× in the prediction (ramp lag "
        "removed). At 1 s only ~9 blocks remain after lock in a 20 s run: "
        "the second order's slope, initialised from the acquisition "
        "stage, has not converged, and g = 1 is better. The rule-based "
        "hand-over never fires at 1 s (the lock must hold for W blocks, "
        "longer than what is left), so `hyb` equals `loop2` there.\n"),
    "s2": (
        "**Why (S2).** The loop follows only motion slower than its "
        "bandwidth. The measured gain and phase follow the linear model "
        "(e.g. second order at T_w = 4 s: 0.65 and −21° measured, 0.63 and "
        "−21° predicted). With g = 1 the estimate is a per-block average, "
        "so even an ideal detector shows the block-averaging gain "
        "sinc(T_blk/T_w) = 0.90 (4 s) / 0.97 (8 s); the measured 0.94 / "
        "0.98 is slightly higher, i.e. the detector weights the block "
        "centre a little more than a plain mean. The RMSE grows with "
        "V_w/T_w (the change per block): 4.2e-5 to 5.2e-5 for g = 1.\n"),
    "hybrid": (
        "**Why (hybrid).** After hand-over the hybrid uses Socheleau's "
        "coherent cost J over the block, with mu2 from the loop. With the "
        "second-order filter it inherits that filter's memory lag on the "
        "waves (0.8–2.7e-4). With an early hand-over (at the entry into "
        "the final stage) the loop is not yet settled; on the fast waves "
        "(V_w = 1 m/s) its error is then outside J's capture range "
        "(~P/L = 1e-3 half-width) and it diverges (158–174 loss-of-lock "
        "events, RMSE 4–6e-3) — the early hand-over is unsafe. The "
        "first-order hybrid (g = 1, mu2 from the difference of the last "
        "two estimates) comes close to CSB-2D on three wave cases "
        "(3.6–4.5e-5, within 4–29 % of CSB) at 22 RM/sample, and on S1 at "
          "1 s (5.4e-5), but "
        "fails on V_w = 1, T_w = 4 s (2.1e-4, 11 loss-of-lock events): "
        "there a sweeps 0.94 of J's main lobe within one block, and a "
        "chirp rate taken from the previous blocks is wrong for a "
        "sinusoid that curves within the block, so J's peak smears and "
        "shifts. CSB-2D estimates mu2 from the window itself and stays "
        "at 4.4e-5. On S1 at 0.5 s the rule-based hybrid is the best "
        "method (7.2e-5 WP, 2.9e-5 noiseless).\n"),
    "fair": (
        "**Why (S1 fairness fix).** Widened to |v| ≤ 30 m/s, CSB-2D has no "
        "outliers on S1 any more (RMSE on all windows 3.3e-5 at 1 s, "
        "9.8e-5 at 0.5 s, WP): its failure in the main run was the search "
        "region, not the estimator. On the common in-bound windows the "
        "narrow and wide searches give the same estimates (the extra grid "
        "points are never the maximum there), and the comparison is: 1 s — "
        "CSB-2D 3.2–3.3e-5 against 4.3e-5 for the best loop / hybrid "
        "(first order, g = 1); 0.5 s — CSB-2D 9.4e-5, the loops and "
        "hybrids 7.7e-5 (early hybrid) to 1.1e-4. So on the ramps CSB-2D "
        "with 1 s windows is ~25 % more accurate than our per-block "
        "estimators at 1 s, at 16× the cost.\n\n"
        "**Why (cost vs search region) — the expectation is only partly "
        "right.** The number of mu1 grid points grows linearly with "
        "|v|max (21 → 101 at L = 10000, 41 → 201 at L = 20000), but all of "
        "them come out of one chirp-Z transform, whose FFT length is set by "
        "L + m1 (rounded up to a power of 2). As long as m1 ≪ L the FFT "
        "length does not change, so the grid costs the same ~100 RM/sample "
        "for 10 or 50 m/s; the measured CSB-2D cost was 255–358 RM/sample "
        "for both regions, set by the BB iterations. What multiplies the "
        "cost is the acceleration range: each extra mu2 value is another "
        "CZT, and their number grows as |acc|max·T² (at L = 20000: 1 value "
        "for 1 m/s², 3 for 2 m/s², 7 for 5 m/s²). A wider region also "
        "means more candidate peaks for the global search, i.e. a higher "
        "outlier risk at low SNR (not seen at the WP here). The loop's "
        "cost per block does not depend on the speed or acceleration "
        "range: it evaluates two points around its current estimate, and "
        "its acquisition range is set by the first stage's N_seg (512: "
        "±P/512 ≈ ±0.039, i.e. |v| up to ≈ 59 m/s) at the same cost per "
        "sample.\n"),
    "csb": (
        "**Why (cost).** CSB-2D costs 240–360 RM/sample at these windows: "
        "the CZT grid is small (21–41 mu1 values × 1 mu2 value), but every "
        "Barzilai–Borwein iteration of the 2-D cost costs 14 RM/sample "
        "and it takes 8–16 of them. The loop costs 17 RM/sample per block, "
        "the hybrid 22 after hand-over (two evaluations of J with the "
        "chirp, 10 RM/sample each, plus |r|²): 11–21× cheaper.\n"),
})


if __name__ == "__main__":
    main()
