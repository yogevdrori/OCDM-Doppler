"""
Step 14 Part A report -> results/auv_secondorder.md (+ figures/fig_auv_*.png)
from results/auv_raw/ (study_auv_motion.py). "Why" paragraphs in WHY.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocdm_doppler import loop_filters as lf
from auv_profiles import VDOTS, C
from study_auv_motion import configs, ACQ_BLOCKS
from study_acoustic_motion import SNRS, FS, P
from study_acoustic_preset import nseg_for
from report_acoustic_motion import rm_csb2d, boot_rms

RES = Path(__file__).parent / "results"
FIG = Path(__file__).parent / "figures"
PLAN = json.loads((Path(__file__).parent / "auv_plan.json").read_text())
SNL = {0: "noiseless", 1: "WP"}
LAB = {"loop1": "loop, 1st order, designed p", "loop1g": "loop, 1st order, "
       "g = 1", "loop2": "loop, 2nd order (cd), designed p1"}
WHY = {
    "s1": """### S1-long: observations

**1. The lag follows the theory.** The first-order prediction lags by
−β/g and its filtered estimate by −(1 − g)β/g: measured −6.6e-5, −1.4e-4,
−2.1e-4 (N_c 10000, noiseless) and −8.3e-5, −1.7e-4, −3.3e-4 (N_c 20000)
against the same theory numbers, within 1–2 SE; g = 1 gives a filtered lag
of 0 (|mean| ≤ 2.6e-6, within ~1 SE) and a prediction lag of −β. The
second order's mean error is 0 within 1–3 SE at the WP and up to +1.3e-5
(3 SE) noiseless at 0.5 m/s². *Why:* a first-order loop needs a
standing error e = β·K_d/g to make its correction equal to the change per
block, so it always trails; the filtered estimate adds g·e/K_d = β back,
which is why g = 1 has no filtered lag. The second order holds β in its
integrator b̂, so no standing error is needed. The small positive residual
is the tail of its overshoot (figure: +0.2…0.35 β, decaying over ~n95
blocks), not a steady-state error: critically damped from an initial lag,
the error crosses zero and comes back slowly.

**2. In steady state the second order wins by 2–6×.** WP filtered RMSE:
2.1–2.3e-5 (second order, N_c 20000) against 3.6–4.2e-5 (best first order)
and 3.3–3.5e-5 (CSB-2D at 1 s windows, 14× the cost); at N_c 10000
3.6–5.2e-5 against 7.6–11.6e-5 and CSB 9.5e-5. *Why:* removing the lag
lets the second order use a narrow bandwidth (p1 = 0.9 / 0.8: B_L = 0.05 /
0.11), averaging the detector noise over ~10–20 blocks, while a first
order on a ramp must stay wide to keep its lag small. The measured RMSE is
1.5–2× the linear prediction (1.2e-5 / 2.4e-5): the overshoot tail of
observation 1 is still in the "steady" blocks, and the detector σ is
1.1–1.3× the analytic one (first-order g = 1 also measures 4.0e-5 vs
3.7e-5 predicted).

**3. But over the whole run after lock it is the worst.** RMSE over all
blocks after lock: second order 1.0–2.3e-4 against 3.6–11.6e-5. *Why:*
after the hand-over the second order starts with a lag of ~2β (figure)
that its narrow bandwidth removes only over n95 = 50–101 blocks (50–100
s); during that time its error is several β. At N_c 10000 and the WP the
recovery is visibly slower than noiseless (zero crossing at ~block 90
instead of ~40), probably because b̂ initialised from the slope of the
short acquisition stage is noisier at the WP; not investigated further.

**4. Nobody loses lock and CSB-2D has no outliers** with its region
widened to each profile (up to 56 m/s). Time to lock 6.5 s (N_c 10000)
and 11 s (20000), identical for all loops (shared acquisition schedule).
""",
    "s3": """### S3: observations

**5. At N_c = 20000 all methods are within ~25 % of each other.** WP
filtered RMSE over all blocks after lock: 3.4–4.1e-5 for the loops and
3.3–3.5e-5 for CSB-2D (at 240 RM/sample vs 17.1). *Why:* at 1 s blocks the
change per block (β/σ = 1.8–9) is larger than the detector noise, so the
best loop has almost no memory (designed p = 0 or 0.2): it is essentially a
per-block estimate, like CSB, and the two have nearly the same per-window
noise. The second order with p1 = 0 is worse during the acceleration
phase at 0.5 m/s² (7.9e-5 vs 3.8e-5): with no memory left to average, its
b̂ just reacts with one block's delay to the start and the end of the
phase (two corners per manoeuvre) and overshoots each time.

**6. At N_c = 10000 the second order helps a little at 0.25 and 0.5
m/s²** (7.5 vs 8.3e-5 and 8.3 vs 9.5e-5 against the designed first order,
both ~10 % at SE ~1e-6) and is equal at 0.1 (6.7 vs 6.5e-5). CSB-2D at
L = 10000 is 9.4–9.7e-5; at L = 20000 (1 s windows) it is 3.4e-5, better
than any 0.5 s loop, because the longer window averages more. *Why:*
with 0.5 s blocks β/σ ≈ 0.3–1.6, so a little memory pays and removing
the lag lets the second order keep slightly more of it.
""",
    "tradeoff": """## The trade-off: steady state vs time to get there

**7. The second order wins in steady state, as the theory says, but it
needs n95 blocks to get there, and a realistic manoeuvre does not give it
that time — confirmed by S3.** In S1-long it is 2–6× better in steady
state (observation 2), but only after 50–101 blocks (50–100 s), and before
that it is worse than every alternative (observation 3). In S3 the
acceleration phases last 2–30 s and the constant-speed phases are short
too; the designs that do best there are the fast ones (p1 = 0–0.6, n95 of
a few blocks), and they gain at most ~10 % over the first order (N_c
10000) or nothing (N_c 20000; worse during strong accelerations). *Why:*
the second order's advantage is that it can average over many blocks
without lag *while the acceleration stays constant*; its cost is that
every change of acceleration (start or end of a phase) excites a
transient lasting ~n95 blocks. A narrow second order is only worth it when
constant-acceleration segments are much longer than n95 — over 50 s for
the designs above — which an AUV manoeuvre of 1–3 m/s at 0.1–0.5 m/s²
(2–30 s) is not. For such motion at 1 s blocks, the first order with
g ≈ 1 (a per-block estimate with the lag removed in the filtered output)
is as good as anything we tested, at 1/14 of CSB-2D's cost.
""",
}


def load(raw, scen, nc, k):
    fs = sorted(raw.glob(f"{scen}_N{nc}_v{k}_*.npz"),
                key=lambda f: int(f.stem.split("_")[-1]))
    return [np.load(f) for f in fs]


def gains(z, m):
    nc = int(z["nc"])
    p1, p2 = [float(x) for x in z["poles"]]
    cf = configs(nc, p1, p2)[m]
    return cf.stages[-1].gains(), len(cf.stages) - 1


def main(q=False):
    raw = RES / ("quick" if q else "") / "auv_raw"
    out = []
    w = out.append
    w("# Step 14 Part A: AUV accelerations and the second-order loop\n")
    w("Generated by `study_auv_motion.py` / `report_auv.py`"
      + (" (--quick)" if q else "") + "; design `results/auv_design.md` "
      "(`study_auv_design.py`), run plan `auv_plan.json`.\n")
    w("## Setup\n")
    w("20 kHz acoustic preset, band-limited OCDM, single path, from â0 = 0 "
      "(gear-shift acquisition, indicators 2 + 3, Step 13 schedules). SNR: "
      "noiseless and the WP (4 dB label = −0.89 dB received). Methods: "
      "first-order final stage at the designed p, first order with g = 1, "
      "second order (critically damped, equal B_L of p1), CSB-2D per window "
      "with its search region widened to each profile's speeds. "
      "Scenarios: **S1-long (a theory check, not a physical scenario: "
      "|v| grows to 39–50 m/s, unrealistic for an AUV)** — v = v0 + "
      "vdot·t, v0 ~ U[−3, 3] m/s, vdot = ±0.1/0.25/0.5 m/s², 20 profiles "
      "each, 72 s at N_c = 10000 (p1 = 0.9) and 93 s at N_c = 20000 "
      "(p1 = 0.8): lock + n95 + ≥ 30 steady blocks; **S3** (AUV manoeuvre) "
      "— v0 ~ U[−3, 3] m/s, one acceleration phase of ±|vdot| until the "
      "speed has changed by Δv ~ U[1, 3] m/s (2–30 s), starting at a "
      "random time after lock, 60 s, at N_c = 20000 and 10000. Poles from "
      "the design (`auv_plan.json`).\n")
    w("Metrics: the **filtered** estimate of block i (data up to and "
      "including block i) and the **one-block prediction** â(i), against "
      "a(t) at the block centre; RMSE = √(mean over profiles of the "
      "per-profile mean square), SE by bootstrap over profiles. Lock = the "
      "first block of the final stage with the lock decision. Loss of lock: "
      "|error| > P/(2·N_seg). S1-long steady state: blocks from lock + "
      "n95 of the final stage on. S3: blocks whose centre is in the "
      "acceleration phase vs the constant-speed phases.\n")

    # ------------------------------------------------------------- S1-long
    w("## S1-long (theory check)\n")
    figdat = {}
    for nc in (10000, 20000):
        T = nc / FS
        ns = nseg_for(nc)
        cost = (22 * nc - 16 * ns + 13) / nc
        w(f"### N_c = {nc} ({T:g} s blocks)\n")
        w("| \\|vdot\\| | method | SNR | locked, time to lock [s] | RMSE "
          "steady state: filtered / prediction | RMSE all after lock: "
          "filtered / prediction | steady mean error ×sign(vdot): "
          "filtered / prediction | theory: filtered / prediction | loss of "
          "lock | RM/sample |\n|---|---|---|---|---|---|---|---|---|---|")
        for k, vd in enumerate(VDOTS):
            ds = load(raw, "S1", nc, k)
            if not ds:
                continue
            beta = vd * T / C
            meths = [str(m) for m in ds[0]["meths"]]
            for mi, m in enumerate(meths):
                (g1, g2), last = gains(ds[0], m)
                n95 = lf.n95(g1, g2)
                th_p = -beta / g1 if g2 == 0 else 0.0
                th_f = -(1 - g1) * beta / g1 if g2 == 0 else 0.0
                for s in (1, 0):
                    ss_f, ss_p, al_f, al_p, me_f, me_p, tl, lol = \
                        ([] for _ in range(8))
                    curves = []
                    for z in ds:
                        sg = np.sign(float(z["info"][1]))
                        ok = np.flatnonzero((z["stage"][mi, s] == last)
                                            & z["dec"][mi, s])
                        if not ok.size:
                            continue
                        kL = ok[0]
                        tl.append(kL * T)
                        ef = z["filt"][mi, s] - z["a_c"]
                        ep = z["pred"][mi, s] - z["a_c"]
                        k1 = kL + 1
                        k2 = kL + n95
                        al_f.append(np.mean(ef[k1:] ** 2))
                        al_p.append(np.mean(ep[k1:] ** 2))
                        if k2 < ef.size:
                            ss_f.append(np.mean(ef[k2:] ** 2))
                            ss_p.append(np.mean(ep[k2:] ** 2))
                            me_f.append(np.mean(ef[k2:]) * sg)
                            me_p.append(np.mean(ep[k2:]) * sg)
                        lol.append(int(np.sum(np.diff(np.concatenate(
                            [[0], (np.abs(ef[k1:]) > P / (2 * ns))
                             .astype(int)])) == 1)))
                        curves.append((ef * sg, ep * sg, kL))
                    figdat[nc, k, m, s] = (curves, th_f, th_p, beta, n95)
                    a = boot_rms(ss_f)
                    b = boot_rms(ss_p)
                    c = boot_rms(al_f)
                    d = boot_rms(al_p)

                    def mse(x):
                        x = np.asarray(x)
                        return (f"{x.mean():+.1e} ± "
                                f"{x.std(ddof=1) / math.sqrt(x.size):.0e}"
                                if x.size > 1 else "—")
                    w(f"| {vd} | {LAB[m]} (p{'1' if g2 else ''} = "
                      f"{float(ds[0]['poles'][1 if g2 else 0]) if m != 'loop1g' else 0:g}, "
                      f"n95 {n95}) | {SNL[s]} | {len(tl)}/{len(ds)}, "
                      f"{np.median(tl) if tl else float('nan'):.1f} | "
                      f"{a[0]:.2e} ± {a[1]:.0e} / {b[0]:.2e} | "
                      f"{c[0]:.2e} / {d[0]:.2e} | {mse(me_f)} / {mse(me_p)}"
                      f" | {th_f:+.1e} / {th_p:+.1e} | {sum(lol)} | "
                      f"{cost:.1f} |")
            # CSB
            for L in sorted({nc, 20000}):
                for s in (1, 0):
                    ms, outl, its, am = [], [], [], []
                    for z in ds:
                        cs = z[f"csb_{L}"]
                        cs = cs[cs[:, 0] == s]
                        Tl = L / FS
                        ac = z[f"csb_{L}_ac"][:cs.shape[0]]
                        e = cs[:, 2] + cs[:, 3] * Tl - 1 - ac
                        ms.append(np.mean(e ** 2))
                        outl.append(np.mean(np.abs(e) > P / L))
                        its.append(cs[:, 4].mean())
                        am.append(float(z["amax"]))
                    r = boot_rms(ms)
                    cc, m1, n2 = rm_csb2d(L, np.mean(its), np.max(am))
                    w(f"| {vd} | CSB-2D per window, L = {L} (grid "
                      f"{m1}×{n2}, \\|v\\| ≤ {np.max(am) * C:.0f} m/s) | "
                      f"{SNL[s]} | — | all windows {r[0]:.2e} ± {r[1]:.0e} "
                      f"| — | — | — | outliers {np.mean(outl):.3f} | "
                      f"{cc:.0f} |")
        w("")
    # figure: mean error per block, |vdot| = 0.25, both N_c, WP
    k = 1
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=False)
    for row, nc in enumerate((10000, 20000)):
        for col, s in enumerate((0, 1)):
            ax = axs[row, col]
            for m, cl in (("loop1", "C0"), ("loop1g", "C1"), ("loop2", "C2")):
                key = (nc, k, m, s)
                if key not in figdat:
                    continue
                curves, th_f, th_p, beta, n95 = figdat[key]
                if not curves:
                    continue
                nb = min(c[0].size for c in curves)
                ef = np.nanmean([c[0][:nb] for c in curves], axis=0)
                ep = np.nanmean([c[1][:nb] for c in curves], axis=0)
                kl = int(np.median([c[2] for c in curves]))
                x = np.arange(nb)
                ax.plot(x[kl:], ep[kl:] / beta, "-", color=cl, lw=1.2,
                        label=f"{m} prediction")
                ax.plot(x[kl:], ef[kl:] / beta, "--", color=cl, lw=1.2,
                        label=f"{m} filtered")
                ax.axhline(th_p / beta, color=cl, ls=":", lw=1)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_title(f"N_c = {nc}, |vdot| = {VDOTS[k]} m/s², "
                         f"{SNL[s]}", fontsize=9)
            ax.set_xlabel("block")
            ax.set_ylabel("mean error × sign(vdot) / β")
            ax.set_ylim(-3, 1.5)
            ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("S1-long: mean error per block (dotted: theory −1/g for the "
                 "first-order prediction; 0 for the second order)",
                 fontsize=10)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fq = "quick_" if q else ""
    fig.savefig(FIG / f"fig_auv_{fq}mean_error.png", dpi=120)
    plt.close(fig)
    w(f"![mean error per block](../figures/fig_auv_{fq}mean_error.png)\n")
    w("Figure: mean over the 20 profiles of the error × sign(vdot), in "
      "units of β = |vdot|·T/c, |vdot| = 0.25 m/s², from the median lock "
      "block on. At N_c = 20000 the designed first order is p = 0 (= g = 1), "
      "so its (blue) curves lie under the orange ones.\n")
    w(WHY.get("s1", ""))

    # ------------------------------------------------------------- S3
    w("## S3 (AUV manoeuvre)\n")
    for nc in (20000, 10000):
        T = nc / FS
        ns = nseg_for(nc)
        cost = (22 * nc - 16 * ns + 13) / nc
        w(f"### N_c = {nc} ({T:g} s blocks)\n")
        w("| \\|vdot\\| | method | SNR | locked | RMSE filtered: accel / "
          "constant / all ± SE | prediction: accel / constant | loss of "
          "lock | RM/sample |\n|---|---|---|---|---|---|---|---|")
        for k, vd in enumerate(VDOTS):
            ds = load(raw, "S3", nc, k)
            if not ds:
                continue
            meths = [str(m) for m in ds[0]["meths"]]
            for mi, m in enumerate(meths):
                (g1, g2), last = gains(ds[0], m)
                for s in (1, 0):
                    af, cf_, al, ap, cp, lol = ([] for _ in range(6))
                    nl = 0
                    for z in ds:
                        ok = np.flatnonzero((z["stage"][mi, s] == last)
                                            & z["dec"][mi, s])
                        if not ok.size:
                            continue
                        nl += 1
                        k1 = ok[0] + 1
                        t_s, D = float(z["info"][2]), float(z["info"][3])
                        tc = (np.arange(int(z["nb"])) + 0.5) * T
                        acc = (tc >= t_s) & (tc < t_s + D)
                        sel = np.zeros(tc.size, bool)
                        sel[k1:] = True
                        ef = z["filt"][mi, s] - z["a_c"]
                        ep = z["pred"][mi, s] - z["a_c"]
                        if (sel & acc).any():
                            af.append(np.mean(ef[sel & acc] ** 2))
                            ap.append(np.mean(ep[sel & acc] ** 2))
                        cf_.append(np.mean(ef[sel & ~acc] ** 2))
                        cp.append(np.mean(ep[sel & ~acc] ** 2))
                        al.append(np.mean(ef[sel] ** 2))
                        lol.append(int(np.sum(np.diff(np.concatenate(
                            [[0], (np.abs(ef[k1:]) > P / (2 * ns))
                             .astype(int)])) == 1)))
                    r = [boot_rms(x) for x in (af, cf_, al, ap, cp)]
                    w(f"| {vd} | {LAB[m]} (p{'1' if g2 else ''} = "
                      f"{float(ds[0]['poles'][1 if g2 else 0]) if m != 'loop1g' else 0:g}) "
                      f"| {SNL[s]} | {nl}/{len(ds)} | {r[0][0]:.2e} / "
                      f"{r[1][0]:.2e} / {r[2][0]:.2e} ± {r[2][1]:.0e} | "
                      f"{r[3][0]:.2e} / {r[4][0]:.2e} | {sum(lol)} | "
                      f"{cost:.1f} |")
            for L in sorted({nc, 20000}):
                for s in (1, 0):
                    ms, its, am, outl = [], [], [], []
                    for z in ds:
                        cs = z[f"csb_{L}"]
                        cs = cs[cs[:, 0] == s]
                        Tl = L / FS
                        ac = z[f"csb_{L}_ac"][:cs.shape[0]]
                        e = cs[:, 2] + cs[:, 3] * Tl - 1 - ac
                        ms.append(np.mean(e ** 2))
                        outl.append(np.mean(np.abs(e) > P / L))
                        its.append(cs[:, 4].mean())
                        am.append(float(z["amax"]))
                    r = boot_rms(ms)
                    cc, m1, n2 = rm_csb2d(L, np.mean(its), np.max(am))
                    w(f"| {vd} | CSB-2D per window, L = {L} | {SNL[s]} | — | "
                      f"all windows {r[0]:.2e} ± {r[1]:.0e} (outliers "
                      f"{np.mean(outl):.3f}) | — | — | {cc:.0f} |")
        w("")
    w(WHY.get("s3", ""))
    w(WHY.get("tradeoff", ""))
    name = RES / ("quick/" if q else "") / "auv_secondorder.md"
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
