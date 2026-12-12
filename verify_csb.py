"""
Step 9, Part A: checks of the Socheleau CSB estimator
(ocdm_doppler/csb_socheleau.py) -> results/csb_partA.md + figures.

  0. stream: received_stream at 5 fs, decimated by 5, equals the fs stream
     (noiseless, single path and multipath) -- the oversampled check variant
     samples the same continuous-time model.
  1. CZT grid (eq. 90) = direct sum (eq. 89) at every grid point.
  2. analytic gradient (eq. 91) = central finite differences of (89).
  3. noiseless sign and scale: a_hat vs a_true over the bounds (both signs,
     near the bounds, and small |a| where the folded harmonics of the fs
     stream fall inside the search region), single path + the Step 7
     multipath channels, CSB-2D and CSB-1D, M = 1, 4, 10 (T_obs = M N_c);
     plus J(mu1) over the whole region for a small a, with the spurious
     lines at -19 a and +21 a marked.
  4. grid coverage: J(mu1) at the true mu2 = 0, fine, with the grid points,
     for the shortest (M = 1) and longest (M = 10) T_obs.
  5. Barzilai-Borwein: iteration histogram at the WP, fraction at the cap;
     the same independent Monte-Carlo trials give the WP and noiseless RMSE
     (bootstrap SE), used as the yardstick in check 3.

CSB-1D (mu2 = 0) is our restriction for a known static Doppler, not
Socheleau's method. Usage: python verify_csb.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocdm_doppler import (preset_noisy_22jan, OCDMWaveform, single_path,
                          exponential_pdp)
from ocdm_doppler.csb_socheleau import (CSBConfig, csb_cost, csb_grad,
                                        csb_grid, csb_estimate, csb_steps,
                                        received_stream)

RES = Path(__file__).parent / "results"
N_C = 24000
P = 20
FS = 4e6
WP = 4.0
MS = (1, 4, 10)
A_MAX = 10.0 / 1500


def base(a=0.0):
    return preset_noisy_22jan(float("inf")).with_(cbsfs_deltas=(0,),
                                                  a_true=a)


def channels(p):
    return {"single path": single_path(p),
            "4 paths, delays 0,1,2,3 (+2)": exponential_pdp(3, 4),
            "4 paths, delays 0,2,4,6 (+2)": exponential_pdp(6, 4),
            "4 paths, fractional 0,2/3,4/3,2 (+2)": exponential_pdp(2, 4)}


def z_of(a, M, ch=None, snr=float("inf"), seed=1, os=1):
    p = base(a)
    ch = single_path(p) if ch is None else ch
    r = received_stream(p, OCDMWaveform(), ch, a, M, N_C, snr, seed,
                        oversample=os)
    return np.abs(r) ** 2


def boot_rmse(err, n_boot=2000, rng=None):
    rng = np.random.default_rng(12345) if rng is None else rng
    err = np.asarray(err)
    r = math.sqrt(np.mean(err ** 2))
    idx = rng.integers(0, err.size, (n_boot, err.size))
    return r, float(np.std(np.sqrt(np.mean(err[idx] ** 2, axis=1))))


# ---------------------------------------------------------------------------
def check0(out):
    p = base(0.0)
    rows = []
    for name, ch in list(channels(p).items())[:2]:
        for a in (2.3e-3, -1e-4):
            r1 = received_stream(base(a), OCDMWaveform(), ch, a, 1, N_C,
                                 seed=3)
            r5 = received_stream(base(a), OCDMWaveform(), ch, a, 1, N_C,
                                 seed=3, oversample=5)
            d = np.max(np.abs(r5[::5] - r1)) / np.max(np.abs(r1))
            rows.append((name, a, d))
    out.append("## Check 0: the 5 fs stream samples the same model\n")
    out.append("max |r_5fs[::5] - r_fs| / max |r_fs|, noiseless, one block:\n")
    out.append("| channel | a | rel. diff |\n|---|---|---|")
    for n, a, d in rows:
        out.append(f"| {n} | {a:+.1e} | {d:.1e} |")
    ok = max(r[2] for r in rows) < 1e-9
    out.append(f"\n**{'PASS' if ok else 'FAIL'}**\n")
    return ok


def check1(out):
    rng = np.random.default_rng(1)
    rows = []
    for M in MS:
        z = z_of(1.7e-3, M, snr=WP, seed=7)
        n = z.size
        for var in ("1d", "2d"):
            cfg = CSBConfig(variant=var)
            d1, d2, m1, mu2s = csb_steps(n, cfg)
            # extra mu2 values (the 2D grid has one point, mu2 = 0, here)
            mu2v = np.array([0.0, 1.1e-4, -3.3e-4]) if var == "2d" else mu2s
            G = csb_grid(z, P, FS, -A_MAX, d1, m1, mu2v)
            js = rng.choice(m1, size=min(m1, 60), replace=False)
            js = np.union1d(js, [0, m1 - 1, int(np.argmax(G[0]))])
            err = 0.0
            for i, mu2 in enumerate(mu2v):
                for j in js:
                    Jd = csb_cost(z, -A_MAX + j * d1, mu2, P, FS)
                    err = max(err, abs(G[i, j] - Jd) / G[i].max())
            rows.append((M, var, m1, len(mu2v), len(js), err))
    out.append("## Check 1: CZT grid = direct sum\n")
    out.append("WP noise, a = 1.7e-3; grid points checked: 60 random + "
               "both ends + the argmax, per mu2 value. Error relative to "
               "max J.\n")
    out.append("| M | variant | m1 (grid size) | mu2 values | points | "
               "max rel. error |\n|---|---|---|---|---|---|")
    for M, v, m1, n2, nj, e in rows:
        out.append(f"| {M} | {v} | {m1} | {n2} | {nj} | {e:.1e} |")
    ok = max(r[-1] for r in rows) < 1e-9
    out.append(f"\n**{'PASS' if ok else 'FAIL'}**\n")
    return ok


def check2(out):
    rng = np.random.default_rng(2)
    rows = []
    for M in MS:
        z = z_of(-2.9e-3, M, snr=WP, seed=8)
        n = z.size
        d1, d2, _, _ = csb_steps(n, CSBConfig())
        for _ in range(4):
            # points near the peak (a gradient worth checking) and anywhere
            dl = -2.9e-3 + rng.uniform(-1, 1) * d1 * 2
            m2 = rng.uniform(-1, 1) / 3000
            if _ % 2:
                dl = rng.uniform(-A_MAX, A_MAX)
            J, g1, g2 = csb_grad(z, dl, m2, P, FS)
            h1, h2 = 1e-3 * d1, 1e-3 * d2
            f1 = (csb_cost(z, dl + h1, m2, P, FS)
                  - csb_cost(z, dl - h1, m2, P, FS)) / (2 * h1)
            f2 = (csb_cost(z, dl, m2 + h2, P, FS)
                  - csb_cost(z, dl, m2 - h2, P, FS)) / (2 * h2)
            # relative to the gradient scale J / step
            e1 = abs(g1 - f1) / max(abs(f1), J / d1 * 1e-3)
            e2 = abs(g2 - f2) / max(abs(f2), J / d2 * 1e-3)
            rows.append((M, dl, m2, g1, f1, e1, g2, f2, e2))
    out.append("## Check 2: analytic gradient = finite differences\n")
    out.append("WP noise; central differences with step 1e-3 grid steps; "
               "rel. error = |analytic - FD| / max(|FD|, 1e-3 J/step).\n")
    out.append("| M | mu1 - 1 | mu2 | dJ/dmu1 | FD | rel | dJ/dmu2 | FD | rel |"
               "\n|---|---|---|---|---|---|---|---|---|")
    for M, dl, m2, g1, f1, e1, g2, f2, e2 in rows:
        out.append(f"| {M} | {dl:+.3e} | {m2:+.2e} | {g1:+.4e} | {f1:+.4e} "
                   f"| {e1:.1e} | {g2:+.4e} | {f2:+.4e} | {e2:.1e} |")
    ok = max(max(r[5], r[8]) for r in rows) < 1e-4
    out.append(f"\n**{'PASS' if ok else 'FAIL'}**\n")
    return ok


def check5(out, n_trials):
    """Independent MC trials (a ~ U, own waveform + noise seed each), at the
    WP and noiseless with the same seeds."""
    rng = np.random.default_rng(55)
    res = {}
    for M in MS:
        a_s = rng.uniform(-A_MAX, A_MAX, n_trials)
        rec = {(v, s): [] for v in ("2d", "1d") for s in ("wp", "inf")}
        t0 = time.time()
        for i, a in enumerate(a_s):
            seed = 10000 * M + i
            for s, snr in (("wp", WP), ("inf", float("inf"))):
                z = z_of(a, M, snr=snr, seed=seed)
                for v in ("2d", "1d"):
                    r = csb_estimate(z, CSBConfig(variant=v))
                    rec[v, s].append((r.a_hat - a, r.n_iter, r.capped,
                                      r.mu2))
        res[M] = {k: np.array(x) for k, x in rec.items()}
        print(f"  check 5 M = {M}: {n_trials} trials in "
              f"{time.time() - t0:.0f} s", flush=True)

    out.append("## Check 5: Barzilai-Borwein iterations (and the MC RMSE)\n")
    out.append(f"{n_trials} independent trials per M: a_true ~ U[-a_max, "
               f"a_max], own waveform and noise seed per trial, single path, "
               f"WP = {WP:g} dB and noiseless (same seeds). max_iter = 100, "
               f"tol = 1e-4 grid steps. Outlier: |error| > Ts/T_obs "
               f"(the first null of the main lobe). RMSE SE: bootstrap.\n")
    out.append("| M | variant | SNR | iters mean | median | max | at cap | "
               "RMSE | SE | outliers | mean mu2_hat |\n"
               "|---|---|---|---|---|---|---|---|---|---|---|")
    ok = True
    for M in MS:
        h = P / (M * N_C)
        for v in ("2d", "1d"):
            for s in ("wp", "inf"):
                x = res[M][v, s]
                it = x[:, 1]
                r, se = boot_rmse(x[:, 0])
                cap = np.mean(x[:, 2])
                ok &= cap <= 0.01
                out.append(f"| {M} | CSB-{v.upper()} | "
                           f"{'WP' if s == 'wp' else 'inf'} | "
                           f"{it.mean():.1f} | {np.median(it):.0f} | "
                           f"{it.max():.0f} | {cap:.3f} | {r:.2e} | "
                           f"{se:.1e} | {np.mean(np.abs(x[:, 0]) > h):.3f} "
                           f"| {np.mean(x[:, 3]):+.1e} |")
    out.append(f"\n**{'PASS' if ok else 'FAIL'}** (fraction at the cap "
               f"<= 1 % everywhere)\n")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, M in zip(axs, MS):
        for v, c in (("2d", "C0"), ("1d", "C1")):
            it = res[M][v, "wp"][:, 1]
            ax.hist(it, bins=np.arange(0, it.max() + 2) - 0.5, color=c,
                    alpha=0.6, label=f"CSB-{v.upper()}")
        ax.set_title(f"M = {M} (T_obs = {M * 6} ms), WP")
        ax.set_xlabel("BB iterations")
        ax.legend()
    axs[0].set_ylabel("trials")
    fig.tight_layout()
    fig.savefig(RES / "csb_partA_bb_iters.png", dpi=120)
    plt.close(fig)
    out.append("![BB iterations](csb_partA_bb_iters.png)\n")
    return ok, res


def check3(out, res5, quick):
    a_list = [-6.6e-3, -6.5e-3, -3.1e-3, -1.2e-3, -3e-4, -1e-4, -5e-5, 0.0,
              5e-5, 1e-4, 3e-4, 1.2e-3, 3.1e-3, 6.5e-3, 6.6e-3]
    p = base(0.0)
    chs = channels(p)
    if quick:
        chs = dict(list(chs.items())[:2])
        a_list = a_list[::3]
    rows = []
    worst = {}
    for M in MS:
        for name, ch in chs.items():
            errs = {"2d": [], "1d": []}
            for a in a_list:
                z = z_of(a, M, ch, seed=1)
                for v in ("2d", "1d"):
                    r = csb_estimate(z, CSBConfig(variant=v))
                    errs[v].append(r.a_hat - a)
            for v in ("2d", "1d"):
                e = np.array(errs[v])
                ah = np.array(a_list) + e
                slope, icpt = np.polyfit(a_list, ah, 1)
                small = np.abs(a_list) < 3.5e-4
                rows.append((M, name, v, slope, icpt, np.max(np.abs(e)),
                             np.max(np.abs(e[small])),
                             np.max(np.abs(e[~small]))))
                worst[M, v] = max(worst.get((M, v), 0), np.max(np.abs(e)))
    out.append("## Check 3: noiseless sign and scale\n")
    out.append("One waveform realisation (seed 1) per case; a_true = "
               + ", ".join(f"{a:+.1e}" for a in a_list)
               + ". Fit a_hat = slope a_true + intercept. Errors are the "
                 "noiseless (self-noise) errors of one realisation; the "
                 "yardstick is the WP RMSE of check 5 (same M, variant).\n")
    out.append("| M | channel | variant | slope - 1 | intercept | max |err| "
               "| max, |a| < 3.5e-4 | max, |a| >= 3.5e-4 |\n"
               "|---|---|---|---|---|---|---|---|")
    for M, n, v, sl, ic, e, es, el in rows:
        out.append(f"| {M} | {n} | CSB-{v.upper()} | {sl - 1:+.1e} | "
                   f"{ic:+.1e} | {e:.1e} | {es:.1e} | {el:.1e} |")
    out.append("\nWorst |error| over all channels and a_true vs the RMSE "
               "from check 5:\n")
    out.append("| M | variant | worst noiseless |err| (one realisation) | "
               "noiseless MC RMSE | WP MC RMSE | worst / WP RMSE |\n"
               "|---|---|---|---|---|---|")
    ok = True
    for M in MS:
        for v in ("2d", "1d"):
            ri = boot_rmse(res5[M][v, "inf"][:, 0])[0]
            rw = boot_rmse(res5[M][v, "wp"][:, 0])[0]
            out.append(f"| {M} | CSB-{v.upper()} | {worst[M, v]:.2e} | "
                       f"{ri:.2e} | {rw:.2e} | {worst[M, v] / rw:.2f} |")
    for M, n, v, sl, ic, e, es, el in rows:
        ok &= abs(sl - 1) < 1e-2 and e < P / (M * N_C) / 4
    out.append(f"\n**{'PASS' if ok else 'FAIL'}** (sign/scale: |slope - 1| "
               f"< 1e-2 and every error < 1/4 of the main-lobe half-width "
               f"Ts/T_obs; the ratio to the WP RMSE is reported, see the "
               f"note)\n")
    return ok


def spurious_plot(out, a=1e-4):
    out.append(f"### J(mu1) over the whole search region, a_true = {a:g}, "
               f"noiseless, single path, mu2 = 0\n")
    fig, axs = plt.subplots(2, 1, figsize=(11, 6.5))
    lines = []
    for ax, M in zip(axs, (1, 10)):
        z = z_of(a, M, seed=1)
        n = z.size
        d1 = P / (3 * n)
        f = 8
        m = int(2 * A_MAX / (d1 / f)) + 1
        G = csb_grid(z, P, FS, -A_MAX, d1 / f, m, [0.0])[0]
        x = -A_MAX + np.arange(m) * d1 / f
        ax.semilogy(x, G / G.max(), lw=0.8)
        for k, c in ((-19, "C3"), (21, "C2")):
            ax.axvline(k * a, color=c, ls="--", lw=1,
                       label=f"{k:+d} a (folded harmonic)")
            w = np.abs(x - k * a) < 1.5 * P / n
            lines.append((M, k, float(np.sqrt(G[w].max() / G.max())),
                          n * abs((k - 1) * a) / P))
        ax.axvline(a, color="k", ls=":", lw=1, label="a_true")
        ax.set_ylim(1e-6, 2)
        ax.set_title(f"M = {M} (T_obs = {M * 6} ms)")
        ax.set_ylabel("J / max J")
        ax.legend(fontsize=8, loc="upper right")
    axs[1].set_xlabel("mu1 - 1")
    fig.tight_layout()
    fig.savefig(RES / "csb_partA_J_spurious.png", dpi=120)
    plt.close(fig)
    out.append("![J over the region](csb_partA_J_spurious.png)\n")
    out.append("Local maximum of sqrt(J / J_peak) (amplitude ratio) within "
               "+-1.5 Ts/T_obs of each marked line:\n")
    out.append("| M | line | amplitude / main peak | distance from a_true "
               "in Ts/T_obs | main-lobe sinc sidelobe envelope "
               "1/(pi distance) |\n|---|---|---|---|---|")
    for M, k, r, d in lines:
        out.append(f"| {M} | {k:+d} a = {k * a:+.1e} | {r:.3f} | {d:.1f} | "
                   f"{1 / (math.pi * d):.3f} |")
    out.append("\nWhere the line is only a few Ts/T_obs from a_true (M = 1) "
               "it is not resolved: the value there is dominated by the main "
               "lobe's own sidelobes. At M = 10 the lines are separate peaks "
               "(see the figure).\n")


def check4(out):
    a_list = (0.0, 1.234e-3, -5.4321e-3)
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5))
    rows = []
    ok = True
    for r_, M in enumerate((1, 10)):
        for c_, a in enumerate(a_list):
            z = z_of(a, M, seed=1)
            n = z.size
            d1, d2, m1, mu2s = csb_steps(n, CSBConfig())
            h = P / n
            x = a + np.linspace(-2.5 * h, 2.5 * h, 801)
            J = np.array([csb_cost(z, xi, 0.0, P, FS) for xi in x])
            ip = int(np.argmax(J))
            lo = ip
            while lo > 0 and J[lo - 1] < J[lo]:
                lo -= 1
            hi = ip
            while hi < x.size - 1 and J[hi + 1] < J[hi]:
                hi += 1
            gx = -A_MAX + np.arange(m1) * d1
            inl = gx[(gx > x[lo]) & (gx < x[hi])]
            gJ = np.array([csb_cost(z, g, 0.0, P, FS) for g in inl])
            rows.append((M, a, (x[hi] - x[lo]) / h, len(inl),
                         gJ.max() / J.max() if len(inl) else 0.0))
            ok &= len(inl) >= 2
            ax = axs[r_, c_]
            ax.plot((x - a) / h, J / J.max(), lw=1)
            ax.plot((inl - a) / h, gJ / J.max(), "o", ms=5,
                    label=f"grid points in lobe: {len(inl)}")
            ax.axvline((x[lo] - a) / h, color="gray", ls=":")
            ax.axvline((x[hi] - a) / h, color="gray", ls=":")
            ax.set_title(f"M = {M}, a_true = {a:+.3e}", fontsize=9)
            ax.set_xlabel("(mu1 - 1 - a_true) / (Ts/T_obs)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "csb_partA_grid.png", dpi=120)
    plt.close(fig)
    out.append("## Check 4: grid coverage of the main lobe\n")
    out.append("Noiseless, single path, mu2 = 0 (the true mu2); main lobe = "
               "between the minima either side of the peak; d_mu1 = "
               "Ts/(3 T_obs).\n")
    out.append("| M | a_true | lobe width / (Ts/T_obs) | grid points in "
               "lobe | best grid J / peak J |\n|---|---|---|---|---|")
    for M, a, w, k, g in rows:
        out.append(f"| {M} | {a:+.3e} | {w:.2f} | {k} | {g:.4f} |")
    out.append(f"\n**{'PASS' if ok else 'FAIL'}** (>= 2 grid points in "
               f"the main lobe)\n")
    out.append("![grid coverage](csb_partA_grid.png)\n")
    return ok


def ref_cost(out):
    n = int(FS)                                   # T_obs = 1 s
    d1, d2, m1, mu2s = csb_steps(n, CSBConfig())
    L = 1 << int(math.ceil(math.log2(n + m1 - 1)))
    z = np.random.default_rng(0).random(n)
    t0 = time.time()
    csb_grid(z, P, FS, -A_MAX, d1, m1, [0.0])
    t1 = time.time() - t0
    out.append("## Cost of the T_obs = 1 s reference (flag)\n")
    out.append(f"N_obs = {n}, mu1 grid m1 = {m1}, mu2 grid = {len(mu2s)} "
               f"values (d_mu2 = {d2:.2e}), CZT FFT length L = {L}. One CZT "
               f"measured: {t1:.2f} s, so the 2D grid alone costs about "
               f"{t1 * len(mu2s):.0f} s per estimate (the 1D grid "
               f"{t1:.1f} s), plus BB iterations on 4e6 samples. "
               f"300 trials x 12 SNR points for CSB-2D: about "
               f"{t1 * len(mu2s) * 300 * 12 / 3600:.0f} h of grid alone. To be decided before "
               f"Part B.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=200)
    args = ap.parse_args()
    n_tr = 10 if args.quick else args.trials
    t0 = time.time()
    out = ["# Step 9 Part A: checks of the CSB estimator\n",
           "Socheleau's cyclostationarity-based estimator, eqs. (89)-(92), "
           "on the same |r|^2 stream (fs = 4 MHz) as the loop. CSB-2D: as "
           "published. CSB-1D: mu2 = 0 fixed, our restriction (not "
           "Socheleau's method). Fundamental cycle frequency only, no DC "
           "removal. T_obs = M N_c, N_c = 24000 (6 ms). Bounds |mu1 - 1| <= "
           "6.67e-3, |mu2| <= 3.33e-4 1/s; d_mu1 = Ts/(3 T_obs), d_mu2 = "
           "Ts/(2 T_obs^2): for T_obs <= 60 ms d_mu2 exceeds the mu2 bound, "
           "so the 2D grid has the single value mu2 = 0 and CSB-2D differs "
           "from CSB-1D only in the BB refinement (which searches mu2).\n"]
    if args.quick:
        out.append("**QUICK RUN** (reduced sets)\n")
    oks = {}
    oks[0] = check0(out); print("check 0", oks[0], flush=True)
    oks[1] = check1(out); print("check 1", oks[1], flush=True)
    oks[2] = check2(out); print("check 2", oks[2], flush=True)
    out5 = []                     # check 5 first: check 3 uses its RMSE
    oks[5], res5 = check5(out5, n_tr)
    oks[3] = check3(out, res5, args.quick); print("check 3", oks[3], flush=True)
    spurious_plot(out)
    oks[4] = check4(out); print("check 4", oks[4], flush=True)
    out.extend(out5)
    if not args.quick:
        ref_cost(out)
    out.append(f"Run time {time.time() - t0:.0f} s.\n")
    out.insert(1, "Summary: " + ", ".join(
        f"check {k} {'PASS' if v else 'FAIL'}" for k, v in sorted(
            oks.items())) + "\n")
    name = "csb_partA_quick.md" if args.quick else "csb_partA.md"
    (RES / name).write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
