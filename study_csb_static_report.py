"""
Step 9, Part B report: reads results/csb_raw/ (study_csb_static.py --part B)
and results/csb_kd*.json -> results/csb_static.md, figures/fig_csb_*.png.

Definitions
  error        a_hat - a_true; CSB-2D centre: mu1 + mu2 T_obs - 1 - a_true
               (Doppler at the window centre, main CSB-2D curve); CSB-2D
               start: mu1 - 1 - a_true (as published).
  RMSE, SE     CSB and coherent loop: independent trials, bootstrap SE;
               specified loop: per-run mean square error over the retained
               blocks (runs >= 18 loop time constants), bootstrap over the
               independent runs.
  outlier      CSB: |error| > Ts/T_obs = P/L (first null of the main lobe);
               loops: |error| > 0.5 P/N_seg (the S-curve extrema are at
               +-0.75 P/N_seg), reported as "out of lock".
  eq. (24)     Socheleau's normalised RMSE of the warp psi(t) = mu1 t + mu2
               t^2 over [0, T_obs], sums over trials:
               sqrt(sum int (psi_hat - psi)^2 / sum int psi^2); for the
               loops and CSB-1D psi_hat = (1 + a_hat) t; "dummy" psi_hat = t.
  5 fs check   paired with the fs trials (same a_true and waveform, own
               noise): difference of RMSE and outlier rate, paired bootstrap
               SE; flagged if |difference| > 1 SE... and 2 SE (both shown).

Usage: .venv\\Scripts\\python.exe study_csb_static_report.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from study_csb_static import (MS, N_C, P, FS, WP, SNRS, SNRS_OS, A_SMALL,
                              N_1S, nsegs)

RES = Path(__file__).parent / "results"
FIG = Path(__file__).parent / "figures"
W_SKIP = 25                       # specified loop: blocks dropped per run
NB = 2000                         # bootstrap resamples
# OS noise models in the raw files' order, and the order in the report
NOISE_OS = ("band-limited ±fs/2 (optimistic bound)", "wideband ±2.5·fs "
            "(pessimistic bound)", "±1.1·fs, in-band SNR = repo SNR "
            "(−3.4 dB density)", "**±1.1·fs, same PSD (fair)**")
NOISE_ORDER = (3, 2, 0, 1)
CSB_COLS = ("start", "centre", "d1", "mu2", "it2", "cap2", "it1", "cap1")
SNR_LBL = lambda s: "∞" if np.isinf(s) else f"{s:g}"      # noqa: E731


def rng():
    return np.random.default_rng(2024)


def boot_rmse(err, n=NB):
    err = np.asarray(err, dtype=float)
    r = math.sqrt(np.mean(err ** 2))
    idx = rng().integers(0, err.size, (n, err.size))
    return r, float(np.std(np.sqrt(np.mean(err[idx] ** 2, axis=1))))


def boot_rmse_runs(mse_runs, n=NB):
    m = np.asarray(mse_runs, dtype=float)
    idx = rng().integers(0, m.size, (n, m.size))
    return (math.sqrt(m.mean()),
            float(np.std(np.sqrt(m[idx].mean(axis=1)))))


def eq24(d1, mu2, a, T, n=NB):
    """Socheleau eq. (24): d1 = mu1_hat - mu1 (errors), mu2 = mu2_hat
    (true mu2 = 0); bootstrap SE over trials."""
    num = d1 ** 2 * T ** 3 / 3 + d1 * mu2 * T ** 4 / 2 + mu2 ** 2 * T ** 5 / 5
    den = (1 + a) ** 2 * T ** 3 / 3
    v = math.sqrt(num.sum() / den.sum())
    idx = rng().integers(0, a.size, (n, a.size))
    bs = np.sqrt(num[idx].sum(1) / den[idx].sum(1))
    return v, float(np.std(bs))


def fmt(r, se):
    return f"{r:.2e} ± {se:.1e}"


# ---------------------------------------------------------------------------
def load_T(raw, M, ar):
    fs = sorted(raw.glob(f"T_M{M}_{ar}_*.npz"),
                key=lambda f: int(f.stem.split("_")[-1]))
    if not fs:
        return None
    ds = [np.load(f) for f in fs]
    out = {k: np.concatenate([d[k] for d in ds]) for k in
           ("a", "seed", "csb", "e0", "one", "loop")}
    out["nsegs"] = ds[0]["nsegs"]
    return out


def load_L(raw, ar):
    fs = sorted(raw.glob(f"L_{ar}_*.npz"),
                key=lambda f: int(f.stem.split("_")[-1]))
    if not fs:
        return None
    ds = [np.load(f) for f in fs]
    return dict(a=np.array([float(d["a"]) for d in ds]),
                err=np.stack([d["err"][:, :, min(W_SKIP, d["err"].shape[-1]
                                                  // 2):] for d in ds]))


def load_OS(raw, M):
    fs = sorted(raw.glob(f"OS_M{M}_*.npz"),
                key=lambda f: int(f.stem.split("_")[-1]))
    if not fs:
        return None
    ds = [np.load(f) for f in fs]
    return dict(a=np.concatenate([d["a"] for d in ds]),
                res=np.concatenate([d["res"] for d in ds]))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    q = "quick/" if args.quick else ""
    raw = RES / q / "csb_raw"
    FIG.mkdir(exist_ok=True)
    fq = "quick_" if args.quick else ""
    kd = json.load(open(RES / q / "csb_kd0.json"))
    sc = json.load(open(RES / q / "csb_kd_scurves.json"))
    T_ = {(M, ar): load_T(raw, M, ar) for M in MS for ar in ("u", "s")}
    L_ = {ar: load_L(raw, ar) for ar in ("u", "s")}
    OS = {M: load_OS(raw, M) for M in (1, 10)}
    out = []
    w = out.append
    ns_ = len(SNRS)
    iw = SNRS.index(WP)

    w("# Step 9: Socheleau's CSB estimator vs the loop, static Doppler\n")
    w("Generated by `study_csb_static.py` (runs) and "
      "`study_csb_static_report.py`" + (" --quick" if args.quick else "")
      + ". Part A checks: `results/csb_partA.md`.\n")
    w("## Summary\n")
    w("- **CSB vs the specified loop** (N_seg = 2048, g = 2/(1 + M)): CSB "
      "is more accurate at every SNR from −4 dB, by 1.9× / 8× / 19× at the "
      "WP for M = 1 / 4 / 10. CSB uses the whole window coherently (error "
      "∝ T_obs^−1.5); the loop averages block estimates (∝ M^−0.5).")
    w("- **CSB-2D at the window centre = CSB-1D** within the SE; the "
      "published start-of-window value is 2.5–3.6× worse at M = 4, 10 "
      "(the mu1–mu2 correlation).")
    w("- **One-block refinement** (g = 1, block = window, N_seg up to L/2, "
      "started locked): within 1.1–1.25× of CSB-1D at every M. The "
      "diagnostic places the gap in our cost function, not the "
      "discriminator. Steady-state accuracy only: CSB searches from "
      "scratch, the refinement relies on the Step 8 acquisition.")
    w("- **Outliers**: CSB only at M = 1, −4 dB (1.3 %); no capture on the "
      "folded-harmonic lines (small-|a| set). The loops never lose lock.")
    w("- **fs-stream aliasing** (open item): at equal noise density it costs "
      "CSB nothing significant at the WP, up to ~13 % at 12 dB, M = 10.")
    w("- **Specified loop**: 5–12 % above its linear prediction (open "
      "item).")
    w("- **1 s reference** (CSB-1D): 1.1e-8 at the WP, consistent with the "
      "T_obs^−1.5 scaling from 60 ms; CSB-2D at 1 s not run.")
    w("- **Complexity** (Part C): CSB-1D ~130–140 and CSB-2D ~210–400 real "
      "multiplications per sample, against 17–22 for the loop and the "
      "refinement: CSB costs 6–20× more per second of signal.\n")
    w("## Setup\n")
    w(f"OCDM (N = 16 chirps + 4-zero guard, P = N_sym = {P}), fs = 4 MHz, "
      f"single path, the repo's SNR definition, WP = {WP:g} dB. a_true "
      f"constant per trial, drawn uniformly in |a| <= 6.67e-3 (set \"u\"); "
      f"a second set with |a| < {A_SMALL:g} (set \"s\", where the folded "
      f"harmonics of the fs stream fall inside the CSB search region). "
      f"T_obs = L = M·N_c, N_c = {N_C} (6 ms).\n")
    w("Methods:\n")
    w("- **CSB-2D (centre)**: Socheleau's estimator, (mu1, mu2) searched; "
      "Doppler reported at the window centre, mu1 + mu2·T_obs − 1. Main "
      "CSB-2D curve.")
    w("- **CSB-2D (start, as published)**: the same fit, mu1 − 1 (Doppler at "
      "the window start).")
    w("- **CSB-1D**: mu2 = 0 fixed. *Our restriction* (static Doppler "
      "known), not Socheleau's method.")
    w("- **Loop (specified)**: N_c = 24000, N_seg = 2048, DC-removed "
      "detector Δ = {0}, first order, g = 2/(1 + M), started at a_true; "
      f"{W_SKIP} blocks dropped, then steady state.")
    w("- **One-block refinement (\"coherent\" loop, g = 1)**: block length "
      "N_c = L, N_seg ∈ {2048, 4096, …} up to the largest power of 2 below "
      "L/2 (the detector's limit). With g = 1 the estimate after a block is "
      "the previous estimate plus e/K_d0 of that block alone: a **one-block "
      "refinement of the previous estimate, not a loop with long memory**. "
      "Measured on two blocks: from a_true (block 0, gives σ_e/K_d) and "
      "from the block-0 estimate (block 1, the reported RMSE). CSB uses "
      "the same block-1 samples and noise. **The refinement starts from "
      "a locked state** (acquisition is the job of the Step 8 gear-shift "
      "schedule), while CSB searches the whole region from scratch: the "
      "comparison is of steady-state accuracy, not of acquisition.\n")
    w("Outliers: CSB |error| > Ts/T_obs = P/L (first null of the main lobe); "
      "loops |error| > 0.5·P/N_seg (\"out of lock\"; S-curve extrema at "
      "±0.75·P/N_seg). SE: bootstrap over independent trials (CSB, "
      "refinement) or independent runs (specified loop, each run "
      f"{100} retained blocks ≥ 18 time constants).\n")

    # ---- detector check for the refinement -------------------------------
    w("## Detector at large N_seg (noiseless, open loop)\n")
    w("K_d0 from â = a ± 0.02·P/N_seg (20 blocks of length L); S-curve over "
      "±1.5·P/N_seg (61 offsets, 4 blocks); central zero crossing and the "
      "extrema in units of P/N_seg.\n")
    w("| L | N_seg | K_d0 measured ± SE | 2(4−π)N_seg/P | ratio | zero "
      "crossing | extrema |\n|---|---|---|---|---|---|---|")
    for r in sc:
        o = np.array(r["offs"]) * r["ns"] / P
        S = np.array(r["S"])
        Ka = 2 * (4 - math.pi) * r["ns"] / P
        k = np.flatnonzero(np.diff(np.sign(S)) != 0)
        k = k[np.argmin(np.abs(o[k]))]
        zc = o[k] - S[k] * (o[k + 1] - o[k]) / (S[k + 1] - S[k])
        w(f"| {r['L']} | {r['ns']} | {r['K']:.1f} ± {r['K_se']:.1f} | "
          f"{Ka:.1f} | {r['K'] / Ka:.4f} | {zc:+.4f} | "
          f"{o[np.argmax(S)]:+.2f} / {o[np.argmin(S)]:+.2f} |")
    w("\nAll configurations work: the S-curve has the same shape in units "
      "of P/N_seg and K_d0 follows the analytic value. The limit is "
      "N_seg < L/2 (the autocorrelated CAF needs L − N_seg + 1 > N_lag = "
      "N_seg).\n")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for r in sc:
        if r["ns"] in (2048, max(nsegs(r["L"]))):
            ax.plot(np.array(r["offs"]) * r["ns"] / P, r["S"], lw=1,
                    label=f"L = {r['L']}, N_seg = {r['ns']}")
    ax.axhline(0, color="gray", lw=0.6)
    ax.set_xlabel("(â − a) / (P/N_seg)")
    ax.set_ylabel("S (noiseless)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_csb_{fq}scurves.png", dpi=120)
    plt.close(fig)
    w(f"![S-curves](../figures/fig_csb_{fq}scurves.png)\n")

    # ---- per-M tables -----------------------------------------------------
    # loop prediction from the M = 1 refinement at N_seg = 2048 (block 0)
    t1 = T_[1, "u"]
    i2048 = list(t1["nsegs"]).index(2048)
    sek = [boot_rmse(t1["one"][:, s, i2048]) for s in range(ns_)]
    curves = {}
    w("## RMSE vs SNR\n")
    w("σ_e/K_d of the specified detector (N_c = 24000, N_seg = 2048) is "
      "measured on the M = 1 block-0 updates (from a_true); the loop "
      "prediction is (σ_e/K_d)·√(g/(2 − g)). The prediction applies to "
      "the specified loop only.\n")
    Lu = L_["u"]
    for mi, M in enumerate(MS):
        t = T_[M, "u"]
        L = M * N_C
        T = L / FS
        h = P / L
        g = 2 / (1 + M)
        fac = math.sqrt(g / (2 - g))
        NS = list(t["nsegs"])
        c = t["csb"]
        w(f"### M = {M} (T_obs = {T * 1e3:g} ms, g = {g:.3f}, "
          f"{t['a'].size} trials, {Lu['a'].size} loop runs)\n")
        # one N_seg per M for the refinement curve: the best at the WP
        jfix = int(np.argmin([boot_rmse(t["loop"][:, iw, j])[0]
                              for j in range(len(t["nsegs"]))]))
        w("| SNR | CSB-2D centre | CSB-2D start | CSB-1D | loop (spec.) | "
          "loop prediction | one-block refinement, N_seg = "
          f"{NS[jfix]} (best at the WP) |\n"
          "|---|---|---|---|---|---|---|")
        cv = {k: [] for k in ("centre", "start", "d1", "loop", "pred",
                              "ref", "ref_ns")}
        for s, snr in enumerate(SNRS):
            row = {}
            for k, j in (("centre", 1), ("start", 0), ("d1", 2)):
                row[k] = boot_rmse(c[:, s, j])
            mse = np.mean(Lu["err"][:, mi, s] ** 2, axis=1)
            row["loop"] = boot_rmse_runs(mse)
            row["pred"] = (sek[s][0] * fac, sek[s][1] * fac)
            row["ref"] = boot_rmse(t["loop"][:, s, jfix])
            row["ref_ns"] = NS[jfix]
            for k in cv:
                cv[k].append(row[k])
            w(f"| {SNR_LBL(snr)} | {fmt(*row['centre'])} | "
              f"{fmt(*row['start'])} | {fmt(*row['d1'])} | "
              f"{fmt(*row['loop'])} | {row['pred'][0]:.2e} | "
              f"{fmt(*row['ref'])} |")
        curves[M] = cv
        w("")
        # refinement table
        w(f"One-block refinement, M = {M}: σ_e/K_d (block 0, from a_true) "
          "and the RMSE after block 1, per N_seg:\n")
        w("| SNR | " + " | ".join(f"N_seg {n}: σ_e/K_d / RMSE" for n in NS)
          + " |\n|---|" + "---|" * len(NS))
        for s, snr in enumerate(SNRS):
            cells = []
            for j in range(len(NS)):
                a1 = boot_rmse(t["one"][:, s, j])[0]
                a2, se2 = boot_rmse(t["loop"][:, s, j])
                cells.append(f"{a1:.2e} / {a2:.2e}")
            w(f"| {SNR_LBL(snr)} | " + " | ".join(cells) + " |")
        w("")
        # bias, outliers
        w(f"Bias (mean error) and outliers, M = {M}:\n")
        w("| SNR | bias CSB-2D centre / start / 1D | bias loop (spec.) | "
          "CSB outliers centre / start / 1D | CSB-2D centre RMSE without "
          "outliers | loop out of lock | refinement out of lock (N_seg "
          "as above) |\n|---|---|---|---|---|---|---|")
        for s, snr in enumerate(SNRS):
            b = [np.mean(c[:, s, j]) for j in (1, 0, 2)]
            bse = [np.std(c[:, s, j]) / math.sqrt(c.shape[0])
                   for j in (1, 0, 2)]
            el = Lu["err"][:, mi, s]
            run_b = el.mean(axis=1)
            o = [np.mean(np.abs(c[:, s, j]) > h) for j in (1, 0, 2)]
            ok = np.abs(c[:, s, 1]) <= h
            rw = (math.sqrt(np.mean(c[ok, s, 1] ** 2)) if ok.any()
                  else float("nan"))
            jb = NS.index(cv["ref_ns"][s])
            olr = np.mean(np.abs(t["loop"][:, s, jb]) > 0.5 * P / NS[jb])
            w(f"| {SNR_LBL(snr)} | "
              + " / ".join(f"{x:+.1e}±{y:.0e}" for x, y in zip(b, bse))
              + f" | {run_b.mean():+.1e}±"
              f"{run_b.std(ddof=1) / math.sqrt(run_b.size):.0e} | "
              + " / ".join(f"{x:.3f}" for x in o)
              + f" | {rw:.2e} | {np.mean(np.abs(el) > 0.5 * P / 2048):.4f}"
              f" | {olr:.3f} |")
        w("")
        # eq. (24)
        w(f"Socheleau's eq. (24) (normalised warp RMSE over [0, T_obs]), "
          f"M = {M}:\n")
        w("| SNR | CSB-2D | CSB-1D | one-block refinement (N_seg as above) | "
          "dummy ψ̂(t) = t |\n|---|---|---|---|---|")
        for s, snr in enumerate(SNRS):
            a = t["a"]
            e2 = eq24(c[:, s, 0], c[:, s, 3], a, T)
            e1 = eq24(c[:, s, 2], np.zeros_like(a), a, T)
            jb = NS.index(cv["ref_ns"][s])
            er = eq24(t["loop"][:, s, jb], np.zeros_like(a), a, T)
            ed = eq24(-a, np.zeros_like(a), a, T)
            w(f"| {SNR_LBL(snr)} | {fmt(*e2)} | {fmt(*e1)} | {fmt(*er)} | "
              f"{fmt(*ed)} |")
        w("")
        # BB iterations
        it2, it1 = c[:, :, 4], c[:, :, 6]
        w(f"BB iterations, M = {M}: CSB-2D mean {it2.mean():.1f} (max "
          f"{it2.max():.0f}, at cap {c[:, :, 5].mean():.4f}); CSB-1D mean "
          f"{it1.mean():.1f} (max {it1.max():.0f}, at cap "
          f"{c[:, :, 7].mean():.4f}).\n")

    # ---- figure: RMSE vs SNR ---------------------------------------------
    sn = np.array([s if np.isfinite(s) else 18.0 for s in SNRS])
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, M in zip(axs, MS):
        cv = curves[M]
        for k, lab, sty in (("centre", "CSB-2D (centre)", "o-C0"),
                            ("start", "CSB-2D (start, as published)",
                             "o--C0"),
                            ("d1", "CSB-1D (our restriction)", "s-C1"),
                            ("loop", "loop (specified)", "^-C2"),
                            ("ref", "one-block refinement (N_seg best at WP)",
                             "d-C3")):
            y = np.array([r[0] for r in cv[k]])
            e = np.array([r[1] for r in cv[k]])
            ax.errorbar(sn, y, yerr=e, fmt=sty[:-2], color=sty[-2:],
                        ms=4, lw=1.2, capsize=2, label=lab)
        ax.plot(sn, [r[0] for r in cv["pred"]], ":", color="C2", lw=1.5,
                label="loop prediction")
        ax.axvline(WP, color="gray", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_xticks(list(sn[:-1:2]) + [18.0])
        ax.set_xticklabels([f"{s:g}" for s in sn[:-1:2]] + ["∞"])
        ax.set_xlabel("SNR [dB] (WP dashed; ∞ = noiseless)")
        ax.set_title(f"M = {M} (T_obs = {M * 6} ms)")
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("RMSE of a")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_csb_{fq}rmse_snr.png", dpi=120)
    plt.close(fig)
    w("### Figure: RMSE vs SNR\n")
    w(f"![RMSE vs SNR](../figures/fig_csb_{fq}rmse_snr.png)\n")

    # ---- figure: refinement vs N_seg --------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, s, lab in ((axs[0], iw, f"WP = {WP:g} dB"),
                       (axs[1], ns_ - 1, "noiseless")):
        for i, M in enumerate(MS):
            t = T_[M, "u"]
            NS = t["nsegs"]
            y = [boot_rmse(t["loop"][:, s, j])[0] for j in range(len(NS))]
            ax.loglog(NS, y, "o-", color=f"C{i}", label=f"refinement, M={M}")
            ax.axhline(curves[M]["d1"][s][0], color=f"C{i}", ls="--", lw=1,
                       label=f"CSB-1D, M={M}")
            ax.axhline(curves[M]["centre"][s][0], color=f"C{i}", ls=":",
                       lw=1, label=f"CSB-2D centre, M={M}")
        ax.set_xlabel("N_seg")
        ax.set_title(lab)
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("RMSE of a")
    axs[0].legend(fontsize=6, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / f"fig_csb_{fq}refinement_nseg.png", dpi=120)
    plt.close(fig)
    w("### Figure: one-block refinement vs N_seg, against CSB\n")
    w(f"![refinement vs N_seg](../figures/fig_csb_{fq}refinement_nseg.png)"
      "\n")

    # ---- |a| bins -----------------------------------------------------------
    w(f"## Outliers by |a_true| (folded harmonics, |a| < {A_SMALL:g})\n")
    w("Set \"u\" split by |a_true| and the dedicated small-|a| set \"s\". "
      "Outlier / out-of-lock fractions and RMSE pooled over the SNR grid "
      "(noiseless excluded) and at the WP.\n")
    w("| M | bin | trials | CSB-2D centre outliers (all SNR / WP) | CSB-1D "
      "outliers (all / WP) | CSB-2D centre RMSE WP | refinement out of lock "
      "(N_seg 2048, all / WP) |\n|---|---|---|---|---|---|---|")
    for M in MS:
        h = P / (M * N_C)
        for nm, t, sel in (
                ("u, \\|a\\| < 3.5e-4", T_[M, "u"],
                 np.abs(T_[M, "u"]["a"]) < A_SMALL),
                ("u, \\|a\\| >= 3.5e-4", T_[M, "u"],
                 np.abs(T_[M, "u"]["a"]) >= A_SMALL),
                ("s (all \\|a\\| < 3.5e-4)", T_[M, "s"],
                 np.ones(T_[M, "s"]["a"].size, bool))):
            c = t["csb"][sel][:, :-1]
            lp = t["loop"][sel][:, :-1, 0]
            if c.shape[0] == 0:
                continue
            w(f"| {M} | {nm} | {c.shape[0]} | "
              f"{np.mean(np.abs(c[:, :, 1]) > h):.4f} / "
              f"{np.mean(np.abs(c[:, iw, 1]) > h):.3f} | "
              f"{np.mean(np.abs(c[:, :, 2]) > h):.4f} / "
              f"{np.mean(np.abs(c[:, iw, 2]) > h):.3f} | "
              f"{math.sqrt(np.mean(c[:, iw, 1] ** 2)):.2e} | "
              f"{np.mean(np.abs(lp) > 0.5 * P / 2048):.4f} / "
              f"{np.mean(np.abs(lp[:, iw]) > 0.5 * P / 2048):.3f} |")
    w("")
    w("Specified loop by |a_true|:\n")
    w("| set | runs | out of lock (all SNR) | RMSE at WP, M = 1 / 4 / 10 |"
      "\n|---|---|---|---|")
    for ar, lab in (("u", "u (\\|a\\| up to 6.67e-3)"),
                    ("s", "s (\\|a\\| < 3.5e-4)")):
        e = L_[ar]["err"][:, :, :-1]
        r = [math.sqrt(np.mean(L_[ar]["err"][:, i, iw] ** 2))
             for i in range(3)]
        w(f"| {lab} | {e.shape[0]} | "
          f"{np.mean(np.abs(e) > 0.5 * P / 2048):.4f} | "
          + " / ".join(f"{x:.2e}" for x in r) + " |")
    w("")

    # ---- 1 s reference ------------------------------------------------------
    s1 = sorted(raw.glob("S1_*.npz"), key=lambda f: int(f.stem.split("_")[1]))
    s2 = sorted(raw.glob("S2_*.npz"))
    if s1 or s2:
        T1 = N_1S / FS
        h1 = P / N_1S
        w(f"## Reference: T_obs = 1 s (Socheleau's window, N = {N_1S})\n")
    if s1:
        d = [np.load(f) for f in s1]
        a1 = np.array([float(x["a"][0]) for x in d])
        r1 = np.stack([x["res"][0] for x in d])          # trial, snr, 3
        w(f"CSB-1D (our restriction), {len(d)} independent trials, a_true ~ "
          "U[−a_max, a_max]. Outlier: |error| > Ts/T_obs = "
          f"{h1:.0e}.\n")
        if len(d) < 100:
            w(f"*{len(d)} of the planned 100 trials: the run was stopped "
              "twice by the low-memory guard (each worker needs ~0.76 GB); "
              "the remaining trials can be added with --resume.*\n")
        w("| SNR | CSB-1D RMSE | bias | outliers | eq. (24) | BB iterations "
          "(mean / max) |\n|---|---|---|---|---|---|")
        for s, snr in enumerate(SNRS):
            e = r1[:, s, 0]
            b = e.mean()
            w(f"| {SNR_LBL(snr)} | {fmt(*boot_rmse(e))} | {b:+.1e} | "
              f"{np.mean(np.abs(e) > h1):.3f} | "
              f"{fmt(*eq24(e, np.zeros_like(e), a1, T1))} | "
              f"{r1[:, s, 1].mean():.1f} / {r1[:, s, 1].max():.0f} |")
        r60 = curves[10]["d1"][iw][0]
        r1s = boot_rmse(r1[:, iw, 0])[0]
        w(f"\nAt the WP: {r1s:.2e} at 1 s vs {r60:.2e} at 60 ms, a ratio of "
          f"{r60 / r1s:.0f}; T_obs^−1.5 scaling predicts "
          f"{(T1 / 0.06) ** 1.5:.0f}.")
        w("")
    if s1 and not s2:
        w("**CSB-2D at T_obs = 1 s was not run** (decision: Yogev). In the "
          "main runs CSB-2D at the window centre equals CSB-1D within the "
          "SE, so the 1 s 2D reference adds little; at 1 s its grid is "
          "8001 × 267 points (~350 s per estimate). A separate reproduction "
          "of Socheleau's Fig. 6 is planned instead.\n")
    if s2:
        d = [np.load(f) for f in s2]
        w("CSB-2D (as published, mu1 and mu2 searched on the full 1 s grid: "
          "8001 × 267 points), 10 independent trials per SNR (cost: ~350 s "
          "per estimate).\n")
        w("| SNR | trials | RMSE centre | RMSE start (as published) | "
          "eq. (24) | mean \\|mu2_hat\\| | BB iterations (mean / max) | at "
          "cap |\n|---|---|---|---|---|---|---|---|")
        for snr in SNRS_OS:
            x = [z for z in d if float(z["snr"]) == snr]
            if not x:
                continue
            ce = np.array([float(z["centre"]) for z in x])
            st = np.array([float(z["start"]) for z in x])
            m2 = np.array([float(z["mu2"]) for z in x])
            aa = np.array([float(z["a"]) for z in x])
            it = np.array([float(z["it"]) for z in x])
            cap = np.array([bool(z["cap"]) for z in x])
            w(f"| {snr:g} | {len(x)} | {fmt(*boot_rmse(ce))} | "
              f"{fmt(*boot_rmse(st))} | {fmt(*eq24(st, m2, aa, T1))} | "
              f"{np.mean(np.abs(m2)):.1e} | {it.mean():.1f} / "
              f"{it.max():.0f} | {cap.mean():.2f} |")
        w("")

    # ---- refinement diagnostic ----------------------------------------------
    dg = RES / q / "csb_diag_refinement.md"
    if dg.exists():
        w("## Diagnostic: where the one-block refinement loses against "
          "CSB-1D\n")
        w("From `diag_csb_refinement.py` (`results/csb_diag_refinement.md`)"
          ":\n")
        lines = dg.read_text(encoding="utf-8").split("\n")
        k = next(i for i, ln in enumerate(lines) if ln.startswith("| M | N_seg"))
        out.extend(ln for ln in lines[k:] if not ln.startswith("Run time"))
        w("**Reading.** The one-block refinement equals the argmax of our "
          "cost C(a) to 0.2–0.5 %, and δ changes it by less than 2 %: the "
          "early-late discriminator loses (almost) nothing. The 1.1–1.25× "
          "gap to CSB-1D is a property of the cost function itself "
          "(segmented, autocorrelated CAF, lag N_seg) against Socheleau's "
          "single projection of |r|² on the fundamental over the whole "
          "window, at the same N_seg and window.\n")

    # ---- 5 fs check ---------------------------------------------------------
    w("## Check variant: CSB at 5·fs (continuous-time model)\n")
    w("CSB on |r|² sampled at 5·fs = 20 MHz (P = 100, same T_obs), paired "
      "with the first trials of set \"u\" (same a_true and waveform). Noise "
      "models (P_n = the fs stream's noise power, the repo's SNR = "
      "σ_D²/P_n):\n")
    w("- **filtered to ±1.1·fs, same PSD (the fair comparison)**: white "
      "noise at 5·fs, ideal low-pass to the signal's 99 % band "
      "|f| ≤ 1.1·fs, with the fs stream's noise density (in-band power "
      "2.2·P_n). Equal noise density: isolates the effect of sampling "
      "the signal at fs.")
    w("- **filtered to ±1.1·fs, in-band SNR = repo SNR**: the same "
      "filtered noise scaled to in-band power P_n. This **lowers the noise "
      "density by 10·log10(2.2) = 3.4 dB** against the fs stream, so its "
      "gain is mostly that lower density, **not an aliasing effect**.")
    w("- **band-limited ±fs/2 (optimistic bound)**: the fs trial's own "
      "noise realisation, ideally interpolated to 5·fs; only the sampling "
      "of the signal differs.")
    w("- **wideband ±2.5·fs (pessimistic bound)**: white noise of the fs "
      "stream's PSD over the full 5·fs band (no receiver filter).\n")
    w("Difference = 5·fs − fs; SE by paired bootstrap.\n")
    w("| M | SNR | noise | estimator | trials | RMSE fs | RMSE 5·fs | "
      "difference ± SE | outliers fs / 5·fs | flag |\n"
      "|---|---|---|---|---|---|---|---|---|---|")
    flags = []
    for M in (1, 10):
        o = OS[M]
        if o is None:
            continue
        n = o["a"].size
        t = T_[M, "u"]
        assert np.allclose(t["a"][:n], o["a"])
        h = P / (M * N_C)
        for si, snr in enumerate(SNRS_OS):
            s = SNRS.index(snr)
            for ni, nlab in sorted(enumerate(NOISE_OS), key=lambda x:
                                   NOISE_ORDER.index(x[0])):
                for nm, jf, jo in (("CSB-2D centre", 1, 1),
                                   ("CSB-2D start", 0, 0), ("CSB-1D", 2, 2)):
                    ef, eo = t["csb"][:n, s, jf], o["res"][:, si, ni, jo]
                    idx = rng().integers(0, n, (NB, n))
                    df = (np.sqrt(np.mean(eo[idx] ** 2, 1))
                          - np.sqrt(np.mean(ef[idx] ** 2, 1)))
                    d = (math.sqrt(np.mean(eo ** 2))
                         - math.sqrt(np.mean(ef ** 2)))
                    se = float(np.std(df))
                    of, oo = np.mean(np.abs(ef) > h), np.mean(np.abs(eo) > h)
                    od = (np.mean(np.abs(eo[idx]) > h, 1)
                          - np.mean(np.abs(ef[idx]) > h, 1))
                    ose = float(np.std(od))
                    fl_o = oo != of and abs(oo - of) > ose
                    flag = ("RMSE > 2 SE" if abs(d) > 2 * se else
                            "RMSE > 1 SE" if abs(d) > se else "")
                    if fl_o:
                        flag += " outliers > 1 SE"
                    flags.append((M, snr, nlab, nm, d, se, flag))
                    w(f"| {M} | {snr:g} | {nlab} | {nm} | {n} | "
                      f"{math.sqrt(np.mean(ef ** 2)):.3e} | "
                      f"{math.sqrt(np.mean(eo ** 2)):.3e} | {d:+.2e} ± "
                      f"{se:.1e} | {of:.3f} / {oo:.3f} | {flag} |")
    w("")
    w("**Reading (decision: keep the fs stream for both methods).** At equal "
      "noise density (±1.1·fs, same PSD) sampling at fs costs CSB nothing "
      "significant at the WP (M = 1: +11 %, 1.8 SE; M = 10: +3 %, "
      "n.s.), and up to ~13 % at 12 dB, M = 10 (2 SE): a higher "
      "data-pattern floor from the folded harmonics. The 28–37 % gain of "
      "the \"in-band SNR = repo SNR\" model at the WP comes from its 3.4 dB "
      "lower noise density, not from aliasing. The band-limited and "
      "wideband models bound the effect (optimistic / pessimistic). The "
      "underlying mismatch (the OCDM model occupies ~2.2·fs while the repo "
      "SNR counts the noise in fs) affects the loop and CSB alike; open "
      "item in `ocdm_doppler/CLAUDE.md`.\n")

    # ---- Part C: complexity -------------------------------------------------
    cx = RES / q / "csb_complexity.md"
    if cx.exists():
        w("## Complexity (Part C)\n")
        w("From `study_csb_complexity.py` (`results/csb_complexity.md`, "
          "formulas in its docstring).\n")
        lines = cx.read_text(encoding="utf-8").split("\n")
        k = next(i for i, ln in enumerate(lines)
                 if ln.startswith("## Our detector"))
        out.extend("#" + ln if ln.startswith("## ") else ln
                   for ln in lines[k:] if not ln.startswith("Run time"))
        w("**Reading.** Per second of signal CSB-1D costs ~510–570 M RM/s "
          "(~130–140 RM per sample) and CSB-2D 860–1610 M RM/s, against "
          "66–88 M RM/s (17–22 RM per sample) for the specified loop and "
          "the one-block refinement: CSB is 6–20× more expensive. The CSB "
          "cost is dominated by the CZT grid at short windows and by the BB "
          "iterations of CSB-2D (14 RM per sample per iteration, ~7–21 "
          "iterations). At T_obs = 1 s the published 2D grid (267 mu2 "
          "values) costs ~1e11 RM per estimate, ~190× CSB-1D.\n")

    # ---- Part D: differences and conclusion ---------------------------------
    w("## Differences from Socheleau's setup\n")
    w("- **Signal**: OCDM (16 chirps + 4-zero guard per block); the cycle "
      "period is the OCDM block, Ts = P/fs = 5 µs (P = 20 samples), not the "
      "PSK/QAM symbol period of the paper.")
    w("- **Sampling**: we use the loop's fs = 4 MHz stream. Our "
      "continuous-time OCDM occupies about ±1.1·fs, so x itself, and |r|² "
      "more so, are aliased at fs; Socheleau's condition fs ≥ 4B (≈ 4.4·fs "
      "here) is not met. The fundamental cyclic line changes by 0.2 %; "
      "folded harmonics add spurious lines at −19a and +21a. 5·fs check "
      "above: at equal noise density no significant cost at the WP, up "
      "to ~13 % at 12 dB, M = 10.")
    w("- **SNR definition**: the repo's σ_D²/P_n (noise counted in a band of "
      "fs, WP = 4 dB for 10 % BPSK symbol errors), not the paper's; no "
      "conversion attempted. Our numbers cannot be read off his Fig. 6 "
      "directly; eq. (24) is given for orientation only.")
    w("- **Channel**: single path, constant Doppler (Part B static case); "
      "no multipath, no motion, no time-varying channel.")
    w("- **Observation length**: T_obs = 6 / 24 / 60 ms (M N_c) to match the "
      "loop's memory, plus the 1 s reference (CSB-1D only); the paper uses "
      "1 s windows.")
    w("- **Variants**: CSB-1D (mu2 = 0) and the window-centre CSB-2D "
      "estimate are ours; the published estimator is CSB-2D (start).\n")
    w("## Conclusion\n")
    w("At constant Doppler and the same observation window, CSB is the more "
      "accurate estimator: 1.9× / 8× / 19× lower RMSE than the specified "
      "loop (N_seg = 2048, g = 2/(1 + M)) at the WP for M = 1 / 4 / 10, at "
      "every SNR from −4 to 16 dB, because it uses the whole window "
      "coherently. Reported at the window centre, CSB-2D is as accurate as "
      "CSB-1D. Most of the gap is coherence length: our detector with "
      "N_seg up to L/2, as a one-block refinement from a locked state, "
      "comes within 1.1–1.25× of CSB-1D, and the remaining gap is in our "
      "cost function, not the discriminator. CSB costs 6–20× more real "
      "multiplications per second of signal than the loop or the "
      "refinement (CSB-2D at 1 s: far more). CSB has outliers only at "
      "M = 1 and −4 dB; the loops never lost lock. The comparison is of "
      "steady-state accuracy: CSB searches from scratch, the loop relies on "
      "the Step 8 acquisition. Open: the fs-stream aliasing / SNR-band "
      "mismatch (to the advisor), the specified loop 5–12 % above its "
      "prediction, the motion scenario (next step).\n")
    (RES / q).mkdir(exist_ok=True)
    name = RES / q / "csb_static.md"
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")
    print(f"5 fs check: {sum(1 for f in flags if f[-1])} of {len(flags)} "
          "rows flagged")


if __name__ == "__main__":
    main()
