"""
Step 15 Part C: draw every Letter figure from the CSVs in
results/figures/letter/ (written by export_letter_data.py) -> PDF (vector)
and PNG preview, IEEE single column (3.5 x 2.6 in), text >= 7 pt.

One colour + marker + line style per method, the same in every figure.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = Path(__file__).parent / "results" / "figures" / "letter"
W, H = 3.5, 2.6
P, NS, NSS, L = 20, 6144, 1536, 20000
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "font.family": "serif",
                     "axes.linewidth": 0.6, "lines.linewidth": 1.0,
                     "lines.markersize": 4, "pdf.fonttype": 42})
STY = {
    "el": ("C0", "o", "-", "EL loop"),
    "ls": ("C1", "s", "-", "LS-phase loop"),
    "hy": ("C2", "D", "-", "Hybrid LS/EL"),
    "pp": ("C4", "v", "-.", "Pipeline, K = 5"),
    "csb": ("C3", "^", "--", "CSB-2D"),
    "csb_hold_blk": ("C5", "x", "--", "CSB-2D, block budget"),
    "csb_hold_pipe": ("C5", "+", ":", "CSB-2D, pipeline budget"),
    "j": ("C7", "P", ":", "EL on J"),
}
F2 = ("el", "ls", "hy", "pp", "csb", "j")
INF_X = 24.0


def rd(name):
    with open(D / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(D / f"{name}.pdf")
    fig.savefig(D / f"{name}.png", dpi=300)
    plt.close(fig)


def sx(v):
    return INF_X if v in ("inf", "∞") or not np.isfinite(float(v)) \
        else float(v)


def fig1():
    r = rd("fig1_scurves.csv")
    e = np.array([float(x["eps"]) for x in r]) * 1e3
    cols = {"el": "early_late", "ls": "ls_phase", "j": "el_on_J"}
    labs = {"el": r"Early-late, $N_\mathrm{seg} = 6144$",
            "ls": r"LS phase, $N_s = 1536$",
            "j": r"Early-late on $J$, $L = 20000$"}
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(W, 4.6),
                                 gridspec_kw=dict(height_ratios=(1, 1)))
    for key in ("el", "ls", "j"):
        c, m, ls, _ = STY[key]
        y = np.array([float(x[cols[key]]) for x in r]) * 1e3
        ax.plot(e, y, color=c, ls=ls, marker=m, markevery=10,
                label=labs[key])
        sel = np.abs(e) <= 2.0 + 1e-9
        bx.plot(e[sel], y[sel], color=c, ls=ls, marker=m, markevery=4,
                ms=3.5)
    for a_ in (ax, bx):
        a_.plot(e, e, color="0.6", lw=0.6, ls=(0, (1, 2)))
    for x, t in ((P / NS, r"$P/N_\mathrm{seg}$"), (P / (2 * NSS),
                                                   r"$P/(2N_s)$"),
                 (P / L, r"$P/L$")):
        for sg in (1, -1):
            ax.axvline(sg * x * 1e3, color="0.75", lw=0.5, ls="--")
        ax.text(x * 1e3 + 0.12, -6.9, t, fontsize=7, ha="left",
                va="bottom")
    for x, t in ((P / L, r"$P/L$"), (P / (2 * L), r"$P/(2L)$")):
        for sg in (1, -1):
            bx.axvline(sg * x * 1e3, color="0.75", lw=0.5, ls="--")
        bx.text(x * 1e3 + 0.04, -2.05, t, fontsize=7, ha="left",
                va="bottom")
    ax.set_xlim(-8, 8)
    ax.set_ylim(-7.5, 10.5)
    bx.set_xlim(-2, 2)
    bx.set_ylim(-2.2, 2.2)
    for a_, tag in ((ax, "(a)"), (bx, "(b) zoom")):
        a_.set_xlabel(r"$\varepsilon = a - \hat a$  ($\times 10^{-3}$)")
        a_.set_ylabel(r"$e/K_d$  ($\times 10^{-3}$)")
        a_.text(0.015, 0.97, tag, transform=a_.transAxes, fontsize=7,
                va="top")
    ax.legend(loc="upper center", frameon=False, handlelength=2.2,
              borderaxespad=0.2)
    fig.tight_layout(pad=0.3, h_pad=0.6)
    save(fig, "fig1_scurves")


def fig2():
    r = rd("fig2_snr.csv")
    th = rd("fig2_theory.csv")
    meta = rd("fig2_meta.csv")[0]
    an = float(meta["a_norm"])
    off = 4.89                                  # label - received
    xinf = 19.5

    def rx(v):
        return (xinf if v in ("inf", "∞") or not np.isfinite(float(v))
                else float(v) - off)
    thr = float(meta["threshold_snr_label"]) - off if meta[
        "threshold_snr_label"] else None
    thr_ls = float(meta["threshold_ls"]) - off if meta.get(
        "threshold_ls") else None
    fig, ax = plt.subplots(figsize=(W, H))
    for m in F2:
        rows = [x for x in r if x["method"] == m]
        xs = np.array([rx(x["snr_label"]) for x in rows])
        ys = np.array([float(x["rmse"]) for x in rows])
        o = np.argsort(xs)
        c, mk, ls, lab = STY[m]
        ax.plot(xs[o], ys[o], color=c, marker=mk, ls=ls, label=lab)
    xt = np.array([rx(x["snr_label"]) for x in th])
    o = np.argsort(xt)
    for k, ls, lab in (("early_late", "-", "Theory, EL"),
                       ("ls_phase", "--", "Theory, LS")):
        ax.plot(xt[o], np.array([float(x[k]) for x in th])[o], color="k",
                lw=0.7, ls=ls, label=lab)
    if thr_ls is not None and thr is not None and thr_ls > thr:
        ax.axvspan(thr + 1, thr_ls + 1, color="0.95", lw=0)
    if thr is not None:
        ax.axvspan(-16, thr + 1, color="0.88", lw=0)
        ax.text(-15.5, 2.2e-5, "threshold\nregion", fontsize=7,
                va="bottom")
    wp = 4.0 - off
    ax.axvline(wp, color="0.4", lw=0.6, ls=":")
    ax.text(wp + 0.4, 7e-6, "WP", fontsize=7)
    ax.set_yscale("log")
    ax.set_ylim(6e-6, 3e-2)
    ax.set_xlim(-16, 20.5)
    ax.set_xticks([-15, -10, -5, 0, 5, 10, 15, xinf])
    ax.set_xticklabels(["−15", "−10", "−5", "0", "5", "10", "15", "∞"])
    ax.set_xlabel("received SNR (dB)")
    ax.set_ylabel(r"RMSE of $\hat a$")
    lo, hi = ax.get_ylim()
    ax2 = ax.twinx()
    ax2.set_yscale("log")
    ax2.set_ylim(lo / an, hi / an)
    ax2.set_ylabel(r"RMSE / $|a|$, $|v| = 1$ m/s")
    ax.legend(loc="upper right", frameon=False, ncol=2,
              handlelength=1.8, columnspacing=0.6, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    save(fig, "fig2_error_vs_snr")


def fig3():
    r = rd("fig3_doppler.csv")
    th = rd("fig3_theory.csv")[0]
    for norm, name in ((False, "fig3a_error_vs_doppler"),
                       (True, "fig3b_normalised_error_vs_doppler")):
        fig, ax = plt.subplots(figsize=(W, H))
        for m in F2:
            rows = [x for x in r if x["method"] == m]
            v = np.array([float(x["v"]) for x in rows])
            a = np.array([float(x["a"]) for x in rows])
            y = np.array([float(x["rmse"]) for x in rows])
            c, mk, ls, lab = STY[m]
            ax.plot(v, y / a if norm else y, color=c, marker=mk, ls=ls,
                    label=lab)
        vv = np.array([0.1, 10.0])
        for k, ls, lab in (("early_late", "-", "Theory, EL"),
                           ("ls_phase", "--", "Theory, LS")):
            s = float(th[k])
            ax.plot(vv, s / (vv / 1500) if norm else [s, s], color="k",
                    lw=0.7, ls=ls, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$|v|$ (m/s)")
        ax.set_ylabel(r"RMSE / $|a|$" if norm else r"RMSE of $\hat a$")
        if not norm:
            ax.set_ylim(2e-5, 6e-5)
            ax.set_yticks([2e-5, 3e-5, 4e-5, 5e-5, 6e-5])
            ax.set_yticklabels(["2", "3", "4", "5", "6"])
            ax.minorticks_off()
            ax.set_xscale("log")
            ax.set_ylabel(r"RMSE of $\hat a$  ($\times 10^{-5}$)")
        ax.legend(loc="upper right" if norm else "upper left",
                  frameon=False, ncol=2, fontsize=7, handlelength=2.0,
                  columnspacing=0.8)
        fig.tight_layout(pad=0.3)
        save(fig, name)


def fig4():
    r = rd("fig4_complexity.csv")
    for snr, name in (("WP", "fig4a_error_vs_complexity_wp"),
                      ("-2dB", "fig4b_error_vs_complexity_m2db")):
        fig, ax = plt.subplots(figsize=(W, H))
        for x in r:
            if x["snr"] != snr:
                continue
            c, mk, ls, lab = STY[x["family"]]
            ax.errorbar(float(x["rm_per_sample"]), float(x["rmse"]),
                        yerr=float(x["se"]), color=c, marker=mk, ls="none",
                        ms=5, capsize=2, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("real multiplications per sample")
        ax.set_ylabel(r"RMSE of $\hat a$")
        ax.set_ylim(2e-5, 4e-3)
        ax.legend(loc="upper center", frameon=False, ncol=2,
                  handletextpad=0.3, columnspacing=0.8, borderaxespad=0.2)
        fig.tight_layout(pad=0.3)
        save(fig, name)


def fig5():
    p = D / "fig5_s4.csv"
    if not p.exists():
        return
    r = rd("fig5_s4.csv")
    fam = {"hy2": "hy", "el2": "el", "j1": "j", "csb_hold_blk":
           "csb_hold_blk"}
    fig, ax = plt.subplots(figsize=(W, H))
    for m, key in fam.items():
        for rule, mfc, ls in (("free", "white", "--"), ("frozen", None,
                                                         "-")):
            rows = [x for x in r if x["method"] == m and x["rule"] == rule]
            if not rows:
                continue
            Dd = np.array([float(x["D"]) for x in rows])
            f = np.array([float(x["never"]) for x in rows])
            se = np.array([float(x["se"]) for x in rows])
            c, mk, _, lab = STY[key]
            ax.errorbar(Dd + (0.05 if rule == "frozen" else -0.05), f,
                        yerr=se, color=c, marker=mk, ls=ls, capsize=2,
                        mfc=mfc if mfc else c,
                        label=f"{lab}" + (", freeze rule" if rule == "frozen"
                                          else ""))
    ax.set_xticks([1, 2, 4])
    ax.set_xlabel("dropout length D (s)")
    ax.set_ylabel("fraction never re-locked")
    ax.set_ylim(bottom=-0.01)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    fig.tight_layout(pad=0.3)
    save(fig, "fig5_s4_relock")


def main():
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print(f"figures in {D}")


if __name__ == "__main__":
    main()
