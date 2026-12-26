"""
Step 15 Part C: export the data of the Letter figures to CSV
(results/figures/letter/*.csv) from results/letter_raw/ (study_letter_data),
results/eqc_raw/ (Part B) and results/freeze_raw/ (freeze run).
make_letter_figures.py draws every figure from these CSVs only.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from ocdm_doppler.analytic_sigma import predict as el_sigma
from ocdm_doppler import phase_ff as pf
from report_acoustic_motion import boot_rms
from study_letter_data import NC, NS, NSS, SNRS, VS, C
import report_freeze as rf

RES = Path(__file__).parent / "results"
OUT = RES / "figures" / "letter"
P = 20
SKIP = 5
METHODS = ("el", "ls", "hy", "pp", "csb", "j")


def wcsv(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        wr.writerows(rows)


def _mem(f):
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def fig1(raw):
    ds = [_mem(f) for f in sorted(raw.glob("sc_*.npz"))]
    eps = ds[0]["eps"]
    rows = []
    for i, e in enumerate(eps):
        rows.append([f"{e:.6e}"] + [f"{np.mean(np.concatenate([d[k][:, i] for d in ds])):.6e}"
                                    for k in ("el", "ls", "j")])
    wcsv("fig1_scurves.csv", ["eps", "early_late", "ls_phase", "el_on_J"],
         rows)


def per_snr(ds, si, m):
    ex = [d[m][si, SKIP:] - float(d["a"]) for d in ds]
    r, se = boot_rms([np.nanmean(x ** 2) for x in ex])
    allx = np.abs(np.concatenate(ex))
    return r, se, float(np.mean(allx > P / (4 * NS)))


def fig2(raw):
    ds = [_mem(f) for f in sorted(raw.glob("snr_*.npz"))]
    rows, thr = [], {"el": None, "ls": None}
    for si, snr in enumerate(SNRS):
        for m in METHODS:
            r, se, ol = per_snr(ds, si, m)
            rows.append([snr, snr - 4.89, m, f"{r:.6e}", f"{se:.3e}",
                         f"{ol:.4f}"])
            if m in thr and ol > 0.01 and np.isfinite(snr):
                thr[m] = snr if thr[m] is None else max(thr[m], snr)
    wcsv("fig2_snr.csv", ["snr_label", "snr_rx", "method", "rmse", "se",
                          "outlier_frac"], rows)
    # threshold of a detector: the highest SNR at which its loop has > 1 %
    # outliers (|error| > P/(4 N_seg)); its analytic curve is drawn only
    # above it
    lab = sorted([s for s in SNRS if np.isfinite(s)])
    trows = []
    for s in lab + [None]:
        e = (el_sigma(NC, NS, s) if s is None or thr["el"] is None
             or s > thr["el"] else float("nan"))
        l_ = (pf.sigma(NC, NSS, s, 0.0, "ls") if s is None or thr["ls"] is
              None or s > thr["ls"] else float("nan"))
        trows.append(["inf" if s is None else s,
                      "inf" if s is None else s - 4.89, f"{e:.6e}",
                      f"{l_:.6e}"])
    wcsv("fig2_theory.csv", ["snr_label", "snr_rx", "early_late", "ls_phase"],
         trows)
    wcsv("fig2_meta.csv", ["threshold_snr_label", "threshold_ls",
                           "a_norm", "v_norm", "n_seeds", "n_blocks_scored"],
         [[thr["el"] if thr["el"] is not None else "",
           thr["ls"] if thr["ls"] is not None else "", f"{1.0 / C:.6e}",
           1.0, len(ds), ds[0]["el"].shape[1] - SKIP]])


def fig3(raw):
    rows = []
    for vi, v in enumerate(VS):
        ds = [_mem(f) for f in sorted(raw.glob(f"dopp_v{vi}_*.npz"))]
        if not ds:
            continue
        for m in METHODS:
            r, se, ol = per_snr(ds, 0, m)
            rows.append([v, f"{v / C:.6e}", m, f"{r:.6e}", f"{se:.3e}",
                         f"{ol:.4f}", len(ds)])
    wcsv("fig3_doppler.csv", ["v", "a", "method", "rmse", "se",
                              "outlier_frac", "n_seeds"], rows)
    wcsv("fig3_theory.csv", ["early_late", "ls_phase"],
         [[f"{el_sigma(NC, NS, 4.0):.6e}",
           f"{pf.sigma(NC, NSS, 4.0, 0.0, 'ls'):.6e}"]])


def fig4():
    import report_eqc_motion as rq
    from auv_profiles import VDOTS
    raw = RES / "eqc_raw"
    zs = [z for k in range(len(VDOTS)) for z in rq.load(raw, "S3", 20000, k)]
    c, U, its = rq.costs(zs, 20000)
    rs = rq.score(zs, "S3", U)
    pick = (("el", ("el_1", "el_1g", "el_2")), ("ls", ("ls_1", "ls_1g",
                                                       "ls_2")),
            ("hy", ("hy_1", "hy_1g", "hy_2")), ("pp", ("pp1", "pp2")),
            ("csb", ("csb",)), ("csb_hold_blk", ("csb_blk_hold",)),
            ("csb_hold_pipe", ("csb_pipe_hold",)), ("j", ("j_1",)))
    rows = []
    for fam, cands in pick:
        best = min(cands, key=lambda m: boot_rms(rs[m, 1]["all"])[0])
        for s, lab in ((1, "WP"), (2, "-2dB")):
            r, se = boot_rms(rs[best, s]["all"])
            rows.append([lab, fam, best, f"{c[best]:.2f}", f"{r:.6e}",
                         f"{se:.3e}", rs[best, s]["n"]])
    wcsv("fig4_complexity.csv", ["snr", "family", "method", "rm_per_sample",
                                 "rmse", "se", "n_profiles"], rows)
    wcsv("fig4_meta.csv", ["U_block", "U_pipeline", "csb_cost"],
         [[U["blk"], U["pipe"], f"{c['csb']:.1f}"]])


def fig5():
    import report_eqc_motion as rq
    from study_eqc_motion import DROPS
    rows = []
    zb_all = [rq.load(RES / "eqc_raw", "S4", 20000, k)
              for k in range(len(DROPS))]
    c, U, _ = rq.costs([z for zz in zb_all for z in zz], 20000)  # as Part B
    for k, D in enumerate(DROPS):
        zs = rf.load(RES / "freeze_raw", k)
        for m in ("hy2", "el2", "j1"):
            for fz in ("n", "f"):
                r = rf.s4(zs, f"{m}_{fz}", 1)
                f, se, cnt = rf.frac(r["nev1"])
                rows.append([D, m, "frozen" if fz == "f" else "free",
                             f"{f:.4f}", f"{se:.4f}", cnt, len(r["nev1"])])
        r = rq.s4_score(zb_all[k], U)["csb_blk_hold", 1]
        f, se, cnt = rf.frac(r["nev1"])
        rows.append([D, "csb_hold_blk", "free", f"{f:.4f}", f"{se:.4f}", cnt,
                     len(r["nev1"])])
    wcsv("fig5_s4.csv", ["D", "method", "rule", "never", "se", "count",
                         "n"], rows)


def main():
    raw = RES / "letter_raw"
    fig1(raw)
    fig2(raw)
    fig3(raw)
    fig4()
    fig5()
    print(f"wrote CSVs to {OUT}")


if __name__ == "__main__":
    main()
