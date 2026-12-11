"""
Step 8, final-stage bandwidth for the Socheleau accelerations (Yogev,
11.12). New file; earlier scripts unchanged.

First-order loop on a ramp (slope beta per update, detector noise
sigma = sigma_e/K_d per update):  RMSE^2 = (beta/g)^2 + sigma^2 g/(2 - g);
approximately optimal g* = (4 beta^2/sigma^2)^(1/3); here the exact
optimum is found on a grid of g in (0, 2).

512 (1st, p 0.9) -> 1024 (1st, p 0.9) -> final stage, time + lock with
indicator 2 (Yogev: indicator 2 from now on), on the 40 Part C profiles
(same seeds and blocks), noiseless and WP:
  a   first order, p = 0.8 (fixed design: minimises the mean RMSE^2 over
      |acc| ~ U[0, 1] at the WP; g = 0.201)
  b   first order, oracle p* per profile and SNR (uses the true |acc|)
  c   second order, critically damped, the B_L of (a), b_hat from the slope
Low-cost gear-shift, N_c = 48000: 512 (M 1) -> 1024 (M 1) -> 4096 (M 4):
  LC-a first order, p = 0 (g = 1: per 48 ms update the slope is as large as
       the detector noise, the optimum is g ~ 1; the fixed-design optimum
       g = 1.07 predicts the same RMSE to 3 digits)
  LC-c second order, critically damped, B_L = 1 (that of g = 1)

Output: results/gearshift3.md, raw results/gearshift3_raw/.
Usage: .venv\\Scripts\\python.exe study_gearshift3.py [--quick] [--resume]
       [--procs 4] [--budget 430] [--report]
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

import study_gearshift as sg
import study_gearshift2 as s2
from ocdm_doppler import loop_filters as lf
from ocdm_doppler.cbsfs_dc import cost_function_dc
from ocdm_doppler.channel import single_path
from ocdm_doppler.gearshift import TimeLock
from ocdm_doppler.gearshift2 import Stage2, GearConfig2, run_gearshift2
from ocdm_doppler.waveforms import OCDMWaveform

ROOT = Path(__file__).parent
RES = ROOT / "results"
P = 20
SNRS = sg.SNRS
SNR_S = s2.SNR_S
GGRID = np.linspace(1e-3, 1.999, 19981)


def sek(nc, ns, snr):
    return sg.SEK[nc, ns, snr]


def g_opt(beta, sigma):
    """Exact first-order optimum of (beta/g)^2 + sigma^2 g/(2 - g)."""
    f = (beta / GGRID) ** 2 + sigma ** 2 * GGRID / (2 - GGRID)
    return float(GGRID[int(np.argmin(f))])


def acq(nc, M=1):
    return [Stage2(512, .9, 1, K_d0=sg.kd(nc, 512), M=M),
            Stage2(1024, .9, 1, K_d0=sg.kd(nc, 1024), M=M)]


def configs_24(acc):
    T = 24000 / 4e6
    beta = abs(acc) / 1500 * T
    K = sg.kd(24000, 2048)
    out = [GearConfig2(acq(24000) + [Stage2(2048, 0.8, 1, K_d0=K)],
                       TimeLock(), "avg", label="(a) 1st p=0.8")]
    for snr, tag in ((4.0, "WP"), (float("inf"), "noiseless")):
        g = g_opt(beta, sek(24000, 2048, snr))
        out.append(GearConfig2(acq(24000) + [Stage2(2048, 1 - g, 1,
                                                    K_d0=K)],
                               TimeLock(), "avg",
                               label=f"(b) 1st oracle p* [{tag}]"))
    out.append(GearConfig2(acq(24000) + [Stage2(2048, 0.8, 2, K_d0=K)],
                           TimeLock(), "avg", b_init="slope",
                           label="(c) 2nd cd, B_L of p=0.8"))
    return out


def configs_48():
    K = sg.kd(48000, 4096)
    return [GearConfig2(acq(48000) + [Stage2(4096, 0.0, 1, K_d0=K, M=4)],
                        TimeLock(), "avg", label="LC (a) 1st p=0"),
            GearConfig2(acq(48000) + [Stage2(4096, 0.0, 2, K_d0=K, M=4)],
                        TimeLock(), "avg", b_init="slope",
                        label="LC (c) 2nd cd, B_L = 1")]


def _task(args):
    f, i, n24, n48 = args
    if Path(f).exists():
        return f, 0.0
    t0 = time.time()
    v0, acc, prof = sg.profile_c(i)
    a0 = float(prof.a(0.0))
    kw = dict(snrs=SNRS, det=cost_function_dc, seed=2000 + i, a_hat0=0.0)
    r = run_gearshift2(sg.base(a0), OCDMWaveform(), single_path(sg.base(a0)),
                       prof, configs_24(acc), n24, **kw)
    r2 = run_gearshift2(sg.base(a0), OCDMWaveform(),
                        single_path(sg.base(a0)), prof, configs_48(), n48,
                        N_c=48000, **kw)
    d = s2.pack2(r)
    d.update({f"lc_{k}": v for k, v in s2.pack2(r2).items()})
    d.update(v0=v0, acc=acc)
    np.savez(f, **d)
    return f, time.time() - t0


# ---------------------------------------------------------------------------
def predictions(cfg, acc, snr, nc, dt_blk, t_final):
    """Linear-model predictions for one run: RMSE (steady state over the
    last 1 s), strict-lock tolerance and lag, time to strict lock."""
    st = cfg.stages[-1]
    M = int(getattr(st, "M", 1))
    T = dt_blk * M
    beta = abs(acc) / 1500 * T
    sig = sek(nc, st.N_seg, snr)
    g1, g2 = st.gains()
    BL = lf.B_L(g1, g2)
    noise = sig * math.sqrt(BL)
    if st.order == 1:
        lag = beta / g1
        rmse = math.sqrt(lag ** 2 + noise ** 2)
        # the error has to move from the 1024 stage's lag to the final lag
        jump = abs(beta * (1 / g1) - abs(acc) / 1500 * dt_blk / 0.1)
        r = abs(1 - g1)
    else:
        lag = 0.0
        rmse = noise
        jump = abs(acc) / 1500 * dt_blk / 0.1     # the 1024 stage's lag
        r = float(np.max(np.abs(lf.closed_loop_poles(g1, g2))))
    tol = 5 * noise
    n = (math.log(jump / tol) / -math.log(r) if jump > tol and 0 < r < 1
         else 0.0)
    return dict(rmse=rmse, lag=lag, noise=noise,
                t_lock=t_final + n * T if np.isfinite(t_final) else np.nan)


def report(raw, n_prof, out):
    rows = []
    zs = {}
    for i in range(n_prof):
        z = np.load(raw / f"G_p{i}.npz")
        zs[i] = z
        acc = float(z["acc"])
        groups = ((configs_24(acc), "", 24000, .006),
                  (configs_48(), "lc_", 48000, .012))
        for grp, pre, nc, dt in groups:
            for m, cfg in enumerate(grp):
                for s, snr in enumerate(SNRS):
                    if "[WP]" in cfg.label and snr != 4.0:
                        continue
                    if "[noiseless]" in cfg.label and snr == 4.0:
                        continue
                    lab = cfg.label.replace(" [WP]", "").replace(
                        " [noiseless]", "")
                    eps = z[pre + "a_hat"][m, s, :-1] - z[pre + "a_bar"]
                    stg = z[pre + "stage"][m, s]
                    a = s2.analyse_motion([dict(
                        label=lab, cfg=cfg, snr=snr, prof=i, nc=nc, dt=dt,
                        dt_upd=dt, acc=acc, v0=float(z["v0"]), eps=eps,
                        stage=stg)])[0]
                    pr = predictions(cfg, acc, snr, nc, dt, a["t_final"])
                    a.update(pred_rmse=pr["rmse"], pred_t=pr["t_lock"],
                             p_final=cfg.stages[-1].pole, nc=nc)
                    rows.append(a)
    labels = []
    for r in rows:
        if r["label"] not in labels:
            labels.append(r["label"])
    L = ["# Final-stage bandwidth for the Socheleau accelerations", "",
         "Generated by `study_gearshift3.py`. Schedule 512 (1st, p 0.9) → "
         "1024 (1st, p 0.9) → final stage, time + lock with indicator 2, "
         "the 40 Part C profiles (same seeds and blocks), noiseless and WP. "
         "Captured: |ε| < h/4; strictly locked: |ε − ε_lag| < 5·σ·√B_L "
         "(ε_lag = −β/g for a first-order final stage, 0 for second order), "
         "both over the last 0.3 s and held to the end (as in "
         "`results/gearshift2.md`). RMSE over the last 1 s of the captured "
         "runs.", "",
         "**Linear-model predictions** (per run, medians shown): steady "
         "RMSE = √((β/g)² + σ²·B_L) for first order, σ·√B_L for second "
         "order (σ = σ_e/K_d of the final stage at that SNR, "
         "`results/cost_accuracy.csv`; β = |acc|/1500 × the update "
         "interval). Time to strict lock = the measured entry into the "
         "final stage + the time for the lag change at the switch (from "
         "the 1024 stage's β/0.1 to the final stage's lag) to decay to the "
         "tolerance: ln(jump/tol)/(−ln r) updates, r = the slowest "
         "closed-loop pole.", "",
         "Design: (a) p = 0.8 minimises the mean RMSE² over |acc| ~ U[0, 1] "
         "at the WP (g = 0.201); (b) oracle: the exact per-profile optimum "
         "of the formula for that SNR (it knows |acc|); (c) critically "
         "damped second order with the B_L of (a) (g1 = 0.158, g2 = "
         "0.0068). Low-cost (48 ms updates): the optimum is g ≈ 1 (p ≈ 0) — "
         "per update the slope (8e-6 … 3.2e-5) is as large as the detector "
         "noise (1.55e-5 at the WP), so the loop cannot average; LC (a) "
         "uses p = 0, LC (c) the critically damped design with B_L = 1 "
         "(double pole 0.52).", "",
         "| configuration | SNR | captured | strict lock | time to strict "
         "lock [s]: median | predicted (median) | RMSE last 1 s: median "
         "(90 %) | predicted: median | final pole p (median) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        for snr in SNRS:
            rr = [r for r in rows if r["label"] == lab and r["snr"] == snr]
            if not rr:
                continue
            ts = [r["t_strict"] for r in rr if r["strict"]]
            tp = [r["pred_t"] for r in rr if r["strict"] and
                  np.isfinite(r["pred_t"])]
            rm = np.array([r["rmse"] for r in rr if np.isfinite(r["rmse"])])
            prm = [r["pred_rmse"] for r in rr if r["capt"]]
            L.append(f"| {lab} | {SNR_S[snr]} | "
                     f"{sum(r['capt'] for r in rr)}/{len(rr)} | "
                     f"{sum(r['strict'] for r in rr)}/{len(rr)} | "
                     + (f"{np.median(ts):.2f}" if ts else "–") + " | "
                     + (f"{np.median(tp):.2f}" if tp else "–") + " | "
                     + (f"{np.median(rm):.2e} ({np.percentile(rm, 90):.2e})"
                        if rm.size else "–") + " | "
                     + (f"{np.median(prm):.2e}" if prm else "–") + " | "
                     f"{np.median([r['p_final'] for r in rr]):.3f} |")
    L.append("")
    # reference: the p = 0.99 designs of Part C / the hybrid follow-up
    L += ["Reference (same profiles and blocks, `results/gearshift2.md`): "
          "first-order 3-stage with p = 0.99, indicator 2: strict lock "
          "26/40 (noiseless) / 40/40 (WP), RMSE last 1 s 1.9e-4 / 1.8e-4; "
          "hybrid (second order, B_L of p = 0.99, b̂ from the slope), "
          "indicator 2: 4/40 / 2/40, 3.0e-5 / 9.2e-5; low-cost single stage "
          "p = 0.92 (M = 4): captured 33/40, RMSE 1.6e-4.", ""]
    # RMSE vs |acc| for (a), (b), (c) at the WP
    L += ["### RMSE (last 1 s) vs |acc| at the WP, measured / predicted "
          "(median per |acc| bin)", "",
          "| configuration | |acc| < 0.33 | 0.33–0.67 | > 0.67 |",
          "|---|---|---|---|"]
    for lab in labels:
        rr = [r for r in rows if r["label"] == lab and r["snr"] == 4.0 and
              np.isfinite(r["rmse"])]
        cells = []
        for lo, hi in ((0, .33), (.33, .67), (.67, 1.01)):
            x = [r for r in rr if lo <= abs(r["acc"]) < hi]
            cells.append(f"{np.median([r['rmse'] for r in x]):.1e} / "
                         f"{np.median([r['pred_rmse'] for r in x]):.1e} "
                         f"(n={len(x)})" if x else "–")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("")
    (out / "gearshift3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget", type=float, default=430.0)
    args = ap.parse_args()
    q = args.quick
    t0 = time.time()
    out = RES / ("quick" if q else "")
    raw = out / "gearshift3_raw"
    raw.mkdir(parents=True, exist_ok=True)
    n_prof = 3 if q else 40
    n24, n48 = (60, 30) if q else (500, 250)
    if not args.report:
        if not args.resume:
            for f in raw.glob("G_*.npz"):
                f.unlink()
        tasks = [(str(raw / f"G_p{i}.npz"), i, n24, n48)
                 for i in range(n_prof)]
        if not sg.run_waves(_task, tasks, args.procs, t0, args.budget, "G"):
            return
    report(raw, n_prof, out)
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
