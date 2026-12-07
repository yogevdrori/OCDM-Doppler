"""
Step 8, Part A checks (ocdm_doppler/gearshift.py). DC-removed detector,
Delta = {0}, OCDM single path.

1. One-stage schedules reproduce loop_wf2.run_loop_det bit for bit (first-
   and second-order stage, constant and ramp Doppler, noiseless and 4 dB).
2. K_d0(N_seg) for N_c in {24000, 48000} x N_seg in {512, 1024, 2048, 4096}
   (noiseless, open loop, a_hat = a +/- 0.02 P/N_seg), vs the analytic
   2(4 - pi) N_seg/P_samp -> results/gearshift_kd0.json.
3. Large Doppler: noiseless open-loop S-curves at N_seg = 512, N_c = 24000
   for a_true = 1.0001542e-2 and 2.0001542e-2 (a N_c = 240.04 / 480.04: the
   exact 1e-2 / 2e-2 give integer shifts), against a = 5.1542e-4.
4. Lock indicators on known cases, noiseless and at the WP, for a
   512-sample stage (p = 0.9) and a 2048-sample stage (p = 0.99), W = n95:
   open loop at fixed offsets (in units of the capture half-width
   h = P/N_seg): 0 (locked), +/-1/16 (the default eta point of a 512 -> 2048
   schedule), +/-0.25, 0.5, 0.75 (pulling in), +/-1.25, 1.5, 2, 3 (outside
   the main lobe); and closed loop in lock (the runner's own indicators).
5. Timing of the runner for the Part B / C estimate.

Output: results/gearshift_partA.md, results/gearshift_kd0.json,
raw results/gearshift_raw/. Usage: .venv\\Scripts\\python.exe
verify_gearshift.py [--quick] [--procs 3]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import preset_noisy_22jan
from ocdm_doppler import loop_filters as lf
from ocdm_doppler.cbsfs_dc import cost_function_dc
from ocdm_doppler.channel import single_path
from ocdm_doppler.doppler_profile import ConstantDoppler, RampDoppler
from ocdm_doppler.gearshift import (Stage, GearConfig, TimeOnly, TimeLock,
                                    run_gearshift, kd0_analytic)
from ocdm_doppler.loop_wf2 import run_loop_det, open_loop_det
from ocdm_doppler.waveforms import OCDMWaveform

ROOT = Path(__file__).parent
RES = ROOT / "results"
P = 20
A0 = 5.1542e-4
SNRS = (float("inf"), 4.0)
NSEGS = (512, 1024, 2048, 4096)
OFFS_H = (0.0, 1 / 16, -1 / 16, 0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.25,
          -1.25, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0)
LINES: list[str] = []
FAILS: list[str] = []


def log(s=""):
    print(s, flush=True)
    LINES.append(s)


def check(name, ok, detail):
    log(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def base(a=A0):
    return preset_noisy_22jan(float("inf")).with_(cbsfs_deltas=(0,),
                                                  a_true=a)


def snr_s(x):
    return "∞" if np.isinf(x) else f"{x:g} (WP)"


# ---------------------------------------------------------------------------
def check1(q):
    log("## 1. One-stage schedule vs run_loop_det")
    nb = 20 if q else 60
    for pname, prof in (("constant", ConstantDoppler(A0)),
                        ("ramp", RampDoppler(A0, 5.4e-5))):
        K = kd0_analytic(2048, P)
        st1, st2 = Stage(2048, 0.99, 1, K_d0=K), Stage(2048, 0.95, 2, K_d0=K)
        cfgs = [GearConfig([st1], TimeLock()), GearConfig([st2], TimeOnly())]
        g1a, _ = st1.gains()
        g1b, g2b = st2.gains()
        filt = [lf.make_filter(g1a, 0.0, K, a_hat0=A0 - 2e-4),
                lf.make_filter(g1b, g2b, K, a_hat0=A0 - 2e-4, b_hat0=0.0)]
        r_old = run_loop_det(base(), OCDMWaveform(), single_path(base()), prof,
                             filt, nb, snrs=SNRS, N_seg=2048,
                             dets=cost_function_dc, seed=1000)
        r_new = run_gearshift(base(), OCDMWaveform(), single_path(base()),
                              prof, cfgs, nb, snrs=SNRS, det=cost_function_dc,
                              seed=1000, a_hat0=A0 - 2e-4)
        d = max(float(np.max(np.abs(r_new.a_hat - r_old.a_hat))),
                float(np.max(np.abs(r_new.e - r_old.e))),
                float(np.nanmax(np.abs(r_new.b_hat[1] - r_old.b_hat[1]))))
        check(f"one-stage gearshift == run_loop_det, {pname}", d == 0.0,
              f"max |diff| (a_hat, e, b_hat) = {d:.1e} ({nb} blocks, 1st- and "
              "2nd-order stage, noiseless + 4 dB)")
    log()


# ---------------------------------------------------------------------------
def _kd_task(args):
    nc, ns, n = args
    d = 0.02 * P / ns
    e = open_loop_det(base(), OCDMWaveform(), single_path(base()),
                      ConstantDoppler(A0), A0 + np.array([-d, 0.0, d]), n,
                      snrs=(float("inf"),), dets=(cost_function_dc,),
                      N_c=nc, N_seg=ns, seed=1000)[0, 0]
    K = (e[:, 0] - e[:, 2]) / (2 * d)
    return nc, ns, float(K.mean()), float(K.std(ddof=1) / math.sqrt(K.size))


def _scurve_task(args):
    a, n = args
    h = P / 512
    offs = np.linspace(-1.5, 1.5, 121) * h
    e, = open_loop_det(base(a), OCDMWaveform(), single_path(base(a)),
                       ConstantDoppler(a), a + offs, n,
                       snrs=(float("inf"),), dets=(cost_function_dc,),
                       N_c=24000, N_seg=512, seed=1001)
    return a, offs, e[0]                         # [block, offset]


def _ind_task(args):
    """Open-loop e and L at fixed offsets, both SNRs: chunk of blocks."""
    f, ns, start, n = args
    if Path(f).exists():
        return f
    from ocdm_doppler import cbsfs   # noqa
    from ocdm_doppler import discriminator as disc
    from ocdm_doppler.channel import rx_block
    from ocdm_doppler.loop_wf import _noise_amp, _block_noise
    from ocdm_doppler.wf_params import detector_params
    p = base()
    ws = OCDMWaveform().signal(p, 1000)
    dp = detector_params(p, ws.P_samp)
    h = P / ns
    ah = A0 + np.array(OFFS_H) * h
    ap = disc.predicted_alpha(ah, dp, 1)
    delta = 0.25 / ns
    al = np.concatenate([ap + delta, ap - delta])
    amp = _noise_amp(p, SNRS)
    E = np.empty((len(SNRS), n, len(OFFS_H)))
    Lv = np.empty_like(E)
    for i in range(n):
        b = start + i
        y0 = rx_block(ws, single_path(p), p, 24000, ConstantDoppler(A0),
                      start_sample=b * 24000)
        w = _block_noise(1000, b, 24000)
        for s in range(len(SNRS)):
            y = y0 if amp[s] == 0 else y0 + amp[s] * w
            c = cost_function_dc(y, al, dp, N_seg=ns)
            E[s, i] = disc.error_from_costs(c[:ah.size], c[ah.size:])
            Lv[s, i] = c[:ah.size] + c[ah.size:]
    np.savez(f, e=E, L=Lv)
    return f


def _cl_task(args):
    f, ns, pole, n = args
    if Path(f).exists():
        return f
    cfg = GearConfig([Stage(ns, pole, 1)], TimeLock())
    r = run_gearshift(base(), OCDMWaveform(), single_path(base()),
                      ConstantDoppler(A0), [cfg], n, snrs=SNRS,
                      det=cost_function_dc, seed=1002, a_hat0=A0)
    np.savez(f, rho=r.rho[0], lratio=r.lratio[0], avg=r.avg[0],
             dec=r.decision[0], ind2=r.ind2[0], e=r.e[0])
    return f


def windows(x, W):
    """Sliding windows (stride 1) of a 1-D series: [n - W + 1, W]."""
    return np.lib.stride_tricks.sliding_window_view(x, W)


def check_indicators(q, raw, procs):
    log("## 4. Lock indicators on known cases")
    cases = ((512, 0.9, 400 if q else 1200), (2048, 0.99, 600 if q else 3000))
    tasks, cl = [], []
    for ns, pole, n in cases:
        ch = 100 if q else 300
        for s in range(0, n, ch):
            tasks.append((str(raw / f"ind_{ns}_{s}.npz"), ns, s, min(ch,
                                                                     n - s)))
        cl.append((str(raw / f"cl_{ns}.npz"), ns, pole, n))
    with Pool(procs) as pool:
        pool.map(_ind_task, tasks + [])
        pool.map(_cl_task, cl)
    log("Thresholds: ρ ≥ 0.3 (indicator 1), |EMA(e)| < η (indicator 2; η = "
        "K_d0 × a quarter of the next stage's capture half-width; here: "
        "512-stage of a 512 → 2048 schedule, 2048-stage as the last stage), "
        "windowed L / L_ref ≥ κ = 0.5 (indicator 3). L_ref here = the "
        "maximum windowed mean of L at offset 0 (what the running maximum "
        "reaches in lock). Windows of W = n95 blocks, stride 1 (so the "
        "fractions are over overlapping windows).")
    log()
    for ns, pole, n in cases:
        st = Stage(ns, pole, 1)
        W = st.window()
        g = 1 - pole
        K = kd0_analytic(ns, P)
        nxt = 2048 if ns == 512 else ns
        eta = K * 0.25 * P / nxt
        fs = sorted(raw.glob(f"ind_{ns}_*.npz"),
                    key=lambda x: int(x.stem.split("_")[-1]))
        E = np.concatenate([np.load(f)["e"] for f in fs], axis=1)
        Lv = np.concatenate([np.load(f)["L"] for f in fs], axis=1)
        log(f"### N_seg = {ns} (stage pole {pole}, W = n95 = {W} blocks, "
            f"{E.shape[1]} blocks; h = P/N_seg = {P / ns:.2e}; η = {eta:.3f})")
        log()
        log("| SNR | offset / h | case | ρ: 5 / 50 / 95 % | L/L_ref: 5 / 50 "
            "/ 95 % | mean e | ind 1 | ind 2 | ind 3 | lock (1&3) | lock "
            "(2&3) |")
        log("|---|---|---|---|---|---|---|---|---|---|---|")
        for s, snr in enumerate(SNRS):
            Lref = windows(Lv[s, :, 0], W).mean(1).max()
            for j, o in enumerate(OFFS_H):
                if o < 0 and abs(o) not in (0.25, 1.5):   # keep the table short
                    continue
                e = E[s, :, j]
                sg = np.sign(windows(e, W))
                rho = (sg[:, 1:] != sg[:, :-1]).mean(1)
                lr = windows(Lv[s, :, j], W).mean(1) / Lref
                ema = np.empty_like(e)
                acc = e[0]
                for t, x in enumerate(e):
                    acc = (1 - g) * acc + g * x
                    ema[t] = acc
                ema = ema[W - 1:]
                i1, i2, i3 = rho >= 0.3, np.abs(ema) < eta, lr >= 0.5
                case = ("locked" if o == 0 else "pulling in" if abs(o) < 1
                        else "outside")
                pr = np.percentile(rho, [5, 50, 95])
                pl = np.percentile(lr, [5, 50, 95])
                log(f"| {snr_s(snr)} | {o:+.3g} | {case} | "
                    f"{pr[0]:.2f} / {pr[1]:.2f} / {pr[2]:.2f} | "
                    f"{pl[0]:.2f} / {pl[1]:.2f} / {pl[2]:.2f} | "
                    f"{e.mean():+.3f} | {i1.mean():.0%} | {i2.mean():.0%} | "
                    f"{i3.mean():.0%} | {(i1 & i3).mean():.0%} | "
                    f"{(i2 & i3).mean():.0%} |")
        z = np.load(raw / f"cl_{ns}.npz")
        log()
        log(f"Closed loop in lock (one stage, a_hat0 = a, {n} blocks, the "
            "runner's own indicators incl. the running-max L_ref), fraction "
            "of blocks after the first W:")
        log()
        log("| SNR | ρ 5 / 50 / 95 % | L/L_ref 5 / 50 / 95 % | ind 2 | lock "
            "(1&3) = miss rate⁻¹ |")
        log("|---|---|---|---|---|")
        for s, snr in enumerate(SNRS):
            rho = z["rho"][s, W:]
            lr = z["lratio"][s, W:]
            pr = np.percentile(rho, [5, 50, 95])
            pl = np.percentile(lr, [5, 50, 95])
            log(f"| {snr_s(snr)} | {pr[0]:.2f} / {pr[1]:.2f} / {pr[2]:.2f} | "
                f"{pl[0]:.2f} / {pl[1]:.2f} / {pl[2]:.2f} | "
                f"{z['ind2'][s, W:].mean():.0%} | "
                f"{z['dec'][s, W:].mean():.0%} |")
        log()


# ---------------------------------------------------------------------------
def timing():
    log("## 5. Runner timing (for the Part B / C estimate)")
    K = {n: kd0_analytic(n, P) for n in NSEGS}

    def st(n, p, o=1):
        return Stage(n, p, o, K_d0=K[n])
    cfgB = [GearConfig([st(2048, .99)]), GearConfig([st(4096, .99)])]
    for sched in ([512, 2048], [512, 1024, 2048]):
        stages = [st(n, .9) for n in sched[:-1]] + [st(sched[-1], .99)]
        cfgB += [GearConfig(stages, TimeOnly()),
                 GearConfig(stages, TimeLock(), "rho"),
                 GearConfig(stages, TimeLock(), "avg")]
    t0 = time.time()
    run_gearshift(base(), OCDMWaveform(), single_path(base()),
                  ConstantDoppler(8e-3), cfgB, 30, snrs=SNRS,
                  det=cost_function_dc, seed=1000)
    tB = (time.time() - t0) / 30
    t0 = time.time()
    run_gearshift(base(), OCDMWaveform(), single_path(base()),
                  ConstantDoppler(8e-3), [GearConfig([st(4096, .99)])], 10,
                  snrs=SNRS, N_c=48000, M=4, det=cost_function_dc, seed=1000)
    tM = (time.time() - t0) / 10
    log(f"- Part B set (8 configurations x 2 SNRs, N_c = 24000): "
        f"{tB * 1e3:.0f} ms per block (one process)")
    log(f"- low-cost design (N_c = 48000, M = 4), 1 configuration x 2 SNRs: "
        f"{tM * 1e3:.0f} ms per update")
    log()
    return tB, tM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=3)
    args = ap.parse_args()
    q = args.quick
    t0 = time.time()
    raw = RES / ("quick" if q else "") / "gearshift_raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in raw.glob("*.npz"):
        f.unlink()
    log("# Step 8, Part A: gear-shift schedule, lock indicators, runner")
    log()
    log("Generated by `verify_gearshift.py`" + (" --quick" if q else "")
        + ". DC-removed detector, Δ = {0}, OCDM single path.")
    log()
    check1(q)

    log("## 2. K_d0(N_seg) (noiseless, open loop, â = a ± 0.02·P/N_seg)")
    nb = 8 if q else 40
    tasks = [(nc, ns, nb) for nc in (24000, 48000) for ns in NSEGS
             if nc >= 4 * ns]
    with Pool(args.procs) as pool:
        kd = pool.map(_kd_task, tasks)
    log()
    log("| N_c | N_seg | K_d0 measured ± se | analytic 2(4−π)·N_seg/P | ratio |")
    log("|---|---|---|---|---|")
    table = {}
    for nc, ns, K, se in kd:
        Ka = kd0_analytic(ns, P)
        table[f"{nc}_{ns}"] = K
        log(f"| {nc} | {ns} | {K:.2f} ± {se:.2f} | {Ka:.2f} | {K / Ka:.4f} |")
    worst = max(abs(K / kd0_analytic(ns, P) - 1) for _, ns, K, _ in kd)
    check("K_d0 measured vs analytic", worst < 0.01,
          f"max relative difference {worst:.2%}")
    (RES / ("quick" if q else "") / "gearshift_kd0.json").write_text(
        json.dumps(table, indent=1))
    log()

    log("## 3. Large Doppler: noiseless S-curves at N_seg = 512, N_c = 24000")
    with Pool(args.procs) as pool:
        sc = pool.map(_scurve_task, [(a, 2 if q else 8) for a in
                                     (A0, 1.0001542e-2, 2.0001542e-2)])
    ref = sc[0][2].mean(0)
    log()
    log("| a_true | a·N_c | zero crossing (â − a) | slope at 0 / K_d0(512) | "
        "pull-in (− / +) | max \\|S − S(5.15e-4)\\| |")
    log("|---|---|---|---|---|---|")
    Ka = kd0_analytic(512, P)
    for a, offs, e in sc:
        m = e.mean(0)
        k0 = int(np.argmin(np.abs(offs)))
        sel = np.abs(offs) <= 0.2 * P / 512
        slope = -np.polyfit(offs[sel], m[sel], 1)[0]
        zi = np.flatnonzero((m[:-1] > 0) & (m[1:] <= 0) &
                            (np.abs(offs[:-1]) < 0.5 * P / 512))
        z = (offs[zi[0]] + (offs[zi[0] + 1] - offs[zi[0]]) * m[zi[0]]
             / (m[zi[0]] - m[zi[0] + 1])) if zi.size else float("nan")
        up = offs[(offs > 0) & (m >= 0)]
        dn = offs[(offs < 0) & (m <= 0)]
        pin = (dn.max() if dn.size else np.nan, up.min() if up.size
               else np.nan)
        log(f"| {a:.7g} | {a * 24000:.2f} | {z:+.2e} | {slope / Ka:.4f} | "
            f"{pin[0]:+.4f} / {pin[1]:+.4f} | {np.max(np.abs(m - ref)):.3f} |")
        if a > 1e-3:
            check(f"S-curve at a = {a:.3g} centred and with the expected slope",
                  abs(z) < 2e-4 and abs(slope / Ka - 1) < 0.05,
                  f"zero at {z:+.2e} (h = {P / 512:.2e}), slope ratio "
                  f"{slope / Ka:.4f}")
    log()
    check_indicators(q, raw, args.procs)
    tB, tM = timing()
    log(f"SUMMARY: {len(FAILS)} failed"
        + (f" ({', '.join(FAILS)})" if FAILS else " -- all checks passed")
        + f"  [{time.time() - t0:.0f}s]")
    out = RES / ("quick" if q else "")
    (out / "gearshift_partA.md").write_text("\n".join(LINES) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
