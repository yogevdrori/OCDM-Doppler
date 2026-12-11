"""
Step 8 follow-ups (Yogev, 11.12): new files only; study_gearshift.py and
gearshift.py unchanged.

--part check   run_gearshift2 (M = 1, b_init "carry") == run_gearshift bit
               for bit; runner timing.
--part C1      Part C time to lock with two definitions (no new runs):
               captured (|eps| < h/4, as in results/gearshift.md) and
               locked, comparable to Part B: in the final stage and
               |eps - eps_lag| < 5 x the final stage's predicted RMSE to the
               end, eps_lag = -beta_u/g1 for a first-order final stage
               (beta_u = the profile's slope per update), 0 for second order.
--part B2      figures/fig_gearshift_rms_vs_time.png from the Part B runs
               (moving RMS of a_hat - a over 20 blocks) and a per-stage
               table.
--part stair   staircase illustration: 512 -> 1024 -> 2048, time-only, 1500
               blocks per stage, a = 1.2e-2, 3 seeds, noiseless and WP ->
               figures/fig_gearshift_staircase.png; does each stage reach
               its predicted RMS?
--part H       hybrid schedules on the 40 Part C profiles (same seeds and
               blocks as Part C): first-order acquisition stages (p 0.9),
               second-order final stage (Step 6 equal-B_L critically damped
               design of p 0.99), b_hat at the switch from the slope of a_hat
               over the last W updates (and b_hat = 0); lag-tolerant
               indicator 1' (rho_d) vs indicators 1 and 2; low-cost
               gear-shift 512 (M 1) -> 1024 (M 1) -> 4096 (M 4), N_c = 48000.
--part report  writes results/gearshift2.md.

Usage: .venv\\Scripts\\python.exe study_gearshift2.py --part ... [--quick]
       [--resume] [--procs 4] [--budget 330]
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

import study_gearshift as sg
from ocdm_doppler import loop_filters as lf
from ocdm_doppler.cbsfs_dc import cost_function_dc
from ocdm_doppler.channel import single_path
from ocdm_doppler.doppler_profile import ConstantDoppler
from ocdm_doppler.gearshift import (Stage, GearConfig, TimeOnly, TimeLock,
                                    run_gearshift)
from ocdm_doppler.gearshift2 import Stage2, GearConfig2, run_gearshift2
from ocdm_doppler.waveforms import OCDMWaveform

ROOT = Path(__file__).parent
RES = ROOT / "results"
P = 20
SNRS = sg.SNRS
SNR_S = {float("inf"): "∞", 4.0: "WP"}
WIN = 20                                   # moving-RMS window [blocks]


def pred_rms(stage, snr, nc=24000):
    return sg.rmse_pred(stage, snr, nc)


# ---------------------------------------------------------------------------
# configurations
# ---------------------------------------------------------------------------
def hybrid_stages(nc=24000):
    return [Stage2(512, .9, 1, K_d0=sg.kd(nc, 512)),
            Stage2(1024, .9, 1, K_d0=sg.kd(nc, 1024)),
            Stage2(2048, .99, 2, K_d0=sg.kd(nc, 2048))]


def first_stages(nc=24000):
    return [Stage2(512, .9, 1, K_d0=sg.kd(nc, 512)),
            Stage2(1024, .9, 1, K_d0=sg.kd(nc, 1024)),
            Stage2(2048, .99, 1, K_d0=sg.kd(nc, 2048))]


def configs_h():
    # option B (Yogev, 11.12): five configurations
    H = hybrid_stages()
    out = [GearConfig2(H, TimeLock(), "avg", b_init="slope",
                       label="hybrid slope lock-ind2"),
           GearConfig2(H, TimeLock(), "rho_d", b_init="slope",
                       label="hybrid slope lock-ind1'"),
           GearConfig2(H, TimeLock(), "avg", b_init="zero",
                       label="hybrid b0 lock-ind2"),
           GearConfig2(H, TimeLock(), "rho_d", b_init="zero",
                       label="hybrid b0 lock-ind1'"),
           GearConfig2(first_stages(), TimeLock(), "rho_d",
                       label="first-order lock-ind1'")]
    return out


def lowcost_gear_stages(order):
    fin = sg.lowcost_stage(order)
    return [Stage2(512, .9, 1, K_d0=sg.kd(48000, 512), M=1),
            Stage2(1024, .9, 1, K_d0=sg.kd(48000, 1024), M=1),
            Stage2(4096, fin.pole, order, K_d0=sg.kd(48000, 4096), M=4)]


def configs_lc():
    F, H = lowcost_gear_stages(1), lowcost_gear_stages(2)
    return [GearConfig2(F, TimeLock(), "rho_d",
                        label="LC-gear 1st lock-ind1'"),
            GearConfig2(H, TimeLock(), "avg", b_init="slope",
                        label="LC-gear hybrid lock-ind2"),
            GearConfig2(H, TimeLock(), "rho_d", b_init="slope",
                        label="LC-gear hybrid lock-ind1'")]


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------
def pack2(r):
    d = sg.pack(r)
    d.update(rho_d=r.rho_d.astype(np.float32), ind1d=r.ind1d,
             updated=r.updated)
    return d


def _task_h(args):
    f, i, n24, n48 = args
    if Path(f).exists():
        return f, 0.0
    t0 = time.time()
    v0, acc, prof = sg.profile_c(i)
    a0 = float(prof.a(0.0))
    r = run_gearshift2(sg.base(a0), OCDMWaveform(), single_path(sg.base(a0)),
                       prof, configs_h(), n24, snrs=SNRS,
                       det=cost_function_dc, seed=2000 + i, a_hat0=0.0)
    r2 = run_gearshift2(sg.base(a0), OCDMWaveform(),
                        single_path(sg.base(a0)), prof, configs_lc(), n48,
                        snrs=SNRS, N_c=48000, det=cost_function_dc,
                        seed=2000 + i, a_hat0=0.0)
    d = pack2(r)
    d.update({f"lc_{k}": v for k, v in pack2(r2).items()})
    d.update(v0=v0, acc=acc)
    np.savez(f, **d)
    return f, time.time() - t0


def stair_config():
    st = [Stage(512, .9, 1, K_d0=sg.kd(24000, 512)),
          Stage(1024, .9, 1, K_d0=sg.kd(24000, 1024)),
          Stage(2048, .99, 1, K_d0=sg.kd(24000, 2048))]
    n95 = st[0].n95()
    return GearConfig(st, TimeOnly(factor=1500 / n95), "rho",
                      label="512-1024-2048 time, 1500 blocks per stage")


A_STAIR = 1.2e-2 + 1.542e-6


def _task_stair(args):
    f, seed, n = args
    if Path(f).exists():
        return f, 0.0
    t0 = time.time()
    r = run_gearshift(sg.base(A_STAIR), OCDMWaveform(),
                      single_path(sg.base(A_STAIR)), ConstantDoppler(A_STAIR),
                      [stair_config()], n, snrs=SNRS, det=cost_function_dc,
                      seed=seed, a_hat0=0.0)
    np.savez(f, **sg.pack(r))
    return f, time.time() - t0


# ---------------------------------------------------------------------------
# analysis helpers
# ---------------------------------------------------------------------------
def moving_rms(x, w=WIN):
    c = np.convolve(x ** 2, np.ones(w) / w, mode="valid")
    return np.sqrt(c)                    # value at index i: blocks i..i+w-1


def lock_times(eps, stage_idx, cfg, tol_strict, eps_lag, tol_capt, nwin):
    """(captured, t_capt, locked_strict, t_lock_strict) in updates/blocks."""
    last = len(cfg.stages) - 1
    fin = stage_idx == last
    okc = fin & (np.abs(eps) < tol_capt)
    oks = fin & (np.abs(eps - eps_lag) < tol_strict)
    capt = bool(fin[-1] and np.all(okc[-nwin:]))
    strict = bool(fin[-1] and np.all(oks[-nwin:]))

    def first_hold(ok):
        bad = np.flatnonzero(~ok)
        return int(bad[-1] + 1) if bad.size else 0
    return (capt, first_hold(okc) if capt else -1, strict,
            first_hold(oks) if strict else -1)


def lag_pred(cfg, acc, dt):
    """Predicted steady ramp lag of the final stage (first order: -beta/g1;
    second order: 0)."""
    st = cfg.stages[-1]
    if st.order == 2:
        return 0.0
    beta = acc / 1500.0 * dt * int(getattr(st, "M", 1))
    return -beta / st.gains()[0]


# ---------------------------------------------------------------------------
def analyse_motion(rows_src):
    """rows_src: iterable of (label, cfg, eps per block, stage per block,
    updated per block or None, dt, acc, snr, nc, switches, dec arrays...)."""
    out = []
    for it in rows_src:
        cfg, eps, stg, dt, acc, snr, nc = (it["cfg"], it["eps"], it["stage"],
                                           it["dt"], it["acc"], it["snr"],
                                           it["nc"])
        tol_s = 5 * pred_rms(cfg.stages[-1], snr, nc)
        tol_c = 0.25 * P / cfg.stages[-1].N_seg
        lag = lag_pred(cfg, acc, it.get("dt_upd", dt))
        nwin = int(round(0.3 / dt))
        capt, tc, strict, ts = lock_times(eps, stg, cfg, tol_s, lag, tol_c,
                                          nwin)
        n1 = int(round(1.0 / dt))
        rm = float(np.sqrt(np.mean(eps[-n1:] ** 2))) if capt else np.nan
        fin = np.flatnonzero(stg == len(cfg.stages) - 1)
        out.append(dict(label=it["label"], snr=snr, prof=it["prof"],
                        capt=capt, t_capt=tc * dt if capt else np.nan,
                        strict=strict, t_strict=ts * dt if strict else np.nan,
                        rmse=rm, t_final=fin[0] * dt if fin.size else np.nan,
                        acc=acc, v0=it["v0"], ind=it.get("ind"),
                        switches=it.get("switches", [])))
    return out


def summarize(rows, labels, title):
    L = [title, "",
         "| configuration | SNR | captured (|ε| < h/4) | time to capture "
         "[s] median (90 %) | locked (|ε − ε_lag| < 5·RMSE_pred) | time to "
         "lock [s] median (90 %) | final stage entered [s] (median) | RMSE "
         "last 1 s (captured): median (90 %) |",
         "|---|---|---|---|---|---|---|---|"]

    def med(x):
        x = np.array([v for v in x if np.isfinite(v)])
        return (f"{np.median(x):.2f} ({np.percentile(x, 90):.2f})"
                if x.size else "–")
    for lab in labels:
        for snr in SNRS:
            rr = [r for r in rows if r["label"] == lab and r["snr"] == snr]
            if not rr:
                continue
            rm = np.array([r["rmse"] for r in rr if np.isfinite(r["rmse"])])
            L.append(f"| {lab} | {SNR_S[snr]} | "
                     f"{sum(r['capt'] for r in rr)}/{len(rr)} | "
                     f"{med([r['t_capt'] for r in rr])} | "
                     f"{sum(r['strict'] for r in rr)}/{len(rr)} | "
                     f"{med([r['t_strict'] for r in rr])} | "
                     f"{np.nanmedian([r['t_final'] for r in rr]):.2f} | "
                     + (f"{np.median(rm):.1e} ({np.percentile(rm, 90):.1e})"
                        if rm.size else "–") + " |")
    L.append("")
    return L


# ---------------------------------------------------------------------------
# parts
# ---------------------------------------------------------------------------
def part_check(q):
    L = ["## Check: run_gearshift2 vs run_gearshift (M = 1, b_init carry)",
         ""]
    cfgs = [sg.configs_b()[i] for i in (0, 5, 6, 7)]
    stages2 = [[Stage2(s.N_seg, s.pole, s.order, K_d0=s.K_d0) for s in
                c.stages] for c in cfgs]
    cfgs2 = [GearConfig2(st, c.rule, c.indicator, label=c.label)
             for st, c in zip(stages2, cfgs)]
    cfgs.append(GearConfig(sg.schedule("512-1024-2048", 2), TimeLock(),
                           "avg"))
    cfgs2.append(GearConfig2([Stage2(s.N_seg, s.pole, s.order, K_d0=s.K_d0)
                              for s in cfgs[-1].stages], TimeLock(), "avg"))
    a = 8e-3 + 1.542e-6
    n = 60 if q else 200
    r1 = run_gearshift(sg.base(a), OCDMWaveform(), single_path(sg.base(a)),
                       ConstantDoppler(a), cfgs, n, snrs=SNRS,
                       det=cost_function_dc, seed=1000)
    t0 = time.time()
    r2 = run_gearshift2(sg.base(a), OCDMWaveform(), single_path(sg.base(a)),
                        ConstantDoppler(a), cfgs2, n, snrs=SNRS,
                        det=cost_function_dc, seed=1000)
    dt = (time.time() - t0) / n
    d = max(float(np.max(np.abs(r1.a_hat - r2.a_hat))),
            float(np.max(np.abs(r1.e - r2.e))),
            float(np.nanmax(np.abs(r1.b_hat - r2.b_hat))))
    same_sw = r1.switches == r2.switches
    L.append(f"max |diff| (a_hat, e, b_hat) = {d:.1e}; switch times "
             f"identical: {same_sw} ({n} blocks, 5 configurations incl. a "
             f"second-order schedule, a = {a:.4g}, noiseless + WP). "
             f"{'PASS' if d == 0 and same_sw else 'FAIL'}.")
    L.append(f"Timing: {dt * 1e3:.0f} ms per block for 5 configurations x "
             "2 SNRs (one process).")
    L.append("")
    print("\n".join(L))
    return L


def part_c1(raw_c, n_prof):
    best = (raw_c / "best.txt").read_text()
    cfgs = sg.configs_c(best)
    lcs = [GearConfig([sg.lowcost_stage(o)], TimeLock(), "rho",
                      label=f"lowcost {'1st' if o == 1 else '2nd'} (M = 4)")
           for o in (1, 2)]
    src = []
    for i in range(n_prof):
        z = np.load(raw_c / f"C_p{i}.npz")
        for grp, pre, nc, dt in ((cfgs, "", 24000, .006),
                                 (lcs, "lc_", 48000, .048)):
            for m, cfg in enumerate(grp):
                for s, snr in enumerate(SNRS):
                    src.append(dict(label=cfg.label, cfg=cfg, snr=snr,
                                    prof=i, nc=nc, dt=dt,
                                    acc=float(z["acc"]), v0=float(z["v0"]),
                                    eps=z[pre + "a_hat"][m, s, :-1]
                                    - z[pre + "a_bar"],
                                    stage=z[pre + "stage"][m, s]))
    rows = analyse_motion(src)
    labels = [c.label for c in cfgs] + [c.label for c in lcs]
    L = ["## 1. Part C: time to lock, two definitions", "",
         "In `results/gearshift.md` (Part C) 'time to lock' was the time to "
         "**capture**: in the final stage with |ε| = |â − ā| < h/4 (a quarter "
         "of the final stage's capture half-width: 2.44e-3 for N_seg 2048), "
         "held to the end. That is ~150× looser than Part B's 5 × RMSE: "
         "profiles with |a(0)| < 2.44e-3 count as captured at t = 0, and a "
         "saturated pull-in (≈ μ = 5.7e-5 per block) crosses 2.44e-3 within "
         "~45 blocks — hence the 0.29 s median of the single-stage 2048 "
         "design. It measures entering the linear region, not lock.", "",
         "Comparable to Part B: **locked** = in the final stage and "
         "|ε − ε_lag| < 5 × the final stage's predicted steady-state RMSE, "
         "held to the end, with ε_lag = −β_u/g1 the predicted ramp lag of a "
         "first-order final stage (β_u = the profile's slope per update; "
         "0 for a second-order final stage; for a constant a this is exactly "
         "the Part B definition). Both judged over the last 0.3 s; medians "
         "over the runs that meet the respective criterion. A run can be "
         "captured but not locked within 3 s: the first-order 2048 stage "
         "needs ln(|ε0|/tol)/g ≈ 6–7 time constants (≈ 4 s) from a large "
         "error.", ""]
    L += summarize(rows, labels, "### Part C configurations (re-analysed)")
    # why does the first-order 3-stage schedule strictly lock 26/40
    # noiseless but 40/40 at the WP?
    sel = [r for r in rows if r["label"] == f"{best} lock-ind2 1st"]
    lines = []
    for snr in SNRS:
        rr = [r for r in sel if r["snr"] == snr]
        ok = [abs(r["acc"]) for r in rr if r["strict"]]
        bad = [abs(r["acc"]) for r in rr if not r["strict"]]
        lines.append(f"{SNR_S[snr]}: locked {len(ok)}/{len(rr)}, |acc| of "
                     f"the locked runs ≤ {max(ok):.2f} m/s²"
                     + (f", of the others ≥ {min(bad):.2f} (median "
                        f"{np.median(bad):.2f})" if bad else ""))
    L += ["**Why the first-order 3-stage schedule strictly locks fewer runs "
          "noiseless than at the WP** (e.g. lock-ind2: " + "; ".join(lines)
          + "). At the switch into the 2048 stage the predicted ramp lag "
          "jumps from β/0.1 to β/0.01 (up to 3.6e-4 for |acc| = 1 m/s²); "
          "the error then approaches the new lag with the stage's time "
          "constant (100 blocks), so reaching |ε − ε_lag| < tol takes "
          "100·ln(jump/tol) blocks: for |acc| ≥ 0.5 m/s², 2.0–2.5 s "
          "noiseless (tol 6.0e-6) but 1.5–1.9 s at the WP (tol 1.6e-5, "
          "2.7× wider). Starting from the switch at ≈ 0.5 s and needing "
          "0.3 s of hold, the noiseless high-acceleration runs do not fit in "
          "the 3 s. The loops are locked (captured, inside the linear "
          "region); they are still settling onto the lag.", ""]
    return L, rows


def part_b2(raw_b, figd):
    cfgs = sg.configs_b()
    sel = [m for m, c in enumerate(cfgs) if c.label.startswith(
        "512-1024-2048")]
    a = [x for x in sg.A_B if abs(x - 1.2e-2) < 1e-4][0]
    z = np.load(raw_b / f"B_a{a:+.6e}_s1000.npz")
    L = ["## 2a. Moving RMS vs time (Part B example runs, a = "
         f"{a:.4g}, seed 1000)", "",
         f"`figures/fig_gearshift_rms_vs_time.png`: moving RMS of â − a over "
         f"{WIN} blocks (trailing window, plotted at its last block), log "
         "axis; dashed vertical lines at the switches; dashed horizontal "
         "lines at each stage's predicted steady-state RMS (σ_e/K_d)(N_seg)·"
         "√B_L. Per-stage numbers (std of ε in the stage after its first n95 "
         "blocks):", "",
         "| configuration | SNR | stage | N_seg | blocks | std measured | "
         "predicted | note |", "|---|---|---|---|---|---|---|---|"]
    cols = {0: "#1f77b4", 1: "#d62728"}
    with plt.rc_context({"font.size": 10}):
        fig, axes = plt.subplots(len(sel), 1, figsize=(12, 3.3 * len(sel)),
                                 sharex=True)
        for ax, m in zip(axes, sel):
            cfg = cfgs[m]
            for s, snr in enumerate(SNRS):
                eps = z["a_hat"][m, s, :-1] - a
                mr = moving_rms(eps)
                t = (np.arange(mr.size) + WIN - 1) * .006
                ax.semilogy(t, mr, color=cols[s], lw=1,
                            label="noiseless" if s == 0 else "WP (4 dB)")
                sws = [(int(i), int(j)) for i, j in z["switches"][m, s]
                       if i >= 0]
                starts = [0] + [i for i, _ in sws]
                ends = [i for i, _ in sws] + [eps.size]
                for q, (s0, s1) in enumerate(zip(starts, ends)):
                    stg = cfg.stages[q]
                    pr = pred_rms(stg, snr)
                    ax.hlines(pr, s0 * .006, s1 * .006, colors=cols[s],
                              linestyles="--", lw=1)
                    if q > 0:
                        ax.axvline(s0 * .006, color=cols[s], ls=":", lw=1)
                    if s == 1:
                        ax.text((s0 + s1) / 2 * .006 if q < len(cfg.stages)
                                - 1 else (s0 + 60) * .006, 3e-2,
                                f"{stg.N_seg}", ha="center", fontsize=8)
                    seg = eps[s0 + stg.n95():s1]
                    note = ("final" if q == len(cfg.stages) - 1
                            else "too short to test")
                    L.append(f"| {cfg.label} | {SNR_S[snr]} | {q} | "
                             f"{stg.N_seg} | {seg.size} | "
                             + (f"{seg.std():.2e}" if seg.size > 5 else "–")
                             + f" | {pr:.2e} | {note} |")
            ax.set_ylim(1e-7, 1e-1)
            ax.set_ylabel(f"RMS({WIN} blocks)")
            ax.set_title(cfg.label, fontsize=10)
            ax.grid(True, which="both", color="0.92", lw=0.5)
            ax.legend(fontsize=8, loc="upper right")
        axes[-1].set_xlabel("time [s]  (dotted: switches; dashed: predicted "
                            "steady-state RMS of the stage)")
        fig.tight_layout()
        fig.savefig(figd / "fig_gearshift_rms_vs_time.png", dpi=150)
        plt.close(fig)
    L.append("")
    return L


def part_stair_report(raw, seeds, n, figd):
    cfg = stair_config()
    Z = [np.load(raw / f"stair_s{s}.npz") for s in seeds]
    L = ["## 2b. Staircase illustration", "",
         f"512 → 1024 → 2048, time-only switching after 1500 blocks per "
         f"stage, a = {A_STAIR:.6g}, seeds {', '.join(map(str, seeds))}, "
         "noiseless and WP. RMS of ε per stage over its last part, pooled "
         "over the seeds, after skipping the transient until it has decayed "
         "to 10 % of the predicted RMS (ln(|ε at the stage start| / (0.1 · "
         "predicted)) / g blocks, at least n95: n95 alone leaves 6e-4 of a "
         "1.2e-2 step); ± std err from batch means of "
         "≥ 10 loop time constants (100 blocks for p = 0.9, 1000 for "
         "p = 0.99). `figures/fig_gearshift_staircase.png`.", "",
         "| stage | N_seg | pole | SNR | blocks used | RMS measured ± se | "
         "predicted | reaches it? |", "|---|---|---|---|---|---|---|---|"]
    cols = {0: "#1f77b4", 1: "#d62728"}
    with plt.rc_context({"font.size": 10.5}):
        fig, ax = plt.subplots(figsize=(12, 5))
        for s, snr in enumerate(SNRS):
            for k, z in enumerate(Z):
                eps = z["a_hat"][0, s, :-1] - A_STAIR
                mr = moving_rms(eps)
                ax.semilogy((np.arange(mr.size) + WIN - 1) * .006, mr,
                            color=cols[s], lw=0.8, alpha=0.8,
                            label=("noiseless" if s == 0 else "WP (4 dB)")
                            if k == 0 else None)
            sws = [(int(i), int(j)) for i, j in Z[0]["switches"][0, s]
                   if i >= 0]
            starts = [0] + [i for i, _ in sws]
            ends = [i for i, _ in sws] + [n]
            for q, (s0, s1) in enumerate(zip(starts, ends)):
                stg = cfg.stages[q]
                pr = pred_rms(stg, snr)
                ax.hlines(pr, s0 * .006, s1 * .006, colors=cols[s],
                          linestyles="--", lw=1.2)
                if q > 0 and s == 0:
                    ax.axvline(s0 * .006, color="k", ls=":", lw=1)
                if s == 0:
                    ax.text((s0 + s1) / 2 * .006, 4e-2, f"N_seg {stg.N_seg}",
                            ha="center", fontsize=9)
                n95 = stg.n95()
                tau = 1 / stg.gains()[0]
                b = int(math.ceil(10 * tau))
                # skip the transient until it is 10 % of the predicted RMS
                e0 = np.median([abs(z["a_hat"][0, s, s0] - A_STAIR)
                                for z in Z])
                skip = max(n95, int(math.ceil(
                    math.log(max(e0, pr) / (0.1 * pr)) / -math.log(stg.pole))))
                segs = [(z["a_hat"][0, s, :-1] - A_STAIR)[s0 + skip:s1]
                        for z in Z]
                X = np.concatenate(segs)
                rms = float(np.sqrt(np.mean(X ** 2)))
                bm = [np.sqrt(np.mean(x[j:j + b] ** 2)) for x in segs
                      for j in range(0, x.size - b + 1, b)]
                se = (float(np.std(bm, ddof=1) / math.sqrt(len(bm)))
                      if len(bm) > 1 else float("nan"))
                ok = abs(rms - pr) <= 2 * se if np.isfinite(se) else None
                verdict = ("yes (within 2 se)" if ok else
                           f"{'below' if rms < pr else 'above'} "
                           f"({rms / pr:.2f}×)" if ok is not None else "?")
                L.append(f"| {q} | {stg.N_seg} | {stg.pole} | {SNR_S[snr]} | "
                         f"{X.size} ({len(bm)} batches) | {rms:.2e} ± "
                         f"{se:.1e} | {pr:.2e} | {verdict} |")
        ax.set_ylim(1e-7, 1e-1)
        ax.set_xlabel("time [s]  (dotted: switches; dashed: predicted "
                      "steady-state RMS)")
        ax.set_ylabel(f"moving RMS of â − a ({WIN} blocks)")
        ax.set_title("Staircase: 512 → 1024 → 2048, 1500 blocks per stage, "
                     f"a = {A_STAIR:.3g}, {len(seeds)} seeds", fontsize=10.5)
        ax.grid(True, which="both", color="0.92", lw=0.5)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(figd / "fig_gearshift_staircase.png", dpi=150)
        plt.close(fig)
    L.append("")
    return L


def part_h_report(raw, n_prof, rows_c):
    cfgs, lcs = configs_h(), configs_lc()
    src, inds = [], []
    for i in range(n_prof):
        z = np.load(raw / f"H_p{i}.npz")
        for grp, pre, nc, dt in ((cfgs, "", 24000, .006),
                                 (lcs, "lc_", 48000, .012)):
            for m, cfg in enumerate(grp):
                for s, snr in enumerate(SNRS):
                    eps = z[pre + "a_hat"][m, s, :-1] - z[pre + "a_bar"]
                    src.append(dict(label=cfg.label, cfg=cfg, snr=snr, prof=i,
                                    nc=nc, dt=dt, dt_upd=dt,
                                    acc=float(z["acc"]), v0=float(z["v0"]),
                                    eps=eps, stage=z[pre + "stage"][m, s],
                                    switches=[(int(a_), int(b_)) for a_, b_
                                              in z[pre + "switches"][m, s]
                                              if a_ >= 0]))
                    inds.append((cfg.label, snr, i, pre, m, s))
    rows = analyse_motion(src)
    labels = [c.label for c in cfgs] + [c.label for c in lcs]
    L = ["## 3–4. Hybrid schedules, b_hat initialisation, lag-tolerant "
         "indicator (Part C profiles)", "",
         "Same 40 profiles, seeds and blocks as Part C. Hybrid: 512 (1st, "
         "p 0.9) → 1024 (1st, p 0.9) → 2048 (2nd order, Step 6 equal-B_L "
         "critically damped design of p 0.99). At the switch to the "
         "second-order stage b̂ = slope of â over the last W updates of the "
         "1024 stage ('slope'), or b̂ = 0 ('b0'). Indicator 1' (ind1'): "
         "sign-change rate of e minus its window mean. Low-cost gear-shift "
         "(N_c = 48000): 512 (M 1) → 1024 (M 1) → 4096 (M 4, g = 0.0773; "
         "first order or the second-order design of that pole). Times in "
         "seconds; the low-cost rows are on a 12 ms block grid.", ""]
    L += summarize(rows, labels, "### Capture, lock and RMSE")
    # comparison rows from Part C (same profiles, same blocks)
    L += ["For comparison, Part C configurations re-analysed with the same "
          "definitions are in section 1 (first-order gear schedule with "
          "indicators 1 and 2, single-stage designs, low-cost single "
          "stage).", ""]
    # indicator comparison: in lock (after strict lock if any, else after
    # capture), fraction of full-window updates where each indicator says
    # not locked; during pull-in (stages before the final, |eps| > h_j/4)
    # fraction of updates where it says locked
    L += ["### Indicators compared (same runs; each with the cost-level "
          "indicator 3)", "",
          "Miss = fraction of updates after capture (final stage, full "
          "window) in which the indicator says *not* locked. False alarm = "
          "fraction of updates during pull-in (|ε| > h_stage/4 in a stage "
          "before the final one, full window) in which it says locked. "
          "Medians over the 40 profiles. '–' = not testable within the 3 s: "
          "the second-order final stage has W = n95 = 1033 blocks (the "
          "window never fills), and pull-in with |ε| > h/4 lasts less than "
          "one window (W = 29 blocks) in the acquisition stages. The "
          "low-cost gear-shift's 4096 stage (W = 37 updates of 48 ms) gets "
          "only ~25–35 updates in the 3 s, so its rows rest on a handful of "
          "full-window updates and are not meaningful either.", "",
          "**Indicator 1' (e minus its window mean) removes a constant lag "
          "but not a slow drift.** First-order schedule in its final "
          "stage: at the WP e is noise-dominated (lag-1 autocorrelation "
          "≈ 0.6) and indicator 1' accepts lock (0 % miss) where indicator 1 "
          "rejects it (100 %); noiseless, e is dominated by the error still "
          "converging onto the ramp lag (lag-1 autocorrelation ≈ 0.95), so "
          "within a 299-block window e − mean changes sign only ~10 % of "
          "the time and indicator 1' misses (81 %). Indicator 2 accepts "
          "lock in both (0 %).", "",
          "| configuration | SNR | miss: ind1 / ind1' / ind2 | false alarm: "
          "ind1 / ind1' / ind2 |", "|---|---|---|---|"]
    stats = {}
    zc = {}
    for (lab, snr, i, pre, m, s), r in zip(inds, rows):
        if i not in zc:
            zc[i] = np.load(raw / f"H_p{i}.npz")
        z = zc[i]
        grp = cfgs if pre == "" else lcs
        cfg = grp[m]
        upd = z[pre + "updated"][m, s]
        full = np.isfinite(z[pre + "lratio"][m, s]) & upd
        i3 = z[pre + "ind3"][m, s]
        I = [z[pre + "ind1"][m, s] & i3, z[pre + "ind1d"][m, s] & i3,
             z[pre + "ind2"][m, s] & i3]
        stg = z[pre + "stage"][m, s]
        eps = z[pre + "a_hat"][m, s, :-1] - z[pre + "a_bar"]
        last = len(cfg.stages) - 1
        dt = .006 if pre == "" else .012
        lk = np.zeros_like(full)
        if r["capt"]:
            lk[int(round(r["t_capt"] / dt)):] = True
        lk &= full & (stg == last)
        hw = np.array([P / cfg.stages[j].N_seg for j in stg])
        pull = full & (stg < last) & (np.abs(eps) > hw / 4)
        st = stats.setdefault((lab, snr), [[], []])
        if lk.any():
            st[0].append([float(np.mean(~x[lk])) for x in I])
        if pull.any():
            st[1].append([float(np.mean(x[pull])) for x in I])
    for lab in labels:
        for snr in SNRS:
            mi, fa = stats.get((lab, snr), [[], []])
            mi_s = (" / ".join(f"{v:.0%}" for v in np.median(mi, 0))
                    if mi else "–")
            fa_s = (" / ".join(f"{v:.0%}" for v in np.median(fa, 0))
                    if fa else "–")
            L.append(f"| {lab} | {SNR_S[snr]} | {mi_s} | {fa_s} |")
    L.append("")
    # switches into the final stage: error before / after
    L += ["### Switch into the final stage: transient", "",
          "Error before / after = mean ε over the 10 blocks before / after "
          "the switch; max |ε| and RMS over the 0.5 s after it. b̂ error = "
          "|b̂ − β_u| / |β_u| just after the switch (β_u = the true slope per "
          "update of the final stage; b̂ = 0 gives 100 %). For the hybrid "
          "schedules this compares b̂ from the slope with b̂ = 0.", "",
          "| configuration | SNR | n | median |ε| before | median |ε| after "
          "| RMS 0.5 s after: median (worst) | max |ε| after (worst) | b̂ "
          "error: median | final stage half-width | lost |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        for snr in SNRS:
            vals = []
            for (lab2, snr2, i, pre, m, s), r in zip(inds, rows):
                if lab2 != lab or snr2 != snr:
                    continue
                z = zc[i]
                grp = cfgs if pre == "" else lcs
                cfg = grp[m]
                sws = [(int(a_), int(b_)) for a_, b_ in
                       z[pre + "switches"][m, s] if a_ >= 0]
                eps = z[pre + "a_hat"][m, s, :-1] - z[pre + "a_bar"]
                dt = .006 if pre == "" else .012
                n05 = int(round(0.5 / dt))
                fin = cfg.stages[-1]
                beta = (float(z["acc"]) / 1500.0 * dt *
                        int(getattr(fin, "M", 1)))
                for bi, j in sws:
                    if j == len(cfg.stages) - 1:
                        bh = (z[pre + "b_hat"][m, s, bi]
                              if fin.order == 2 else np.nan)
                        berr = (abs(bh - beta) / abs(beta)
                                if fin.order == 2 and beta != 0 else np.nan)
                        seg = eps[bi:bi + n05]
                        vals.append((np.mean(eps[max(0, bi - 10):bi]),
                                     np.mean(eps[bi:bi + 10]),
                                     np.max(np.abs(seg)),
                                     np.sqrt(np.mean(seg ** 2)), berr))
            if not vals:
                continue
            v = np.array(vals)
            hw = P / (cfgs + lcs)[labels.index(lab)].stages[-1].N_seg
            be = v[:, 4][np.isfinite(v[:, 4])]
            L.append(f"| {lab} | {SNR_S[snr]} | {len(v)} | "
                     f"{np.median(np.abs(v[:, 0])):.1e} | "
                     f"{np.median(np.abs(v[:, 1])):.1e} | "
                     f"{np.median(v[:, 3]):.1e} ({v[:, 3].max():.1e}) | "
                     f"{v[:, 2].max():.1e} | "
                     + (f"{np.median(be):.0%}" if be.size else "–")
                     + f" | {hw:.1e} | {int(np.sum(v[:, 2] > hw))} |")
    L.append("")
    return L, rows


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=("check", "C1", "B2", "stair", "H", "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget", type=float, default=330.0)
    args = ap.parse_args()
    q = args.quick
    t0 = time.time()
    out = RES / ("quick" if q else "")
    raw = out / "gearshift2_raw"
    raw_main = RES / "gearshift_raw"
    figd = out if q else ROOT / "figures"
    for d in (out, raw, figd):
        d.mkdir(parents=True, exist_ok=True)
    seeds = (1000,) if q else (1000, 1001, 1002)
    n_stair = 600 if q else 4500
    n_prof = 3 if q else 40
    n24, n48 = (60, 30) if q else (500, 250)
    if args.part == "check":
        L = part_check(q)
        (out / "gearshift2_check.md").write_text("\n".join(L) + "\n",
                                                 encoding="utf-8")
        return
    if args.part == "stair":
        if not args.resume:
            for f in raw.glob("stair_*.npz"):
                f.unlink()
        tasks = [(str(raw / f"stair_s{s}.npz"), s, n_stair) for s in seeds]
        if not sg.run_waves(_task_stair, tasks, args.procs, t0, args.budget,
                            "stair"):
            return
    if args.part == "H":
        if not args.resume:
            for f in raw.glob("H_*.npz"):
                f.unlink()
        tasks = [(str(raw / f"H_p{i}.npz"), i, n24, n48)
                 for i in range(n_prof)]
        if not sg.run_waves(_task_h, tasks, args.procs, t0, args.budget,
                            "H"):
            return
    # report (everything that exists)
    L = ["# Step 8 follow-ups: time-to-lock definitions, RMS figures, "
         "staircase, hybrid schedules, lag-tolerant indicator", "",
         "Generated by `study_gearshift2.py`" + (" --quick" if q else "")
         + " (new files only; `results/gearshift.md` is unchanged — its "
         "Part C 'time to lock' column is the time to *capture*, see "
         "section 1). DC-removed detector, OCDM single path.", ""]
    ck = out / "gearshift2_check.md"
    if ck.exists():
        L += ck.read_text(encoding="utf-8").splitlines() + [""]
    rows_c = []
    if not q and (raw_main / "best.txt").exists():
        Lc, rows_c = part_c1(raw_main, 40)
        L += Lc
        L += part_b2(raw_main, figd)
    if all((raw / f"stair_s{s}.npz").exists() for s in seeds):
        L += part_stair_report(raw, seeds, n_stair, figd)
    if all((raw / f"H_p{i}.npz").exists() for i in range(n_prof)):
        Lh, _ = part_h_report(raw, n_prof, rows_c)
        L += Lh
    L.append(f"Runtime of this call {time.time() - t0:.0f} s.")
    (out / "gearshift2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    main()
