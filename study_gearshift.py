"""
Step 8, Parts B and C: acquisition with N_seg gear-shifting
(ocdm_doppler/gearshift.py). DC-removed detector, Delta = {0}, OCDM single
path, noiseless and the WP (4 dB) in lockstep, a_hat0 = 0.

Part B  constant a_true in {+/-2e-3, 5e-3, 8e-3, 1.2e-2, 1.6e-2, 2e-2}
        (+ sign(a) 1.542e-6: no integer a N_c), seeds 1000, 1001, 1300
        blocks. Eight configurations in lockstep:
          single 2048 (p 0.99), single 4096 (p 0.99),
          512 -> 2048 and 512 -> 1024 -> 2048 (acquisition stages p 0.9,
          final p 0.99), each with time-only, time + lock (indicator 1:
          sign-change rate) and time + lock (indicator 2: averaged error);
          K_d0 measured (results/gearshift_kd0.json).
Part C  Socheleau motion: a(t) = (v0 + acc t)/c, v0 ~ U[-10, 10] m/s,
        acc ~ U[-1, 1] m/s^2, c = 1500 m/s, 3 s, 40 profiles. N_c = 24000:
        current design (2048, p 0.99) first and second order, and the best
        Part B schedule with time-only / time + lock indicator 1 / time +
        lock indicator 2, first and second order (all stages second order
        in the latter: the Step 6 critically damped equal-B_L design).
        Low-cost design N_c = 48000, N_seg = 4096, M = 4 at the fixed noise
        bandwidth of study_cost_accuracy.py (g = 0.0773), first and second
        order.

Raw data: results/gearshift_raw/B_*.npz, C_*.npz (one file per task);
tasks run in waves of --procs and stop before the budget (--resume).
Output: results/gearshift.md, figures/fig_gearshift_*.png.
Usage: .venv\\Scripts\\python.exe study_gearshift.py --part B|C|report
       [--quick] [--resume] [--procs 3] [--budget 540]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import audit_bias_se as ab
from ocdm_doppler import preset_noisy_22jan
from ocdm_doppler.cbsfs_dc import cost_function_dc
from ocdm_doppler.channel import single_path
from ocdm_doppler.doppler_profile import ConstantDoppler, RampDoppler
from ocdm_doppler.gearshift import (Stage, GearConfig, TimeOnly, TimeLock,
                                    run_gearshift)
from ocdm_doppler.waveforms import OCDMWaveform

ROOT = Path(__file__).parent
RES = ROOT / "results"
P = 20
FS = 4e6
SNRS = (float("inf"), 4.0)
KD = json.loads((RES / "gearshift_kd0.json").read_text())
A_B = [s * (v + 1.542e-6) for v in (2e-3, 5e-3, 8e-3, 1.2e-2, 1.6e-2, 2e-2)
       for s in (1, -1)]
G_LOWCOST = None          # set in lowcost_stage()


def kd(nc, ns):
    return KD[f"{nc}_{ns}"]


def st(ns, pole, order=1, nc=24000):
    return Stage(ns, pole, order, K_d0=kd(nc, ns))


def schedule(name, order=1):
    if name == "2048":
        return [st(2048, .99, order)]
    if name == "4096":
        return [st(4096, .99, order)]
    if name == "512-2048":
        return [st(512, .9, order), st(2048, .99, order)]
    if name == "512-1024-2048":
        return [st(512, .9, order), st(1024, .9, order),
                st(2048, .99, order)]
    raise ValueError(name)


def configs_b():
    out = [GearConfig(schedule("2048"), TimeLock(), "rho", label="2048"),
           GearConfig(schedule("4096"), TimeLock(), "rho", label="4096")]
    for sch in ("512-2048", "512-1024-2048"):
        out += [GearConfig(schedule(sch), TimeOnly(), "rho",
                           label=f"{sch} time"),
                GearConfig(schedule(sch), TimeLock(), "rho",
                           label=f"{sch} lock-ind1"),
                GearConfig(schedule(sch), TimeLock(), "avg",
                           label=f"{sch} lock-ind2")]
    return out


def base(a):
    return preset_noisy_22jan(float("inf")).with_(cbsfs_deltas=(0,),
                                                  a_true=a)


# predicted steady-state RMSE: (sigma_e/K_d)(N_c, N_seg, SNR) sqrt(g/(2-g))
SEK = {}
for row in csv.DictReader(open(RES / "cost_accuracy.csv", encoding="utf-8")):
    if int(row["M"]) == 1:
        SEK[int(row["N_c"]), int(row["N_seg"]), float(row["snr_db"])] = \
            float(row["s_ek"])


def rmse_pred(stage, snr, nc=24000):
    g1, g2 = stage.gains()
    from ocdm_doppler import loop_filters as lf
    BL = lf.B_L(g1, g2)
    return SEK[nc, stage.N_seg, snr] * math.sqrt(BL)


# ---------------------------------------------------------------------------
def pack(r):
    """GearshiftResult -> dict of arrays for np.savez."""
    sw = np.full((r.a_hat.shape[0], r.a_hat.shape[1], 4, 2), -1, dtype=int)
    for m, row in enumerate(r.switches):
        for s, lst in enumerate(row):
            for q, (i, j) in enumerate(lst[:4]):
                sw[m, s, q] = (i, j)
    return dict(a_hat=r.a_hat, b_hat=r.b_hat, a_bar=r.a_bar,
                e=r.e.astype(np.float32), L=r.L.astype(np.float32),
                rho=r.rho.astype(np.float32), avg=r.avg.astype(np.float32),
                lratio=r.lratio.astype(np.float32),
                stage=r.stage.astype(np.int8), ind1=r.ind1, ind2=r.ind2,
                ind3=r.ind3, decision=r.decision, switches=sw,
                t_block=r.t_block)


def _task_b(args):
    f, a, seed, n = args
    if Path(f).exists():
        return f, 0.0
    t0 = time.time()
    r = run_gearshift(base(a), OCDMWaveform(), single_path(base(a)),
                      ConstantDoppler(a), configs_b(), n, snrs=SNRS,
                      det=cost_function_dc, seed=seed, a_hat0=0.0)
    np.savez(f, **pack(r))
    return f, time.time() - t0


def lowcost_stage(order):
    Bb = (0.01 / 1.99) / (24000 / FS) * 4 * 48000 / FS
    g = 2 * Bb / (1 + Bb)
    return Stage(4096, 1 - g, order, K_d0=kd(48000, 4096))


def configs_c(best):
    out = [GearConfig(schedule("2048", 1), TimeLock(), "rho",
                      label="2048 1st"),
           GearConfig(schedule("2048", 2), TimeLock(), "rho",
                      label="2048 2nd")]
    for order in (1, 2):
        sch = schedule(best, order)
        o = "1st" if order == 1 else "2nd"
        out += [GearConfig(sch, TimeOnly(), "rho", label=f"{best} time {o}"),
                GearConfig(sch, TimeLock(), "rho",
                           label=f"{best} lock-ind1 {o}"),
                GearConfig(sch, TimeLock(), "avg",
                           label=f"{best} lock-ind2 {o}")]
    return out


def profile_c(i):
    rng = np.random.default_rng([2025, i])
    v0, acc = rng.uniform(-10, 10), rng.uniform(-1, 1)
    return v0, acc, RampDoppler(v0 / 1500.0, acc / 1500.0)


def _task_c(args):
    f, i, best, n24, n48 = args
    if Path(f).exists():
        return f, 0.0
    t0 = time.time()
    v0, acc, prof = profile_c(i)
    a0 = float(prof.a(0.0))
    r = run_gearshift(base(a0), OCDMWaveform(), single_path(base(a0)), prof,
                      configs_c(best), n24, snrs=SNRS, det=cost_function_dc,
                      seed=2000 + i, a_hat0=0.0)
    lc = [GearConfig([lowcost_stage(o)], TimeLock(), "rho",
                     label=f"lowcost {'1st' if o == 1 else '2nd'}")
          for o in (1, 2)]
    r2 = run_gearshift(base(a0), OCDMWaveform(), single_path(base(a0)), prof,
                       lc, n48, snrs=SNRS, N_c=48000, M=4,
                       det=cost_function_dc, seed=2000 + i, a_hat0=0.0)
    d = pack(r)
    d.update({f"lc_{k}": v for k, v in pack(r2).items()})
    d.update(v0=v0, acc=acc)
    np.savez(f, **d)
    return f, time.time() - t0


def run_waves(fn, tasks, procs, t0, budget, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {label}: {len(todo)} tasks to do", flush=True)
    last = 0.0
    with Pool(procs) as pool:
        while todo:
            if time.time() - t0 + 1.1 * last > budget:
                print(f"  budget reached ({len(todo)} left); rerun with "
                      "--resume", flush=True)
                return False
            wave, todo = todo[:procs], todo[procs:]
            ts = time.time()
            res = pool.map(fn, wave)
            last = time.time() - ts
            print(f"    wave of {len(wave)}: {last:.0f}s "
                  f"({max(r[1] for r in res):.0f}s max), total "
                  f"{time.time() - t0:.0f}s", flush=True)
    return True


# ---------------------------------------------------------------------------
# analysis helpers
# ---------------------------------------------------------------------------
def stages_of(cfg):
    return cfg.stages


def run_metrics(eps, stage_idx, sw, cfg, snr, capt_tol, nc=24000,
                nwin=100):
    """Metrics of one run (one configuration, one SNR); capture is judged
    over the last nwin updates."""
    n = eps.size
    last = len(cfg.stages) - 1
    in_final = stage_idx == last
    reached = bool(in_final[-1])
    ok = in_final & (np.abs(eps) < capt_tol)
    tail = eps[-nwin:]
    captured = bool(reached and abs(tail.mean()) < capt_tol
                    and np.all(ok[-nwin:]))
    # time to lock: first block from which ok holds to the end
    bad = np.flatnonzero(~ok)
    t_lock = int(bad[-1] + 1) if bad.size else 0
    if not captured:
        t_lock = -1
    sws = [(int(i), int(j)) for i, j in sw if i >= 0]
    sw_rows = []
    for i, j in sws:
        before = eps[max(0, i - 10):i].mean() if i > 0 else np.nan
        after = eps[i:i + 10].mean()
        n95n = cfg.stages[j].n95()
        mx = np.abs(eps[i:i + n95n]).max()
        sw_rows.append((i, j, float(before), float(after), float(mx)))
    # per-stage std excluding the first n95 blocks of each stage
    per_stage = []
    starts = [0] + [i for i, _ in sws]
    ends = [i for i, _ in sws] + [n]
    for q, (s0, s1) in enumerate(zip(starts, ends)):
        j = q
        n95j = cfg.stages[j].n95()
        first = s0 + n95j
        if j == last and captured:
            # the final stage: after lock + n95, so a long pull-in (single
            # stage) is not counted as noise
            first = max(first, t_lock + n95j)
        seg = eps[first:s1]
        pred = rmse_pred(cfg.stages[j], snr, nc)
        per_stage.append((j, cfg.stages[j].N_seg, int(seg.size),
                          float(seg.std()) if seg.size > 5 else np.nan,
                          pred))
    return dict(captured=captured, reached=reached, t_lock=t_lock,
                final_err=float(tail.mean()), switches=sw_rows,
                per_stage=per_stage)


# ---------------------------------------------------------------------------
def report_b(raw, n, seeds, figd):
    cfgs = configs_b()
    rows = []
    store = {}
    for a in A_B:
        for seed in seeds:
            z = np.load(raw / f"B_a{a:+.6e}_s{seed}.npz")
            store[a, seed] = z
            for m, cfg in enumerate(cfgs):
                for s, snr in enumerate(SNRS):
                    eps = z["a_hat"][m, s, :-1] - a
                    tol = 5 * rmse_pred(cfg.stages[-1], snr)
                    met = run_metrics(eps, z["stage"][m, s], z["switches"][m,
                                                                          s],
                                      cfg, snr, tol)
                    met.update(cfg=cfg.label, a=a, seed=seed, snr=snr, m=m)
                    rows.append(met)
    L = ["## Part B: acquisition from a_hat0 = 0, constant a", "",
         f"{len(seeds)} seeds × {n} blocks (6 ms) per (a_true, SNR); all "
         "eight configurations on the same blocks. Captured: in the final "
         "stage and |mean ε| over the last 100 blocks < 5 × the final "
         "stage's predicted steady-state RMSE (and every one of those blocks "
         "within it).", "",
         "**Time to lock (definition):** the first block from which the run "
         "is in its final stage *and* |ε| = |â − a| stays below the same "
         "tolerance (5 × the final stage's predicted steady-state RMSE: "
         "noiseless 6.0e-6, WP 1.6e-5 for a 2048 final stage) for every "
         "remaining block. For the multi-stage schedules it is therefore "
         "the time at which the error falls below that threshold, not the "
         "time of entering the final stage (the switch times are listed "
         "separately). Medians are over the **captured runs only**: for the "
         "single-stage designs this excludes every run outside their "
         "capture range (all of which locked falsely, see below).", "",
         "### Capture (runs captured / runs) per a_true", ""]
    snr_s = {float("inf"): "∞", 4.0: "WP"}
    for snr in SNRS:
        L += [f"SNR {snr_s[snr]}:", "",
              "| configuration | " + " | ".join(f"{a:+.1e}" for a in A_B)
              + " |", "|---|" + "---|" * len(A_B)]
        for cfg in cfgs:
            cells = []
            for a in A_B:
                rr = [r for r in rows if r["cfg"] == cfg.label and r["a"] == a
                      and r["snr"] == snr]
                c = sum(r["captured"] for r in rr)
                cells.append(f"{c}/{len(rr)}")
            L.append(f"| {cfg.label} | " + " | ".join(cells) + " |")
        L.append("")
    # false locks: summary
    fl = [r for r in rows if not r["captured"]]
    L += ["### Outside their capture range the single-stage designs lock "
          "falsely", "",
          "They do not merely fail to converge: every uncaptured run of the "
          "single-stage designs settled on a stable false-lock point, a "
          "sidelobe of the cost function, at ε = â − a ≈ ±(n + ½)·h, "
          "slightly inside (1.45 h, 2.47 h, 3.48 h, 4.48 h; h = "
          "P_samp/N_seg, the capture half-width) — the same points as "
          "the Step 3 S-curve (±1.41e-2, ±2.41e-2 for N_seg = 2048). A "
          "receiver with these designs would report a wrong Doppler with "
          "full confidence (the loop is quiet there). None of the gear-shift "
          "runs did this. This is the key argument for gear-shifting.", "",
          "| design | h | a_true | false-lock ε (mean over runs and SNRs) "
          "| ε / h | â |", "|---|---|---|---|---|---|"]
    for lab in ("2048", "4096"):
        hw = P / int(lab)
        for a in sorted({r["a"] for r in fl if r["cfg"] == lab}):
            ee = [r["final_err"] for r in fl if r["cfg"] == lab and
                  r["a"] == a]
            em = float(np.mean(ee))
            L.append(f"| single {lab} | {hw:.2e} | {a:+.3e} | {em:+.3e} | "
                     f"{em / hw:+.2f} | {a + em:+.2e} |")
    L += ["", "### Not captured: every run (final mean ε, stage reached)",
          ""]
    if fl:
        L += ["| configuration | a_true | SNR | seed | final ε | final stage "
              "reached |", "|---|---|---|---|---|---|"]
        for r in fl:
            L.append(f"| {r['cfg']} | {r['a']:+.3e} | {snr_s[r['snr']]} | "
                     f"{r['seed']} | {r['final_err']:+.3e} | "
                     f"{'yes' if r['reached'] else 'no'} |")
    L.append("")
    # time to lock and switch times
    L += ["### Time to lock and switch times (captured runs only; blocks, "
          "1 block = 6 ms)", "",
          "Single-stage designs: 'linear model' = ln(|ε0|/tol)/(−ln p) with "
          "ε0 = −a_true (â0 = 0), the time a linear first-order loop needs "
          "to bring the error below the absolute tolerance — about 6–7 time "
          "constants, versus 3 for n95 (n95 = 299 blocks = 1.79 s at "
          "p = 0.99, which measures 95 % of the *relative* step). That, and "
          "not a slow capture, is what drives the 3.6–4.2 s.", "",
          "| configuration | SNR | runs | time to lock: median (min–max) | "
          "[s] | linear model (median) | first switch: median | second "
          "switch: median |", "|---|---|---|---|---|---|---|---|"]
    for cfg in cfgs:
        for snr in SNRS:
            rr = [r for r in rows if r["cfg"] == cfg.label and r["snr"] == snr
                  and r["captured"]]
            if not rr:
                L.append(f"| {cfg.label} | {snr_s[snr]} | 0 | – | – | – | – "
                         "| – |")
                continue
            tl = np.array([r["t_lock"] for r in rr])
            s1 = [r["switches"][0][0] for r in rr if len(r["switches"]) > 0]
            s2 = [r["switches"][1][0] for r in rr if len(r["switches"]) > 1]
            if len(cfg.stages) == 1:
                tol = 5 * rmse_pred(cfg.stages[0], snr)
                p_ = cfg.stages[0].pole
                lin = np.median([math.log(abs(r["a"]) / tol) / -math.log(p_)
                                 for r in rr])
                lin_s = f"{lin:.0f} ({lin * .006:.2f} s)"
            else:
                lin_s = "–"
            L.append(f"| {cfg.label} | {snr_s[snr]} | {len(rr)} | "
                     f"{np.median(tl):.0f} ({tl.min()}–{tl.max()}) | "
                     f"{np.median(tl) * .006:.2f} | {lin_s} | "
                     + (f"{np.median(s1):.0f}" if s1 else "–") + " | "
                     + (f"{np.median(s2):.0f}" if s2 else "–") + " |")
    L.append("")
    # steady state after lock, pooled over a_true and seeds per config
    L += ["### Steady state after lock (from time to lock + n95 of the final "
          "stage to the end; pooled over the captured runs; std err of the "
          "bias corrected for the loop's autocorrelation)", "",
          "| configuration | SNR | blocks | RMSE | predicted | bias ± se |",
          "|---|---|---|---|---|---|"]
    for m, cfg in enumerate(cfgs):
        for s, snr in enumerate(SNRS):
            segs = []
            for r in rows:
                if r["cfg"] != cfg.label or r["snr"] != snr or \
                        not r["captured"]:
                    continue
                z = store[r["a"], r["seed"]]
                eps = z["a_hat"][m, s, :-1] - r["a"]
                s0 = r["t_lock"] + cfg.stages[-1].n95()
                if n - s0 >= 200:
                    segs.append(eps[s0:])
            if not segs:
                L.append(f"| {cfg.label} | {snr_s[snr]} | 0 | – | – | – |")
                continue
            Lmin = min(x.size for x in segs)
            X = np.array([x[-Lmin:] for x in segs])
            au = ab.audit(X, old_method="real",
                          tau_design=1 / cfg.stages[-1].gains()[0])
            rm = float(np.sqrt(np.mean(X ** 2)))
            L.append(f"| {cfg.label} | {snr_s[snr]} | {X.shape[0]} × {Lmin} | "
                     f"{rm:.2e} | {rmse_pred(cfg.stages[-1], snr):.2e} | "
                     f"{au['bias']:+.2e} ± {au['se_new']:.1e} |")
    L.append("")
    # switches: error before / after
    L += ["### Switches: error just before / after (mean ε over 10 updates) "
          "and max |ε| within n95 of the new stage", "",
          "| configuration | SNR | switch | n | median block | median |ε| "
          "before | median |ε| after | max |ε| after (worst run) | new "
          "stage's capture half-width |", "|---|---|---|---|---|---|---|---|"
          "---|"]
    for cfg in cfgs:
        if len(cfg.stages) == 1:
            continue
        for snr in SNRS:
            for q in range(len(cfg.stages) - 1):
                sw = [r["switches"][q] for r in rows if r["cfg"] == cfg.label
                      and r["snr"] == snr and len(r["switches"]) > q]
                if not sw:
                    continue
                arr = np.array(sw)
                hw = P / cfg.stages[q + 1].N_seg
                L.append(f"| {cfg.label} | {snr_s[snr]} | {q + 1} | "
                         f"{len(sw)} | {np.median(arr[:, 0]):.0f} | "
                         f"{np.median(np.abs(arr[:, 2])):.1e} | "
                         f"{np.median(np.abs(arr[:, 3])):.1e} | "
                         f"{arr[:, 4].max():.1e} | {hw:.1e} |")
    L.append("")
    # error per stage
    L += ["### Error per stage (std of ε within each stage, excluding its "
          "first n95 blocks; final stage: from time to lock + n95; median "
          "over captured runs) vs prediction (σ_e/K_d)(N_seg)·√B_L", "",
          "The acquisition stages are **too short to test** the prediction: "
          "after their first n95 blocks only 14–54 blocks remain, still "
          "inside the convergence transient (512 stages: the measured value "
          "is transient, not noise) or too few correlated blocks for a "
          "variance (1024 stages). Only the final stages test it.", "",
          "| configuration | SNR | stage (N_seg) | runs | blocks used "
          "(median) | std measured | predicted | test |",
          "|---|---|---|---|---|---|---|---|"]
    for cfg in cfgs:
        for snr in SNRS:
            for j, stg in enumerate(cfg.stages):
                ps = [x for r in rows if r["cfg"] == cfg.label
                      and r["snr"] == snr and r["captured"]
                      for x in r["per_stage"] if x[0] == j and
                      np.isfinite(x[3])]
                if not ps:
                    continue
                ok = "final stage" if j == len(cfg.stages) - 1 else \
                    "too short to test"
                L.append(f"| {cfg.label} | {snr_s[snr]} | {j} ({stg.N_seg}) "
                         f"| {len(ps)} | {np.median([x[2] for x in ps]):.0f} "
                         f"| {np.median([x[3] for x in ps]):.2e} | "
                         f"{ps[0][4]:.2e} | {ok} |")
    L.append("")
    plot_b(rows, cfgs, store, n, figd)
    return L, rows


def plot_b(rows, cfgs, store, n, figd):
    with plt.rc_context({"font.size": 10.5}):
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
        mk = {"2048": "k-o", "4096": "k--s"}
        cols = {"time": "#1b9e77", "lock-ind1": "#d95f02",
                "lock-ind2": "#7570b3"}
        for ax, snr, ttl in ((axes[0], float("inf"), "noiseless"),
                             (axes[1], 4.0, "WP (4 dB)")):
            for cfg in cfgs:
                y = [np.mean([r["captured"] for r in rows if r["cfg"] ==
                              cfg.label and r["a"] == a and r["snr"] == snr])
                     for a in sorted(A_B)]
                if cfg.label in mk:
                    ax.plot(sorted(A_B), y, mk[cfg.label], label=cfg.label,
                            ms=4)
                else:
                    sch, rule = cfg.label.split(" ")
                    ax.plot(sorted(A_B), y, "-" if sch == "512-2048" else
                            ":", marker="o" if sch == "512-2048" else "^",
                            color=cols[rule], ms=4, label=cfg.label)
            ax.set_title(f"capture probability, {ttl}", fontsize=10.5)
            ax.set_xlabel("a_true")
            ax.grid(True, color="0.9", lw=0.5)
        axes[0].set_ylabel("captured runs / runs")
        axes[1].legend(fontsize=7.5, loc="lower center", ncol=2)
        fig.tight_layout()
        fig.savefig(figd / "fig_gearshift_capture.png", dpi=150)
        plt.close(fig)
        example_plot(rows, cfgs, store, figd)


def example_plot(rows, cfgs, store, figd):
    cand = [x for x in A_B if abs(x - 1.2e-2) < 1e-4]
    a = cand[0] if cand else max(A_B)
    sel = [m for m, c in enumerate(cfgs) if c.label in
           ("512-1024-2048 lock-ind1", "512-1024-2048 lock-ind2",
            "512-1024-2048 time")]
    with plt.rc_context({"font.size": 9.5}):
        fig, axes = plt.subplots(len(sel), 2, figsize=(14, 3.2 * len(sel)))
        z = store[a, 1000]
        for row, m in enumerate(sel):
            cfg = cfgs[m]
            for s, snr in enumerate(SNRS):
                ax = axes[row, s]
                eps = z["a_hat"][m, s, :-1] - a
                t = np.arange(eps.size) * 0.006
                ax.plot(t, eps, lw=0.8)
                ax.set_yscale("symlog", linthresh=1e-6)
                sws = [(int(i), int(j)) for i, j in z["switches"][m, s]
                       if i >= 0]
                starts = [0] + [i for i, _ in sws]
                ends = [i for i, _ in sws] + [eps.size]
                info = []
                for q, (s0, s1) in enumerate(zip(starts, ends)):
                    stg = cfg.stages[q]
                    if q > 0:
                        ax.axvline(s0 * .006, color="k", ls="--", lw=0.8)
                    ax.text(s0 * .006 + 0.02, -2e-2, f"{stg.N_seg}",
                            fontsize=7, va="bottom")
                    seg = eps[s0 + stg.n95():s1]
                    meas = (f"{seg.std():.1e}" if seg.size > 5 else "–")
                    note = ("" if q == len(cfg.stages) - 1 else
                            " (too short)")
                    info.append(f"N_seg {stg.N_seg} [{s0 * .006:.2f}–"
                                f"{s1 * .006:.2f} s]: std {meas}, pred "
                                f"{rmse_pred(stg, snr):.1e}{note}")
                ax.text(0.99, 0.97, "\n".join(info), transform=ax.transAxes,
                        fontsize=7, va="top", ha="right",
                        bbox=dict(fc="white", ec="0.7", alpha=0.85))
                ax.set_title(f"{cfg.label}, a = {a:.3e}, "
                             f"{'noiseless' if s == 0 else 'WP'}",
                             fontsize=9.5)
                ax.set_xlabel("time [s]")
                ax.set_ylabel("â − a (symlog)")
                ax.set_ylim(-3e-2, 3e-2)
                ax.grid(True, color="0.9", lw=0.5)
        fig.tight_layout()
        fig.savefig(figd / "fig_gearshift_error_vs_time.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
def best_schedule(rows_b):
    """Highest capture rate at the WP over all a_true; tie: shorter median
    time to lock."""
    best, key = None, None
    for sch in ("512-2048", "512-1024-2048"):
        rr = [r for r in rows_b if r["cfg"].startswith(sch + " ")
              and r["snr"] == 4.0]
        cap = np.mean([r["captured"] for r in rr])
        tl = np.median([r["t_lock"] for r in rr if r["captured"]] or [1e9])
        k = (cap, -tl)
        if key is None or k > key:
            best, key = sch, k
    return best


def report_c(raw, n24, n48, n_prof, best, figd):
    cfgs = configs_c(best)
    lcs = [GearConfig([lowcost_stage(o)], TimeLock(), "rho",
                      label=f"lowcost {'1st' if o == 1 else '2nd'} (M = 4)")
           for o in (1, 2)]
    rows = []
    rho_drop = {}
    for i in range(n_prof):
        z = np.load(raw / f"C_p{i}.npz")
        for grp, cl, pre, nc, dt in ((cfgs, n24, "", 24000, .006),
                                     (lcs, n48, "lc_", 48000, .048)):
            for m, cfg in enumerate(grp):
                for s, snr in enumerate(SNRS):
                    eps = z[pre + "a_hat"][m, s, :-1] - z[pre + "a_bar"]
                    tol = 0.25 * P / cfg.stages[-1].N_seg
                    met = run_metrics(eps, z[pre + "stage"][m, s],
                                      z[pre + "switches"][m, s], cfg, snr,
                                      tol, nc, nwin=int(round(0.3 / dt)))
                    # RMSE over the last 1 s of the captured runs
                    n1 = int(round(1.0 / dt))
                    rm = (float(np.sqrt(np.mean(eps[-n1:] ** 2)))
                          if met["captured"] else np.nan)
                    fin = np.flatnonzero(z[pre + "stage"][m, s] ==
                                         len(cfg.stages) - 1)
                    met["t_final"] = (int(fin[0]) * dt if fin.size
                                      else np.nan)
                    # how often the lock indicators fail while locked
                    if met["captured"]:
                        lk = slice(met["t_lock"], None)
                        full = np.isfinite(z[pre + "lratio"][m, s, lk])
                        i1 = z[pre + "ind1"][m, s, lk][full]
                        i3 = z[pre + "ind3"][m, s, lk][full]
                        i2 = z[pre + "ind2"][m, s, lk][full]
                        if i1.size:
                            rho_drop.setdefault((cfg.label, snr), []).append(
                                (float(np.mean(~(i1 & i3))),
                                 float(np.mean(~(i2 & i3)))))
                    met.update(cfg=cfg.label, snr=snr, prof=i, rmse=rm,
                               dt=dt, v0=float(z["v0"]),
                               acc=float(z["acc"]))
                    rows.append(met)
    labels = [c.label for c in cfgs] + [c.label for c in lcs]
    snr_s = {float("inf"): "∞", 4.0: "WP"}
    L = ["## Part C: acquisition under motion (Socheleau scenario)", "",
         f"{n_prof} profiles a(t) = (v0 + acc·t)/1500, v0 ~ U[−10, 10] m/s, "
         "acc ~ U[−1, 1] m/s², 3 s, â0 = 0. Gear schedule: the best of "
         f"Part B at the WP: **{best}**. Captured: in the final stage and "
         "|â − ā| below a quarter of the final stage's capture half-width "
         "over the last 0.3 s of the run (50 blocks of 6 ms, 6 updates of "
         "48 ms for the low-cost design; the second-order gear schedules "
         "enter their final stage only at 1.8–2.4 s, so a longer window "
         "would not fit the 3 s; first-order loops have a ramp lag "
         "up to ~4e-4, so the Part B criterion would not apply). Time to "
         "lock: first update from which the run is in its final stage and "
         "within that tolerance to the end; medians over captured runs. "
         "RMSE after lock: over the last 1 s of the captured runs (the "
         "second-order final stage has n95 = 1033 blocks = 6.2 s, longer "
         "than the run, so its value can include the end of its transient). "
         "'Final stage reached': runs in the final stage at the end, and the "
         "median time it was entered. 'Lock decision false while locked': "
         "fraction of the blocks after time to lock, with a full indicator "
         "window (W = n95 of the final stage), in which the decision "
         "(indicator 1 or 2, each with indicator 3) says *not* locked; '–' "
         "when the window never fills within the 3 s (second-order final "
         "stage: W = 1033 blocks).", "",
         "| configuration | SNR | captured | final stage reached (median "
         "entry [s]) | time to lock [s]: median (90 %) | RMSE after lock "
         "(last 1 s): median (90 %) | lock decision false while locked: "
         "ind1&3 / ind2&3 (median) |",
         "|---|---|---|---|---|---|---|"]
    for lab in labels:
        for snr in SNRS:
            rr = [r for r in rows if r["cfg"] == lab and r["snr"] == snr]
            cap = [r for r in rr if r["captured"]]
            tl = np.array([r["t_lock"] * r["dt"] for r in cap])
            rm = np.array([r["rmse"] for r in cap if np.isfinite(r["rmse"])])
            dr = rho_drop.get((lab, snr), [])
            reach = [r for r in rr if r["reached"]]
            tf = [r["t_final"] for r in reach if np.isfinite(r["t_final"])]
            L.append(f"| {lab} | {snr_s[snr]} | {len(cap)}/{len(rr)} | "
                     f"{len(reach)}/{len(rr)} ("
                     + (f"{np.median(tf):.2f}" if tf else "–") + ") | "
                     + (f"{np.median(tl):.2f} ({np.percentile(tl, 90):.2f})"
                        if tl.size else "–") + " | "
                     + (f"{np.median(rm):.1e} ({np.percentile(rm, 90):.1e})"
                        if rm.size else "–") + " | "
                     + (f"{np.median([x[0] for x in dr]):.0%} / "
                        f"{np.median([x[1] for x in dr]):.0%}" if dr else "–")
                     + " |")
    L.append("")
    nc = [r for r in rows if not r["captured"]]
    L += ["Not captured (profile, v0, acc → a(0) = v0/1500):", ""]
    for lab in labels:
        for snr in SNRS:
            x = [r for r in nc if r["cfg"] == lab and r["snr"] == snr]
            if x:
                L.append(f"- {lab}, {snr_s[snr]}: " + ", ".join(
                    f"#{r['prof']} (a0 = {r['v0'] / 1500:+.2e}, final ε "
                    f"{r['final_err']:+.1e})" for r in x))
    L.append("")
    # switches
    L += ["### Switches: loss of lock? (error before / after, max |ε| "
          "within n95 of the new stage, vs its capture half-width)", "",
          "| configuration | SNR | switch | n | median |ε| before | median "
          "|ε| after | max |ε| after | half-width | lost (max > half-width) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cfg in cfgs:
        if len(cfg.stages) == 1:
            continue
        for snr in SNRS:
            for q in range(len(cfg.stages) - 1):
                sw = [r["switches"][q] for r in rows if r["cfg"] == cfg.label
                      and r["snr"] == snr and len(r["switches"]) > q]
                if not sw:
                    continue
                arr = np.array(sw)
                hw = P / cfg.stages[q + 1].N_seg
                L.append(f"| {cfg.label} | {snr_s[snr]} | {q + 1} | "
                         f"{len(sw)} | {np.median(np.abs(arr[:, 2])):.1e} | "
                         f"{np.median(np.abs(arr[:, 3])):.1e} | "
                         f"{arr[:, 4].max():.1e} | {hw:.1e} | "
                         f"{int(np.sum(arr[:, 4] > hw))} |")
    L.append("")
    plot_c(rows, labels, figd)
    return L


def plot_c(rows, labels, figd):
    with plt.rc_context({"font.size": 9.5}):
        fig, axes = plt.subplots(2, 2, figsize=(15, 9))
        for col, snr in enumerate(SNRS):
            tl = [[r["t_lock"] * r["dt"] for r in rows if r["cfg"] == lab
                   and r["snr"] == snr and r["captured"]] for lab in labels]
            rm = [[r["rmse"] for r in rows if r["cfg"] == lab and r["snr"] ==
                   snr and r["captured"] and np.isfinite(r["rmse"])]
                  for lab in labels]
            axes[0, col].boxplot([x if x else [np.nan] for x in tl],
                                 vert=False, tick_labels=labels)
            axes[0, col].set_xlabel("time to lock [s]")
            axes[1, col].boxplot([x if x else [np.nan] for x in rm],
                                 vert=False, tick_labels=labels)
            axes[1, col].set_xscale("log")
            axes[1, col].set_xlabel("RMSE of â − ā after lock")
            for ax in axes[:, col]:
                ax.grid(True, color="0.9", lw=0.5)
            axes[0, col].set_title("noiseless" if col == 0 else "WP (4 dB)")
        fig.tight_layout()
        fig.savefig(figd / "fig_gearshift_motion.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("B", "C", "report"), required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--budget", type=float, default=540.0)
    args = ap.parse_args()
    q = args.quick
    t0 = time.time()
    out = RES / ("quick" if q else "")
    raw = out / "gearshift_raw"
    figd = out if q else ROOT / "figures"
    for d in (out, raw, figd):
        d.mkdir(parents=True, exist_ok=True)
    nB = 120 if q else 1300
    seeds = (1000,) if q else (1000, 1001)
    aB = A_B[::4] if q else A_B
    n_prof = 3 if q else 40
    n24, n48 = (60, 8) if q else (500, 62)
    if args.part in ("B", "C") and not args.resume:
        for f in raw.glob(f"{args.part}_*.npz"):
            f.unlink()
    if args.part == "B":
        tasks = [(str(raw / f"B_a{a:+.6e}_s{s}.npz"), a, s, nB)
                 for a in aB for s in seeds]
        if not run_waves(_task_b, tasks, args.procs, t0, args.budget, "B"):
            return
    elif args.part == "C":
        _, rows_b = report_b(raw, nB, seeds, figd) if not q else (None, [])
        best = best_schedule(rows_b) if rows_b else "512-1024-2048"
        print(f"  best Part B schedule: {best}", flush=True)
        (raw / "best.txt").write_text(best)
        tasks = [(str(raw / f"C_p{i}.npz"), i, best, n24, n48)
                 for i in range(n_prof)]
        if not run_waves(_task_c, tasks, args.procs, t0, args.budget, "C"):
            return
    if True:                      # after B, C or --part report: write report
        if q:
            A_B[:] = aB
        Lb, rows_b = report_b(raw, nB, seeds, figd)
        L = ["# Step 8: acquisition with N_seg gear-shifting", "",
             "Generated by `study_gearshift.py`" + (" --quick" if q else "")
             + ". DC-removed detector, Δ = {0}, OCDM single path; K_d0 "
             "measured (`results/gearshift_kd0.json`); lock decision "
             "thresholds ρ ≥ 0.3, κ = 0.5, η = K_d0 × a quarter of the next "
             "stage's capture half-width (its own for the last stage), W = "
             "n95 of the stage (Part A: `results/gearshift_partA.md`). "
             "Indicator 1 (sign-change rate) and indicator 2 (averaged "
             "error) are kept as separate configurations throughout.", ""]
        L += Lb
        bf = raw / "best.txt"
        if bf.exists() and all((raw / f"C_p{i}.npz").exists()
                               for i in range(n_prof)):
            L += report_c(raw, n24, n48, n_prof, bf.read_text(), figd)
        else:
            L += ["## Part C: not run yet", ""]
        L.append(f"Runtime of this call {time.time() - t0:.0f} s.")
        (out / "gearshift.md").write_text("\n".join(L) + "\n",
                                          encoding="utf-8")
        print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
