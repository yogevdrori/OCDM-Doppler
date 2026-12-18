"""
Step 12: one equal-complexity experiment (constant Doppler).

Setup as Step 9 (OCDM, single path, wide model, DC-removed CB-SFS
detector, a_true ~ U[-6.67e-3, 6.67e-3], the Step 9 trials and noise, WP
= 4 dB label = -0.89 dB received). Protocol: block 0 (L = M N_c samples)
starts from a_true, block 1 from the block-0 estimate; RMSE on block 1.
Budget B = RM per sample of our one-block refinement at the Step 9 best
N_seg (M = 1: 8192, M = 10: 32768), Step 9 Part C conventions.

Cost of CSB-1D pieces (RM per sample of the window, recursive phasors):
|r|^2 2; one direct evaluation of J 6 (phasor 4, z e 2); one gradient
(J and dJ/dmu1) 8 (phasor 4, z e 2, k e 2). CSB-2D: J 10, gradient 14.

Methods
  ours      one-block refinement, best N_seg (22 L - 16 N_seg + 13 RM)
  global    CSB-1D global search within B: g points on a uniform grid over
            |a| <= 6.67e-3 (best J), then I ascent iterations; cost
            2 + 6 g + 8 I per sample; every (g, I) within B; reference:
            the full Step 9 CSB-1D (CZT grid + BB), not within B
  track     CSB-1D tracking (our extension): no grid, I ascent iterations
            from the previous estimate (1st step Newton with the analytic
            main-lobe curvature J'' = -(2/3)(pi L/P)^2 J, then
            Barzilai-Borwein), I = 1, 2 (largest within B) and to
            convergence (reference); cost 2 + 8 I
  el_J      early-late on CSB's cost (our framework with Socheleau's
            cost): e = (J+ - J-)/(J+ + J-), J at mu1 = 1 + a_hat +- delta_J,
            delta_J = 0.25 P/L (the analogue of 0.25/N_seg: J's nulls are
            at +-P/L), K_d = (2 pi L/P)(1/u - cot u), u = pi/4,
            = 2(4 - pi) L/P; a_hat += e/K_d once per block; cost 2 + 12

Capture range: a_hat0 = a_true + Delta, 5 blocks, converged if the final
|error| < 0.1 of the method's main-lobe half-width (ours: P/N_seg; CSB:
P/L) in >= 90 % of the trials, for both signs of Delta.

Usage: .venv\\Scripts\\python.exe study_equal_complexity.py
       --part main|capture|report [--quick] [--procs 4]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import OCDMWaveform, single_path
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.csb_socheleau import (CSBConfig, csb_estimate, csb_cost,
                                        csb_grad)
from ocdm_doppler.gearshift import kd0_analytic
from study_csb_static import (N_C, P, FS, WP, base, trial_a, trial_seed,
                              e_one, A_MAX)

RES = Path(__file__).parent / "results"
BEST = {1: 8192, 10: 32768}
KJ = 2 * (4 - math.pi)                       # K_d = KJ L / P (both cases)
SNRS = (WP, float("inf"))


def budget(M):
    L = M * N_C
    return (22 * L - 16 * BEST[M] + 13) / L


def global_variants(M):
    B = budget(M)
    out = []
    for g in (0, 2, 3, 4):
        for I in range(0, 6):
            c = 2 + 6 * g + 8 * I
            if c <= B and (g > 0 or I > 0):
                out.append((g, I, c))
    return out


def kd_ours(L, ns):
    kd = json.load(open(RES / "csb_kd0.json"))
    return kd.get(f"{L}_{ns}", kd0_analytic(ns, P))


# ---------------------------------------------------------------------------
# CSB-1D pieces (on z = |r|^2; delta = a)
# ---------------------------------------------------------------------------
def ascent(z, x0, I, L, tol=None, max_iter=100):
    """I ascent iterations from x0 (I = None: to convergence); returns
    (x, iterations used). 1st step Newton with the analytic curvature,
    then Barzilai-Borwein; each iteration = one gradient."""
    lobe = P / L
    tol = 1e-4 * lobe / 3 if tol is None else tol
    x_prev = g_prev = None
    x = x0
    n = 0
    while True:
        if I is not None and n >= I:
            break
        J, g, _ = csb_grad(z, x, 0.0, P, FS)
        n += 1
        if x_prev is None:
            curv = (2 / 3) * (math.pi * L / P) ** 2 * max(J, 1e-30)
            step = g / curv
        else:
            dx, dg = x - x_prev, g - g_prev
            step = (abs(dx * dg) / (dg * dg) if dg != 0 else 0.0) * g
        step = float(np.clip(step, -0.5 * lobe, 0.5 * lobe))
        x_prev, g_prev = x, g
        x = float(np.clip(x + step, -A_MAX, A_MAX))
        if I is None and (abs(step) < tol or n >= max_iter):
            break
    return x, n


def global_search(z, g, I, L):
    if g == 0:
        x = 0.0
    else:
        xs = -A_MAX + (np.arange(g) + 0.5) * 2 * A_MAX / g
        x = float(xs[int(np.argmax([csb_cost(z, v, 0.0, P, FS)
                                    for v in xs]))])
    return ascent(z, x, I, L)[0] if I > 0 else x


def el_J(z, a_hat, L):
    d = 0.25 * P / L
    jp = csb_cost(z, a_hat + d, 0.0, P, FS)
    jm = csb_cost(z, a_hat - d, 0.0, P, FS)
    e = (jp - jm) / (jp + jm)
    return a_hat + e / (KJ * L / P)


# ---------------------------------------------------------------------------
# main experiment
# ---------------------------------------------------------------------------
def _main_task(args):
    f, M, i0, i1 = args
    t0 = time.time()
    L = M * N_C
    ns = BEST[M]
    Kd = kd_ours(L, ns)
    GV = global_variants(M)
    Imax = max(I for I in range(0, 10) if 2 + 8 * I <= budget(M))
    TR = sorted({1, 2, Imax}) + [None]
    names = (["ours"] + [f"global g={g} I={I}" for g, I, _ in GV]
             + ["global full (Step 9 CSB-1D)"]
             + [f"track I={'conv' if I is None else I}" for I in TR]
             + ["el_J"])
    rec, its = [], []
    for i in range(i0, i1):
        a, seed = trial_a(M, i, "u"), trial_seed(M, i, "u")
        p = base(a)
        ws = OCDMWaveform().signal(p, seed)
        dp = detector_params(p, ws.P_samp)
        y0 = [rx_block(ws, single_path(p), p, L, a, start_sample=b * L)
              for b in (0, 1)]
        w = [_block_noise(seed, b, L) for b in (0, 1)]
        row, itr = [], []
        for amp in _noise_amp(p, SNRS):
            y = [y0[b] + amp * w[b] for b in (0, 1)]
            z = [np.abs(v) ** 2 for v in y]
            r = []
            ah = a + e_one(y[0], a, dp, ns) / Kd
            ah = ah + e_one(y[1], ah, dp, ns) / Kd
            r.append(ah - a)
            for g, I, _ in GV:
                r.append(global_search(z[1], g, I, L) - a)
            r.append(csb_estimate(z[1], CSBConfig(variant="1d")).a_hat - a)
            ni = []
            for I in TR:
                x, n0 = ascent(z[0], a, I, L)
                x, n1 = ascent(z[1], x, I, L)
                r.append(x - a)
                ni.append(n1)
            x = el_J(z[0], a, L)
            x = el_J(z[1], x, L)
            r.append(x - a)
            row.append(r)
            itr.append(ni)
        rec.append(row)
        its.append(itr)
    np.savez(f, a=np.array([trial_a(M, i, "u") for i in range(i0, i1)]),
             err=np.array(rec), iters=np.array(its), names=np.array(names),
             snrs=np.array(SNRS))
    return f, time.time() - t0


# ---------------------------------------------------------------------------
# capture range
# ---------------------------------------------------------------------------
NB_CAP = 5
OFFS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0)


def cap_methods(M):
    L = M * N_C
    return ([("ours", BEST[M]), ("ours", 512)]
            + [("track", I) for I in (1, 2, None)] + [("el_J", None)])


def lobe_of(meth, par, L):
    return P / par if meth == "ours" else P / L


def _cap_task(args):
    f, M, i, snr = args
    t0 = time.time()
    L = M * N_C
    a, seed = trial_a(M, i, "u"), trial_seed(M, i, "u") + 777
    p = base(a)
    ws = OCDMWaveform().signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amp = _noise_amp(p, (snr,))[0]
    ys = [rx_block(ws, single_path(p), p, L, a, start_sample=b * L)
          + amp * _block_noise(seed, b, L) for b in range(NB_CAP)]
    zs = [np.abs(y) ** 2 for y in ys]
    out = []                                   # [method, offset, sign]
    for meth, par in cap_methods(M):
        lobe = lobe_of(meth, par, L)
        row = []
        for o in OFFS:
            r2 = []
            for sgn in (1, -1):
                ah = a + sgn * o * lobe
                for b in range(NB_CAP):
                    if meth == "ours":
                        ah = ah + e_one(ys[b], ah, dp, par) / kd_ours(L, par)
                    elif meth == "track":
                        ah = ascent(zs[b], ah, par, L)[0]
                    else:
                        ah = el_J(zs[b], ah, L)
                r2.append(ah - a)
            row.append(r2)
        out.append(row)
    np.savez(f, err=np.array(out), a=a, snr=snr)
    return f, time.time() - t0


# ---------------------------------------------------------------------------
def run(fn, tasks, procs, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {label}: {len(todo)} of {len(tasks)} tasks", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(fn, todo)):
            print(f"    {k + 1}/{len(todo)}: {d:.0f} s, total "
                  f"{time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=("main", "capture", "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    raw = RES / ("quick" if q else "") / "eqc_raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.part == "main":
        n = 4 if q else 300
        ch = {1: 2 if q else 25, 10: 2 if q else 10}
        tasks = [(str(raw / f"main_M{M}_{i0}.npz"), M, i0, min(n, i0 + ch[M]))
                 for M in (10, 1) for i0 in range(0, n, ch[M])]
        run(_main_task, tasks, args.procs, "main")
    elif args.part == "capture":
        n = {1: 2, 10: 2} if q else {1: 20, 10: 10}   # Yogev: reduced M = 10
        tasks = [(str(raw / f"cap_M{M}_{int(s) if np.isfinite(s) else 'inf'}"
                      f"_{i}.npz"), M, i, s)
                 for M in (10, 1) for s in SNRS for i in range(n[M])]
        run(_cap_task, tasks, args.procs, "capture")
    else:
        import report_equal_complexity as rep
        rep.main(q)


if __name__ == "__main__":
    main()
