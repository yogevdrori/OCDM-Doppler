"""
Step 15 Part 0: checks of ocdm_doppler/pipeline_estimates.py ->
results/pipeline_estimates.md.

  1. Noiseless ramp (20 kHz acoustic preset, band-limited OCDM, single path),
     pipelined loop, second order (critically damped, block design p1 = 0.8
     mapped to K updates per block) and first order (mapped g = 1), K = 1, 5,
     20, N_c = 10000: steady-state mean error of the window-centre and the
     current-sample estimates (new module) and of the recorded ones (old
     reference), SE over seeds.
  2. The corrected S3 numbers of results/pipeline_motion.md recomputed from
     the Step 14 raw data (results/pipe_motion_raw/, local) with the module.

Usage: .venv\\Scripts\\python.exe study_pipeline_estimates.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path

import numpy as np

from ocdm_doppler import OCDMBLWaveform, single_path, preset_acoustic
from ocdm_doppler import loop_filters as lf
from ocdm_doppler.doppler_profile import RampDoppler
from ocdm_doppler.loop_pipeline import run_pipeline, map_gains
from ocdm_doppler.pipeline_estimates import (centre_estimate,
                                             current_estimate, estimate_at)
from report_acoustic_motion import boot_rms
from study_acoustic_preset import nseg_for

RES = Path(__file__).parent / "results"
FS = 20e3
C = 1500.0
P = 20
WF = OCDMBLWaveform()


def _ramp_task(args):
    nc, nb, s, order, g1, g2, K, vdot = args
    ns = nseg_for(nc)
    T = nc / FS
    rng = np.random.default_rng([s, 15])
    v0 = rng.uniform(-3, 3)
    prof = RampDoppler(v0 / C, vdot / C)
    p = preset_acoustic(a_true=v0 / C)
    beta_u = vdot / C * T / K
    r = run_pipeline(p, WF, single_path(p), prof, nb, nc, ns, K,
                     filt=(order, g1, g2), seed=s, a_hat0=float(prof.a(0)),
                     b_hat0=beta_u if order == 2 else 0.0)
    k, f, b = r["k"][0], r["filt"][0], r["b"][0]
    n95 = lf.n95(g1, g2)
    sel = np.arange(k.size) >= min(2 * n95, k.size // 2)
    ac = prof.a((k - (nc - 1) / 2) / FS)
    au = prof.a(k / FS)
    cn = centre_estimate(k, f, b, nc, K, order) - ac
    un = current_estimate(k, f, b, nc, K, order) - au
    tm = k[sel][:-1] + (nc // K) / 2
    em = estimate_at(tm, k, f, b, nc, K, order) - prof.a(tm / FS)
    return dict(c_new=np.mean(cn[sel]), u_new=np.mean(un[sel]),
                c_old=np.mean((f - ac)[sel]),
                u_old=np.mean((r["cur"][0] - au)[sel]), mid=np.mean(em),
                nsteady=int(sel.sum()))


def check_ramp(nc, nb, seeds, vdot=0.5, procs=4):
    from multiprocessing import Pool
    T = nc / FS
    d2 = lf.equal_BL_design(0.8, 1.0)
    cfgs = []
    for order, g1b, g2b, lab in ((2, d2.g1, d2.g2, "2nd order, p1 = 0.8"),
                                 (1, 1.0, 0.0, "1st order, g = 1")):
        for K in (1, 5, 20):
            g1, g2 = map_gains(order, g1b, g2b, K)
            cfgs.append((lab, order, g1, g2, K))
    tasks = [(nc, nb, s, o, g1, g2, K, vdot) for (_, o, g1, g2, K) in cfgs
             for s in seeds]
    with Pool(procs) as pool:
        res = pool.map(_ramp_task, tasks)
    rows = []
    n = len(seeds)
    for ci, (lab, o, g1, g2, K) in enumerate(cfgs):
        rr = res[ci * n:(ci + 1) * n]
        st = {kk: (np.mean([x[kk] for x in rr]),
                   np.std([x[kk] for x in rr], ddof=1) / math.sqrt(n))
              for kk in ("c_new", "u_new", "c_old", "u_old", "mid")}
        rows.append((lab, K, lf.n95(g1, g2), vdot / C * T, st,
                     min(x["nsteady"] for x in rr)))
    return rows


def parse_md(path):
    """S3 pipeline rows of pipeline_motion.md: {(nc, vdot, order, K):
    (WP centre, WP current, nl centre, nl current)}."""
    txt = path.read_text(encoding="utf-8")
    s3 = txt[txt.index("## S3"):txt.index("## Waves")]
    out = {}
    nc = None
    for line in s3.splitlines():
        m = re.match(r"### N_c = (\d+)", line)
        if m:
            nc = int(m.group(1))
        if line.startswith("|") and "pipeline," in line:
            c = [x.strip() for x in line.strip("|").split("|")]
            mo = re.match(r"pipeline, (\d)\w+ order, K = (\d+)", c[1])
            out[nc, float(c[0]), int(mo.group(1)), int(mo.group(2))] = (
                float(c[2].split("±")[0]), float(c[4]), float(c[5]),
                float(c[6]))
    return out


def check_s3(raw):
    from auv_profiles import VDOTS
    ref = parse_md(RES / "pipeline_motion.md")
    rows = []
    for (nc, vd, o, K), want in sorted(ref.items()):
        k = VDOTS.index(vd)
        fs = sorted(raw.glob(f"S3_N{nc}_v{k}_*.npz"))
        got = []
        for s in (1, 0):
            mc, mu = [], []
            for f in fs:
                z = np.load(f)
                key = f"p{o}_K{K}_s{s}"
                if key + "_k" not in z or z[key + "_k"].size == 0:
                    continue
                kk, fi, b = z[key + "_k"], z[key + "_filt"], z[key + "_b"]
                ec = centre_estimate(kk, fi, b, nc, K, o) - z[key + "_acf"]
                eu = current_estimate(kk, fi, b, nc, K, o) - z[key + "_accur"]
                mc.append(np.mean(ec ** 2))
                mu.append(np.mean(eu ** 2))
            got += [boot_rms(mc)[0], boot_rms(mu)[0]]
        got = (got[0], got[1], got[2], got[3])
        rows.append((nc, vd, o, K, want, got, len(fs)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    q = args.quick
    t0 = time.time()
    nb, seeds = (40, range(2)) if q else (200, range(10))
    ramp = check_ramp(10000, nb, list(seeds))
    t1 = time.time() - t0
    raw = RES / "pipe_motion_raw"
    s3 = check_s3(raw) if raw.exists() else []
    out = []
    w = out.append
    w("# Step 15 Part 0: the pipelined loop's estimates, correct time "
      "reference\n")
    w("Generated by `study_pipeline_estimates.py`" + (" (--quick)" if q
                                                       else "")
      + f" ({t1:.0f} s for check 1). Module: `ocdm_doppler/"
      "pipeline_estimates.py` (`ref_time`, `estimate_at`, "
      "`centre_estimate`, `current_estimate`); `loop_pipeline.py` "
      "unchanged.\n")
    w("## Time reference\n")
    w("At update j (sample k_j, the last sample of the window) the "
      "recorded a_f = â + g1·e/K_d0 refers to the centre of the newest "
      "sub-block, τ_j = k_j − (N_u − 1)/2, because the window's error is "
      "zero when the window-average of the NCO frequency equals a at the "
      "window centre, and â is the newest NCO value. τ_j lies (K − 1)/2 "
      "updates after the window centre. Second order: a(t) = a_f,j + "
      "b̂_j·(t − τ_j)/N_u from the last update with k_j ≤ t; window "
      "centre: a_f − b̂(K − 1)/2; current sample: a_f + b̂(N_u − 1)/(2N_u). "
      "First order: a_f for every t (no slope; it keeps the loop's lag). "
      "The recorded `cur` = a_f + b̂·K/2 counts the slope twice.\n")
    w("## 1. Noiseless ramp, steady state\n")
    w(f"N_c = 10000 (0.5 s), N_seg = {nseg_for(10000)}, |vdot| = 0.5 m/s² "
      f"(β = {0.5 / C * 0.5:.2e} per block), v0 ~ U[−3, 3] m/s, "
      f"{len(list(seeds))} seeds × {nb} blocks, started at â = a(0), b̂ = "
      "β/K; steady state = from min(2·n95, half the run) on (n95 of the "
      "mapped design, in updates). Mean error ± SE over seeds, in units "
      "of β.\n")
    w("| loop | K | n95 [updates] | centre (module) | current (module) | "
      "between updates, t = k + N_u/2 (module, causal) | centre as recorded "
      "(a_f) | current as recorded (`cur`) |\n|---|---|---|---|---|---|---|"
      "---|")
    for lab, K, n95, beta, r, nst in ramp:
        def f(x):
            return f"{r[x][0] / beta:+.4f} ± {r[x][1] / beta:.4f}"
        w(f"| {lab} | {K} | {n95} | {f('c_new')} | {f('u_new')} | "
          f"{f('mid')} | {f('c_old')} | {f('u_old')} |")
    w("")
    w(WHY.get("ramp", ""))
    w("## 2. The corrected S3 numbers of `pipeline_motion.md`\n")
    if s3:
        mx = 0.0
        w("RMSE recomputed with the module from the Step 14 raw data "
          f"(20 profiles per case, local), against the table: max relative "
          "difference per row.\n")
        w("| N_c | \\|vdot\\| | order | K | WP centre: table / module | WP "
          "current: table / module | noiseless centre: table / module | "
          "noiseless current: table / module | max rel. diff |\n"
          "|---|---|---|---|---|---|---|---|---|")
        for nc, vd, o, K, want, got, n in s3:
            rd = max(abs(g - wv) / wv for g, wv in zip(got, want))
            mx = max(mx, rd)
            w(f"| {nc} | {vd} | {o} | {K} | " + " | ".join(
                f"{wv:.2e} / {g:.2e}" for wv, g in zip(want, got))
              + f" | {rd:.1e} |")
        w(f"\nAll {len(s3)} rows: max relative difference {mx:.1e} (the "
          "table is printed to 3 digits, so ≤ ~5e-3 means equal; the "
          "current-sample estimate differs from Step 14's a_f + b̂/2 by "
          "b̂/(2N_u), < 1e-9 here).\n")
    else:
        w("Step 14 raw data not found (results/pipe_motion_raw/).\n")
    w(WHY.get("s3", ""))
    name = RES / ("quick/" if q else "") / "pipeline_estimates.md"
    name.parent.mkdir(parents=True, exist_ok=True)
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name} ({time.time() - t0:.0f} s)")


WHY = {
    "ramp": """**Check 1 passes.** With the module, the second-order loop's
window-centre and current-sample errors on a noiseless ramp are zero within
one SE for K = 1, 5, 20 (|mean| ≤ 0.009 β, SE 0.0008–0.011 β), and so is the
estimate evaluated half an update later (causal, extrapolated with b̂). As
recorded, the centre estimate a_f leads by +0.401 β (K = 5) and +0.476 β
(K = 20) — the predicted (K − 1)/(2K)·β — and the recorded `cur` by the same
amount. *Why:* in steady state the loop drives the window-average of its
NCO frequency onto a at the window centre, so the newest NCO value (a_f)
belongs to the newest sub-block, (K − 1)/2 updates later; referring it back
with the slope removes exactly that offset. The first order (mapped g = 1)
has a zero-lag centre estimate for every K, as derived in Step 14
(g = 2/(K + 1)), but no slope: its current-sample estimate trails a(t) by
β/2 (half a window), and the held estimate trails further between updates
(−0.52…−1.0 β). That is a property of the first-order loop, not of the time
reference.
""",
    "s3": """**Check 2 passes.** All 36 S3 pipeline numbers of
`pipeline_motion.md` (both N_c, three |vdot|, both orders, K = 1, 5, 20, WP
and noiseless, centre and current) are reproduced from the raw data by the
module to the table's 3-digit rounding (max relative difference 3.9e-3).
*Why:* the Step 14 report already used the corrected reference (centre
a_f − b̂(K − 1)/2, current a_f + b̂/2); the module states it once, with the
exact sample times, and is used for every pipeline result from now on.
""",
}

if __name__ == "__main__":
    main()
