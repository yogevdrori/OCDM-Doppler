"""
Step 14 Part A: AUV accelerations and long ramps (block loop, 20 kHz,
band-limited OCDM, single path, from a_hat0 = 0) -> raw results/auv_raw/.

Methods per profile (every block generated once; noiseless and the WP):
  loop1   gear-shift acquisition + first-order final stage, designed p
  loop1g  the same with g = 1 (p = 0)
  loop2   gear-shift acquisition + second-order final stage (critically
          damped, equal B_L of p1), b_hat from the slope of the last stage
  csb     CSB-2D as published, one estimate per window of L = N_c (and of
          1 s if different), search region widened to cover the profile's
          speeds (Step 13 fairness fix; the cost does not change)

Recorded per block: one-block prediction, filtered estimate, b_hat, stage,
lock decision; CSB windows (mu1, mu2, iterations).

Usage: .venv\\Scripts\\python.exe study_auv_motion.py --scen S1|S3
       --nc 10000 [--quick] [--procs 4]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import single_path
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.gearshift import TimeLock, kd0_analytic
from ocdm_doppler.gearshift2 import Stage2, GearConfig2, _State2
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate
from ocdm_doppler.presets_acoustic import preset_acoustic
from auv_profiles import VDOTS, N_PROF, C, s1_profile, s3_profile
from study_acoustic_motion import WF, SNRS, FS, P, cb_e, DESIGN
from study_acoustic_preset import nseg_for

RES = Path(__file__).parent / "results"
ACQ_BLOCKS = 13
PLAN = json.loads((Path(__file__).parent / "auv_plan.json").read_text()) \
    if (Path(__file__).parent / "auv_plan.json").exists() else {}


def acq_stages(nc):
    acq = DESIGN.get(nc, dict(acq=((512, 0.5),)))["acq"]
    return [Stage2(n, pole, 1, K_d0=kd0_analytic(n, P)) for n, pole in acq]


def configs(nc, p1st, p2nd):
    ns = nseg_for(nc)
    K = kd0_analytic(ns, P)
    return {
        "loop1": GearConfig2(acq_stages(nc) + [Stage2(ns, p1st, 1, K_d0=K)],
                             TimeLock(), "avg", label="loop1"),
        "loop1g": GearConfig2(acq_stages(nc) + [Stage2(ns, 0.0, 1, K_d0=K)],
                              TimeLock(), "avg", label="loop1 g=1"),
        "loop2": GearConfig2(acq_stages(nc) + [Stage2(ns, p2nd, 2, K_d0=K)],
                             TimeLock(), "avg", b_init="slope",
                             label="loop2"),
    }


def _task(args):
    f, scen, k, i, nc, Tr, p1st, p2nd, nb_max = args
    t0 = time.time()
    T = nc / FS
    if scen == "S1":
        info, prof = s1_profile(k, i)
        seed = 700000 + 100 * k + i
    else:
        info, prof = s3_profile(k, i, ACQ_BLOCKS * T, Tr)
        seed = 710000 + 100 * k + i
    nb = int(Tr / T) if nb_max is None else nb_max
    tb = np.arange(nb) * T
    amax = float(np.max(np.abs(prof.a(np.linspace(0, nb * T, 2001))))) \
        * 1.1 + 1e-3
    p = preset_acoustic(a_true=float(prof.a(0.0)))
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amps = _noise_amp(p, SNRS)
    cf = configs(nc, p1st, p2nd)
    meths = tuple(cf)
    S = {(m, s): _State2(cf[m], ws.P_samp, 0.0, 0.0)
         for m in meths for s in range(len(SNRS))}
    shp = (len(meths), len(SNRS), nb)
    pred, filt, bh = (np.full(shp, np.nan) for _ in range(3))
    stg = np.zeros(shp, int)
    dec = np.zeros(shp, bool)
    wins = {L: [] for L in sorted({nc, 20000})}
    zbuf = {s: [] for s in range(len(SNRS))}
    for bi in range(nb):
        y0 = rx_block(ws, single_path(p), p, nc, prof, start_sample=bi * nc)
        wn = _block_noise(seed, bi, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            for mi, m in enumerate(meths):
                o = S[m, s]
                pred[mi, s, bi] = o.a_hat
                e, Lc = cb_e(y, o.a_hat, dp, o.cfg.stages[o.j].N_seg)
                r = o.update2(e, Lc, bi)
                filt[mi, s, bi] = o.a_hat - (o.b_hat if o.g2 else 0.0)
                bh[mi, s, bi] = o.b_hat
                stg[mi, s, bi] = o.j
                dec[mi, s, bi] = bool(r[4])
            zbuf[s].append(np.abs(y) ** 2)
            for L in wins:
                kk = L // nc
                if len(zbuf[s]) % kk == 0:
                    zz = np.concatenate(zbuf[s][-kk:])
                    t1 = time.time()
                    rr = csb_estimate(zz, CSBConfig(P=P, fs=FS, variant="2d",
                                                    a_max=amax))
                    wins[L].append((s, bi, rr.mu1, rr.mu2, rr.n_iter,
                                    time.time() - t1))
            if len(zbuf[s]) > 40:
                zbuf[s] = zbuf[s][-40:]
    out = dict(info=np.array([info.get(x, np.nan) for x in
                              ("v0", "vdot", "t_s", "D")]),
               nc=nc, T=T, nb=nb, amax=amax, meths=np.array(meths),
               a_c=prof.a(tb + T / 2), a_bar=prof.block_mean(tb, tb + T),
               pred=pred, filt=filt, b=bh, stage=stg, dec=dec,
               poles=np.array([p1st, p2nd]))
    for L, v in wins.items():
        out[f"csb_{L}"] = np.array(v, float)
        Tl = L / FS
        tw = np.arange(len(v) // len(SNRS) + 1) * Tl
        out[f"csb_{L}_ac"] = prof.a(tw + Tl / 2)
    np.savez(f, **out)
    return f, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", required=True, choices=("S1", "S3"))
    ap.add_argument("--nc", type=int, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    raw = RES / ("quick" if args.quick else "") / "auv_raw"
    raw.mkdir(parents=True, exist_ok=True)
    tasks = []
    for k, vd in enumerate(VDOTS):
        key = f"{args.scen}_{args.nc}_{vd}"
        pl = PLAN.get(key, dict(T=60.0, p1=0.2, p2=0.8))
        for i in range(1 if args.quick else N_PROF):
            tasks.append((str(raw / f"{args.scen}_N{args.nc}_v{k}_{i}.npz"),
                          args.scen, k, i, args.nc, pl["T"], pl["p1"],
                          pl["p2"], 8 if args.quick else None))
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {len(todo)} of {len(tasks)} tasks", flush=True)
    t0 = time.time()
    with Pool(args.procs) as pool:
        for n, (f, d) in enumerate(pool.imap_unordered(_task, todo)):
            print(f"    {n + 1}/{len(todo)} {Path(f).stem}: {d:.0f} s, "
                  f"total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
