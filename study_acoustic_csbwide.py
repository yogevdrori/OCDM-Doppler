"""
Step 13 Part B, fairness fix for S1 (Yogev): CSB-2D only, on the same S1
profiles, data and noise as study_acoustic_motion.py, with the search region
widened to cover the profiles: |v| <= 30 m/s (a_max = 0.02), the same grid
steps as Socheleau's design (d_mu1 = Ts/(3T), d_mu2 = Ts/(2T^2)) and the
same |acc| <= 1 m/s^2 bound. Windows as in the main run: at N_c = 10000
windows of L = 10000 and 20000, at N_c = 20000 windows of L = 20000.
Check: the |v| <= 10 m/s estimate of the first window equals the stored
one (same data). -> results/acm_wide_raw/

Usage: .venv\\Scripts\\python.exe study_acoustic_csbwide.py [--quick]
       [--procs 4]
"""

from __future__ import annotations

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import single_path
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate
from ocdm_doppler.presets_acoustic import preset_acoustic
from acoustic_profiles import s1_profile, S1_N, S1_T
from study_acoustic_motion import WF, SNRS, FS, P

RES = Path(__file__).parent / "results"
A_WIDE = 30.0 / 1500


def _task(args):
    f, i, nc, nb_max = args
    t0 = time.time()
    info, prof = s1_profile(i)
    seed = 600000 + i
    T = nc / FS
    nb = int(S1_T / T) if nb_max is None else nb_max
    p = preset_acoustic(a_true=float(prof.a(0.0)))
    ws = WF.signal(p, seed)
    amps = _noise_amp(p, SNRS)
    wins = {L: [] for L in sorted({nc, 20000})}
    zbuf = {s: [] for s in range(len(SNRS))}
    chk = []
    for bi in range(nb):
        y0 = rx_block(ws, single_path(p), p, nc, prof, start_sample=bi * nc)
        wn = _block_noise(seed, bi, nc)
        for s, amp in enumerate(amps):
            zbuf[s].append(np.abs(y0 + amp * wn) ** 2)
            for L in wins:
                k = L // nc
                if len(zbuf[s]) % k == 0:
                    zz = np.concatenate(zbuf[s][-k:])
                    t1 = time.time()
                    r = csb_estimate(zz, CSBConfig(P=P, fs=FS, variant="2d",
                                                   a_max=A_WIDE))
                    dt = time.time() - t1
                    wins[L].append((s, bi, r.mu1, r.mu2, r.n_iter, dt))
                    if len(wins[L]) <= len(SNRS):      # first window: check
                        rn = csb_estimate(zz, CSBConfig(P=P, fs=FS,
                                                        variant="2d"))
                        chk.append((L, s, rn.mu1, rn.mu2))
    out = {f"csb_{L}": np.array(v, float) for L, v in wins.items()}
    out["chk"] = np.array(chk, float)
    np.savez(f, **out)
    return f, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    raw = RES / ("quick" if args.quick else "") / "acm_wide_raw"
    raw.mkdir(parents=True, exist_ok=True)
    tasks = [(str(raw / f"S1_N{nc}_{i}.npz"), i, nc, 4 if args.quick else None)
             for nc in (10000, 20000) for i in range(2 if args.quick else S1_N)]
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {len(todo)} of {len(tasks)} tasks", flush=True)
    t0 = time.time()
    with Pool(args.procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(_task, todo)):
            print(f"    {k + 1}/{len(todo)} {Path(f).stem}: {d:.0f} s, total "
                  f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
