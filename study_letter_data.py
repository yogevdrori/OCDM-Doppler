"""
Step 15 Part C: data for the Letter figures 1-3 (constant Doppler, 20 kHz
acoustic preset, band-limited OCDM, single path, N_c = L = 20000, N_seg
6144, N_s = 1536) -> raw results/letter_raw/. Figure 4 uses Part B
(results/eqc_raw/), figure 5 the freeze run (results/freeze_raw/).

  scurve  noiseless open-loop S-curves in absolute eps: early-late (e/K_d0),
          LS-phase detector (K_d = 1; unambiguous +-P/(2 N_s)), early-late
          on J (Step 12/13 j_e, L = 20000, /K_d)
  snr     steady state vs SNR label (-10 .. 20 dB + noiseless), a ~
          U[-1e-3, 1e-3] per seed: per-window estimators started at a_hat = a
          — our EL loop, LS-phase loop, hybrid (g = 1), our pipeline K = 5
          (g = 1 mapped), EL on J (g = 1), CSB-2D every window (the
          rate-limited 'hold' variant is formed in the figure script)
  dopp    the same at the WP for |v| in {0.1 .. 10} m/s (random sign)

Usage: .venv\\Scripts\\python.exe study_letter_data.py --part
       scurve|snr|dopp [--quick] [--procs 4]
"""

from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import single_path
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate
from ocdm_doppler.presets_acoustic import preset_acoustic
from ocdm_doppler.loop_pipeline import map_gains
from ocdm_doppler.lsphase_loop import ls_error, RESID_THR
from study_acoustic_motion import WF, FS, P, cb_e, KJ
from study_eqc_motion import j_err
from study_pipeline_motion import Pipe
from study_pipeline_checks import free_gb

RES = Path(__file__).parent / "results"
NC, NS = 20000, 6144
NSS = NS // 4
KD0 = 2 * (4 - math.pi) * NS / P
SNRS = (float("inf"), 20.0, 15.0, 10.0, 7.0, 4.0, 2.0, 0.0, -2.0, -4.0,
        -6.0, -10.0)
VS = (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
EPSA = np.linspace(-8e-3, 8e-3, 161)
C = 1500.0


def _scurve_task(args):
    f, seed, nb = args
    t0 = time.time()
    rng = np.random.default_rng([seed, 0x1C])
    a = float(rng.uniform(-1e-3, 1e-3))
    p = preset_acoustic(a_true=a)
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    T = NC / FS
    out = {k: np.full((nb, EPSA.size), np.nan) for k in ("el", "ls", "j")}
    for b in range(nb):
        y = rx_block(ws, single_path(p), p, NC, a, start_sample=b * NC)
        z = np.abs(y) ** 2
        for i, e in enumerate(EPSA):
            ah = a - e
            out["el"][b, i] = cb_e(y, ah, dp, NS)[0] / KD0
            out["ls"][b, i] = ls_error(y, ah, P, NSS)[0]
            out["j"][b, i] = j_err(z, ah, 0.0, T, NC) / (KJ * NC / P)
    np.savez(f, a=a, eps=EPSA, **out)
    return f, time.time() - t0


def _ss_task(args):
    """Steady state from a_hat = a, per-window estimators, given a and SNRs."""
    f, seed, a, snrs, nb = args
    t0 = time.time()
    p = preset_acoustic(a_true=a)
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amps = _noise_amp(p, snrs)
    T = NC / FS
    amax = abs(a) * 1.1 + 1e-3
    meth = ("el", "ls", "hy", "pp", "j", "csb")
    rec = {m: np.full((len(snrs), nb), np.nan) for m in meth}
    st = {(m, s): a for m in ("el", "ls", "hy", "j") for s in
          range(len(snrs))}
    jprev = {s: None for s in range(len(snrs))}
    G1, _ = map_gains(1, 1.0, 0.0, 5)
    pipes = {s: Pipe(NC, NS, 5, 1, G1, 0.0, KD0, a, 0.0, dp)
             for s in range(len(snrs))}
    for b in range(nb):
        y0 = rx_block(ws, single_path(p), p, NC, a, start_sample=b * NC)
        wn = _block_noise(seed, b, NC)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            z = np.abs(y) ** 2
            # g = 1 loops: estimate = a_hat + error, next a_hat = estimate
            ah = st["el", s]
            st["el", s] = rec["el"][s, b] = ah + cb_e(y, ah, dp, NS)[0] / KD0
            ah = st["ls", s]
            st["ls", s] = rec["ls"][s, b] = ah + ls_error(y, ah, P, NSS)[0]
            ah = st["hy", s]
            x, res = ls_error(y, ah, P, NSS)
            if res > RESID_THR:
                x = cb_e(y, ah, dp, NS)[0] / KD0
            st["hy", s] = rec["hy"][s, b] = ah + x
            ah = st["j", s]
            a1T = 0.0 if jprev[s] is None else ah - jprev[s]
            e = j_err(z, ah, a1T, T, NC) / (KJ * NC / P)
            jprev[s] = ah
            st["j", s] = rec["j"][s, b] = ah + e
            pp = pipes[s]
            pp.block(z, b * NC)
            if pp.out["filt"]:
                rec["pp"][s, b] = pp.out["filt"][-1]
            rr = csb_estimate(z, CSBConfig(P=P, fs=FS, variant="2d",
                                           a_max=amax))
            rec["csb"][s, b] = rr.mu1 - 1 + rr.mu2 * T
    np.savez(f, a=a, snrs=np.array(snrs), **rec)
    return f, time.time() - t0


def run(fn, tasks, procs, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    procs = procs if free_gb() >= 3 else min(procs, 3)
    print(f"  {label}: {len(todo)} of {len(tasks)} tasks, {procs} procs, "
          f"{free_gb():.2f} GB free", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(fn, todo)):
            fg = free_gb()
            print(f"    {label} {k + 1}/{len(todo)} {Path(f).stem}: {d:.0f} s"
                  f", total {time.time() - t0:.0f} s, {fg:.2f} GB free",
                  flush=True)
            if fg < 1.0:
                pool.terminate()
                raise SystemExit(f"STOP: free memory {fg:.2f} GB < 1 GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("scurve", "snr",
                                                      "dopp"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    raw = RES / ("quick" if q else "") / "letter_raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.part == "scurve":
        R, nb = (1, 1) if q else (4, 3)
        run(_scurve_task, [(str(raw / f"sc_{r}.npz"), 1900 + r, nb)
                           for r in range(R)], args.procs, "scurve")
    elif args.part == "snr":
        R, nb = (2, 8) if q else (20, 30)
        tasks = []
        for r in range(R):
            a = float(np.random.default_rng([2000 + r, 0x1D]).uniform(
                -1e-3, 1e-3))
            tasks.append((str(raw / f"snr_{r}.npz"), 2000 + r, a, SNRS, nb))
        run(_ss_task, tasks, args.procs, "snr")
    else:
        R, nb = (1, 8) if q else (10, 30)
        tasks = []
        for vi, v in enumerate(VS):
            for r in range(R):
                sg = 1 if np.random.default_rng([2100 + r, vi]).random() \
                    < 0.5 else -1
                tasks.append((str(raw / f"dopp_v{vi}_{r}.npz"),
                              2100 + 10 * vi + r, sg * v / C, (4.0,), nb))
        run(_ss_task, tasks, args.procs, "dopp")


if __name__ == "__main__":
    main()
