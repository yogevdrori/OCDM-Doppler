"""
Step 14 Part B checks of the pipelined loop (ocdm_doppler/loop_pipeline.py)
-> results/pipeline_checks.md. 20 kHz acoustic preset, band-limited OCDM,
single path, constant Doppler.

  c1  K = 1 reproduces the block loop: open loop on the same blocks
      (data and noise), pipeline ("exact" and "trail" DC removal) vs the
      block detector: per-block e, S-curve, K_d0, sigma_e/K_d (WP,
      noiseless) and the bias at lock (Section 6.1)
  c2  cost in RM/sample for K = 1, 2, 5, 10, 20
  c3  constant Doppler, closed loop, K in {1, 5, 20}, gains mapped to the
      same noise bandwidth in Hz: steady-state RMSE of the window-centre
      estimate and of the prediction against the linear model with
      correlated detector errors (consecutive windows overlap by
      (K - 1)/K): (a) boxcar model, correlation max(0, 1 - |j|/K);
      (b) the autocorrelation of e measured in open loop with that K

Usage: .venv\\Scripts\\python.exe study_pipeline_checks.py --part c1|c3|report
       [--quick] [--procs 4]
"""

from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import OCDMBLWaveform, single_path, preset_acoustic
from ocdm_doppler import loop_filters as lf
from ocdm_doppler.loop_pipeline import run_pipeline, map_gains, rm_per_sample
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.analytic_sigma import predict as predict_sigma
from study_acoustic_motion import cb_e
from study_acoustic_preset import nseg_for

RES = Path(__file__).parent / "results"
WF = OCDMBLWaveform()
P = 20
SNRS = (float("inf"), 4.0)
KD = 2 * (4 - math.pi)


# ---------------------------------------------------------------------------
def _c1_task(args):
    f, nc, nb, seed, offs = args
    t0 = time.time()
    ns = nseg_for(nc)
    h = P / ns
    rng = np.random.default_rng([seed, 0xB1])
    a = float(rng.uniform(-1e-3, 1e-3))
    p = preset_acoustic(a_true=a)
    out = {}
    for oi, o in enumerate(offs):
        ah = a + o * h
        for dc in ("exact", "trail"):
            r = run_pipeline(p, WF, single_path(p), a, nb, nc, ns, 1,
                             snrs=SNRS, seed=seed, a_hat0=ah, dc=dc,
                             open_loop=True)
            out[f"{dc}_{oi}"] = r["e"]
        ws = WF.signal(p, seed)
        dp = detector_params(p, ws.P_samp)
        amps = _noise_amp(p, SNRS)
        eb = np.zeros((len(SNRS), nb))
        for b in range(nb):
            y0 = rx_block(ws, single_path(p), p, nc, a, start_sample=b * nc)
            wn = _block_noise(seed, b, nc)
            for s, amp in enumerate(amps):
                eb[s, b] = cb_e(y0 + amp * wn, ah, dp, ns)[0]
        out[f"block_{oi}"] = eb
    np.savez(f, a=a, offs=np.array(offs), **out)
    return f, time.time() - t0


def _c3_task(args):
    f, nc, K, fname, order, g1b, g2b, nb, seed, open_loop = args
    t0 = time.time()
    ns = nseg_for(nc)
    rng = np.random.default_rng([seed, 0xB3])
    a = float(rng.uniform(-1e-3, 1e-3))
    p = preset_acoustic(a_true=a)
    g1, g2 = map_gains(order, g1b, g2b, K) if not open_loop else (0, 0)
    r = run_pipeline(p, WF, single_path(p), a, nb, nc, ns, K,
                     filt=(order, g1, g2), snrs=SNRS, seed=seed, a_hat0=a,
                     dc="exact", open_loop=open_loop)
    np.savez(f, a=a, g=np.array([g1, g2]), **r)
    return f, time.time() - t0


def run(fn, tasks, procs, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {label}: {len(todo)} of {len(tasks)} tasks", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(fn, todo)):
            print(f"    {label} {k + 1}/{len(todo)}: {d:.0f} s, total "
                  f"{time.time() - t0:.0f} s", flush=True)


FILTERS = (("1st g=1", 1, 1.0, 0.0),
           ("1st p=0.8", 1, 0.2, 0.0),
           ("2nd cd p1=0.8", 2, lf.equal_BL_design(0.8, 1.0).g1,
            lf.equal_BL_design(0.8, 1.0).g2))
KS = (1, 5, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("c1", "c3", "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    raw = RES / ("quick" if q else "") / "pipe_raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.part == "c1":
        offs = (-1.0, -0.5, -0.25, -0.02, 0.0, 0.02, 0.25, 0.5, 1.0)
        nb, R = (3, 1) if q else (30, 4)
        tasks = [(str(raw / f"c1_N{nc}_{r}.npz"), nc, nb, 960000 + r, offs)
                 for nc in (20000, 10000) for r in range(R)]
        run(_c1_task, tasks, args.procs, "c1")
    elif args.part == "c3":
        nb, R = (6, 1) if q else (60, 3)
        tasks = []
        for nc in (20000,):
            for K in KS:
                for r in range(R):
                    tasks.append((str(raw / f"c3ol_N{nc}_K{K}_{r}.npz"), nc,
                                  K, "open", 1, 0, 0, nb, 970000 + r, True))
                    for fn, o, g1, g2 in FILTERS:
                        tasks.append((str(raw / f"c3_N{nc}_K{K}_{fn.replace(' ', '_')}_{r}.npz"),
                                      nc, K, fn, o, g1, g2, nb, 970000 + r,
                                      False))
        run(_c3_task, tasks, args.procs, "c3")
    else:
        import report_pipeline_checks as rp
        rp.main(q)


if __name__ == "__main__":
    main()
