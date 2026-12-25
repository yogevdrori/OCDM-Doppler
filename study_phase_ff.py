"""
Step 15 Part A addition: feedforward phase-slope estimators (Eynard & Laot
"a1", least-squares slope "ls", ocdm_doppler/phase_ff.py) against
early-late, on the same settings and trials as study_phase_detector's
sigma part (seeds 1600 + r, a per seed, same blocks and noise)
-> raw results/phase_raw/ff_*.npz, report section appended by
report_phase_ff.py to results/phase_detector.md.

  item 1: sigma and bias vs eps in {0, .1, .2, .3, .4, .45} P/N_seg (WP,
          noiseless): a1 with N_s = N_seg; ls for every N_s
  item 2: sigma vs SNR at eps = 0: ls and a1 for N_s = N_seg, N_seg/2,
          N_seg/4; early-late (detectors(), same blocks)

Usage: .venv\\Scripts\\python.exe study_phase_ff.py [--quick] [--procs 4]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ocdm_doppler import single_path
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.phase_detector import detectors
from ocdm_doppler.phase_ff import estimate
from study_phase_detector import SETTINGS, SNRS, P, KC, setup, run

RES = Path(__file__).parent / "results"
EPSF = (0.0, 0.1, 0.2, 0.3, 0.4, 0.45)
DIVS = (1, 2, 4)
METH = ("a1", "ls")


def _ff_task(args):
    f, st, seed, nb = args
    t0 = time.time()
    S, a, p, ws = setup(st, seed)
    nc, ns = S["nc"], S["ns"]
    amps = _noise_amp(p, SNRS)
    iwp = SNRS.index(4.0)
    out = {}
    for m in METH:
        for dv in DIVS:
            out[f"snr_{m}_{dv}"] = np.full((len(SNRS), nb), np.nan)
            out[f"eps_{m}_{dv}"] = np.full((2, len(EPSF), nb), np.nan)
    out["snr_el"] = np.full((len(SNRS), nb), np.nan)
    for b in range(nb):
        y0 = rx_block(ws, single_path(p), p, nc, a, start_sample=b * nc)
        wn = _block_noise(seed, b, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            out["snr_el"][s, b] = detectors(y, a, P, ns, extra=False)[
                "e_el"] / (KC * ns / P)
            for m in METH:
                for dv in DIVS:
                    out[f"snr_{m}_{dv}"][s, b] = estimate(y, a, P, ns // dv,
                                                          m)
            if s in (0, iwp):
                si = 0 if s == 0 else 1
                for ei, ef in enumerate(EPSF):
                    ah = a - ef * P / ns
                    for m in METH:
                        for dv in DIVS:
                            out[f"eps_{m}_{dv}"][si, ei, b] = (
                                ah + estimate(y, ah, P, ns // dv, m) - a)
    np.savez(f, a=a, **out)
    return f, time.time() - t0


EPSA = (0.0, 1e-3, 2e-3, 3e-3, 4e-3, 5e-3)     # absolute offsets (S3 range)


def _range_task(args):
    """ls and a1 with N_s = N_seg/2, N_seg/4 at absolute offsets EPSA
    (feedforward from a_hat = a - eps), WP and noiseless, same blocks."""
    f, st, seed, nb = args
    t0 = time.time()
    S, a, p, ws = setup(st, seed)
    nc, ns = S["nc"], S["ns"]
    amps = _noise_amp(p, (float("inf"), 4.0))
    out = {f"rng_{m}_{dv}": np.full((2, len(EPSA), nb), np.nan)
           for m in METH for dv in (2, 4)}
    for b in range(nb):
        y0 = rx_block(ws, single_path(p), p, nc, a, start_sample=b * nc)
        wn = _block_noise(seed, b, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            for ei, ea in enumerate(EPSA):
                ah = a - ea
                for m in METH:
                    for dv in (2, 4):
                        out[f"rng_{m}_{dv}"][s, ei, b] = (
                            ah + estimate(y, ah, P, ns // dv, m) - a)
    np.savez(f, a=a, **out)
    return f, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    raw = RES / ("quick" if q else "") / "phase_raw"
    raw.mkdir(parents=True, exist_ok=True)
    R, nb = (1, 3) if q else (30, 10)
    run(_ff_task, [(str(raw / f"ff_{st}_{r}.npz"), st, 1600 + r, nb)
                   for st in SETTINGS for r in range(R)], args.procs, "ff")
    run(_range_task, [(str(raw / f"rg_{st}_{r}.npz"), st, 1600 + r, nb)
                      for st in ("ac20", "ac10") for r in range(R)],
        args.procs, "range")


if __name__ == "__main__":
    main()
