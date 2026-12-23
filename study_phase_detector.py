"""
Step 15 Part A: the phase-difference (Oerder-Meyr / Eynard & Laot style)
estimator and detector against our early-late detector, constant Doppler
-> results/phase_detector.md (+ figures/fig_phase_scurve.png), raw
results/phase_raw/.

Settings: "ac20" acoustic preset (20 kHz, band-limited OCDM), N_c 20000,
N_seg 6144 (Step 13-14 final stage); "ac10" N_c 10000, N_seg 3072; "wide"
the Step 12 setting (22-Jan preset, wide OCDM model at 4 MHz, N_c 24000,
N_seg 8192). Detectors (ocdm_doppler/phase_detector.py) on the same blocks:
early-late e/K_d0, e_phc (phase of the lag sum at alpha_hat), e_phpm
(phase from our two probes, free), A1 on non-overlapping segments
(a1_sum, a1_unwrapped).

Parts: scurve (noiseless, eps in +-1.5 P/N_seg), sigma (eps = 0, SNR label
-10..20 dB + noiseless), loop (block loop from a_hat = a, first order
p = 0.8 and g = 1, second order cd p1 = 0.8; detectors el, phpm, phc;
WP and noiseless), report.

Usage: .venv\\Scripts\\python.exe study_phase_detector.py --part
       scurve|sigma|loop|report [--quick] [--procs 4]
"""

from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import (OCDMBLWaveform, single_path, preset_acoustic,
                          preset_noisy_22jan)
from ocdm_doppler import loop_filters as lf
from ocdm_doppler.waveforms import OCDMWaveform
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.phase_detector import detectors
from study_pipeline_checks import free_gb

RES = Path(__file__).parent / "results"
P = 20
KC = 2 * (4 - math.pi)
SETTINGS = {
    "ac20": dict(nc=20000, ns=6144, amax=1e-3, label="acoustic 20 kHz, "
                 "N_c 20000 (1 s), N_seg 6144"),
    "ac10": dict(nc=10000, ns=3072, amax=1e-3, label="acoustic 20 kHz, "
                 "N_c 10000 (0.5 s), N_seg 3072"),
    "wide": dict(nc=24000, ns=8192, amax=6.67e-3, label="Step 12: wide "
                 "model, 4 MHz, N_c 24000 (6 ms), N_seg 8192"),
}
SNRS = (float("inf"), 20.0, 15.0, 10.0, 7.0, 4.0, 2.0, 0.0, -3.0, -6.0,
        -10.0)
EPS = np.linspace(-1.5, 1.5, 61)            # in units of P/N_seg
DETS = ("e_el", "e_phc", "e_phpm", "a1_sum", "a1_unwrapped")
d8 = lf.equal_BL_design(0.8, 1.0)
FILTERS = (("1st p=0.8", 1, 0.2, 0.0), ("1st g=1", 1, 1.0, 0.0),
           ("2nd cd p1=0.8", 2, d8.g1, d8.g2))
LOOP_DETS = ("e_el", "e_phpm", "e_phc")


def setup(st, seed):
    S = SETTINGS[st]
    rng = np.random.default_rng([seed, 0x15A])
    a = float(rng.uniform(-S["amax"], S["amax"]))
    if st == "wide":
        p = preset_noisy_22jan().with_(a_true=a, snr_db=float("inf"))
        wf = OCDMWaveform()
    else:
        p = preset_acoustic(a_true=a)
        wf = OCDMBLWaveform()
    return S, a, p, wf.signal(p, seed)


def scale(name, e, ns):
    return e / (KC * ns / P) if name == "e_el" else e


def _scurve_task(args):
    f, st, seed, nb = args
    t0 = time.time()
    S, a, p, ws = setup(st, seed)
    nc, ns = S["nc"], S["ns"]
    h = P / ns
    out = {d: np.full((nb, EPS.size), np.nan) for d in DETS}
    for b in range(nb):
        y = rx_block(ws, single_path(p), p, nc, a, start_sample=b * nc)
        for i, e in enumerate(EPS):
            r = detectors(y, a - e * h, P, ns)
            for d in DETS:
                if d in r:
                    out[d][b, i] = scale(d, r[d], ns)
    np.savez(f, a=a, **out)
    return f, time.time() - t0


def _sigma_task(args):
    f, st, seed, nb = args
    t0 = time.time()
    S, a, p, ws = setup(st, seed)
    nc, ns = S["nc"], S["ns"]
    amps = _noise_amp(p, SNRS)
    out = {d: np.full((len(SNRS), nb), np.nan) for d in DETS}
    for b in range(nb):
        y0 = rx_block(ws, single_path(p), p, nc, a, start_sample=b * nc)
        wn = _block_noise(seed, b, nc)
        for s, amp in enumerate(amps):
            r = detectors(y0 + amp * wn, a, P, ns)
            for d in DETS:
                if d in r:
                    out[d][s, b] = scale(d, r[d], ns)
    np.savez(f, a=a, **out)
    return f, time.time() - t0


def _loop_task(args):
    f, st, seed, nb = args
    t0 = time.time()
    S, a, p, ws = setup(st, seed)
    nc, ns = S["nc"], S["ns"]
    snrs = (float("inf"), 4.0)
    amps = _noise_amp(p, snrs)
    keys = [(fi, d, s) for fi in range(len(FILTERS)) for d in LOOP_DETS
            for s in range(len(snrs))]
    st_ = {k: [a, 0.0] for k in keys}               # a_hat, b_hat
    filt = {k: np.zeros(nb) for k in keys}
    for b in range(nb):
        y0 = rx_block(ws, single_path(p), p, nc, a, start_sample=b * nc)
        wn = _block_noise(seed, b, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            for fi, (_, o, g1, g2) in enumerate(FILTERS):
                for d in LOOP_DETS:
                    k = (fi, d, s)
                    ah, bh = st_[k]
                    r = detectors(y, ah, P, ns, extra=(d == "e_phc"))
                    x = scale(d, r[d], ns)          # error in units of a
                    filt[k][b] = ah + g1 * x
                    if o == 2:
                        bh += g2 * x
                        ah = ah + bh + g1 * x
                    else:
                        ah = ah + g1 * x
                    st_[k] = [ah, bh]
    np.savez(f, a=a, **{f"f{fi}_{d}_s{s}": v for (fi, d, s), v in
                        filt.items()})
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
            print(f"    {label} {k + 1}/{len(todo)} {Path(f).stem}: {d:.0f}"
                  f" s, total {time.time() - t0:.0f} s, {fg:.2f} GB free",
                  flush=True)
            if fg < 1.0:
                pool.terminate()
                raise SystemExit(f"STOP: free memory {fg:.2f} GB < 1 GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=("scurve", "sigma", "loop", "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    raw = RES / ("quick" if q else "") / "phase_raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.part == "scurve":
        R, nb = (1, 1) if q else (4, 5)
        run(_scurve_task, [(str(raw / f"sc_{st}_{r}.npz"), st, 1500 + r, nb)
                           for st in SETTINGS for r in range(R)],
            args.procs, "scurve")
    elif args.part == "sigma":
        R, nb = (1, 3) if q else (30, 10)
        run(_sigma_task, [(str(raw / f"sg_{st}_{r}.npz"), st, 1600 + r, nb)
                          for st in SETTINGS for r in range(R)],
            args.procs, "sigma")
    elif args.part == "loop":
        R, nb = (1, 6) if q else (20, 60)
        run(_loop_task, [(str(raw / f"lp_{st}_{r}.npz"), st, 1700 + r, nb)
                         for st in SETTINGS for r in range(R)],
            args.procs, "loop")
    else:
        import report_phase_detector as rp
        rp.main(q)


if __name__ == "__main__":
    main()
