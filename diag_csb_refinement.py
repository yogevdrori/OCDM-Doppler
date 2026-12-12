"""
Step 9 diagnostic: where does the one-block refinement lose ~1.2x against
CSB-1D (results/csb_static.md)?

On the same trials, waveforms and noise as study_csb_static.py's T tasks
(set "u", first n trials; WP and 12 dB; M = 1, 4, 10; N_seg = the
refinement's best at the WP: 8192 / 32768 / 32768), block 1 (the block CSB
sees):

  CSB-1D        stored in the T raw files (recomputed on a few trials as a
                check)
  argmax C      the argmax of our cost |C(alpha)| (DC-removed CB-SFS,
                Delta = {0}, same N_seg) over a, no discriminator: grid of
                61 points over +-3 P/N_seg around the refinement estimate,
                then 31 points over +-0.15 P/N_seg, then 21 over
                +-0.01 P/N_seg around the running maximum, parabolic
                interpolation of the last three
  refinement    a_hat after block 1 (g = 1) as in T, for delta = 0.1, 0.25
                (the T value), 0.5 of 1/N_seg; K_d0 for each delta measured
                noiseless (open loop, a_hat = a +- 0.02 P/N_seg)

Usage: .venv\\Scripts\\python.exe diag_csb_refinement.py [--quick]
       [--procs 2] [--trials 150]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import (OCDMWaveform, single_path, open_loop_det,
                          cost_function_dc)
from ocdm_doppler import discriminator as disc
from ocdm_doppler.channel import rx_block
from ocdm_doppler.doppler_profile import ConstantDoppler
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from study_csb_static import (N_C, P, WP, base, trial_a, trial_seed,
                              A_KD, SNRS)
from study_csb_static_report import load_T, boot_rmse

RES = Path(__file__).parent / "results"
BEST = {1: 8192, 4: 32768, 10: 32768}
DFRAC = (0.1, 0.25, 0.5)
SN = (WP, 12.0)


def cost_a(y, a_vals, dp, ns):
    """|C| at the cycle frequencies of the a values (chunks of 16)."""
    al = disc.predicted_alpha(np.asarray(a_vals), dp, 1)
    return np.concatenate([cost_function_dc(y, al[i:i + 16], dp, N_seg=ns)
                           for i in range(0, al.size, 16)])


def argmax_cost(y, a0, dp, ns):
    h = P / ns
    c = a0
    for half, n in ((3 * h, 61), (0.15 * h, 31), (0.01 * h, 21)):
        x = c + np.linspace(-half, half, n)
        J = cost_a(y, x, dp, ns)
        k = int(np.argmax(J))
        c = x[k]
    k = min(max(k, 1), n - 2)
    y0, y1, y2 = J[k - 1], J[k], J[k + 1]
    den = y0 - 2 * y1 + y2
    step = x[1] - x[0]
    return x[k] + (0.5 * (y0 - y2) / den * step if den < 0 else 0.0)


def e_one(y, a_hat, dp, ns, d):
    ap = disc.predicted_alpha(a_hat, dp, 1)
    c = cost_function_dc(y, np.array([ap + d, ap - d]), dp, N_seg=ns)
    return float(disc.error_from_costs(c[0], c[1]))


def kd_delta(M, ns, frac, nb):
    L = M * N_C
    p = base(A_KD)
    dd = 0.02 * P / ns
    e = open_loop_det(p, OCDMWaveform(), single_path(p), ConstantDoppler(A_KD),
                      A_KD + np.array([-dd, dd]), nb, dets=(cost_function_dc,),
                      N_c=L, N_seg=ns, delta=frac / ns, seed=1000)[0, 0]
    return float(((e[:, 0] - e[:, 1]) / (2 * dd)).mean())


def _task(args):
    M, i0, i1, kds = args
    t0 = time.time()
    L, ns = M * N_C, BEST[M]
    out = []
    for i in range(i0, i1):
        a, seed = trial_a(M, i, "u"), trial_seed(M, i, "u")
        p = base(a)
        ws = OCDMWaveform().signal(p, seed)
        dp = detector_params(p, ws.P_samp)
        ch = single_path(p)
        y0 = [rx_block(ws, ch, p, L, a, start_sample=b * L) for b in (0, 1)]
        w = [_block_noise(seed, b, L) for b in (0, 1)]
        row = []
        for amp in _noise_amp(p, SN):
            y = [y0[b] + amp * w[b] for b in (0, 1)]
            ref = []
            for fr, K in zip(DFRAC, kds):
                ah1 = a + e_one(y[0], a, dp, ns, fr / ns) / K
                ah2 = ah1 + e_one(y[1], ah1, dp, ns, fr / ns) / K
                ref.append(ah2 - a)
            am = argmax_cost(y[1], a + ref[1], dp, ns) - a
            row.append(ref + [am])
        out.append(row)
    return M, i0, np.array(out), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--trials", type=int, default=150)
    args = ap.parse_args()
    t0 = time.time()
    n = 4 if args.quick else args.trials
    chunk = {1: 25, 4: 10, 10: 5}
    nb = 4 if args.quick else 20
    # delta = 0.25: the K_d0 the T tasks used (reproduces them exactly)
    kd_t = json.load(open(RES / "csb_kd0.json"))
    kds = {M: [kd_t[f"{M * N_C}_{BEST[M]}"] if fr == 0.25 else
               kd_delta(M, BEST[M], fr, nb) for fr in DFRAC] for M in BEST}
    print("K_d0(delta):", {M: [f"{k:.1f}" for k in v] for M, v in kds.items()},
          f"[{time.time() - t0:.0f} s]", flush=True)
    tasks = [(M, i0, min(n, i0 + chunk[M]), kds[M]) for M in (10, 4, 1)
             for i0 in range(0, n, chunk[M])]
    res = {M: {} for M in BEST}
    with Pool(args.procs) as pool:
        for M, i0, r, d in pool.imap_unordered(_task, tasks):
            res[M][i0] = r
            print(f"  M = {M}, trials {i0}..: {d:.0f} s "
                  f"[{time.time() - t0:.0f} s]", flush=True)
    out = ["# Diagnostic: one-block refinement vs CSB-1D\n",
           "Generated by `diag_csb_refinement.py`" +
           (" --quick" if args.quick else "") + ". Same trials, waveforms "
           "and noise as the T tasks of `study_csb_static.py` (set \"u\", "
           f"first {n} trials), block 1. N_seg = the refinement's best at the "
           "WP. argmax C: three-stage grid (±3, ±0.15, ±0.01 P/N_seg) + "
           "parabolic interpolation, no discriminator. Refinement: g = 1 from "
           "the block-0 estimate (as in T), K_d0 measured noiseless for each "
           "δ. Ratios: paired bootstrap SE.\n",
           "| M | N_seg | δ·N_seg: K_d0 measured |\n|---|---|---|"]
    for M in BEST:
        out.append(f"| {M} | {BEST[M]} | " + ", ".join(
            f"{fr}: {k:.1f}" for fr, k in zip(DFRAC, kds[M])) + " |")
    out.append("")
    out.append("| M | SNR | CSB-1D | argmax C | refinement δ = 0.1 | δ = 0.25 "
               "(T) | δ = 0.5 | argmax C / CSB-1D | refinement(0.25) / "
               "argmax C |\n|---|---|---|---|---|---|---|---|---|")
    for M in BEST:
        r = np.concatenate([res[M][k] for k in sorted(res[M])])
        T = load_T(RES / "csb_raw", M, "u")
        # consistency: delta = 0.25 refinement == the stored T value
        j = list(T["nsegs"]).index(BEST[M])
        for si, snr in enumerate(SN):
            s = SNRS.index(snr)
            csb = T["csb"][:n, s, 2]
            ref_t = T["loop"][:n, s, j]
            dmax = float(np.max(np.abs(r[:, si, 1] - ref_t)))
            cols = [csb, r[:, si, 3], r[:, si, 0], r[:, si, 1], r[:, si, 2]]
            rm = [boot_rmse(c) for c in cols]
            rng = np.random.default_rng(5)
            idx = rng.integers(0, n, (2000, n))

            def ratio(u, v):
                q = (np.sqrt(np.mean(u[idx] ** 2, 1))
                     / np.sqrt(np.mean(v[idx] ** 2, 1)))
                return (math.sqrt(np.mean(u ** 2)) / math.sqrt(np.mean(v ** 2)),
                        float(np.std(q)))
            r1, r2 = ratio(cols[1], csb), ratio(cols[3], cols[1])
            out.append(f"| {M} | {snr:g} | " + " | ".join(
                f"{x:.2e} ± {e:.0e}" for x, e in rm)
                + f" | {r1[0]:.3f} ± {r1[1]:.3f} | {r2[0]:.3f} ± {r2[1]:.3f} |")
            print(f"  M = {M}, SNR {snr:g}: refinement(0.25) vs stored T: "
                  f"max |diff| = {dmax:.1e}")
    out.append(f"\nRun time {time.time() - t0:.0f} s.\n")
    name = RES / ("quick/" if args.quick else "") / "csb_diag_refinement.md"
    name.parent.mkdir(exist_ok=True)
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
