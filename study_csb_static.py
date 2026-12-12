"""
Step 9, Part B: static Doppler, Socheleau's CSB estimator vs the loop.

All on the loop's fs = 4 MHz stream (OCDM, single path, the repo's SNR),
constant a_true per trial / run, T_obs = L = M N_c, N_c = 24000, M in
{1, 4, 10}. SNR grid -4 .. 16 dB in 2 dB steps (WP = 4 dB) plus noiseless.

Methods
  CSB-2D centre  Socheleau's estimator (mu1, mu2) reported at the window
                 centre: a_c = mu1 + mu2 T_obs - 1 (main CSB-2D curve).
  CSB-2D start   the same fit, mu1 - 1 (Doppler at the window start, as
                 published).
  CSB-1D         mu2 = 0 fixed: our restriction, not Socheleau's method.
  loop (spec.)   the specified loop: N_c = 24000, N_seg = 2048, first order,
                 g = 2/(1 + M), started at a_true, steady state.
  loop coherent  block length N_c = L, g = 1, N_seg in {2048, 4096, ...}
                 (powers of 2 with N_seg < L/2, the detector's limit:
                 N_c - N_seg + 1 > N_lag = N_seg). Two blocks: from a_true
                 (block 0, gives sigma_e/K_d) and from that estimate
                 (block 1: the g = 1 steady state, memory one block).
                 CSB uses the same block-1 samples and noise.

Parts
  kd      noiseless open-loop K_d0 (a_hat = a +- 0.02 P/N_seg) and S-curves
          (+-1.5 P/N_seg) for every coherent (L, N_seg); manual one-step
          update == run_loop_det -> results/csb_kd0.json, csb_kd.md
  B       tasks (one raw file each, results/csb_raw/, --resume):
          T   CSB + coherent loops, a ~ U[-a_max, a_max] ("u") and
              a ~ U[-3.5e-4, 3.5e-4] ("s", the folded-harmonic region)
          L   specified loop runs ("u" and "s")
          S1  CSB-1D at T_obs = 1 s (N = 4e6), full SNR grid
          S2  CSB-2D at T_obs = 1 s, WP and 12 dB
          OS  check variant: CSB at 5 fs from the continuous-time model,
              same trials (a, waveform) as T, WP and 12 dB, M = 1, 10
  report  (after the run)

Usage: .venv\\Scripts\\python.exe study_csb_static.py --part kd|B|report
       [--quick] [--resume] [--procs 3] [--budget 9000] [--only T,L,...]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import (preset_noisy_22jan, OCDMWaveform, single_path,
                          FirstOrderFilter, run_loop_det, open_loop_det,
                          cost_function_dc)
from ocdm_doppler import discriminator as disc
from ocdm_doppler.channel import rx_block
from ocdm_doppler.doppler_profile import ConstantDoppler
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.gearshift import kd0_analytic
from ocdm_doppler.csb_socheleau import (CSBConfig, csb_estimate,
                                        received_stream)

RES = Path(__file__).parent / "results"
N_C = 24000
P = 20
FS = 4e6
WP = 4.0
MS = (1, 4, 10)
A_MAX = 10.0 / 1500
A_SMALL = 3.5e-4
SNRS = tuple(float(s) for s in range(-4, 17, 2)) + (float("inf"),)
SNRS_OS = (WP, 12.0)
N_1S = 4_000_000
A_KD = 5.1542e-4


def nsegs(L):
    out, n = [], 2048
    while n < L / 2:
        out.append(n)
        n *= 2
    return out


def base(a=0.0):
    return preset_noisy_22jan(float("inf")).with_(cbsfs_deltas=(0,),
                                                  a_true=a)


def trial_a(M, i, arange):
    rng = np.random.default_rng([M, i, 0x5C0B, 0 if arange == "u" else 1])
    lim = A_MAX if arange == "u" else A_SMALL
    return float(rng.uniform(-lim, lim))


def trial_seed(M, i, arange):
    return 100000 * M + i + (0 if arange == "u" else 50000)


def e_one(y, a_hat, dp, ns):
    d = 0.25 / ns
    ap = disc.predicted_alpha(a_hat, dp, 1)
    c = cost_function_dc(y, np.array([ap + d, ap - d]), dp, N_seg=ns)
    return float(disc.error_from_costs(c[0], c[1]))


def csb_all(z, fs, Pp, T):
    """CSB-2D (start, centre) and CSB-1D estimates of a."""
    r2 = csb_estimate(z, CSBConfig(P=Pp, fs=fs, variant="2d"))
    r1 = csb_estimate(z, CSBConfig(P=Pp, fs=fs, variant="1d"))
    return dict(start=r2.a_hat, centre=r2.a_hat + r2.mu2 * T, mu2=r2.mu2,
                it2=r2.n_iter, cap2=r2.capped, d1=r1.a_hat, it1=r1.n_iter,
                cap1=r1.capped)


# ---------------------------------------------------------------------------
# part kd
# ---------------------------------------------------------------------------
def _kd_task(args):
    L, ns, nb, quick = args
    t0 = time.time()
    p = base(A_KD)
    d = 0.02 * P / ns
    e = open_loop_det(p, OCDMWaveform(), single_path(p), ConstantDoppler(A_KD),
                      A_KD + np.array([-d, 0.0, d]), nb, dets=(cost_function_dc,),
                      N_c=L, N_seg=ns, seed=1000)[0, 0]
    K = (e[:, 0] - e[:, 2]) / (2 * d)
    offs = np.linspace(-1.5, 1.5, 13 if quick else 61) * P / ns
    S = []
    for ch in np.array_split(offs, max(1, offs.size // 8)):
        S.append(open_loop_det(p, OCDMWaveform(), single_path(p),
                               ConstantDoppler(A_KD), A_KD + ch,
                               2 if quick else 4, dets=(cost_function_dc,),
                               N_c=L, N_seg=ns, seed=1001)[0, 0].mean(0))
    return dict(L=L, ns=ns, K=float(K.mean()),
                K_se=float(K.std(ddof=1) / math.sqrt(K.size)),
                offs=offs.tolist(), S=np.concatenate(S).tolist(),
                dur=time.time() - t0)


def check_manual_vs_runner():
    """The manual two-block update of the T tasks == run_loop_det."""
    L, ns, a, seed = 48000, 4096, -2.345e-3, 77
    p = base(a)
    ws = OCDMWaveform().signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    K = kd0_analytic(ns, P)
    r = run_loop_det(p, OCDMWaveform(), single_path(p), a,
                     [FirstOrderFilter(1 / K, a)], 2, snrs=(WP,), N_c=L,
                     N_seg=ns, dets=cost_function_dc, seed=seed)
    amp = _noise_amp(p, (WP,))[0]
    ah = a
    out = []
    for b in (0, 1):
        y = rx_block(ws, single_path(p), p, L, a, start_sample=b * L) \
            + amp * _block_noise(seed, b, L)
        ah = ah + e_one(y, ah, dp, ns) / K
        out.append(ah)
    z1 = received_stream(p, OCDMWaveform(), single_path(p), a, 1, L, WP,
                         seed, start_block=1)
    dz = np.max(np.abs(z1 - y))
    return float(np.max(np.abs(np.array(out) - r.a_hat[0, 0, 1:]))), float(dz)


def part_kd(args):
    t0 = time.time()
    tasks = [(M * N_C, ns, 4 if args.quick else 20, args.quick)
             for M in MS for ns in nsegs(M * N_C)]
    if args.quick:
        tasks = tasks[:2] + tasks[-1:]
    with Pool(args.procs) as pool:
        res = []
        for r in pool.imap_unordered(_kd_task, tasks):
            print(f"  L = {r['L']}, N_seg = {r['ns']}: K_d0 = {r['K']:.1f} "
                  f"({r['dur']:.0f} s)", flush=True)
            res.append(r)
    res.sort(key=lambda r: (r["L"], r["ns"]))
    da, dz = check_manual_vs_runner()
    q = "quick/" if args.quick else ""
    (RES / q).mkdir(exist_ok=True)
    json.dump({f"{r['L']}_{r['ns']}": r["K"] for r in res},
              open(RES / f"{q}csb_kd0.json", "w"), indent=1)
    json.dump(res, open(RES / f"{q}csb_kd_scurves.json", "w"))
    print(f"manual update vs run_loop_det: max |diff a_hat| = {da:.1e}; "
          f"received_stream vs manual block: {dz:.1e}")
    print(f"part kd: {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# part B tasks
# ---------------------------------------------------------------------------
def _T_task(args):
    f, M, arange, i0, i1, kd = args
    t0 = time.time()
    L = M * N_C
    T = L / FS
    NS = nsegs(L)
    rec = {k: [] for k in ("a", "seed", "csb", "e0", "one", "loop")}
    for i in range(i0, i1):
        a, seed = trial_a(M, i, arange), trial_seed(M, i, arange)
        p = base(a)
        ws = OCDMWaveform().signal(p, seed)
        dp = detector_params(p, ws.P_samp)
        ch = single_path(p)
        amps = _noise_amp(p, SNRS)
        y0 = [rx_block(ws, ch, p, L, a, start_sample=b * L) for b in (0, 1)]
        w = [_block_noise(seed, b, L) for b in (0, 1)]
        csb, e0, one, loop = [], [], [], []
        for amp in amps:
            y = [y0[b] + amp * w[b] for b in (0, 1)]
            c = csb_all(np.abs(y[1]) ** 2, FS, P, T)
            csb.append([c[k] - (a if k in ("start", "centre", "d1") else 0)
                        for k in ("start", "centre", "d1", "mu2", "it2",
                                  "cap2", "it1", "cap1")])
            r0, r1, r2 = [], [], []
            for ns in NS:
                K = kd[f"{L}_{ns}"]
                e = e_one(y[0], a, dp, ns)
                ah1 = a + e / K
                ah2 = ah1 + e_one(y[1], ah1, dp, ns) / K
                r0.append(e), r1.append(ah1 - a), r2.append(ah2 - a)
            e0.append(r0), one.append(r1), loop.append(r2)
        for k, v in (("a", a), ("seed", seed), ("csb", csb), ("e0", e0),
                     ("one", one), ("loop", loop)):
            rec[k].append(v)
    np.savez(f, nsegs=np.array(NS), snrs=np.array(SNRS),
             **{k: np.array(v) for k, v in rec.items()})
    return f, time.time() - t0


def _L_task(args):
    f, r, arange, nb, kd2048 = args
    t0 = time.time()
    a, seed = trial_a(0, r, arange), trial_seed(0, r, arange) + 7
    p = base(a)
    fl = [FirstOrderFilter(2 / (1 + M) / kd2048, a, label=f"M={M}")
          for M in MS]
    res = run_loop_det(p, OCDMWaveform(), single_path(p), a, fl, nb,
                       snrs=SNRS, N_c=N_C, N_seg=2048,
                       dets=cost_function_dc, seed=seed)
    np.savez(f, a=a, err=res.a_hat[:, :, 1:] - a, e=res.e,
             snrs=np.array(SNRS))
    return f, time.time() - t0


def _S1_task(args):
    f, i0, i1 = args
    t0 = time.time()
    T = N_1S / FS
    out = []
    for i in range(i0, i1):
        a, seed = trial_a(1000, i, "u"), trial_seed(1000, i, "u")
        p = base(a)
        ws = OCDMWaveform().signal(p, seed)
        y0 = rx_block(ws, single_path(p), p, N_1S, a)
        w = _block_noise(seed, 0, N_1S)
        row = []
        for amp in _noise_amp(p, SNRS):
            r = csb_estimate(np.abs(y0 + amp * w) ** 2,
                             CSBConfig(P=P, fs=FS, variant="1d"))
            row.append((r.a_hat - a, r.n_iter, r.capped))
        out.append((a, row))
        del y0, w
    np.savez(f, a=np.array([o[0] for o in out]),
             res=np.array([o[1] for o in out]), snrs=np.array(SNRS), T=T)
    return f, time.time() - t0


def _S2_task(args):
    f, i, snr = args
    t0 = time.time()
    T = N_1S / FS
    a, seed = trial_a(2000, i, "u"), trial_seed(2000, i, "u")
    p = base(a)
    ws = OCDMWaveform().signal(p, seed)
    y = rx_block(ws, single_path(p), p, N_1S, a) \
        + _noise_amp(p, (snr,))[0] * _block_noise(seed, 0, N_1S)
    r = csb_estimate(np.abs(y) ** 2, CSBConfig(P=P, fs=FS, variant="2d"))
    np.savez(f, a=a, snr=snr, start=r.a_hat - a,
             centre=r.a_hat + r.mu2 * T - a, mu2=r.mu2, it=r.n_iter,
             cap=r.capped)
    return f, time.time() - t0


def _OS_task(args):
    f, M, i0, i1 = args
    t0 = time.time()
    L, os_ = M * N_C, 5
    T = L / FS
    out = []
    for i in range(i0, i1):
        a, seed = trial_a(M, i, "u"), trial_seed(M, i, "u")
        p = base(a)
        r0 = received_stream(p, OCDMWaveform(), single_path(p), a, 1, L,
                             seed=seed, start_block=1, oversample=os_)
        # noise "bandlim": the fs stream's own noise realisation (block 1),
        # ideally interpolated to 5 fs (band-limited to +-fs/2, identical at
        # the fs instants): only the signal sampling differs from the fs
        # trial. Noise "wide": white at 5 fs with the same PSD (5x the noise
        # bandwidth; received_stream's oversampled noise model).
        w1 = _block_noise(seed, 1, L)
        W1 = np.fft.fft(w1)
        Wz = np.zeros(os_ * L, dtype=complex)
        Wz[:L // 2], Wz[-(L // 2):] = W1[:L // 2], W1[-(L // 2):]
        wb = np.fft.ifft(Wz) * os_
        rng = np.random.default_rng([seed, 0x05C5B, 1])
        ww = math.sqrt(os_) * (rng.standard_normal(r0.size)
                               + 1j * rng.standard_normal(r0.size))
        # "physical": the wideband noise filtered to the signal's 99 % band
        # |f| <= 1.1 fs (ideal low-pass), (a) scaled to E|w|^2 = 2 so the
        # in-band noise power is P_n (in-band SNR = the repo's SNR; PSD
        # 1/2.2 of the fs stream's), and (b) unscaled (same PSD as the fs
        # stream; in-band power 2.2 P_n)
        fq = np.fft.fftfreq(r0.size, 1.0 / os_)         # in units of fs
        keep = np.abs(fq) <= 1.1
        Ww = np.fft.fft(ww)
        Ww[~keep] = 0.0
        wpsd = np.fft.ifft(Ww)
        wsnr = wpsd * math.sqrt(2.0 / (2.0 * os_ * keep.mean()))
        row = []
        for amp in _noise_amp(p, SNRS_OS):
            r2 = []
            for w in (wb, ww, wsnr, wpsd):
                c = csb_all(np.abs(r0 + amp * w) ** 2, os_ * FS, os_ * P, T)
                r2.append([c["start"] - a, c["centre"] - a, c["d1"] - a,
                           c["it2"], c["it1"]])
            row.append(r2)
        out.append((a, row))
    np.savez(f, a=np.array([o[0] for o in out]),
             res=np.array([o[1] for o in out]), snrs=np.array(SNRS_OS))
    return f, time.time() - t0


def run_pool(fn, tasks, procs, t0, budget, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {label}: {len(todo)} of {len(tasks)} tasks to do", flush=True)
    if not todo:
        return True
    with Pool(procs) as pool:
        for k, (f, dur) in enumerate(pool.imap_unordered(fn, todo)):
            print(f"    {label} {k + 1}/{len(todo)}: {dur:.0f}s, total "
                  f"{time.time() - t0:.0f}s", flush=True)
            if time.time() - t0 > budget:
                print("  budget reached; rerun with --resume", flush=True)
                pool.terminate()
                return False
    return True


def part_B(args):
    t0 = time.time()
    q = args.quick
    raw = RES / ("quick" if q else "") / "csb_raw"
    raw.mkdir(parents=True, exist_ok=True)
    kd = json.load(open(RES / ("quick/" if q else "") / "csb_kd0.json"))
    if q:                    # quick kd covers few configs: analytic fill-in
        for M in MS:
            for ns in nsegs(M * N_C):
                kd.setdefault(f"{M * N_C}_{ns}", kd0_analytic(ns, P))
    n_u = {1: 300, 4: 300, 10: 300}
    n_s = 100
    chunk = {1: 25, 4: 10, 10: 5}
    if q:
        n_u, n_s, chunk = {1: 2, 4: 2, 10: 2}, 1, {1: 2, 4: 2, 10: 2}
    only = set(args.only.split(",")) if args.only else None
    want = lambda k: only is None or k in only           # noqa: E731
    ok = True
    if want("T"):
        tasks = []
        for M in MS:
            for ar, n in (("u", n_u[M]), ("s", n_s)):
                for i0 in range(0, n, chunk[M]):
                    i1 = min(n, i0 + chunk[M])
                    tasks.append((str(raw / f"T_M{M}_{ar}_{i0}.npz"), M, ar,
                                  i0, i1, kd))
        tasks.sort(key=lambda t: -t[1])                  # long ones first
        ok &= run_pool(_T_task, tasks, args.procs, t0, args.budget, "T")
    if want("L"):
        nb = 12 if q else 125
        R = {"u": 2 if q else 40, "s": 1 if q else 10}
        tasks = [(str(raw / f"L_{ar}_{r}.npz"), r, ar, nb, kd["24000_2048"])
                 for ar in ("u", "s") for r in range(R[ar])]
        ok &= run_pool(_L_task, tasks, args.procs, t0, args.budget, "L")
    if want("OS"):
        n_os = {1: 2, 10: 1} if q else {1: 300, 10: 150}
        tasks = [(str(raw / f"OS_M{M}_{i0}.npz"), M, i0,
                  min(n_os[M], i0 + chunk[M])) for M in (10, 1)
                 for i0 in range(0, n_os[M], chunk[M])]
        ok &= run_pool(_OS_task, tasks, args.procs, t0, args.budget, "OS")
    if want("S1"):
        n1 = 1 if q else 100
        tasks = [(str(raw / f"S1_{i}.npz"), i, i + 1) for i in range(n1)]
        ok &= run_pool(_S1_task, tasks, args.s_procs, t0, args.budget, "S1")
    if want("S2"):
        n2 = 1 if q else 10
        tasks = [(str(raw / f"S2_{int(s)}_{i}.npz"), i, s)
                 for s in SNRS_OS for i in range(n2)]
        ok &= run_pool(_S2_task, tasks, args.s_procs, t0, args.budget, "S2")
    print(f"part B: {'done' if ok else 'stopped'}, {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("kd", "B", "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--s-procs", type=int, default=2)
    ap.add_argument("--budget", type=float, default=9000)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    if args.part == "kd":
        part_kd(args)
    elif args.part == "B":
        part_B(args)
    else:
        raise SystemExit("report: written after the Part B run")


if __name__ == "__main__":
    main()
