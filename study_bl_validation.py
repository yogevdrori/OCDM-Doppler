"""
Step 10, Part B: key numbers on the wide and the band-limited OCDM model,
same realisations (data seeds, noise, a_true, profiles) on both.

Parts
  sens    kernel sensitivity against the band-limited floors: noiseless
          CSB-1D (M = 1, 10) and the noiseless one-block e/K_d0 (N_c 24000,
          N_seg 2048, from a_true), K = 128 vs K = 256, 8 seeds
  kd      B1: noiseless open-loop K_d0 (a_hat = a +- 0.02 P/N_seg, 20
          blocks) and S-curves (+-1.5 P/N_seg) at (L, N_seg) = (24000,
          2048), (24000, 8192), (240000, 32768), both models
          -> results/bl_kd0.json
  B       tasks (one raw file each, results/bl_raw/, --resume):
          T   B2 + B3: the Step 9 trials (set "u", same a_true and seeds),
              M = 1 and 10, SNR WP / 12 dB / noiseless: CSB-1D, CSB-2D
              (centre and start) on block 1; one-block refinement at the
              Step 9 best N_seg (8192 / 32768): block 0 from a_true, block
              1 from that estimate; M = 1 also N_seg 2048 (block 0 gives
              sigma_e/K_d of the specified detector)
          L   B3: the specified loop (N_c 24000, N_seg 2048, g = 2/(1+M),
              M = 1 and 10), the Step 9 runs, 125 blocks
          G   B4: Step 8 final design (c) (512 -> 1024 first order p 0.9,
              second-order critically damped final stage with the B_L of
              p = 0.8, b_hat from the slope, indicator 2) on the first
              n Part C motion profiles, 3 s, noiseless and WP
          MP  B5: Step 7 multipath (exponential PDP D_max 8, 4 paths,
              fixed gains, power-normalised per model), a = 5.1542e-4,
              open loop at a_hat = a, a +- 2e-4 (K_d from the secant)
  The wide model is waveforms.OCDMWaveform; the band-limited model
  signal_bl.OCDMBLWaveform(K, beta) (default K = 128, beta = 6; --K).

Usage: .venv\\Scripts\\python.exe study_bl_validation.py --part
       sens|kd|B [--quick] [--procs 4] [--only T,L,G,MP] [--K 128]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import (OCDMWaveform, OCDMBLWaveform, single_path,
                          exponential_pdp, FirstOrderFilter, run_loop_det,
                          open_loop_det, cost_function_dc, normalised_params)
from ocdm_doppler.channel import rx_block
from ocdm_doppler.doppler_profile import ConstantDoppler
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.gearshift import TimeLock
from ocdm_doppler.gearshift2 import Stage2, GearConfig2, run_gearshift2
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate
from study_csb_static import (N_C, P, FS, WP, base, trial_a, trial_seed,
                              csb_all, e_one, A_KD)

RES = Path(__file__).parent / "results"
SN = (WP, 12.0, float("inf"))
BEST = {1: 8192, 10: 32768}
KD_CASES = ((24000, 2048), (24000, 8192), (240000, 32768))
A_MP = 5.1542e-4


def model(name, K=128, beta=6.0):
    return OCDMWaveform() if name == "wide" else OCDMBLWaveform(K=K,
                                                                beta=beta)


# ---------------------------------------------------------------------------
# sens
# ---------------------------------------------------------------------------
def _sens_task(args):
    seed, K = args
    t0 = time.time()
    a = trial_a(1, seed, "u")
    p = base(a)
    out = {}
    wf = OCDMBLWaveform(K=K)
    ws = wf.signal(p, 7000 + seed)
    dp = detector_params(p, ws.P_samp)
    y = rx_block(ws, single_path(p), p, 10 * N_C, a)
    from ocdm_doppler.gearshift import kd0_analytic
    out["loop"] = e_one(y[:N_C], a, dp, 2048) / kd0_analytic(2048, P)
    for M in (1, 10):
        z = np.abs(y[:M * N_C]) ** 2
        out[f"csb{M}"] = csb_estimate(z, CSBConfig(variant="1d")).a_hat - a
    return seed, K, out, time.time() - t0


def part_sens(args):
    seeds = range(3 if args.quick else 8)
    tasks = [(s, K) for s in seeds for K in (128, 256)]
    res = {}
    with Pool(args.procs) as pool:
        for s, K, o, d in pool.imap_unordered(_sens_task, tasks):
            res[s, K] = o
            print(f"  seed {s}, K {K}: {d:.0f} s", flush=True)
    lines = ["# Step 10 Part B: kernel sensitivity (K = 128 vs 256)\n",
             f"Noiseless, single path, {len(seeds)} seeds (a_true and "
             "seeds as the Step 9 trials, data seed + 7000). Floor = rms "
             "error with K = 128; difference = rms over seeds of "
             "(estimate K = 128 − estimate K = 256).\n",
             "| quantity | band-limited floor (K = 128) | rms difference | "
             "difference / floor | > 10 %? |\n|---|---|---|---|---|"]
    switch = False
    for q, lab in (("loop", "one-block e/K_d0, N_c 24000, N_seg 2048"),
                   ("csb1", "CSB-1D, M = 1"), ("csb10", "CSB-1D, M = 10")):
        e1 = np.array([res[s, 128][q] for s in seeds])
        e2 = np.array([res[s, 256][q] for s in seeds])
        fl = math.sqrt(np.mean(e1 ** 2))
        df = math.sqrt(np.mean((e1 - e2) ** 2))
        big = df > 0.1 * fl
        switch |= big
        lines.append(f"| {lab} | {fl:.2e} | {df:.2e} | {df / fl:.3f} | "
                     f"{'yes' if big else 'no'} |")
    lines.append(f"\nDecision rule (Yogev): switch to K = 256 if any "
                 f"difference exceeds 10 % of the band-limited floor: "
                 f"**{'switch to K = 256' if switch else 'keep K = 128'}**.\n")
    q = "quick/" if args.quick else ""
    (RES / q).mkdir(exist_ok=True)
    (RES / q / "bl_sensitivity.md").write_text("\n".join(lines),
                                               encoding="utf-8")
    print("\n".join(lines[2:]))


# ---------------------------------------------------------------------------
# kd
# ---------------------------------------------------------------------------
def _kd_task(args):
    mname, L, ns, nb, ns_s, K = args
    t0 = time.time()
    wf = model(mname, K)
    p = base(A_KD)
    d = 0.02 * P / ns
    e = open_loop_det(p, wf, single_path(p), ConstantDoppler(A_KD),
                      A_KD + np.array([-d, 0.0, d]), nb,
                      dets=(cost_function_dc,), N_c=L, N_seg=ns,
                      seed=1000)[0, 0]
    Kd = (e[:, 0] - e[:, 2]) / (2 * d)
    offs = np.linspace(-1.5, 1.5, ns_s) * P / ns
    S = []
    for ch in np.array_split(offs, max(1, offs.size // 16)):
        S.append(open_loop_det(p, wf, single_path(p), ConstantDoppler(A_KD),
                               A_KD + ch, 2, dets=(cost_function_dc,),
                               N_c=L, N_seg=ns, seed=1001)[0, 0].mean(0))
    return dict(model=mname, L=L, ns=ns, K=float(Kd.mean()),
                K_se=float(Kd.std(ddof=1) / math.sqrt(Kd.size)),
                offs=offs.tolist(), S=np.concatenate(S).tolist(),
                dur=time.time() - t0)


def part_kd(args):
    nb, ns_s = (4, 13) if args.quick else (20, 61)
    tasks = [(m, L, ns, nb, ns_s, args.K) for m in ("wide", "bl")
             for L, ns in KD_CASES]
    res = []
    with Pool(args.procs) as pool:
        for r in pool.imap_unordered(_kd_task, tasks):
            print(f"  {r['model']} L {r['L']} N_seg {r['ns']}: K_d0 = "
                  f"{r['K']:.1f} ± {r['K_se']:.1f} ({r['dur']:.0f} s)",
                  flush=True)
            res.append(r)
    q = "quick/" if args.quick else ""
    (RES / q).mkdir(exist_ok=True)
    json.dump(res, open(RES / q / "bl_kd0.json", "w"))


def load_kd(quick):
    r = json.load(open(RES / ("quick/" if quick else "") / "bl_kd0.json"))
    return {(x["model"], x["L"], x["ns"]): x["K"] for x in r}


# ---------------------------------------------------------------------------
# B tasks
# ---------------------------------------------------------------------------
def _T_task(args):
    f, M, i0, i1, kd, K = args
    t0 = time.time()
    L = M * N_C
    T = L / FS
    NS = ([2048] if M == 1 else []) + [BEST[M]]
    rec = {m: [] for m in ("wide", "bl")}
    a_s = []
    for i in range(i0, i1):
        a, seed = trial_a(M, i, "u"), trial_seed(M, i, "u")
        a_s.append(a)
        p = base(a)
        amps = _noise_amp(p, SN)
        w = [_block_noise(seed, b, L) for b in (0, 1)]
        for mname in ("wide", "bl"):
            ws = model(mname, K).signal(p, seed)
            dp = detector_params(p, ws.P_samp)
            y0 = [rx_block(ws, single_path(p), p, L, a, start_sample=b * L)
                  for b in (0, 1)]
            row = []
            for amp in amps:
                y = [y0[b] + amp * w[b] for b in (0, 1)]
                c = csb_all(np.abs(y[1]) ** 2, FS, P, T)
                r = [c["d1"] - a, c["centre"] - a, c["start"] - a]
                for ns in NS:
                    Kd = kd[mname, L, ns]
                    ah1 = a + e_one(y[0], a, dp, ns) / Kd
                    ah2 = ah1 + e_one(y[1], ah1, dp, ns) / Kd
                    r += [ah1 - a, ah2 - a]
                row.append(r)
            rec[mname].append(row)
    np.savez(f, a=np.array(a_s), wide=np.array(rec["wide"]),
             bl=np.array(rec["bl"]), nsegs=np.array(NS), snrs=np.array(SN))
    return f, time.time() - t0


def _L_task(args):
    f, r, nb, kd, K = args
    t0 = time.time()
    a, seed = trial_a(0, r, "u"), trial_seed(0, r, "u") + 7      # Step 9 L
    p = base(a)
    out = {}
    for mname in ("wide", "bl"):
        fl = [FirstOrderFilter(2 / (1 + M) / kd[mname, 24000, 2048], a)
              for M in (1, 10)]
        res = run_loop_det(p, model(mname, K), single_path(p), a, fl, nb,
                           snrs=SN, N_c=N_C, N_seg=2048,
                           dets=cost_function_dc, seed=seed)
        out[mname] = res.a_hat[:, :, 1:] - a
    np.savez(f, a=a, **out, snrs=np.array(SN))
    return f, time.time() - t0


def _G_task(args):
    f, i, nb, K = args
    t0 = time.time()
    import study_gearshift as sg
    v0, acc, prof = sg.profile_c(i)
    a0 = float(prof.a(0.0))
    Kd = sg.kd(24000, 2048)
    cfg = GearConfig2([Stage2(512, .9, 1, K_d0=sg.kd(24000, 512)),
                       Stage2(1024, .9, 1, K_d0=sg.kd(24000, 1024)),
                       Stage2(2048, 0.8, 2, K_d0=Kd)],
                      TimeLock(), "avg", b_init="slope",
                      label="(c) 2nd cd, B_L of p=0.8")
    out = {}
    for mname in ("wide", "bl"):
        r = run_gearshift2(sg.base(a0), model(mname, K),
                           single_path(sg.base(a0)), prof, [cfg], nb,
                           snrs=(float("inf"), WP), det=cost_function_dc,
                           seed=2000 + i, a_hat0=0.0)
        out[mname + "_eps"] = r.a_hat[0, :, :-1] - r.a_bar
        out[mname + "_stage"] = r.stage[0]
    np.savez(f, v0=v0, acc=acc, **out)
    return f, time.time() - t0


def _MP_task(args):
    f, b0, nb, K = args
    t0 = time.time()
    p = base(A_MP)
    ch = exponential_pdp(8, 4)
    out = {}
    for mname in ("wide", "bl"):
        wf = model(mname, K)
        pn, G = normalised_params(wf.signal(p, 1000), ch, p)
        e = open_loop_det(pn, wf, ch, ConstantDoppler(A_MP),
                          A_MP + np.array([-2e-4, 0.0, 2e-4]), nb,
                          snrs=(WP, float("inf")), dets=(cost_function_dc,),
                          N_c=N_C, N_seg=2048, seed=1000, start_block=b0)
        out[mname] = e[0]                       # [snr, block, a_hat]
        out[mname + "_G"] = G
    np.savez(f, **out)
    return f, time.time() - t0


def run_pool(fn, tasks, procs, t0, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {label}: {len(todo)} of {len(tasks)} tasks", flush=True)
    if not todo:
        return
    with Pool(procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(fn, todo)):
            print(f"    {label} {k + 1}/{len(todo)}: {d:.0f} s, total "
                  f"{time.time() - t0:.0f} s", flush=True)


def part_B(args):
    t0 = time.time()
    q = args.quick
    raw = RES / ("quick" if q else "") / "bl_raw"
    raw.mkdir(parents=True, exist_ok=True)
    kd = load_kd(q)
    only = set(args.only.split(",")) if args.only else None
    want = lambda k: only is None or k in only               # noqa: E731
    n_T = {1: 2, 10: 1} if q else {1: 200, 10: 200}
    chunk = {1: 2, 10: 1} if q else {1: 20, 10: 4}
    if want("T"):
        tasks = [(str(raw / f"T_M{M}_{i0}.npz"), M, i0,
                  min(n_T[M], i0 + chunk[M]), kd, args.K)
                 for M in (10, 1) for i0 in range(0, n_T[M], chunk[M])]
        run_pool(_T_task, tasks, args.procs, t0, "T")
    if want("L"):
        nb, R = (12, 2) if q else (125, 40)
        tasks = [(str(raw / f"L_{r}.npz"), r, nb, kd, args.K)
                 for r in range(R)]
        run_pool(_L_task, tasks, args.procs, t0, "L")
    if want("G"):
        nb, n = (40, 1) if q else (500, 10)
        tasks = [(str(raw / f"G_p{i}.npz"), i, nb, args.K) for i in range(n)]
        run_pool(_G_task, tasks, args.procs, t0, "G")
    if want("MP"):
        nb, n = (4, 1) if q else (25, 8)
        tasks = [(str(raw / f"MP_{k}.npz"), k * nb, nb, args.K)
                 for k in range(n)]
        run_pool(_MP_task, tasks, args.procs, t0, "MP")
    print(f"part B: {time.time() - t0:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("sens", "kd", "B"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--K", type=int, default=128)
    args = ap.parse_args()
    {"sens": part_sens, "kd": part_kd, "B": part_B}[args.part](args)


if __name__ == "__main__":
    main()
