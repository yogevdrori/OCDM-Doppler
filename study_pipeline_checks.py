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
from ocdm_doppler import discriminator as disc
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


REF_NB = 9                     # refinement window in blocks (~1/B_L, p = 0.8)
REF_NSEG = (6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 81920)


def ref_nseg(L):
    """Analytic WP optimum among REF_NSEG with N_seg <= L/2."""
    c = [n for n in REF_NSEG if n <= L // 2]
    return min(c, key=lambda n: predict_sigma(L, n, 4.0))


def _sliding(x, n):
    """Sum of the last n values ending at each index (zeros before)."""
    cs = np.concatenate([[0], np.cumsum(x)])
    out = cs[1:].copy()
    out[n:] -= cs[1:-n]
    return out


def split_components(zs, zn, alpha, N, Nc, ends):
    """Early-late error of the windows ending at `ends` (open loop, probes
    at alpha +- delta, exact DC removal), split into the noiseless part
    e_s (A_ss), the linear signal x noise part e_lin (first order in
    A_sn + A_ns) and the remainder e_quad (noise x noise and curvature).
    Returns e_tot, e_s, e_lin, e_quad (arrays over ends) and the max
    relative difference of the recombined A from the direct one."""
    M = Nc - 2 * N + 1
    k = np.arange(zs.size)
    delta = 0.25 / N
    ends = np.asarray(ends)
    ms = np.array([zs[e - Nc + 1:e + 1].mean() for e in ends])
    mn = np.array([zn[e - Nc + 1:e + 1].mean() for e in ends])
    A = {}
    for pi, sg in enumerate((+1, -1)):
        ph = np.exp(-2j * np.pi * (alpha + sg * delta) * k)
        S = {"s": _sliding(zs * ph, N), "n": _sliding(zn * ph, N),
             "e": _sliding(ph, N)}

        def P(x, y):
            q = np.zeros(zs.size, complex)
            q[N:] = S[x][N:] * np.conj(S[y][:-N])
            return _sliding(q, M)[ends]
        m = {"s": ms, "n": mn}
        for u in "sn":
            for v in "sn":
                A[pi, u, v] = (P(u, v) - m[v] * P(u, "e") - m[u] * P("e", v)
                               + m[u] * m[v] * P("e", "e"))
    norm = N ** 2 * Nc

    def e_of(c0, c1):
        return np.asarray(disc.error_from_costs(c0 / norm, c1 / norm))
    Ass = [A[i, "s", "s"] for i in (0, 1)]
    Alin = [A[i, "s", "n"] + A[i, "n", "s"] for i in (0, 1)]
    Atot = [Ass[i] + Alin[i] + A[i, "n", "n"] for i in (0, 1)]
    e_s = e_of(np.abs(Ass[0]), np.abs(Ass[1]))
    L1 = [np.abs(Ass[i]) + np.real(np.conj(Ass[i]) * Alin[i])
          / np.abs(Ass[i]) for i in (0, 1)]
    e_lin = e_of(L1[0], L1[1]) - e_s
    e_tot = e_of(np.abs(Atot[0]), np.abs(Atot[1]))
    return e_tot, e_s, e_lin, e_tot - e_s - e_lin


def _ref_task(args):
    """Same data as the c3 runs of seed: (1) the one-block refinement with
    a long segment (g = 1 from the truth, window REF_NB blocks, N_seg the
    analytic optimum <= L/2) and the short one (1 block, nseg_for); (2)
    the WP detector error split into its parts for K = 1, 5, 20."""
    f, nc, nb, seed = args
    t0 = time.time()
    ns = nseg_for(nc)
    rng = np.random.default_rng([seed, 0xB3])
    a = float(rng.uniform(-1e-3, 1e-3))
    p = preset_acoustic(a_true=a)
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amps = _noise_amp(p, SNRS)
    y0 = np.concatenate([rx_block(ws, single_path(p), p, nc, a,
                                  start_sample=b * nc) for b in range(nb)])
    wn = np.concatenate([_block_noise(seed, b, nc) for b in range(nb)])
    L = REF_NB * nc
    nl = ref_nseg(L)
    out = dict(a=a, nseg_long=nl, L=L)
    for s, amp in enumerate(amps):
        y = y0 + amp * wn
        el = [cb_e(y[w * L:(w + 1) * L], a, dp, nl)[0]
              for w in range(nb * nc // L)]
        es = [cb_e(y[b * nc:(b + 1) * nc], a, dp, ns)[0] for b in range(nb)]
        out[f"ref_long_{s}"] = np.array(el) / (KD * nl / P)
        out[f"ref_short_{s}"] = np.array(es) / (KD * ns / P)
    # split (WP)
    zs = np.abs(y0) ** 2
    zn = np.abs(y0 + amps[1] * wn) ** 2 - zs
    alpha = float(disc.predicted_alpha(a, dp, 1))
    for K in KS:
        Nu = nc // K
        ends = np.arange(nc - 1, nb * nc, Nu)
        parts = split_components(zs, zn, alpha, ns, nc, ends)
        for nm, v in zip(("tot", "s", "lin", "quad"), parts):
            out[f"split_K{K}_{nm}"] = v / (KD * ns / P)
    # sanity: the split total at K = 1 equals the block detector
    eb = np.array([cb_e((y0 + amps[1] * wn)[b * nc:(b + 1) * nc], a, dp,
                        ns)[0] for b in range(nb)]) / (KD * ns / P)
    out["split_check"] = float(np.max(np.abs(eb - out["split_K1_tot"])))
    np.savez(f, **out)
    return f, time.time() - t0


def free_gb():
    """Available physical memory in GB (Windows API)."""
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad",
                    ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2 ** 30


def run(fn, tasks, procs, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {label}: {len(todo)} of {len(tasks)} tasks, "
          f"{free_gb():.2f} GB free", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(fn, todo)):
            fg = free_gb()
            print(f"    {label} {k + 1}/{len(todo)}: {d:.0f} s, total "
                  f"{time.time() - t0:.0f} s, {fg:.2f} GB free", flush=True)
            if fg < 1.0:
                pool.terminate()
                raise SystemExit(f"STOP: free memory {fg:.2f} GB < 1 GB")


FILTERS = (("1st g=1", 1, 1.0, 0.0),
           ("1st p=0.8", 1, 0.2, 0.0),
           ("2nd cd p1=0.8", 2, lf.equal_BL_design(0.8, 1.0).g1,
            lf.equal_BL_design(0.8, 1.0).g2))
KS = (1, 5, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=("c1", "c3", "ref", "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--runs", type=int, default=3)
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
        nb, R = (6, 1) if q else (60, args.runs)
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
    elif args.part == "ref":
        nb, R = (18, 1) if q else (54, args.runs)
        tasks = [(str(raw / f"ref_N20000_{r}.npz"), 20000, nb, 970000 + r)
                 for r in range(R)]
        run(_ref_task, tasks, args.procs, "ref")
    else:
        import report_pipeline_checks as rp
        rp.main(q)


if __name__ == "__main__":
    main()
