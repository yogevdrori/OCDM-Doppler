"""
Step 13 Part C: the three-point (parabolic) detector, constant Doppler.

Section 4 settings: N_c = 24000, N_seg = 2048, delta = 0.25/N_seg, DC-removed
CB-SFS cost (Delta = {0}), band-limited OCDM (Step 10, K = 128, beta = 6),
single path. C is evaluated at alpha_p and alpha_p +- delta
(alpha_p = (1 + a_hat)/P) and

    x_hat = delta (C+ - C-) / (2 (2 C0 - C+ - C-))     (alpha units)
    e_par = P x_hat                                    (a units, ~ a - a_hat)

(vertex of the parabola through the three points; rejected, e_par = 0, when
the curvature 2 C0 - C+ - C- <= 0). The early-late detector
e_el = (C+ - C-)/(C+ + C-) uses the same two outer values, on the same
blocks.

For the sinc^2 main lobe F(x) = sinc^2(N x) (x in alpha units; our cost has
that shape: K_d0 = 2(4 - pi) N/P), the noiseless vertex map is known in
closed form (`par_theory`); its small-offset gain is 0.918, not 1. The
"known correction" is its inverse.

Parts
  open    open loop: random a per block (U[-1e-3, 1e-3]), a_hat = a + eps;
          S-curve (61 offsets over +-1.5 P/N_seg, first n_s blocks) and the
          lock point (eps = 0, +-0.02 P/N_seg) on all blocks; SNR labels
          -5, 0, 2.5, 4, 10, 20, inf
  closed  closed loop from a_true, p in {0.95, 0.99}: early-late
          (g/K_d0) and parabolic (g) in lockstep on the same blocks, WP and
          noiseless; RMSE vs the linear prediction
  acq     acquisition of the N_seg = 512 stage (p = 0.9) from a_hat0 = 0,
          |a_true| up to the pull-in range, both detectors in lockstep
  csbj    three-point detector on CSB's J (Step 12 setting M = 1, wide
          model, the Step 12 trials) vs Step 12's tracking (Newton step)
  report  -> results/parabolic_detector.md

Usage: .venv\\Scripts\\python.exe study_parabolic.py --part
       open|closed|acq|csbj|report [--quick] [--procs 4]
"""

from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import OCDMBLWaveform, OCDMWaveform, single_path
from ocdm_doppler import discriminator as disc
from ocdm_doppler.cbsfs_dc import cost_function_dc
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.csb_socheleau import csb_cost
from ocdm_doppler.analytic_sigma import predict as predict_sigma
from study_csb_static import P, FS, base, trial_a, trial_seed

RES = Path(__file__).parent / "results"
NC, NS = 24000, 2048
KD0 = 2 * (4 - math.pi)                     # K_d0 = KD0 N / P
SNRS = (-5.0, 0.0, 2.5, 4.0, 10.0, 20.0, float("inf"))
WP = 4.0
WF = OCDMBLWaveform()


def lab(s):
    return "∞" if np.isinf(s) else f"{s:g}"


def costs3(y, a_hats, dp, ns):
    """C at alpha_p - delta, alpha_p, alpha_p + delta for each a_hat:
    array (len(a_hats), 3) = (C-, C0, C+)."""
    d = 0.25 / ns
    ap = disc.predicted_alpha(np.asarray(a_hats, float), dp, 1)
    al = np.concatenate([ap - d, ap, ap + d])
    c = np.concatenate([cost_function_dc(y, al[i:i + 48], dp, N_seg=ns)
                        for i in range(0, al.size, 48)])
    n = ap.size
    return np.stack([c[:n], c[n:2 * n], c[2 * n:]], axis=1)


def e_el(C):
    return (C[..., 2] - C[..., 0]) / (C[..., 2] + C[..., 0])


def e_par(C, ns, scale=P):
    """(e, accepted): vertex in a units; rejected (0) if curvature <= 0."""
    d = 0.25 / ns
    curv = 2 * C[..., 1] - C[..., 2] - C[..., 0]
    ok = curv > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        x = d * (C[..., 2] - C[..., 0]) / (2 * curv)
    return np.where(ok, scale * x, 0.0), ok


def par_theory(eps, ns):
    """Noiseless e_par for the sinc^2 lobe, eps = a_hat - a (a units)."""
    d = 0.25 / ns
    x = -np.asarray(eps, float) / P                     # peak - alpha_p
    F = lambda u: np.sinc(ns * u) ** 2                  # noqa: E731
    cp, cm, c0 = F(d - x), F(-d - x), F(x)
    curv = 2 * c0 - cp - cm
    return np.where(curv > 0, P * d * (cp - cm) / (2 * curv), np.nan)


def par_correct(e, ns):
    """Invert the theoretical map on its monotonic part (|eps| < 0.75 P/N)."""
    h = P / ns
    eg = np.linspace(-0.75, 0.75, 3001) * h
    th = par_theory(eg, ns)
    order = np.argsort(th)
    return np.interp(e, th[order], -eg[order])


# ---------------------------------------------------------------------------
# open loop
# ---------------------------------------------------------------------------
OFF_S = np.linspace(-1.5, 1.5, 61)
OFF_L = np.array([-0.02, 0.0, 0.02])


def _open_task(args):
    f, i0, i1, n_s = args
    t0 = time.time()
    h = P / NS
    out_s, out_l, a_s = [], [], []
    for i in range(i0, i1):
        rng = np.random.default_rng([i, 0xC13])
        a = float(rng.uniform(-1e-3, 1e-3))
        seed = 900000 + i
        p = base(a)
        ws = WF.signal(p, seed)
        dp = detector_params(p, ws.P_samp)
        y0 = rx_block(ws, single_path(p), p, NC, a)
        w = _block_noise(seed, 0, NC)
        rs, rl = [], []
        for amp in _noise_amp(p, SNRS):
            y = y0 + amp * w
            rl.append(costs3(y, a + OFF_L * h, dp, NS))
            if i < n_s:
                rs.append(costs3(y, a + OFF_S * h, dp, NS))
        out_l.append(rl)
        if i < n_s:
            out_s.append(rs)
        a_s.append(a)
    np.savez(f, a=np.array(a_s), lock=np.array(out_l),
             s=np.array(out_s) if out_s else np.zeros((0,)))
    return f, time.time() - t0


# ---------------------------------------------------------------------------
# closed loop and acquisition
# ---------------------------------------------------------------------------
P_CL = (0.95, 0.99)


def _closed_task(args):
    f, r, nb = args
    t0 = time.time()
    rng = np.random.default_rng([r, 0xC14])
    a = float(rng.uniform(-1e-3, 1e-3))
    seed = 910000 + r
    p = base(a)
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    snrs = (WP, float("inf"))
    amps = _noise_amp(p, snrs)
    K = KD0 * NS / P
    # loops: (detector, pole) x snr; state a_hat
    ah = np.full((2, len(P_CL), len(snrs)), a)
    err = np.zeros((2, len(P_CL), len(snrs), nb))
    rej = np.zeros((len(P_CL), len(snrs), nb), bool)
    for b in range(nb):
        y0 = rx_block(ws, single_path(p), p, NC, a, start_sample=b * NC)
        w = _block_noise(seed, b, NC)
        for s, amp in enumerate(amps):
            y = y0 + amp * w
            C = costs3(y, ah[:, :, s].ravel(), dp, NS).reshape(2, len(P_CL), 3)
            for k, pole in enumerate(P_CL):
                g = 1 - pole
                err[0, k, s, b] = ah[0, k, s] - a
                err[1, k, s, b] = ah[1, k, s] - a
                ah[0, k, s] += g * e_el(C[0, k]) / K
                ep, ok = e_par(C[1, k], NS)
                rej[k, s, b] = not ok
                ah[1, k, s] += g * ep
    np.savez(f, a=a, err=err, rej=rej)
    return f, time.time() - t0


A_ACQ = (2e-3, 6.67e-3, 1.5e-2, 2.5e-2, 3.5e-2)
NS_ACQ = 512


def _acq_task(args):
    f, ai, r, nb = args
    t0 = time.time()
    rng = np.random.default_rng([ai, r, 0xC15])
    a = A_ACQ[ai] * (1 if rng.random() < 0.5 else -1)
    seed = 920000 + 100 * ai + r
    p = base(a)
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    snrs = (WP, float("inf"))
    amps = _noise_amp(p, snrs)
    K = KD0 * NS_ACQ / P
    g = 0.1
    ah = np.zeros((2, len(snrs)))
    err = np.zeros((2, len(snrs), nb + 1))
    err[:, :, 0] = -a
    for b in range(nb):
        y0 = rx_block(ws, single_path(p), p, NC, a, start_sample=b * NC)
        w = _block_noise(seed, b, NC)
        for s, amp in enumerate(amps):
            C = costs3(y0 + amp * w, ah[:, s], dp, NS_ACQ)
            ah[0, s] += g * e_el(C[0]) / K
            ah[1, s] += g * e_par(C[1], NS_ACQ)[0]
            err[:, s, b + 1] = ah[:, s] - a
    np.savez(f, a=a, err=err)
    return f, time.time() - t0


# ---------------------------------------------------------------------------
# three-point detector on CSB's J (Step 12, M = 1, wide model)
# ---------------------------------------------------------------------------
def j3(z, a_hat, L):
    d = 0.25 * P / L
    C = np.array([csb_cost(z, a_hat + o, 0.0, P, FS) for o in (-d, 0.0, d)])
    curv = 2 * C[1] - C[2] - C[0]
    if curv <= 0:
        return a_hat, False
    return a_hat + d * (C[2] - C[0]) / (2 * curv), True


def _csbj_task(args):
    f, i0, i1 = args
    t0 = time.time()
    M, L = 1, NC
    out = []
    for i in range(i0, i1):
        a, seed = trial_a(M, i, "u"), trial_seed(M, i, "u")
        p = base(a)
        ws = OCDMWaveform().signal(p, seed)
        y0 = [rx_block(ws, single_path(p), p, L, a, start_sample=b * L)
              for b in (0, 1)]
        w = [_block_noise(seed, b, L) for b in (0, 1)]
        row = []
        for amp in _noise_amp(p, (WP, float("inf"))):
            z = [np.abs(y0[b] + amp * w[b]) ** 2 for b in (0, 1)]
            x, o1 = j3(z[0], a, L)
            x, o2 = j3(z[1], x, L)
            row.append((x - a, o1 and o2))
        out.append(row)
    np.savez(f, res=np.array(out, dtype=float))
    return f, time.time() - t0


# ---------------------------------------------------------------------------
def run(fn, tasks, procs, label):
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {label}: {len(todo)} of {len(tasks)} tasks", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(fn, todo)):
            print(f"    {label} {k + 1}/{len(todo)}: {d:.0f} s, total "
                  f"{time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=("open", "closed", "acq", "csbj", "report"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    q = args.quick
    raw = RES / ("quick" if q else "") / "par_raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.part == "open":
        n, n_s, ch = (8, 4, 4) if q else (400, 100, 20)
        run(_open_task, [(str(raw / f"open_{i0}.npz"), i0, min(n, i0 + ch),
                          n_s) for i0 in range(0, n, ch)], args.procs, "open")
    elif args.part == "closed":
        R, nb = (2, 20) if q else (8, 700)
        run(_closed_task, [(str(raw / f"closed_{r}.npz"), r, nb)
                           for r in range(R)], args.procs, "closed")
    elif args.part == "acq":
        R, nb = (1, 15) if q else (6, 80)
        run(_acq_task, [(str(raw / f"acq_{ai}_{r}.npz"), ai, r, nb)
                        for ai in range(len(A_ACQ)) for r in range(R)],
            args.procs, "acq")
    elif args.part == "csbj":
        n, ch = (4, 2) if q else (300, 25)
        run(_csbj_task, [(str(raw / f"csbj_{i0}.npz"), i0, min(n, i0 + ch))
                         for i0 in range(0, n, ch)], args.procs, "csbj")
    else:
        import report_parabolic as rep
        rep.main(q)


if __name__ == "__main__":
    main()
