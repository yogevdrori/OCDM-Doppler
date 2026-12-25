"""
Step 15 Part B: dynamic comparison at equal complexity -> raw
results/eqc_raw/ (git-ignored if large), report report_eqc_motion.py ->
results/equal_complexity_motion.md. Design: results/
equal_complexity_motion_design.md.

20 kHz acoustic preset, band-limited OCDM, single path, N_c = L = 20000
(1 s) [and 10000 if agreed]. Every block generated once and fed to:

  el_1, el_1g, el_2   our early-late block loops (gear-shift acquisition
                      from a_hat0 = 0, final stage first order designed p /
                      g = 1 / second order; Part A / Step 13 poles)
  ls_*, hy_*          the same three filters with the LS-phase detector
                      (lsphase_loop, N_s = N_seg/4, K_d = 1) or the hybrid
                      (LS unless the phase residual > 0.5 rad, else EL),
                      taken over from the matching EL loop at its lock
                      (a_hat, b_hat), as the pipelines in Step 14
  pp_1, pp_2          pipelined EL loop, K = 5, first / second order,
                      taken over at lock (Step 14 Pipe; scored with
                      pipeline_estimates)
  lsff                LS-phase feedforward from the nominal scale every
                      window (N_s = N_seg/4), no memory
  csb                 CSB-2D as published, every window (region widened to
                      the profile); rate-limited variants are formed in
                      the report from these windows (every U-th, hold or
                      extrapolate with its own mu2)
  j_1, j_2            early-late on Socheleau's J (Step 12/13 j_e),
                      first order g = 1 (slope from differences) and second
                      order (loop2's gains), started from the CSB-2D
                      estimate of the first window (amortised in the cost)

Scenarios: S3 (Part A profiles and seeds), W (Step 13 waves: V_w in {0.5,
1} m/s x T_w in {4, 8} s), S4 (S3 at |vdot| = 0.5 m/s^2 with a dropout of
D in {1, 2, 4} s starting inside the acceleration phase: the received
signal is replaced by noise only; noiseless: zeros).

Usage: .venv\\Scripts\\python.exe study_eqc_motion.py --scen S3|W|S4
       --nc 20000 [--quick] [--procs 4] [--nprof N]
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import single_path
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.gearshift2 import _State2
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate
from ocdm_doppler.presets_acoustic import preset_acoustic
from ocdm_doppler.loop_pipeline import map_gains
from ocdm_doppler.lsphase_loop import ls_error, RESID_THR
from ocdm_doppler.phase_ff import estimate as ls_ff
from auv_profiles import VDOTS, s3_profile
from acoustic_profiles import s2_profile, WAVES
from study_acoustic_motion import WF, FS, P, cb_e, j_e, DESIGN, KJ
from study_acoustic_preset import nseg_for
from study_auv_motion import configs, ACQ_BLOCKS
from study_pipeline_motion import Pipe
from study_pipeline_checks import free_gb

RES = Path(__file__).parent / "results"
PLAN = json.loads((Path(__file__).parent / "auv_plan.json").read_text())
SNRS = (float("inf"), 4.0, -2.0)
DROPS = (1.0, 2.0, 4.0)
T_RUN = 60.0
GEN_LIMIT = 0.8           # s to generate one block (CLAUDE.md)
TASK_LIMIT = 4.0          # s per block for the whole task (stall guard)
LOOPS = ("el_1", "el_1g", "el_2")
SRC = {"_1": "loop1", "_1g": "loop1g", "_2": "loop2"}


def scenario(scen, k, i, nc):
    """(info, profile, seed, poles (p1st, p2nd), dropout (t0, t1) or None)."""
    T = nc / FS
    if scen in ("S3", "S4"):
        kk = k if scen == "S3" else VDOTS.index(0.5)
        pl = PLAN[f"S3_{nc}_{VDOTS[kk]}"]
        info, prof = s3_profile(kk, i, ACQ_BLOCKS * T, pl["T"])
        seed = 710000 + 100 * kk + i
        drop = None
        if scen == "S4":
            D = DROPS[k]
            rng = np.random.default_rng([1515, k, i])
            t0 = float(rng.uniform(info["t_s"], info["t_s"] + info["D"]))
            drop = (t0, t0 + D)
            info = dict(info, drop0=t0, dropD=D)
        return info, prof, seed, (pl["p1"], pl["p2"]), drop
    info, prof = s2_profile(k, i)
    return (info, prof, 730000 + 100 * k + i,
            (DESIGN[nc]["p1"], DESIGN[nc]["p2"]), None)


class Taken:
    """A loop taken over at lock from an EL loop's state: detector 'ls'
    (LS-phase, K_d = 1) or 'hy' (hybrid), the EL loop's final-stage gains."""

    def __init__(self, det, g1, g2, a, b, ns, Kd0):
        self.det, self.g1, self.g2 = det, g1, g2
        self.a, self.b = a, b
        self.ns, self.Ns, self.Kd0 = ns, ns // 4, Kd0
        self.n_el = 0

    def step(self, y, dp):
        x, res = ls_error(y, self.a, P, self.Ns)
        if self.det == "hy" and res > RESID_THR:
            x = cb_e(y, self.a, dp, self.ns)[0] / self.Kd0
            self.n_el += 1
        pred = self.a
        filt = self.a + self.g1 * x
        if self.g2:
            self.b += self.g2 * x
            self.a = self.a + self.b + self.g1 * x
        else:
            self.a = self.a + self.g1 * x
        return pred, filt


def j_err(z, a_hat, b_hat, T, L):
    """Step 13's j_e, with e = 0 when J+ + J- = 0 (a noiseless dropout:
    no signal at all), as error_from_costs does for our detector."""
    try:
        return j_e(z, a_hat, b_hat, T, L)
    except ZeroDivisionError:
        return 0.0


class JLoop:
    """Early-late on J (Step 12/13), started from the CSB-2D estimate of the
    first window: order 1 = g = 1 with the slope from differences (Step 13
    hyb1), order 2 = second order with the given gains."""

    def __init__(self, order, g1, g2, L):
        self.order, self.g1, self.g2, self.L = order, g1, g2, L
        self.on = False

    def start(self, a_end, b_blk):
        self.a, self.b, self.f_prev, self.on = a_end, b_blk, None, True

    def step(self, z, T):
        if self.order == 1:
            pred = self.a
            a1T = 0.0 if self.f_prev is None else self.a - self.f_prev
            e = j_err(z, pred, a1T, T, self.L) / (KJ * self.L / P)
            filt = pred + e
            self.f_prev, self.a = pred, filt
            return pred, filt
        pred = self.a
        e = j_err(z, self.a, self.b, T, self.L) / (KJ * self.L / P)
        self.b += self.g2 * e
        filt = self.a + self.g1 * e
        self.a = self.a + self.b + self.g1 * e
        return pred, filt


def _task(args):
    f, scen, k, i, nc, nb_max = args
    t0 = time.time()
    T = nc / FS
    ns = nseg_for(nc)
    info, prof, seed, (p1, p2), drop = scenario(scen, k, i, nc)
    nb = int(T_RUN / T) if nb_max is None else nb_max
    tb = np.arange(nb) * T
    amax = float(np.max(np.abs(prof.a(np.linspace(0, nb * T, 2001))))) \
        * 1.1 + 1e-3
    p = preset_acoustic(a_true=float(prof.a(0.0)))
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amps = _noise_amp(p, SNRS)
    cf = configs(nc, p1, p2)
    ns_ = len(SNRS)
    S = {(m, s): _State2(cf[SRC[m[2:]]], ws.P_samp, 0.0, 0.0)
         for m in LOOPS for s in range(ns_)}
    last = len(cf["loop1"].stages) - 1
    names = (list(LOOPS) + [f"{d}{m[2:]}" for d in ("ls", "hy")
                            for m in LOOPS] + ["lsff", "j_1", "j_2"])
    rec = {m: np.full((ns_, nb), np.nan) for m in names}
    taken, pipes, hand = {}, {}, {}
    J = {(o, s): JLoop(o, *((1.0, 0.0) if o == 1 else
                            cf["loop2"].stages[-1].gains()), nc)
         for o in (1, 2) for s in range(ns_)}
    csbw = []
    nel = {}
    tgen = 0.0
    for bi in range(nb):
        tg = time.time()
        y0 = rx_block(ws, single_path(p), p, nc, prof, start_sample=bi * nc)
        tgen += time.time() - tg
        if drop is not None:
            tt = tb[bi] + np.arange(nc) / FS
            y0 = np.where((tt >= drop[0]) & (tt < drop[1]), 0.0, y0)
        wn = _block_noise(seed, bi, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            z = np.abs(y) ** 2
            for key, pp in pipes.items():
                if key[1] == s:
                    pp.block(z, bi * nc)
            for m in LOOPS:
                st = S[m, s]
                e, Lc = cb_e(y, st.a_hat, dp, st.cfg.stages[st.j].N_seg)
                r = st.update2(e, Lc, bi)
                rec[m][s, bi] = st.a_hat - (st.b_hat if st.g2 else 0.0)
                if (m, s) not in hand and st.j == last and r[4]:
                    hand[m, s] = bi
                    stage = st.cfg.stages[last]
                    g1, g2 = stage.gains()
                    for d in ("ls", "hy"):
                        taken[d + m[2:], s] = Taken(d, g1, g2, st.a_hat,
                                                    st.b_hat, ns, stage.K_d0)
                    if m in ("el_1", "el_2"):
                        o = 1 if m == "el_1" else 2
                        G1, G2 = map_gains(o, g1, g2, 5)
                        pipes[o, s] = Pipe(nc, ns, 5, o, G1, G2, stage.K_d0,
                                           st.a_hat,
                                           st.b_hat / 5 if o == 2 else 0.0,
                                           dp)
            for (m, s2), tk in list(taken.items()):
                if s2 == s and hand.get(("el" + m[2:], s), bi) < bi:
                    rec[m][s, bi] = tk.step(y, dp)[1]
            rec["lsff"][s, bi] = ls_ff(y, 0.0, P, ns // 4, "ls")
            rr = csb_estimate(z, CSBConfig(P=P, fs=FS, variant="2d",
                                           a_max=amax))
            csbw.append((s, bi, rr.mu1, rr.mu2, rr.n_iter))
            for o in (1, 2):
                jl = J[o, s]
                if not jl.on:          # start from CSB window 0
                    a_c = rr.mu1 - 1 + rr.mu2 * T
                    jl.start(a_c + rr.mu2 * T, 2 * rr.mu2 * T * T
                             if o == 2 else 0.0)
                    rec[f"j_{o}"][s, bi] = a_c
                else:
                    rec[f"j_{o}"][s, bi] = jl.step(z, T)[1]
    for (m, s), tk in taken.items():
        nel[f"{m}_{s}"] = tk.n_el
    out = dict(info=np.array([info.get(x, np.nan) for x in
                              ("v0", "vdot", "t_s", "D", "Vw", "Tw", "phi",
                               "drop0", "dropD")]),
               nc=nc, T=T, nb=nb, amax=amax, names=np.array(names),
               a_c=prof.a(tb + T / 2), a_end=prof.a(tb + T),
               poles=np.array([p1, p2]), csb=np.array(csbw, float),
               hand=np.array([[hand.get((m, s), -1) for s in range(ns_)]
                              for m in LOOPS]),
               **{f"r_{m}": v for m, v in rec.items()},
               **{f"nel_{k_}": v for k_, v in nel.items()})
    for (o, s), pp in pipes.items():
        for fld in ("k", "filt", "b"):
            out[f"pp{o}_s{s}_{fld}"] = np.array(pp.out[fld])
    out["tgen"] = tgen / nb
    np.savez(f, **out)
    return f, time.time() - t0, nb, tgen / nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", required=True, choices=("S3", "W", "S4"))
    ap.add_argument("--nc", type=int, default=20000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--nprof", type=int, default=None)
    args = ap.parse_args()
    raw = RES / ("quick" if args.quick else "") / "eqc_raw"
    raw.mkdir(parents=True, exist_ok=True)
    nk = {"S3": len(VDOTS), "W": len(WAVES), "S4": len(DROPS)}[args.scen]
    npf = args.nprof or {"S3": 20, "W": 20, "S4": 50}[args.scen]
    if args.quick:
        npf = 1
    tasks = [(str(raw / f"{args.scen}_N{args.nc}_k{k}_{i}.npz"), args.scen,
              k, i, args.nc, 25 if args.quick else None)
             for k in range(nk) for i in range(npf)]
    todo = [t for t in tasks if not Path(t[0]).exists()]
    procs = args.procs if free_gb() >= 3 else min(args.procs, 3)
    print(f"  {len(todo)} of {len(tasks)} tasks, {procs} procs, "
          f"{free_gb():.2f} GB free", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for n, (f, d, nb, tg) in enumerate(pool.imap_unordered(_task, todo)):
            fg = free_gb()
            print(f"    {n + 1}/{len(todo)} {Path(f).stem}: {d:.0f} s "
                  f"({d / nb:.2f} s/block, generation {tg:.2f}), total "
                  f"{time.time() - t0:.0f} s, {fg:.2f} GB free", flush=True)
            if fg < 1.0:
                pool.terminate()
                raise SystemExit(f"STOP: free memory {fg:.2f} GB < 1 GB")
            if tg > GEN_LIMIT or d / nb > TASK_LIMIT:
                pool.terminate()
                raise SystemExit(f"STOP: generation {tg:.2f} or task "
                                 f"{d / nb:.2f} s/block in {Path(f).stem}")


if __name__ == "__main__":
    main()
