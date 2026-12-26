"""
Step 15 follow-up: the freeze-on-dropout rule (ocdm_doppler/dropout_freeze)
on S4 at N_c = 20000 -> raw results/freeze_raw/ (git-ignored if large).

S4 as in Part B (study_eqc_motion.scenario: S3 at 0.5 m/s^2, dropout D in
{1, 2, 4} s inside the acceleration phase), 100 profiles per D (the first
50 are Part B's). Our EL gear-shift acquisition (shared), then at lock
each loop is taken over twice, without and with the freeze rule, on the
same data: EL, hybrid LS/EL and LS-phase loops (first order = loop1's
final stage, second order = loop2's), and EL on J (g = 1, started from
the first CSB-2D window as in Part B; its second order diverges at
N_c 20000, Part B). Recorded per block: the centre estimate of every loop,
and the gate's flag and ratio E/L (false-alarm rate on normal windows).

Usage: .venv\\Scripts\\python.exe study_freeze_s4.py [--quick]
       [--procs 4] [--nprof 100]
"""

from __future__ import annotations

import argparse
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
from ocdm_doppler.lsphase_loop import ls_error, RESID_THR
from ocdm_doppler.dropout_freeze import EnergyGate
from study_acoustic_motion import WF, FS, P, cb_e
from study_acoustic_preset import nseg_for
from study_auv_motion import configs
from study_eqc_motion import (SNRS, DROPS, T_RUN, scenario, JLoop,
                              GEN_LIMIT, TASK_LIMIT)
from study_pipeline_checks import free_gb

RES = Path(__file__).parent / "results"
NC = 20000
DETS = ("el", "hy", "ls")


class FLoop:
    """A loop taken over at lock: detector el / hy / ls, the block loop's
    final-stage gains; freeze: skip the update when the window is flagged
    (second order keeps extrapolating with b_hat)."""

    def __init__(self, det, g1, g2, a, b, ns, Kd0):
        self.det, self.g1, self.g2 = det, g1, g2
        self.a, self.b, self.ns, self.Kd0 = a, b, ns, Kd0

    def step(self, y, dp, frozen):
        if frozen:
            pred = self.a
            if self.g2:
                self.a = self.a + self.b
            return pred
        if self.det == "el":
            x = cb_e(y, self.a, dp, self.ns)[0] / self.Kd0
        else:
            x, res = ls_error(y, self.a, P, self.ns // 4)
            if self.det == "hy" and res > RESID_THR:
                x = cb_e(y, self.a, dp, self.ns)[0] / self.Kd0
        filt = self.a + self.g1 * x
        if self.g2:
            self.b += self.g2 * x
            self.a = self.a + self.b + self.g1 * x
        else:
            self.a = self.a + self.g1 * x
        return filt


def _task(args):
    f, k, i, nb_max = args
    t0 = time.time()
    nc = NC
    T = nc / FS
    ns = nseg_for(nc)
    info, prof, seed, (p1, p2), drop = scenario("S4", k, i, nc)
    nb = int(T_RUN / T) if nb_max is None else nb_max
    tb = np.arange(nb) * T
    amax = float(np.max(np.abs(prof.a(np.linspace(0, nb * T, 2001))))) \
        * 1.1 + 1e-3
    p = preset_acoustic(a_true=float(prof.a(0.0)))
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amps = _noise_amp(p, SNRS)
    cf = configs(nc, p1, p2)
    nS = len(SNRS)
    acq = {(o, s): _State2(cf["loop1" if o == 1 else "loop2"], ws.P_samp,
                           0.0, 0.0) for o in (1, 2) for s in range(nS)}
    last = len(cf["loop1"].stages) - 1
    names = [f"{d}{o}_{fz}" for d in DETS for o in (1, 2) for fz in "nf"] \
        + ["j1_n", "j1_f"]
    rec = {m: np.full((nS, nb), np.nan) for m in names}
    hand = np.full((2, nS), -1)
    loops = {}
    gate = {s: EnergyGate() for s in range(nS)}
    gflag = np.zeros((nS, nb), bool)
    gratio = np.full((nS, nb), np.nan)
    J = {(fz, s): JLoop(1, 1.0, 0.0, nc) for fz in "nf" for s in range(nS)}
    tgen = 0.0
    for bi in range(nb):
        tg = time.time()
        y0 = rx_block(ws, single_path(p), p, nc, prof, start_sample=bi * nc)
        tgen += time.time() - tg
        tt = tb[bi] + np.arange(nc) / FS
        y0 = np.where((tt >= drop[0]) & (tt < drop[1]), 0.0, y0)
        wn = _block_noise(seed, bi, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            z = np.abs(y) ** 2
            fl, ratio = gate[s].flag(y)
            gflag[s, bi], gratio[s, bi] = fl, ratio
            for o in (1, 2):
                st = acq[o, s]
                if hand[o - 1, s] >= 0:
                    continue
                e, Lc = cb_e(y, st.a_hat, dp, st.cfg.stages[st.j].N_seg)
                r = st.update2(e, Lc, bi)
                est = st.a_hat - (st.b_hat if st.g2 else 0.0)
                for d in DETS:
                    for fz in "nf":
                        rec[f"{d}{o}_{fz}"][s, bi] = est
                if st.j == last and r[4]:
                    hand[o - 1, s] = bi
                    stage = st.cfg.stages[last]
                    g1, g2 = stage.gains()
                    for d in DETS:
                        for fz in "nf":
                            loops[f"{d}{o}_{fz}", s] = FLoop(
                                d, g1, g2, st.a_hat, st.b_hat, ns,
                                stage.K_d0)
            for (m, s2), lp in loops.items():
                o = int(m[2])
                if s2 == s and hand[o - 1, s] < bi:
                    rec[m][s, bi] = lp.step(y, dp, fl and m.endswith("_f"))
            for fz in "nf":
                jl = J[fz, s]
                if not jl.on:
                    rr = csb_estimate(z, CSBConfig(P=P, fs=FS, variant="2d",
                                                   a_max=amax))
                    a_c = rr.mu1 - 1 + rr.mu2 * T
                    jl.start(a_c + rr.mu2 * T, 0.0)
                    rec[f"j1_{fz}"][s, bi] = a_c
                elif fz == "f" and fl:
                    rec["j1_f"][s, bi] = jl.a          # frozen: hold
                else:
                    rec[f"j1_{fz}"][s, bi] = jl.step(z, T)[1]
    np.savez(f, info=np.array([info.get(x, np.nan) for x in
                               ("v0", "vdot", "t_s", "D", "Vw", "Tw", "phi",
                                "drop0", "dropD")]),
             nc=nc, T=T, nb=nb, a_c=prof.a(tb + T / 2), hand=hand,
             gflag=gflag, gratio=gratio, tgen=tgen / nb,
             **{f"r_{m}": v for m, v in rec.items()})
    return f, time.time() - t0, nb, tgen / nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--nprof", type=int, default=100)
    args = ap.parse_args()
    raw = RES / ("quick" if args.quick else "") / "freeze_raw"
    raw.mkdir(parents=True, exist_ok=True)
    npf = 1 if args.quick else args.nprof
    tasks = [(str(raw / f"S4F_N{NC}_k{k}_{i}.npz"), k, i,
              None if not args.quick else None)
             for k in range(len(DROPS)) for i in range(npf)]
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
