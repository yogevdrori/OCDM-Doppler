"""
Step 13 Part B: motion at the acoustic rate (20 kHz, band-limited OCDM,
single path) -> raw results/acm_raw/ (report: report_acoustic_motion.py).

One block loop per profile: every block of N_c samples is generated once
and drives all methods (noiseless and the WP, same noise):

  loop2   gear-shift acquisition (first-order stages, indicator 2 + 3,
          gearshift2._State2) and a second-order final stage (critically
          damped, equal B_L, b_hat from the slope of the previous stage)
  loop1   the same with a first-order final stage
  hyb     hybrid (our framework with Socheleau's cost): acquisition as
          loop2; after hand-over an early-late detector on CSB's J over the
          block, J at (mu1 = 1 + a_hat - a1 T/2 +- delta_J, mu2 = a1/2),
          a1 = b_hat / T_blk, delta_J = 0.25 P/L, K_J = 2(4 - pi) L/P,
          and a second-order filter with the final stage's gains.
          Hand-over rule: the final stage's lock decision (indicators 2 + 3)
          held for W blocks (W = the final stage's window)
  hyb0    the same hybrid with an early hand-over: at the entry into the
          final stage (no lock hold)
  csb     CSB-2D as published (csb_estimate, his bounds and steps at
          fs = 20 kHz), one independent estimate per window of L = N_c and
          of L = 20000 (1 s, Socheleau's T_obs), reported at the window
          centre

Recorded per block (per method, SNR): the one-block prediction a_hat used
while the block is received, the filtered estimate of the block (state
after the update without the slope extrapolation: a_hat + g1 e/K), b_hat,
the stage and the lock decision.

Usage: .venv\\Scripts\\python.exe study_acoustic_motion.py
       [--quick] [--procs 4] [--only S1,S2] [--ncs 10000,20000]
"""

from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import OCDMBLWaveform, single_path
from ocdm_doppler import discriminator as disc
from ocdm_doppler import loop_filters as lf
from ocdm_doppler.cbsfs_dc import cost_function_dc
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.gearshift import TimeLock, kd0_analytic
from ocdm_doppler.gearshift2 import Stage2, GearConfig2, _State2
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate, csb_cost
from ocdm_doppler.presets_acoustic import preset_acoustic
from acoustic_profiles import (s1_profile, s2_profile, S1_N, S1_T, S2_N,
                               S2_T, WAVES)
from study_acoustic_preset import nseg_for

RES = Path(__file__).parent / "results"
FS = 20e3
P = 20
WP = 4.0
SNRS = (float("inf"), WP)
WF = OCDMBLWaveform()
KJ = 2 * (4 - math.pi)

# design per N_c (results/acoustic_motion_design.md)
DESIGN = {
    10000: dict(acq=((512, 0.5), (1024, 0.5)), p2=0.2, p1=0.2),
    20000: dict(acq=((512, 0.5), (1024, 0.0)), p2=0.0, p1=0.0),
}


def configs(nc):
    d = DESIGN[nc]
    ns = nseg_for(nc)
    acq = [Stage2(n, pole, 1, K_d0=kd0_analytic(n, P)) for n, pole in
           d["acq"]]
    c2 = GearConfig2(acq + [Stage2(ns, d["p2"], 2, K_d0=kd0_analytic(ns, P))],
                     TimeLock(), "avg", b_init="slope", label="loop2")
    c1 = GearConfig2(acq + [Stage2(ns, d["p1"], 1, K_d0=kd0_analytic(ns, P))],
                     TimeLock(), "avg", label="loop1")
    out = {"loop2": c2, "loop1": c1}
    if nc == 20000:                    # Yogev: p = 0.1 next to p = 0
        out["loop1b"] = GearConfig2(acq + [Stage2(ns, 0.1, 1,
                                                  K_d0=kd0_analytic(ns, P))],
                                    TimeLock(), "avg", label="loop1 p=0.1")
    return out


def cb_e(y, a_hat, dp, ns):
    d = 0.25 / ns
    ap = disc.predicted_alpha(a_hat, dp, 1)
    c = cost_function_dc(y, np.array([ap + d, ap - d]), dp, N_seg=ns)
    return float(disc.error_from_costs(c[0], c[1])), float(c[0] + c[1])


def j_e(z, a_hat, b_hat, T, L):
    a1 = b_hat / T
    mu1m1 = a_hat - a1 * T / 2
    mu2 = a1 / 2
    d = 0.25 * P / L
    jp = csb_cost(z, mu1m1 + d, mu2, P, FS)
    jm = csb_cost(z, mu1m1 - d, mu2, P, FS)
    return (jp - jm) / (jp + jm)


class Hybrid:
    """Acquisition by a _State2 (loop2's configuration); after hand-over a
    second-order filter on the early-late output of J."""

    def __init__(self, cfg, P_samp, early, L, first=False):
        self.first = first              # hyb1: g = 1, a1 from differences
        self.st = _State2(cfg, P_samp, 0.0, 0.0)
        self.cfg = cfg
        self.early = early
        self.L = L
        self.on = False
        last = cfg.stages[-1]
        self.g1, self.g2 = last.gains()
        self.W = last.window()
        self.t_on = None

    def step(self, y, z, dp, T, bi):
        """Returns (pred, filt, b, stage, dec, on)."""
        st = self.st
        last = len(self.cfg.stages) - 1
        if not self.on and st.j == last and (self.early
                                             or st.held >= self.W):
            self.on = True
            self.t_on = bi
            self.a, self.b = st.a_hat, st.b_hat
            self.f_prev = None
        if self.on and self.first:
            pred = self.a                       # = last filtered estimate
            a1T = 0.0 if self.f_prev is None else self.a - self.f_prev
            e = j_e(z, pred, a1T, T, self.L) / (KJ * self.L / P)
            filt = pred + e
            self.f_prev, self.a = pred, filt
            return pred, filt, a1T, last, True, True
        if self.on:
            pred = self.a
            e = j_e(z, self.a, self.b, T, self.L) / (KJ * self.L / P)
            self.b += self.g2 * e
            filt = self.a + self.g1 * e
            self.a = self.a + self.b + self.g1 * e
            return pred, filt, self.b, last, True, True
        pred = st.a_hat
        ns = self.cfg.stages[st.j].N_seg
        e, Lc = cb_e(y, st.a_hat, dp, ns)
        r = st.update2(e, Lc, bi)
        filt = st.a_hat - (st.b_hat if st.g2 else 0.0)
        return pred, filt, st.b_hat, st.j, bool(r[4]), False


def _task(args):
    f, scen, idx, nc, nb_max = args
    t0 = time.time()
    if scen == "S1":
        info, prof = s1_profile(idx)
        Tr = S1_T
        seed = 600000 + idx
    else:
        w, i = idx
        info, prof = s2_profile(w, i)
        Tr = S2_T
        seed = 610000 + 100 * w + i
    T = nc / FS
    nb = int(Tr / T) if nb_max is None else min(nb_max, int(Tr / T))
    p = preset_acoustic(a_true=float(prof.a(0.0)))
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amps = _noise_amp(p, SNRS)
    cf = configs(nc)
    loops = list(cf)
    hybs = ["hyb", "hyb0", "hyb1"]
    meths = tuple(loops + hybs)

    def mk(m):
        if m in cf:
            return _State2(cf[m], ws.P_samp, 0.0, 0.0)
        if m == "hyb1":
            return Hybrid(cf["loop1"], ws.P_samp, False, nc, first=True)
        return Hybrid(cf["loop2"], ws.P_samp, m == "hyb0", nc)
    S = {(m, s): mk(m) for m in meths for s in range(len(SNRS))}
    rec = {k: np.full((len(meths), len(SNRS), nb), np.nan)
           for k in ("pred", "filt", "b")}
    stg = np.zeros((len(meths), len(SNRS), nb), int)
    dec = np.zeros((len(meths), len(SNRS), nb), bool)
    on = np.zeros((len(hybs), len(SNRS), nb), bool)
    wins = {L: [] for L in sorted({nc, 20000})}
    zbuf = {s: [] for s in range(len(SNRS))}
    for bi in range(nb):
        y0 = rx_block(ws, single_path(p), p, nc, prof, start_sample=bi * nc)
        wn = _block_noise(seed, bi, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            z = np.abs(y) ** 2
            for mi, m in enumerate(meths):
                o = S[m, s]
                if m.startswith("loop"):
                    rec["pred"][mi, s, bi] = o.a_hat
                    ns = o.cfg.stages[o.j].N_seg
                    e, Lc = cb_e(y, o.a_hat, dp, ns)
                    r = o.update2(e, Lc, bi)
                    rec["filt"][mi, s, bi] = o.a_hat - (o.b_hat if o.g2
                                                        else 0.0)
                    rec["b"][mi, s, bi] = o.b_hat
                    stg[mi, s, bi] = o.j
                    dec[mi, s, bi] = bool(r[4])
                else:
                    pr, fi, b, j, d, onn = o.step(y, z, dp, T, bi)
                    rec["pred"][mi, s, bi] = pr
                    rec["filt"][mi, s, bi] = fi
                    rec["b"][mi, s, bi] = b
                    stg[mi, s, bi] = j
                    dec[mi, s, bi] = d
                    on[mi - len(loops), s, bi] = onn
            # CSB-2D windows
            zbuf[s].append(z)
            for L in wins:
                k = L // nc
                if len(zbuf[s]) % k == 0:
                    zz = np.concatenate(zbuf[s][-k:])
                    t1 = time.time()
                    r = csb_estimate(zz, CSBConfig(P=P, fs=FS, variant="2d"))
                    wins[L].append((s, bi, r.mu1, r.mu2, r.n_iter,
                                    time.time() - t1))
        for s in zbuf:
            if len(zbuf[s]) > 40:
                zbuf[s] = zbuf[s][-40:]
    tb = np.arange(nb) * T
    out = dict(info=np.array([info.get(k, np.nan) for k in
                              ("v0", "vdot", "Vw", "Tw", "phi")]),
               nc=nc, T=T, nb=nb,
               a_c=prof.a(tb + T / 2), a_bar=prof.block_mean(tb, tb + T),
               A0=prof.A(tb), **rec, stage=stg, dec=dec, on=on,
               t_on=np.array([[S[m, s].t_on if S[m, s].t_on is not None
                               else -1 for s in range(len(SNRS))]
                              for m in hybs]), meths=np.array(meths))
    for L, v in wins.items():
        out[f"csb_{L}"] = np.array(v, float)
        Tl = L / FS
        tw = np.arange(len(v) // len(SNRS) + 1) * Tl
        out[f"csb_{L}_ac"] = prof.a(tw + Tl / 2)
        # true warp over each window, for eq. (24): psi(t) = t + A(t0+t) - A(t0)
        tt = np.linspace(0, Tl, 201)
        out[f"csb_{L}_psi"] = np.array([tt + prof.A(t0 + tt) - prof.A(t0)
                                        for t0 in tw])
    np.savez(f, **out)
    return f, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", default="S1,S2")
    ap.add_argument("--ncs", default="10000,20000")
    args = ap.parse_args()
    q = args.quick
    raw = RES / ("quick" if q else "") / "acm_raw"
    raw.mkdir(parents=True, exist_ok=True)
    ncs = [int(x) for x in args.ncs.split(",")]
    tasks = []
    for nc in ncs:
        if "S1" in args.only:
            for i in range(1 if q else S1_N):
                tasks.append((str(raw / f"S1_N{nc}_{i}.npz"), "S1", i, nc,
                              8 if q else None))
        if "S2" in args.only:
            for w in range(len(WAVES)):
                for i in range(1 if q else S2_N):
                    tasks.append((str(raw / f"S2_N{nc}_w{w}_{i}.npz"), "S2",
                                  (w, i), nc, 8 if q else None))
    todo = [t for t in tasks if not Path(t[0]).exists()]
    print(f"  {len(todo)} of {len(tasks)} tasks", flush=True)
    t0 = time.time()
    with Pool(args.procs) as pool:
        for k, (f, d) in enumerate(pool.imap_unordered(_task, todo)):
            print(f"    {k + 1}/{len(todo)} {Path(f).stem}: {d:.0f} s, "
                  f"total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
