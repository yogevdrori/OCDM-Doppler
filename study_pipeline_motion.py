"""
Step 14 Part B motion runs: the pipelined loop (ocdm_doppler/loop_pipeline)
on S1-long, S3 (Part A profiles and seeds, so the block loop and CSB-2D of
Part A apply to identical data) and waves V_w = 1 m/s, T_w = 4 and 8 s
(Step 13 profiles, new seeds; block loops and CSB-2D run here) at
N_c = 10000 and 20000 -> raw results/pipe_motion_raw/.

Per profile every block is generated once (rx_block + _block_noise as in
Part A) and fed to
  - the block loops of Part A (gear-shift acquisition, final stage loop1 /
    loop1g / loop2, Part A poles; waves: Step 13 DESIGN poles),
  - six pipelined loops: first order (from loop1) and second order (from
    loop2), K in {1, 5, 20}. Hand-over: each pipeline starts when its
    block loop is locked in the final stage (Part A lock definition),
    from that loop's state (a_hat; b_hat / K per update), with the block
    gains mapped to K updates per block at the same noise bandwidth in Hz
    (map_gains). Its first update is at the end of the next block (its
    window then spans exactly that block): K = 1 must therefore reproduce
    the block loop's estimates on every later block -- checked in every
    task (max |difference| saved, `pipe_check`).
  - waves only: CSB-2D per window (L = N_c and 20000), region widened.

Recorded per pipeline update: sample index k, prediction, window-centre
estimate a_f, current-sample estimate a_cur, b_hat; the truth at the
window centre and at the current sample.

Usage: .venv\\Scripts\\python.exe study_pipeline_motion.py --scen S1|S3|W
       --nc 10000 [--quick] [--procs 4]
       .venv\\Scripts\\python.exe study_pipeline_motion.py --selftest
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ocdm_doppler import single_path
from ocdm_doppler import discriminator as disc
from ocdm_doppler.channel import rx_block
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.gearshift2 import _State2
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate
from ocdm_doppler.presets_acoustic import preset_acoustic
from ocdm_doppler.loop_pipeline import _Probe, map_gains, run_pipeline
from auv_profiles import VDOTS, N_PROF, s1_profile, s3_profile
from acoustic_profiles import s2_profile
from study_acoustic_motion import WF, SNRS, FS, P, cb_e, DESIGN
from study_acoustic_preset import nseg_for
from study_auv_motion import configs, ACQ_BLOCKS
from study_pipeline_checks import free_gb

RES = Path(__file__).parent / "results"
PLAN = json.loads((Path(__file__).parent / "auv_plan.json").read_text())
KS = (1, 5, 20)
WAVE_IDX = (2, 3)                      # (V_w, T_w) = (1, 4), (1, 8)
W_T = 60.0
BLOCK_LIMIT = 0.8      # s to generate one block (CLAUDE.md, band-limited)
TASK_LIMIT = 3.0       # s per block for the whole task (stall guard)


class Pipe:
    """Stepper form of loop_pipeline.run_pipeline (exact DC removal):
    the same arithmetic, fed one block at a time, started from a given
    state at a given block."""

    def __init__(self, N_c, N_seg, K, order, g1, g2, K_d0, a0, b0, dp):
        self.Nc, self.N, self.K = N_c, N_seg, K
        self.Nu = N_c // K
        self.order, self.g1, self.g2, self.Kd = order, g1, g2, K_d0
        self.a, self.b = a0, b0
        self.dp = dp
        self.delta = 0.25 / N_seg
        M = N_c - 2 * N_seg + 1
        self.pr = [_Probe(N_seg, M, True) for _ in (0, 1)]
        self.zh = np.zeros(0)
        self.n = 0                                  # samples pushed
        self.out = {k: [] for k in ("k", "pred", "filt", "cur", "b", "e")}

    def block(self, zb, k0):
        for c in range(self.K):
            zz = zb[c * self.Nu:(c + 1) * self.Nu]
            self.zh = np.concatenate([self.zh, zz])[-self.Nc:]
            ap = float(disc.predicted_alpha(self.a, self.dp, 1))
            for pi, sg in enumerate((+1, -1)):
                self.pr[pi].push(zz, ap + sg * self.delta)
            self.n += zz.size
            if self.n < self.Nc:
                continue
            m = self.zh.mean()
            norm = self.N ** 2 * self.Nc
            Cp = abs(self.pr[0].A(m)) / norm
            Cm = abs(self.pr[1].A(m)) / norm
            e = float(disc.error_from_costs(Cp, Cm))
            pred = self.a
            af = pred + self.g1 * e / self.Kd
            if self.order == 2:
                self.b += self.g2 * e / self.Kd
                self.a = self.a + self.b + self.g1 * e / self.Kd
            else:
                self.a = self.a + self.g1 * e / self.Kd
            cur = af + (self.b * (self.Nc / 2) / self.Nu
                        if self.order == 2 else 0.0)
            for key, v in (("k", k0 + (c + 1) * self.Nu - 1), ("pred", pred),
                           ("filt", af), ("cur", cur), ("b", self.b),
                           ("e", e)):
                self.out[key].append(v)


def profile_of(scen, k, i, nc):
    T = nc / FS
    if scen == "S1":
        info, prof = s1_profile(k, i)
        seed = 700000 + 100 * k + i
        pl = PLAN[f"S1_{nc}_{VDOTS[k]}"]
    elif scen == "S3":
        pl = PLAN[f"S3_{nc}_{VDOTS[k]}"]
        info, prof = s3_profile(k, i, ACQ_BLOCKS * T, pl["T"])
        seed = 710000 + 100 * k + i
    else:
        info, prof = s2_profile(WAVE_IDX[k], i)
        seed = 720000 + 100 * k + i
        pl = dict(T=W_T, p1=DESIGN[nc]["p1"], p2=DESIGN[nc]["p2"])
    return info, prof, seed, pl


def _task(args):
    f, scen, k, i, nc, nb_max = args
    t0 = time.time()
    T = nc / FS
    info, prof, seed, pl = profile_of(scen, k, i, nc)
    nb = int(pl["T"] / T) if nb_max is None else nb_max
    tb = np.arange(nb) * T
    amax = float(np.max(np.abs(prof.a(np.linspace(0, nb * T, 2001))))) \
        * 1.1 + 1e-3
    p = preset_acoustic(a_true=float(prof.a(0.0)))
    ws = WF.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    amps = _noise_amp(p, SNRS)
    ns = nseg_for(nc)
    cf = configs(nc, pl["p1"], pl["p2"])
    meths = tuple(cf)
    S = {(m, s): _State2(cf[m], ws.P_samp, 0.0, 0.0)
         for m in meths for s in range(len(SNRS))}
    shp = (len(meths), len(SNRS), nb)
    pred, filt = np.full(shp, np.nan), np.full(shp, np.nan)
    stg = np.zeros(shp, int)
    dec = np.zeros(shp, bool)
    pipes = {}                       # (order, K, s) -> Pipe
    hand = {}                        # (order, s) -> hand-over block
    src = {1: "loop1", 2: "loop2"}
    last = len(cf["loop1"].stages) - 1
    wins = {L: [] for L in sorted({nc, 20000})} if scen == "W" else {}
    zbuf = {s: [] for s in range(len(SNRS))}
    tgen = 0.0
    for bi in range(nb):
        tg = time.time()
        y0 = rx_block(ws, single_path(p), p, nc, prof, start_sample=bi * nc)
        tgen += time.time() - tg
        wn = _block_noise(seed, bi, nc)
        for s, amp in enumerate(amps):
            y = y0 + amp * wn
            zb = np.abs(y) ** 2
            for (o, K, s2), pp in pipes.items():
                if s2 == s:
                    pp.block(zb, bi * nc)
            for mi, m in enumerate(meths):
                st = S[m, s]
                pred[mi, s, bi] = st.a_hat
                e, Lc = cb_e(y, st.a_hat, dp, st.cfg.stages[st.j].N_seg)
                r = st.update2(e, Lc, bi)
                filt[mi, s, bi] = st.a_hat - (st.b_hat if st.g2 else 0.0)
                stg[mi, s, bi] = st.j
                dec[mi, s, bi] = bool(r[4])
            for o in (1, 2):
                st = S[src[o], s]
                if (o, s) not in hand and st.j == last \
                        and dec[meths.index(src[o]), s, bi]:
                    hand[o, s] = bi
                    stage = st.cfg.stages[last]
                    gb = stage.gains()
                    for K in KS:
                        g1, g2 = map_gains(o, gb[0], gb[1], K)
                        pipes[o, K, s] = Pipe(nc, ns, K, o, g1, g2,
                                              stage.K_d0, st.a_hat,
                                              st.b_hat / K if o == 2 else 0.0,
                                              dp)
            if wins:
                zbuf[s].append(zb)
                for L in wins:
                    kk = L // nc
                    if len(zbuf[s]) % kk == 0:
                        zz = np.concatenate(zbuf[s][-kk:])
                        rr = csb_estimate(zz, CSBConfig(P=P, fs=FS,
                                                        variant="2d",
                                                        a_max=amax))
                        wins[L].append((s, bi, rr.mu1, rr.mu2, rr.n_iter))
                if len(zbuf[s]) > 40:
                    zbuf[s] = zbuf[s][-40:]
    out = dict(info=np.array([info.get(x, np.nan) for x in
                              ("v0", "vdot", "t_s", "D", "Vw", "Tw", "phi")]),
               nc=nc, T=T, nb=nb, amax=amax, meths=np.array(meths),
               a_c=prof.a(tb + T / 2), pred=pred, filt=filt, stage=stg,
               dec=dec, poles=np.array([pl["p1"], pl["p2"]]))
    chk = []
    for (o, K, s), pp in pipes.items():
        key = f"p{o}_K{K}_s{s}"
        kk = np.array(pp.out["k"], float)
        out[key + "_hand"] = hand[o, s]
        for fld in ("k", "pred", "filt", "cur", "b"):
            out[f"{key}_{fld}"] = np.array(pp.out[fld])
        out[key + "_acf"] = prof.a((kk - (nc - 1) / 2) / FS)
        out[key + "_accur"] = prof.a(kk / FS)
        if K == 1:                          # K = 1 == block loop
            mi = meths.index(src[o])
            bl = (kk.astype(int) + 1) // nc - 1
            if bl.size:
                chk.append(float(np.max(np.abs(
                    np.array(pp.out["filt"]) - filt[mi, s, bl]))))
    out["pipe_check"] = max(chk) if chk else np.nan
    for L, v in wins.items():
        out[f"csb_{L}"] = np.array(v, float)
        Tl = L / FS
        tw = np.arange(len(v) // len(SNRS) + 1) * Tl
        out[f"csb_{L}_ac"] = prof.a(tw + Tl / 2)
    out["tgen"] = tgen / nb
    np.savez(f, **out)
    return f, time.time() - t0, nb, out["pipe_check"], tgen / nb


def selftest():
    """Pipe (stepper) == run_pipeline on constant Doppler, K = 1, 5, 20."""
    from ocdm_doppler import OCDMBLWaveform
    a = 3.1e-4
    p = preset_acoustic(a_true=a)
    nc, ns = 10000, nseg_for(10000)
    ws = WF.signal(p, 5)
    dp = detector_params(p, ws.P_samp)
    worst = 0.0
    for K in KS:
        g1, g2 = map_gains(2, 0.158, 0.00678, K)
        r = run_pipeline(p, OCDMBLWaveform(), single_path(p), a, 4, nc, ns,
                         K, filt=(2, g1, g2), snrs=(float("inf"),), seed=5,
                         a_hat0=a + 1e-5)
        pp = Pipe(nc, ns, K, 2, g1, g2, 2 * (4 - np.pi) * ns / P,
                  a + 1e-5, 0.0, dp)
        for b in range(4):
            pp.block(np.abs(rx_block(ws, single_path(p), p, nc, a,
                                     start_sample=b * nc)) ** 2, b * nc)
        d = np.max(np.abs(np.array(pp.out["filt"]) - r["filt"][0]))
        worst = max(worst, float(d))
        print(f"  K = {K}: max |Pipe - run_pipeline| = {d:.1e}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scen", choices=("S1", "S3", "W"))
    ap.add_argument("--nc", type=int)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        w = selftest()
        if w > 1e-12:
            raise SystemExit(f"STOP: selftest failed ({w:.1e})")
        print("  selftest passed")
        return
    raw = RES / ("quick" if args.quick else "") / "pipe_motion_raw"
    raw.mkdir(parents=True, exist_ok=True)
    nk = len(VDOTS) if args.scen != "W" else len(WAVE_IDX)
    tasks = [(str(raw / f"{args.scen}_N{args.nc}_v{k}_{i}.npz"), args.scen,
              k, i, args.nc, 30 if args.quick else None)
             for k in range(nk) for i in range(1 if args.quick else N_PROF)]
    todo = [t for t in tasks if not Path(t[0]).exists()]
    procs = args.procs if free_gb() >= 3 else min(args.procs, 3)
    print(f"  {len(todo)} of {len(tasks)} tasks, {procs} processes, "
          f"{free_gb():.2f} GB free", flush=True)
    t0 = time.time()
    with Pool(procs) as pool:
        for n, (f, d, nb, chk, tg) in enumerate(pool.imap_unordered(_task,
                                                                    todo)):
            fg = free_gb()
            print(f"    {n + 1}/{len(todo)} {Path(f).stem}: {d:.0f} s "
                  f"({d / nb:.2f} s/block, generation {tg:.2f}), K=1 check {chk:.1e}, total "
                  f"{time.time() - t0:.0f} s, {fg:.2f} GB free", flush=True)
            if fg < 1.0:
                pool.terminate()
                raise SystemExit(f"STOP: free memory {fg:.2f} GB < 1 GB")
            if not (chk <= 1e-9):
                pool.terminate()
                raise SystemExit(f"STOP: K = 1 differs from the block loop "
                                 f"({chk}) in {Path(f).stem}")
            if tg > BLOCK_LIMIT or d / nb > TASK_LIMIT:
                pool.terminate()
                raise SystemExit(f"STOP: generation {tg:.2f} s/block "
                                 f"(limit {BLOCK_LIMIT}) or task {d / nb:.2f}"
                                 f" s/block (limit {TASK_LIMIT}) in "
                                 f"{Path(f).stem}")


if __name__ == "__main__":
    main()
