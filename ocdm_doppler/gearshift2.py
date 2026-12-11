"""
Gear-shifting, second version (Step 8 follow-up): hybrid schedules, b_hat
initialisation, a lag-tolerant lock indicator and a per-stage duty cycle.
Builds on gearshift.py (unchanged).

Stage2(Stage)        adds M: the stage processes one block in M.
GearConfig2          adds b_init for a first -> second-order switch:
                     "carry" (b_hat unchanged, as gearshift.py), "zero",
                     or "slope" (b_hat = slope of a_hat over the last W
                     updates of the previous stage, per update of the new
                     stage); indicator may also be "rho_d": the lag-tolerant
                     indicator 1' = sign-change rate of e minus its mean over
                     the window (a constant e offset, e.g. a ramp lag, does
                     not suppress the sign changes).
run_gearshift2       block-driven runner: every block is generated once; each
                     configuration (x SNR) processes it when due (its stage's
                     M). Records per block (values held between updates).
                     With M = 1, b_init = "carry" and indicators "rho"/"avg"
                     it reproduces gearshift.run_gearshift bit for bit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import cbsfs
from . import discriminator as disc
from .channel import MultipathChannel, rx_block
from .doppler_profile import as_profile
from .gearshift import (Stage, GearConfig, TimeOnly, _State,
                        GearshiftResult)
from .loop_wf import _noise_amp, _block_noise
from .params import SystemParams
from .wf_params import detector_params


@dataclass
class Stage2(Stage):
    M: int = 1


@dataclass
class GearConfig2(GearConfig):
    b_init: str = "carry"


@dataclass
class GearshiftResult2(GearshiftResult):
    rho_d: np.ndarray = None
    ind1d: np.ndarray = None
    updated: np.ndarray = None
    """updated[m, s, b]: the configuration processed block b."""


class _State2(_State):
    def __init__(self, cfg, P_samp, a_hat0, b_hat0):
        self.a_hist: list = []                  # (block, a_hat) this stage
        self.next_block = 0
        super().__init__(cfg, P_samp, a_hat0, b_hat0)

    def M(self):
        return int(getattr(self.cfg.stages[self.j], "M", 1))

    def _enter(self, j):
        prev = self.cfg.stages[j - 1] if j > 0 else None
        hist = list(self.a_hist)
        super()._enter(j)
        self.a_hist = []
        st = self.cfg.stages[j]
        if prev is not None and st.order == 2 and prev.order == 1:
            mode = getattr(self.cfg, "b_init", "carry")
            if mode == "zero":
                self.b_hat = 0.0
            elif mode == "slope":
                Wp = max(4, prev.window())
                h = hist[-Wp:]
                if len(h) >= 2:
                    bl, ah = np.array(h).T
                    slope_blk = np.polyfit(bl, ah, 1)[0]   # per block
                    self.b_hat = float(slope_blk * int(getattr(st, "M", 1)))
                else:
                    self.b_hat = 0.0

    def update2(self, e, L, block):
        """As _State.update, plus indicator 1' and the "rho_d" decision."""
        if self.g2 == 0.0:
            self.a_hat = self.a_hat + self.mu1 * e
        else:
            self.b_hat = self.b_hat + self.mu2 * e
            self.a_hat = self.a_hat + self.b_hat + self.mu1 * e
        self.a_hist.append((block, self.a_hat))
        self.n_in += 1
        self.e_hist.append(e)
        self.L_hist.append(L)
        if len(self.e_hist) > self.W:
            self.e_hist.pop(0)
            self.L_hist.pop(0)
        g = self.g1 + self.g2
        self.ema = e if self.ema is None else (1 - g) * self.ema + g * e
        full = len(self.e_hist) == self.W
        if full:
            eh = np.asarray(self.e_hist)
            sgn = np.sign(eh)
            rho = float(np.mean(sgn[1:] != sgn[:-1]))
            sd = np.sign(eh - eh.mean())
            rho_d = float(np.mean(sd[1:] != sd[:-1]))
            Lm = float(np.mean(self.L_hist))
            self.Lref = max(self.Lref, Lm)
            lratio = Lm / self.Lref if self.Lref > 0 else 0.0
        else:
            rho = rho_d = lratio = float("nan")
        i1 = full and rho >= self.cfg.rho_thr
        i1d = full and rho_d >= self.cfg.rho_thr
        i2 = full and abs(self.ema) < self.eta
        i3 = full and lratio >= self.cfg.kappa
        ind = self.cfg.indicator
        dec = ((i1 if ind == "rho" else i1d if ind == "rho_d" else i2)
               and i3)
        self.held = self.held + 1 if dec else 0
        switched = None
        if self.j < len(self.cfg.stages) - 1:
            if isinstance(self.cfg.rule, TimeOnly):
                go = self.n_in >= self.n_stage
            else:
                go = (self.n_in >= self.n95
                      and self.held >= math.ceil(self.W / 2))
            if go:
                self._enter(self.j + 1)
                switched = self.j
        return i1, i1d, i2, i3, dec, rho, rho_d, self.ema, lratio, switched


def run_gearshift2(params: SystemParams, waveform, channel: MultipathChannel,
                   profile, configs: Sequence[GearConfig], n_blocks: int,
                   snrs: Sequence[float] = (float("inf"),),
                   N_c: int = 24000, k: int = 1, det=cbsfs.cost_function,
                   seed: int = 0, start_block: int = 0, a_hat0: float = 0.0,
                   b_hat0: float = 0.0) -> GearshiftResult2:
    """Block-driven gear-shift runner (per-stage duty cycle)."""
    prof = as_profile(profile)
    p = params.with_(a_true=float(prof.a(0.0)), snr_db=float("inf"))
    wsig = waveform.signal(p, seed)
    dp = detector_params(p, wsig.P_samp)
    snrs = tuple(float(s) for s in snrs)
    amp = _noise_amp(p, snrs)
    nm, ns, n = len(configs), len(snrs), n_blocks
    S = [[_State2(c, wsig.P_samp, a_hat0, b_hat0) for _ in snrs]
         for c in configs]
    a_hat = np.empty((nm, ns, n + 1))
    b_hat = np.full((nm, ns, n + 1), np.nan)
    shp = (nm, ns, n)
    e, L, rho, rho_d, avg, lrat = (np.full(shp, np.nan) for _ in range(6))
    stage = np.empty(shp, dtype=int)
    nseg = np.empty(shp, dtype=int)
    i1, i1d, i2, i3, dec, upd = (np.zeros(shp, dtype=bool) for _ in range(6))
    switches = [[[] for _ in snrs] for _ in configs]
    has_b = [any(st.order == 2 for st in c.stages) for c in configs]
    for m in range(nm):
        for s in range(ns):
            a_hat[m, s, 0] = S[m][s].a_hat
            if has_b[m]:
                b_hat[m, s, 0] = S[m][s].b_hat
    for bi in range(n):
        b = start_block + bi
        due = [[S[m][s].next_block == bi for s in range(ns)]
               for m in range(nm)]
        if any(any(r) for r in due):
            y0 = rx_block(wsig, channel, p, N_c, prof,
                          start_sample=b * N_c)
            if np.any(amp > 0):
                w = _block_noise(seed, b, N_c)
        for s in range(ns):
            y = None
            for m in range(nm):
                st = S[m][s]
                stage[m, s, bi] = st.j
                nseg[m, s, bi] = configs[m].stages[st.j].N_seg
                if due[m][s]:
                    if y is None:
                        y = y0 if amp[s] == 0 else y0 + amp[s] * w
                    Nseg = configs[m].stages[st.j].N_seg
                    delta = 0.25 / Nseg
                    ap_ = disc.predicted_alpha(st.a_hat, dp, k)
                    c = det(y, np.array([ap_ + delta, ap_ - delta]), dp,
                            N_seg=Nseg)
                    ei = float(disc.error_from_costs(c[0], c[1]))
                    e[m, s, bi], L[m, s, bi] = ei, float(c[0] + c[1])
                    r = st.update2(ei, L[m, s, bi], bi)
                    (i1[m, s, bi], i1d[m, s, bi], i2[m, s, bi],
                     i3[m, s, bi], dec[m, s, bi]) = r[:5]
                    (rho[m, s, bi], rho_d[m, s, bi], avg[m, s, bi],
                     lrat[m, s, bi]) = r[5:9]
                    upd[m, s, bi] = True
                    if r[9] is not None:
                        switches[m][s].append((bi + 1, r[9]))
                    st.next_block = bi + st.M()
                a_hat[m, s, bi + 1] = st.a_hat
                if has_b[m]:
                    b_hat[m, s, bi + 1] = st.b_hat
    T_blk = N_c * p.T_samp_ns
    tb = (start_block + np.arange(n)) * T_blk
    return GearshiftResult2(
        a_hat=a_hat, b_hat=b_hat, e=e,
        a_bar=prof.block_mean(tb, tb + T_blk), a_start=prof.a(tb),
        a_end=prof.a(tb + T_blk), t_block=tb, snrs=snrs,
        states=[[(S[m][s].j, S[m][s].a_hat, S[m][s].b_hat) for s in
                 range(ns)] for m in range(nm)],
        labels=[c.label for c in configs], stage=stage, N_seg=nseg, L=L,
        rho=rho, avg=avg, lratio=lrat, ind1=i1, ind2=i2, ind3=i3,
        decision=dec, switches=switches,
        blocks=start_block + np.arange(n), rho_d=rho_d, ind1d=i1d,
        updated=upd)
