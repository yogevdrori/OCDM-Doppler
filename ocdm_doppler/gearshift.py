"""
Acquisition with a growing segment length (N_seg gear-shifting), Step 8.

The capture half-width of the detector is about P_samp/N_seg and its gain
K_d0 ~ 2(4 - pi) N_seg/P_samp: a small N_seg captures a wide range, a large
N_seg is accurate. A schedule starts with a small N_seg and switches to
larger ones once the loop has converged.

Stage      (N_seg, pole p, filter order). delta = 0.25/N_seg; K_d0 measured
           (or the analytic 2(4 - pi) N_seg/P_samp); first order:
           mu = (1 - p)/K_d0; second order: the Step 6 critically damped
           design with the noise bandwidth of the first-order pole p
           (loop_filters.equal_BL_design(p, 1)), mu_i = g_i/K_d0. So the
           loop gain is the stage's whatever N_seg is. At a switch only N_seg,
           delta and the gains change; a_hat (and b_hat) carry over.
Indicators per block over a sliding window of W blocks (default W = n95 of
           the stage), blind (no SNR, no knowledge of a):
           1 rho  = fraction of sign changes of e in the window >= rho_thr
           2 |EMA(e)| < eta (EMA with the stage's time constant: weight g);
             eta default = K_d0 x a quarter of the next stage's capture
             half-width (its own for the last stage), i.e. e at that offset
             on the linear part of the noiseless S-curve
           3 windowed mean of L = C+ + C- >= kappa x its running maximum
             within the stage
           lock decision = (1 or 2, per configuration) and 3.
Rules      TimeOnly: n_j = ceil(2 n95_j) blocks per stage (last: forever).
           TimeLock: at least n95_j blocks, then switch at the first block
           where the decision has held for ceil(W/2) consecutive blocks.

run_gearshift runs several configurations (schedule + rule + indicator) in
lockstep on the same blocks, each with its own state per SNR. Block
generation, noise stream and detector call are those of
loop_wf2.run_loop_det (bit-identical for a one-stage schedule, M = 1). A
duty cycle M processes blocks start, start + M, start + 2M, ...
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from . import cbsfs
from . import discriminator as disc
from . import loop_filters as lf
from .channel import MultipathChannel, rx_block
from .doppler_profile import as_profile
from .loop_tv2 import FilterLoopResult
from .loop_wf import _noise_amp, _block_noise
from .params import SystemParams
from .wf_params import detector_params

KD0_CONST = 2.0 * (4.0 - math.pi)          # K_d0 = KD0_CONST N_seg / P_samp


def kd0_analytic(N_seg: int, P_samp: int) -> float:
    return KD0_CONST * N_seg / P_samp


# ---------------------------------------------------------------------------
@dataclass
class Stage:
    N_seg: int
    pole: float = 0.99
    order: int = 1
    K_d0: float | None = None
    eta: float | None = None
    W: int | None = None

    def gains(self):
        """(g1, g2) of the stage."""
        if self.order == 1:
            return 1.0 - self.pole, 0.0
        d = lf.equal_BL_design(self.pole, 1.0)
        return d.g1, d.g2

    def n95(self) -> int:
        return lf.n95(*self.gains())

    def window(self) -> int:
        return int(self.W) if self.W else max(4, self.n95())


@dataclass
class TimeOnly:
    factor: float = 2.0
    name: str = "time"


@dataclass
class TimeLock:
    name: str = "time+lock"


@dataclass
class GearConfig:
    stages: Sequence[Stage]
    rule: object = field(default_factory=TimeLock)
    indicator: str = "rho"          # "rho" or "avg"
    rho_thr: float = 0.3
    kappa: float = 0.5
    label: str = ""


@dataclass
class GearshiftResult(FilterLoopResult):
    stage: np.ndarray = None
    """stage[m, s, i]: stage index used in update i."""
    N_seg: np.ndarray = None
    L: np.ndarray = None
    """L[m, s, i] = C+ + C-."""
    rho: np.ndarray = None
    avg: np.ndarray = None
    lratio: np.ndarray = None
    """windowed mean of L / its running max in the stage."""
    ind1: np.ndarray = None
    ind2: np.ndarray = None
    ind3: np.ndarray = None
    decision: np.ndarray = None
    switches: list = None
    """switches[m][s] = [(update index i, new stage index), ...]."""
    blocks: np.ndarray = None
    """received block index of update i."""


class _State:
    """Per (configuration, SNR): filter, stage and indicator histories."""

    def __init__(self, cfg, P_samp, a_hat0, b_hat0):
        self.cfg = cfg
        self.P = P_samp
        self.j = 0
        self.a_hat, self.b_hat = float(a_hat0), float(b_hat0)
        self._enter(0)

    def kd0(self, j):
        st = self.cfg.stages[j]
        return st.K_d0 if st.K_d0 else kd0_analytic(st.N_seg, self.P)

    def _enter(self, j):
        cfg, st = self.cfg, self.cfg.stages[j]
        self.j = j
        self.g1, self.g2 = st.gains()
        K = self.kd0(j)
        self.mu1, self.mu2 = self.g1 / K, self.g2 / K
        self.W = st.window()
        self.n95 = st.n95()
        if st.eta is not None:
            self.eta = st.eta
        else:
            nxt = cfg.stages[min(j + 1, len(cfg.stages) - 1)]
            self.eta = K * 0.25 * self.P / nxt.N_seg
        self.n_in = 0
        self.e_hist, self.L_hist = [], []
        self.ema = None
        self.Lref = 0.0
        self.held = 0
        self.n_stage = (math.ceil(cfg.rule.factor * self.n95)
                        if isinstance(cfg.rule, TimeOnly) else None)

    def update(self, e, L):
        """Loop update with e; indicators; returns (ind1, ind2, ind3, dec,
        rho, ema, lratio, switched_to)."""
        if self.g2 == 0.0:
            self.a_hat = self.a_hat + self.mu1 * e
        else:
            self.b_hat = self.b_hat + self.mu2 * e
            self.a_hat = self.a_hat + self.b_hat + self.mu1 * e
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
            sgn = np.sign(self.e_hist)
            rho = float(np.mean(sgn[1:] != sgn[:-1]))
            Lm = float(np.mean(self.L_hist))
            self.Lref = max(self.Lref, Lm)
            lratio = Lm / self.Lref if self.Lref > 0 else 0.0
        else:
            rho, lratio = float("nan"), float("nan")
        i1 = full and rho >= self.cfg.rho_thr
        i2 = full and abs(self.ema) < self.eta
        i3 = full and lratio >= self.cfg.kappa
        dec = (i1 if self.cfg.indicator == "rho" else i2) and i3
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
        return i1, i2, i3, dec, rho, self.ema, lratio, switched


def run_gearshift(params: SystemParams, waveform, channel: MultipathChannel,
                  profile, configs: Sequence[GearConfig], n_updates: int,
                  snrs: Sequence[float] = (float("inf"),), N_c: int = 24000,
                  k: int = 1, det=cbsfs.cost_function, M: int = 1,
                  seed: int = 0, start_block: int = 0, a_hat0: float = 0.0,
                  b_hat0: float = 0.0) -> GearshiftResult:
    """Gear-shift loops for every configuration (x SNR) in lockstep."""
    prof = as_profile(profile)
    p = params.with_(a_true=float(prof.a(0.0)), snr_db=float("inf"))
    wsig = waveform.signal(p, seed)
    dp = detector_params(p, wsig.P_samp)
    snrs = tuple(float(s) for s in snrs)
    amp = _noise_amp(p, snrs)
    nm, ns, n = len(configs), len(snrs), n_updates
    S = [[_State(c, wsig.P_samp, a_hat0, b_hat0) for _ in snrs]
         for c in configs]
    a_hat = np.empty((nm, ns, n + 1))
    b_hat = np.full((nm, ns, n + 1), np.nan)
    shp = (nm, ns, n)
    e, L, rho, avg, lrat = (np.empty(shp) for _ in range(5))
    stage, nseg = np.empty(shp, dtype=int), np.empty(shp, dtype=int)
    i1, i2, i3, dec = (np.zeros(shp, dtype=bool) for _ in range(4))
    switches = [[[] for _ in snrs] for _ in configs]
    for m in range(nm):
        for s in range(ns):
            a_hat[m, s, 0] = S[m][s].a_hat
            if S[m][s].g2 != 0 or any(st.order == 2
                                      for st in configs[m].stages):
                b_hat[m, s, 0] = S[m][s].b_hat
    blocks = start_block + M * np.arange(n)
    for i, b in enumerate(blocks):
        y0 = rx_block(wsig, channel, p, N_c, prof, start_sample=int(b) * N_c)
        if np.any(amp > 0):
            w = _block_noise(seed, int(b), N_c)
        for s in range(ns):
            y = y0 if amp[s] == 0 else y0 + amp[s] * w
            for m in range(nm):
                st = S[m][s]
                Nseg = configs[m].stages[st.j].N_seg
                delta = 0.25 / Nseg
                ap_ = disc.predicted_alpha(st.a_hat, dp, k)
                c = det(y, np.array([ap_ + delta, ap_ - delta]), dp,
                        N_seg=Nseg)
                ei = float(disc.error_from_costs(c[0], c[1]))
                stage[m, s, i], nseg[m, s, i] = st.j, Nseg
                e[m, s, i], L[m, s, i] = ei, float(c[0] + c[1])
                r = st.update(ei, L[m, s, i])
                i1[m, s, i], i2[m, s, i], i3[m, s, i], dec[m, s, i] = r[:4]
                rho[m, s, i], avg[m, s, i], lrat[m, s, i] = r[4:7]
                if r[7] is not None:
                    switches[m][s].append((i + 1, r[7]))
                a_hat[m, s, i + 1] = st.a_hat
                if not np.isnan(b_hat[m, s, 0]):
                    b_hat[m, s, i + 1] = st.b_hat
    T_blk = N_c * p.T_samp_ns
    tb = blocks * T_blk
    return GearshiftResult(
        a_hat=a_hat, b_hat=b_hat, e=e,
        a_bar=prof.block_mean(tb, tb + T_blk), a_start=prof.a(tb),
        a_end=prof.a(tb + T_blk), t_block=tb, snrs=snrs,
        states=[[(S[m][s].j, S[m][s].a_hat, S[m][s].b_hat) for s in
                 range(ns)] for m in range(nm)],
        labels=[c.label for c in configs], stage=stage, N_seg=nseg, L=L,
        rho=rho, avg=avg, lratio=lrat, ind1=i1, ind2=i2, ind3=i3,
        decision=dec, switches=switches, blocks=blocks)
