"""
Pipelined (sample-by-sample) CB-SFS loop (Step 14 Part B).

The block loop's detector (DC-removed CB-SFS, Delta = {0}, probes at
alpha_hat +- delta, early-late) run continuously on the sample stream:

  NCO per probe   phi[k+1] = phi[k] + 2 pi alpha_probe[k]; when the loop
                  updates alpha_hat only the NCO frequency changes (past
                  demodulated samples are kept, as in a PLL). A constant
                  phase offset of an NCO cancels in the products below.
  running sums    S(k)  = sum of the last N_seg demodulated samples
                  Q(k)  = S(k) S*(k - N_seg)
                  A(k)  = sum of Q over the last M = N_c - 2 N_seg + 1
                          samples (the window of the last N_c samples)
                  C(k)  = |A(k)| / (N_seg^2 N_c), as cbsfs_dc (with
                  N_lag = N_seg); every quantity is updated by adding the
                  new term and dropping the one that leaves the window.
  DC removal      "exact": the mean m of |y|^2 over the current window is
                  subtracted inside the sums by linearity: S = S_w - m S_e
                  with S_w the running sum of |y|^2 e^{-j phi} and S_e
                  the running sum of e^{-j phi}; then
                  A = P1 - m (P2 + P3) + m^2 P4 with the four running
                  product sums P1 = sum S_w S_w'*, P2 = sum S_w S_e'*,
                  P3 = sum S_e S_w'*, P4 = sum S_e S_e'* (' = lag N_seg)
                  — identical to the block detector at K = 1, 4 products
                  per sample instead of 1.
                  "trail": |y|^2 minus its trailing running mean over the
                  last N_c samples, subtracted sample by sample (one
                  product per sample; the window mean of the result is
                  not exactly 0).
  update          every N_u = N_c / K samples: e = (C+ - C-)/(C+ + C-),
                  then the loop filter (first or second order) with
                  per-update gains; K = 1 is the block loop.

Estimates recorded at each update (sample index k, window centre
k - N_c/2): the prediction a_hat used by the NCOs, a_f = a_hat + g1 e / K_d0
(the counterpart of the block loop's filtered estimate), b_hat (per
update), and `cur`.

Time reference (Step 14, results/pipeline_motion.md): in steady state the
window's error is zero when the window-average of the NCO frequency equals
a at the window centre, so a_hat (and a_f) refer to the newest sub-block,
(K - 1)/2 updates AFTER the window centre, not to the centre. For the
second order:
  window-centre estimate  a_f - b_hat (K - 1) / 2
  current-sample estimate a_f + b_hat / 2
(both = a_f, resp. a_f + b_hat/2, at K = 1). The first order has no
b_hat: a_f is reported as is and carries the loop's own lag
(-(1 - g)beta/g at K = 1; zero for the mapped g = 1 design, g = 2/(K + 1)).
NOTE: the `cur` returned by run_pipeline (and recorded by
study_pipeline_motion.py) is a_f + b_hat (N_c/2) / N_u = a_f + b_hat K/2,
which double-counts the slope; it is kept for reproducibility of the raw
data, and the reports recompute both estimates from a_f and b_hat.

The processing is vectorised over the N_u samples between updates (the
NCO frequency is constant there); the arithmetic per sample is the one
described above, so the result equals a sample-by-sample implementation.

Gain mapping (`map_gains`): keep the noise bandwidth fixed in Hz when K
changes: B_L per update = B_L(block design) / K, same damping (first
order g from g/(2 - g) = B_L; second order: equal_BL_design with the
first-order pole of that B_L).
"""

from __future__ import annotations

import math

import numpy as np

from . import loop_filters as lf
from . import discriminator as disc
from .channel import rx_block
from .loop_wf import _noise_amp, _block_noise
from .wf_params import detector_params

KD_CONST = 2.0 * (4.0 - math.pi)


class _Probe:
    def __init__(self, N_seg, M, exact):
        self.N, self.M, self.exact = N_seg, M, exact
        self.phi = 0.0
        z = lambda n: np.zeros(n, complex)             # noqa: E731
        self.w_tail, self.e_tail = z(N_seg), z(N_seg)
        self.Sw_tail, self.Se_tail = z(N_seg), z(N_seg)
        self.hist = [z(0) for _ in range(4 if exact else 1)]

    def push(self, zz, alpha):
        """Add the samples zz (|y|^2, DC-handled by the caller in "trail"
        mode) demodulated with the NCO at frequency alpha."""
        n = zz.size
        ph = np.exp(-1j * (self.phi + 2 * np.pi * alpha * np.arange(n)))
        self.phi = (self.phi + 2 * np.pi * alpha * n) % (2 * np.pi)
        N = self.N

        def seg(tail, new):
            ext = np.concatenate([tail, new])
            cs = np.concatenate([[0], np.cumsum(ext)])
            return ext[-N:], (cs[N + 1:] - cs[1:-N])[-n:] if n else new

        self.w_tail, Sw = seg(self.w_tail, zz * ph)
        Sw_lag = np.concatenate([self.Sw_tail, Sw])[:n]
        self.Sw_tail = np.concatenate([self.Sw_tail, Sw])[-N:]
        q = [Sw * np.conj(Sw_lag)]
        if self.exact:
            self.e_tail, Se = seg(self.e_tail, ph)
            Se_lag = np.concatenate([self.Se_tail, Se])[:n]
            self.Se_tail = np.concatenate([self.Se_tail, Se])[-N:]
            q += [Sw * np.conj(Se_lag), Se * np.conj(Sw_lag),
                  Se * np.conj(Se_lag)]
        for i, qi in enumerate(q):
            self.hist[i] = np.concatenate([self.hist[i], qi])[-self.M:]

    def A(self, m):
        P = [h.sum() for h in self.hist]
        return P[0] - m * (P[1] + P[2]) + m * m * P[3] if self.exact \
            else P[0]


def map_gains(order: int, g1: float, g2: float, K: int):
    """Per-update gains for K updates per block with the noise bandwidth
    in Hz of the block design (g1, g2)."""
    BL = lf.B_L(g1, g2) / K
    if order == 1:
        g = 2 * BL / (1 + BL)
        return g, 0.0
    p1 = 1 - 2 * BL / (1 + BL)                 # first-order pole of B_L
    d = lf.equal_BL_design(p1, 1.0)
    return d.g1, d.g2


def run_pipeline(params, waveform, channel, profile, n_blocks: int,
                 N_c: int, N_seg: int, K: int, filt=(1, 1.0, 0.0),
                 snrs=(float("inf"),), seed: int = 0, a_hat0: float = 0.0,
                 b_hat0: float = 0.0, dc: str = "exact",
                 open_loop: bool = False, K_d0: float | None = None):
    """Pipelined loop on n_blocks consecutive blocks of N_c samples (the
    block loop's data and noise: rx_block + _block_noise per block).
    filt = (order, g1, g2) per update. open_loop: the probes stay at
    a_hat0 (S-curve / sigma_e measurements).
    Returns dict of arrays [snr, update]: k (sample index of the update),
    e, L, pred, filt, cur, b."""
    from .doppler_profile import as_profile
    prof = as_profile(profile)
    p = params.with_(a_true=float(prof.a(0.0)), snr_db=float("inf"))
    ws = waveform.signal(p, seed)
    dp = detector_params(p, ws.P_samp)
    P = ws.P_samp
    amps = _noise_amp(p, snrs)
    N_u = N_c // K
    M = N_c - 2 * N_seg + 1
    delta = 0.25 / N_seg
    K_d0 = KD_CONST * N_seg / P if K_d0 is None else K_d0
    order, g1, g2 = filt
    ns = len(snrs)
    st = [dict(a=a_hat0, b=b_hat0, zh=np.zeros(0),
               pr=[_Probe(N_seg, M, dc == "exact") for _ in (0, 1)])
          for _ in range(ns)]
    out = {k: [[] for _ in range(ns)] for k in
           ("k", "e", "L", "pred", "filt", "cur", "b")}
    kabs = 0
    for b in range(n_blocks):
        y0 = rx_block(ws, channel, p, N_c, prof, start_sample=b * N_c)
        wn = _block_noise(seed, b, N_c) if np.any(amps > 0) else None
        for s, amp in enumerate(amps):
            y = y0 if amp == 0 else y0 + amp * wn
            zb = np.abs(y) ** 2
            S = st[s]
            for c in range(K):
                zz = zb[c * N_u:(c + 1) * N_u]
                zh = np.concatenate([S["zh"], zz])[-N_c:]
                if dc == "trail":
                    full = np.concatenate([S["zh"], zz])
                    cs = np.concatenate([[0], np.cumsum(full)])
                    j = np.arange(full.size - zz.size, full.size)
                    lo = np.maximum(0, j - N_c + 1)
                    tm = (cs[j + 1] - cs[lo]) / (j + 1 - lo)
                    zz = zz - tm
                S["zh"] = zh
                ap = float(disc.predicted_alpha(S["a"], dp, 1))
                for pi, sg in enumerate((+1, -1)):
                    S["pr"][pi].push(zz, ap + sg * delta)
                kk = kabs + (c + 1) * N_u - 1
                if kk + 1 < N_c:
                    continue                       # window not full yet
                m = zh.mean() if dc == "exact" else 0.0
                Cp = abs(S["pr"][0].A(m)) / (N_seg ** 2 * N_c)
                Cm = abs(S["pr"][1].A(m)) / (N_seg ** 2 * N_c)
                e = float(disc.error_from_costs(Cp, Cm))
                pred = S["a"]
                af = pred + g1 * e / K_d0
                if not open_loop:
                    if order == 2:
                        S["b"] += g2 * e / K_d0
                        S["a"] = S["a"] + S["b"] + g1 * e / K_d0
                    else:
                        S["a"] = S["a"] + g1 * e / K_d0
                cur = af + (S["b"] * (N_c / 2) / N_u if order == 2 else 0.0)
                for key, val in (("k", kk), ("e", e), ("L", Cp + Cm),
                                 ("pred", pred), ("filt", af), ("cur", cur),
                                 ("b", S["b"])):
                    out[key][s].append(val)
        kabs += N_c
    return {k: np.array(v) for k, v in out.items()}


def rm_per_sample(N_c: int, N_seg: int, K: int, dc: str = "exact") -> dict:
    """Real multiplications per sample (Step 9 Part C conventions):
    |y|^2 2; per probe: NCO phasor 4, demodulation (real x complex) 2,
    products per sample 4 (one) or 16 (four, exact DC); the running sums
    are additions; the trailing mean 1 (x 1/N_c); per update (K per
    block): per probe |A|^2 2 (+ m (P2 + P3) 2 and m^2 P4 3 for exact DC),
    the window mean 1, e: 1 division (not counted), loop filter ~4."""
    per_probe = 4 + 2 + (16 if dc == "exact" else 4)
    per_sample = 2 + 2 * per_probe + (1 if dc == "trail" else 0)
    per_update = 2 * (2 + (5 if dc == "exact" else 0)) + 1 + 4
    return dict(per_sample=per_sample, per_update=per_update,
                total=per_sample + per_update * K / N_c)
