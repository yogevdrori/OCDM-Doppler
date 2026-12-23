"""
Phase-difference (Oerder-Meyr style, Eynard & Laot OCEANS'08) detector and
estimator on the CB-SFS lag sum (Step 15 Part A).

Our cost (cbsfs_dc, Delta = {0}) is the magnitude of the lag sum

    A(alpha) = (1/N_c) sum_k R(alpha, k + N) R*(alpha, k),
    R(alpha, k) = (1/N) sum_{i=k}^{k+N-1} z_i e^{-j 2 pi alpha i},
    z = |y|^2 - mean(|y|^2),  N = N_seg.

The cyclic line of |y|^2 lies at alpha_t = (1 + a)/P (P = P_samp, repo
convention y(t) = x((1 + a) t)), so with alpha = (1 + a_hat)/P + d,
R(alpha, k) ~ e^{j 2 pi (alpha_t - alpha) k} and

    arg A(alpha) = 2 pi N (alpha_t - alpha) = 2 pi N (eps/P - d),
    eps = a - a_hat.

Hence (checked against the noiseless simulation in study_phase_detector):
  centre probe (d = 0):   e_phi = (P / (2 pi N)) arg A(alpha_hat) = eps
  our two probes (d = +-delta, delta = 1/(4N), 2 pi N delta = pi/2):
      arg(j A+) = arg(-j A-) = 2 pi N eps / P, so
      e_phi,pm = (P / (2 pi N)) arg(j (A+ - A-))   -- no extra correlation
  Same sign as the early-late error (e > 0: a_hat too small); K_d = 1.
  Unambiguous for |eps| < P/(2N) (the phase wraps at +-pi), half the
  early-late pull-in P/N.

Eynard & Laot's averaged form uses non-overlapping segments n = 0..M-1
(M = floor(N_c/N)): phi_n = arg R(alpha_hat, nN), unwrapped, slope
= mean of the differences = (phi_{M-1} - phi_0)/(M - 1), eps = P slope /
(2 pi N) (`a1_unwrapped`); `a1_sum` is arg sum_n R_{n+1} R_n* on the same
segments (magnitude-weighted, no unwrapping).

`phase_sigma_rx` / `phase_sigma`: analytic sigma of e_phi (centre probe)
with the ingredients of analytic_sigma (A, S_v, window weights, Q): see
its docstring; the window-weight code is the same as analytic_sigma._terms.
"""

from __future__ import annotations

import math

import numpy as np

from .cbsfs_dc import segmented_caf_z
from .cbsfs import autocorrelated_caf
from .analytic_sigma import (line_amplitude, self_noise, _sv, rx_snr_db,
                             K_CONST)


def lag_sums(y, alphas, N_seg: int):
    """Complex lag sums A(alpha) (|A| = cost_function_dc, Delta = {0}) and
    the segment projections R (alphas x positions)."""
    z = np.abs(np.asarray(y)) ** 2
    z = z - z.mean()
    R = segmented_caf_z(z, np.asarray(alphas, float), N_seg)
    return autocorrelated_caf(R, N_seg, z.size), R


def detectors(y, a_hat: float, P: int, N_seg: int, extra=True):
    """Errors at a_hat (in units of a): early-late e (normalised, to be
    divided by K_d0 = 2(4 - pi) N/P), and the phase errors e_phc (centre
    probe), e_phpm (from the two early-late probes), a1_sum, a1_unwrapped
    (non-overlapping segments, Eynard & Laot)."""
    N = N_seg
    d = 0.25 / N
    ap = (1.0 + a_hat) / P
    al = np.array([ap + d, ap, ap - d]) if extra else np.array([ap + d,
                                                                 ap - d])
    A, R = lag_sums(y, al, N)
    Ap, Am = A[0], A[-1]
    out = dict(e_el=float((abs(Ap) - abs(Am)) / (abs(Ap) + abs(Am))),
               e_phpm=float(P / (2 * math.pi * N)
                            * np.angle(1j * (Ap - Am))))
    if extra:
        out["e_phc"] = float(P / (2 * math.pi * N) * np.angle(A[1]))
        Rs = R[1, ::N]
        if Rs.size >= 2:
            out["a1_sum"] = float(P / (2 * math.pi * N) * np.angle(
                np.sum(Rs[1:] * np.conj(Rs[:-1]))))
            ph = np.unwrap(np.angle(Rs))
            out["a1_unwrapped"] = float(P / (2 * math.pi * N)
                                        * (ph[-1] - ph[0]) / (Rs.size - 1))
    return out


def _weights(Nc, N, Dl, M):
    """s1 (sample as part of the leading segment) and s2 (lagged segment)
    phasor sums per sample, as analytic_sigma._terms.h before adding."""
    c = (N - 1) / 2
    j = np.arange(N)
    cs = np.concatenate([[0], np.cumsum(np.exp(-2j * np.pi * Dl * (j - c)))])
    k = np.arange(Nc)
    lo1, hi1 = np.maximum(0, k - M + 1), np.minimum(k, N - 1)
    s1 = np.where(hi1 >= lo1, cs[np.clip(hi1 + 1, 0, N)]
                  - cs[np.clip(lo1, 0, N)], 0)
    lo2, hi2 = np.maximum(0, k - N - M + 1), np.minimum(N - 1, k - N)
    s2 = np.where(hi2 >= lo2, cs[np.clip(hi2 + 1, 0, N)]
                  - cs[np.clip(lo2, 0, N)], 0)
    return s1, s2


def _covQ(Nc, N, M, Sv, da, db):
    """As analytic_sigma._terms.covQ."""
    c = (N - 1) / 2
    j = np.arange(N)

    def p(Dl):
        return np.exp(-2j * np.pi * Dl * (j - c))

    a, v = p(db), p(da)
    n = a.size + v.size - 1
    L = 1 << (n - 1).bit_length()
    r = Sv / N ** 2 * np.fft.ifft(np.fft.fft(a, L)
                                  * np.fft.fft(np.conj(v[::-1]), L))[:n]
    d = np.arange(-(N - 1), N)
    return float(np.sum(np.maximum(M - np.abs(d), 0) * np.abs(r) ** 2)
                 / (2 * Nc ** 2))


def el_sigma_rx(Nc, N, snr_db_rx=None, P=20, N_is=16):
    """Early-late sigma_e/K_d rebuilt from _weights/_covQ (must equal
    analytic_sigma.predict_rx: a check of this module's copy)."""
    A = line_amplitude(N_is, P)
    Sv = _sv(snr_db_rx, self_noise(N_is, P), 2 * N_is / P)
    M = Nc - 2 * N + 1
    dl = 0.25 / N
    Dd = math.sin(math.pi * dl * N) / (N * math.sin(math.pi * dl))
    hp = sum(_weights(Nc, N, dl, M)) / N
    hm = sum(_weights(Nc, N, -dl, M)) / N
    VarL = Dd ** 2 * A ** 2 * Sv / (2 * Nc ** 2) * float(np.sum(
        np.abs(hp - hm) ** 2))
    VarQ = (_covQ(Nc, N, M, Sv, dl, dl) + _covQ(Nc, N, M, Sv, -dl, -dl)
            - 2 * _covQ(Nc, N, M, Sv, dl, -dl))
    Cbar = M / Nc * A ** 2 * Dd ** 2
    return math.sqrt((VarL + VarQ) / (2 * Cbar) ** 2) / (K_CONST * N / P)


def phase_sigma_rx(Nc, N, snr_db_rx=None, P=20, N_is=16, parts=False):
    """sigma of e_phi (centre probe, at eps = 0), linearised:
    e_phi = (P/(2 pi N)) Im(dA e^{-j theta}) / |A_bar|,
    |A_bar| = (M/N_c) A^2; the signal x noise part of Im(dA) has the
    weights (s1 - s2)/N (leading minus lagged segment: the two
    contributions of a sample enter A once as R and once as R*), variance
    A^2 S_v/(2 N_c^2) sum (s1 - s2)^2/N^2; the noise x noise part is
    Var(Im Q0) = covQ(0, 0) (circular)."""
    A = line_amplitude(N_is, P)
    Sv = _sv(snr_db_rx, self_noise(N_is, P), 2 * N_is / P)
    M = Nc - 2 * N + 1
    s1, s2 = _weights(Nc, N, 0.0, M)
    him = (s1 - s2) / N
    VarL = A ** 2 * Sv / (2 * Nc ** 2) * float(np.sum(np.abs(him) ** 2))
    VarQ = _covQ(Nc, N, M, Sv, 0.0, 0.0)
    Cbar = M / Nc * A ** 2
    s = P / (2 * math.pi * N) * math.sqrt(VarL + VarQ) / Cbar
    if parts:
        return s, (P / (2 * math.pi * N) * math.sqrt(VarL) / Cbar,
                   P / (2 * math.pi * N) * math.sqrt(VarQ) / Cbar)
    return s


def phase_sigma(Nc, N, snr_label_db=None, A_p0=1.08 + 0.36j, P=20,
                N_is=16):
    """phase_sigma_rx at the repo's (transmit-referred) SNR label."""
    return phase_sigma_rx(Nc, N, rx_snr_db(snr_label_db, A_p0), P=P,
                          N_is=N_is)


def rm_per_sample(N_c: int, N_seg: int, method: str) -> float:
    """Real multiplications per sample (Step 9 Part C / count_ops_lag0
    conventions: |y|^2 2; per probe recursive phasor 4 + demodulation 2 per
    sample, one complex lag product 4 per position, N_c - 2N + 1
    positions; the running sums are additions; arg/atan, divisions and
    the per-window scalars are not counted (O(1/N_c)).
      el      early-late (2 probes)            = block detector
      el+phc  early-late + a centre probe      (A2 with its own probe)
      phc     centre probe alone               (A1 / A2 from one probe)
      phpm    phase of our two probes          (= el; the phase is free)
      a1seg   non-overlapping segments only    (Eynard & Laot: one probe,
              no lag products, 1 product per segment)"""
    Mpos = N_c - 2 * N_seg + 1
    probe = 6 * N_c + 4 * Mpos
    tot = {"el": 2 * N_c + 2 * probe + 12,
           "phpm": 2 * N_c + 2 * probe + 12,
           "el+phc": 2 * N_c + 3 * probe + 12,
           "phc": 2 * N_c + probe + 2,
           "a1seg": 2 * N_c + 6 * N_c + 4 * (N_c // N_seg)}[method]
    return tot / N_c
