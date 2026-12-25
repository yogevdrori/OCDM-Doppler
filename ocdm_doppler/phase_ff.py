"""
Feedforward phase-slope estimators on non-overlapping segments (Step 15
Part A addition): Eynard & Laot's averaged form and the least-squares phase
slope (Kay's frequency estimator applied to the cyclic line of |y|^2).

Per window: z = |y|^2 - mean, demodulated at alpha_hat = (1 + a_hat)/P,
summed over M = floor(N_c / N_s) non-overlapping segments of N_s samples:
R_n = (1/N_s) sum_{i in segment n} z_i e^{-j 2 pi alpha_hat i}. The line at
alpha_t = (1 + a)/P turns R_n by 2 pi N_s eps / P per segment
(eps = a - a_hat), so with phi_n = unwrap(arg R_n):
  "a1": eps_hat = P/(2 pi N_s) (phi_{M-1} - phi_0)/(M - 1)
        (mean of the differences, Eynard & Laot)
  "ls": eps_hat = P/(2 pi N_s) * LS slope of phi_n against n
Unambiguous for |eps| < P/(2 N_s) (one segment step below pi).
Cost: |y|^2 2 + recursive phasor 4 + demodulation 2 = 8 RM per sample,
plus O(M) per window (arg, unwrap, the slope).

Analytic (linear, high per-segment SNR): the z noise is white with level
S_v (analytic_sigma), so Var(Im dR_n e^{-j theta}) = S_v / (2 N_s); the
line gives |R_n| = A |D_{N_s}(eps/P)| (Dirichlet), hence
  sigma_phi^2 = S_v / (2 N_s A^2 D^2),   independent between segments;
  a1: var(slope) = 2 sigma_phi^2 / (M - 1)^2
  ls: var(slope) = 12 sigma_phi^2 / (M (M^2 - 1))
  sigma_eps = P/(2 pi N_s) sqrt(var(slope)).
"""

from __future__ import annotations

import math

import numpy as np

from .analytic_sigma import line_amplitude, self_noise, _sv, rx_snr_db


def segment_phases(y, a_hat: float, P: int, N_s: int):
    z = np.abs(np.asarray(y)) ** 2
    z = z - z.mean()
    M = z.size // N_s
    i = np.arange(M * N_s)
    R = (z[:M * N_s] * np.exp(-2j * np.pi * (1.0 + a_hat) / P * i)) \
        .reshape(M, N_s).mean(axis=1)
    return np.unwrap(np.angle(R))


def estimate(y, a_hat: float, P: int, N_s: int, method: str = "ls"):
    """eps_hat (= a - a_hat) from one window."""
    ph = segment_phases(y, a_hat, P, N_s)
    M = ph.size
    if method == "a1":
        sl = (ph[-1] - ph[0]) / (M - 1)
    else:
        n = np.arange(M) - (M - 1) / 2
        sl = float(np.sum(n * (ph - ph.mean())) / np.sum(n ** 2))
    return P / (2 * math.pi * N_s) * sl


def sigma_rx(N_c: int, N_s: int, snr_db_rx=None, eps: float = 0.0,
             method: str = "ls", P: int = 20, N_is: int = 16) -> float:
    A = line_amplitude(N_is, P)
    Sv = _sv(snr_db_rx, self_noise(N_is, P), 2 * N_is / P)
    x = eps / P
    D = 1.0 if x == 0 else abs(math.sin(math.pi * N_s * x)
                               / (N_s * math.sin(math.pi * x)))
    sphi2 = Sv / (2 * N_s * A ** 2 * D ** 2)
    M = N_c // N_s
    vs = (2 * sphi2 / (M - 1) ** 2 if method == "a1"
          else 12 * sphi2 / (M * (M ** 2 - 1)))
    return P / (2 * math.pi * N_s) * math.sqrt(vs)


def sigma(N_c, N_s, snr_label_db=None, eps=0.0, method="ls",
          A_p0=1.08 + 0.36j, P=20, N_is=16):
    return sigma_rx(N_c, N_s, rx_snr_db(snr_label_db, A_p0), eps, method,
                    P, N_is)


def rm_per_sample(N_c: int, N_s: int) -> float:
    return 8.0 + 2.0 / N_s           # + one product per segment (O(1/N_s))
