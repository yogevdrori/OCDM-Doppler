"""
Analytic sigma_e/K_d of the DC-removed CB-SFS early-late detector
(Delta = {0}, delta = 0.25/N_seg) for OCDM (Yogev's derivation, Dec 2026;
derivation in his report).

Reference implementation (`predict_rx`, Yogev's code, unchanged in
substance) and the closed form

  (sigma_e/K_d)^2 = (P/(K N))^2 [ kL N Sv / (8 M^2 A^2 D^2)
                                  + g Sv^2 / (4 M N A^4 D^4) ]

  K  = 2(4 - pi)  (K_d = K N / P),   N = N_seg,  M = N_c - 2N + 1,
  D  = sinc(1/4) = D_N(delta) (the exact Dirichlet value is used),
  A  = (1/P) sin(pi N_is/P) / sin(pi/P)        cyclic line of |x|^2 at 1/P
                                               (0.1879 for N_is 16, P 20)
  Sv = S_self + (2 N_is/P)/snr + 1/snr^2       in units of the received
       S_self = (N_is - |sum_{k<N_is} e^{-j2pi k/P}|^2 / N_is) / P (0.756)
       2 N_is/P = 1.6 (signal x noise), 1/snr^2 (noise x noise),
       snr = received SNR (signal power on the active part / noise power)
  kL = sum_k |h+(k) - h-(k)|^2 / N,  g = Var(Q+ - Q-) N_c^2 N / (M Sv^2)
       from the window weights (kL ~ 0.292, g ~ 0.26 for N_c >> N_seg).

(Note: the message that introduced the formula wrote the prefactor as
(P/K)^2; the reference code corresponds to (P/(K N))^2 = (P/K)^2 / N^2,
i.e. 1/K_d^2 with K_d = K N/P. `closed_form` uses (P/(K N))^2 and
reproduces `predict_rx`.)

All powers are relative to the received signal power on the active part,
rho sigma_D^2 with rho = |A_p0|^2 / 4 (0.324 for the 22-Jan preset). The
repo's SNR labels are transmit-referred (sigma_D^2 / P_n): received SNR =
label + 10 log10(rho) (−4.89 dB). `predict` takes the repo label.
"""

from __future__ import annotations

import math

import numpy as np

K_CONST = 2.0 * (4.0 - math.pi)


def line_amplitude(N_is: int = 16, P: int = 20) -> float:
    """A = (1/P) sin(pi N_is/P) / sin(pi/P)."""
    return math.sin(math.pi * N_is / P) / (P * math.sin(math.pi / P))


def self_noise(N_is: int = 16, P: int = 20) -> float:
    """S_self = (N_is - |sum_{k<N_is} e^{-j 2 pi k/P}|^2 / N_is) / P."""
    s = abs(np.sum(np.exp(-2j * np.pi * np.arange(N_is) / P))) ** 2
    return (N_is - s / N_is) / P


def rx_snr_db(snr_label_db, A_p0=1.08 + 0.36j):
    """Received SNR (active part) from the repo's transmit-referred label."""
    if snr_label_db is None or np.isinf(snr_label_db):
        return None
    return float(snr_label_db) + 10 * math.log10(abs(A_p0) ** 2 / 4)


def _sv(snr_db_rx, S_self, sn_coef):
    snr = np.inf if snr_db_rx is None else 10 ** (snr_db_rx / 10)
    return S_self + (0.0 if np.isinf(snr) else sn_coef / snr + 1 / snr ** 2)


def _terms(Nc, N, Sv, A, P):
    """(VarL, VarQ, Cbar, D) of the reference derivation."""
    M = Nc - 2 * N + 1
    c = (N - 1) / 2
    delta = 0.25 / N
    j = np.arange(N)

    def Dir(x):
        return math.sin(math.pi * x * N) / (N * math.sin(math.pi * x))

    def p(Dl):
        return np.exp(-2j * np.pi * Dl * (j - c))

    def h(Dl):
        cs = np.concatenate([[0], np.cumsum(p(Dl))])
        k = np.arange(Nc)
        lo1, hi1 = np.maximum(0, k - M + 1), np.minimum(k, N - 1)
        s1 = np.where(hi1 >= lo1, cs[np.clip(hi1 + 1, 0, N)]
                      - cs[np.clip(lo1, 0, N)], 0)
        lo2, hi2 = np.maximum(0, k - N - M + 1), np.minimum(N - 1, k - N)
        s2 = np.where(hi2 >= lo2, cs[np.clip(hi2 + 1, 0, N)]
                      - cs[np.clip(lo2, 0, N)], 0)
        return (s1 + s2) / N
    Dd = Dir(delta)
    sh = float(np.sum(np.abs(h(delta) - h(-delta)) ** 2))
    VarL = Dd ** 2 * A ** 2 * Sv / (2 * Nc ** 2) * sh

    def corr_full(a, v):
        """np.correlate(a, v, 'full') by FFT (O(N log N); the direct form
        is O(N^2), too slow for N_seg >= 32768)."""
        n = a.size + v.size - 1                  # = convolve(a, conj(v[::-1]))
        L = 1 << (n - 1).bit_length()
        return np.fft.ifft(np.fft.fft(a, L)
                           * np.fft.fft(np.conj(v[::-1]), L))[:n]

    def covQ(da, db):
        r = Sv / N ** 2 * corr_full(p(db), p(da))
        d = np.arange(-(N - 1), N)
        return float(np.sum(np.maximum(M - np.abs(d), 0) * np.abs(r) ** 2)
                     / (2 * Nc ** 2))
    VarQ = covQ(delta, delta) + covQ(-delta, -delta) - 2 * covQ(delta, -delta)
    Cbar = M / Nc * A ** 2 * Dd ** 2
    return VarL, VarQ, Cbar, Dd, sh, M


def predict_rx(Nc: int, N: int, snr_db_rx=None, A: float | None = None,
               S_self: float | None = None, P: int = 20, N_is: int = 16,
               sn_coef: float | None = None) -> float:
    """sigma_e/K_d (reference implementation); snr_db_rx = received SNR in
    dB (None = noiseless)."""
    A = line_amplitude(N_is, P) if A is None else A
    S_self = self_noise(N_is, P) if S_self is None else S_self
    sn_coef = 2 * N_is / P if sn_coef is None else sn_coef
    Sv = _sv(snr_db_rx, S_self, sn_coef)
    VarL, VarQ, Cbar, *_ = _terms(Nc, N, Sv, A, P)
    return math.sqrt((VarL + VarQ) / (2 * Cbar) ** 2) / (K_CONST * N / P)


def window_constants(Nc: int, N: int, P: int = 20, N_is: int = 16):
    """(kL, g) from the window weights (independent of Sv and A)."""
    A = line_amplitude(N_is, P)
    _, VarQ, _, _, sh, M = _terms(Nc, N, 1.0, A, P)
    return sh / N, VarQ * Nc ** 2 * N / M


def closed_form(Nc: int, N: int, snr_db_rx=None, P: int = 20,
                N_is: int = 16) -> float:
    """sigma_e/K_d from the closed form with kL, g (== predict_rx)."""
    A = line_amplitude(N_is, P)
    Sv = _sv(snr_db_rx, self_noise(N_is, P), 2 * N_is / P)
    kL, g = window_constants(Nc, N, P, N_is)
    M = Nc - 2 * N + 1
    D = math.sin(math.pi / 4) / (N * math.sin(math.pi / (4 * N)))
    br = (kL * N * Sv / (8 * M ** 2 * A ** 2 * D ** 2)
          + g * Sv ** 2 / (4 * M * N * A ** 4 * D ** 4))
    return math.sqrt((P / (K_CONST * N)) ** 2 * br)


def predict(Nc: int, N: int, snr_label_db=None, A_p0=1.08 + 0.36j,
            P: int = 20, N_is: int = 16) -> float:
    """sigma_e/K_d at the repo's (transmit-referred) SNR label."""
    return predict_rx(Nc, N, rx_snr_db(snr_label_db, A_p0), P=P, N_is=N_is)
