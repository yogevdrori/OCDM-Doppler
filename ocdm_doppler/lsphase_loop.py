"""
Least-squares phase-slope detector for our loop, and the hybrid rule
(Step 15 Part B).

LS-phase detector (from phase_ff, Step 15 section 5): per window at the
loop's a_hat, z = |y|^2 - mean demodulated at alpha_hat = (1 + a_hat)/P,
M = floor(N_c / N_s) non-overlapping segments, phi_n = unwrap(arg R_n),
eps_hat = P/(2 pi N_s) * LS slope of phi_n.  Used as the loop error with
K_d = 1 (a_hat += g * eps_hat). Default N_s = N_seg/4 (section 5's best:
1536 for N_c 20000, 768 for N_c 10000).

Hybrid rule: use the LS-phase error unless the RMS residual of phi_n about
the fitted line exceeds RESID_THR (0.5 rad); then use the early-late error
of the same window (both computed: the residual is known only after the
LS fit). At the WP the per-segment phase noise is ~0.2 rad (N_s 1536); an
unwrapping slip leaves a residual of order 1 rad, so the rule catches the
slips that make the LS slope fail at low SNR.

Cost (RM/sample, count_ops_lag0 conventions): LS 8 (+ O(1/N_s)); hybrid =
LS + early-late with |y|^2 shared: 8 + 17.09 - 2 = 23.1 (both every
window).
"""

from __future__ import annotations

import math

import numpy as np

from .phase_ff import segment_phases

RESID_THR = 0.5


def ls_error(y, a_hat: float, P: int, N_s: int):
    """(eps_hat, rms residual of the unwrapped phases about the LS line)."""
    ph = segment_phases(y, a_hat, P, N_s)
    n = np.arange(ph.size) - (ph.size - 1) / 2
    d = ph - ph.mean()
    sl = float(np.sum(n * d) / np.sum(n ** 2))
    res = float(np.sqrt(np.mean((d - sl * n) ** 2)))
    return P / (2 * math.pi * N_s) * sl, res


def rm_per_sample(N_c: int, N_seg: int, N_s: int, method: str) -> float:
    el = (22 * N_c - 16 * N_seg + 13) / N_c
    ls = 8.0 + 2.0 / N_s
    return {"el": el, "ls": ls, "hybrid": el + ls - 2.0}[method]
