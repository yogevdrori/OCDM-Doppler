"""
Correct time reference of the pipelined loop's estimates (Step 15 Part 0).

`loop_pipeline.run_pipeline` records, at each update j (every N_u = N_c/K
samples, at sample index k_j, the last sample of the window),
  filt_j = a_hat_j + g1 e_j / K_d0     (a_f)
  b_j    = b_hat after the update      (slope per update; 0 for 1st order)
and `cur` = a_f + b_hat (N_c/2)/N_u, which counts the slope twice (Step 14,
results/pipeline_motion.md). This module does not change loop_pipeline; it
recomputes the estimates from (k, filt, b).

Time reference. The detector error of a window is zero when the
window-average of the NCO frequency equals a at the window centre. The
newest NCO value (a_hat, and a_f = a_hat + small correction) is the one
applied to the newest sub-block, samples k_j - N_u + 1 ... k_j, so a_f
refers to that sub-block's centre

    tau_j = k_j - (N_u - 1)/2         (sample index)

which lies (K - 1)/2 updates (= (N_c - N_u)/2 samples) AFTER the window
centre k_j - (N_c - 1)/2. For the second order the estimate at any sample
time t (causal: from the last update with k_j <= t) is

    a(t) = a_f,j + b_j (t - tau_j) / N_u

so the window-centre estimate is a_f - b (K - 1)/2 and the current-sample
(t = k_j) estimate is a_f + b (N_u - 1)/(2 N_u) (~ a_f + b/2). At K = 1
the centre estimate is a_f, as in the block loop.

The first order has no slope estimate: a(t) = a_f,j for every t; it
carries the loop's own lag on a ramp (at K = 1: -(1 - g) beta/g at the
window centre; zero for the mapped g = 1 design g = 2/(K + 1), Step 14).
"""

from __future__ import annotations

import numpy as np


def ref_time(k, N_c: int, K: int):
    """tau_j: the sample time a_f of the update at sample k refers to."""
    N_u = N_c // K
    return np.asarray(k, dtype=float) - (N_u - 1) / 2


def estimate_at(t, k, filt, b, N_c: int, K: int, order: int,
                causal: bool = True):
    """Estimate at sample times t (float array) from the recorded updates
    (k sorted ascending, filt, b). causal: use the last update with
    k_j <= t (NaN before the first); otherwise the update nearest in time
    (its reference tau_j)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    k = np.asarray(k, dtype=float)
    filt = np.asarray(filt, dtype=float)
    b = np.asarray(b, dtype=float) if order == 2 else np.zeros(k.size)
    N_u = N_c // K
    tau = ref_time(k, N_c, K)
    if causal:
        j = np.searchsorted(k, t, side="right") - 1
    else:
        j = np.clip(np.searchsorted(tau, t), 0, k.size - 1)
        jm = np.clip(j - 1, 0, k.size - 1)
        j = np.where(np.abs(tau[jm] - t) < np.abs(tau[j] - t), jm, j)
    ok = j >= 0
    jj = np.where(ok, j, 0)
    out = filt[jj] + (b[jj] * (t - tau[jj]) / N_u if order == 2 else 0.0)
    return np.where(ok, out, np.nan)


def centre_estimate(k, filt, b, N_c: int, K: int, order: int):
    """Estimate at the window centre of each update: a_f - b (K - 1)/2."""
    k = np.asarray(k, dtype=float)
    if order != 2:
        return np.asarray(filt, dtype=float).copy()
    t = k - (N_c - 1) / 2
    return (np.asarray(filt, float) + np.asarray(b, float)
            * (t - ref_time(k, N_c, K)) / (N_c // K))


def current_estimate(k, filt, b, N_c: int, K: int, order: int):
    """Estimate at the current sample k of each update:
    a_f + b (N_u - 1)/(2 N_u) (second order), a_f (first order)."""
    k = np.asarray(k, dtype=float)
    if order != 2:
        return np.asarray(filt, dtype=float).copy()
    return (np.asarray(filt, float) + np.asarray(b, float)
            * (k - ref_time(k, N_c, K)) / (N_c // K))
