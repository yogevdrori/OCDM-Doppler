"""
Step 14 Part A motion scenarios (AUV accelerations), 20 kHz, a = v/c,
c = 1500 m/s, time in seconds.

S1-long  v(t) = v0 + vdot t, v0 ~ U[-3, 3] m/s, vdot = +-|vdot| (random
         sign), |vdot| in {0.1, 0.25, 0.5} m/s^2, 20 profiles each; the run
         length is a design output (`T_run`).
S3       AUV manoeuvre: v0 ~ U[-3, 3] m/s; one acceleration phase starting
         at t_s (random, after lock) with vdot = +-|vdot| until the speed has
         changed by dv ~ U[1, 3] m/s (duration D = dv/|vdot|), then constant
         speed again. CallableDoppler with the closed-form integral
         A(t) = (v0 t + vdot/2 [(t - t_s)_+^2 - (t - t_s - D)_+^2]) / c.
"""

from __future__ import annotations

import math

import numpy as np

from ocdm_doppler.doppler_profile import RampDoppler, CallableDoppler

C = 1500.0
VDOTS = (0.1, 0.25, 0.5)
N_PROF = 20


def s1_profile(k, i):
    """k: index into VDOTS."""
    rng = np.random.default_rng([1414, 1, k, i])
    v0 = rng.uniform(-3, 3)
    vdot = VDOTS[k] * (1 if rng.random() < 0.5 else -1)
    return dict(v0=v0, vdot=vdot), RampDoppler(v0 / C, vdot / C)


def s3_params(k, i, t_lock, T_run, margin=10.0):
    """(v0, vdot, t_s, D): t_s ~ U[t_lock + 5, T_run - D - margin]."""
    rng = np.random.default_rng([1414, 3, k, i])
    v0 = rng.uniform(-3, 3)
    vdot = VDOTS[k] * (1 if rng.random() < 0.5 else -1)
    dv = rng.uniform(1, 3)
    D = dv / VDOTS[k]
    lo, hi = t_lock + 5.0, T_run - D - margin
    t_s = lo + rng.random() * max(hi - lo, 0.0)
    return v0, vdot, t_s, D


def s3_profile(k, i, t_lock, T_run):
    v0, vdot, t_s, D = s3_params(k, i, t_lock, T_run)

    def ramp(t, t0):
        return np.clip(np.asarray(t, float) - t0, 0.0, None)

    def a_fn(t):
        return (v0 + vdot * (ramp(t, t_s) - ramp(t, t_s + D))) / C

    def A_fn(t):
        t = np.asarray(t, float)
        return (v0 * t + vdot / 2 * (ramp(t, t_s) ** 2
                                     - ramp(t, t_s + D) ** 2)) / C
    return (dict(v0=v0, vdot=vdot, t_s=t_s, D=D),
            CallableDoppler(a_fn, A_fn))


def s3_min_run(t_lock, margin=10.0):
    """Shortest run that fits the longest phase (dv = 3, |vdot| = 0.1:
    30 s) after lock + 5 s, with the margin."""
    return t_lock + 5.0 + 3.0 / min(VDOTS) + margin
