"""
Step 13 Part B motion scenarios at 20 kHz (shared by the design and the
runs). a(t) = v(t)/c, time in seconds, c = 1500 m/s.

S1  Socheleau's motion: v(t) = v0 + vdot t, v0 ~ U[-10, 10] m/s,
    vdot ~ U[-1, 1] m/s^2; 40 profiles; 20 s.
S2  waves: v(t) = v0 + V_w sin(2 pi t / T_w + phi), v0 ~ U[-5, 5] m/s,
    phi ~ U[0, 2 pi), (V_w, T_w) in {0.5, 1} m/s x {4, 8} s; 20 profiles
    each; 60 s. CallableDoppler with the closed-form integral
    A(t) = (v0 t + V_w T_w/(2 pi) (cos phi - cos(2 pi t/T_w + phi)))/c.
"""

from __future__ import annotations

import math

import numpy as np

from ocdm_doppler.doppler_profile import RampDoppler, CallableDoppler

C = 1500.0
S1_N, S1_T = 40, 20.0
S2_N, S2_T = 20, 60.0
WAVES = ((0.5, 4.0), (0.5, 8.0), (1.0, 4.0), (1.0, 8.0))


def s1_profile(i):
    rng = np.random.default_rng([1313, 1, i])
    v0, vdot = rng.uniform(-10, 10), rng.uniform(-1, 1)
    return dict(v0=v0, vdot=vdot), RampDoppler(v0 / C, vdot / C)


def s2_profile(w, i):
    Vw, Tw = WAVES[w]
    rng = np.random.default_rng([1313, 2, w, i])
    v0, phi = rng.uniform(-5, 5), rng.uniform(0, 2 * math.pi)
    om = 2 * math.pi / Tw

    def a_fn(t):
        return (v0 + Vw * np.sin(om * t + phi)) / C

    def A_fn(t):
        return (v0 * t + Vw / om * (math.cos(phi) - np.cos(om * t + phi))) / C
    return (dict(v0=v0, phi=phi, Vw=Vw, Tw=Tw),
            CallableDoppler(a_fn, A_fn))
