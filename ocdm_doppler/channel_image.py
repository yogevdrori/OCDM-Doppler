"""
Image-method multipath channel with a moving transmitter (Step 11: our
substitute for Socheleau's Bellhop channel).

Constant sound speed c, flat pressure-release surface (z = 0) and flat
bottom (z = D) with reflection coefficient R_b. Images of the source at
depth zs: z_n = 2nD +- zs (n integer); for a receiver at depth zr the path
has vertical offset Z = |zr - z_n| and length

    L_p(t) = sqrt(R(t)^2 + Z_p^2),   R(t) = R0 + v t + acc t^2 / 2,

(horizontal range R, radial velocity v and acceleration acc of the
transmitter; v > 0 = range increasing). Bounces are counted from the
planes z = jD the unfolded ray crosses (j even: surface, j odd: bottom).
Amplitude (-1)^(surface bounces) R_b^(bottom bounces) / L_p(t); paths
within `max_db` (30 dB) of the strongest at t = 0 are kept; the gains are
scaled so that sum A_p(0)^2 = 1 (unit received power for paths of
distinct delays).

Received complex baseband (carrier fc), path delays evaluated exactly at
every sample (no impulse-response interpolation):

    r(t) = sum_p A_p(t) x(t - tau_p(t) + tau_ref) exp(-j 2 pi fc tau_p(t)),

tau_p = L_p / c, tau_ref = L_direct(0) / c (a constant time shift of the
signal, so that the window starts in the signal).

Single path (radial motion only): r(t) = x(psi(t)) exp(j 2 pi fc (psi(t) -
t)) with psi(t) = mu1 t + mu2 t^2, mu1 = 1 - v/c, mu2 = -acc/(2c)
(Socheleau's convention: v = c (1 - mu1), acc = -2c mu2; the same psi as
csb_socheleau, whose Doppler a = mu1 - 1 = -v/c).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Geometry:
    D: float = 50.0          # water depth [m]
    zs: float = 10.0         # TX depth [m]
    zr: float = 35.0         # RX depth [m]
    R0: float = 2000.0       # initial horizontal range [m]
    c: float = 1500.0        # sound speed [m/s]


@dataclass
class ImagePath:
    Z: float                 # vertical offset of the image [m]
    ns: int                  # surface bounces
    nb: int                  # bottom bounces
    sign: float = 1.0
    amp0: float = 0.0        # normalised amplitude at t = 0 (signed)


def image_paths(geo: Geometry, R_b: float, max_db: float = 30.0,
                n_max: int = 60) -> list:
    """Paths within max_db of the strongest at t = 0, normalised."""
    out = []
    for n in range(-n_max, n_max + 1):
        for s in (+1, -1):
            zimg = 2 * n * geo.D + s * geo.zs
            lo, hi = sorted((zimg, geo.zr))
            js = np.arange(math.floor(lo / geo.D) + 1, math.ceil(hi / geo.D))
            js = js[(js * geo.D > lo) & (js * geo.D < hi)]
            ns = int(np.sum(js % 2 == 0))
            nb = int(np.sum(js % 2 != 0))
            Z = abs(geo.zr - zimg)
            L = math.hypot(geo.R0, Z)
            a = (-1) ** ns * R_b ** nb / L
            out.append(ImagePath(Z, ns, nb, float(np.sign(a)), a))
    amax = max(abs(p.amp0) for p in out)
    out = [p for p in out if 20 * math.log10(abs(p.amp0) / amax) >= -max_db]
    nrm = math.sqrt(sum(p.amp0 ** 2 for p in out))
    for p in out:
        p.amp0 /= nrm
    out.sort(key=lambda p: p.Z)
    return out


@dataclass
class ImageChannel:
    geo: Geometry
    v: float
    acc: float
    R_b: float = 0.5
    fc: float = 20e3
    max_db: float = 30.0
    paths: list = field(default_factory=list)

    def __post_init__(self):
        if not self.paths:
            self.paths = image_paths(self.geo, self.R_b, self.max_db)
        self._L0 = [math.hypot(self.geo.R0, p.Z) for p in self.paths]
        self.tau_ref = min(self._L0) / self.geo.c

    def R(self, t):
        return self.geo.R0 + self.v * t + 0.5 * self.acc * t ** 2

    def tau(self, p: ImagePath, t):
        return np.hypot(self.R(t), p.Z) / self.geo.c

    def doppler0(self, p: ImagePath) -> float:
        """Per-path Doppler at t = 0 in our convention, a_p = -d tau_p/dt."""
        L0 = math.hypot(self.geo.R0, p.Z)
        return -(self.geo.R0 / L0) * self.v / self.geo.c

    def received(self, wsig, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        y = np.zeros(t.shape, dtype=complex)
        for p, L0 in zip(self.paths, self._L0):
            tau = self.tau(p, t)
            amp = p.amp0 * L0 / (tau * self.geo.c)      # 1/L_p(t)
            y += (amp * wsig.tx(t - tau + self.tau_ref)
                  * np.exp(-2j * np.pi * self.fc * tau))
        return y


def single_path_received(wsig, t, v: float, acc: float, c: float = 1500.0,
                         fc: float = 20e3) -> np.ndarray:
    """r(t) = x(psi(t)) exp(j 2 pi fc (psi(t) - t)), psi = mu1 t + mu2 t^2."""
    t = np.asarray(t, dtype=float)
    mu1, mu2 = 1 - v / c, -acc / (2 * c)
    psi = mu1 * t + mu2 * t ** 2
    return wsig.tx(psi) * np.exp(2j * np.pi * fc * (psi - t))


def ebn0_noise_var(ebn0_db: float, P_rx: float = 1.0, Ts: float = 0.2e-3,
                   fs: float = 20e3, bits_per_symbol: int = 2) -> float:
    """Per-sample complex noise variance sigma^2 = N0 fs with
    Eb = P_rx Ts / bits_per_symbol and N0 = Eb / (Eb/N0):
    sigma^2 = P_rx Ts fs / (bits_per_symbol 10^(ebn0_db/10));
    per-sample SNR = P_rx / sigma^2 = (Eb/N0) bits / (Ts fs)
    (Socheleau: Eb/N0 - 3.01 dB)."""
    return P_rx * Ts * fs / (bits_per_symbol * 10 ** (ebn0_db / 10))
