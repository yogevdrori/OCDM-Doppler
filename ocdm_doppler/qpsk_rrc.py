"""
RRC-filtered QPSK in continuous time (Step 11: Socheleau's Fig. 6 signal).

    x(t) = sum_k d_k g(t - k Ts),   d_k = exp(j (pi/4 + b_k pi/2)),

g the root-raised-cosine pulse with roll-off `rolloff`, normalised so that
int g^2 dt = Ts (unit average power), truncated to |t| <= span Ts. The
symbols are drawn lazily in seeded chunks (any integer k, also negative),
so x can be evaluated at any (warped, delayed) instants, like the
band-limited OCDM model.

Socheleau (IEEE JOE 2025, p. 430): Ts = 0.2 ms, roll-off 0.25, baseband
sampling rate 20 kHz (4 samples per symbol), one-sided band
B = (1 + rolloff) / (2 Ts) = 3.125 kHz, so fs >= 4B holds.

Interface: tx(u) [u in s], mean_power(u) (E|x(u)|^2), P_samp (the cyclic
period Ts in samples at fs), Ts, fs.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np

_ELEMS = 1 << 22
_CHUNK = 4096
_OFF = 1 << 30


def rrc(t, Ts, beta):
    """Root-raised-cosine pulse, int g^2 = Ts (t in s)."""
    x = np.asarray(t, dtype=float) / Ts
    out = np.empty_like(x)
    z = np.abs(x) < 1e-12
    s = np.abs(np.abs(4 * beta * x) - 1.0) < 1e-9
    o = ~(z | s)
    xo = x[o]
    out[o] = ((np.sin(np.pi * xo * (1 - beta))
               + 4 * beta * xo * np.cos(np.pi * xo * (1 + beta)))
              / (np.pi * xo * (1 - (4 * beta * xo) ** 2)))
    out[z] = 1 - beta + 4 * beta / np.pi
    out[s] = beta / math.sqrt(2) * ((1 + 2 / np.pi) * math.sin(np.pi / (4 * beta))
                                    + (1 - 2 / np.pi) * math.cos(np.pi / (4 * beta)))
    return out


class QPSKRRCWaveform:
    name = "QPSK-RRC"

    def __init__(self, Ts: float = 0.2e-3, rolloff: float = 0.25,
                 fs: float = 20e3, span: int = 16):
        self.Ts, self.rolloff, self.fs, self.span = (float(Ts),
                                                     float(rolloff),
                                                     float(fs), int(span))
        # power normalisation of the truncated pulse
        tt = np.linspace(-span * Ts, span * Ts, 64 * 2 * span + 1)
        e = np.trapezoid(rrc(tt, Ts, rolloff) ** 2, tt)
        self.gain = math.sqrt(Ts / e)

    @property
    def B(self) -> float:
        """One-sided band (1 + rolloff) / (2 Ts)."""
        return (1 + self.rolloff) / (2 * self.Ts)

    def signal(self, seed: int):
        return QPSKRRCSignal(self, seed)


class QPSKRRCSignal:
    def __init__(self, wf: QPSKRRCWaveform, seed: int, cache: int = 8):
        self.wf, self.seed = wf, int(seed)
        self.Ts, self.fs = wf.Ts, wf.fs
        self.P_samp = wf.Ts * wf.fs                 # 4 for Socheleau
        self._cache: OrderedDict = OrderedDict()
        self._max = cache

    def _chunk(self, c):
        blk = self._cache.get(c)
        if blk is None:
            rng = np.random.default_rng([self.seed, 0x9B5C, c + _OFF])
            b = rng.integers(0, 4, _CHUNK)
            blk = np.exp(1j * (np.pi / 4 + b * np.pi / 2))
            self._cache[c] = blk
            if len(self._cache) > self._max:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(c)
        return blk

    def symbols(self, k0: int, k1: int) -> np.ndarray:
        """d_k for k0 <= k < k1 (any integers)."""
        k = np.arange(k0, k1)
        c = np.floor_divide(k, _CHUNK)
        out = np.empty(k.size, dtype=complex)
        for cc in np.unique(c):
            sel = c == cc
            out[sel] = self._chunk(int(cc))[k[sel] - cc * _CHUNK]
        return out

    def tx(self, u):
        u = np.atleast_1d(np.asarray(u, dtype=float))
        shape = u.shape
        u = u.ravel()
        out = np.empty(u.size, dtype=complex)
        S = self.wf.span
        j = np.arange(-S, S + 1)
        step = max(1, _ELEMS // j.size)
        for a in range(0, u.size, step):
            v = u[a:a + step] / self.Ts
            k0 = np.rint(v).astype(np.int64)
            lo = int(k0.min()) - S
            d = self.symbols(lo, int(k0.max()) + S + 1)
            idx = (k0 - lo)[:, None] + j[None, :]
            g = rrc((v - k0)[:, None] - j[None, :], 1.0, self.wf.rolloff)
            out[a:a + step] = self.wf.gain * (
                np.einsum("ij,ij->i", d.real[idx], g)
                + 1j * np.einsum("ij,ij->i", d.imag[idx], g))
        return out.reshape(shape)

    def mean_power(self, u):
        """E|x(u)|^2 = gain^2 sum_k g(u - k Ts)^2 (|d| = 1, i.i.d.)."""
        v = np.atleast_1d(np.asarray(u, dtype=float)).ravel() / self.Ts
        k0 = np.rint(v)
        j = np.arange(-self.wf.span, self.wf.span + 1)
        g = rrc((v - k0)[:, None] - j[None, :], 1.0, self.wf.rolloff)
        return self.wf.gain ** 2 * np.sum(g ** 2, axis=1)
