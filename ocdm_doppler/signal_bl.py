"""
Band-limited OCDM (Step 10): the discrete OCDM samples through a
band-limited D/A (interpolation) filter.

The wide model (signal_model.OCDMSignal.tx) evaluates the continuous chirps
of [OCDM] Sec. 2 at any time; each chirp sweeps a band of width fs, and the
signal occupies about +-1.1 fs (Step 9). A real transmitter produces the
discrete DFnT samples and interpolates them:

    s[m, n] = e^{j pi/4} / sqrt(N) sum_k D[m, k] e^{-j pi (n - k)^2 / N},
              n = 0 .. N - 1 (N = N_is), then N_gi zeros (P = N + N_gi),
    x_bl(t) = sum_n s[n] h(t / T - n),     T = T_samp_syn,

(the wide model's samples x(nT) are exactly s[n]; same data generator and
seeds: loop.LazySymbols). h is a Nyquist kernel, h(j) = delta[j]:

    "kaiser"  windowed sinc, h(x) = sinc(x) w(x), |x| < K, Kaiser window
              w(x) = I0(beta sqrt(1 - (x/K)^2)) / I0(beta);
    "rc"      raised cosine with roll-off `rolloff` (a "practical D/A"
              case; its band is +-(1 + rolloff) fs / 2), truncated to |x| < K
              by the same Kaiser window.

Evaluation: sinc(f - j) = (-1)^j sin(pi f) / (pi (f - j)) (one sine per
output sample, exact zeros at the integers, so x_bl(nT) = s[n] exactly);
the window is tabulated (`table` points per sample, linear interpolation;
error ~1e-9, it only multiplies the exact sinc).

Interface as waveforms.OCDMWaveSignal: tx(u), mean_power(u),
autocorr(t1, t2), P_samp. Doppler, delays and carrier are applied by the
callers (channel.received: x_bl at the warped time), exactly as for the
wide model. The zero guard is no longer exactly zero between the sample
instants (kernel tails), which is realistic.
"""

from __future__ import annotations

import math

import numpy as np

from .params import SystemParams
from .loop import LazySymbols
from .waveforms import Waveform

_ELEMS = 1 << 22          # max (output samples x taps) evaluated at once


def _kaiser_table(K: int, beta: float, table: int):
    x = np.linspace(0.0, K, K * table + 1)
    w = np.i0(beta * np.sqrt(np.clip(1.0 - (x / K) ** 2, 0.0, None)))
    return w / np.i0(beta)


class OCDMBLWaveform(Waveform):
    """Band-limited OCDM. kernel "kaiser" (default) or "rc"."""

    def __init__(self, K: int = 128, beta: float = 6.0,
                 kernel: str = "kaiser", rolloff: float = 0.2,
                 table: int = 256):
        if kernel not in ("kaiser", "rc"):
            raise ValueError("kernel must be 'kaiser' or 'rc'")
        self.K, self.beta, self.kernel = int(K), float(beta), kernel
        self.rolloff, self.table = float(rolloff), int(table)
        self.name = (f"OCDM-BL ({kernel}, K={self.K}, beta={self.beta:g}"
                     + (f", rolloff={self.rolloff:g}" if kernel == "rc"
                        else "") + ")")

    def signal(self, params, seed):
        return OCDMBLSignal(self, params, seed)


class OCDMBLSignal:
    """One band-limited OCDM realisation (unbounded, lazy data)."""

    def __init__(self, wf: OCDMBLWaveform, params: SystemParams, seed: int):
        self.wf, self.p = wf, params
        self.D = LazySymbols(params, seed)
        self.N = params.N_is
        self.P_samp = params.N_is + params.N_gi_eff
        self.T = params.T_samp_syn
        n = np.arange(self.N)
        self.Phi = (np.exp(1j * np.pi / 4) / math.sqrt(self.N)
                    * np.exp(-1j * np.pi * (n[:, None] - n[None, :]) ** 2
                             / self.N))                     # (n, k)
        self.K = wf.K
        self._wtab = _kaiser_table(wf.K, wf.beta, wf.table)
        # kernel support |x| < K: the window is set to 0 from x = K on
        # (the Kaiser window itself ends at 1/I0(beta) there)
        self._wtab = np.concatenate([self._wtab[:-1], np.zeros(wf.table + 2)])
        self._dtab = np.append(np.diff(self._wtab), 0.0)

    # -- discrete samples ---------------------------------------------------
    def samples(self, n0: int, n1: int) -> np.ndarray:
        """s[n] for n0 <= n < n1 (0 for n < 0)."""
        out = np.zeros(n1 - n0, dtype=complex)
        lo = max(n0, 0)
        if n1 <= lo:
            return out
        m0, m1 = lo // self.P_samp, (n1 - 1) // self.P_samp + 1
        m = np.arange(m0, m1)
        blk = np.zeros((m.size, self.P_samp), dtype=complex)
        blk[:, :self.N] = self.D[m, :] @ self.Phi.T
        flat = blk.ravel()
        out[lo - n0:] = flat[lo - m0 * self.P_samp: n1 - m0 * self.P_samp]
        return out

    # -- kernel ---------------------------------------------------------------
    def _window(self, x):
        """Kaiser window at |x| < K (tabulated, linear interpolation)."""
        q = np.abs(x) * self.wf.table
        i = np.minimum(q.astype(np.int64), self._wtab.size - 1)
        f = q - i
        w = self._wtab[i] + self._dtab[i] * f
        return np.where(np.abs(x) < self.K, w, 0.0)

    def _kernel(self, frac, j):
        """h(frac - j) for frac in [-0.5, 0.5] (column) and taps j (row),
        j = -K .. K; h = 0 for |frac - j| >= K."""
        x = frac[:, None] - j[None, :]
        sgn = np.where(j % 2 == 0, 1.0, -1.0) / np.pi
        with np.errstate(divide="ignore", invalid="ignore"):
            h = (np.sin(np.pi * frac)[:, None] * sgn[None, :]) / x
        z = frac == 0.0
        if np.any(z):                       # exactly on a sample: delta
            h[z] = (j == 0)[None, :]
        q = np.abs(x)
        q *= self.wf.table
        i = np.minimum(q.astype(np.int64), self._wtab.size - 1)
        q -= i
        h *= self._wtab[i] + self._dtab[i] * q    # 0 beyond |x| = K
        if self.wf.kernel == "rc":
            b = self.wf.rolloff
            with np.errstate(divide="ignore", invalid="ignore"):
                c = np.cos(np.pi * b * x) / (1.0 - (2.0 * b * x) ** 2)
            c = np.where(np.abs(np.abs(2 * b * x) - 1.0) < 1e-12,
                         np.pi / 4.0, c)
            h = h * c
        return h

    # -- interface --------------------------------------------------------------
    def tx(self, u):
        u = np.atleast_1d(np.asarray(u, dtype=float))
        shape = u.shape
        u = u.ravel()
        out = np.zeros(u.size, dtype=complex)
        K = self.K
        j = np.arange(-K, K + 1)                     # taps n = n0 + j
        step = max(1, _ELEMS // j.size)
        for a in range(0, u.size, step):
            v = u[a:a + step] / self.T
            n0 = np.rint(v).astype(np.int64)        # nearest sample:
            frac = v - n0                           # |frac| <= 0.5, exact
            lo, hi = int(n0.min()) - K, int(n0.max()) + K + 1
            s = self.samples(lo, hi)
            idx = (n0 - lo)[:, None] + j[None, :]
            h = self._kernel(frac, j)
            out[a:a + step] = (np.einsum("ij,ij->i", s.real[idx], h)
                               + 1j * np.einsum("ij,ij->i", s.imag[idx], h))
        return out.reshape(shape)

    def _active_taps(self, u):
        v = np.atleast_1d(np.asarray(u, dtype=float)).ravel() / self.T
        n0 = np.rint(v).astype(np.int64)
        j = np.arange(-self.K, self.K + 1)
        n = n0[:, None] + j[None, :]
        act = (n >= 0) & (n % self.P_samp < self.N)
        return v - n0, j, act

    def mean_power(self, u):
        """E|x_bl(u)|^2 = sigma_D^2 sum_{n active} h(u/T - n)^2 (the DFnT
        samples are white within and across symbols)."""
        frac, j, act = self._active_taps(u)
        h = self._kernel(frac, j)
        return self.p.sigma_D2 * np.sum(act * h ** 2, axis=1)

    def autocorr(self, t1, t2):
        """E[x(t1) x*(t2)] = sigma_D^2 sum_{n active} h(t1/T - n) h(t2/T - n)."""
        t1 = np.atleast_1d(np.asarray(t1, float))
        t2 = np.atleast_1d(np.asarray(t2, float))
        t1, t2 = np.broadcast_arrays(t1, t2)
        shape = t1.shape
        t1, t2 = t1.ravel(), t2.ravel()
        out = np.empty(t1.size)
        K = self.K
        for a in range(0, t1.size, 1 << 12):
            v1, v2 = t1[a:a + 4096] / self.T, t2[a:a + 4096] / self.T
            base = np.floor(np.minimum(v1, v2)).astype(np.int64)
            span = int(np.ceil(np.max(np.abs(v1 - v2)))) + 2 * K + 1
            n = base[:, None] - K + 1 + np.arange(span)[None, :]
            act = (n >= 0) & (n % self.P_samp < self.N)
            h1 = self._h_at(v1[:, None] - n)
            h2 = self._h_at(v2[:, None] - n)
            out[a:a + 4096] = np.sum(act * h1 * h2, axis=1)
        return (self.p.sigma_D2 * out).reshape(shape)

    def _h_at(self, x):
        """h at arbitrary offsets x (general form, for autocorr)."""
        h = np.sinc(x)
        if self.wf.kernel == "rc":
            b = self.wf.rolloff
            with np.errstate(divide="ignore", invalid="ignore"):
                c = np.cos(np.pi * b * x) / (1.0 - (2.0 * b * x) ** 2)
            c = np.where(np.abs(np.abs(2 * b * x) - 1.0) < 1e-12,
                         np.pi / 4.0, c)
            h = h * c
        return h
