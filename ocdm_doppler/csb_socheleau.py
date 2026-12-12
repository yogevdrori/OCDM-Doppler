"""
Socheleau's cyclostationarity-based (CSB) single-scale Doppler estimator
(F.-X. Socheleau, IEEE JOE 50(2), 2025: Sec. IV-B-1, eqs. (20)-(23);
implementation Appendix D, eqs. (89)-(92)), as a baseline for the loop.

Time warp psi(t) = mu1 t + mu2 t^2 in OUR convention: the received signal
is x(t + A(t)) with A = integral of a, so for a constant a, psi(t) =
(1 + a) t (mu1 = 1 + a, mu2 = 0) and with an acceleration a(t) = a0 + a1 t,
mu2 = a1 / 2 [1/s]. The cyclic period is the block period Ts = P / fs
(P = the waveform's mean-power period in samples). Cost, eq. (89):

    J(mu1, mu2) = | (1/N) sum_k z_k exp(-i 2 pi (mu1 k + mu2 k^2 / fs) / P) |^2,
    z_k = |r(k / fs)|^2.

Coarse grid: for each mu2, all mu1 on a uniform grid by one chirp
Z-transform (eq. (90); Bluestein, numpy only); refinement: gradient ascent
with the analytic gradient (91) and the Barzilai-Borwein step (92), in
grid-step units for both parameters (mu1 - 1 and mu2 differ in scale by
~1e3); max_iter and tol are parameters, the number of iterations is
recorded.

Defaults (derived from the observation length T = N / fs): bounds
|mu1 - 1| <= 10/1500 (|v| <= 10 m/s) and |mu2| <= 1/(2 1500) (|acc| <= 1
m/s^2, c = 1500 m/s); steps d_mu1 = Ts/(3 T), d_mu2 = Ts/(2 T^2)
(Socheleau's 1/6 m/s and 1/2 m/s^2 at T = 1 s). For T << 1 s the mu2 grid
collapses to mu2 = 0 (d_mu2 exceeds the bound); the 2D refinement still
searches mu2.

Variants: "2d" (as published) and "1d" (mu2 = 0 fixed: our restriction for
a known static Doppler, NOT Socheleau's method). Only the fundamental
cycle frequency, no DC removal, as in the paper.

`received_stream` builds the |r|^2 input from any waveform / channel /
Doppler profile: at oversample = 1 it is exactly the loop's stream
(loop_wf2 blocks of N_c samples, per-block noise [seed, 0xA015E, block]);
oversample > 1 evaluates the continuous-time model at os·fs with the same
noise PSD (power os·P_n per sample) -- a check variant only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .channel import rx_block, received
from .doppler_profile import as_profile
from .loop_wf import _noise_amp, _block_noise

C_SOUND = 1500.0


# ---------------------------------------------------------------------------
# cost, gradient, CZT
# ---------------------------------------------------------------------------
def _phase_frac(k, P, delta, mu2, fs):
    """(mu1 k + mu2 k^2/fs)/P modulo 1 with mu1 = 1 + delta, accurate for
    large k: the k/P part is taken exactly as (k mod P)/P."""
    k = np.asarray(k, dtype=np.float64)
    return np.mod((np.mod(k, P) + delta * k + mu2 * k * k / fs) / P, 1.0)


def csb_cost(z, delta, mu2, P, fs):
    """J at mu1 = 1 + delta, mu2 (eq. 89)."""
    k = np.arange(z.size)
    S = np.mean(z * np.exp(-2j * np.pi * _phase_frac(k, P, delta, mu2, fs)))
    return float(abs(S) ** 2)


def csb_grad(z, delta, mu2, P, fs):
    """(J, dJ/dmu1, dJ/dmu2) (eq. 91): J = |S|^2,
    dS/dmu1 = mean(z (-i 2 pi k / P) e), dS/dmu2 = mean(z (-i 2 pi k^2 /
    (fs P)) e), dJ = 2 Re(conj(S) dS)."""
    k = np.arange(z.size, dtype=np.float64)
    e = z * np.exp(-2j * np.pi * _phase_frac(k, P, delta, mu2, fs))
    S = e.mean()
    d1 = np.mean(e * (-2j * np.pi * k / P))
    d2 = np.mean(e * (-2j * np.pi * k * k / (fs * P)))
    return (float(abs(S) ** 2), float(2 * (np.conj(S) * d1).real),
            float(2 * (np.conj(S) * d2).real))


def czt(x, m, w, a):
    """Chirp Z-transform X_j = sum_k x_k a^(-k) w^(j k), j = 0..m-1, with
    a, w given as phases (a = exp(i 2 pi a), w = exp(-i 2 pi w), unit modulus)
    -- Bluestein: j k = (j^2 + k^2 - (j - k)^2) / 2."""
    n = x.size
    L = 1 << int(math.ceil(math.log2(n + m - 1)))
    k = np.arange(n, dtype=np.float64)
    j = np.arange(m, dtype=np.float64)

    def wpow(q):                       # w^(q/2) = exp(-i pi w q)
        return np.exp(-1j * np.pi * np.mod(w * q, 2.0))
    y = x * np.exp(-2j * np.pi * np.mod(a * k, 1.0)) * wpow(k * k)
    v = np.zeros(L, dtype=complex)
    v[:m] = np.conj(wpow(j * j))
    kk = np.arange(1, n, dtype=np.float64)
    v[L - n + 1:] = np.conj(wpow(kk[::-1] ** 2))
    Y = np.fft.ifft(np.fft.fft(y, L) * np.fft.fft(v))
    return wpow(j * j) * Y[:m]


def csb_grid(z, P, fs, delta0, d1, m1, mu2_values):
    """J[i2, j] on mu1 = 1 + delta0 + j d1 (j < m1) for each mu2 (eq. 90):
    one CZT per mu2 value."""
    n = z.size
    k = np.arange(n, dtype=np.float64)
    base = z * np.exp(-2j * np.pi * np.mod(k, P) / P)
    out = np.empty((len(mu2_values), m1))
    for i, mu2 in enumerate(mu2_values):
        x = base * np.exp(-2j * np.pi * np.mod(mu2 * k * k / (fs * P), 1.0))
        X = czt(x, m1, d1 / P, delta0 / P)       # sum x e^{-i2pi(d0+j d1)k/P}
        out[i] = np.abs(X / n) ** 2
    return out


# ---------------------------------------------------------------------------
# estimator
# ---------------------------------------------------------------------------
@dataclass
class CSBConfig:
    P: int = 20
    fs: float = 4e6
    a_max: float = 10.0 / C_SOUND
    mu2_max: float = 1.0 / (2 * C_SOUND)
    d1_frac: float = 1 / 3          # d_mu1 = d1_frac Ts / T
    d2_frac: float = 1 / 2          # d_mu2 = d2_frac Ts / T^2
    variant: str = "2d"             # "2d" (published) or "1d" (mu2 = 0)
    max_iter: int = 100
    tol: float = 1e-4               # in grid steps


@dataclass
class CSBResult:
    a_hat: float
    mu1: float
    mu2: float
    J: float
    n_iter: int
    capped: bool
    grid_a: float
    grid_mu2: float
    grid: dict = field(default_factory=dict)


def csb_steps(n, cfg: CSBConfig):
    T = n / cfg.fs
    Ts = cfg.P / cfg.fs
    d1 = cfg.d1_frac * Ts / T
    d2 = cfg.d2_frac * Ts / T ** 2
    m1 = int(math.floor(2 * cfg.a_max / d1)) + 1
    if cfg.variant == "1d":
        mu2s = np.array([0.0])
    else:
        n2 = int(math.floor(cfg.mu2_max / d2))
        mu2s = d2 * np.arange(-n2, n2 + 1)
    return d1, d2, m1, mu2s


def csb_estimate(z, cfg: CSBConfig, keep_grid: bool = False) -> CSBResult:
    """Coarse grid (CZT) + Barzilai-Borwein gradient ascent."""
    z = np.asarray(z, dtype=np.float64)
    n = z.size
    d1, d2, m1, mu2s = csb_steps(n, cfg)
    delta0 = -cfg.a_max
    G = csb_grid(z, cfg.P, cfg.fs, delta0, d1, m1, mu2s)
    i2, j1 = np.unravel_index(int(np.argmax(G)), G.shape)
    gd, gm2 = delta0 + j1 * d1, float(mu2s[i2])
    two = cfg.variant == "2d"

    # normalised coordinates theta = (delta / d1, mu2 / d2)
    def grad(th):
        J, g1, g2 = csb_grad(z, th[0] * d1, th[1] * d2 if two else 0.0,
                             cfg.P, cfg.fs)
        return J, np.array([g1 * d1, g2 * d2 if two else 0.0])

    lo = np.array([-cfg.a_max / d1, -cfg.mu2_max / d2])
    hi = -lo
    th0 = np.array([gd / d1, gm2 / d2])
    J0, g0 = grad(th0)
    nrm = np.linalg.norm(g0)
    it, capped = 0, False
    if nrm > 0:
        th1 = np.clip(th0 + 0.05 * g0 / nrm, lo, hi)
        while True:
            it += 1
            J1, g1 = grad(th1)
            dx, dg = th1 - th0, g1 - g0
            den = float(dg @ dg)
            step = abs(float(dx @ dg)) / den if den > 0 else 0.0
            th2 = np.clip(th1 + step * g1, lo, hi)
            if np.linalg.norm(th2 - th1) < cfg.tol:
                th1 = th2
                break
            if it >= cfg.max_iter:
                capped = True
                break
            th0, g0, th1 = th1, g1, th2
    else:
        th1 = th0
    delta, mu2 = th1[0] * d1, th1[1] * d2 if two else 0.0
    J = csb_cost(z, delta, mu2, cfg.P, cfg.fs)
    gJ = float(G.max())
    if J < gJ:                     # never return worse than the grid point
        delta, mu2, J = gd, gm2, gJ
    res = CSBResult(a_hat=delta, mu1=1 + delta, mu2=mu2, J=J, n_iter=it,
                    capped=capped, grid_a=gd, grid_mu2=gm2)
    if keep_grid:
        res.grid = dict(G=G, delta0=delta0, d1=d1, d2=d2, mu2s=mu2s)
    return res


# ---------------------------------------------------------------------------
# input stream
# ---------------------------------------------------------------------------
def received_stream(params, waveform, channel, profile, n_blocks: int,
                    N_c: int = 24000, snr: float = float("inf"),
                    seed: int = 0, start_block: int = 0,
                    oversample: int = 1) -> np.ndarray:
    """Complex received samples r of n_blocks blocks. oversample = 1: the
    loop's stream exactly (rx_block per block + the per-block noise stream);
    oversample > 1: the continuous-time model at os fs, white noise of the
    same PSD (power os P_n per sample, seeded [seed, 0x05C5B, block])."""
    prof = as_profile(profile)
    p = params.with_(a_true=float(prof.a(0.0)), snr_db=float("inf"))
    ws = waveform.signal(p, seed)
    amp = _noise_amp(p, (snr,))[0]
    out = []
    for i in range(n_blocks):
        b = start_block + i
        if oversample == 1:
            y = rx_block(ws, channel, p, N_c, prof, start_sample=b * N_c)
            if amp > 0:
                y = y + amp * _block_noise(seed, b, N_c)
        else:
            n = N_c * oversample
            t = (b * N_c + np.arange(n) / oversample) * p.T_samp_ns
            y = received(ws, channel, p, t, prof)
            if amp > 0:
                rng = np.random.default_rng([seed, 0x05C5B, b])
                y = y + amp * math.sqrt(oversample) * (
                    rng.standard_normal(n) + 1j * rng.standard_normal(n))
        out.append(y)
    return np.concatenate(out)
