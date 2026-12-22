"""
Step 14 Part B checks report -> results/pipeline_checks.md, from
results/pipe_raw/ (study_pipeline_checks.py). "Why" texts in WHY.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ocdm_doppler import loop_filters as lf
from ocdm_doppler.loop_pipeline import map_gains, rm_per_sample
from ocdm_doppler.analytic_sigma import predict as predict_sigma
from study_acoustic_preset import nseg_for
from study_pipeline_checks import FILTERS, KS, SNRS, P, KD

RES = Path(__file__).parent / "results"
SNL = {0: "noiseless", 1: "WP"}
WHY = {
    "c1": """**Check 1 passes.** With the exact DC removal the pipeline at K = 1
gives the block detector's error to within 1e-13 on every block (S-curve,
K_d, σ_e/K_d and bias identical). *Why:* by linearity, subtracting the
window mean m inside the running sums (four product sums combined with m
and m² at the update) is algebraically the same as subtracting m from
|y|² first; the NCO phase continuing across blocks multiplies both lag
products by the same constant phase, which |A| removes. The cheaper
trailing-mean DC removal differs per block by up to 1.5e-4 (WP) because
each sample has a slightly different mean subtracted, but its statistics
are the same (σ_e/K_d within 1 %, K_d equal): the residual DC it leaves
varies slowly and falls between the two probes almost equally.
""",
    "c2": """**Check 2 passes: the cost does not grow with K** (46.00 → 46.04
RM/sample from K = 1 to 20; 23.00 → 23.02 with the trailing mean). *Why:*
every product is made once per sample whatever K is; an update only reads
the running sums (a few multiplications, K times per block). But the
pipelined detector costs more per sample than the block detector (17.1):
2.7× with the exact DC removal (three extra lag products per probe to
apply the mean after the fact) and 1.35× with the trailing mean (the NCO
phasor per probe per sample). Both are still 5–10× cheaper than CSB-2D
(240–360).
""",
    "c3": """**Check 3: with K > 1 and the same bandwidth in Hz, narrow loops are
~3.5× more accurate than the block loop, and the linear model with
correlated errors explains it; wide loops are slightly worse, because of
the window's delay.**

*Correlation.* The naive model (a sliding window, so ρ(j) = 1 − j/K) is
wrong: the measured ρ falls faster and turns negative (K = 20: ρ(1) =
+0.88, ρ(10) = −0.37). The detector's own per-sample weights d(k) predict
it (+0.86, −0.38). *Why:* the early-late error is the difference of two
probes, and its weights d(k) = h(+δ) − h(−δ) sum to zero over the window
(the two probes see a constant noise level equally). So the sum of ρ(j)
over all lags is ≈ 0 (0.003 for K = 5, 0.0015 for K = 20): the main
(signal × noise) part of the detector error has almost no power at low
frequencies. The block loop (K = 1) cannot use this, because consecutive
blocks do not overlap and their errors are independent; with overlapping
windows a narrow loop filter, which only passes low frequencies, removes
most of that noise.

*Narrow loops (p = 0.8, B_L = 0.11 per block).* RMSE drops from 1.27e-5
(K = 1) to 3.7e-6 (K = 5 and 20) at the WP and from 5.7e-6 to 1.2e-6
noiseless; the second order the same (1.19e-5 → 3.4e-6). Noiseless agrees
with the model within ~10 %; at the WP the measurement is 1.35–1.6× above
it (3.7e-6 vs 2.7e-6). *Why (hypothesis, not tested):* the model contains
only the linear term; the noise × noise term of the lag product does not
sum to zero and remains at low frequencies, and it matters only with
noise. The per-run bias of the block loop (−2 to −3e-6 in all 3 runs, the
a-dependent bias seen since Step 13) also falls to ≤ 6e-7 with K ≥ 5,
consistent with it being the low-frequency part of the data-pattern
self-noise, which the same zero-sum weights suppress.

*Wide loops (g = 1 per block).* K = 5 / 20 give 2.75e-5 / 3.19e-5 at the
WP: better than K = 1 (4.0e-5) but 1.5–1.9× above the plain model. The
delay model (c) brings that to within 10–20 % (2.53e-5 / 2.87e-5). *Why:*
the window spans the last K updates, so each error reflects the loop's
own estimates averaged over K updates (a delay of ~K/2 updates). A loop
whose response time is comparable to that delay (g = 1 per block: B_L of
one block, i.e. it settles within about one window) reacts to its own
delayed corrections and peaks, amplifying noise; a narrow loop (settling
over ~10 blocks) is too slow to notice the delay.
This sets the limit on how fast a pipelined loop can be: its bandwidth
must stay well below 1/(window length), as for any loop with a
measurement delay.

*Gain mapping.* B_L per update = B_L(block)/K, so the noise bandwidth in
Hz is the same for every K (table); first order g = 2B/(1 + B), second
order the critically damped equal-B_L design of the first-order pole
with that B_L. Note: 3 runs × 60 blocks per case, so the SE are rough.
""",
}


def boot_std(x, n=2000):
    x = np.asarray(x)
    idx = np.random.default_rng(13).integers(0, x.size, (n, x.size))
    return float(np.std(x)), float(np.std(np.std(x[idx], axis=1)))


def h_filtered(order, g1, g2, n=4000):
    """Impulse responses (window-centre estimate a_f, prediction a) to a
    unit detector error n_0 (a units) at a_true = 0."""
    a = b = 0.0
    hf, hp = np.zeros(n), np.zeros(n)
    for k in range(n):
        x = (1.0 if k == 0 else 0.0) - a
        hp[k] = a
        hf[k] = a + g1 * x
        if order == 2:
            b += g2 * x
            a = a + b + g1 * x
        else:
            a = a + g1 * x
    return hf, hp


def weight_rho(Nc, N, K):
    """Correlation between the linear detector-error terms of windows
    shifted by j N_c/K samples, from the detector's per-sample weights
    d(k) = h(+delta)(k) - h(-delta)(k) (as in analytic_sigma._terms):
    rho(j) = Re sum_k d(k) d*(k + j N_u) / sum |d|^2 (white per-sample
    noise; the quadratic term is ignored)."""
    M = Nc - 2 * N + 1
    c = (N - 1) / 2
    jj = np.arange(N)

    def h(Dl):
        cs = np.concatenate([[0], np.cumsum(np.exp(-2j * np.pi * Dl
                                                    * (jj - c)))])
        k = np.arange(Nc)
        lo1, hi1 = np.maximum(0, k - M + 1), np.minimum(k, N - 1)
        s1 = np.where(hi1 >= lo1, cs[np.clip(hi1 + 1, 0, N)]
                      - cs[np.clip(lo1, 0, N)], 0)
        lo2, hi2 = np.maximum(0, k - N - M + 1), np.minimum(N - 1, k - N)
        s2 = np.where(hi2 >= lo2, cs[np.clip(hi2 + 1, 0, N)]
                      - cs[np.clip(lo2, 0, N)], 0)
        return (s1 + s2) / N
    d = h(0.25 / N) - h(-0.25 / N)
    n0 = float(np.sum(np.abs(d) ** 2))
    Nu = Nc // K
    return np.array([float(np.real(np.sum(d[j * Nu:] * np.conj(
        d[:Nc - j * Nu])))) / n0 for j in range(K)])


def h_delayed(order, g1, g2, K, n=6000):
    """As h_filtered, but the error of update n sees the loop's own
    estimates over the window: x(n) = n_e(n) - mean of a_hat(n-K+1..n)
    (the probes moved K times during the N_c samples of the window,
    weights taken uniform). K = 1 is h_filtered."""
    a = b = 0.0
    past = [0.0] * K
    hf, hp = np.zeros(n), np.zeros(n)
    for k in range(n):
        past = past[1:] + [a]
        x = (1.0 if k == 0 else 0.0) - sum(past) / K
        hp[k] = a
        hf[k] = a + g1 * x
        if order == 2:
            b += g2 * x
            a = a + b + g1 * x
        else:
            a = a + g1 * x
    return hf, hp


def var_corr(h, rho):
    """Var of sum_k h_k n_{t-k} with corr(n_i, n_j) = rho[|i - j|]."""
    L = min(h.size, 4000)
    h = h[:L]
    r = np.zeros(L)
    r[:min(L, rho.size)] = rho[:L]
    full = np.correlate(h, h, mode="full")[L - 1:]       # sum h_k h_{k+j}
    v = float(full[0] * r[0] + 2 * np.sum(full[1:] * r[1:]))
    return max(v, 0.0)


def main(q=False):
    raw = RES / ("quick" if q else "") / "pipe_raw"
    out = []
    w = out.append
    w("# Step 14 Part B: the pipelined (sample-by-sample) loop — checks\n")
    w("Generated by `study_pipeline_checks.py` / `report_pipeline_checks.py`"
      + (" (--quick)" if q else "") + ". Module: "
      "`ocdm_doppler/loop_pipeline.py` (method in its docstring). 20 kHz "
      "acoustic preset, band-limited OCDM, single path, constant Doppler; "
      "SNR noiseless and the WP (4 dB label = −0.89 dB received).\n")

    # ---------------- c1 ----------------
    w("## 1. K = 1 reproduces the block loop\n")
    w("Open loop (probes fixed at â = a + ε), the same blocks (data and "
      "noise) through the pipeline (DC removal \"exact\" and \"trail\") and "
      "through the block detector (`cbsfs_dc`); a ~ U[−1e-3, 1e-3] per "
      "run. K_d0 from ε = ±0.02·P/N_seg (noiseless), σ_e/K_d = std(e at "
      "ε = 0)/K_d0, bias = mean(e at ε = 0)/K_d0; the first block of each "
      "run is excluded for \"trail\" (its trailing mean is not yet over a "
      "full window).\n")
    for nc in (20000, 10000):
        ds = [np.load(f) for f in sorted(raw.glob(f"c1_N{nc}_*.npz"))]
        if not ds:
            continue
        ns = nseg_for(nc)
        h = P / ns
        K0 = KD * ns / P
        offs = list(ds[0]["offs"])
        i0, im, ip = offs.index(0.0), offs.index(-0.02), offs.index(0.02)
        w(f"### N_c = {nc}, N_seg = {ns} ({len(ds)} runs × "
          f"{ds[0]['block_0'].shape[1]} blocks)\n")
        w("| quantity | SNR | block detector | pipeline exact | pipeline "
          "trail |\n|---|---|---|---|---|")
        for s in (0, 1):
            vals = {}
            for src in ("block", "exact", "trail"):
                sk = 1 if src == "trail" else 0

                def E(oi):
                    return np.concatenate([d[f"{src}_{oi}"][s][sk:]
                                           for d in ds])
                Kd = (E(im).mean() - E(ip).mean()) / (2 * 0.02 * h)
                e0 = E(i0)
                sd, se = boot_std(e0 / K0)
                vals[src] = dict(Kd=Kd, sd=sd, se=se, bias=e0.mean() / K0,
                                 bse=e0.std(ddof=1) / K0 / math.sqrt(e0.size),
                                 S=[E(o).mean() for o in range(len(offs))])
            w(f"| K_d (secant) | {SNL[s]} | " + " | ".join(
                f"{vals[x]['Kd']:.1f}" for x in ("block", "exact", "trail"))
              + " |")
            w(f"| σ_e/K_d0 | {SNL[s]} | " + " | ".join(
                f"{vals[x]['sd']:.3e} ± {vals[x]['se']:.0e}" for x in
                ("block", "exact", "trail")) + " |")
            w(f"| bias (mean e)/K_d0 | {SNL[s]} | " + " | ".join(
                f"{vals[x]['bias']:+.1e} ± {vals[x]['bse']:.0e}" for x in
                ("block", "exact", "trail")) + " |")
            w(f"| S-curve, mean e at ε/(P/N_seg) = "
              + ", ".join(f"{o:g}" for o in offs) + f" | {SNL[s]} | "
              + " | ".join(", ".join(f"{v:+.3f}" for v in vals[x]["S"])
                           for x in ("block", "exact", "trail")) + " |")
            de = max(float(np.max(np.abs(d[f"exact_{o}"][s] - d[f"block_{o}"][s])))
                     for d in ds for o in range(len(offs)))
            dt = max(float(np.max(np.abs(d[f"trail_{o}"][s][1:]
                                         - d[f"block_{o}"][s][1:])))
                     for d in ds for o in range(len(offs)))
            w(f"| max \\|e − e_block\\| per block | {SNL[s]} | — | "
              f"{de:.1e} | {dt:.1e} |")
        an = (predict_sigma(nc, ns, None), predict_sigma(nc, ns, 4.0))
        w(f"\nAnalytic σ_e/K_d (block detector): {an[0]:.2e} noiseless, "
          f"{an[1]:.2e} WP.\n")
    w(WHY.get("c1", ""))

    # ---------------- c2 ----------------
    w("## 2. Cost\n")
    w("Real multiplications per sample (Step 9 Part C conventions; "
      "formula in `loop_pipeline.rm_per_sample`): |y|² 2; per probe the "
      "NCO phasor 4, demodulation 2 and the lag products (1 complex "
      "product = 4, or 4 products = 16 with the exact DC removal); the "
      "running sums are additions; per update a few operations (|A|², the "
      "DC terms, the loop filter), K times per block. Block detector: "
      "(22·N_c − 16·N_seg + 13)/N_c.\n")
    w("| N_c | N_seg | DC | K = 1 | 2 | 5 | 10 | 20 | block detector |\n"
      "|---|---|---|---|---|---|---|---|---|")
    for nc in (20000, 10000):
        ns = nseg_for(nc)
        blk = (22 * nc - 16 * ns + 13) / nc
        for dc in ("exact", "trail"):
            w(f"| {nc} | {ns} | {dc} | " + " | ".join(
                f"{rm_per_sample(nc, ns, K, dc)['total']:.3f}"
                for K in (1, 2, 5, 10, 20)) + f" | {blk:.2f} |")
    w("")
    w(WHY.get("c2", ""))

    # ---------------- c3 ----------------
    w("## 3. Constant Doppler with K > 1: steady state against the linear "
      "model with correlated errors\n")
    nc = 20000
    ns = nseg_for(nc)
    K0 = KD * ns / P
    w(f"N_c = {nc}, N_seg = {ns}, exact DC removal. Block designs (K = 1) "
      "and their per-update gains for K updates per block at the same "
      "noise bandwidth in Hz (`map_gains`):\n")
    w("| filter | B_L per block | K | g1 per update | g2 per update | B_L "
      "per update | B_L in Hz (T_blk = 1 s) |\n|---|---|---|---|---|---|---|")
    for fn, o, g1, g2 in FILTERS:
        for K in KS:
            a1, a2 = map_gains(o, g1, g2, K)
            BL = lf.B_L(a1, a2)
            w(f"| {fn} | {lf.B_L(g1, g2):.3f} | {K} | {a1:.4f} | {a2:.5f} | "
              f"{BL:.4f} | {BL * K:.3f} |")
    w("")
    # measured autocorrelation of e in open loop per K
    rhos = {}
    sig = {}
    for K in KS:
        ds = [np.load(f) for f in sorted(raw.glob(f"c3ol_N{nc}_K{K}_*.npz"))]
        for s in (0, 1):
            es = [d["e"][s][K:] / K0 for d in ds]      # skip first block
            if not es:
                continue
            x = np.concatenate([e - e.mean() for e in es])
            v = np.mean(x ** 2)
            L = K                    # lags 0 .. K-1; no overlap beyond
            r = np.zeros(L)
            for j in range(L):
                r[j] = np.mean(np.concatenate(
                    [(e[j:] - e.mean()) * (e[:e.size - j] - e.mean())
                     for e in es])) / v
            rhos[K, s] = r
            sig[K, s] = math.sqrt(v)
    wr = {K: weight_rho(nc, ns, K) for K in KS}
    w("Correlation of the detector error between updates j apart (open "
      "loop, â = a; windows overlap by (K − j)/K). Measured, against (a) "
      "the detector's own per-sample weights d(k) of its linear error term "
      "(`analytic_sigma`): ρ(j) = Re Σ d(k) d*(k + j·N_u) / Σ|d|², and "
      "the naive boxcar model 1 − j/K. Beyond j = K − 1 the windows do "
      "not overlap and ρ = 0 in all models.\n")
    w("| K | SNR | σ_e/K_d0 per update | ρ(1) meas / (a) / boxcar | ρ(K/2) "
      "meas / (a) / boxcar |\n|---|---|---|---|---|")
    for K in KS:
        for s in (1, 0):
            if (K, s) not in rhos:
                continue
            r = rhos[K, s]
            if K == 1:
                w(f"| 1 | {SNL[s]} | {sig[K, s]:.2e} | — | — |")
                continue
            j2 = max(1, K // 2)
            w(f"| {K} | {SNL[s]} | {sig[K, s]:.2e} | {r[1]:+.3f} / "
              f"{wr[K][1]:+.3f} / {1 - 1 / K:.3f} | {r[j2]:+.3f} / "
              f"{wr[K][j2]:+.3f} / {1 - j2 / K:.3f} |")
    w("")
    w("Steady-state RMSE (after 10 loop time constants, per-run mean "
      "square, SE over runs) of the window-centre estimate (a_f) and the "
      "prediction, against the linear model: Var = Σ h_i h_j σ² ρ(i − j), "
      "h = impulse response of the estimate to a detector error, σ "
      "measured in open loop, ρ measured (b) or from the detector weights "
      "(a); (c) = (a) with the loop delay: the error of update n sees the "
      "mean of the loop's own estimates over the K updates spanned by its "
      "window (`h_delayed`), not only the current one. Mean = mean error "
      "of the window-centre estimate over the 3 runs (a ~ U[−1e-3, "
      "1e-3]), ± its spread over runs / √3.\n")
    w("| filter | K | SNR | RMSE a_f ± SE | predicted (b) / (a) / (c) "
      "delayed | mean | RMSE prediction | predicted (c) |\n"
      "|---|---|---|---|---|---|---|---|")
    for fn, o, g1b, g2b in FILTERS:
        for K in KS:
            ds = [np.load(f) for f in sorted(raw.glob(
                f"c3_N{nc}_K{K}_{fn.replace(' ', '_')}_*.npz"))]
            if not ds:
                continue
            g1, g2 = [float(x) for x in ds[0]["g"]]
            hf, hp = h_filtered(o, g1, g2)
            hfd, hpd = h_delayed(o, g1, g2, K)
            tau = max(1, int(10 / max(lf.B_L(g1, g2), 1e-6)))
            for s in (1, 0):
                if (K, s) not in rhos:
                    continue
                skip = min(tau, ds[0]["filt"][s].size // 3)
                msf = [np.mean((d["filt"][s][skip:] - float(d["a"])) ** 2)
                       for d in ds]
                msp = [np.mean((d["pred"][s][skip:] - float(d["a"])) ** 2)
                       for d in ds]
                rf = math.sqrt(np.mean(msf))
                rp = math.sqrt(np.mean(msp))
                sef = (np.std(np.sqrt(msf), ddof=1) / math.sqrt(len(msf))
                       if len(msf) > 1 else float("nan"))
                pf_b = sig[K, s] * math.sqrt(var_corr(hf, rhos[K, s]))
                pf_a = sig[K, s] * math.sqrt(var_corr(hf, wr[K]))
                pf_c = sig[K, s] * math.sqrt(var_corr(hfd, wr[K]))
                pp_c = sig[K, s] * math.sqrt(var_corr(hpd, wr[K]))
                mu = np.array([np.mean(d["filt"][s][skip:] - float(d["a"]))
                               for d in ds])
                w(f"| {fn} | {K} | {SNL[s]} | {rf:.2e} ± {sef:.0e} | "
                  f"{pf_b:.2e} / {pf_a:.2e} / {pf_c:.2e} | {mu.mean():+.1e}"
                  f" ± {mu.std(ddof=1) / math.sqrt(mu.size):.0e} | "
                  f"{rp:.2e} | {pp_c:.2e} |")
    w("")
    w(WHY.get("c3", ""))
    name = RES / ("quick/" if q else "") / "pipeline_checks.md"
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
