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
from report_acoustic_motion import boot_rms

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
    "c3": """**Check 3 (20 runs): with K ≥ 5 and the same bandwidth in Hz, the
narrow loops are 4.1–4.5× more accurate than the block loop; the linear
model with the measured correlation predicts it within 4 %.** First order
p = 0.8: 1.36e-5 (K = 1) → 3.32e-6 / 3.27e-6 (K = 5 / 20) at the WP,
5.9e-6 → 1.3e-6 noiseless; second order: 1.28e-5 → 2.87e-6 / 2.82e-6 and
5.5e-6 → 1.1e-6. Predicted with the measured ρ (b): 3.20e-6 / 3.13e-6 and
2.83e-6 / 2.79e-6. Both the bias and the fluctuation fall: the per-run bias
from 5.5–6.1e-6 to 0.8–0.9e-6 (WP) and from 2.1–2.3e-6 to 0.2e-6
(noiseless).

*Why — the telescoping of the linear term.* In the analytic model
(`results/analytic_sigma.md`, `analytic_sigma._terms`) the signal × noise
part of the error is Σ_k d(k)·n(k) with weights d(k) = h(+δ)(k) − h(−δ)(k)
over the window. Inside the window each sample enters the segment sums of
both probes equally (the probes' phasor sums Σ_j e^{∓j2πδ(j − c)} are
equal), so d(k) is exactly zero there: it lives only within ~2·N_seg of
the window edges (checked: 100 % of Σ|d|² there, max |d| in the middle
7e-17 for a 60000-sample window, Σ_k d(k) = 0 to 4e-16). With a sliding
window each sample therefore enters with weight +h at the leading edge
and leaves with −h at the trailing edge, and over a span of windows its
contributions cancel: the sum of the linear errors of all windows in a
span depends only on the samples at the two ends of the span. The split
shows it directly (WP, same data): averaged over B blocks the linear part
falls as B^−0.91…0.93 for K = 5 and 20 (1/B: only the span ends remain)
against B^−0.51 for the block loop (1/√B: independent blocks), and the
noiseless (data-pattern) part as B^−1.00 against B^−0.52. The noise ×
noise part does not telescope (B^−0.48 for every K): it is a product of
two noise sums, not a weighted sum of samples, so overlapping windows
share it without cancelling. Over 9 blocks at K ≥ 5 it is 1.55e-6 of the
total 2.7e-6 (linear 2.05e-6, data pattern 0.9e-6) against 2.75e-6 of
1.46e-5 for the block loop: the floor the pipeline is left with.

*Why the per-run bias falls.* The block loop's per-run bias (the
a-dependent detector bias seen since Step 4) is the data-pattern error
averaged over the run; in a block loop that average converges only as
1/√B per independent block, and the narrow loop keeps a ~5e-6 remainder.
The data-pattern part telescopes like the linear one (B^−1.0), so with
overlapping windows it averages out — what remains (0.2e-6 noiseless) is
the true detector bias.

*The models.* The naive model (a sliding window, so ρ(j) = 1 − j/K) is
wrong: the measured ρ falls faster and turns negative (K = 20: ρ(1) =
+0.87, ρ(10) = −0.36). The detector's own weights d(k) predict it (+0.86,
−0.38), but they describe only the linear term, so the prediction (a)/(c)
is 1.2–1.27× low at the WP and 1.1× noiseless; the measured ρ (b) contains
the noise × noise term and the data pattern and predicts the WP within
4 %. Wide loops (g = 1 per block): K = 5 / 20 give 2.73e-5 / 3.19e-5 at
the WP, better than K = 1 (4.04e-5) but 1.5–1.9× above the model without
delay; with the delay (the window spans the last K updates, so the loop
sees its own corrections ~K/2 updates late) the fluctuation is within
10–13 % of the model (c). A loop whose response time is comparable to that
delay reacts to its own delayed corrections and amplifies noise; a narrow
loop is too slow to notice.

*Gain mapping.* B_L per update = B_L(block)/K, so the noise bandwidth in
Hz is the same for every K (table); first order g = 2B/(1 + B), second
order the critically damped equal-B_L design of the first-order pole with
that B_L.
""",
    "ref": """**The pipeline beats the short-segment block loop, but not our most
accurate block estimator.** On the same data, the one-block refinement
over a 9-block window (the narrow loops' memory) with N_seg = 32768 has
1.42e-6 at the WP and 7.0e-7 noiseless — 2.0–2.3× better than the
pipelined loops at the WP (2.8–3.3e-6) and 1.5–1.9× noiseless
(1.1–1.3e-6) — and close to its
analytic σ_e/K_d (1.32e-6 / 0.55e-6). *Why:* thanks to the telescoping, a
narrow pipelined loop behaves like one long window that keeps the short
segment: the analytic σ_e/K_d of a single 9-block window with N_seg =
6144 is 3.0e-6, about what the pipeline reaches. What it cannot do is use
a longer segment: N_seg is tied to the window (N_seg ≤ 0.45·N_c, here
6144 for N_c = 20000), and for the same 9-block observation the analytic
model gives 1.32e-6 with N_seg = 32768 against 3.0e-6 with 6144: K_d
grows ∝ N_seg, faster than the error terms. The long-segment
estimate, however, is a single estimate per 9 s window: it has 9 s of
latency, assumes the Doppler constant over that window (on the S1-long
ramps a(t) changes by 9β over it), and is not a tracker. A pipeline with a
longer window (and so a longer N_seg) would combine both, at the price of
the window's delay (see the wide-loop result above).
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
    nrun = len(list(raw.glob(f"c3ol_N{nc}_K1_*.npz")))
    w(f"Steady-state error ({nrun} runs of 60 blocks, a ~ U[−1e-3, 1e-3] "
      "per run, from â = a; the first 10 loop time constants, at most a "
      "third of the run, discarded) of the window-centre estimate (a_f) and "
      "the prediction. RMSE = √(mean over runs of the per-run mean "
      "square), SE by bootstrap over runs. Split as in "
      "`parabolic_detector.md`: **bias** = rms over runs of the per-run "
      "mean error (each run has its own constant a); **fluctuation** = rms "
      "of the within-run std — the part the linear model describes. Linear "
      "model: Var = Σ h_i h_j σ² ρ(i − j), h = impulse response of the "
      "estimate to a detector error, σ measured in open loop; ρ measured "
      "(b) or from the detector weights (a); (c) = (a) with the loop delay "
      "(the error of update n sees the mean of the loop's own estimates "
      "over the K updates its window spans, `h_delayed`).\n")
    w("| filter | K | SNR | RMSE a_f ± SE | predicted (b) / (a) / (c) "
      "delayed | bias (rms of run means) | fluctuation (within-run std) | "
      "fluctuation / (c) | RMSE prediction |\n"
      "|---|---|---|---|---|---|---|---|---|")
    c3rows = {}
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
                ef = [d["filt"][s][skip:] - float(d["a"]) for d in ds]
                msf = [np.mean(x ** 2) for x in ef]
                msp = [np.mean((d["pred"][s][skip:] - float(d["a"])) ** 2)
                       for d in ds]
                rf, sef = boot_rms(msf)
                rp, _ = boot_rms(msp)
                bias = math.sqrt(np.mean([x.mean() ** 2 for x in ef]))
                fl = math.sqrt(np.mean([x.var() for x in ef]))
                pf_b = sig[K, s] * math.sqrt(var_corr(hf, rhos[K, s]))
                pf_a = sig[K, s] * math.sqrt(var_corr(hf, wr[K]))
                pf_c = sig[K, s] * math.sqrt(var_corr(hfd, wr[K]))
                c3rows[fn, K, s] = (rf, sef, bias, fl, pf_c)
                w(f"| {fn} | {K} | {SNL[s]} | {rf:.2e} ± {sef:.0e} | "
                  f"{pf_b:.2e} / {pf_a:.2e} / {pf_c:.2e} | {bias:.2e} | "
                  f"{fl:.2e} | {fl / pf_c:.2f} | {rp:.2e} |")
    w("")

    # ---------------- refinement with a long segment ----------------
    rs = [np.load(f) for f in sorted(raw.glob("ref_N20000_*.npz"))]
    if rs:
        nl, L = int(rs[0]["nseg_long"]), int(rs[0]["L"])
        w("### The most accurate block estimator on the same data\n")
        w(f"Step 9's one-block refinement (g = 1 from the truth, â = a, "
          f"estimate â + e/K_d0): **long** — one window of L = {L} samples "
          f"= {L // nc} blocks, the noise-equivalent memory 1/B_L of the "
          f"p = 0.8 loops (B_L = 0.111 per block), N_seg = {nl} (analytic "
          f"WP optimum among N_seg ≤ L/2); **short** — one block, N_seg = "
          f"{ns} (the block loop's detector). Same runs (seeds, a, data and "
          f"noise) as the constant-Doppler loops above; {len(rs)} runs × "
          f"{rs[0]['ref_long_1'].size} long windows. Analytic σ_e/K_d of "
          f"the long window: {predict_sigma(L, nl, 4.0):.2e} (WP), "
          f"{predict_sigma(L, nl, None):.2e} (noiseless).\n")
        w("| estimator | SNR | RMSE ± SE | bias (rms of run means) | "
          "fluctuation (within-run std) |\n|---|---|---|---|---|")
        for s in (1, 0):
            for nm, lab in (("long", f"refinement, {L // nc} blocks, "
                             f"N_seg {nl}"),
                            ("short", f"refinement, 1 block, N_seg {ns}")):
                ex = [d[f"ref_{nm}_{s}"] for d in rs]
                r_, se_ = boot_rms([np.mean(x ** 2) for x in ex])
                b_ = math.sqrt(np.mean([x.mean() ** 2 for x in ex]))
                f_ = math.sqrt(np.mean([x.var() for x in ex]))
                w(f"| {lab} | {SNL[s]} | {r_:.2e} ± {se_:.0e} | {b_:.2e} | "
                  f"{f_:.2e} |")
            for fn in ("1st p=0.8", "2nd cd p1=0.8"):
                for K in KS:
                    if (fn, K, s) in c3rows:
                        rf, sef, bias, fl, _ = c3rows[fn, K, s]
                        w(f"| loop {fn}, K = {K} (from the table above) | "
                          f"{SNL[s]} | {rf:.2e} ± {sef:.0e} | {bias:.2e} | "
                          f"{fl:.2e} |")
        w("")
        w(WHY.get("ref", ""))

        # ---------------- split of the detector error ----------------
        w("### The detector error split into its parts (WP, open loop)\n")
        w("On the same data, |y|² = z_s + z_n with z_s = |y_noiseless|² and "
          "z_n the rest (signal × noise cross term + noise²). The lag "
          "products are bilinear in z, so A = A_ss + (A_sn + A_ns) + A_nn "
          "exactly (DC removal included, recombined error = the block "
          "detector to "
          f"{max(float(d['split_check']) for d in rs):.0e}). Parts of e/K_d0: "
          "**noiseless** e_s (from A_ss: the data-pattern self-noise), "
          "**linear** e_lin (first order in A_sn + A_ns: signal × noise), "
          "**rest** e_quad = e − e_s − e_lin (noise × noise and the "
          "curvature of |·|). What a narrow loop sees is the mean of e over "
          "a span of B blocks (all K·B updates in it): its rms is shown for "
          "B = 1, 3, 9, with the slope s of rms ∝ B^(−s) between B = 1 and "
          "9: s = 0.5 for errors independent from block to block (an "
          "average of B independent values), s = 1 when the sum over "
          "overlapping windows telescopes (only the ends of the span are "
          "left, whatever B). Below: the former ratio R, M = 10 blocks' "
          "worth of updates "
          "(10·K). R = Σ_j ρ(j) (the error power near zero frequency "
          "relative to white): R ≈ 1 for errors independent from update to "
          "update (K = 1: blocks do not overlap), R ≈ K for errors that only "
          "repeat over overlapping windows (a boxcar), and R → 0 for a part "
          "whose sum over overlapping windows telescopes. The bias of each "
          "part (its mean over the updates) is included in E[(mean)²], so a "
          "per-run bias keeps R up.\n")
        w("| K | part | rms per update | rms of the B-block mean, B = 1 / 3 "
          "/ 9 | slope s | R (M = 10 blocks) |\n|---|---|---|---|---|---|")
        for K in KS:
            for nm, lab in (("tot", "total e"), ("s", "noiseless e_s"),
                            ("lin", "linear e_lin"),
                            ("quad", "rest e_quad")):
                xs = [d[f"split_K{K}_{nm}"] for d in rs]
                e2 = np.mean(np.concatenate(xs) ** 2)

                def brms(B):
                    Mu = B * K
                    mm = np.concatenate([x[:x.size // Mu * Mu]
                                         .reshape(-1, Mu).mean(1)
                                         for x in xs])
                    return math.sqrt(np.mean(mm ** 2))
                r1, r3, r9 = brms(1), brms(3), brms(9)
                R = 10 * K * brms(10) ** 2 / e2
                w(f"| {K} | {lab} | {math.sqrt(e2):.2e} | {r1:.2e} / "
                  f"{r3:.2e} / {r9:.2e} | {math.log(r1 / r9) / math.log(9):.2f}"
                  f" | {R:.3f} |")
        w("")
        # where the linear weights live (the run's window and a 3x longer one)
        for ncw in (nc, 3 * nc):
            Mw = ncw - 2 * ns + 1
            cc = (ns - 1) / 2
            jj = np.arange(ns)

            def hw(Dl):
                cs = np.concatenate([[0], np.cumsum(np.exp(
                    -2j * np.pi * Dl * (jj - cc)))])
                k = np.arange(ncw)
                lo1, hi1 = np.maximum(0, k - Mw + 1), np.minimum(k, ns - 1)
                s1 = np.where(hi1 >= lo1, cs[np.clip(hi1 + 1, 0, ns)]
                              - cs[np.clip(lo1, 0, ns)], 0)
                lo2, hi2 = (np.maximum(0, k - ns - Mw + 1),
                            np.minimum(ns - 1, k - ns))
                s2 = np.where(hi2 >= lo2, cs[np.clip(hi2 + 1, 0, ns)]
                              - cs[np.clip(lo2, 0, ns)], 0)
                return (s1 + s2) / ns
            d = hw(0.25 / ns) - hw(-0.25 / ns)
            d2 = np.abs(d) ** 2
            edge = np.zeros(ncw, bool)
            edge[:2 * ns] = True
            edge[-2 * ns:] = True
            w(f"- Linear weights d(k) = h(+δ) − h(−δ) over a window of "
              f"N_c = {ncw}, N_seg = {ns}: {edge.mean() * 100:.0f} % of the "
              f"samples are within 2·N_seg of an edge and they carry "
              f"{d2[edge].sum() / d2.sum() * 100:.1f} % of Σ|d|²; elsewhere "
              f"max |d| = {np.abs(d[~edge]).max() if (~edge).any() else 0:.1e}"
              f" (max {np.abs(d).max():.2f}); |Σ_k d(k)| / Σ_k |d(k)| = "
              f"{abs(d.sum()) / np.abs(d).sum():.1e}.")
        w("")
    w(WHY.get("c3", ""))
    name = RES / ("quick/" if q else "") / "pipeline_checks.md"
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
