"""
Step 15 Part A report -> results/phase_detector.md and
figures/fig_phase_scurve.png from results/phase_raw/
(study_phase_detector.py). "Why" texts in WHY.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ocdm_doppler.analytic_sigma import predict as el_predict
from ocdm_doppler.analytic_sigma import predict_rx as el_predict_rx
from ocdm_doppler.phase_detector import (phase_sigma, phase_sigma_rx,
                                         rm_per_sample)
from report_acoustic_motion import boot_rms
from report_pipeline_checks import h_filtered
from study_phase_detector import (SETTINGS, SNRS, EPS, DETS, FILTERS,
                                  LOOP_DETS, P)

RES = Path(__file__).parent / "results"
FIG = Path(__file__).parent / "figures"
DLAB = {"e_el": "early-late e/K_d0", "e_phc": "phase, centre probe (e_phi)",
        "e_phpm": "phase from the two EL probes",
        "a1_sum": "A1: arg Σ R_{n+1}R_n*, non-overlapping",
        "a1_unwrapped": "A1: mean of unwrapped differences"}
STY = {"e_el": ("C0", "o", "-"), "e_phc": ("C1", "s", "--"),
       "e_phpm": ("C2", "^", "-."), "a1_sum": ("C3", "v", ":"),
       "a1_unwrapped": ("C4", "D", ":")}
WHY = {
    "scurve": """**Observation 1: the phase detector has half the pull-in, as
expected, and its sign and gain come out as derived.** Every phase variant
has K_d = 0.99–1.00 (by construction 1) and the same sign as early-late;
the linear range is ±0.45·P/N against ±0.55·P/N, and the pull-in
±0.50–0.55·P/N (the phase wraps there) against ±1.10·P/N for early-late
(its zero crossing near the first null of the main lobe). *Why:* the phase
of the lag sum turns by 2πN·ε/P, so it wraps when the residual reaches
P/(2N); early-late compares the magnitudes of two probes and keeps its
sign until the line leaves the main lobe at ~P/N. Beyond the wrap the
phase sawtooth crosses zero upwards at ε = ±P/N (figure): stable
false-lock points of A2, where |A| is at its first null so the phase is
noise-dominated. For a feedforward
estimator (A1) from the nominal scale, this means |a| < P/(2N): 1.6e-3
(2.4 m/s) with N_seg 6144, 3.3e-3 (4.9 m/s) with 3072 — the S3 speeds
(|v| ≤ 6 m/s) need a coarse first estimate (or a shorter segment).
""",
    "sigma": """**Observation 2: as a detector, e_φ is 1.2–1.3× noisier than
early-late at every SNR from noiseless down to 0 dB, and the analytic model
predicts it.** Measured e_φ/EL = 1.21–1.30 (N_c 20000), 1.11–1.27 (10000),
1.18–1.20 (Step 12 wide). The phase from our two probes (e_φ,±) is the
same quantity (within 2 %) at no extra cost. The new analytic σ of e_φ
(same A, S_v, window weights and Q as `analytic_sigma`; linear term with
the weights (s1 − s2)/N, noise × noise term Var(Im Q₀)) is 1.07–1.19× below
the measurement for SNR ≥ 0 dB — the same ratio as the early-late formula
(1.04–1.17) — so both share the known self-noise excess and the predicted
ratio e_φ/EL (1.22–1.26) matches the measured one. *Why:* both read the
same lag sums and the same samples: in both the signal × noise term lives
only at the window edges (interior contributions cancel). The early-late
difference of two magnitudes at ±δ and the phase of one sum are two
linear functionals of the same edge noise; the model says the phase one
collects 1.2–1.3× more noise per unit of ε. Below −3 dB both formulas
fail (outliers: the phase wraps, the early-late leaves the main lobe).

**Observation 3: Eynard & Laot's averaged form on non-overlapping
segments is as good as early-late at the acoustic settings, and worse at
Step 12's.** A1 (mean of unwrapped differences) has 4.06e-5 vs EL 3.87e-5
at the WP (N_c 20000, M = 3 segments), 1.14e-4 vs 1.17e-4 (10000, M = 3),
but 4.85e-5 vs 3.21e-5 (wide, M = 2 segments only). *Why:* the phase of
the lag-N sum telescopes to the difference between the average phases of
the first and last N lag positions, a lever of only N_c − 2N + 1
positions (7713 at N_c 20000); the non-overlapping form spans (M − 1)·N
(12288) with M − 1 = 2 independent differences, a longer lever for the
same samples. With M = 2 (wide) it has one difference only. This also
says the lag-N phase is not the best phase estimator on these data: a
least-squares slope over all segment phases (Kay's frequency estimator)
should do better still — not tested.
""",
    "cost": """**Observation 4: the phase costs nothing extra if it is read from
our two probes (17.1 RM/sample = early-late); on its own it is half the
cost.** A centre probe alone (the lag sum at α̂, A1/A2 on A) costs 9.5
RM/sample and the non-overlapping A1 8.0 (no lag products), against 17.1
for early-late. *Why:* early-late needs two correlations, the phase only
one; Eynard & Laot's form also drops the lag products, keeping one
product per segment.
""",
    "loop": """**Observation 5: in the loop, A2 is 1.17–1.35× worse than
early-late with the same filter, exactly as its open-loop σ predicts.** WP
RMSE, N_c 20000: 1.57–1.60e-5 vs 1.34e-5 (first order p = 0.8), 4.8–4.9e-5
vs 3.9e-5 (g = 1), 1.53–1.56e-5 vs 1.31e-5 (second order); N_c 10000 and
the Step 12 setting alike; noiseless 1.3–1.4×. Predicted (open-loop σ ×
√Σh²) within 2–9 % for every detector. The per-seed bias is about the
same for both (WP 4–5e-6 at N_c 20000, 2e-5 at 10000). *Why:* in a
linear loop the steady-state error is the detector noise filtered by the
loop, so the detector with the lower σ_e/K_d wins by the same ratio; the
phase detector's unit gain buys nothing, since early-late is normalised
by its K_d anyway.
""",
    "summary": """## Summary and recommendation for Part B

- **The phase-difference detector (A2) is clearly worse than early-late in
  our loop:** 1.2–1.3× higher σ_e/K_d and loop RMSE at the same filter,
  with half the pull-in range (±0.5 vs ±1.1·P/N_seg). It is free (from our
  two probes), so it can serve as a by-product, e.g. a lock or wrap
  indicator, but not as the tracking detector. Recommendation: keep
  early-late in our loops for Part B; do not run A2 there.
- **Eynard & Laot's feedforward estimator (A1, non-overlapping segments,
  unwrapped) is a competitive cheap baseline:** about early-late's σ at
  the acoustic settings (1.0–1.05×) at 8 RM/sample, but unambiguous only
  for |a − â₀| < P/(2N_seg) (1.6e-3, 2.4 m/s at N_seg 6144). For Part B it
  should be run per window as the task plans, from the nominal scale and,
  where the speeds exceed that, from a coarse estimate (to be decided:
  e.g. a shorter segment, or the previous window's estimate, which makes
  it a tracker).
- Untested idea from observation 3: a least-squares phase slope over all
  segments might beat the lag-N phase and early-late.
""",
}


def boot_std(per_seed, n=2000):
    """per_seed: list of arrays (values of one seed). Pooled std (about
    the pooled mean) and its bootstrap SE over seeds."""
    xs = [np.asarray(x)[np.isfinite(x)] for x in per_seed]
    allx = np.concatenate(xs)
    s = float(np.std(allx))
    rng = np.random.default_rng(5)
    bs = []
    for _ in range(n):
        idx = rng.integers(0, len(xs), len(xs))
        bs.append(np.std(np.concatenate([xs[i] for i in idx])))
    return s, float(np.std(bs))


def rx_label(s):
    return "∞" if np.isinf(s) else f"{s - 4.89:+.2f}"


def main(q=False):
    raw = RES / ("quick" if q else "") / "phase_raw"
    out = []
    w = out.append
    w("# Step 15 Part A: the phase-difference detector and estimator\n")
    w("Generated by `study_phase_detector.py` / `report_phase_detector.py`"
      + (" (--quick)" if q else "") + "; module "
      "`ocdm_doppler/phase_detector.py`. SNR labels are transmit-referred "
      "(received = label − 4.89 dB; WP 4 dB = −0.89 dB received).\n")
    w("## Definition and sign\n")
    w("Our cost is |A(α)| with the lag-N_seg sum A(α) = (1/N_c) Σ_k "
      "R(α, k + N) R*(α, k) of the segment projections R of z = |y|² − "
      "mean. The cyclic line of |y|² lies at α_t = (1 + a)/P, so R(α, k) ∝ "
      "e^{j2π(α_t − α)k} and **arg A(α) = 2πN(α_t − α)**. At α = α̂ = (1 + "
      "â)/P: arg A = 2πN·ε/P with ε = a − â, hence\n")
    w("- **e_φ = (P/(2πN))·arg A(α̂) = ε** (centre probe; positive when â "
      "is too small — the same sign as our early-late e; K_d = 1);")
    w("- our two early-late probes sit at α̂ ± δ, δ = 1/(4N), i.e. "
      "2πNδ = π/2, so arg(jA₊) = arg(−jA₋) = 2πNε/P: **e_φ,± = (P/(2πN))·"
      "arg(j(A₊ − A₋))** gives the same phase from the sums we already "
      "compute (no extra correlation);")
    w("- **A1 (Eynard & Laot, feedforward):** â = â₀ + e_φ from the nominal "
      "(â₀ = 0) or a coarse estimate; unambiguous for |a − â₀| < P/(2N), "
      "half the early-late pull-in. Their averaged form, on "
      "non-overlapping segments n = 0..M−1 (M = ⌊N_c/N⌋): φ_n = arg R(α̂, "
      "nN), unwrapped, slope = mean of the differences = (φ_{M−1} − φ₀)/"
      "(M − 1); and arg Σ_n R_{n+1}R_n* on the same segments. These "
      "differ from e_φ: they use M − 1 segment pairs instead of all "
      "N_c − 2N + 1 lag positions (M = 3, 3, 2 here).")
    w("- **A2:** e_φ (or e_φ,±) in place of the early-late error in the "
      "loop, â += g·e_φ (K_d = 1).\n")
    w("The sign was checked on the noiseless simulation (S-curves below: "
      "slope +1.00 at ε = 0 for every phase variant).\n")

    # ------------------------------------------------------------ S-curves
    w("## 1. Noiseless S-curves\n")
    w("Mean over 4 seeds × 5 blocks (a per seed); ε in units of P/N_seg; "
      "early-late normalised to K_d0 = 2(4 − π)N/P. K_d = slope at 0 "
      "(±0.05·P/N); linear range = largest |ε| up to which |e/ε − K_d| ≤ "
      "10 %·K_d; pull-in = smallest |ε| > 0 at which sign(e) ≠ sign(ε) "
      "(a zero crossing for early-late, the phase wrap for e_φ).\n")
    w("| setting | detector | K_d (slope at 0) | e(0) offset | linear "
      "range [P/N] | pull-in − / + [P/N] |\n|---|---|---|---|---|---|")
    fig, axs = plt.subplots(1, len(SETTINGS), figsize=(14, 4.2))
    for ax, st in zip(axs, SETTINGS):
        ds = [np.load(f) for f in sorted(raw.glob(f"sc_{st}_*.npz"))]
        if not ds:
            continue
        ns = SETTINGS[st]["ns"]
        h = P / ns
        i0 = int(np.argmin(np.abs(EPS)))
        for d in DETS:
            v = np.concatenate([z[d] for z in ds])
            m = np.nanmean(v, axis=0) / h            # in units of P/N
            if not np.isfinite(m).any():
                continue
            kd = (m[i0 + 1] - m[i0 - 1]) / (EPS[i0 + 1] - EPS[i0 - 1])
            lin = 0.0
            for i in range(i0 + 1, EPS.size):
                jj = 2 * i0 - i
                ok = all(abs(m[x] / EPS[x] - kd) <= 0.1 * abs(kd)
                         for x in (i, jj))
                if not ok:
                    break
                lin = EPS[i]
            pin = []
            for side in (-1, 1):
                rng_ = range(i0 + side, -1 if side < 0 else EPS.size, side)
                pv = next((abs(EPS[i]) for i in rng_
                           if np.sign(m[i]) != np.sign(EPS[i])), np.nan)
                pin.append(pv)
            w(f"| {st} | {DLAB[d]} | {kd:.3f} | {m[i0] * h:+.1e} | "
              f"{lin:.2f} | {pin[0]:.2f} / {pin[1]:.2f} |")
            c, mk, ls = STY[d]
            ax.plot(EPS, m, ls=ls, color=c, marker=mk, ms=3, markevery=5,
                    label=DLAB[d])
        for x in (-1, -0.5, 0.5, 1):
            ax.axvline(x, color="0.6", lw=0.7, ls=":")
        ax.plot(EPS, EPS, color="k", lw=0.6)
        ax.set_title(SETTINGS[st]["label"], fontsize=8)
        ax.set_xlabel("ε = a − â  [P/N_seg]")
        ax.set_ylabel("e / K_d  [P/N_seg]")
        ax.set_ylim(-1.0, 1.0)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=6.5, loc="upper left")
    fig.suptitle("Noiseless S-curves (dotted: ±P/(2N_seg), ±P/N_seg; black:"
                 " e = ε)", fontsize=9)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fq = "quick_" if q else ""
    fig.savefig(FIG / f"fig_{fq}phase_scurve.png", dpi=120)
    plt.close(fig)
    w(f"\n![S-curves](../figures/fig_{fq}phase_scurve.png)\n")
    w(WHY.get("scurve", ""))

    # ------------------------------------------------------------ sigma
    w("## 2. σ_e/K_d against SNR (ε = 0)\n")
    w("Same blocks for every detector and SNR (noise = amplitude × the same "
      "noise block); a per seed (±1e-3, Step 12: ±6.67e-3), estimators "
      "evaluated at â = a. σ = pooled std over all blocks (about the pooled "
      "mean), SE by bootstrap over seeds; outliers = fraction with |e| > "
      "P/(4N) (half the phase detector's unambiguous range). Analytic: "
      "early-late `analytic_sigma.predict`, phase `phase_detector."
      "phase_sigma` (derivation in its docstring).\n")
    for st in SETTINGS:
        ds = [np.load(f) for f in sorted(raw.glob(f"sg_{st}_*.npz"))]
        if not ds:
            continue
        nc, ns = SETTINGS[st]["nc"], SETTINGS[st]["ns"]
        nb = ds[0]["e_el"].shape[1]
        w(f"### {SETTINGS[st]['label']} ({len(ds)} seeds × {nb} blocks)\n")
        w("| SNR label (rx) | EL meas ± SE | EL analytic | meas/an | e_φ "
          "meas ± SE | e_φ analytic | meas/an | e_φ / EL (meas) | e_φ,± "
          "meas | A1 Σ meas | A1 unwrapped meas | outliers EL / e_φ / A1 "
          "|\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s, snr in enumerate(SNRS):
            lab = None if np.isinf(snr) else snr
            r = {d: boot_std([z[d][s] for z in ds]) for d in DETS}
            ol = {d: float(np.mean(np.abs(np.concatenate(
                [z[d][s] for z in ds])) > P / (4 * ns))) for d in
                ("e_el", "e_phc", "a1_sum")}
            ae = el_predict(nc, ns, lab)
            ap = phase_sigma(nc, ns, lab)
            w(f"| {'∞' if lab is None else f'{snr:g}'} ({rx_label(snr)}) | "
              f"{r['e_el'][0]:.2e} ± {r['e_el'][1]:.0e} | {ae:.2e} | "
              f"{r['e_el'][0] / ae:.2f} | {r['e_phc'][0]:.2e} ± "
              f"{r['e_phc'][1]:.0e} | {ap:.2e} | {r['e_phc'][0] / ap:.2f} | "
              f"{r['e_phc'][0] / r['e_el'][0]:.2f} | {r['e_phpm'][0]:.2e} | "
              f"{r['a1_sum'][0]:.2e} | {r['a1_unwrapped'][0]:.2e} | "
              f"{ol['e_el']:.3f} / {ol['e_phc']:.3f} / {ol['a1_sum']:.3f} |")
        _, (pl, pq) = phase_sigma_rx(nc, ns, -0.89, parts=True)
        w(f"\nAnalytic split of e_φ at the WP: signal × noise {pl:.2e}, "
          f"noise × noise {pq:.2e}.\n")
    w(WHY.get("sigma", ""))

    # ------------------------------------------------------------ cost
    w("## 3. Cost\n")
    w("Real multiplications per sample, the `count_ops_lag0` / "
      "`rm_per_sample` conventions (|y|² 2; per probe recursive phasor 4 "
      "+ demodulation 2 per sample and one complex lag product 4 per lag "
      "position, N_c − 2N + 1 positions; running sums are additions; "
      "arg, divisions and per-window scalars not counted). Formula in "
      "`phase_detector.rm_per_sample`.\n")
    w("| setting | early-late | phase from the EL probes (e_φ,±) | EL + "
      "centre probe | centre probe alone (A1/A2 on A) | A1 on "
      "non-overlapping segments |\n|---|---|---|---|---|---|")
    for st in SETTINGS:
        nc, ns = SETTINGS[st]["nc"], SETTINGS[st]["ns"]
        w(f"| {st} | " + " | ".join(f"{rm_per_sample(nc, ns, m):.2f}" for m
                                     in ("el", "phpm", "el+phc", "phc",
                                         "a1seg")) + " |")
    w("")
    w(WHY.get("cost", ""))

    # ------------------------------------------------------------ loop
    w("## 4. Closed loop, constant Doppler\n")
    w("Block loop from â = a (no acquisition), 20 seeds × 60 blocks, first "
      "10 blocks discarded; the same filter for every detector (gains per "
      "block, K_d0 for early-late, 1 for the phase detectors). Filtered "
      "estimate â + g1·e/K_d of each block against a. RMSE = √(mean of "
      "per-seed mean squares), bootstrap SE over seeds; bias = rms of the "
      "per-seed mean error; fluctuation = rms of the within-seed std. "
      "Linear prediction = σ(open loop, section 2) × √(Σ h²), h = impulse "
      "response of the filtered estimate.\n")
    w("| setting | filter | detector | SNR | RMSE ± SE | predicted | bias | "
      "fluctuation |\n|---|---|---|---|---|---|---|---|")
    for st in SETTINGS:
        ds = [np.load(f) for f in sorted(raw.glob(f"lp_{st}_*.npz"))]
        sg = [np.load(f) for f in sorted(raw.glob(f"sg_{st}_*.npz"))]
        if not ds:
            continue
        for fi, (fn, o, g1, g2) in enumerate(FILTERS):
            hf, _ = h_filtered(o, g1, g2, n=2000)
            for d in LOOP_DETS:
                for s, snr in ((1, 4.0), (0, float("inf"))):
                    ex = [z[f"f{fi}_{d}_s{s}"][10:] - float(z["a"])
                          for z in ds]
                    r = boot_rms([np.mean(x ** 2) for x in ex])
                    bias = math.sqrt(np.mean([x.mean() ** 2 for x in ex]))
                    fl = math.sqrt(np.mean([x.var() for x in ex]))
                    si = SNRS.index(snr)
                    pred = (boot_std([z[d][si] for z in sg])[0]
                            * math.sqrt(np.sum(hf ** 2)) if sg else np.nan)
                    w(f"| {st} | {fn} | {DLAB[d]} | "
                      f"{'WP' if s else 'noiseless'} | {r[0]:.2e} ± "
                      f"{r[1]:.0e} | {pred:.2e} | {bias:.1e} | {fl:.2e} |")
    w("")
    w(WHY.get("loop", ""))
    import report_phase_ff
    out.extend(report_phase_ff.section(raw))
    w(WHY.get("summary", ""))
    name = RES / ("quick/" if q else "") / "phase_detector.md"
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
