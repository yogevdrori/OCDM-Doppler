"""
Step 15 Part A addition: section "Feedforward phase-slope estimators" of
results/phase_detector.md (called by report_phase_detector.main), from
results/phase_raw/ff_*.npz and rg_*.npz (study_phase_ff.py).
"""

from __future__ import annotations

import numpy as np

from ocdm_doppler import phase_ff as pf
from study_phase_detector import SETTINGS, SNRS, P
from study_phase_ff import EPSF, EPSA, DIVS

C = 1500.0
WHY = {
    "summary": """### Summary of the addition (against the stop condition)

- The best feedforward phase estimator is the **least-squares phase slope
  over short segments (N_s = N_seg/4, 13 segments per window)**, 8
  RM/sample (half of early-late's 17.1).
- At the WP over the S3 speeds (0–6 m/s offsets from the nominal scale),
  **N_c 10000 (N_s 768): 0.83–0.88× early-late (12–17 % better), bias ≤
  0.06·σ**; **N_c 20000 (N_s 1536): 0.86–0.96× up to 4.5 m/s, 1.87× at
  6 m/s** (unwrapping slips). Tracking (from the previous window, ε ≈ 0)
  it is 0.83–0.87× at the WP in all three settings.
- It loses to early-late below ~2 dB (threshold effect: 1.2–2.4× at 0 dB).
- Against the stop rule ("beats early-late by more than ~15 % at the WP
  over the S3 speed range"): **borderline** — about 15 % at N_c 10000 over
  the whole range, less at N_c 20000 and not at 6 m/s. Reported for a
  decision before Part B.
""",
    "snr": """**Observation 6: the least-squares phase slope with short segments
is the most accurate estimator we have measured at ε = 0, 13–17 % below
early-late at the WP; Eynard & Laot's own form is not.** LS with N_s =
N_seg/4: 0.86 / 0.83 / 0.87 × early-late (ac20 / ac10 / wide) at the WP,
0.84–0.86 noiseless; with N_s = N_seg 0.97–1.08 (acoustic) and with N_seg/2
0.90–1.00. Eynard & Laot's mean of differences (a1) gets worse with shorter
segments (1.06–1.35×), because it keeps only the two end segments. The new
analytic σ (white z noise per segment, independent segments, |R| = A·D)
is 1.1–1.25× below every measured LS value for SNR ≥ 4 dB and ranks the
variants correctly. *Why:* a frequency estimate from a phase record is
best done by a least-squares line through all phases (Kay): its variance
falls as 1/M³ with the number M of segments, while the per-segment phase
noise grows only as M (shorter segments, ∝ 1/N_s); the net gain is 1/M²
at fixed N_c, so more, shorter segments win — until the per-segment SNR
gets too low for unwrapping. Our lag-N sum, like a1, uses only the two
ends of a lever (Observation 3); early-late on the lag sum has the same
edge-only weights and so lands between them.

**Observation 7: the gain disappears at low SNR.** LS N_seg/4 is 1.22× /
2.44× early-late at 0 dB (ac20 / ac10) and > 2× at −3 dB; N_seg/2 holds to
0 dB. *Why:* with N_s = N_seg/4 each segment phase has 4× more noise; once
its spread approaches π/2 the unwrapping slips by 2π now and then, and a
single slip moves the slope by a large amount (threshold effect).
""",
    "eps": """**Observation 8: away from the line the feedforward estimators
lose accuracy as the main lobe predicts, and with long segments they fail
at their unambiguous limit.** Offsets in units of P/N_seg (item 1): a1 with
N_s = N_seg rises from 1.05× to 1.35× early-late at ε = 0.4·P/N_seg
(WP; noiseless 1.08 → 1.44× at 0.45) following the analytic 1/D(ε) growth
within the same ~1.1 factor as at ε = 0, and at 0.45·P/N_seg it already
fails at the WP (12.8×, bias −4.7·σ_EL): noise pushes the per-segment
phase step past π, so it wraps before its nominal limit of 0.5·P/N_seg
(ac10: already at 0.4·P/N_seg, 4.8×).
LS N_seg/4 stays at 0.86–0.89× over the whole item-1 range. Over the S3 speeds (absolute offsets 0–7.5 m/s from the
nominal scale): LS N_seg/4 at ac10 (N_s = 768, unambiguous ±19.5 m/s) stays
at 0.83–0.88× early-late up to 6 m/s; at ac20 (N_s = 1536, ±9.8 m/s)
0.86–0.96× up to 4.5 m/s and 1.87× at 6 m/s; LS N_seg/2 fails beyond its
±4.9 m/s at ac20 (at 4.5 m/s already; wraps: errors of ~P/N_s). Bias ≤ 0.1·σ everywhere inside
the range. *Why:* the segment projection falls as the Dirichlet main lobe
D(ε·N_s/P), so the per-segment SNR drops with the offset; short segments
have a wide lobe and keep it; at ac20 with 6 m/s the per-segment SNR is
already low at the WP and a few unwrapping slips appear (the noiseless
column is still 1.00×).
""",
}


def section(raw):
    from report_phase_detector import boot_std
    out = []
    w = out.append
    ff = {st: [np.load(f) for f in sorted(raw.glob(f"ff_{st}_*.npz"))]
          for st in SETTINGS}
    if not any(ff.values()):
        return out
    w("## 5. Addition: feedforward phase-slope estimators\n")
    w("Module `ocdm_doppler/phase_ff.py`, script `study_phase_ff.py`; the "
      "same settings, seeds and blocks as section 2 (checked: a1 with "
      "N_s = N_seg and early-late reproduce section 2's values on the same "
      "blocks to 1e-18 / exactly). Per window: z = |y|² − mean demodulated "
      "at α̂, summed over M = ⌊N_c/N_s⌋ non-overlapping segments; φ_n = "
      "unwrap(arg R_n); **a1** = Eynard & Laot's mean of differences, "
      "**LS** = least-squares slope of φ_n (Kay); ε̂ = P/(2πN_s)·slope. "
      "Unambiguous for |ε| < P/(2N_s). Cost 8 RM/sample for every variant "
      "(|y|² 2, phasor 4, demodulation 2; O(M) per window). Analytic "
      "(`phase_ff.sigma`): per-segment phase variance S_v/(2N_s A² D²), "
      "independent segments; a1: 2σ_φ²/(M − 1)², LS: 12σ_φ²/(M(M² − 1)).\n")
    w("### σ against SNR at ε = 0 (relative to early-late on the same "
      "blocks)\n")
    for st in SETTINGS:
        zs = ff[st]
        if not zs:
            continue
        nc, ns = SETTINGS[st]["nc"], SETTINGS[st]["ns"]
        w(f"**{SETTINGS[st]['label']}** ({len(zs)} seeds × "
          f"{zs[0]['snr_el'].shape[1]} blocks). Columns: σ/σ_EL measured "
          "(analytic in brackets); N_s, M and the unambiguous range "
          "(±m/s) in the header.\n")
        hdr = ["SNR label", "EL σ ± SE"]
        for m in ("a1", "ls"):
            for dv in DIVS:
                Ns = ns // dv
                hdr.append(f"{m} N_s {Ns} (M {nc // Ns}, ±"
                           f"{P / (2 * Ns) * C:.1f})")
        w("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
        for si, snr in enumerate(SNRS):
            lab = None if np.isinf(snr) else snr
            el, ese = boot_std([z["snr_el"][si] for z in zs])
            row = [("∞" if lab is None else f"{snr:g}"),
                   f"{el:.2e} ± {ese:.0e}"]
            for m in ("a1", "ls"):
                for dv in DIVS:
                    v, _ = boot_std([z[f"snr_{m}_{dv}"][si] for z in zs])
                    an = pf.sigma(nc, ns // dv, lab, 0.0, m)
                    row.append(f"{v / el:.2f} ({an / el:.2f})")
            w("| " + " | ".join(row) + " |")
        w("")
    w(WHY["snr"])
    w("### σ and bias against the offset ε (feedforward from â = a − ε)\n")
    w("Item 1: offsets in units of P/N_seg (the early-late reference is "
      "its own σ at ε = 0, where our loop keeps it). Item 2's best variant "
      "(LS, N_s = N_seg/4) and LS N_seg/2 over the S3 speed range: "
      "absolute offsets 0–5e-3 (0–7.5 m/s). Entries σ/σ_EL(ε = 0) "
      "[analytic] and bias/σ_EL.\n")
    for st in ("ac20", "ac10"):
        zs = ff[st]
        if not zs:
            continue
        nc, ns = SETTINGS[st]["nc"], SETTINGS[st]["ns"]
        iwp = SNRS.index(4.0)
        for s, lab, si in ((1, "WP", iwp), (0, "noiseless", 0)):
            el, _ = boot_std([z["snr_el"][si] for z in zs])
            w(f"**{st}, {lab}** (σ_EL = {el:.2e})\n")
            w("| ε [P/N_seg] | ε [m/s] | a1 N_s = N_seg: σ [an.] | bias | "
              "LS N_seg/4: σ [an.] | bias |\n|---|---|---|---|---|---|")
            for ei, ef in enumerate(EPSF):
                eps = ef * P / ns
                cells = []
                for m, dv in (("a1", 1), ("ls", 4)):
                    x = np.concatenate([z[f"eps_{m}_{dv}"][s, ei]
                                        for z in zs])
                    an = pf.sigma(nc, ns // dv, None if s == 0 else 4.0,
                                  eps, m)
                    cells += [f"{np.std(x) / el:.2f} [{an / el:.2f}]",
                              f"{np.mean(x) / el:+.2f}"]
                w(f"| {ef:g} | {eps * C:.2f} | " + " | ".join(cells) + " |")
            w("")
        rg = [np.load(f) for f in sorted(raw.glob(f"rg_{st}_*.npz"))]
        if rg:
            for s, lab, si in ((1, "WP", SNRS.index(4.0)), (0, "noiseless",
                                                            0)):
                el, _ = boot_std([z["snr_el"][si] for z in zs])
                w(f"**{st}, {lab}, S3 speed range** (absolute offsets)\n")
                w("| offset [m/s] | LS N_s = " + f"{ns // 2}: σ | bias | LS "
                  f"N_s = {ns // 4}: σ | bias | a1 N_s = {ns // 4}: σ |\n"
                  "|---|---|---|---|---|---|")
                for ei, ea in enumerate(EPSA):
                    cells = []
                    for m, dv in (("ls", 2), ("ls", 4)):
                        x = np.concatenate([z[f"rng_{m}_{dv}"][s, ei]
                                            for z in rg])
                        cells += [f"{np.std(x) / el:.2f}",
                                  f"{np.mean(x) / el:+.2f}"]
                    x = np.concatenate([z[f"rng_a1_4"][s, ei] for z in rg])
                    cells.append(f"{np.std(x) / el:.2f}")
                    w(f"| {ea * C:.1f} | " + " | ".join(cells) + " |")
                w("")
    w(WHY["eps"])
    w(WHY["summary"])
    return out
