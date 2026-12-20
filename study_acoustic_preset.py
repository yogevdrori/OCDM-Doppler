"""
Step 13 Part A: the acoustic preset (20 kHz sampling, 20 kHz carrier,
band-limited OCDM) and its checks -> results/acoustic_preset.md.

  1. carrier and CFO cancel in |y|^2 (single path; constant a and a ramp);
     multipath for contrast (path phases e^{-j2pi f_Tx tau_p})
  2. invariance, constant Doppler: 20 kHz vs 4 MHz with the same sample
     counts (N_c = 20000, N_seg = 2048) and seeds: per-block e, K_d0, the
     S-curve, sigma_e/K_d at the WP and noiseless, vs analytic_sigma
  3. the numbers that set the Part B problem (analytic, per scenario and
     block length)

Usage: .venv\\Scripts\\python.exe study_acoustic_preset.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from ocdm_doppler import (OCDMBLWaveform, single_path, exponential_pdp,
                          preset_noisy_22jan)
from ocdm_doppler import discriminator as disc
from ocdm_doppler.cbsfs_dc import cost_function_dc
from ocdm_doppler.channel import received, rx_block
from ocdm_doppler.doppler_profile import RampDoppler
from ocdm_doppler.loop_wf import _noise_amp, _block_noise
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.analytic_sigma import predict as predict_sigma
from ocdm_doppler.presets_acoustic import preset_acoustic, FS_ACOUSTIC

RES = Path(__file__).parent / "results"
P = 20
C_S = 1500.0
WF = OCDMBLWaveform()
NC_INV, NS_INV = 20000, 2048
KD0 = 2 * (4 - math.pi)


def e_vals(y, a_hats, dp, ns):
    d = 0.25 / ns
    ap = disc.predicted_alpha(np.asarray(a_hats, float), dp, 1)
    c = cost_function_dc(y, np.concatenate([ap + d, ap - d]), dp, N_seg=ns)
    n = ap.size
    return disc.error_from_costs(c[:n], c[n:])


def places(w):
    w("## 0. Places that assume 4 MHz or 1 GHz\n")
    w("Searched: `ocdm_doppler/*.py` and the scripts that Part B would "
      "reuse (constants, time units, tolerances, closed forms with f_Tx, "
      "noise seeding). **No existing module has to change**: every "
      "package function takes its rates from SystemParams.\n")
    w("| place | what | consequence at 20 kHz |\n|---|---|---|")
    rows = [
        ("`params.SystemParams` defaults", "f_samp_syn = 4e6, f_Tx = 1e9, "
         "cfo = 1e3", "set by `presets_acoustic.preset_acoustic` "
         "(f_samp_syn, f_Tx = 20 kHz); CFO kept (cancels, check 1)"),
        ("`csb_socheleau.CSBConfig.fs`", "default 4e6", "must be passed "
         "(fs = 20e3); the bounds a_max = 10/1500, mu2_max = 1/3000 s⁻¹ "
         "and the steps Ts/(3T), Ts/(2T²) are physical / derived from fs "
         "and are right once fs is set"),
        ("`channel.received`, `signal_tv`, `signal_model.rx`, "
         "`channel_norm`", "carrier phase 2π f_Tx A(t), path phases "
         "e^{−j2π f_Tx τ_p}, CFO term", "generic in f_Tx, f_samp_syn; "
         "single path: cancels in |y|²; multipath: interference depends on "
         "f_Tx (check 1)"),
        ("`doppler_profile` docstring", "\"f_Tx = 1 GHz\": closed-form A(t) "
         "needed for the carrier phase", "still required at 20 kHz "
         "(CallableDoppler takes the closed-form A); less critical"),
        ("`loop_tv*`, `loop_wf*`, `gearshift*`", "T_blk = N_c·T_samp_ns "
         "(seconds only for a_bar, t_block)", "generic"),
        ("`gearshift` / `gearshift2` lock rules, windows, n95, η",
         "all in blocks / updates", "generic; the time to lock in seconds "
         "scales with T_blk"),
        ("`loop_wf._block_noise`", "seeded per block index", "generic"),
        ("`signal_bl` (band-limited OCDM)", "T = T_samp_syn, kernel in "
         "samples", "generic"),
        ("`analytic_sigma`, `results/*kd0*.json`, `cost_accuracy.csv`",
         "sample counts only", "valid unchanged (check 2)"),
        ("`study_gearshift.py`", "FS = 4e6; '.006' s per block in reports "
         "and figures", "not reusable as is → new runner/analysis "
         "(`study_acoustic_motion.py`)"),
        ("`study_gearshift2.analyse_motion`", "lock window nwin = 0.3/dt, "
         "RMSE over the last 1 s (dt passed in seconds)", "at 0.5–1 s "
         "blocks these windows are 0–2 blocks → own analysis in Part B"),
        ("`study_gearshift3.py`", "T = 24000/4e6 in the design", "not "
         "reusable; Part B design in `study_acoustic_design.py`"),
        ("`study_csb_static.py` / `study_equal_complexity.py`", "FS = 4e6, "
         "csb_all(fs=FS)", "static only; not used for Part B"),
    ]
    for a, b, c in rows:
        w(f"| {a} | {b} | {c} |")
    w("")


def check1(w):
    a = 1.7e-3
    n = 20000
    w("## 1. Carrier and CFO cancel in |y|²\n")
    w("Band-limited OCDM, 20 kHz sampling, a = 1.7e-3, one block of "
      f"{n} samples, noiseless; the reference is f_Tx = 20 kHz, CFO = "
      "1 kHz (the preset's CFO). Relative difference = max | |y|² − "
      "|y_ref|² | / max |y_ref|².\n")
    w("| channel | profile | variant | relative difference of \\|y\\|² |\n"
      "|---|---|---|---|")
    for chn, mk in (("single path", lambda p: single_path(p)),
                    ("exp PDP D_max 8 (contrast)",
                     lambda p: exponential_pdp(8, 4))):
        for prn, prof in (("constant a", a), ("ramp 2e-4/s", RampDoppler(a, 2e-4))):
            ref_p = preset_acoustic(a_true=a)
            ws = WF.signal(ref_p, 5)
            t = np.arange(n) * ref_p.T_samp_ns
            yr = np.abs(received(ws, mk(ref_p), ref_p, t, prof)) ** 2
            for vn, pv in (("f_Tx = 1 GHz", ref_p.with_(f_Tx=1e9)),
                           ("CFO = 0", ref_p.with_(cfo=0.0)),
                           ("f_Tx = 1 GHz, CFO = 0",
                            ref_p.with_(f_Tx=1e9, cfo=0.0))):
                y = np.abs(received(ws, mk(pv), pv, t, prof)) ** 2
                w(f"| {chn} | {prn} | {vn} | "
                  f"{np.max(np.abs(y - yr)) / np.max(yr):.1e} |")
    w("\n**Why.** For one path the carrier, the CFO and the Doppler phase "
      "2π·f_Tx·A(t) multiply y by a unit-modulus factor, which |y|² removes "
      "exactly (differences at rounding level). With several paths each "
      "path carries its own phase e^{−j2π f_Tx τ_p}, so the interference "
      "pattern in |y|² depends on the carrier: multipath results at 20 kHz "
      "will differ from 4 MHz / 1 GHz even at the same sample counts.\n")


def check2(w, quick):
    nb = 30 if quick else 200
    nk = 6 if quick else 20
    out = {}
    for nm, mk in (("20 kHz", lambda a: preset_acoustic(a_true=a)),
                   ("4 MHz", lambda a: preset_noisy_22jan(float("inf")).with_(
                       cbsfs_deltas=(0,), a_true=a))):
        h = P / NS_INV
        es = {4.0: [], float("inf"): []}
        ks, scs = [], []
        offs = np.linspace(-1.5, 1.5, 25) * h
        for i in range(nb):
            rng = np.random.default_rng([i, 0xAC0])
            a = float(rng.uniform(-1e-3, 1e-3))
            p = mk(a)
            ws = WF.signal(p, 930000 + i)
            dp = detector_params(p, ws.P_samp)
            y0 = rx_block(ws, single_path(p), p, NC_INV, a)
            wn = _block_noise(930000 + i, 0, NC_INV)
            for snr in es:
                amp = _noise_amp(p, (snr,))[0]
                y = y0 + amp * wn
                if np.isinf(snr) and i < nk:
                    d = 0.02 * h
                    ev = e_vals(y, [a - d, a, a + d], dp, NS_INV)
                    ks.append((ev[0] - ev[2]) / (2 * d))
                    es[snr].append(ev[1])
                    if i < 4:
                        scs.append(e_vals(y, a + offs, dp, NS_INV))
                else:
                    es[snr].append(e_vals(y, [a], dp, NS_INV)[0])
        out[nm] = dict(e={k: np.array(v) for k, v in es.items()},
                       K=np.array(ks), S=np.array(scs))
    K = KD0 * NS_INV / P
    w("## 2. Invariance at constant Doppler: 20 kHz vs 4 MHz\n")
    w(f"Same sample counts (N_c = {NC_INV}, N_seg = {NS_INV}), same seeds "
      f"and data, band-limited OCDM, single path, {nb} independent blocks "
      f"(a ~ U[−1e-3, 1e-3]); e at â = a; K_d0 from â = a ± 0.02·P/N_seg on "
      f"{nk} noiseless blocks; S-curve (25 offsets over ±1.5·P/N_seg) on 4 "
      "blocks. σ_e/K_d = std(e)/K_d0 (analytic K_d0 = "
      f"{K:.1f}); analytic: `analytic_sigma.predict`.\n")
    w("| quantity | 20 kHz | 4 MHz | max \\|difference\\| |\n|---|---|---|---|")
    a20, a4 = out["20 kHz"], out["4 MHz"]
    w(f"| K_d0 (noiseless secant) | {a20['K'].mean():.2f} | "
      f"{a4['K'].mean():.2f} | {np.max(np.abs(a20['K'] - a4['K'])):.1e} |")
    w(f"| S-curve (4 blocks × 25 offsets) | | | "
      f"{np.max(np.abs(a20['S'] - a4['S'])):.1e} |")
    for snr, lb in ((4.0, "WP (4 dB label, −0.89 dB received)"),
                    (float("inf"), "noiseless")):
        e20, e4 = a20["e"][snr], a4["e"][snr]
        idx = np.random.default_rng(2).integers(0, e20.size, (2000, e20.size))
        se = np.std(np.std(e20[idx], axis=1)) / K
        an = predict_sigma(NC_INV, NS_INV, 4.0 if np.isfinite(snr) else None)
        w(f"| σ_e/K_d, {lb} | {np.std(e20) / K:.3e} ± {se:.1e} | "
          f"{np.std(e4) / K:.3e} | per-block e: "
          f"{np.max(np.abs(e20 - e4)):.1e} |")
        rr = np.std(e20[idx], axis=1) / np.std(e4[idx], axis=1)
        w(f"| σ_e/K_d ratio 20 kHz / 4 MHz, {lb} (paired bootstrap) | "
          f"{np.std(e20) / np.std(e4):.3f} ± {np.std(rr):.3f} | | |")
        w(f"| analytic σ_e/K_d, {lb} | {an:.3e} | | measured (mean of the "
          f"two rates) / analytic "
          f"{(np.std(e20) + np.std(e4)) / 2 / K / an:.3f} |")
    w("\n**Why.** At constant Doppler the noiseless received samples are "
      "y(k) = x((1 + a)k − τ) times a phase, with time in samples; the "
      "sample rate only rescales seconds, and the phase (carrier, CFO, "
      "Doppler) cancels in |y|². So noiseless, every sample-domain quantity "
      "— e, K_d0, the S-curve, σ_e/K_d — is the same at 20 kHz and 4 MHz up "
      "to rounding. With noise, the same noise samples are added to a "
      "signal whose per-sample phase differs between the two rates (the "
      "carrier and CFO advance by a different angle per sample), so the "
      "signal × noise term of |y|² is a different, equally distributed "
      "realisation: the per-block values differ, the statistics agree "
      "within the Monte-Carlo error (ratio above). "
      "The measured σ_e/K_d is above the analytic value by about the "
      "15 % seen for all noiseless / large-N_seg cases "
      "(`results/analytic_sigma.md`).\n")
    return out


SCEN = [("S1 Socheleau motion (constant acceleration)", "S1", None, None),
        ("S2 waves V_w 0.5, T_w 8 s", "S2", 0.5, 8.0),
        ("S2 waves V_w 0.5, T_w 4 s", "S2", 0.5, 4.0),
        ("S2 waves V_w 1, T_w 8 s", "S2", 1.0, 8.0),
        ("S2 waves V_w 1, T_w 4 s", "S2", 1.0, 4.0)]
NCS = (4000, 10000, 20000)


NSEG_CAND = (512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192)


def nseg_for(nc):
    """N_seg minimising the analytic sigma_e/K_d at the WP (candidates with
    N_seg <= 0.45 N_c); the optimum is ~0.25-0.3 N_c (larger N_seg leaves
    too few autocorrelation terms M = N_c - 2 N_seg + 1)."""
    c = [n for n in NSEG_CAND if n <= 0.45 * nc]
    return min(c, key=lambda n: predict_sigma(nc, n, 4.0))


def changes(kind, Vw, Tw, T):
    """(largest change of a per block = block-mean to block-mean,
    largest change within one block)."""
    if kind == "S1":
        s = 1.0 / C_S                        # |vdot| <= 1 m/s^2
        return s * T, s * T
    A = Vw / C_S
    w = 2 * math.pi / Tw
    # block means of a sinusoid: amplitude A sinc(T/Tw); successive means
    # differ by at most 2 A |sin(w T/2)| sinc
    m = A * abs(np.sinc(T / Tw))
    return 2 * m * abs(math.sin(w * T / 2)), 2 * A * abs(math.sin(w * T / 2))


def check3(w):
    w("## 3. The numbers that set the problem (20 kHz)\n")
    w("Per block length N_c (T_blk = N_c/20000 s) and scenario: the "
      "largest change of a from one block mean to the next, the largest "
      "change of a within one block, σ_e/K_d at the WP (analytic; measured values are 1.0–1.3× above, "
      "`results/analytic_sigma.md`; N_seg = the analytic optimum ≤ "
      "0.45·N_c, and 2048), the main-lobe half-width of our "
      "cost P/N_seg and of CSB's J over the block P/L (L = N_c) and over "
      "Socheleau's 1 s (P/20000 = 1e-3). Ratios: within-block change / "
      "(P/L) — the fraction of J's main lobe the Doppler sweeps during the "
      "window — and per-block change / σ_e/K_d.\n")
    w("| scenario | N_c (T_blk) | Δa per block (max) | Δa within block (max) "
      "| N_seg | σ_e/K_d WP | P/N_seg | P/L | within / (P/L) | per block / σ "
      "|\n|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for nm, kind, Vw, Tw in SCEN:
        for nc in NCS:
            T = nc / FS_ACOUSTIC
            dpb, dwb = changes(kind, Vw, Tw, T)
            for ns in sorted({nseg_for(nc), 2048} - ({2048} if 2048 > 0.45 * nc
                                                       else set())):
                s = predict_sigma(nc, ns, 4.0)
                rows.append((nm, nc, T, dpb, dwb, ns, s))
                w(f"| {nm} | {nc} ({T:g} s) | {dpb:.2e} | {dwb:.2e} | {ns} | "
                  f"{s:.2e} | {P / ns:.2e} | {P / nc:.1e} | "
                  f"{dwb / (P / nc):.3f} | {dpb / s:.1f} |")
    w("")
    w("At Socheleau's T_obs = 1 s (L = 20000, P/L = 1e-3) the within-window "
      "change is the N_c = 20000 row of each scenario: "
      + "; ".join(f"{nm.split(' (')[0]}: {changes(k, V, Tw, 1.0)[1] / 1e-3:.2f}"
                  for nm, k, V, Tw in SCEN) + " main-lobe half-widths.\n")
    w("**Why (CSB needs mu2 at this rate).** CSB's J is a coherent "
      "projection over the window: it peaks sharply only if the Doppler "
      "is constant to within a small fraction of its main-lobe half-width "
      "P/L during the window. At 4 MHz a 6 ms window saw a change of "
      "~4e-6 against P/L = 8e-4 (0.5 %), so a constant-Doppler (1-D) "
      "search was enough. At 20 kHz, over Socheleau's 1 s window, a "
      "1 m/s² acceleration changes a by 6.7e-4 = 0.67 of P/L: the "
      "phase of the cyclic line drifts by a large part of a cycle across "
      "the window, the 1-D peak smears and shifts, and the second "
      "parameter mu2 (the chirp rate of the warp) is needed. Shorter "
      "windows reduce the ratio quadratically (change ∝ T, P/L ∝ 1/T), "
      "but widen J's lobe and raise its noise.\n")
    w("**Why (the loop's problem).** The loop sees the change per block "
      "as a ramp: with a first-order filter the lag is (change per "
      "block)/g, and the per-block change is now up to ~20× the detector "
      "noise σ_e/K_d for 1 s blocks (last column; it was ~0.1× at 4 MHz, "
      "4e-6 against 4.6e-5). Short blocks (0.2 s) keep the per-block "
      "change below the noise but have 5–10× more noise per update. A "
      "second-order loop removes the "
      "ramp lag; for the waves the loop must follow a sinusoid of period "
      "4–8 s with updates every 0.2–1 s, i.e. only 4–40 updates per "
      "period, so its bandwidth must be a sizeable fraction of the update "
      "rate, which lets more noise through.\n")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    out = ["# Step 13 Part A: the acoustic preset and its checks\n",
           "Generated by `study_acoustic_preset.py`"
           + (" --quick" if args.quick else "") + ". Preset: "
           "`ocdm_doppler/presets_acoustic.preset_acoustic` — the WP preset "
           "with f_samp_syn = 20 kHz and f_Tx = 20 kHz (Socheleau's carrier), "
           "Δ = {0}, CFO 1 kHz as in the preset; band-limited OCDM "
           "(`OCDMBLWaveform`, K = 128, β = 6). SNR labels are "
           "transmit-referred (received = label − 4.89 dB).\n"]
    w = out.append
    places(w)
    check1(w)
    print("check 1", flush=True)
    check2(w, args.quick)
    print("check 2", flush=True)
    check3(w)
    out.append(f"Run time {time.time() - t0:.0f} s.\n")
    name = RES / ("quick/" if args.quick else "") / "acoustic_preset.md"
    name.parent.mkdir(exist_ok=True)
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
