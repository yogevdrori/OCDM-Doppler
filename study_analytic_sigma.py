"""
(1) Received signal power and the effective received SNR of every signal
path the loop and CSB runners use; (2) the analytic sigma_e/K_d
(ocdm_doppler/analytic_sigma.py, Yogev's derivation) against every measured
sigma_e/K_d in the repo -> results/analytic_sigma.md. No long runs: the
measured values are read from the result tables and raw files.

Usage: .venv\\Scripts\\python.exe study_analytic_sigma.py
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

from ocdm_doppler import (preset_noisy_22jan, OCDMWaveform, OCDMBLWaveform,
                          single_path, exponential_pdp, normalised_params)
from ocdm_doppler.analytic_sigma import (predict, predict_rx, closed_form,
                                         window_constants, rx_snr_db,
                                         line_amplitude, self_noise)
from ocdm_doppler.channel import received, rx_block
from ocdm_doppler.loop import LongSignal
from ocdm_doppler.loop_wf import _noise_amp
from ocdm_doppler.csb_socheleau import received_stream

RES = Path(__file__).parent / "results"
INF = float("inf")


# Yogev's reference code, verbatim (for the reproduction check)
def REF(Nc, N, snr_db_rx, A=0.1879, S_self=0.756, P=20):
    snr = np.inf if snr_db_rx is None else 10**(snr_db_rx/10)
    Sv = S_self + (0 if np.isinf(snr) else 1.6/snr + 1/snr**2)
    M = Nc - 2*N + 1; c = (N-1)/2; delta = 0.25/N; j = np.arange(N)  # noqa
    D = lambda x: np.sin(np.pi*x*N)/(N*np.sin(np.pi*x))               # noqa
    p = lambda Dl: np.exp(-2j*np.pi*Dl*(j-c))                          # noqa

    def h(Dl):
        cs = np.concatenate([[0], np.cumsum(p(Dl))]); k = np.arange(Nc)  # noqa
        lo1, hi1 = np.maximum(0, k-M+1), np.minimum(k, N-1)
        s1 = np.where(hi1 >= lo1, cs[np.clip(hi1+1, 0, N)]-cs[np.clip(lo1, 0, N)], 0)
        lo2, hi2 = np.maximum(0, k-N-M+1), np.minimum(N-1, k-N)
        s2 = np.where(hi2 >= lo2, cs[np.clip(hi2+1, 0, N)]-cs[np.clip(lo2, 0, N)], 0)
        return (s1+s2)/N
    Dd = D(delta)
    VarL = Dd**2*A**2*Sv/(2*Nc**2)*np.sum(np.abs(h(delta)-h(-delta))**2)

    def covQ(da, db):
        r = Sv/N**2*np.correlate(p(db), p(da), mode='full'); d = np.arange(-(N-1), N)  # noqa
        return np.sum(np.maximum(M-np.abs(d), 0)*np.abs(r)**2)/(2*Nc**2)
    VarQ = covQ(delta, delta) + covQ(-delta, -delta) - 2*covQ(delta, -delta)
    Cbar = M/Nc*A**2*Dd**2
    Kd_a = 2*(4-np.pi)*N/P
    return np.sqrt((VarL+VarQ)/(2*Cbar)**2)/Kd_a


def lab(s):
    return "∞" if s is None or np.isinf(s) else f"{s:g}"


def boot_rms(x, n=1000):
    x = np.asarray(x)
    idx = np.random.default_rng(1).integers(0, x.size, (n, x.size))
    return math.sqrt(np.mean(x ** 2)), float(np.std(np.sqrt(np.mean(
        x[idx] ** 2, axis=1))))


# ---------------------------------------------------------------------------
def section_power(w):
    p = preset_noisy_22jan(INF).with_(cbsfs_deltas=(0,), a_true=1.7e-3)
    a = 1.7e-3
    rho = abs(p.A_p0) ** 2 / 4
    n = 240000
    rows = []
    ls = LongSignal(p, 3)
    rows.append(("LongSignal.rx_nominal (Step 4 loop, `loop.run_loop`)",
                 ls.rx_nominal(n, noiseless=True)))
    ws = OCDMWaveform().signal(p, 3)
    rows.append(("channel.rx_block, single path → signal_tv."
                 "rx_nominal_profile → OCDMSignal.rx (Steps 5–10 runners, "
                 "CSB received_stream)", rx_block(ws, single_path(p), p, n, a)))
    rows.append(("channel.received, single path (multipath formula)",
                 received(ws, single_path(p), p,
                          np.arange(n) * p.T_samp_ns, a)))
    ch = exponential_pdp(8, 4)
    pn, G = normalised_params(ws, ch, p)
    rows.append((f"channel.received, exp PDP D_max 8 after normalised_params "
                 f"(G = {G:.3f})", received(ws, ch, pn,
                                            np.arange(n) * p.T_samp_ns, a)))
    wb = OCDMBLWaveform().signal(p, 3)
    rows.append(("band-limited model (signal_bl) via channel.rx_block / "
                 "received", rx_block(wb, single_path(p), p, n, a)))
    z = received_stream(p, OCDMWaveform(), single_path(p), a, 10, 24000,
                        seed=3)
    rows.append(("csb_socheleau.received_stream (CSB input)", z))
    amp = _noise_amp(p, (4.0,))[0]
    pn_ = 2 * amp ** 2
    w("## 1. Received signal power and the effective received SNR\n")
    w(f"22-Jan preset: σ_D² = {p.sigma_D2:g}, A_p0 = {p.A_p0}, |A_p0|²/4 = "
      f"{rho:.4f}. Noiseless, a = 1.7e-3, {n} samples. The noise every "
      f"runner adds (`loop_wf._noise_amp`, `loop.run_loop`): complex, "
      f"variance 2·amp² = σ_D²/10^(SNR/10) = {pn_:.4f} at the label 4 dB "
      f"(= P_n of `params.noise_power`). Active-part power = mean over all "
      f"samples × 20/16 (guard 4 of 20 samples; for the band-limited model "
      f"the guard is not silent, so its 'active' value is nominal).\n")
    w("| signal path | mean \\|y\\|², all samples | active part (×20/16) | "
      "/ σ_D² | received SNR at the label 4 dB (active part) | same, "
      "average over symbol + guard |\n|---|---|---|---|---|---|")
    for nm, y in rows:
        m = float(np.mean(np.abs(y) ** 2))
        act = m * 20 / 16
        w(f"| {nm} | {m:.4f} | {act:.4f} | {act / p.sigma_D2:.4f} | "
          f"{10 * np.log10(act / pn_):+.2f} dB | "
          f"{10 * np.log10(m / pn_):+.2f} dB |")
    w(f"\n**Confirmed:** no runner normalises the received power to σ_D². "
      f"Every path delivers |A_p0|²/4·σ_D² = {rho:.3f}·σ_D² on the active "
      f"part (multipath after `normalised_params`, which scales to the "
      f"single-path reference, not to σ_D²), while the noise power is "
      f"σ_D²/10^(SNR/10). **All SNR labels in the repo are "
      f"transmit-referred: the received SNR is {10 * np.log10(rho):.2f} dB "
      f"lower** on the active part ({10 * np.log10(rho * 0.8):.2f} dB "
      f"averaged over symbol + guard); WP = 4 dB is −0.89 dB received. "
      f"(`results/snr_definitions.md` lists the same offsets; the label "
      f"itself is σ_D²/P_n.) Step 11 (Socheleau's setup) is separate: "
      f"P_rx = 1 and Eb/N0 there.\n")


# ---------------------------------------------------------------------------
def section_ref(w):
    w("## 2. The module against the reference code\n")
    w(f"A = {line_amplitude():.4f} (reference 0.1879), S_self = "
      f"{self_noise():.4f} (0.756), signal×noise 2·N_is/P = 1.6.\n")
    w("| N_c | N_seg | received SNR [dB] | reference code | predict_rx | "
      "closed form | kL | g |\n|---|---|---|---|---|---|---|---|")
    for Nc, N, s in ((24000, 2048, None), (24000, 2048, -0.89),
                     (24000, 512, 5.0), (96000, 8192, -0.89),
                     (240000, 2048, -4.89)):
        r = float(REF(Nc, N, s))
        m = predict_rx(Nc, N, s)
        c = closed_form(Nc, N, s)
        kL, g = window_constants(Nc, N)
        w(f"| {Nc} | {N} | {lab(s)} | {r:.6e} | {m:.6e} | {c:.6e} | "
          f"{kL:.4f} | {g:.4f} |")
    w("\nThe module uses the exact A and S_self (0.18790…, 0.75587…); the "
      "reference code the rounded 0.1879 / 0.756: relative differences "
      "≤ 2.3e-4. The module computes the correlation by FFT (the direct np.correlate is O(N²)); the closed form needs the prefactor (P/(K·N))² (see the "
      "module docstring), then it equals the reference.\n")


# ---------------------------------------------------------------------------
def gather():
    """(source, model, detector, N_c, N_seg, SNR label, measured, se, note)."""
    rows = []
    # Step 4/8: cost_accuracy (DC removed)
    for r in csv.DictReader(open(RES / "cost_accuracy.csv", encoding="utf-8")):
        if int(r["M"]) != 1:
            continue
        rows.append(("Step 8 cost_accuracy", "wide", "DC removed",
                     int(r["N_c"]), int(r["N_seg"]), float(r["snr_db"]),
                     float(r["s_ek"]), None, ""))
    # Step 4 characteristic, Delta = {0}, current detector
    t = (RES / "characteristic.md").read_text(encoding="utf-8")
    sec = t.split("## Lag set Δ = {0}  ")[1].split("## ")[0]
    for m in re.finditer(r"^\| (∞|[-\d.]+)(?: \(WP\))? \| [\d.]+ \|.*?\*\*"
                         r"([\d.e+-]+)\*\*", sec, re.M):
        s = INF if m.group(1) == "∞" else float(m.group(1))
        rows.append(("Step 4 characteristic", "wide", "current (DC kept)",
                     24000, 2048, s, float(m.group(2)), None,
                     "64 blocks per a; K_d at that SNR"))
    # Step 7 dc_removal section 1 (DC removed column)
    t = (RES / "dc_removal.md").read_text(encoding="utf-8")
    for m in re.finditer(r"^\| \+5\.1542e-04 \| (\d+) \| (∞|[-\d]+)"
                         r"(?: \(WP\))? \|.*\| ([\d.e+-]+) / ([\d.e+-]+) \|$",
                         t, re.M):
        s = INF if m.group(2) == "∞" else float(m.group(2))
        rows.append(("Step 7 dc_removal", "wide", "DC removed", 24000,
                     int(m.group(1)), s, float(m.group(4)), None,
                     "1500 blocks"))
    # Step 7 otfs_B, OCDM rows
    t = (RES / "otfs_B.md").read_text(encoding="utf-8")
    for m in re.finditer(r"^\| OCDM \| (∞|[-\d]+)(?: \(WP\))? \|.*\| "
                         r"([\d.e+-]+) \|$", t, re.M):
        s = INF if m.group(1) == "∞" else float(m.group(1))
        rows.append(("Step 7 otfs_B", "wide", "current (DC kept)", 24000,
                     2048, s, float(m.group(2)), None,
                     "11 a × 32 blocks, K_d at that SNR"))
    # Step 7 otfs_D (OCDM DC removed, fixed gains)
    t = (RES / "otfs_D.md").read_text(encoding="utf-8")
    sec = t.split("## OCDM, DC removed detector")[1].split("## ")[0]
    for m in re.finditer(r"^\| (\d+) \| fixed \|.*?\| (∞|4) (?:\(WP\) )?\| "
                         r"[\d.]+ \| [\d.]+ \| ([\d.e+-]+) \|", sec, re.M):
        s = INF if m.group(2) == "∞" else 4.0
        dm = int(m.group(1))
        rows.append(("Step 7 otfs_D", "wide", "DC removed", 24000, 2048, s,
                     float(m.group(3)), None,
                     "single path" if dm == 0 else
                     f"**multipath D_max {dm}** (formula is single-path)"))
    # Step 9 T raw: block-0 e/K_d0 from a_true
    for M in (1, 4, 10):
        fs = sorted((RES / "csb_raw").glob(f"T_M{M}_u_*.npz"))
        if not fs:
            continue
        ds = [np.load(f) for f in fs]
        one = np.concatenate([d["one"] for d in ds])
        NS, SN = list(ds[0]["nsegs"]), list(ds[0]["snrs"])
        for j, ns in enumerate(NS):
            for s_i, s in enumerate(SN):
                v, se = boot_rms(one[:, s_i, j])
                rows.append(("Step 9 T (block 0)", "wide", "DC removed",
                             M * 24000, ns, float(s), v, se,
                             f"{one.shape[0]} trials"))
    # Step 10 T raw (wide and band-limited)
    for M, cols in ((1, ((3, 2048), (5, 8192))), (10, ((3, 32768),))):
        fs = sorted((RES / "bl_raw").glob(f"T_M{M}_*.npz"))
        if not fs:
            continue
        ds = [np.load(f) for f in fs]
        SN = list(ds[0]["snrs"])
        for mdl in ("wide", "bl"):
            x = np.concatenate([d[mdl] for d in ds])
            for c, ns in cols:
                for s_i, s in enumerate(SN):
                    v, se = boot_rms(x[:, s_i, c])
                    rows.append(("Step 10 B2/B3 (block 0)",
                                 "band-limited" if mdl == "bl" else "wide",
                                 "DC removed", M * 24000, ns, float(s), v,
                                 se, f"{x.shape[0]} trials"))
    # Step 10 MP (multipath)
    fs = sorted((RES / "bl_raw").glob("MP_*.npz"))
    if fs:
        ds = [np.load(f) for f in fs]
        for mdl in ("wide", "bl"):
            e = np.concatenate([d[mdl] for d in ds], axis=1)
            for s_i, s in enumerate((4.0, INF)):
                x = e[s_i]
                K = float(np.mean((x[:, 0] - x[:, 2]) / 4e-4))
                ev = (x[:, 1] - x[:, 1].mean()) / K
                v, se = boot_rms(ev)
                rows.append(("Step 10 B5", "band-limited" if mdl == "bl"
                             else "wide", "DC removed", 24000, 2048, s, v,
                             se, "**multipath D_max 8** (formula is "
                                 "single-path); K_d secant"))
    return rows


def section_compare(w, rows):
    cache = {}

    def pred(Nc, N, s):
        k = (Nc, N, s)
        if k not in cache:
            cache[k] = predict(Nc, N, None if np.isinf(s) else s)
        return cache[k]
    w("## 3. Measured vs analytic σ_e/K_d\n")
    w("Predicted: `analytic_sigma.predict` at the repo's SNR label "
      "(received SNR = label − 4.89 dB), K_d analytic (K·N_seg/P). "
      "Measured: as reported by each source (std of e / K_d at that SNR, or "
      "the rms of the one-step error e/K_d0 from a_true for Steps 9–10; SE "
      "by bootstrap where the raw data exist). The formula is for the "
      "DC-removed detector, single path; rows with the current detector or "
      "multipath are marked. Below about 0 dB the detector leaves its "
      "linear range (K_d drops), which the formula does not model.\n")
    w("| source | model | detector | N_c | N_seg | SNR label | received SNR "
      "| measured ± SE | predicted | measured / predicted | note |\n"
      "|---|---|---|---|---|---|---|---|---|---|---|")
    out = []
    for src, mdl, det, Nc, N, s, v, se, note in rows:
        pr = pred(Nc, N, s)
        rs = rx_snr_db(None if np.isinf(s) else s)
        r = v / pr
        out.append((src, mdl, det, Nc, N, s, r, se / pr if se else None,
                    note))
        w(f"| {src} | {mdl} | {det} | {Nc} | {N} | {lab(s)} | "
          f"{lab(rs)} | {v:.3e}" + (f" ± {se:.1e}" if se else "")
          + f" | {pr:.3e} | **{r:.3f}** | {note} |")
    w("")
    # summary
    w("### Summary of the ratio measured / predicted\n")
    w("Single path, DC-removed detector only (the formula's case); "
      "median and range over the rows.\n")
    w("| group | rows | median | min | max |\n|---|---|---|---|---|")

    def grp(nm, sel):
        r = np.array([x[6] for x in out if sel(x)])
        if r.size:
            w(f"| {nm} | {r.size} | {np.median(r):.3f} | {r.min():.3f} | "
              f"{r.max():.3f} |")
    sp = lambda x: "multipath" not in x[8] and x[2] == "DC removed"  # noqa
    grp("noiseless", lambda x: sp(x) and np.isinf(x[5]))
    grp("SNR label ≥ 8 dB (finite)", lambda x: sp(x) and 8 <= x[5] < INF)
    grp("SNR label 2–6 dB (incl. WP)", lambda x: sp(x) and 2 <= x[5] <= 6)
    grp("SNR label −4 … 0 dB", lambda x: sp(x) and x[5] <= 0)
    grp("N_seg ≤ 2048, SNR ≥ 2 dB or ∞",
        lambda x: sp(x) and x[4] <= 2048 and x[5] >= 2)
    grp("N_seg ≥ 8192, SNR ≥ 2 dB or ∞",
        lambda x: sp(x) and x[4] >= 8192 and x[5] >= 2)
    grp("band-limited model, all", lambda x: sp(x) and x[1] == "band-limited")
    grp("current detector (DC kept), SNR ≥ 2 dB or ∞",
        lambda x: "current" in x[2] and x[5] >= 2)
    grp("multipath (Step 7 D_max 2–8, Step 10 D_max 8)",
        lambda x: "multipath" in x[8])
    w("")


def main():
    out = ["# Analytic σ_e/K_d and the received SNR\n",
           "Generated by `study_analytic_sigma.py` (no new simulation of the "
           "detector; the measured values come from the result tables and "
           "raw files of Steps 4, 7, 8, 9 and 10). Module: "
           "`ocdm_doppler/analytic_sigma.py`.\n"]
    w = out.append
    section_power(w)
    print("power done", flush=True)
    section_ref(w)
    print("reference done", flush=True)
    section_compare(w, gather())
    (RES / "analytic_sigma.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote results/analytic_sigma.md")


if __name__ == "__main__":
    main()
