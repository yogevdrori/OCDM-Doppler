"""
Step 10, Part A: checks of the band-limited OCDM model
(ocdm_doppler/signal_bl.py) -> results/bl_partA.md.

  0. kernel defaults: 99 / 99.9 % bands, power beyond +-fs/2, relative
     interpolation error against a long reference kernel (K = 1024), time
     per 24000 samples; effect of default vs reference kernel on noiseless
     estimates (one-block e/K_d0 at N_c 24000 / N_seg 2048, CSB-1D at M = 1)
     against the Step 9 noiseless floors
  1. same samples at a = 0: x_bl(nT) = the wide model's x(nT) (same seed);
     the DFnT matrix is unitary
  2. spectrum: 99 % and 99.9 % bands of x_bl (16x grid, 2000 symbols), next
     to the wide model; raised-cosine (roll-off 0.2) "practical D/A" variant
  3. power: mean sample power (active samples = sigma_D^2), continuous-time
     mean power, power in the guard between samples; mean_power() and
     autocorr() against time averages over 2000 symbols
  4. interface: channel.received (single path, exponential PDP, constant a
     and a ramp), rx_block, normalised_params, a one-block loop update
     (run_loop_det) and a CSB estimate end to end; time per block
  5. OTFS (symbol and frame guard): 99 % and 99.9 % bands

Usage: .venv\\Scripts\\python.exe verify_bl.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np

from ocdm_doppler import (preset_noisy_22jan, OCDMWaveform, OTFSWaveform,
                          single_path, exponential_pdp, FirstOrderFilter,
                          run_loop_det, cost_function_dc, normalised_params)
from ocdm_doppler import discriminator as disc
from ocdm_doppler.channel import received, rx_block
from ocdm_doppler.doppler_profile import ConstantDoppler, RampDoppler
from ocdm_doppler.wf_params import detector_params
from ocdm_doppler.gearshift import kd0_analytic
from ocdm_doppler.csb_socheleau import CSBConfig, csb_estimate
from ocdm_doppler.signal_bl import OCDMBLWaveform

RES = Path(__file__).parent / "results"
P = 20
FLOOR_LOOP = 1.67e-5          # Step 9: sigma_e/K_d noiseless, 24000 / 2048
FLOOR_CSB = 1.11e-5           # Step 9: CSB-1D noiseless RMSE, M = 1


def base(a=0.0):
    return preset_noisy_22jan(float("inf")).with_(cbsfs_deltas=(0,),
                                                  a_true=a)


def bands(x, OS):
    X = np.abs(np.fft.fftshift(np.fft.fft(x))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(x.size, 1.0 / OS))
    c = np.cumsum(X) / X.sum()
    out = {}
    for q in (0.99, 0.999):
        out[q] = (f[np.searchsorted(c, (1 - q) / 2)],
                  f[np.searchsorted(c, 1 - (1 - q) / 2)])
    return out, float(X[np.abs(f) > 0.5].sum() / X.sum())


def fine_grid(nsym, OS, T, skip=50):
    return (skip * P + (np.arange(P * nsym * OS) + 0.5) / OS) * T


def e_one(y, a_hat, dp, ns):
    d = 0.25 / ns
    ap = disc.predicted_alpha(a_hat, dp, 1)
    c = cost_function_dc(y, np.array([ap + d, ap - d]), dp, N_seg=ns)
    return float(disc.error_from_costs(c[0], c[1]))


def check0(out, quick, default):
    p = base()
    T = p.T_samp_syn
    rng = np.random.default_rng(0)
    u = (100 * P + rng.uniform(0, 4000, 1000 if quick else 4000)) * T
    REF = (1024, 8.0)
    xr = OCDMBLWaveform(K=REF[0], beta=REF[1]).signal(p, 1000).tx(u)
    nsym, OS = (300 if quick else 1000), 16
    tg = fine_grid(nsym, OS, T)
    cands = ((64, 6.0), (96, 6.0), (128, 6.0), (128, 8.0), (192, 6.0),
             (256, 6.0))
    # noiseless estimates (single path, a = 1.7e-3): one-block e/K_d0
    # (N_c 24000, N_seg 2048, from a_true) and CSB-1D (T_obs 6 ms)
    a = 1.7e-3
    pa = base(a)
    K0 = kd0_analytic(2048, P)
    seeds = range(1, 3 if quick else 6)
    t_rx = np.arange(24000) * pa.T_samp_ns

    def est(K, b):
        r = []
        for seed in seeds:
            ws = OCDMBLWaveform(K=K, beta=b).signal(pa, seed)
            dp = detector_params(pa, ws.P_samp)
            y = received(ws, single_path(pa), pa, t_rx, a)
            r1 = csb_estimate(np.abs(y) ** 2, CSBConfig(variant="1d"))
            r.append((e_one(y, a, dp, 2048) / K0, r1.a_hat - a))
        return np.array(r)
    e_ref = est(*REF)
    out.append("## Check 0: kernel defaults\n")
    out.append(f"Kaiser-windowed sinc, half-length K (taps −K..K, kernel 0 "
               f"for |x| ≥ K), window β. Bands from {nsym} symbols on a 16× "
               f"grid. \"Difference to reference\": rms |x_K − x_ref| / rms "
               f"|x_ref| at {u.size} random off-grid instants, reference "
               f"K = {REF[0]}, β = {REF[1]:g} (both are band-limited D/A "
               f"filters; the difference is mostly the shape of the "
               f"transition band at ±fs/2). Estimates: noiseless, single "
               f"path, a = 1.7e-3, {len(seeds)} seeds; max |estimate(K) − "
               f"estimate(reference)| for the one-block e/K_d0 (N_c 24000, "
               f"N_seg 2048, from a_true) and CSB-1D (6 ms), divided by the "
               f"Step 9 noiseless floors ({FLOOR_LOOP:.2e} / "
               f"{FLOOR_CSB:.2e}). Time: one call for 24000 off-grid "
               f"instants (this machine, other programs running).\n")
    out.append("| K | β | 99 % band [fs] | 99.9 % band [fs] | power beyond "
               "±fs/2 | difference to reference | Δ one-block / floor | "
               "Δ CSB-1D / floor | time / 24000 [s] |\n"
               "|---|---|---|---|---|---|---|---|---|")
    for K, b in cands:
        s = OCDMBLWaveform(K=K, beta=b).signal(p, 1000)
        er = float(np.sqrt(np.mean(np.abs(s.tx(u) - xr) ** 2)
                           / np.mean(np.abs(xr) ** 2)))
        bd, oob = bands(s.tx(tg), OS)
        t0 = time.perf_counter()
        s.tx((np.arange(24000) + 0.37) * T)
        tt = time.perf_counter() - t0
        d = np.max(np.abs(est(K, b) - e_ref), axis=0)
        mark = " **(default)**" if (K, b) == default else ""
        out.append(f"| {K}{mark} | {b:g} | [{bd[0.99][0]:+.4f}, "
                   f"{bd[0.99][1]:+.4f}] | [{bd[0.999][0]:+.4f}, "
                   f"{bd[0.999][1]:+.4f}] | {oob:.2e} | {er:.1e} | "
                   f"{d[0] / FLOOR_LOOP:.3f} | {d[1] / FLOOR_CSB:.3f} | "
                   f"{tt:.2f} |")
        print(f"  check 0: K = {K}, beta = {b}", flush=True)
    out.append("")


def check1(out, quick, wf):
    p = base()
    T = p.T_samp_syn
    n = np.arange(2000 if quick else 20000)
    rows = []
    for seed in (1000, 7, 123):
        xw = OCDMWaveform().signal(p, seed).tx(n * T)
        s = wf.signal(p, seed)
        xb = s.tx(n * T)
        sm = s.samples(0, n.size)
        guard0 = (n % P) == p.N_is              # first guard sample
        bad = np.abs(xw - xb) > 1e-9
        rows.append((seed, float(np.max(np.abs(xb - sm))),
                     float(np.max(np.abs((xw - xb)[~guard0]))),
                     int(np.sum(bad & guard0)), int(np.sum(bad & ~guard0)),
                     int(np.sum(guard0))))
    Phi = wf.signal(p, 1).Phi
    un = float(np.max(np.abs(Phi.conj().T @ Phi - np.eye(p.N_is))))
    out.append("## Check 1: same samples at a = 0\n")
    out.append(f"{n.size} samples per seed. x_bl(nT) against the DFnT "
               "samples s[n] (the model's own definition) and against the "
               "wide model's x(nT) (same seed).\n")
    out.append("| seed | max \\|x_bl(nT) − s[n]\\| | max \\|x_bl − x_wide\\| "
               "(all but first-guard samples) | first-guard samples where "
               "x_wide ≠ 0 | other mismatches | first-guard samples |\n"
               "|---|---|---|---|---|---|")
    for r in rows:
        out.append(f"| {r[0]} | {r[1]:.1e} | {r[2]:.1e} | {r[3]} | {r[4]} | "
                   f"{r[5]} |")
    out.append(f"\nDFnT matrix: max \\|Φ^H Φ − I\\| = {un:.1e}.\n")
    out.append("**Finding (wide model, not changed):** at the first guard "
               "sample of some symbols (r = N_is·T exactly) the wide model's "
               "`_decompose` rounds r to just below T_is and counts the "
               "instant as active, so x_wide(nT) is the chirp's edge value "
               "instead of 0. This happens only at exact sample instants "
               "(a = 0 with integer delays); with Doppler the instants are "
               "off-grid. The band-limited model uses the exact discrete "
               "definition (guard samples 0).\n")
    ok = all(r[1] < 1e-12 and r[2] < 1e-12 and r[4] == 0 for r in rows)
    return ok


def check2(out, quick, wf):
    p = base()
    T = p.T_samp_syn
    nsym, OS = (400 if quick else 2000), 16
    tg = fine_grid(nsym, OS, T)
    out.append("## Check 2: spectrum\n")
    out.append(f"{nsym} symbols, 16× grid, seed 1000 (as in Step 9).\n")
    out.append("| signal | 99 % band [fs] | 99.9 % band [fs] | power beyond "
               "±fs/2 |\n|---|---|---|---|")
    for nm, w in (("wide model (Step 9)", OCDMWaveform()),
                  (f"band-limited, {wf.name}", wf),
                  ("band-limited, raised cosine roll-off 0.2 (practical "
                   "D/A)", OCDMBLWaveform(K=wf.K, beta=wf.beta, kernel="rc",
                                          rolloff=0.2))):
        bd, oob = bands(w.signal(p, 1000).tx(tg), OS)
        out.append(f"| {nm} | [{bd[0.99][0]:+.3f}, {bd[0.99][1]:+.3f}] | "
                   f"[{bd[0.999][0]:+.4f}, {bd[0.999][1]:+.4f}] | "
                   f"{oob:.2e} |")
    out.append("")


def check3(out, quick, wf):
    p = base()
    T = p.T_samp_syn
    nsym, OS = (400 if quick else 2000), 16
    s = wf.signal(p, 1000)
    tg = fine_grid(nsym, OS, T)
    x = s.tx(tg)
    sm = s.samples(50 * P, (50 + nsym) * P)
    act = (np.arange(sm.size) % P) < p.N_is
    ph = ((tg / T) % P)
    guard = ph >= p.N_is + 0.5
    # cyclic averages over the symbols vs mean_power / autocorr
    xr = x.reshape(nsym, P * OS)
    emp = np.mean(np.abs(xr) ** 2, axis=0)
    mp = s.mean_power(tg[:P * OS])
    lag = (0.5, 1.0, 3.0)
    ac = []
    for L in lag:
        shift = int(round(L * OS))
        e = np.mean((x[shift:] * np.conj(x[:-shift]))
                    .reshape(-1)[:(nsym - 1) * P * OS]
                    .reshape(nsym - 1, P * OS), axis=0)
        th = s.autocorr(tg[shift:shift + P * OS], tg[:P * OS])
        sd = np.sqrt(mp * s.mean_power(tg[shift:shift + P * OS])
                     / (nsym - 1))
        zz = np.abs(e - th) / sd
        ac.append((L, float(np.sqrt(np.mean(zz ** 2))), float(zz.max())))
    out.append("## Check 3: power\n")
    out.append(f"{nsym} symbols, seed 1000, σ_D² = {p.sigma_D2:g}.\n")
    out.append("| quantity | value |\n|---|---|")
    out.append(f"| mean \\|s[n]\\|², active samples | "
               f"{np.mean(np.abs(sm[act]) ** 2):.4f} (σ_D² = "
               f"{p.sigma_D2:g}) |")
    out.append(f"| mean \\|s[n]\\|², all samples | "
               f"{np.mean(np.abs(sm) ** 2):.4f} (σ_D²·16/20 = "
               f"{p.sigma_D2 * 0.8:.4f}) |")
    out.append(f"| mean \\|x_bl(t)\\|², continuous time | "
               f"{np.mean(np.abs(x) ** 2):.4f} |")
    out.append(f"| mean \\|x_bl(t)\\|² inside the guard (≥ 0.5 T from the "
               f"last active sample) | {np.mean(np.abs(x[guard]) ** 2):.4f} "
               f"(wide model: 0) |")
    z = (emp - mp) / (mp / np.sqrt(nsym))
    out.append(f"| cyclic mean of \\|x_bl\\|² vs mean_power() over one "
               f"period ({P * OS} points): rms z / max \\|z\\| (z = "
               f"difference / (mean_power/√{nsym}), Gaussian approx.) | "
               f"{np.sqrt(np.mean(z ** 2)):.2f} / {np.max(np.abs(z)):.2f} |")
    for L, zr, zm in ac:
        out.append(f"| cyclic mean of x(t+{L:g}T)x*(t) vs autocorr(): rms z "
                   f"/ max \\|z\\| | {zr:.2f} / {zm:.2f} |")
    out.append("\nThe repo's SNR is σ_D²/P_n with P_n the noise power per "
               "fs-sample; the sample power on the active part is σ_D² as "
               "before, so no change of definition is needed. The guard "
               "between the sample instants is no longer zero (kernel "
               "tails); at the sample instants it is exactly zero.\n")


def check4(out, quick, wf):
    out.append("## Check 4: interface\n")
    out.append("| test | result |\n|---|---|")
    a = 1.7e-3
    p = base(a)
    T = p.T_samp_syn
    ws = wf.signal(p, 5)
    t = np.arange(24000) * p.T_samp_ns
    for nm, ch in (("single path", single_path(p)),
                   ("exponential PDP, D_max 8", exponential_pdp(8, 4))):
        for pn, prof in (("constant a", ConstantDoppler(a)),
                         ("ramp", RampDoppler(a, 2e-4))):
            y = received(ws, ch, p, t, prof)
            y2 = rx_block(ws, ch, p, 24000, prof)
            out.append(f"| received, {nm}, {pn} | {y.size} samples, mean "
                       f"\\|y\\|² {np.mean(np.abs(y) ** 2):.4f}; rx_block "
                       f"identical: {bool(np.array_equal(y, y2))} |")
    ch = exponential_pdp(8, 4)
    pn, G = normalised_params(ws, ch, p)
    out.append(f"| normalised_params (autocorr), exp PDP D_max 8 | G = "
               f"{G:.4f} |")
    # loop: two blocks from a_true, noiseless and WP
    K0 = kd0_analytic(2048, P)
    t0 = time.perf_counter()
    r = run_loop_det(p, wf, single_path(p), a,
                     [FirstOrderFilter(1 / K0, a)], 2, snrs=(float("inf"), 4.0),
                     N_c=24000, N_seg=2048, dets=cost_function_dc, seed=5)
    tl = (time.perf_counter() - t0) / 2
    out.append(f"| run_loop_det, 2 blocks from a_true, g = 1 | â − a after "
               f"block 2: {r.a_hat[0, 0, -1] - a:+.2e} (noiseless), "
               f"{r.a_hat[0, 1, -1] - a:+.2e} (WP); {tl:.2f} s per block |")
    from ocdm_doppler.csb_socheleau import received_stream
    for M in (1, 10):
        t0 = time.perf_counter()
        z = np.abs(received_stream(p, wf, single_path(p), a, M, 24000,
                                   seed=5)) ** 2
        tg = time.perf_counter() - t0
        r1 = csb_estimate(z, CSBConfig(variant="1d"))
        r2 = csb_estimate(z, CSBConfig(variant="2d"))
        out.append(f"| CSB on received_stream, M = {M}, noiseless | CSB-1D "
                   f"error {r1.a_hat - a:+.2e}, CSB-2D (centre) "
                   f"{r2.a_hat + r2.mu2 * M * 24000 / 4e6 - a:+.2e}; stream "
                   f"{tg:.2f} s |")
    out.append("")


def check5(out, quick):
    p = base()
    T = p.T_samp_syn
    out.append("## Check 5: OTFS bandwidth\n")
    out.append("OTFS (M = N = 16, N_gi = 4, rectangular pulse, centred "
               "subcarriers), 16× grid.\n")
    out.append("| signal | 99 % band [fs] | 99.9 % band [fs] | power beyond "
               "±fs/2 |\n|---|---|---|---|")
    for g in ("symbol", "frame"):
        wf = OTFSWaveform(guard=g)
        n = (8 if quick else 40) * wf.frame_len
        tg = (5 * wf.frame_len + (np.arange(n * 16) + 0.5) / 16) * T
        bd, oob = bands(wf.signal(p, 1000).tx(tg), 16)
        out.append(f"| OTFS-{g} | [{bd[0.99][0]:+.3f}, {bd[0.99][1]:+.3f}] | "
                   f"[{bd[0.999][0]:+.3f}, {bd[0.999][1]:+.3f}] | "
                   f"{oob:.2e} |")
    out.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--K", type=int, default=128)
    ap.add_argument("--beta", type=float, default=6.0)
    args = ap.parse_args()
    t0 = time.time()
    wf = OCDMBLWaveform(K=args.K, beta=args.beta)
    out = ["# Step 10 Part A: band-limited OCDM model, checks\n",
           f"Generated by `verify_bl.py`" + (" --quick" if args.quick else "")
           + f". Model: `ocdm_doppler/signal_bl.py`, default kernel "
           f"{wf.name}.\n"]
    check0(out, args.quick, (args.K, args.beta)); print("0", flush=True)
    ok1 = check1(out, args.quick, wf); print("1", ok1, flush=True)
    check2(out, args.quick, wf); print("2", flush=True)
    check3(out, args.quick, wf); print("3", flush=True)
    check4(out, args.quick, wf); print("4", flush=True)
    check5(out, args.quick); print("5", flush=True)
    out.append(f"Run time {time.time() - t0:.0f} s.\n")
    name = RES / ("quick/" if args.quick else "") / "bl_partA.md"
    name.parent.mkdir(exist_ok=True)
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


if __name__ == "__main__":
    main()
