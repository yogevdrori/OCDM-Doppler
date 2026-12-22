"""
Step 14 Part B motion report -> results/pipeline_motion.md from
results/pipe_motion_raw/ (study_pipeline_motion.py) and, for CSB-2D on
S1-long / S3, results/auv_raw/ (Part A, identical data). "Why" texts in
WHY; sanity notes in NOTES (written by the night run if it had to stop).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ocdm_doppler import loop_filters as lf
from auv_profiles import VDOTS, C
from study_acoustic_motion import FS, P
from study_acoustic_preset import nseg_for
from study_auv_motion import configs
from study_pipeline_motion import KS, WAVE_IDX, profile_of
from acoustic_profiles import WAVES
from report_acoustic_motion import boot_rms, rm_csb2d
from ocdm_doppler.loop_pipeline import rm_per_sample

RES = Path(__file__).parent / "results"
SNL = {0: "noiseless", 1: "WP"}
REFNOTE = """## Note: referring the estimates in time (found in this run)

The runner recorded the second-order estimates with a wrong time
reference, and the report corrects it from the saved values. In steady
state the error of a window is zero when the window-average of the NCO
frequency equals a at the window centre; the newest NCO value â (the one
just applied, `filt` ≈ â) therefore refers to the newest sub-block, (K −
1)/2 updates **after** the window centre. As recorded, the second-order
"window-centre" estimate led the truth by (K − 1)/(2K)·β on a ramp (0.4 β
for K = 5, 0.475 β for K = 20: measured 1.42e-4 / 1.68e-4 on S1-long,
0.5 m/s², N_c = 20000, against 1.33e-4 / 1.58e-4 from the formula), and
the recorded current-sample estimate a_f + b̂·K/2 (as in the
`loop_pipeline` docstring) double-counted the slope. The report uses, for
the second order, **centre = a_f − b̂·(K − 1)/2** and **current = a_f +
b̂/2** (b̂ per update), both unchanged at K = 1 (so the K = 1 check is
unaffected). The first order has no b̂: its a_f is reported as is, with
the loop's own lag (as for the block loop, −(1 − g)β/g at K = 1); for the
mapped g = 1 design that lag is exactly zero for every K (g = 2/(K + 1)
makes β_u(1 + (K − 1)/2 − 1/g) vanish), and on the S1-long ramps its
measured steady error is indeed noise-limited. `ocdm_doppler/
loop_pipeline.py` was not changed; its docstring formula for a_cur
should be corrected (to ask).
"""

WHY = {
    "S1": """### S1-long: observations

**1. In steady state on a ramp both pipelined loops beat the block
loops.** First order, K = 5: 2.4–3.2e-5 against 3.6–4.2e-5 (N_c 20000)
and 4.3–6.7e-5 against 7.6–10.3e-5 (N_c 10000), WP; second order, K = 5
or 20: 1.3–1.7e-5 against 2.1–2.3e-5 (20000) and 3.0–4.4e-5 against
3.6–5.2e-5 (10000). *Why:* on a ramp the loops are noise-limited in
steady state, and the noise is what the overlapping windows reduce
(Stage 1: the linear and data-pattern parts of the error telescope).
The gain is smaller than the 4× at constant Doppler because these
designs are wide (first order p = 0–0.5, B_L ≥ 0.33 per block, where the
window's delay costs; Stage 1 g = 1: only 1.3–1.5×) or, for the second
order, the remaining noise × noise term and the residual overshoot tail
of the hand-over transient set the level. K = 20 is no better than
K = 5 (within ~3 %, or worse: the delay grows, and the telescoping is
already complete at K = 5).

**2. Over the whole run after lock nothing changes for the second
order** (1.0–2.3e-4 for block and pipeline alike). *Why:* that error is the
hand-over transient (the lag of ~2β removed over n95 = 50–101 blocks,
Part A observation 3), which the pipeline inherits with the same
bandwidth in Hz.

**3. The current-sample estimate** of the second order (a_f + b̂/2) is
1.1–1.3e-4 (N_c 20000) / 1.8–2.4e-4 (10000) over the whole run, dominated by the same
transient; the first order has no slope and its current-sample estimate
trails a(t) by β/2 (1.7e-4 at 0.5 m/s², 1 s blocks). *Why:* the
current sample is half a window after the centre, where a(t) has moved by
β/2; only an estimate of the slope can bridge that. No loss of lock.
""",
    "S3": """### S3: observations

**4. In the AUV manoeuvre the pipelined second order is the best method
we have, at 1/5 of CSB-2D's cost.** N_c = 20000, K = 5: 2.0e-5 / 2.3e-5 /
3.1e-5 (|vdot| = 0.1 / 0.25 / 0.5 m/s²) against the best block loop
3.4 / 3.6 / 3.9e-5 and CSB-2D 3.4 / 3.5 / 3.3e-5 (46 vs 240 RM/sample);
N_c = 10000: 3.5–4.3e-5 against 6.5–8.3e-5 for the best block loop and
9.4–9.7e-5 for CSB-2D at 0.5 s windows, and 1.0–1.3× CSB-2D at 1 s
windows (3.4–3.5e-5). The
first-order pipeline gains as much (2.2–2.9e-5 at 20000, 3.7–5.2e-5 at
10000). *Why:* the S3 designs are fast (p and p1 = 0–0.6), the
constant-speed phases are noise-limited, and there the overlapping
windows remove most of the detector noise (observation 1); the
acceleration phases (2–30 s) are long compared with the window, so the
delay costs little. During strong accelerations (0.5 m/s²) the
second-order pipeline is no better than the block loops (6.2–6.5e-5 vs
3.8–11e-5 accel-phase): the corners at the start and end of the phase
excite its transient, now with the window's delay on top.

**5. The Part A trade-off holds with the pipeline too.** *Why:* the fast second
order gains in S3 only because it is fast (n95 of a few blocks); the
narrow S1-long designs would not have time to settle in a 2–30 s
manoeuvre, pipelined or not.
""",
    "W": """### Waves: observations

**6. On the waves the pipeline does not help at 1 s blocks and helps only
partly at 0.5 s; CSB-2D at 1 s windows is the best.** N_c = 20000: block
loop (g = 1) 5.1e-5 / 4.2e-5 (T_w = 4 / 8 s), pipelined first order
2.0e-4 / 5.3e-5 (K = 5), second order 3.9e-4 / 1.3e-4, CSB-2D 4.2e-5 /
3.4e-5. N_c = 10000, T_w = 8 s: pipelined first order 7.3e-5 against
1.05e-4 for the block loop (second order 1.25e-4 vs 1.49e-4); T_w = 4 s:
equal or worse. *Why:* a wave with T_w = 4 s at 1 s blocks has only four
blocks per period and a peak acceleration of 1.6 m/s²: the error is set
by the curvature of a(t), not by noise. The block design there is g = 1,
a memoryless per-block estimate whose only error from the curvature is
the averaging over its own window. Spreading the same bandwidth over K
updates gives the loop a response time and adds the window's delay
(~K/2 updates), so it lags a(t) on a curved trajectory, by an amount
that grows with the curvature: 4× worse at T_w = 4 s, 1.3× at 8 s. At
0.5 s blocks with T_w = 8 s the curvature per block is 16× smaller and
noise matters again, so the pipeline gains. The same mapping that helps
on ramps and constant Doppler (where the lag of the mapped g = 1 design
is zero) cannot follow curvature, and the second order, whose design here
(p1 = 0–0.2) is far from critically averaging, overshoots on every
half-period. A pipeline design for waves would need its own bandwidth
choice (not done).
""",
    "summary": """## Summary

- Sanity: K = 1 reproduces the block loop on all 320 tasks (≤ 2.5e-15);
  S1-long and S3 data identical to Part A.
- Pipelining (K = 5, same noise bandwidth in Hz) reduces the error where
  the loop is noise-limited: S3 (1.3–2.1× against the best block loop)
  and the S1-long steady state (1.2–1.5×),
  and the second-order pipeline at N_c = 20000 beats CSB-2D in S3
  (2.0–3.1e-5 vs 3.3–3.5e-5) at 46 vs 240 RM/sample. K = 20 adds nothing
  over K = 5.
- It does not help where the error is dynamic: the hand-over transient
  of narrow second-order loops, strong accelerations, and waves with few
  blocks per period (T_w = 4 s at 1 s blocks: 4× worse).
- The second-order estimates must be referred in time with b̂ (note
  above); without it they carry a (K − 1)/(2K)·β bias.
""",
}
NOTES = ""
IDX = {}


def load(raw, scen, nc, k):
    fs = sorted(raw.glob(f"{scen}_N{nc}_v{k}_*.npz"),
                key=lambda f: int(f.stem.split("_")[-1]))
    out = []
    for f in fs:
        z = np.load(f)
        IDX[id(z)] = int(f.stem.split("_")[-1])
        out.append(z)
    return out


def lol(err, thr):
    x = (np.abs(err) > thr).astype(int)
    return int(np.sum(np.diff(np.concatenate([[0], x])) == 1))


def main(q=False, ref_new=True):
    raw = RES / ("quick" if q else "") / "pipe_motion_raw"
    araw = RES / ("quick" if q else "") / "auv_raw"
    out = []
    w = out.append
    w("# Step 14 Part B: the pipelined loop under motion\n")
    w("Generated by `study_pipeline_motion.py` / `report_pipeline_motion.py`"
      + (" (--quick)" if q else "") + ". Method and checks: "
      "`results/pipeline_checks.md`; block loops: "
      "`results/auv_secondorder.md`.\n")
    if NOTES:
        w(NOTES)
    w(REFNOTE)
    w("## Setup\n")
    w("20 kHz acoustic preset, band-limited OCDM, single path, from â0 = 0; "
      "noiseless and the WP (4 dB label = −0.89 dB received). Scenarios: "
      "S1-long (theory check; Part A profiles, seeds and run lengths), S3 "
      "(AUV manoeuvre; Part A), waves v = v0 + V_w sin(2πt/T_w + φ), V_w = "
      "1 m/s, T_w = 4 and 8 s, v0 ~ U[−5, 5] m/s (Step 13 profiles, new "
      "seeds), 60 s; 20 profiles per case; N_c = 10000 (0.5 s) and 20000 "
      "(1 s). Every block is generated once and fed to the block loops "
      "(Part A gear-shift acquisition and final stages; waves: Step 13 "
      "DESIGN poles) and to six pipelined loops: first order (taken over "
      "from the designed first-order block loop) and second order (from "
      "the second-order block loop), K = 1, 5, 20 updates per block, gains "
      "mapped to the same noise bandwidth in Hz (`map_gains`). Hand-over: "
      "when the block loop is locked in its final stage; the pipeline "
      "starts from its state (â, b̂/K) and updates first at the end of the "
      "next block. All errors are counted from that block on, for the "
      "block loop too.\n")
    w("Scores: **centre** = the window-centre estimate a_f against a(t) at "
      "the window centre (the block loop's filtered estimate is the same "
      "quantity at K = 1); **current** = the estimate extrapolated to the "
      "current sample, a_f + b̂·(N_c/2)/N_u (second order; first order: "
      "a_f), against a(t) at the current sample (the block loop has no "
      "such estimate: its filtered estimate against the block end is "
      "shown). RMSE = √(mean over profiles of the per-profile mean "
      "square), SE by bootstrap over profiles. Loss of lock: |centre "
      "error| > P/(2·N_seg). S1-long steady state: from hand-over + n95 "
      "of the block design (in blocks). S3: by the time of the estimate "
      "(window centre / current sample) inside or outside the "
      "acceleration phase.\n")

    # sanity: K = 1 == block loop; data identical to Part A
    chk, idn = [], []
    for f in raw.glob("*.npz"):
        z = np.load(f)
        chk.append(float(z["pipe_check"]))
        if f.stem.startswith(("S1", "S3")):
            pa = araw / f.name
            if pa.exists():
                za = np.load(pa)
                idn.append(float(np.nanmax(np.abs(za["pred"] - z["pred"]))))
    w("## Sanity checks\n")
    w(f"- K = 1 against the block loop it was taken over from, every later "
      f"block, every task ({len(chk)}): max |a_f − filtered block "
      f"estimate| = {max(chk) if chk else float('nan'):.1e}.")
    w(f"- S1-long / S3 data identical to Part A (block-loop predictions of "
      f"all three loops, {len(idn)} tasks): max difference "
      f"{max(idn) if idn else float('nan'):.1e}.")
    tg = [float(np.load(f)["tgen"]) for f in raw.glob("*.npz")
          if "tgen" in np.load(f)]
    if tg:
        w(f"- Block generation per worker: median {np.median(tg):.2f} s, "
          f"max {max(tg):.2f} s per block (limit 0.8 s).")
    w("")

    for scen, title in (("S1", "S1-long (theory check, not a physical "
                         "scenario)"), ("S3", "S3 (AUV manoeuvre)"),
                        ("W", "Waves, V_w = 1 m/s")):
        w(f"## {title}\n")
        for nc in (20000, 10000):
            T = nc / FS
            ns = nseg_for(nc)
            thr = P / (2 * ns)
            nk = len(WAVE_IDX) if scen == "W" else len(VDOTS)
            groups = [(k, load(raw, scen, nc, k)) for k in range(nk)]
            if not any(ds for _, ds in groups):
                continue
            ph = {"S1": "steady", "S3": "accel / const", "W": "—"}[scen]
            w(f"### N_c = {nc} ({T:g} s blocks)\n")
            w(f"| {'T_w' if scen == 'W' else '|vdot|'} | method | WP: centre "
              f"all ± SE | WP: centre {ph} | WP: current all | noiseless: "
              f"centre all | noiseless: current all | loss of lock WP / nl "
              f"| RM/sample |\n|---|---|---|---|---|---|---|---|---|")
            for k, ds in groups:
                if not ds:
                    continue
                lab = (f"{WAVES[WAVE_IDX[k]][1]:g} s" if scen == "W"
                       else f"{VDOTS[k]}")
                meths = [str(m) for m in ds[0]["meths"]]
                p1, p2 = [float(x) for x in ds[0]["poles"]]
                cf = configs(nc, p1, p2)
                n95 = {o: lf.n95(*cf[m].stages[-1].gains())
                       for o, m in ((1, "loop1"), (2, "loop2"))}
                rows = []
                # block loops
                for o, m in ((1, "loop1"), (2, "loop2")):
                    mi = meths.index(m)
                    res = {}
                    for s in (1, 0):
                        a_all, a_ph1, a_ph2, a_cur, nl = [], [], [], [], 0
                        for z in ds:
                            kh = f"p{o}_K1_s{s}_hand"
                            if kh not in z:
                                continue
                            h = int(z[kh])
                            e = z["filt"][mi, s] - z["a_c"]
                            nb = e.size
                            tb = (np.arange(nb) + 1) * T      # block end
                            ecur = z["filt"][mi, s] - _a_at(z, scen, nc, tb)
                            sel = np.arange(nb) > h
                            a_all.append(np.mean(e[sel] ** 2))
                            a_cur.append(np.mean(ecur[sel] ** 2))
                            m1, m2 = _phase(z, scen, (np.arange(nb) + .5) * T,
                                            sel, h, n95[o], T, nb)
                            if m1 is not None and m1.any():
                                a_ph1.append(np.mean(e[m1] ** 2))
                            if m2 is not None and m2.any():
                                a_ph2.append(np.mean(e[m2] ** 2))
                            nl += lol(e[sel], thr)
                        res[s] = (boot_rms(a_all), boot_rms(a_ph1),
                                  boot_rms(a_ph2), boot_rms(a_cur), nl)
                    rows.append((f"block loop, {'1st' if o == 1 else '2nd'} "
                                 f"order (p{'1' if o == 2 else ''} = "
                                 f"{p1 if o == 1 else p2:g})", res,
                                 (22 * nc - 16 * ns + 13) / nc))
                # pipelines
                for o in (1, 2):
                    for K in KS:
                        res = {}
                        for s in (1, 0):
                            a_all, a_ph1, a_ph2, a_cur, nl = [], [], [], [], 0
                            for z in ds:
                                key = f"p{o}_K{K}_s{s}"
                                if key + "_k" not in z or \
                                        z[key + "_k"].size == 0:
                                    continue
                                kk = z[key + "_k"]
                                # a_hat refers to the newest sub-block,
                                # (K - 1)/2 updates after the window
                                # centre: refer with the slope b_hat
                                bb = z[key + "_b"] if o == 2 else 0.0
                                fc = z[key + "_filt"] - bb * (K - 1) / 2
                                cu = z[key + "_filt"] + bb / 2
                                e = fc - z[key + "_acf"]
                                ec = cu - z[key + "_accur"]
                                if not ref_new:
                                    e = z[key + "_filt"] - z[key + "_acf"]
                                    ec = z[key + "_cur"] - z[key + "_accur"]
                                h = int(z[key + "_hand"])
                                a_all.append(np.mean(e ** 2))
                                a_cur.append(np.mean(ec ** 2))
                                tc = (kk - (nc - 1) / 2) / FS
                                blk = kk // nc
                                m1, m2 = _phase(z, scen, tc, np.ones(kk.size,
                                                bool), h, n95[o], T, None,
                                                blk=blk)
                                if m1 is not None and m1.any():
                                    a_ph1.append(np.mean(e[m1] ** 2))
                                if m2 is not None and m2.any():
                                    a_ph2.append(np.mean(e[m2] ** 2))
                                nl += lol(e, thr)
                            res[s] = (boot_rms(a_all), boot_rms(a_ph1),
                                      boot_rms(a_ph2), boot_rms(a_cur), nl)
                        rows.append((f"pipeline, {'1st' if o == 1 else '2nd'}"
                                     f" order, K = {K}", res,
                                     rm_per_sample(nc, ns, K)["total"]))
                for name, res, cost in rows:
                    r1, r0 = res[1], res[0]
                    phs = (f"{r1[1][0]:.2e}" if scen == "S1" else
                           f"{r1[1][0]:.2e} / {r1[2][0]:.2e}"
                           if scen == "S3" else "—")
                    w(f"| {lab} | {name} | {r1[0][0]:.2e} ± {r1[0][1]:.0e} | "
                      f"{phs} | {r1[3][0]:.2e} | {r0[0][0]:.2e} | "
                      f"{r0[3][0]:.2e} | {r1[4]} / {r0[4]} | {cost:.1f} |")
                # CSB
                for L in sorted({nc, 20000}):
                    res = {}
                    for s in (1, 0):
                        ms, its, am = [], [], []
                        for z in ds:
                            src = z
                            if scen != "W":
                                fa = araw / f"{scen}_N{nc}_v{k}_" \
                                    f"{_idx(z, ds)}.npz"
                                if not fa.exists():
                                    continue
                                src = np.load(fa)
                            if f"csb_{L}" not in src:
                                continue
                            cs = src[f"csb_{L}"]
                            cs = cs[cs[:, 0] == s]
                            Tl = L / FS
                            ac = src[f"csb_{L}_ac"][:cs.shape[0]]
                            e = cs[:, 2] + cs[:, 3] * Tl - 1 - ac
                            ms.append(np.mean(e ** 2))
                            its.append(cs[:, 4].mean())
                            am.append(float(src["amax"]))
                        res[s] = (boot_rms(ms), its, am)
                    if not res[1][1]:
                        continue
                    cc = rm_csb2d(L, np.mean(res[1][1]), np.max(res[1][2]))[0]
                    w(f"| {lab} | CSB-2D per window, L = {L} (all windows"
                      f"{', Part A run' if scen != 'W' else ''}) | "
                      f"{res[1][0][0]:.2e} ± {res[1][0][1]:.0e} | — | — | "
                      f"{res[0][0][0]:.2e} | — | — | {cc:.0f} |")
            w("")
        w(WHY.get(scen, ""))
    w(WHY.get("summary", ""))
    name = RES / ("quick/" if q else "") / "pipeline_motion.md"
    name.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {name}")


def _idx(z, ds):
    return IDX[id(z)]


def _a_at(z, scen, nc, t):
    """True a(t) of the task's profile."""
    return _prof(z, scen, nc).a(t)


_PCACHE = {}


def _prof(z, scen, nc):
    key = (scen, nc, tuple(np.round(z["info"], 12)))
    if key not in _PCACHE:
        _PCACHE[key] = _find_profile(z, scen, nc)
    return _PCACHE[key]


def _find_profile(z, scen, nc):
    nk = len(WAVE_IDX) if scen == "W" else len(VDOTS)
    info = z["info"]
    for k in range(nk):
        for i in range(20):
            inf, prof, _, _ = profile_of(scen, k, i, nc)
            if abs(inf.get("v0", np.nan) - info[0]) < 1e-12:
                return prof
    raise RuntimeError("profile not found")


def _phase(z, scen, t, sel, h, n95, T, nb, blk=None):
    """(mask 1, mask 2): S1 -> (steady, None); S3 -> (accel, const);
    W -> (None, None). t: time of each estimate; sel: base selection;
    blk: block index of each estimate (pipeline) or None (block loop)."""
    b = np.arange(len(t)) if blk is None else np.asarray(blk)
    if scen == "S1":
        return sel & (b >= h + n95), None
    if scen == "S3":
        t_s, D = float(z["info"][2]), float(z["info"][3])
        acc = (t >= t_s) & (t < t_s + D)
        return sel & acc, sel & ~acc
    return None, None


if __name__ == "__main__":
    main()
