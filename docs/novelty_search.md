# Prior art for blind closed-loop Doppler-scale tracking

## Where the contribution stands

Blind feedback tracking of a time scale is not new in itself. For
single-carrier signals, non-data-aided (NDA) symbol-timing loops such as
Gardner's timing-error detector already track the clock rate, and therefore
the Doppler time scale, without training; underwater receivers have used them
for timing tracking under Doppler ([Eynard and Laot 2007](https://hal.science/hal-02121159v1);
[Eynard and Laot 2008](https://hal.science/hal-02120722v1)), though without a
blind closed loop on the time scale itself (details below). What we did not find is a blind feedback Doppler-scale
tracker for multicarrier or chirp-multiplexed waveforms such as OCDM, where a
symbol-timing detector has no per-symbol eye to lock to, nor one built on the
cyclic line that the zero guard creates in |y|^2, with a blind acquisition
stage. The novelty claim should therefore be stated as: blind, single-sensor,
closed-loop Doppler-scale tracking for OCDM (zero-guard block waveforms), with
an early-late detector on a segmented cyclic correlation whose pull-in range
is set by the segment length, and blind acquisition by segment switching.

## Closest prior work

### Eynard and Laot (read in full, HAL author versions, 6 pages each)

**2007 (OCEANS'07, hal-02121159).** Compares two NDA timing-recovery schemes
for single-carrier QPSK on sea data: (a) Gardner's TED in a feedback DLL with a
first-order loop filter (lambda = 0.99), and (b) the feedforward Oerder-Meyr
estimator: |r|^2 has a spectral line at the symbol rate; the phase of its
Fourier coefficient over a block of L symbols gives the timing shift modulo T,
and successive block estimates are unwrapped. Result: on an AUV link with a
0.13% time-scale drift, the Gardner loop cycle-slipped twice; Oerder-Meyr with
L = 50-100 tracked without slips. Changing the loop constant did not prevent
the slips. The Doppler scale is not estimated explicitly; it is the slope of
the tracked timing shift.

**2008 (OCEANS'08, hal-02120722).** Blind Doppler compensation for SIMO
single carrier: (1) initial estimate, feedforward: Oerder-Meyr on L = 50
sub-blocks of K = 100 symbols; the timing frequency offset is the mean of
differences of consecutive unwrapped block delays, averaged over the 4
hydrophones; the carrier offset is derived from it; resampling by adaptive
decimation (N = 28 samples/symbol, no interpolation). (2) Tracking: the
residual carrier offset is read from the PLL of a blind (decision-directed)
SIMO DFE and converted to a residual time-scale. Sea trial: 4.926 kSymb/s,
35 kHz carrier, v = -1.8 m/s.

**What this means for us.**
- Neither paper has a blind closed loop on the time scale itself: the 2007
  loop tracks timing phase (Gardner, single carrier) and slips under large
  Doppler; the 2008 tracking is decision-directed through the equalizer PLL.
- The 2008 initial estimator is the closest relative of our cost: it uses the
  same feature (the spectral line of |r|^2 at the block/symbol rate, measured
  segment by segment) but reads the time scale from the phase progression of
  consecutive segment projections, open-loop. Our cost uses the magnitude of
  the lag-one product of the same projections, inside an early-late loop with
  resampling feedback. A reviewer is likely to ask for this "phase-difference"
  estimator as a baseline: it is cheap (one projection per segment) and has
  an unambiguous range of a delay change of half a period per segment, close
  to our pull-in range. This should be cited and, ideally, compared.
- The 2007 result (feedback Gardner loop slips; feedforward block estimator
  does not) is an argument a reviewer may raise against loops; our
  acquisition/pull-in analysis should address it.

### Blind feedforward estimators (the comparison class)

The blind Doppler-scale estimators for underwater links are feedforward: the
cyclostationary CSB estimator of Socheleau (window-by-window search, the
baseline in our report), cyclic-feature estimators for CP-OFDM (Zhang et al.
2017, grid search on the cyclic autocorrelation), null-subcarrier estimators
for ZP-OFDM (Wan et al. 2012), and a cyclostationary estimator for DSSS
m-sequences that estimates the Doppler shift per sequence (Cotae and Yang;
read in full: no loop, Doppler frequency rather than scale).

### Feedback trackers that are not blind

Path-specific PLL/DLL resampling (Cuji and Stojanovic 2024-2026) is
decision-directed and uses an array; the OCDM tracker of Su et al. (ICCC
2025) acquires from chirp preambles and tracks from the cyclic prefix through
the carrier phase; classic receivers estimate the scale from a preamble and
track the residual with a decision-directed PLL.

### Blind feedback Doppler tracking outside acoustics

Blind Doppler tracking loops on a spectral or cyclostationary feature exist
for satellite signals of opportunity: a Kalman-filter tracking loop on a
spectral cross-correlation discriminator for LEO satellites (Kozhaya and
Kassas), and a patented rate-line tracker (US 11,841,442). Both track a
narrowband frequency shift of a radio signal, not a wideband time scale.

## What to check before submission

1. Done: Eynard and Laot 2007/2008 read (see above). Follow-up: consider the
   Oerder-Meyr phase-difference estimator on the OCDM block-rate line as an
   extra baseline (cost, accuracy, range vs our loop).
2. A dedicated search in IEEE Xplore for "non-data-aided" + "Doppler scale" +
   "tracking" in multicarrier underwater work after 2018.
3. Position the detector explicitly against NDA timing-error detectors
   (Gardner): ours is a timing-error detector for the block rate of OCDM,
   using the guard-induced cyclic line instead of the symbol eye.
