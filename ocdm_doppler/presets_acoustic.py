"""
Acoustic preset (Step 13): the WP preset (`preset_noisy_22jan`, Delta =
{0}) with f_samp_syn = 20 kHz and f_Tx = 20 kHz (Socheleau's carrier),
built by constructing SystemParams (params.py unchanged). Use it with the
band-limited OCDM model (signal_bl.OCDMBLWaveform): 20 kHz chip rate, band
+-10 kHz, one OCDM symbol (20 chips) = 1 ms, a block of N_c samples lasts
N_c / 20000 s.

Everything that depends only on sample counts (K_d0, sigma_e/K_d, the
S-curve, analytic_sigma) is unchanged from the 4 MHz preset; what changes is
time: a physical acceleration changes a 200x more per block of the same
length in samples.
"""

from __future__ import annotations

from .params import preset_noisy_22jan, SystemParams

FS_ACOUSTIC = 20e3
FC_ACOUSTIC = 20e3


def preset_acoustic(snr_db: float = float("inf"), cfo: float | None = None,
                    **kw) -> SystemParams:
    """WP preset at 20 kHz sampling and 20 kHz carrier (Delta = {0});
    cfo keeps the preset's default (1 kHz) unless given."""
    p = preset_noisy_22jan(snr_db).with_(f_samp_syn=FS_ACOUSTIC,
                                         f_Tx=FC_ACOUSTIC,
                                         cbsfs_deltas=(0,), **kw)
    if cfo is not None:
        p = p.with_(cfo=cfo)
    return p
