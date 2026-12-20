"""
OCDM Doppler estimation - shared simulation infrastructure.

Modules
-------
params         SystemParams: one object describes an entire experiment.
signal_model   OCDM transmitter and single-path Doppler receiver, Y(t).
analytical_af  Closed-form AF of the received signal ([OCDM] Eqns. 8-12).
cbsfs          CB-SFS cycle-frequency / Doppler estimation ([CBSFS] 27-34).

The estimators in later stages (curve-fitting baseline, and the planned
closed-loop detector) build on these without modifying them.
"""

from .params import SystemParams, preset_noiseless_31jan, preset_noisy_22jan
from .signal_model import OCDMSignal, draw_symbols, chirp_matrix
from . import analytical_af
from . import cbsfs
from .doppler_profile import (DopplerProfile, ConstantDoppler, RampDoppler,
                              SinusoidalDoppler, FlyByDoppler,
                              PiecewiseLinearDoppler, CallableDoppler,
                              as_profile)
from .signal_tv import rx_profile, rx_nominal_profile
from .loop_tv import run_loop_profile, ProfileLoopResult
from .loop_filters import (LoopFilter, FirstOrderFilter, SecondOrderFilter,
                           Design, make_filter)
from .loop_tv2 import run_loop_filters, FilterLoopResult
from .wf_params import WaveformParams, detector_params
from .waveforms import (Waveform, OCDMWaveform, OTFSWaveform, isfft, sfft)
from .channel import (Path, MultipathChannel, single_path, exponential_pdp,
                      received, rx_block)
from .loop_wf import run_loop_wf, open_loop_e
from .cbsfs_dc import cost_function_dc
from .channel_norm import (mean_received_power, power_factor,
                           normalised_params)
from .loop_wf2 import run_loop_det, open_loop_det
from .gearshift import (Stage, GearConfig, TimeOnly, TimeLock,
                        run_gearshift, GearshiftResult, kd0_analytic)
from .gearshift2 import (Stage2, GearConfig2, run_gearshift2,
                         GearshiftResult2)
from .csb_socheleau import (CSBConfig, CSBResult, csb_cost, csb_grad, czt,
                            csb_grid, csb_estimate, received_stream)
from .signal_bl import OCDMBLWaveform, OCDMBLSignal
from .qpsk_rrc import QPSKRRCWaveform, QPSKRRCSignal, rrc
from .analytic_sigma import predict as predict_sigma_e_Kd
from .presets_acoustic import preset_acoustic
from .channel_image import (Geometry, ImagePath, ImageChannel, image_paths,
                            single_path_received, ebn0_noise_var)

__all__ = [
    "SystemParams",
    "preset_noiseless_31jan",
    "preset_noisy_22jan",
    "OCDMSignal",
    "draw_symbols",
    "chirp_matrix",
    "analytical_af",
    "cbsfs",
    # Step 5: time-varying Doppler
    "DopplerProfile",
    "ConstantDoppler",
    "RampDoppler",
    "SinusoidalDoppler",
    "FlyByDoppler",
    "PiecewiseLinearDoppler",
    "CallableDoppler",
    "as_profile",
    "rx_profile",
    "rx_nominal_profile",
    "run_loop_profile",
    "ProfileLoopResult",
    # Step 6: loop filters, second-order loop
    "LoopFilter",
    "FirstOrderFilter",
    "SecondOrderFilter",
    "Design",
    "make_filter",
    "run_loop_filters",
    "FilterLoopResult",
    # Step 7: waveforms (OTFS), multipath channel, generic runner
    "WaveformParams",
    "detector_params",
    "Waveform",
    "OCDMWaveform",
    "OTFSWaveform",
    "isfft",
    "sfft",
    "Path",
    "MultipathChannel",
    "single_path",
    "exponential_pdp",
    "received",
    "rx_block",
    "run_loop_wf",
    "open_loop_e",
    "cost_function_dc",
    "mean_received_power",
    "power_factor",
    "normalised_params",
    "run_loop_det",
    "open_loop_det",
    # Step 8: N_seg gear-shifting
    "Stage",
    "GearConfig",
    "TimeOnly",
    "TimeLock",
    "run_gearshift",
    "GearshiftResult",
    "kd0_analytic",
    "Stage2",
    "GearConfig2",
    "run_gearshift2",
    "GearshiftResult2",
    # Step 9: Socheleau's CSB estimator (baseline)
    "CSBConfig",
    "CSBResult",
    "csb_cost",
    "csb_grad",
    "czt",
    "csb_grid",
    "csb_estimate",
    "received_stream",
    # Step 10: band-limited OCDM
    "OCDMBLWaveform",
    "OCDMBLSignal",
    # Step 11: Socheleau's Fig. 6 setup
    "QPSKRRCWaveform",
    "QPSKRRCSignal",
    "rrc",
    "Geometry",
    "ImagePath",
    "ImageChannel",
    "image_paths",
    "single_path_received",
    "ebn0_noise_var",
    # analytic sigma_e/K_d (Yogev's closed form)
    "predict_sigma_e_Kd",
    # Step 13: acoustic preset (20 kHz)
    "preset_acoustic",
]