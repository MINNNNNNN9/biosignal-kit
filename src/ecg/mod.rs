//! Electrocardiogram (ECG) processing and QRS/R-peak detection algorithms.

pub mod arrhythmia;
pub mod delineation;
pub mod edr;
pub mod fetal;
pub mod hr_turbulence;
pub mod morphology;
pub mod pan_tompkins;
pub mod qt_dispersion;
pub mod qtc;
pub mod rpeak;
pub mod rr_clean;
pub mod sqi;
pub mod twa;
pub mod vcg;

pub use arrhythmia::{screen_rr_rhythm, ArrhythmiaConfig, ArrhythmiaScreening, RhythmClass};
pub use delineation::{delineate_ecg_beats, BeatFiducials, DelineationSummary};
pub use edr::{extract_edr, EdrConfig, EdrMethod, EdrResult};
pub use fetal::{
    separate_fetal_ecg_multichannel, separate_fetal_ecg_single_channel, FetalEcgConfig,
    FetalEcgResult,
};
pub use hr_turbulence::{
    compute_heart_rate_turbulence, HrtConfig, HrtMeasurement, HrtSummary,
};
pub use morphology::{
    estimate_isoelectric_baseline, measure_st_segments, BeatStMeasurement, StConfig, StSummary,
};
pub use pan_tompkins::{derivative_5pt, pan_tompkins_energy, PanTompkinsStages};
pub use qt_dispersion::{compute_qt_dispersion, LeadQtSummary, QtDispersionResult};
pub use qtc::{compute_qtc_all, correct_qt, QtcFormula, QtcSummary};
pub use rpeak::{detect_r_peaks, rr_intervals_ms};
pub use rr_clean::{clean_rr_intervals, CleanedRr, RrCleanConfig};
pub use sqi::{compute_ecg_sqi, EcgSqi};
pub use twa::{compute_twa_mma, TwaConfig, TwaResult};
pub use vcg::{
    dower_transform, estimate_qrs_axis_from_i_ii, spatial_vector_angle_deg, QrsAxisClass,
    QrsAxisEstimate, VcgSignal,
};
