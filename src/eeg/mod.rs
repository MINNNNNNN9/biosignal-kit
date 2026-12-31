//! Electroencephalogram (EEG) and sleep-staging analysis primitives.

pub mod asr;
pub mod asymmetry;
pub mod bands;
pub mod bci;
pub mod connectivity;
pub mod erp;
pub mod hjorth;
pub mod kcomplex;
pub mod microstate;
pub mod pac;
pub mod riemann;
pub mod slow_oscillation;
pub mod spectral_features;
pub mod spindle;

pub use asr::{AsrConfig, AsrModel};
pub use asymmetry::{
    compute_band_asymmetry, compute_frontal_alpha_asymmetry, BandAsymmetry,
};
pub use bands::{compute_eeg_bandpowers, EegBandpowers};
pub use bci::{LdaClassifier, RiemannianMdmClassifier};
pub use riemann::{
    log_euclidean_distance, log_euclidean_mean, spd_exp, spd_inv_sqrt, spd_log,
    tangent_space_project,
};
pub use slow_oscillation::{
    compute_so_spindle_coupling, detect_slow_oscillations, SlowOscillation, SlowOscillationConfig,
    SoSpindleCoupling,
};
pub use connectivity::{
    band_coherence, band_phase_locking_value, magnitude_squared_coherence, phase_locking_value,
    CoherenceSpectrum,
};
pub use erp::{compute_erp, extract_erp_component, ErpComponent, ErpConfig, ErpPolarity, ErpResult};
pub use hjorth::{compute_hjorth, HjorthParameters};
pub use kcomplex::{detect_k_complexes, KComplex, KComplexConfig};
pub use microstate::{
    fit_eeg_microstates, gfp_peaks, global_field_power, MicrostateConfig, MicrostateModel,
};
pub use pac::{compute_pac, PacConfig, PacResult};
pub use spectral_features::{
    median_frequency, sef95, spectral_edge_frequency, spectral_entropy,
};
pub use spindle::{detect_sleep_spindles, SleepSpindle, SpindleConfig};
