//! Pure-Rust biomedical signal processing library.
//!
//! `biosignal-kit` provides modular, zero-dependency DSP primitives,
//! synthetic physiological waveform generators, digital filters,
//! QRS/R-peak detection, PPG pulse analysis, EEG sleep features,
//! EDA, EMG & respiration analysis, resampling, spectral analysis, and HRV metrics.

pub mod ecg;
pub mod eda;
pub mod eeg;
pub mod emg;
pub mod eog;
pub mod error;
pub mod features;
pub mod ffi;
pub mod filter;
pub mod hrv;
pub mod imu;
pub mod io;
pub mod linalg;
pub mod multichannel;
pub mod normalize;
pub mod ppg;
pub mod resample;
pub mod resp;
pub mod signal;
pub mod sleep;
pub mod spectral;
pub mod stats;
pub mod streaming;
pub mod synth;
pub mod wavelet;
pub mod window;

pub use error::{BiosignalError, Result};
pub use signal::Signal;
