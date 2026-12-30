//! Pure-Rust biomedical signal processing library.
//!
//! `biosignal-kit` provides modular, zero-dependency DSP primitives,
//! synthetic physiological waveform generators, digital filters,
//! QRS/R-peak detection, PPG pulse analysis, EEG sleep features,
//! EDA & EMG analysis, spectral analysis, and HRV metrics.

pub mod ecg;
pub mod eda;
pub mod eeg;
pub mod emg;
pub mod error;
pub mod filter;
pub mod hrv;
pub mod normalize;
pub mod ppg;
pub mod signal;
pub mod spectral;
pub mod stats;
pub mod synth;
pub mod window;

pub use error::{BiosignalError, Result};
pub use signal::Signal;
