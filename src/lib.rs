//! Pure-Rust biomedical signal processing library.
//!
//! `biosignal-kit` provides modular, zero-dependency DSP primitives,
//! synthetic physiological waveform generators, digital filters,
//! QRS/R-peak detection, and HRV analysis.

pub mod ecg;
pub mod error;
pub mod filter;
pub mod hrv;
pub mod normalize;
pub mod signal;
pub mod spectral;
pub mod stats;
pub mod synth;
pub mod window;

pub use error::{BiosignalError, Result};
pub use signal::Signal;
