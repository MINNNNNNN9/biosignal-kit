//! Pure-Rust biomedical signal processing library.
//!
//! `biosignal-kit` provides modular, zero-dependency DSP primitives,
//! synthetic physiological waveform generators, digital filters,
//! QRS/R-peak detection, and HRV analysis.

pub mod error;

pub use error::{BiosignalError, Result};
