//! Digital filtering primitives for biomedical signals (smoothing, DC blocking, IIR biquads, zero-phase).

pub mod basic;
pub mod biquad;

pub use basic::{dc_blocker, exponential_moving_average, moving_average};
pub use biquad::Biquad;
