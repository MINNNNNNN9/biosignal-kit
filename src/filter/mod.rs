//! Digital filtering primitives for biomedical signals (smoothing, DC blocking, IIR biquads, zero-phase).

pub mod basic;

pub use basic::{dc_blocker, exponential_moving_average, moving_average};
