//! Electrocardiogram (ECG) processing and QRS/R-peak detection algorithms.

pub mod pan_tompkins;
pub mod rpeak;

pub use pan_tompkins::{derivative_5pt, pan_tompkins_energy, PanTompkinsStages};
pub use rpeak::{detect_r_peaks, rr_intervals_ms};
