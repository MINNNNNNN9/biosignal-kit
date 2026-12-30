//! Electrocardiogram (ECG) processing and QRS/R-peak detection algorithms.

pub mod pan_tompkins;

pub use pan_tompkins::{derivative_5pt, pan_tompkins_energy, PanTompkinsStages};
