//! Heart Rate Variability (HRV) analysis metrics (time-domain, frequency-domain, geometric, nonlinear).

pub mod dfa;
pub mod entropy;
pub mod freq_domain;
pub mod geometric;
pub mod multiscale;
pub mod poincare;
pub mod rqa;
pub mod time_domain;

pub use dfa::{compute_dfa_hrv, dfa_alpha, DfaHrv};
pub use entropy::{approximate_entropy, sample_entropy};
pub use freq_domain::{compute_frequency_domain_hrv, FrequencyDomainHrv};
pub use geometric::{compute_geometric_hrv, GeometricHrv, STANDARD_BIN_WIDTH_MS};
pub use multiscale::{coarse_grain, multiscale_sample_entropy, MultiscaleEntropy};
pub use poincare::{compute_poincare_hrv, PoincareHrv};
pub use rqa::{compute_rqa, DistanceNorm, RecurrenceThreshold, RqaConfig, RqaMetrics};
pub use time_domain::{compute_time_domain_hrv, TimeDomainHrv};
