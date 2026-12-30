//! Heart Rate Variability (HRV) analysis metrics (time-domain, geometric, nonlinear, spectral).

pub mod time_domain;

pub use time_domain::{compute_time_domain_hrv, TimeDomainHrv};
