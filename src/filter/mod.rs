//! Digital filtering primitives for biomedical signals (smoothing, DC blocking, IIR biquads, Butterworth SOS, Savitzky-Golay, zero-phase, nonlinear).

pub mod adaptive;
pub mod basic;
pub mod bessel;
pub mod biquad;
pub mod butterworth;
pub mod chebyshev;
pub mod chebyshev2;
pub mod elliptic;
pub mod fir;
pub mod harmonic_notch;
pub mod kalman;
pub mod nonlinear;
pub mod remez;
pub mod rls;
pub mod savgol;
pub mod zero_phase;

pub use adaptive::{cancel_powerline_nlms, AdaptiveResult, NlmsFilter};
pub use basic::{dc_blocker, exponential_moving_average, moving_average};
pub use bessel::BesselCascade;
pub use biquad::Biquad;
pub use butterworth::SosCascade;
pub use chebyshev::ChebyshevCascade;
pub use chebyshev2::Chebyshev2Cascade;
pub use elliptic::EllipticCascade;
pub use fir::{convolve, FirFilter};
pub use harmonic_notch::HarmonicNotchBank;
pub use kalman::{Kalman1D, LinearKalmanFilter};
pub use nonlinear::{hampel_filter, median_filter, HampelResult};
pub use remez::{design_remez_fir, remez_bandpass, remez_highpass, remez_lowpass, RemezBand};
pub use rls::{cancel_artifact_rls, RlsFilter, RlsResult};
pub use savgol::{savgol_smooth, SavGolWindow};
pub use zero_phase::filtfilt;
