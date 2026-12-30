//! Spectral analysis: radix-2 FFT/IFFT, Welch PSD, bandpower integration, and Lomb-Scargle.

pub mod fft;
pub mod psd;

pub use fft::{fft_radix2, fft_real, ifft_radix2, Complex64};
pub use psd::{periodogram, welch_psd, PsdEstimate};
