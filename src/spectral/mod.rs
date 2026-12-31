//! Spectral analysis: radix-2 FFT/IFFT, Welch PSD, bandpower integration, and Lomb-Scargle.

pub mod bandpower;
pub mod fft;
pub mod lomb_scargle;
pub mod psd;
pub mod stft;

pub use bandpower::{bandpower, peak_frequency_in_band};
pub use fft::{fft_radix2, fft_real, ifft_radix2, Complex64};
pub use lomb_scargle::lomb_scargle;
pub use psd::{periodogram, welch_psd, PsdEstimate};
pub use stft::{stft_spectrogram, Spectrogram, StftConfig};
