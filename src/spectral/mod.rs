//! Spectral analysis: radix-2 FFT/IFFT, Welch PSD, bandpower integration, and Lomb-Scargle.

pub mod ar;
pub mod bandpower;
pub mod bispectrum;
pub mod correlation;
pub mod cwt;
pub mod emd;
pub mod fft;
pub mod hilbert;
pub mod lomb_scargle;
pub mod psd;
pub mod stft;
pub mod wavelet;
pub mod wpd;

pub use ar::{ar_psd, burg_ar, ArModel};
pub use bandpower::{bandpower, peak_frequency_in_band};
pub use bispectrum::{compute_bispectrum, BispectrumResult};
pub use correlation::{
    autocorrelation, cross_correlation, estimate_lag, CrossCorrelation, LagEstimate,
};
pub use cwt::{log_spaced_freqs, morlet_cwt, MorletCwt};
pub use emd::{empirical_mode_decomposition, EmdConfig, EmdResult};
pub use fft::{fft_radix2, fft_real, ifft_radix2, Complex64};
pub use hilbert::{
    analytic_signal, hilbert_analysis, instantaneous_envelope, instantaneous_frequency,
    instantaneous_phase, unwrap_phase, HilbertTransform,
};
pub use lomb_scargle::lomb_scargle;
pub use psd::{periodogram, welch_psd, PsdEstimate};
pub use stft::{istft, stft_complex, stft_spectrogram, ComplexStft, Spectrogram, StftConfig};
pub use wavelet::{
    dwt_multilevel, dwt_step, idwt_multilevel, idwt_step, wavelet_denoise, WaveletDecomposition,
    WaveletFamily,
};
pub use wpd::{wpd_decompose, wpd_reconstruct, WaveletPacketTree};
