//! Multi-level Discrete Wavelet Decomposition (`wavedec`/`waverec`) and
//! Donoho–Johnstone VisuShrink wavelet denoising.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::stats::median;
use crate::wavelet::{dwt_single, idwt_single, Wavelet};

/// Thresholding rule applied to wavelet detail coefficients during denoising.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdMode {
    /// Soft thresholding: `sign(x) * max(|x| - t, 0)`. Continuous and preferred for ECG/EEG.
    Soft,
    /// Hard thresholding: `x` if `|x| >= t` else `0`.
    Hard,
}

/// Multi-level orthogonal wavelet decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveletDecomposition {
    /// Wavelet family used for the transform.
    pub wavelet: Wavelet,
    /// Original unpadded signal length.
    pub original_len: usize,
    /// Coarsest-scale approximation coefficients (`cA_L`).
    pub approx: Vec<f64>,
    /// Detail coefficients ordered from finest (`cD_1`, index 0) to coarsest (`cD_L`).
    pub details: Vec<Vec<f64>>,
}

/// Performs a multi-level periodic orthogonal wavelet decomposition.
///
/// If `samples.len()` is not divisible by `2^levels`, the signal is edge-padded
/// with its last sample and trimmed back to `original_len` upon reconstruction.
pub fn wavedec(
    samples: &[f64],
    wavelet: Wavelet,
    levels: usize,
) -> Result<WaveletDecomposition> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if levels == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "levels",
            reason: "decomposition levels must be >= 1",
        });
    }
    if levels > 20 {
        return Err(BiosignalError::InvalidParameter {
            name: "levels",
            reason: "decomposition levels must be <= 20",
        });
    }
    validate_finite(samples)?;

    let factor = 1usize << levels;
    let min_padded = wavelet.filter_len() * (factor / 2);
    let mut padded_len = samples.len().div_ceil(factor) * factor;
    if padded_len < min_padded {
        padded_len = min_padded;
    }

    let mut current = Vec::with_capacity(padded_len);
    current.extend_from_slice(samples);
    let pad_val = *samples.last().unwrap();
    current.resize(padded_len, pad_val);

    let mut details = Vec::with_capacity(levels);
    for _ in 0..levels {
        let level = dwt_single(&current, wavelet)?;
        details.push(level.detail);
        current = level.approx;
    }

    Ok(WaveletDecomposition {
        wavelet,
        original_len: samples.len(),
        approx: current,
        details,
    })
}

/// Reconstructs a signal from its [`WaveletDecomposition`] back to `original_len`.
pub fn waverec(decomp: &WaveletDecomposition) -> Result<Vec<f64>> {
    if decomp.details.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "details",
            reason: "decomposition must contain at least one detail level",
        });
    }
    let mut current = decomp.approx.clone();
    for detail in decomp.details.iter().rev() {
        current = idwt_single(&current, detail, decomp.wavelet)?;
    }
    if current.len() < decomp.original_len {
        return Err(BiosignalError::LengthMismatch {
            expected: decomp.original_len,
            actual: current.len(),
        });
    }
    current.truncate(decomp.original_len);
    Ok(current)
}

/// Applies soft or hard thresholding to a single coefficient.
#[inline]
pub fn apply_threshold(coeff: f64, threshold: f64, mode: ThresholdMode) -> f64 {
    match mode {
        ThresholdMode::Soft => {
            let mag = coeff.abs() - threshold;
            if mag > 0.0 {
                coeff.signum() * mag
            } else {
                0.0
            }
        }
        ThresholdMode::Hard => {
            if coeff.abs() >= threshold {
                coeff
            } else {
                0.0
            }
        }
    }
}

/// Denoises a biomedical signal using Donoho–Johnstone VisuShrink thresholding.
///
/// Estimates Gaussian noise standard deviation from the finest detail level (`cD_1`)
/// via `sigma = median(|cD_1|) / 0.67448975`, computes the universal threshold
/// `lambda = sigma * sqrt(2 * ln(N))`, thresholds all detail subbands, and reconstructs.
pub fn visushrink_denoise(
    samples: &[f64],
    wavelet: Wavelet,
    levels: usize,
    mode: ThresholdMode,
) -> Result<Vec<f64>> {
    let mut decomp = wavedec(samples, wavelet, levels)?;
    let abs_d1: Vec<f64> = decomp.details[0].iter().map(|v| v.abs()).collect();
    let sigma = median(&abs_d1)? / 0.674_489_750_196_081_7;
    let threshold = sigma * (2.0 * (samples.len().max(2) as f64).ln()).sqrt();

    for detail in &mut decomp.details {
        for coeff in detail.iter_mut() {
            *coeff = apply_threshold(*coeff, threshold, mode);
        }
    }

    waverec(&decomp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{gaussian_noise, sine_wave};

    #[test]
    fn multilevel_wavedec_waverec_reconstructs_arbitrary_length() {
        // Non-power-of-two odd length to exercise edge padding + truncation
        let sig: Vec<f64> = (0..137)
            .map(|i| (i as f64 * 0.13).sin() + 0.4 * (i as f64 * 0.37).cos())
            .collect();
        let decomp = wavedec(&sig, Wavelet::Db4, 3).unwrap();
        assert_eq!(decomp.details.len(), 3);
        let recon = waverec(&decomp).unwrap();
        assert_eq!(recon.len(), sig.len());
        for (a, b) in sig.iter().zip(recon.iter()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    #[test]
    fn visushrink_reduces_gaussian_noise_mse_on_sine_wave() {
        let clean = sine_wave(2.0, 1.0, 0.0, 256.0, 2.0).unwrap();
        let noise = gaussian_noise(0.25, 2.0, 256.0, 2026).unwrap();
        let noisy: Vec<f64> = clean
            .samples()
            .iter()
            .zip(noise.samples().iter())
            .map(|(s, n)| s + n)
            .collect();

        let denoised = visushrink_denoise(&noisy, Wavelet::Db4, 4, ThresholdMode::Soft).unwrap();
        assert_eq!(denoised.len(), noisy.len());

        let mse_noisy: f64 = clean
            .samples()
            .iter()
            .zip(noisy.iter())
            .map(|(c, x)| (c - x).powi(2))
            .sum::<f64>()
            / clean.len() as f64;
        let mse_denoised: f64 = clean
            .samples()
            .iter()
            .zip(denoised.iter())
            .map(|(c, x)| (c - x).powi(2))
            .sum::<f64>()
            / clean.len() as f64;

        assert!(
            mse_denoised < mse_noisy * 0.35,
            "expected substantial MSE reduction: noisy={mse_noisy:.5}, denoised={mse_denoised:.5}"
        );
    }

    #[test]
    fn rejects_zero_levels_and_empty_input() {
        assert!(wavedec(&[], Wavelet::Haar, 2).is_err());
        assert!(wavedec(&[1.0; 16], Wavelet::Haar, 0).is_err());
    }
}
