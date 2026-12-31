//! Spectral entropy, Spectral Edge Frequency (SEF95), and Median Frequency (MDF) for EEG/EMG.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

fn validate_psd_pair(freqs_hz: &[f64], psd: &[f64]) -> Result<()> {
    if freqs_hz.len() != psd.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: freqs_hz.len(),
            actual: psd.len(),
        });
    }
    if freqs_hz.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: freqs_hz.len(),
        });
    }
    validate_finite(freqs_hz)?;
    validate_finite(psd)?;
    if psd.iter().any(|&p| p < 0.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "psd",
            reason: "PSD values must be non-negative",
        });
    }
    Ok(())
}

/// Computes normalized Shannon spectral entropy (`0.0..=1.0`) over a PSD slice.
///
/// A single-frequency sinusoid approaches `0.0`, while flat white noise approaches `1.0`.
pub fn spectral_entropy(psd: &[f64]) -> Result<f64> {
    if psd.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: psd.len(),
        });
    }
    validate_finite(psd)?;
    if psd.iter().any(|&p| p < 0.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "psd",
            reason: "PSD values must be non-negative",
        });
    }

    let total: f64 = psd.iter().sum();
    if total <= 1e-18 {
        return Err(BiosignalError::InvalidParameter {
            name: "psd",
            reason: "total spectral power must be strictly positive",
        });
    }

    let mut h = 0.0;
    for &p in psd {
        if p > 0.0 {
            let prob = p / total;
            h -= prob * prob.ln();
        }
    }
    Ok(h / (psd.len() as f64).ln())
}

/// Computes the frequency below which `fraction` (`0.0 < fraction <= 1.0`, e.g., `0.95` for SEF95
/// or `0.50` for Median Frequency) of the total spectral power resides.
pub fn spectral_edge_frequency(freqs_hz: &[f64], psd: &[f64], fraction: f64) -> Result<f64> {
    validate_psd_pair(freqs_hz, psd)?;
    if !fraction.is_finite() || !(0.0 < fraction && fraction <= 1.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "fraction",
            reason: "must be finite and within (0.0, 1.0]",
        });
    }

    let total: f64 = psd.iter().sum();
    if total <= 1e-18 {
        return Err(BiosignalError::InvalidParameter {
            name: "psd",
            reason: "total spectral power must be strictly positive",
        });
    }

    let target = fraction * total;
    let mut cum = 0.0;
    for (&f, &p) in freqs_hz.iter().zip(psd.iter()) {
        cum += p;
        if cum >= target {
            return Ok(f);
        }
    }

    Ok(*freqs_hz.last().unwrap())
}

/// Convenience wrapper for SEF95 (95% spectral edge frequency, widely used in sleep & anesthesia EEG).
pub fn sef95(freqs_hz: &[f64], psd: &[f64]) -> Result<f64> {
    spectral_edge_frequency(freqs_hz, psd, 0.95)
}

/// Convenience wrapper for Median Frequency (50% cumulative power frequency).
pub fn median_frequency(freqs_hz: &[f64], psd: &[f64]) -> Result<f64> {
    spectral_edge_frequency(freqs_hz, psd, 0.50)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectral_entropy_is_near_zero_for_impulse_and_one_for_flat_spectrum() {
        let flat = vec![1.0; 64];
        assert!((spectral_entropy(&flat).unwrap() - 1.0).abs() < 1e-12);

        let mut tone = vec![0.0; 64];
        tone[10] = 10.0;
        assert!(spectral_entropy(&tone).unwrap().abs() < 1e-12);
    }

    #[test]
    fn sef95_and_median_frequency_match_cumulative_power_thresholds() {
        let freqs: Vec<f64> = (0..=100).map(|i| i as f64).collect();
        let psd = vec![1.0; 101]; // uniform over 0..=100 Hz
        assert!((median_frequency(&freqs, &psd).unwrap() - 50.0).abs() <= 1.0);
        assert!((sef95(&freqs, &psd).unwrap() - 95.0).abs() <= 1.0);
    }
}
