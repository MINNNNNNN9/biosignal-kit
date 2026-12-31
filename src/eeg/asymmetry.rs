//! Interhemispheric EEG band-power asymmetry, including Frontal Alpha Asymmetry (FAA).

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::{bandpower, welch_psd};
use crate::window::WindowType;

/// Interhemispheric band-power asymmetry between homologous left and right EEG channels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandAsymmetry {
    /// Integrated band power in the left-hemisphere channel (e.g., F3).
    pub left_power: f64,
    /// Integrated band power in the right-hemisphere channel (e.g., F4).
    pub right_power: f64,
    /// Natural-log asymmetry index `ln(right_power) - ln(left_power)`.
    ///
    /// For Frontal Alpha Asymmetry (8–13 Hz), higher values indicate greater right alpha power
    /// (and therefore greater relative left-frontal cortical activation).
    pub log_asymmetry: f64,
    /// Normalized asymmetry index `(right_power - left_power) / (right_power + left_power)` in `[-1, 1]`.
    pub normalized_asymmetry: f64,
    /// Frequency band `(low_hz, high_hz)` over which power was integrated.
    pub band_hz: (f64, f64),
}

/// Computes band-power asymmetry between homologous left and right EEG channels over `[low_hz, high_hz]`
/// using Welch's PSD estimator with 50% overlapping Hann windows.
pub fn compute_band_asymmetry(
    left: &[f64],
    right: &[f64],
    sample_rate: f64,
    low_hz: f64,
    high_hz: f64,
    segment_len: usize,
) -> Result<BandAsymmetry> {
    validate_sample_rate(sample_rate)?;
    if left.is_empty() || right.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if left.len() != right.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: left.len(),
            actual: right.len(),
        });
    }
    validate_finite(left)?;
    validate_finite(right)?;

    if !low_hz.is_finite()
        || !high_hz.is_finite()
        || low_hz < 0.0
        || low_hz >= high_hz
        || high_hz > 0.5 * sample_rate
    {
        return Err(BiosignalError::InvalidParameter {
            name: "band_hz",
            reason: "must satisfy 0.0 <= low_hz < high_hz <= Nyquist",
        });
    }
    if segment_len < 4 || segment_len > left.len() {
        return Err(BiosignalError::InvalidParameter {
            name: "segment_len",
            reason: "must be >= 4 and <= signal length",
        });
    }

    let overlap = segment_len / 2;
    let psd_l = welch_psd(left, sample_rate, segment_len, overlap, WindowType::Hann)?;
    let psd_r = welch_psd(right, sample_rate, segment_len, overlap, WindowType::Hann)?;

    let left_power = bandpower(&psd_l.freqs_hz, &psd_l.psd, low_hz, high_hz)?;
    let right_power = bandpower(&psd_r.freqs_hz, &psd_r.psd, low_hz, high_hz)?;

    const EPS: f64 = 1e-30;
    let log_asymmetry = (right_power.max(EPS)).ln() - (left_power.max(EPS)).ln();
    let denom = right_power + left_power;
    let normalized_asymmetry = if denom > EPS {
        (right_power - left_power) / denom
    } else {
        0.0
    };

    Ok(BandAsymmetry {
        left_power,
        right_power,
        log_asymmetry,
        normalized_asymmetry,
        band_hz: (low_hz, high_hz),
    })
}

/// Computes canonical Frontal Alpha Asymmetry (FAA, 8–13 Hz) between homologous left and right
/// frontal EEG channels (e.g., F3 and F4), using a 2-second Welch window when available.
pub fn compute_frontal_alpha_asymmetry(
    left_frontal: &[f64],
    right_frontal: &[f64],
    sample_rate: f64,
) -> Result<BandAsymmetry> {
    validate_sample_rate(sample_rate)?;
    if left_frontal.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: left_frontal.len(),
        });
    }
    let desired = (2.0 * sample_rate).round() as usize;
    let seg_len = desired.min(left_frontal.len()).max(16);
    compute_band_asymmetry(left_frontal, right_frontal, sample_rate, 8.0, 13.0, seg_len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn frontal_alpha_asymmetry_reflects_right_vs_left_alpha_power() {
        let fs = 256.0;
        // Right frontal alpha amplitude = 2.0 (power ~ 2.0), left = 1.0 (power ~ 0.5)
        // Expected ln(P_R / P_L) = ln(4) ≈ 1.386, normalized = (4 - 1)/(4 + 1) = 0.6
        let left = sine_wave(10.0, 1.0, 0.0, 8.0, fs).unwrap();
        let right = sine_wave(10.0, 2.0, 0.0, 8.0, fs).unwrap();

        let faa = compute_frontal_alpha_asymmetry(left.samples(), right.samples(), fs).unwrap();
        assert!(
            (faa.log_asymmetry - 4.0_f64.ln()).abs() < 0.05,
            "expected ~1.386, got {}",
            faa.log_asymmetry
        );
        assert!(
            (faa.normalized_asymmetry - 0.6).abs() < 0.05,
            "expected ~0.6, got {}",
            faa.normalized_asymmetry
        );

        // Symmetric channels should produce ~0 asymmetry
        let sym = compute_frontal_alpha_asymmetry(left.samples(), left.samples(), fs).unwrap();
        assert!(sym.log_asymmetry.abs() < 1e-12);
        assert!(sym.normalized_asymmetry.abs() < 1e-12);
    }

    #[test]
    fn rejects_mismatched_channels_and_invalid_band() {
        assert!(compute_band_asymmetry(&[0.0; 32], &[0.0; 16], 128.0, 8.0, 13.0, 16).is_err());
        assert!(compute_band_asymmetry(&[0.0; 32], &[0.0; 32], 20.0, 8.0, 13.0, 16).is_err());
    }
}
