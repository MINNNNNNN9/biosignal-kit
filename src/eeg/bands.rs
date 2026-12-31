//! Canonical EEG frequency bandpower extraction via Welch PSD.
//!
//! Standard clinical & sleep-staging bands:
//! - Delta: `0.5..=4.0 Hz` (N3 slow-wave sleep)
//! - Theta: `4.0..=8.0 Hz` (drowsiness / N1 / REM)
//! - Alpha: `8.0..=12.0 Hz` (relaxed wakefulness, eyes closed)
//! - Sigma: `11.0..=16.0 Hz` (N2 sleep spindles)
//! - Beta: `12.0..=30.0 Hz` (active wakefulness / arousal)
//! - Gamma: `30.0..=45.0 Hz` (high-frequency cortical activity)

use crate::error::Result;
use crate::spectral::{bandpower, welch_psd};
use crate::window::WindowType;

/// Absolute and relative EEG bandpowers computed from Welch PSD.
#[derive(Debug, Clone, PartialEq)]
pub struct EegBandpowers {
    /// Absolute Delta bandpower (`0.5..=4.0 Hz`).
    pub delta: f64,
    /// Absolute Theta bandpower (`4.0..=8.0 Hz`).
    pub theta: f64,
    /// Absolute Alpha bandpower (`8.0..=12.0 Hz`).
    pub alpha: f64,
    /// Absolute Sigma (spindle) bandpower (`11.0..=16.0 Hz`).
    pub sigma: f64,
    /// Absolute Beta bandpower (`12.0..=30.0 Hz`).
    pub beta: f64,
    /// Absolute Gamma bandpower (`30.0..=45.0 Hz`).
    pub gamma: f64,
    /// Total broadband power (`0.5..=45.0 Hz`).
    pub total: f64,
    /// Relative Delta power (`delta / total`).
    pub rel_delta: f64,
    /// Relative Theta power (`theta / total`).
    pub rel_theta: f64,
    /// Relative Alpha power (`alpha / total`).
    pub rel_alpha: f64,
    /// Relative Beta power (`beta / total`).
    pub rel_beta: f64,
    /// Relative Gamma power (`gamma / total`).
    pub rel_gamma: f64,
}

/// Computes canonical EEG bandpowers using Welch PSD with Hann windowing and 50% overlap.
///
/// Uses a 2-second segment length (clamped to `samples.len()`), suitable for 30-second sleep epochs.
pub fn compute_eeg_bandpowers(samples: &[f64], sample_rate: f64) -> Result<EegBandpowers> {
    let seg_len = ((2.0 * sample_rate).round() as usize)
        .min(samples.len())
        .max(2);
    let overlap = seg_len / 2;
    let est = welch_psd(samples, sample_rate, seg_len, overlap, WindowType::Hann)?;

    let nyq = sample_rate * 0.5;
    let band = |lo: f64, hi: f64| -> Result<f64> {
        let clamped_hi = hi.min(nyq);
        if lo >= clamped_hi {
            Ok(0.0)
        } else {
            bandpower(&est.freqs_hz, &est.psd, lo, clamped_hi)
        }
    };

    let delta = band(0.5, 4.0)?;
    let theta = band(4.0, 8.0)?;
    let alpha = band(8.0, 12.0)?;
    let sigma = band(11.0, 16.0)?;
    let beta = band(12.0, 30.0)?;
    let gamma = band(30.0, 45.0)?;
    let total = band(0.5, 45.0)?;

    let inv_total = if total > 1e-15 { 1.0 / total } else { 0.0 };

    Ok(EegBandpowers {
        delta,
        theta,
        alpha,
        sigma,
        beta,
        gamma,
        total,
        rel_delta: delta * inv_total,
        rel_theta: theta * inv_total,
        rel_alpha: alpha * inv_total,
        rel_beta: beta * inv_total,
        rel_gamma: gamma * inv_total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn delta_slow_wave_dominates_delta_bandpower() {
        let sig = sine_wave(2.0, 50.0, 0.0, 10.0, 256.0).unwrap();
        let bp = compute_eeg_bandpowers(sig.samples(), sig.sample_rate()).unwrap();
        assert!(bp.rel_delta > 0.90, "expected rel_delta > 0.90, got {}", bp.rel_delta);
        assert!(bp.rel_alpha < 0.05);
    }

    #[test]
    fn sigma_spindle_oscillation_captures_sigma_power() {
        let sig = sine_wave(13.5, 20.0, 0.0, 10.0, 256.0).unwrap();
        let bp = compute_eeg_bandpowers(sig.samples(), sig.sample_rate()).unwrap();
        assert!(bp.sigma > bp.delta * 20.0);
        assert!(bp.sigma > bp.alpha * 10.0);
    }
}
