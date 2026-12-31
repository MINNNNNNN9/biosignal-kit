//! Rule-based single-channel EEG sleep stage classifier (Wake, N1, N2, N3, REM)
//! combining canonical bandpowers, spectral entropy, sleep spindles, and K-complexes.

use crate::eeg::{
    compute_eeg_bandpowers, detect_k_complexes, detect_sleep_spindles, spectral_entropy,
    EegBandpowers, KComplexConfig, SpindleConfig,
};
use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::sleep::SleepStage;
use crate::spectral::welch_psd;
use crate::window::WindowType;

/// Threshold configuration for single-channel rule-based EEG sleep staging.
#[derive(Debug, Clone, PartialEq)]
pub struct SleepStagingConfig {
    /// Epoch duration in seconds for continuous recordings (default `30.0` s).
    pub epoch_duration_sec: f64,
    /// Minimum relative delta power (`0.5..=4 Hz`) to classify as N3 slow-wave sleep (default `0.45`).
    pub n3_rel_delta_threshold: f64,
    /// Minimum combined relative alpha + beta + gamma power to classify as Wake (default `0.42`).
    pub wake_rel_alpha_beta_threshold: f64,
    /// Minimum relative sigma power (`11..=16 Hz`) to classify as N2 even without discrete spindles (default `0.15`).
    pub n2_rel_sigma_threshold: f64,
    /// Minimum normalized spectral entropy (`0.5..=30 Hz`) to distinguish desynchronized REM from N1 (default `0.55`).
    pub rem_entropy_threshold: f64,
}

impl Default for SleepStagingConfig {
    fn default() -> Self {
        Self {
            epoch_duration_sec: 30.0,
            n3_rel_delta_threshold: 0.45,
            wake_rel_alpha_beta_threshold: 0.42,
            n2_rel_sigma_threshold: 0.15,
            rem_entropy_threshold: 0.55,
        }
    }
}

/// Extracted EEG features for a single scored sleep epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct EpochStagingFeatures {
    /// Canonical absolute and relative EEG bandpowers.
    pub bandpowers: EegBandpowers,
    /// Relative sigma (`11..=16 Hz`) bandpower (`sigma / total`).
    pub rel_sigma: f64,
    /// Normalized Shannon spectral entropy over `0.5..=30 Hz` (`[0, 1]`).
    pub spectral_entropy: f64,
    /// Count of detected sleep spindles (`11..=16 Hz`) in the epoch.
    pub spindle_count: usize,
    /// Count of detected K-complexes in the epoch.
    pub k_complex_count: usize,
}

/// Sleep stage classification result for a single EEG epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct StagedEpoch {
    /// Zero-based epoch index within a recording (`0` for single-epoch staging).
    pub epoch_index: usize,
    /// Starting sample index of this epoch in the source recording.
    pub start_sample: usize,
    /// Predicted AASM sleep stage.
    pub stage: SleepStage,
    /// Heuristic rule confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Underlying EEG spectral and graphoelement features.
    pub features: EpochStagingFeatures,
}

fn validate_config(config: &SleepStagingConfig) -> Result<()> {
    if !config.epoch_duration_sec.is_finite() || config.epoch_duration_sec <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "epoch_duration_sec",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.n3_rel_delta_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.n3_rel_delta_threshold)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "n3_rel_delta_threshold",
            reason: "must be in [0.0, 1.0]",
        });
    }
    if !config.wake_rel_alpha_beta_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.wake_rel_alpha_beta_threshold)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "wake_rel_alpha_beta_threshold",
            reason: "must be in [0.0, 1.0]",
        });
    }
    if !config.n2_rel_sigma_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.n2_rel_sigma_threshold)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "n2_rel_sigma_threshold",
            reason: "must be in [0.0, 1.0]",
        });
    }
    if !config.rem_entropy_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.rem_entropy_threshold)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "rem_entropy_threshold",
            reason: "must be in [0.0, 1.0]",
        });
    }
    Ok(())
}

/// Classifies a single EEG epoch into an AASM [`SleepStage`] using rule-based
/// spectral bandpowers, spectral entropy, sleep spindle, and K-complex features.
pub fn stage_eeg_epoch(
    epoch: &[f64],
    sample_rate: f64,
    config: &SleepStagingConfig,
) -> Result<StagedEpoch> {
    validate_sample_rate(sample_rate)?;
    validate_config(config)?;
    if sample_rate < 40.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "EEG sleep staging requires sample_rate >= 40.0 Hz",
        });
    }
    if epoch.len() < 32 {
        return Err(BiosignalError::InsufficientSamples {
            required: 32,
            actual: epoch.len(),
        });
    }
    validate_finite(epoch)?;

    let bandpowers = compute_eeg_bandpowers(epoch, sample_rate)?;
    let rel_sigma = if bandpowers.total > 1e-15 {
        bandpowers.sigma / bandpowers.total
    } else {
        0.0
    };

    // Compute normalized spectral entropy over 0.5..=30 Hz.
    let seg_len = ((2.0 * sample_rate).round() as usize)
        .min(epoch.len())
        .max(2);
    let est = welch_psd(epoch, sample_rate, seg_len, seg_len / 2, WindowType::Hann)?;
    let band_psd: Vec<f64> = est
        .freqs_hz
        .iter()
        .zip(est.psd.iter())
        .filter_map(|(&f, &p)| ((0.5..=30.0).contains(&f)).then_some(p))
        .collect();
    let entropy = if band_psd.len() >= 2 && band_psd.iter().sum::<f64>() > 1e-18 {
        spectral_entropy(&band_psd).unwrap_or(0.0)
    } else {
        0.0
    };

    let spindle_count = detect_sleep_spindles(epoch, sample_rate, &SpindleConfig::default())
        .map(|v| v.len())
        .unwrap_or(0);
    let k_complex_count = detect_k_complexes(epoch, sample_rate, KComplexConfig::default())
        .map(|v| v.len())
        .unwrap_or(0);

    let features = EpochStagingFeatures {
        bandpowers: bandpowers.clone(),
        rel_sigma,
        spectral_entropy: entropy,
        spindle_count,
        k_complex_count,
    };

    let (stage, confidence) = if bandpowers.total <= 1e-12 {
        (SleepStage::Unknown, 0.0)
    } else if bandpowers.rel_delta >= config.n3_rel_delta_threshold {
        let conf = (0.5 + (bandpowers.rel_delta - config.n3_rel_delta_threshold)).clamp(0.5, 1.0);
        (SleepStage::N3, conf)
    } else if (bandpowers.rel_alpha + bandpowers.rel_beta + bandpowers.rel_gamma)
        >= config.wake_rel_alpha_beta_threshold
        && (bandpowers.rel_alpha + bandpowers.rel_beta) > bandpowers.rel_theta
        && rel_sigma < config.n2_rel_sigma_threshold * 1.5
    {
        let wake_power = bandpowers.rel_alpha + bandpowers.rel_beta + bandpowers.rel_gamma;
        let conf = (0.5 + (wake_power - config.wake_rel_alpha_beta_threshold)).clamp(0.5, 1.0);
        (SleepStage::Wake, conf)
    } else if spindle_count >= 1
        || k_complex_count >= 1
        || rel_sigma >= config.n2_rel_sigma_threshold
    {
        let bonus = ((spindle_count + k_complex_count) as f64 * 0.15).min(0.4);
        let conf = (0.55 + bonus + rel_sigma * 0.5).clamp(0.5, 1.0);
        (SleepStage::N2, conf)
    } else if entropy >= config.rem_entropy_threshold
        && (bandpowers.rel_theta + bandpowers.rel_beta) > bandpowers.rel_alpha
    {
        let conf = (0.5 + (entropy - config.rem_entropy_threshold)).clamp(0.5, 1.0);
        (SleepStage::Rem, conf)
    } else {
        let conf = (0.5 + bandpowers.rel_theta * 0.4).clamp(0.5, 0.9);
        (SleepStage::N1, conf)
    };

    Ok(StagedEpoch {
        epoch_index: 0,
        start_sample: 0,
        stage,
        confidence,
        features,
    })
}

/// Splits a continuous single-channel EEG recording into non-overlapping epochs of
/// `config.epoch_duration_sec` seconds and stages each complete epoch.
pub fn stage_eeg_recording(
    samples: &[f64],
    sample_rate: f64,
    config: &SleepStagingConfig,
) -> Result<Vec<StagedEpoch>> {
    validate_sample_rate(sample_rate)?;
    validate_config(config)?;
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let epoch_len = (config.epoch_duration_sec * sample_rate).round() as usize;
    if epoch_len < 32 {
        return Err(BiosignalError::InvalidParameter {
            name: "epoch_duration_sec",
            reason: "epoch length must contain at least 32 samples",
        });
    }
    if samples.len() < epoch_len {
        return Err(BiosignalError::InsufficientSamples {
            required: epoch_len,
            actual: samples.len(),
        });
    }

    let n_epochs = samples.len() / epoch_len;
    let mut results = Vec::with_capacity(n_epochs);
    for idx in 0..n_epochs {
        let start = idx * epoch_len;
        let mut staged = stage_eeg_epoch(&samples[start..(start + epoch_len)], sample_rate, config)?;
        staged.epoch_index = idx;
        staged.start_sample = start;
        results.push(staged);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn make_epoch(fs: f64, duration_sec: f64, f: impl Fn(f64) -> f64) -> Vec<f64> {
        let n = (fs * duration_sec).round() as usize;
        (0..n).map(|i| f(i as f64 / fs)).collect()
    }

    #[test]
    fn classifies_canonical_wake_n1_n2_n3_and_rem_epochs() {
        let fs = 100.0;
        let cfg = SleepStagingConfig::default();

        // Wake: dominant 10 Hz alpha + 20 Hz beta
        let wake = make_epoch(fs, 30.0, |t| {
            25.0 * (2.0 * PI * 10.0 * t).sin() + 10.0 * (2.0 * PI * 20.0 * t).sin()
        });
        assert_eq!(stage_eeg_epoch(&wake, fs, &cfg).unwrap().stage, SleepStage::Wake);

        // N3: dominant 1.5 Hz slow-wave delta
        let n3 = make_epoch(fs, 30.0, |t| {
            60.0 * (2.0 * PI * 1.5 * t).sin() + 5.0 * (2.0 * PI * 6.0 * t).sin()
        });
        assert_eq!(stage_eeg_epoch(&n3, fs, &cfg).unwrap().stage, SleepStage::N3);

        // N2: theta background + strong 13.5 Hz sleep spindle bursts
        let n2 = make_epoch(fs, 30.0, |t| {
            let bg = 12.0 * (2.0 * PI * 5.5 * t).sin();
            let spindle = 22.0
                * (2.0 * PI * 13.5 * t).sin()
                * (-0.5 * ((t - 10.0) / 0.35).powi(2)).exp();
            let spindle2 = 22.0
                * (2.0 * PI * 13.5 * t).sin()
                * (-0.5 * ((t - 20.0) / 0.35).powi(2)).exp();
            bg + spindle + spindle2
        });
        assert_eq!(stage_eeg_epoch(&n2, fs, &cfg).unwrap().stage, SleepStage::N2);

        // N1: narrowband 6 Hz drowsy theta (low spectral entropy)
        let n1 = make_epoch(fs, 30.0, |t| 18.0 * (2.0 * PI * 6.0 * t).sin());
        assert_eq!(stage_eeg_epoch(&n1, fs, &cfg).unwrap().stage, SleepStage::N1);

        // REM: broadband desynchronized mixed-frequency theta/beta activity (high spectral entropy)
        let mut state: u64 = 0xDEAD_BEEF_1234_5678;
        let rem: Vec<f64> = (0..3000)
            .map(|i| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
                let t = i as f64 / fs;
                12.0 * u
                    + 6.0 * (2.0 * PI * 5.5 * t).sin()
                    + 5.0 * (2.0 * PI * 7.0 * t).sin()
                    + 4.0 * (2.0 * PI * 18.0 * t).sin()
            })
            .collect();
        let rem_staged = stage_eeg_epoch(&rem, fs, &cfg).unwrap();
        assert_eq!(rem_staged.stage, SleepStage::Rem);

        // Continuous recording combining 3 epochs (Wake -> N2 -> N3)
        let mut rec = Vec::new();
        rec.extend_from_slice(&wake);
        rec.extend_from_slice(&n2);
        rec.extend_from_slice(&n3);
        let hyp = stage_eeg_recording(&rec, fs, &cfg).unwrap();
        assert_eq!(hyp.len(), 3);
        assert_eq!(hyp[0].stage, SleepStage::Wake);
        assert_eq!(hyp[1].stage, SleepStage::N2);
        assert_eq!(hyp[2].stage, SleepStage::N3);
    }
}
