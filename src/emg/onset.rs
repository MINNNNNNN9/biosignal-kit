//! Surface EMG muscle activation onset/offset burst detection using TKEO conditioning
//! and dual-threshold hysteresis.

use crate::error::{BiosignalError, Result};
use crate::features::tkeo;
use crate::filter::moving_average;
use crate::signal::{validate_finite, validate_sample_rate};

/// Configuration for sEMG muscle activation burst detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmgOnsetConfig {
    /// Moving-average smoothing window duration in seconds (default `0.025`).
    pub smoothing_window_secs: f64,
    /// Upper hysteresis threshold in baseline standard deviations (default `10.0`).
    pub onset_threshold_sd: f64,
    /// Lower hysteresis threshold in baseline standard deviations (default `4.0`).
    pub offset_threshold_sd: f64,
    /// Minimum burst duration in seconds to retain (default `0.050`).
    pub min_burst_secs: f64,
    /// Maximum silent gap in seconds between bursts to merge into one activation (default `0.050`).
    pub merge_gap_secs: f64,
    /// Whether to apply Teager–Kaiser Energy Operator (TKEO) conditioning before rectification (default `true`).
    pub use_tkeo: bool,
}

impl Default for EmgOnsetConfig {
    fn default() -> Self {
        Self {
            smoothing_window_secs: 0.025,
            onset_threshold_sd: 10.0,
            offset_threshold_sd: 4.0,
            min_burst_secs: 0.050,
            merge_gap_secs: 0.050,
            use_tkeo: true,
        }
    }
}

/// A detected sEMG muscle activation burst.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmgBurst {
    /// Onset sample index (inclusive).
    pub onset_idx: usize,
    /// Offset sample index (exclusive).
    pub offset_idx: usize,
    /// Onset timestamp in seconds.
    pub onset_secs: f64,
    /// Offset timestamp in seconds.
    pub offset_secs: f64,
    /// Burst duration in seconds.
    pub duration_secs: f64,
    /// Peak conditioned envelope value during the burst.
    pub peak_envelope: f64,
}

fn validate_config(config: &EmgOnsetConfig) -> Result<()> {
    if !config.smoothing_window_secs.is_finite() || config.smoothing_window_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "smoothing_window_secs",
            reason: "must be finite and > 0",
        });
    }
    if !config.offset_threshold_sd.is_finite() || config.offset_threshold_sd <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "offset_threshold_sd",
            reason: "must be finite and > 0",
        });
    }
    if !config.onset_threshold_sd.is_finite()
        || config.onset_threshold_sd < config.offset_threshold_sd
    {
        return Err(BiosignalError::InvalidParameter {
            name: "onset_threshold_sd",
            reason: "must be finite and >= offset_threshold_sd",
        });
    }
    if !config.min_burst_secs.is_finite() || config.min_burst_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_burst_secs",
            reason: "must be finite and > 0",
        });
    }
    if !config.merge_gap_secs.is_finite() || config.merge_gap_secs < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "merge_gap_secs",
            reason: "must be finite and >= 0",
        });
    }
    Ok(())
}

/// Detects muscle activation onset and offset intervals in an sEMG recording.
pub fn detect_emg_onsets(
    samples: &[f64],
    sample_rate: f64,
    config: &EmgOnsetConfig,
) -> Result<Vec<EmgBurst>> {
    validate_sample_rate(sample_rate)?;
    validate_config(config)?;
    if samples.len() < 8 {
        return Err(BiosignalError::InsufficientSamples {
            required: 8,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let conditioned: Vec<f64> = if config.use_tkeo {
        tkeo(samples)?.into_iter().map(f64::abs).collect()
    } else {
        samples.iter().map(|x| x.abs()).collect()
    };

    let win_len = ((config.smoothing_window_secs * sample_rate).round() as usize)
        .max(1)
        .min(conditioned.len());
    let env = moving_average(&conditioned, win_len)?;

    // Estimate resting baseline from the lower 60% of envelope values (robust to bursts
    // while preserving the right-skewed tail of TKEO noise).
    let mut sorted = env.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rest_len = ((sorted.len() as f64 * 0.60).round() as usize).clamp(1, sorted.len());
    let resting = &sorted[..rest_len];
    let base_mean = resting.iter().sum::<f64>() / resting.len() as f64;
    let base_var = resting
        .iter()
        .map(|&v| (v - base_mean).powi(2))
        .sum::<f64>()
        / resting.len() as f64;
    let sigma = base_var.sqrt().max(base_mean * 0.25).max(1e-12);

    let onset_thresh = base_mean + config.onset_threshold_sd * sigma;
    let offset_thresh = base_mean + config.offset_threshold_sd * sigma;

    // Dual-threshold hysteresis segmentation
    let mut raw_segments: Vec<(usize, usize)> = Vec::new();
    let mut active = false;
    let mut start = 0usize;
    for (i, &val) in env.iter().enumerate() {
        if !active {
            if val >= onset_thresh {
                active = true;
                start = i;
            }
        } else if val < offset_thresh {
            raw_segments.push((start, i));
            active = false;
        }
    }
    if active {
        raw_segments.push((start, env.len()));
    }

    // Merge bursts separated by less than merge_gap_secs
    let merge_gap_samples = (config.merge_gap_secs * sample_rate).round() as usize;
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw_segments {
        if let Some(last) = merged.last_mut() {
            if s.saturating_sub(last.1) <= merge_gap_samples {
                last.1 = e;
                continue;
            }
        }
        merged.push((s, e));
    }

    // Filter by minimum burst duration and build output structs
    let min_burst_samples = (config.min_burst_secs * sample_rate).round() as usize;
    let mut bursts = Vec::new();
    for (s, e) in merged {
        if e - s >= min_burst_samples {
            let peak_envelope = env[s..e].iter().copied().fold(0.0_f64, f64::max);
            bursts.push(EmgBurst {
                onset_idx: s,
                offset_idx: e,
                onset_secs: s as f64 / sample_rate,
                offset_secs: e as f64 / sample_rate,
                duration_secs: (e - s) as f64 / sample_rate,
                peak_envelope,
            });
        }
    }

    Ok(bursts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;
    use std::f64::consts::TAU;

    #[test]
    fn detects_two_synthetic_muscle_contraction_bursts_accurately() {
        let fs = 1000.0;
        let n = 4000; // 4.0 seconds
        let mut rng = DeterministicRng::new(55);
        let mut emg = vec![0.0; n];

        for (i, slot) in emg.iter_mut().enumerate() {
            let t = i as f64 / fs;
            let base_noise = 0.05 * rng.next_gaussian();
            let burst = if (0.8..1.4).contains(&t) || (2.4..3.1).contains(&t) {
                0.8 * (TAU * 90.0 * t).sin() + 0.5 * rng.next_gaussian()
            } else {
                0.0
            };
            *slot = base_noise + burst;
        }

        let bursts = detect_emg_onsets(&emg, fs, &EmgOnsetConfig::default()).unwrap();
        assert_eq!(bursts.len(), 2, "expected 2 bursts, got {:?}", bursts);
        assert!((bursts[0].onset_secs - 0.8).abs() < 0.08);
        assert!((bursts[0].offset_secs - 1.4).abs() < 0.08);
        assert!((bursts[1].onset_secs - 2.4).abs() < 0.08);
        assert!((bursts[1].offset_secs - 3.1).abs() < 0.08);
    }

    #[test]
    fn rejects_invalid_onset_config() {
        let bad = EmgOnsetConfig {
            onset_threshold_sd: 2.0,
            offset_threshold_sd: 5.0,
            ..EmgOnsetConfig::default()
        };
        assert!(detect_emg_onsets(&[0.0; 100], 1000.0, &bad).is_err());
        assert!(detect_emg_onsets(&[0.0; 4], 1000.0, &EmgOnsetConfig::default()).is_err());
    }
}
