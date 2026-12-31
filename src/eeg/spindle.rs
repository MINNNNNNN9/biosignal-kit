//! N2 sleep spindle detector using zero-phase 11–16 Hz sigma bandpass and sliding RMS envelope.

use crate::error::{BiosignalError, Result};
use crate::filter::{moving_average, SosCascade};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::{mean, std_dev};

/// A detected N2 sleep spindle burst.
#[derive(Debug, Clone, PartialEq)]
pub struct SleepSpindle {
    /// Start sample index of the spindle burst.
    pub start_idx: usize,
    /// Exclusive end sample index of the spindle burst.
    pub end_idx: usize,
    /// Duration of the spindle in seconds.
    pub duration_secs: f64,
    /// Peak sigma-band RMS envelope amplitude during the spindle.
    pub peak_rms: f64,
}

/// Configuration for AASM-style sigma-band sleep spindle detection.
#[derive(Debug, Clone, Copy)]
pub struct SpindleConfig {
    /// Lower sigma cutoff frequency in Hz (default `11.0`).
    pub low_hz: f64,
    /// Upper sigma cutoff frequency in Hz (default `16.0`).
    pub high_hz: f64,
    /// Minimum spindle duration in seconds (AASM standard `0.5`).
    pub min_duration_secs: f64,
    /// Maximum spindle duration in seconds (default `3.0`).
    pub max_duration_secs: f64,
    /// Threshold multiplier above background RMS (`mean + threshold_sd * std`, default `1.5`).
    pub threshold_sd: f64,
}

impl Default for SpindleConfig {
    fn default() -> Self {
        Self {
            low_hz: 11.0,
            high_hz: 16.0,
            min_duration_secs: 0.5,
            max_duration_secs: 3.0,
            threshold_sd: 1.5,
        }
    }
}

/// Detects N2 sleep spindles in a single-channel EEG recording (`sample_rate >= 50.0 Hz`).
pub fn detect_sleep_spindles(
    samples: &[f64],
    sample_rate: f64,
    config: &SpindleConfig,
) -> Result<Vec<SleepSpindle>> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 50.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "sleep spindle detection requires sample_rate >= 50.0 Hz",
        });
    }
    if samples.len() < 32 {
        return Err(BiosignalError::InsufficientSamples {
            required: 32,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let bp = SosCascade::butterworth_bandpass(sample_rate, config.low_hz, config.high_hz, 2)?;
    let sigma = bp.filtfilt(samples)?;

    let sq: Vec<f64> = sigma.iter().map(|&x| x * x).collect();
    let rms_win = ((0.200 * sample_rate).round() as usize).max(1);
    let ma_sq = moving_average(&sq, rms_win)?;
    let env: Vec<f64> = ma_sq.iter().map(|&x| x.max(0.0).sqrt()).collect();

    let bg_mean = mean(&env)?;
    let bg_sd = std_dev(&env)?;
    if bg_sd <= 1e-15 {
        return Ok(Vec::new());
    }
    let threshold = bg_mean + config.threshold_sd * bg_sd;

    let mut spindles = Vec::new();
    let n = env.len();
    let mut i = 0;
    while i < n {
        if env[i] > threshold {
            let start = i;
            let mut peak_rms = env[i];
            while i < n && env[i] > threshold {
                if env[i] > peak_rms {
                    peak_rms = env[i];
                }
                i += 1;
            }
            let end = i;
            let dur = (end - start) as f64 / sample_rate;
            if dur >= config.min_duration_secs && dur <= config.max_duration_secs {
                spindles.push(SleepSpindle {
                    start_idx: start,
                    end_idx: end,
                    duration_secs: dur,
                    peak_rms,
                });
            }
        } else {
            i += 1;
        }
    }

    Ok(spindles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn detects_two_planted_13_5hz_spindles_in_30s_eeg_epoch() {
        let fs = 200.0;
        let n = (30.0 * fs) as usize;
        let mut eeg = vec![0.0; n];

        for (i, sample) in eeg.iter_mut().enumerate() {
            let t = i as f64 / fs;
            // Background 2 Hz delta + 5 Hz theta
            let mut val = 15.0 * (TAU * 2.0 * t).sin() + 5.0 * (TAU * 5.0 * t).sin();
            // Spindle 1 centered at 8.0 s (~1.0 s burst)
            let g1 = (-0.5 * ((t - 8.0) / 0.35).powi(2)).exp();
            val += 25.0 * g1 * (TAU * 13.5 * t).sin();
            // Spindle 2 centered at 21.0 s (~1.2 s burst)
            let g2 = (-0.5 * ((t - 21.0) / 0.40).powi(2)).exp();
            val += 25.0 * g2 * (TAU * 14.0 * t).sin();
            *sample = val;
        }

        let spindles = detect_sleep_spindles(&eeg, fs, &SpindleConfig::default()).unwrap();
        assert_eq!(spindles.len(), 2, "expected 2 spindles, got {spindles:?}");

        let center1 = 0.5 * (spindles[0].start_idx + spindles[0].end_idx) as f64 / fs;
        let center2 = 0.5 * (spindles[1].start_idx + spindles[1].end_idx) as f64 / fs;
        assert!((center1 - 8.0).abs() < 0.4, "spindle 1 center={center1}");
        assert!((center2 - 21.0).abs() < 0.4, "spindle 2 center={center2}");
    }
}
