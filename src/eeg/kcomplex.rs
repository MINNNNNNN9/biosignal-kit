//! Sleep EEG K-complex detector (biphasic slow-wave negative trough followed by positive peak).

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};

/// Configuration for AASM-style K-complex detection (input assumed in microvolts `uV`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KComplexConfig {
    /// Low-frequency bandpass cutoff in Hz (default `0.5`).
    pub low_hz: f64,
    /// High-frequency bandpass cutoff in Hz (default `4.0`).
    pub high_hz: f64,
    /// Minimum negative trough magnitude in `uV` (default `40.0`, i.e., trough `<= -40 uV`).
    pub min_neg_peak_uv: f64,
    /// Minimum peak-to-peak amplitude (`pos_peak - neg_peak`) in `uV` (default `75.0`).
    pub min_ptp_uv: f64,
    /// Minimum total biphasic wave duration in seconds (default `0.5`).
    pub min_duration_sec: f64,
    /// Maximum total biphasic wave duration in seconds (default `1.5`).
    pub max_duration_sec: f64,
    /// Minimum refractory separation between consecutive K-complex troughs in seconds (default `1.0`).
    pub refractory_sec: f64,
}

impl Default for KComplexConfig {
    fn default() -> Self {
        Self {
            low_hz: 0.5,
            high_hz: 4.0,
            min_neg_peak_uv: 40.0,
            min_ptp_uv: 75.0,
            min_duration_sec: 0.5,
            max_duration_sec: 1.5,
            refractory_sec: 1.0,
        }
    }
}

/// A detected biphasic sleep K-complex event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KComplex {
    /// Sample index of the onset zero-crossing preceding the negative trough.
    pub start_idx: usize,
    /// Sample index of the sharp negative trough.
    pub neg_peak_idx: usize,
    /// Sample index of the subsequent positive deflection peak.
    pub pos_peak_idx: usize,
    /// Sample index of the offset zero-crossing following the positive peak.
    pub end_idx: usize,
    /// Negative trough amplitude (filtered, same unit as input).
    pub neg_amplitude: f64,
    /// Positive peak amplitude (filtered, same unit as input).
    pub pos_amplitude: f64,
    /// Peak-to-peak amplitude (`pos_amplitude - neg_amplitude`).
    pub peak_to_peak: f64,
    /// Total event duration in seconds (`(end_idx - start_idx) / sample_rate`).
    pub duration_sec: f64,
}

/// Detects biphasic K-complex events in a single-channel sleep EEG signal.
pub fn detect_k_complexes(
    samples: &[f64],
    sample_rate: f64,
    config: KComplexConfig,
) -> Result<Vec<KComplex>> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 16.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "K-complex detection requires sample_rate >= 16.0 Hz",
        });
    }
    if samples.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    if !(config.low_hz.is_finite()
        && config.high_hz.is_finite()
        && config.low_hz > 0.0
        && config.low_hz < config.high_hz
        && config.high_hz < sample_rate * 0.5)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "low_hz",
            reason: "bandpass cutoffs must satisfy 0 < low_hz < high_hz < Nyquist",
        });
    }
    if !config.min_neg_peak_uv.is_finite()
        || config.min_neg_peak_uv <= 0.0
        || !config.min_ptp_uv.is_finite()
        || config.min_ptp_uv <= 0.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "min_ptp_uv",
            reason: "amplitude thresholds must be finite and > 0.0",
        });
    }
    if !(config.min_duration_sec.is_finite()
        && config.max_duration_sec.is_finite()
        && config.min_duration_sec > 0.0
        && config.min_duration_sec < config.max_duration_sec)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "min_duration_sec",
            reason: "duration bounds must satisfy 0 < min_duration_sec < max_duration_sec",
        });
    }
    if !config.refractory_sec.is_finite() || config.refractory_sec <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "refractory_sec",
            reason: "refractory_sec must be finite and > 0.0",
        });
    }

    let bp = SosCascade::butterworth_bandpass(sample_rate, config.low_hz, config.high_hz, 2)?;
    let filtered = bp.filtfilt(samples)?;
    let n = filtered.len();

    let max_half_lookback = ((0.75 * sample_rate).round() as usize).max(1);
    let pos_min_offset = ((0.10 * sample_rate).round() as usize).max(1);
    let pos_max_offset = ((config.max_duration_sec * sample_rate).round() as usize).max(2);
    let refractory = ((config.refractory_sec * sample_rate).round() as usize).max(1);

    let mut events: Vec<KComplex> = Vec::new();

    for i in 1..(n - 1) {
        let neg_val = filtered[i];
        if neg_val > -config.min_neg_peak_uv
            || neg_val > filtered[i - 1]
            || neg_val >= filtered[i + 1]
        {
            continue;
        }

        // Find preceding zero-crossing onset
        let search_back = i.saturating_sub(max_half_lookback);
        let mut start_idx = search_back;
        for j in (search_back..i).rev() {
            if filtered[j] >= 0.0 {
                start_idx = j;
                break;
            }
        }

        // Find subsequent positive peak
        let pos_start = (i + pos_min_offset).min(n - 1);
        let pos_end = (i + pos_max_offset).min(n - 1);
        if pos_start >= pos_end {
            continue;
        }

        let mut pos_idx = pos_start;
        let mut pos_val = filtered[pos_start];
        for (offset, &v) in filtered[pos_start..=pos_end].iter().enumerate() {
            if v > pos_val {
                pos_val = v;
                pos_idx = pos_start + offset;
            }
        }

        if pos_val <= 0.0 {
            continue;
        }

        // Find offset zero-crossing after positive peak
        let offset_limit = (pos_idx + max_half_lookback).min(n - 1);
        let mut end_idx = offset_limit;
        for (offset, &v) in filtered[pos_idx..=offset_limit].iter().enumerate() {
            if v <= 0.0 {
                end_idx = pos_idx + offset;
                break;
            }
        }

        let ptp = pos_val - neg_val;
        let duration_sec = (end_idx - start_idx) as f64 / sample_rate;
        if ptp < config.min_ptp_uv
            || duration_sec < config.min_duration_sec
            || duration_sec > config.max_duration_sec
        {
            continue;
        }

        let candidate = KComplex {
            start_idx,
            neg_peak_idx: i,
            pos_peak_idx: pos_idx,
            end_idx,
            neg_amplitude: neg_val,
            pos_amplitude: pos_val,
            peak_to_peak: ptp,
            duration_sec,
        };

        if let Some(last) = events.last_mut() {
            if i.saturating_sub(last.neg_peak_idx) < refractory {
                if candidate.peak_to_peak > last.peak_to_peak {
                    *last = candidate;
                }
                continue;
            }
        }
        events.push(candidate);
    }

    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn detects_two_planted_k_complexes_in_sleep_eeg_epoch() {
        let fs = 100.0;
        let n = 2000; // 20 seconds
        let mut eeg: Vec<f64> = (0..n)
            .map(|i| 8.0 * (TAU * 9.5 * i as f64 / fs).sin())
            .collect();

        // Plant two classic biphasic K-complexes at t = 5.0 s and t = 13.0 s
        for &center_sec in &[5.0_f64, 13.0_f64] {
            for (i, sample) in eeg.iter_mut().enumerate() {
                let dt = i as f64 / fs - center_sec;
                let neg = -90.0 * (-0.5 * (dt / 0.12).powi(2)).exp();
                let pos = 65.0 * (-0.5 * ((dt - 0.35) / 0.16).powi(2)).exp();
                *sample += neg + pos;
            }
        }

        let detected = detect_k_complexes(&eeg, fs, KComplexConfig::default()).unwrap();
        assert_eq!(detected.len(), 2, "expected 2 K-complexes, got {:?}", detected);
        assert!((detected[0].neg_peak_idx as f64 / fs - 5.0).abs() < 0.15);
        assert!((detected[1].neg_peak_idx as f64 / fs - 13.0).abs() < 0.15);
        assert!(detected[0].peak_to_peak > 100.0);
    }

    #[test]
    fn rejects_invalid_sample_rate_or_config() {
        assert!(detect_k_complexes(&[0.0; 100], 8.0, KComplexConfig::default()).is_err());
        assert!(detect_k_complexes(
            &[0.0; 100],
            100.0,
            KComplexConfig {
                min_duration_sec: 2.0,
                max_duration_sec: 1.0,
                ..KComplexConfig::default()
            }
        )
        .is_err());
    }
}
