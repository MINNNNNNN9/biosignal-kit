//! Sleep-disordered breathing detection: apnea and hypopnea events and Apnea-Hypopnea Index (AHI).

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};

/// Classification of a detected respiratory airflow/effort reduction event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApneaEventKind {
    /// Near-complete cessation of airflow (default >= 90% drop for >= 10 s).
    Apnea,
    /// Partial reduction of airflow (default >= 30% drop for >= 10 s).
    Hypopnea,
}

/// Configuration for amplitude-envelope apnea and hypopnea detection.
#[derive(Debug, Clone, PartialEq)]
pub struct ApneaConfig {
    /// Minimum event duration in seconds (AASM standard: 10.0 s).
    pub min_duration_secs: f64,
    /// Fractional amplitude reduction threshold for apnea (`0.90` = 90% drop).
    pub apnea_drop_fraction: f64,
    /// Fractional amplitude reduction threshold for hypopnea (`0.30` = 30% drop).
    pub hypopnea_drop_fraction: f64,
    /// Sliding RMS envelope window in seconds (default `2.0`).
    pub envelope_window_secs: f64,
    /// Local baseline reference window in seconds (default `120.0`).
    pub baseline_window_secs: f64,
}

impl Default for ApneaConfig {
    fn default() -> Self {
        Self {
            min_duration_secs: 10.0,
            apnea_drop_fraction: 0.90,
            hypopnea_drop_fraction: 0.30,
            envelope_window_secs: 2.0,
            baseline_window_secs: 120.0,
        }
    }
}

/// A single detected apnea or hypopnea episode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApneaEvent {
    /// Event classification (`Apnea` or `Hypopnea`).
    pub kind: ApneaEventKind,
    /// Event onset sample index (inclusive).
    pub start_idx: usize,
    /// Event offset sample index (exclusive).
    pub end_idx: usize,
    /// Event duration in seconds.
    pub duration_secs: f64,
    /// Peak fractional amplitude reduction observed during the event (`0.0..=1.0`).
    pub max_drop_fraction: f64,
}

/// Aggregate apnea/hypopnea detection summary across a respiratory recording.
#[derive(Debug, Clone, PartialEq)]
pub struct ApneaSummary {
    /// Chronologically ordered detected events.
    pub events: Vec<ApneaEvent>,
    /// Number of apnea events.
    pub apnea_count: usize,
    /// Number of hypopnea events.
    pub hypopnea_count: usize,
    /// Total analyzed recording duration in seconds.
    pub total_duration_secs: f64,
    /// Apnea-Hypopnea Index (events per hour of recording).
    pub ahi_events_per_hour: f64,
}

fn validate_config(config: &ApneaConfig) -> Result<()> {
    if !config.min_duration_secs.is_finite() || config.min_duration_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_duration_secs",
            reason: "must be finite and > 0",
        });
    }
    if !config.hypopnea_drop_fraction.is_finite()
        || config.hypopnea_drop_fraction <= 0.0
        || config.hypopnea_drop_fraction >= 1.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "hypopnea_drop_fraction",
            reason: "must be in (0, 1)",
        });
    }
    if !config.apnea_drop_fraction.is_finite()
        || config.apnea_drop_fraction <= config.hypopnea_drop_fraction
        || config.apnea_drop_fraction > 1.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "apnea_drop_fraction",
            reason: "must be in (hypopnea_drop_fraction, 1]",
        });
    }
    if !config.envelope_window_secs.is_finite() || config.envelope_window_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "envelope_window_secs",
            reason: "must be finite and > 0",
        });
    }
    if !config.baseline_window_secs.is_finite() || config.baseline_window_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "baseline_window_secs",
            reason: "must be finite and > 0",
        });
    }
    Ok(())
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn sliding_rms_envelope(samples: &[f64], half_win: usize) -> Vec<f64> {
    let n = samples.len();
    let mut prefix = vec![0.0; n + 1];
    for (i, &x) in samples.iter().enumerate() {
        prefix[i + 1] = prefix[i] + x * x;
    }
    let mut env = vec![0.0; n];
    for (i, slot) in env.iter_mut().enumerate() {
        let start = i.saturating_sub(half_win);
        let end = (i + half_win + 1).min(n);
        let mean_sq = (prefix[end] - prefix[start]) / (end - start) as f64;
        *slot = mean_sq.max(0.0).sqrt();
    }
    env
}

/// Detects apnea and hypopnea events from a respiratory airflow or effort signal.
pub fn detect_apnea_hypopnea(
    samples: &[f64],
    sample_rate: f64,
    config: &ApneaConfig,
) -> Result<ApneaSummary> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 4.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "apnea detection requires sample_rate >= 4.0 Hz",
        });
    }
    validate_config(config)?;
    validate_finite(samples)?;

    let min_samples = (config.min_duration_secs * sample_rate).ceil() as usize;
    if samples.len() < min_samples.max(16) {
        return Err(BiosignalError::InsufficientSamples {
            required: min_samples.max(16),
            actual: samples.len(),
        });
    }

    let high_cut = 1.0_f64.min(sample_rate * 0.4);
    let bp = SosCascade::butterworth_bandpass(sample_rate, 0.05, high_cut, 2)?;
    let filtered = bp.filtfilt(samples)?;

    let half_win = ((0.5 * config.envelope_window_secs * sample_rate).round() as usize).max(1);
    let env = sliding_rms_envelope(&filtered, half_win);

    // Downsample envelope to 1 Hz blocks to compute a robust local 75th-percentile baseline.
    let step = (sample_rate.round() as usize).max(1);
    let sec_env: Vec<f64> = env
        .chunks(step)
        .map(|chunk| chunk.iter().sum::<f64>() / chunk.len() as f64)
        .collect();

    let half_base_secs = ((0.5 * config.baseline_window_secs).round() as usize).max(1);
    let mut sec_baseline = vec![0.0; sec_env.len()];
    let mut scratch = Vec::with_capacity(2 * half_base_secs + 1);
    for (s, slot) in sec_baseline.iter_mut().enumerate() {
        let start = s.saturating_sub(half_base_secs);
        let end = (s + half_base_secs + 1).min(sec_env.len());
        scratch.clear();
        scratch.extend_from_slice(&sec_env[start..end]);
        scratch.sort_by(|a, b| a.total_cmp(b));
        *slot = percentile_sorted(&scratch, 75.0);
    }

    let mut events = Vec::new();
    let mut in_event = false;
    let mut start_idx = 0usize;
    let mut max_drop = 0.0_f64;

    for (i, &e) in env.iter().enumerate() {
        let sec_idx = (i / step).min(sec_baseline.len() - 1);
        let base = sec_baseline[sec_idx];
        let drop = if base > 1e-12 {
            (1.0 - e / base).clamp(0.0, 1.0)
        } else {
            0.0
        };

        if drop >= config.hypopnea_drop_fraction {
            if !in_event {
                in_event = true;
                start_idx = i;
                max_drop = drop;
            } else if drop > max_drop {
                max_drop = drop;
            }
        } else if in_event {
            let len = i - start_idx;
            if len >= min_samples {
                let kind = if max_drop >= config.apnea_drop_fraction {
                    ApneaEventKind::Apnea
                } else {
                    ApneaEventKind::Hypopnea
                };
                events.push(ApneaEvent {
                    kind,
                    start_idx,
                    end_idx: i,
                    duration_secs: len as f64 / sample_rate,
                    max_drop_fraction: max_drop,
                });
            }
            in_event = false;
            max_drop = 0.0;
        }
    }

    if in_event {
        let len = env.len() - start_idx;
        if len >= min_samples {
            let kind = if max_drop >= config.apnea_drop_fraction {
                ApneaEventKind::Apnea
            } else {
                ApneaEventKind::Hypopnea
            };
            events.push(ApneaEvent {
                kind,
                start_idx,
                end_idx: env.len(),
                duration_secs: len as f64 / sample_rate,
                max_drop_fraction: max_drop,
            });
        }
    }

    let apnea_count = events
        .iter()
        .filter(|e| e.kind == ApneaEventKind::Apnea)
        .count();
    let hypopnea_count = events
        .iter()
        .filter(|e| e.kind == ApneaEventKind::Hypopnea)
        .count();
    let total_duration_secs = samples.len() as f64 / sample_rate;
    let ahi_events_per_hour = events.len() as f64 / (total_duration_secs / 3600.0);

    Ok(ApneaSummary {
        events,
        apnea_count,
        hypopnea_count,
        total_duration_secs,
        ahi_events_per_hour,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn detects_synthetic_apnea_and_hypopnea_and_computes_ahi() {
        let fs = 20.0;
        let duration_secs = 180.0;
        let n = (fs * duration_secs) as usize;
        let mut signal = vec![0.0; n];

        for (i, slot) in signal.iter_mut().enumerate() {
            let t = i as f64 / fs;
            let amp = if (40.0..56.0).contains(&t) {
                0.02 // 16 s apnea (~98% drop)
            } else if (110.0..128.0).contains(&t) {
                0.45 // 18 s hypopnea (~55% drop)
            } else {
                1.0
            };
            *slot = amp * (TAU * 0.25 * t).sin();
        }

        let summary = detect_apnea_hypopnea(&signal, fs, &ApneaConfig::default()).unwrap();
        assert_eq!(summary.apnea_count, 1, "events: {:?}", summary.events);
        assert_eq!(summary.hypopnea_count, 1, "events: {:?}", summary.events);
        assert!((summary.ahi_events_per_hour - 40.0).abs() < 1e-6);
        assert_eq!(summary.events[0].kind, ApneaEventKind::Apnea);
        assert_eq!(summary.events[1].kind, ApneaEventKind::Hypopnea);
        assert!(summary.events[0].duration_secs >= 10.0);
        assert!(summary.events[1].duration_secs >= 10.0);
    }

    #[test]
    fn reports_zero_events_on_steady_breathing() {
        let fs = 20.0;
        let n = (fs * 60.0) as usize;
        let signal: Vec<f64> = (0..n)
            .map(|i| (TAU * 0.25 * (i as f64 / fs)).sin())
            .collect();
        let summary = detect_apnea_hypopnea(&signal, fs, &ApneaConfig::default()).unwrap();
        assert_eq!(summary.events.len(), 0);
        assert_eq!(summary.ahi_events_per_hour, 0.0);
    }

    #[test]
    fn rejects_invalid_thresholds_and_low_sample_rate() {
        let bad_cfg = ApneaConfig {
            apnea_drop_fraction: 0.2,
            hypopnea_drop_fraction: 0.5,
            ..ApneaConfig::default()
        };
        assert!(detect_apnea_hypopnea(&[0.0; 400], 20.0, &bad_cfg).is_err());
        assert!(detect_apnea_hypopnea(&[0.0; 400], 2.0, &ApneaConfig::default()).is_err());
    }
}
