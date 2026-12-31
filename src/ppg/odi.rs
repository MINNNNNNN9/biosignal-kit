//! Pulse oximetry SpO2 Oxygen Desaturation Index (`ODI3`, `ODI4`) and hypoxic burden
//! metrics (`T90`, `T88`) for sleep-disordered breathing assessment.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Clinical severity tier based on Oxygen Desaturation Index (events per hour).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OdiSeverity {
    /// ODI < 5 events/hour.
    Normal,
    /// 5 <= ODI < 15 events/hour.
    Mild,
    /// 15 <= ODI < 30 events/hour.
    Moderate,
    /// ODI >= 30 events/hour.
    Severe,
}

impl OdiSeverity {
    fn from_odi(odi: f64) -> Self {
        if odi < 5.0 {
            Self::Normal
        } else if odi < 15.0 {
            Self::Mild
        } else if odi < 30.0 {
            Self::Moderate
        } else {
            Self::Severe
        }
    }
}

/// Configuration for SpO2 desaturation event detection and ODI computation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OdiConfig {
    /// Rolling lookback window for local SpO2 baseline estimation in seconds (default: `120.0`).
    pub baseline_window_secs: f64,
    /// Minimum duration of a qualifying desaturation event in seconds (default: `10.0`).
    pub min_duration_secs: f64,
    /// Lower physiological validity bound for SpO2 in percent (default: `50.0`).
    pub min_valid_spo2: f64,
    /// Upper physiological validity bound for SpO2 in percent (default: `100.0`).
    pub max_valid_spo2: f64,
}

impl Default for OdiConfig {
    fn default() -> Self {
        Self {
            baseline_window_secs: 120.0,
            min_duration_secs: 10.0,
            min_valid_spo2: 50.0,
            max_valid_spo2: 100.0,
        }
    }
}

/// A single detected SpO2 oxygen desaturation event.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DesaturationEvent {
    /// Sample index where SpO2 crossed below the desaturation threshold.
    pub start_idx: usize,
    /// Sample index of the minimum SpO2 (nadir) during the event.
    pub nadir_idx: usize,
    /// Sample index where SpO2 recovered above the recovery threshold (or recording ended).
    pub end_idx: usize,
    /// Event duration in seconds.
    pub duration_secs: f64,
    /// Local pre-event baseline SpO2 in percent.
    pub baseline_spo2: f64,
    /// Lowest SpO2 reached during the event in percent.
    pub nadir_spo2: f64,
    /// Maximum SpO2 drop (`baseline_spo2 - nadir_spo2`) in percentage points.
    pub drop_percent: f64,
}

/// Summary of SpO2 Oxygen Desaturation Index (`ODI3`, `ODI4`) and nocturnal oximetry metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct OdiSummary {
    /// Valid analyzed recording duration in hours.
    pub recording_hours: f64,
    /// Fraction of samples within `[min_valid_spo2, max_valid_spo2]` in `[0.0, 1.0]`.
    pub valid_sample_fraction: f64,
    /// Mean valid SpO2 in percent.
    pub mean_spo2: f64,
    /// Minimum valid SpO2 in percent.
    pub min_spo2: f64,
    /// Percentage of valid recording time spent with SpO2 < 90% (`T90`).
    pub t90_percent: f64,
    /// Percentage of valid recording time spent with SpO2 < 88% (`T88`).
    pub t88_percent: f64,
    /// Oxygen Desaturation Index for >= 3% drops (events per hour).
    pub odi3: f64,
    /// Oxygen Desaturation Index for >= 4% drops (events per hour).
    pub odi4: f64,
    /// All qualifying >= 3% desaturation events.
    pub events_3pct: Vec<DesaturationEvent>,
    /// All qualifying >= 4% desaturation events.
    pub events_4pct: Vec<DesaturationEvent>,
    /// Severity tier based on `odi3`.
    pub severity_odi3: OdiSeverity,
    /// Severity tier based on `odi4`.
    pub severity_odi4: OdiSeverity,
}

fn validate_odi_config(config: &OdiConfig) -> Result<()> {
    if !config.baseline_window_secs.is_finite() || config.baseline_window_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "baseline_window_secs",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.min_duration_secs.is_finite() || config.min_duration_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_duration_secs",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.min_valid_spo2.is_finite()
        || !config.max_valid_spo2.is_finite()
        || config.min_valid_spo2 < 0.0
        || config.max_valid_spo2 > 100.0
        || config.min_valid_spo2 >= config.max_valid_spo2
    {
        return Err(BiosignalError::InvalidParameter {
            name: "min_valid_spo2/max_valid_spo2",
            reason: "must satisfy 0.0 <= min_valid_spo2 < max_valid_spo2 <= 100.0",
        });
    }
    Ok(())
}

/// Computes local pre-event SpO2 baseline (95th percentile of valid samples in preceding window).
fn local_baseline(
    spo2: &[f64],
    valid: &[bool],
    idx: usize,
    win_samples: usize,
    fallback: f64,
) -> f64 {
    let start = idx.saturating_sub(win_samples);
    let mut vals: Vec<f64> = (start..=idx)
        .filter(|&k| valid[k])
        .map(|k| spo2[k])
        .collect();
    if vals.is_empty() {
        return fallback;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    let p_idx = ((vals.len() - 1) as f64 * 0.95).round() as usize;
    vals[p_idx]
}

fn detect_desaturations(
    spo2: &[f64],
    valid: &[bool],
    sample_rate: f64,
    drop_threshold: f64,
    min_duration_secs: f64,
    baseline_win_samples: usize,
    global_baseline: f64,
) -> Vec<DesaturationEvent> {
    let mut events = Vec::new();
    let n = spo2.len();
    let mut i = 0usize;

    while i < n {
        if !valid[i] {
            i += 1;
            continue;
        }
        let base = local_baseline(spo2, valid, i, baseline_win_samples, global_baseline);
        if base - spo2[i] >= drop_threshold {
            let start_idx = i;
            let mut nadir_idx = i;
            let mut nadir_val = spo2[i];
            let recovery_level = base - 0.5 * drop_threshold;

            let mut j = i + 1;
            while j < n {
                if valid[j] {
                    if spo2[j] < nadir_val {
                        nadir_val = spo2[j];
                        nadir_idx = j;
                    }
                    // Event ends once SpO2 recovers halfway back toward baseline (or >= 1% above nadir & near baseline)
                    if spo2[j] >= recovery_level {
                        break;
                    }
                }
                j += 1;
            }
            let end_idx = j.min(n - 1);
            let duration_secs = (end_idx - start_idx + 1) as f64 / sample_rate;
            let drop_percent = base - nadir_val;
            if duration_secs >= min_duration_secs && drop_percent >= drop_threshold {
                events.push(DesaturationEvent {
                    start_idx,
                    nadir_idx,
                    end_idx,
                    duration_secs,
                    baseline_spo2: base,
                    nadir_spo2: nadir_val,
                    drop_percent,
                });
            }
            i = end_idx + 1;
        } else {
            i += 1;
        }
    }

    events
}

/// Computes Oxygen Desaturation Index (`ODI3`, `ODI4`), desaturation event lists,
/// and hypoxic burden (`T90`, `T88`) from a uniformly sampled SpO2 time series (in `%`).
pub fn compute_spo2_odi(
    spo2: &[f64],
    sample_rate: f64,
    config: &OdiConfig,
) -> Result<OdiSummary> {
    validate_sample_rate(sample_rate)?;
    validate_odi_config(config)?;
    if spo2.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: spo2.len(),
        });
    }
    validate_finite(spo2)?;

    let valid: Vec<bool> = spo2
        .iter()
        .map(|&v| v >= config.min_valid_spo2 && v <= config.max_valid_spo2)
        .collect();
    let valid_vals: Vec<f64> = spo2
        .iter()
        .zip(valid.iter())
        .filter_map(|(&v, &ok)| if ok { Some(v) } else { None })
        .collect();

    if valid_vals.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "spo2",
            reason: "no SpO2 samples fell within [min_valid_spo2, max_valid_spo2]",
        });
    }

    let valid_count = valid_vals.len();
    let valid_sample_fraction = valid_count as f64 / spo2.len() as f64;
    let recording_hours = (valid_count as f64 / sample_rate) / 3600.0;
    let mean_spo2 = valid_vals.iter().sum::<f64>() / valid_count as f64;
    let min_spo2 = valid_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let t90_count = valid_vals.iter().filter(|&&v| v < 90.0).count();
    let t88_count = valid_vals.iter().filter(|&&v| v < 88.0).count();
    let t90_percent = 100.0 * t90_count as f64 / valid_count as f64;
    let t88_percent = 100.0 * t88_count as f64 / valid_count as f64;

    let mut sorted_valid = valid_vals;
    sorted_valid.sort_by(|a, b| a.total_cmp(b));
    let global_baseline = sorted_valid[((sorted_valid.len() - 1) as f64 * 0.95).round() as usize];

    let baseline_win_samples = ((config.baseline_window_secs * sample_rate).round() as usize).max(1);
    let events_3pct = detect_desaturations(
        spo2,
        &valid,
        sample_rate,
        3.0,
        config.min_duration_secs,
        baseline_win_samples,
        global_baseline,
    );
    let events_4pct = detect_desaturations(
        spo2,
        &valid,
        sample_rate,
        4.0,
        config.min_duration_secs,
        baseline_win_samples,
        global_baseline,
    );

    let odi3 = if recording_hours > 0.0 {
        events_3pct.len() as f64 / recording_hours
    } else {
        0.0
    };
    let odi4 = if recording_hours > 0.0 {
        events_4pct.len() as f64 / recording_hours
    } else {
        0.0
    };

    Ok(OdiSummary {
        recording_hours,
        valid_sample_fraction,
        mean_spo2,
        min_spo2,
        t90_percent,
        t88_percent,
        odi3,
        odi4,
        events_3pct,
        events_4pct,
        severity_odi3: OdiSeverity::from_odi(odi3),
        severity_odi4: OdiSeverity::from_odi(odi4),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_odi3_and_odi4_events_and_t90_accurately() {
        // 1-hour (3600 s) SpO2 trace at 1 Hz, baseline 97%:
        // - 10 events with 3.5% drop (97% -> 93.5%) for 20 s -> counted in ODI3 only
        // - 8 events with 8.0% drop (97% -> 89.0%) for 20 s -> counted in both ODI3 & ODI4, and T90
        let mut spo2 = vec![97.0; 3600];

        for k in 0..10 {
            let start = 150 + k * 160;
            for v in &mut spo2[start..start + 20] {
                *v = 93.5;
            }
        }
        for k in 0..8 {
            let start = 1900 + k * 180;
            for v in &mut spo2[start..start + 20] {
                *v = 89.0;
            }
        }

        let summary = compute_spo2_odi(&spo2, 1.0, &OdiConfig::default()).unwrap();
        assert_eq!(summary.events_3pct.len(), 18);
        assert_eq!(summary.events_4pct.len(), 8);
        assert!((summary.odi3 - 18.0).abs() < 1e-9);
        assert!((summary.odi4 - 8.0).abs() < 1e-9);
        assert_eq!(summary.severity_odi3, OdiSeverity::Moderate);
        assert_eq!(summary.severity_odi4, OdiSeverity::Mild);
        // 8 * 20 = 160 s out of 3600 s below 90% -> 4.444%
        assert!((summary.t90_percent - (160.0 / 36.0)).abs() < 1e-6);
        assert!((summary.t88_percent).abs() < 1e-9);
    }

    #[test]
    fn ignores_brief_dips_shorter_than_min_duration_and_invalid_artifacts() {
        let mut spo2 = vec![98.0; 600];
        // Brief 4-second artifact dip (should not trigger 10s event)
        for v in &mut spo2[100..104] {
            *v = 91.0;
        }
        // Out-of-range sensor dropout (0%) should be excluded from valid stats
        for v in &mut spo2[300..310] {
            *v = 0.0;
        }
        let summary = compute_spo2_odi(&spo2, 1.0, &OdiConfig::default()).unwrap();
        assert_eq!(summary.events_3pct.len(), 0);
        assert_eq!(summary.events_4pct.len(), 0);
        assert_eq!(summary.severity_odi3, OdiSeverity::Normal);
        assert!(summary.valid_sample_fraction < 1.0);
    }

    #[test]
    fn rejects_invalid_odi_inputs() {
        assert!(compute_spo2_odi(&[98.0], 1.0, &OdiConfig::default()).is_err());
        assert!(compute_spo2_odi(&[0.0; 20], 1.0, &OdiConfig::default()).is_err());
        assert!(compute_spo2_odi(&[98.0; 20], 0.0, &OdiConfig::default()).is_err());
    }
}
