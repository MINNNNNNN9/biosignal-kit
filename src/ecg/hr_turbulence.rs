//! Heart Rate Turbulence (HRT) analysis: Turbulence Onset (`TO`) and Turbulence
//! Slope (`TS`) following ventricular premature complexes (Schmidt et al., 1999).

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Configuration for PVC candidate screening and HRT computation.
#[derive(Debug, Clone, PartialEq)]
pub struct HrtConfig {
    /// Maximum coupling-interval ratio relative to preceding sinus mean to flag a PVC (default `0.80`).
    pub prematurity_ratio: f64,
    /// Minimum compensatory-pause ratio relative to preceding sinus mean (default `1.15`).
    pub compensatory_ratio: f64,
    /// Number of preceding sinus intervals used for baseline (must be >= 2, default `2`).
    pub pre_beats: usize,
    /// Number of post-pause sinus intervals evaluated for Turbulence Slope (must be >= 5, default `15`).
    pub post_beats: usize,
    /// Window length (number of consecutive RR intervals) for OLS slope estimation (default `5`).
    pub slope_window: usize,
}

impl Default for HrtConfig {
    fn default() -> Self {
        Self {
            prematurity_ratio: 0.80,
            compensatory_ratio: 1.15,
            pre_beats: 2,
            post_beats: 15,
            slope_window: 5,
        }
    }
}

/// Heart Rate Turbulence metrics for a single qualifying PVC event.
#[derive(Debug, Clone, PartialEq)]
pub struct HrtMeasurement {
    /// Index of the premature coupling RR interval in the input `rr_ms` slice.
    pub pvc_index: usize,
    /// Premature coupling interval duration in milliseconds.
    pub coupling_rr_ms: f64,
    /// Compensatory pause interval duration in milliseconds.
    pub compensatory_rr_ms: f64,
    /// Turbulence Onset (`TO`) in percent; `< 0%` indicates normal post-PVC acceleration.
    pub turbulence_onset_pct: f64,
    /// Turbulence Slope (`TS`) in ms per RR interval; `> 2.5 ms/RR` indicates normal deceleration.
    pub turbulence_slope_ms_per_rr: f64,
    /// Offset (0-based within post-pause beats) where maximum 5-beat slope occurred.
    pub max_slope_start_offset: usize,
}

/// Aggregate Heart Rate Turbulence summary across all qualifying PVC events in a recording.
#[derive(Debug, Clone, PartialEq)]
pub struct HrtSummary {
    /// Individual qualifying PVC measurements.
    pub events: Vec<HrtMeasurement>,
    /// Mean Turbulence Onset (`TO`, %) across events (`None` if no qualifying PVCs).
    pub mean_to_pct: Option<f64>,
    /// Mean Turbulence Slope (`TS`, ms/RR) across events (`None` if no qualifying PVCs).
    pub mean_ts_ms_per_rr: Option<f64>,
    /// Standard clinical risk category (`0`: both normal, `1`: one abnormal, `2`: both abnormal).
    pub hrt_category: Option<u8>,
}

/// Fits the OLS slope `dy/dx` for `y` indexed at `x = 0, 1, ..., n-1`.
fn ols_unit_step_slope(y: &[f64]) -> f64 {
    let n = y.len() as f64;
    let x_mean = 0.5 * (n - 1.0);
    let y_mean = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &yi) in y.iter().enumerate() {
        let dx = i as f64 - x_mean;
        num += dx * (yi - y_mean);
        den += dx * dx;
    }
    if den > 0.0 {
        num / den
    } else {
        0.0
    }
}

/// Detects qualifying premature ventricular contraction (PVC) patterns in an RR-interval
/// series (in ms) and computes Turbulence Onset (`TO`) and Turbulence Slope (`TS`).
pub fn compute_heart_rate_turbulence(rr_ms: &[f64], config: &HrtConfig) -> Result<HrtSummary> {
    if rr_ms.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(rr_ms)?;
    if rr_ms.iter().any(|&v| v <= 0.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "rr_ms",
            reason: "all RR intervals must be strictly positive",
        });
    }
    if !config.prematurity_ratio.is_finite()
        || config.prematurity_ratio <= 0.0
        || config.prematurity_ratio >= 1.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "prematurity_ratio",
            reason: "must be in (0.0, 1.0)",
        });
    }
    if !config.compensatory_ratio.is_finite() || config.compensatory_ratio <= 1.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "compensatory_ratio",
            reason: "must be > 1.0",
        });
    }
    if config.pre_beats < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "pre_beats",
            reason: "must be >= 2 for Turbulence Onset calculation",
        });
    }
    if config.slope_window < 2 || config.post_beats < config.slope_window {
        return Err(BiosignalError::InvalidParameter {
            name: "post_beats",
            reason: "must be >= slope_window (and slope_window >= 2)",
        });
    }

    let min_len = config.pre_beats + 2 + config.post_beats;
    if rr_ms.len() < min_len {
        return Err(BiosignalError::InsufficientSamples {
            required: min_len,
            actual: rr_ms.len(),
        });
    }

    let mut events = Vec::new();
    let mut i = config.pre_beats;
    let last_candidate = rr_ms.len() - 2 - config.post_beats;

    while i <= last_candidate {
        let pre_slice = &rr_ms[(i - config.pre_beats)..i];
        let pre_mean = pre_slice.iter().sum::<f64>() / pre_slice.len() as f64;
        let coupling = rr_ms[i];
        let pause = rr_ms[i + 1];

        if coupling <= config.prematurity_ratio * pre_mean
            && pause >= config.compensatory_ratio * pre_mean
        {
            let rr_m2 = rr_ms[i - 2];
            let rr_m1 = rr_ms[i - 1];
            let post_start = i + 2;
            let post_slice = &rr_ms[post_start..(post_start + config.post_beats)];

            // Standard Schmidt et al. (1999) Turbulence Onset (%)
            let rr_p1 = post_slice[0];
            let rr_p2 = post_slice[1];
            let turbulence_onset_pct =
                100.0 * ((rr_p1 + rr_p2) - (rr_m2 + rr_m1)) / (rr_m2 + rr_m1);

            // Standard Turbulence Slope: maximum positive slope over any `slope_window` consecutive post beats
            let mut max_slope = f64::NEG_INFINITY;
            let mut max_offset = 0usize;
            for (offset, window) in post_slice.windows(config.slope_window).enumerate() {
                let slope = ols_unit_step_slope(window);
                if slope > max_slope {
                    max_slope = slope;
                    max_offset = offset;
                }
            }

            events.push(HrtMeasurement {
                pvc_index: i,
                coupling_rr_ms: coupling,
                compensatory_rr_ms: pause,
                turbulence_onset_pct,
                turbulence_slope_ms_per_rr: max_slope,
                max_slope_start_offset: max_offset,
            });

            // Skip past the post-PVC tachogram to avoid overlapping windows.
            i += 2 + config.post_beats;
        } else {
            i += 1;
        }
    }

    if events.is_empty() {
        return Ok(HrtSummary {
            events,
            mean_to_pct: None,
            mean_ts_ms_per_rr: None,
            hrt_category: None,
        });
    }

    let n = events.len() as f64;
    let mean_to = events.iter().map(|e| e.turbulence_onset_pct).sum::<f64>() / n;
    let mean_ts = events
        .iter()
        .map(|e| e.turbulence_slope_ms_per_rr)
        .sum::<f64>()
        / n;

    let to_abnormal = mean_to >= 0.0;
    let ts_abnormal = mean_ts <= 2.5;
    let hrt_category = match (to_abnormal, ts_abnormal) {
        (false, false) => 0,
        (true, false) | (false, true) => 1,
        (true, true) => 2,
    };

    Ok(HrtSummary {
        events,
        mean_to_pct: Some(mean_to),
        mean_ts_ms_per_rr: Some(mean_ts),
        hrt_category: Some(hrt_category),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_normal_hrt_category_0_on_healthy_post_pvc_tachogram() {
        // Baseline 800 ms, PVC coupling 560 ms (0.70), pause 1040 ms (1.30),
        // followed by early acceleration (740, 750 ms -> TO = -6.875%) and
        // steady deceleration (+12 ms/beat -> TS = 12.0 ms/RR).
        let mut rr = vec![800.0; 5];
        rr.push(560.0);
        rr.push(1040.0);
        for k in 0..15 {
            rr.push(740.0 + (k as f64) * 12.0);
        }
        rr.extend([800.0; 5]);

        let summary = compute_heart_rate_turbulence(&rr, &HrtConfig::default()).unwrap();
        assert_eq!(summary.events.len(), 1);
        assert_eq!(summary.events[0].pvc_index, 5);
        assert!((summary.mean_to_pct.unwrap() - (-6.75)).abs() < 0.01);
        assert!((summary.mean_ts_ms_per_rr.unwrap() - 12.0).abs() < 1e-9);
        assert_eq!(summary.hrt_category, Some(0));
    }

    #[test]
    fn classifies_blunted_turbulence_as_category_2() {
        let mut rr = vec![800.0; 4];
        rr.push(580.0);
        rr.push(1020.0);
        // Flat / slightly slower post-PVC response: TO > 0%, TS = 0.0 ms/RR
        rr.extend([820.0; 15]);

        let summary = compute_heart_rate_turbulence(&rr, &HrtConfig::default()).unwrap();
        assert_eq!(summary.events.len(), 1);
        assert!(summary.mean_to_pct.unwrap() > 0.0);
        assert!(summary.mean_ts_ms_per_rr.unwrap().abs() < 1e-9);
        assert_eq!(summary.hrt_category, Some(2));
    }

    #[test]
    fn returns_empty_summary_for_regular_sinus_rhythm() {
        let rr = vec![800.0; 30];
        let summary = compute_heart_rate_turbulence(&rr, &HrtConfig::default()).unwrap();
        assert!(summary.events.is_empty());
        assert_eq!(summary.hrt_category, None);
    }
}
