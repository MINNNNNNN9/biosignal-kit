//! Ectopic beat and artifact RR interval cleaning (physiological range + Malik rule + linear interpolation).

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Configuration for RR-to-NN interval artifact cleaning.
#[derive(Debug, Clone, Copy)]
pub struct RrCleanConfig {
    /// Minimum physiologically plausible RR interval in ms (default `300.0` ms = 200 BPM).
    pub min_rr_ms: f64,
    /// Maximum physiologically plausible RR interval in ms (default `2000.0` ms = 30 BPM).
    pub max_rr_ms: f64,
    /// Maximum allowed relative beat-to-beat change under the Malik rule (default `0.20` = 20%).
    pub malik_threshold: f64,
}

impl Default for RrCleanConfig {
    fn default() -> Self {
        Self {
            min_rr_ms: 300.0,
            max_rr_ms: 2000.0,
            malik_threshold: 0.20,
        }
    }
}

/// Cleaned NN interval series with artifact diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanedRr {
    /// Artifact-corrected NN intervals (ms).
    pub nn_ms: Vec<f64>,
    /// Indices of intervals flagged as ectopic or artifactual and replaced.
    pub artifact_indices: Vec<usize>,
    /// Fraction of intervals replaced (`0.0..=1.0`).
    pub artifact_ratio: f64,
}

/// Cleans an RR interval series (ms) into NN intervals by flagging out-of-range and
/// Malik-rule ectopic beats, then linearly interpolating replacements from adjacent valid beats.
pub fn clean_rr_intervals(rr_ms: &[f64], config: &RrCleanConfig) -> Result<CleanedRr> {
    if rr_ms.len() < 3 {
        return Err(BiosignalError::InsufficientSamples {
            required: 3,
            actual: rr_ms.len(),
        });
    }
    validate_finite(rr_ms)?;
    if !config.min_rr_ms.is_finite()
        || !config.max_rr_ms.is_finite()
        || config.min_rr_ms <= 0.0
        || config.min_rr_ms >= config.max_rr_ms
    {
        return Err(BiosignalError::InvalidParameter {
            name: "rr_bounds",
            reason: "must satisfy 0.0 < min_rr_ms < max_rr_ms",
        });
    }
    if !config.malik_threshold.is_finite() || config.malik_threshold <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "malik_threshold",
            reason: "must be finite and > 0.0",
        });
    }

    let n = rr_ms.len();
    let mut is_valid = vec![true; n];

    // Pass 1: absolute physiological range check.
    for (i, &rr) in rr_ms.iter().enumerate() {
        if rr < config.min_rr_ms || rr > config.max_rr_ms {
            is_valid[i] = false;
        }
    }

    // Pass 2: Malik relative beat-to-beat jump check against last valid RR interval.
    let mut last_valid_rr: Option<f64> = None;
    for i in 0..n {
        if !is_valid[i] {
            continue;
        }
        if let Some(prev) = last_valid_rr {
            let rel_change = (rr_ms[i] - prev).abs() / prev;
            if rel_change > config.malik_threshold {
                is_valid[i] = false;
                continue;
            }
        }
        last_valid_rr = Some(rr_ms[i]);
    }

    let valid_indices: Vec<usize> = is_valid
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| if ok { Some(i) } else { None })
        .collect();
    if valid_indices.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "rr_ms",
            reason: "no physiologically valid RR intervals remain after filtering",
        });
    }

    let mut nn_ms = rr_ms.to_vec();
    let mut artifact_indices = Vec::new();

    for (i, &ok) in is_valid.iter().enumerate() {
        if ok {
            continue;
        }
        artifact_indices.push(i);
        // Find nearest valid indices on the left and right.
        let left = valid_indices.iter().rev().find(|&&v| v < i).copied();
        let right = valid_indices.iter().find(|&&v| v > i).copied();
        nn_ms[i] = match (left, right) {
            (Some(l), Some(r)) => {
                let frac = (i - l) as f64 / (r - l) as f64;
                rr_ms[l] + frac * (rr_ms[r] - rr_ms[l])
            }
            (Some(l), None) => rr_ms[l],
            (None, Some(r)) => rr_ms[r],
            (None, None) => unreachable!(),
        };
    }

    let artifact_ratio = artifact_indices.len() as f64 / n as f64;
    Ok(CleanedRr {
        nn_ms,
        artifact_indices,
        artifact_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn removes_ectopic_pvc_and_missed_beat_via_linear_interpolation() {
        // Normal ~800 ms sinus rhythm with a premature 480 ms PVC at idx 3 and missed-beat 1600 ms at idx 6.
        let rr = [800.0, 810.0, 800.0, 480.0, 820.0, 810.0, 1600.0, 800.0, 810.0];
        let cleaned = clean_rr_intervals(&rr, &RrCleanConfig::default()).unwrap();

        assert_eq!(cleaned.artifact_indices, vec![3, 6]);
        assert!((cleaned.nn_ms[3] - 810.0).abs() < 1e-12);
        assert!((cleaned.nn_ms[6] - 805.0).abs() < 1e-12);
        assert!((cleaned.artifact_ratio - (2.0 / 9.0)).abs() < 1e-12);
    }

    #[test]
    fn clean_sinus_rhythm_has_zero_artifacts() {
        let rr = [800.0, 820.0, 810.0, 830.0, 815.0];
        let cleaned = clean_rr_intervals(&rr, &RrCleanConfig::default()).unwrap();
        assert!(cleaned.artifact_indices.is_empty());
        assert_eq!(cleaned.nn_ms, rr);
    }
}
