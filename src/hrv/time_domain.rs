//! Standard Task Force (1996) time-domain Heart Rate Variability (HRV) metrics.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::stats::{mean, std_dev};

/// Time-domain HRV summary computed from NN/RR intervals in milliseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeDomainHrv {
    /// Mean NN interval (ms).
    pub mean_nn_ms: f64,
    /// Mean heart rate (`60_000 / mean_nn_ms`, in BPM).
    pub mean_hr_bpm: f64,
    /// Standard deviation of NN intervals (ms, `ddof = 1`).
    pub sdnn_ms: f64,
    /// Root mean square of successive NN interval differences (ms).
    pub rmssd_ms: f64,
    /// Standard deviation of successive NN interval differences (ms, `ddof = 1`).
    pub sdsd_ms: f64,
    /// Number of successive NN interval pairs differing by more than 50 ms.
    pub nn50: usize,
    /// Percentage of successive NN interval pairs differing by more than 50 ms (`0..=100`).
    pub pnn50_pct: f64,
    /// Number of successive NN interval pairs differing by more than 20 ms.
    pub nn20: usize,
    /// Percentage of successive NN interval pairs differing by more than 20 ms (`0..=100`).
    pub pnn20_pct: f64,
}

/// Computes standard time-domain HRV metrics from a slice of RR/NN intervals (in milliseconds).
///
/// Requires at least 3 intervals so `SDSD` (standard deviation of ≥2 successive differences)
/// is well-defined, and all intervals must be strictly positive.
pub fn compute_time_domain_hrv(rr_ms: &[f64]) -> Result<TimeDomainHrv> {
    if rr_ms.len() < 3 {
        return Err(BiosignalError::InsufficientSamples {
            required: 3,
            actual: rr_ms.len(),
        });
    }
    validate_finite(rr_ms)?;
    if rr_ms.iter().any(|&x| x <= 0.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "rr_ms",
            reason: "all RR/NN intervals must be strictly positive (ms)",
        });
    }

    let mean_nn_ms = mean(rr_ms)?;
    let mean_hr_bpm = 60_000.0 / mean_nn_ms;
    let sdnn_ms = std_dev(rr_ms)?;

    let diffs: Vec<f64> = rr_ms.windows(2).map(|w| w[1] - w[0]).collect();
    let n_diffs = diffs.len();
    let rmssd_ms = (diffs.iter().map(|&d| d * d).sum::<f64>() / n_diffs as f64).sqrt();
    let sdsd_ms = std_dev(&diffs)?;

    let nn50 = diffs.iter().filter(|&&d| d.abs() > 50.0).count();
    let nn20 = diffs.iter().filter(|&&d| d.abs() > 20.0).count();
    let pnn50_pct = (nn50 as f64 / n_diffs as f64) * 100.0;
    let pnn20_pct = (nn20 as f64 / n_diffs as f64) * 100.0;

    Ok(TimeDomainHrv {
        mean_nn_ms,
        mean_hr_bpm,
        sdnn_ms,
        rmssd_ms,
        sdsd_ms,
        nn50,
        pnn50_pct,
        nn20,
        pnn20_pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_exact_time_domain_hrv_metrics() {
        // Successive diffs: +60, -60, +30, -30 -> nn50 = 2 (50%), nn20 = 4 (100%)
        let rr = [800.0, 860.0, 800.0, 830.0, 800.0];
        let hrv = compute_time_domain_hrv(&rr).unwrap();

        assert!((hrv.mean_nn_ms - 818.0).abs() < 1e-12);
        assert!((hrv.mean_hr_bpm - (60_000.0 / 818.0)).abs() < 1e-12);
        assert!((hrv.rmssd_ms - ((3600.0 + 3600.0 + 900.0 + 900.0) / 4.0_f64).sqrt()).abs() < 1e-12);
        assert_eq!(hrv.nn50, 2);
        assert!((hrv.pnn50_pct - 50.0).abs() < 1e-12);
        assert_eq!(hrv.nn20, 4);
        assert!((hrv.pnn20_pct - 100.0).abs() < 1e-12);
        assert!(hrv.sdnn_ms > 0.0);
        assert!(hrv.sdsd_ms > 0.0);
    }

    #[test]
    fn rejects_invalid_or_insufficient_rr_intervals() {
        assert!(compute_time_domain_hrv(&[800.0, 810.0]).is_err());
        assert!(compute_time_domain_hrv(&[800.0, 0.0, 810.0]).is_err());
        assert!(compute_time_domain_hrv(&[800.0, -50.0, 810.0]).is_err());
    }
}
