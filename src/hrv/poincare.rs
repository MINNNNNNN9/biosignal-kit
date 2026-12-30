//! Poincaré plot nonlinear HRV metrics (SD1, SD2, SD1/SD2, ellipse area, CSI, CVI).

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::stats::variance;

/// Nonlinear Poincaré plot metrics computed from successive RR/NN interval pairs `(RR_i, RR_{i+1})`.
#[derive(Debug, Clone, PartialEq)]
pub struct PoincareHrv {
    /// Short-term variability perpendicular to the line of identity (ms).
    pub sd1_ms: f64,
    /// Long-term variability along the line of identity (ms).
    pub sd2_ms: f64,
    /// Ratio `SD1 / SD2`, or `None` if `sd2_ms` is zero.
    pub sd1_sd2_ratio: Option<f64>,
    /// Area of the fitted Poincaré ellipse (`pi * SD1 * SD2`, in ms^2).
    pub ellipse_area_ms2: f64,
    /// Cardiac Sympathetic Index (`SD2 / SD1`), or `None` if `sd1_ms` is zero.
    pub csi: Option<f64>,
    /// Cardiac Vagal Index (`log10(16 * SD1 * SD2)`), or `None` if `SD1 * SD2 <= 0`.
    pub cvi: Option<f64>,
}

/// Computes Poincaré plot HRV indices from RR/NN intervals (in milliseconds).
///
/// Uses the exact algebraic identities:
/// - `SD1 = sqrt(0.5 * Var(RR_{i+1} - RR_i))`
/// - `SD2 = sqrt(0.5 * Var(RR_{i+1} + RR_i))`
pub fn compute_poincare_hrv(rr_ms: &[f64]) -> Result<PoincareHrv> {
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

    let diffs: Vec<f64> = rr_ms.windows(2).map(|w| w[1] - w[0]).collect();
    let sums: Vec<f64> = rr_ms.windows(2).map(|w| w[1] + w[0]).collect();

    let sd1_ms = (0.5 * variance(&diffs)?).sqrt();
    let sd2_ms = (0.5 * variance(&sums)?).sqrt();

    let sd1_sd2_ratio = if sd2_ms > 1e-15 {
        Some(sd1_ms / sd2_ms)
    } else {
        None
    };
    let ellipse_area_ms2 = PI * sd1_ms * sd2_ms;
    let csi = if sd1_ms > 1e-15 {
        Some(sd2_ms / sd1_ms)
    } else {
        None
    };
    let product = sd1_ms * sd2_ms;
    let cvi = if product > 1e-15 {
        Some((16.0 * product).log10())
    } else {
        None
    };

    Ok(PoincareHrv {
        sd1_ms,
        sd2_ms,
        sd1_sd2_ratio,
        ellipse_area_ms2,
        csi,
        cvi,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poincare_metrics_match_analytical_identities() {
        let rr = [800.0, 840.0, 790.0, 850.0, 810.0, 830.0];
        let p = compute_poincare_hrv(&rr).unwrap();

        assert!(p.sd1_ms > 0.0);
        assert!(p.sd2_ms > 0.0);
        assert!((p.ellipse_area_ms2 - PI * p.sd1_ms * p.sd2_ms).abs() < 1e-12);
        assert!((p.sd1_sd2_ratio.unwrap() * p.csi.unwrap() - 1.0).abs() < 1e-12);
        assert!(p.cvi.unwrap().is_finite());
    }

    #[test]
    fn constant_rr_series_yields_zero_sd1_and_sd2() {
        let p = compute_poincare_hrv(&[800.0, 800.0, 800.0, 800.0]).unwrap();
        assert_eq!(p.sd1_ms, 0.0);
        assert_eq!(p.sd2_ms, 0.0);
        assert!(p.sd1_sd2_ratio.is_none());
        assert!(p.csi.is_none());
        assert!(p.cvi.is_none());
    }
}
