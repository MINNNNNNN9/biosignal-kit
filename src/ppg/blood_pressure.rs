//! Cuffless Pulse Transit Time (PTT) blood pressure surrogate calibration and estimation
//! using physiological log-linear and inverse-PTT (Moens-Korteweg) models.

use crate::error::{BiosignalError, Result};

/// Physiological regression form mapping Pulse Transit Time (ms) to blood pressure (mmHg).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BpModelKind {
    /// Log-linear model: `BP = slope * ln(PTT_ms) + intercept`.
    LogLinear,
    /// Inverse-PTT model: `BP = slope / PTT_ms + intercept`.
    InversePtt,
}

/// A paired reference cuff calibration measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BpCalibrationPoint {
    /// Measured Pulse Transit Time in milliseconds (must be > 0).
    pub ptt_ms: f64,
    /// Reference Systolic Blood Pressure in mmHg.
    pub sbp_mmhg: f64,
    /// Reference Diastolic Blood Pressure in mmHg.
    pub dbp_mmhg: f64,
}

/// Fitted subject-specific PTT-to-BP calibration model.
#[derive(Debug, Clone, PartialEq)]
pub struct BpCalibration {
    /// Model functional form.
    pub kind: BpModelKind,
    /// Fitted SBP slope.
    pub sbp_slope: f64,
    /// Fitted SBP intercept (mmHg).
    pub sbp_intercept: f64,
    /// Fitted DBP slope.
    pub dbp_slope: f64,
    /// Fitted DBP intercept (mmHg).
    pub dbp_intercept: f64,
    /// Calibration root-mean-square error for SBP (mmHg).
    pub sbp_rmse_mmhg: f64,
    /// Calibration root-mean-square error for DBP (mmHg).
    pub dbp_rmse_mmhg: f64,
}

/// Estimated arterial blood pressure surrogate metrics from a PTT measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BpEstimate {
    /// Estimated Systolic Blood Pressure (mmHg).
    pub sbp_mmhg: f64,
    /// Estimated Diastolic Blood Pressure (mmHg).
    pub dbp_mmhg: f64,
    /// Estimated Mean Arterial Pressure `DBP + (SBP - DBP) / 3` (mmHg).
    pub map_mmhg: f64,
    /// Estimated Pulse Pressure `SBP - DBP` (mmHg).
    pub pulse_pressure_mmhg: f64,
}

fn transform_ptt(ptt_ms: f64, kind: BpModelKind) -> f64 {
    match kind {
        BpModelKind::LogLinear => ptt_ms.ln(),
        BpModelKind::InversePtt => 1.0 / ptt_ms,
    }
}

fn ols_fit_line(xs: &[f64], ys: &[f64]) -> Result<(f64, f64, f64)> {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        sxx += dx * dx;
        sxy += dx * (y - my);
    }
    if sxx <= 1e-18 {
        return Err(BiosignalError::InvalidParameter {
            name: "points",
            reason: "calibration points must span at least two distinct PTT values",
        });
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let mse = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| (y - (slope * x + intercept)).powi(2))
        .sum::<f64>()
        / n;
    Ok((slope, intercept, mse.sqrt()))
}

/// Calibrates a subject-specific PTT-to-BP surrogate model from `>= 2` cuff reference points.
pub fn calibrate_ptt_bp(points: &[BpCalibrationPoint], kind: BpModelKind) -> Result<BpCalibration> {
    if points.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: points.len(),
        });
    }

    let mut xs = Vec::with_capacity(points.len());
    let mut sbps = Vec::with_capacity(points.len());
    let mut dbps = Vec::with_capacity(points.len());

    for pt in points {
        if !pt.ptt_ms.is_finite() || pt.ptt_ms <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "ptt_ms",
                reason: "all calibration PTT values must be finite and > 0.0",
            });
        }
        if !pt.sbp_mmhg.is_finite()
            || !pt.dbp_mmhg.is_finite()
            || pt.sbp_mmhg <= 0.0
            || pt.dbp_mmhg <= 0.0
            || pt.sbp_mmhg <= pt.dbp_mmhg
        {
            return Err(BiosignalError::InvalidParameter {
                name: "bp",
                reason: "require finite 0 < dbp_mmhg < sbp_mmhg",
            });
        }
        xs.push(transform_ptt(pt.ptt_ms, kind));
        sbps.push(pt.sbp_mmhg);
        dbps.push(pt.dbp_mmhg);
    }

    let (sbp_slope, sbp_intercept, sbp_rmse_mmhg) = ols_fit_line(&xs, &sbps)?;
    let (dbp_slope, dbp_intercept, dbp_rmse_mmhg) = ols_fit_line(&xs, &dbps)?;

    Ok(BpCalibration {
        kind,
        sbp_slope,
        sbp_intercept,
        dbp_slope,
        dbp_intercept,
        sbp_rmse_mmhg,
        dbp_rmse_mmhg,
    })
}

/// Estimates SBP, DBP, MAP, and pulse pressure from a single Pulse Transit Time (ms)
/// using a fitted [`BpCalibration`] model.
pub fn estimate_bp_from_ptt(ptt_ms: f64, cal: &BpCalibration) -> Result<BpEstimate> {
    if !ptt_ms.is_finite() || ptt_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "ptt_ms",
            reason: "PTT must be finite and > 0.0",
        });
    }
    let x = transform_ptt(ptt_ms, cal.kind);
    let sbp_mmhg = cal.sbp_slope * x + cal.sbp_intercept;
    let dbp_mmhg = cal.dbp_slope * x + cal.dbp_intercept;
    let pulse_pressure_mmhg = sbp_mmhg - dbp_mmhg;
    let map_mmhg = dbp_mmhg + pulse_pressure_mmhg / 3.0;

    Ok(BpEstimate {
        sbp_mmhg,
        dbp_mmhg,
        map_mmhg,
        pulse_pressure_mmhg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrates_and_predicts_sbp_dbp_map_accurately_for_both_models() {
        // Synthetic ground truth: SBP = -60 * ln(PTT) + 430, DBP = -30 * ln(PTT) + 235
        let ptts = [150.0, 180.0, 210.0, 240.0];
        let points: Vec<BpCalibrationPoint> = ptts
            .iter()
            .map(|&ptt| BpCalibrationPoint {
                ptt_ms: ptt,
                sbp_mmhg: -60.0 * ptt.ln() + 430.0,
                dbp_mmhg: -30.0 * ptt.ln() + 235.0,
            })
            .collect();

        let cal = calibrate_ptt_bp(&points, BpModelKind::LogLinear).unwrap();
        assert!(cal.sbp_rmse_mmhg < 1e-10);
        assert!(cal.dbp_rmse_mmhg < 1e-10);
        assert!((cal.sbp_slope - (-60.0)).abs() < 1e-10);

        let est = estimate_bp_from_ptt(200.0, &cal).unwrap();
        let expected_sbp = -60.0 * 200.0_f64.ln() + 430.0;
        let expected_dbp = -30.0 * 200.0_f64.ln() + 235.0;
        assert!((est.sbp_mmhg - expected_sbp).abs() < 1e-9);
        assert!((est.dbp_mmhg - expected_dbp).abs() < 1e-9);
        assert!((est.pulse_pressure_mmhg - (expected_sbp - expected_dbp)).abs() < 1e-9);
        assert!((est.map_mmhg - (expected_dbp + (expected_sbp - expected_dbp) / 3.0)).abs() < 1e-9);

        // Inverse-PTT model also fits cleanly with positive slope (shorter PTT -> higher BP)
        let inv_cal = calibrate_ptt_bp(&points, BpModelKind::InversePtt).unwrap();
        assert!(inv_cal.sbp_slope > 0.0);
        assert!(inv_cal.sbp_rmse_mmhg < 1.0);
    }

    #[test]
    fn rejects_insufficient_or_degenerate_calibration_points() {
        let pt = BpCalibrationPoint {
            ptt_ms: 200.0,
            sbp_mmhg: 120.0,
            dbp_mmhg: 80.0,
        };
        assert!(calibrate_ptt_bp(&[pt], BpModelKind::LogLinear).is_err());
        assert!(calibrate_ptt_bp(&[pt, pt], BpModelKind::LogLinear).is_err());
    }
}
