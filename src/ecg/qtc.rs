//! Clinical QT-interval heart-rate correction (QTc) formulas:
//! Bazett, Fridericia, Framingham (Sagie), and Hodges.

use crate::error::{BiosignalError, Result};

/// Supported heart-rate correction formulas for the ECG QT interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QtcFormula {
    /// Bazett (1920): `QT / sqrt(RR_sec)`.
    Bazett,
    /// Fridericia (1920): `QT / cbrt(RR_sec)`.
    Fridericia,
    /// Framingham / Sagie (1992): `QT + 154 * (1 - RR_sec)` (ms).
    Framingham,
    /// Hodges (1983): `QT + 1.75 * (HR_bpm - 60)` (ms).
    Hodges,
}

/// Complete set of QTc estimates computed from a `(QT, RR)` pair in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QtcSummary {
    /// Uncorrected QT interval (ms).
    pub qt_ms: f64,
    /// Corresponding RR interval (ms).
    pub rr_ms: f64,
    /// Instantaneous heart rate (`60_000 / rr_ms`, BPM).
    pub heart_rate_bpm: f64,
    /// Bazett-corrected QTc (ms).
    pub bazett_ms: f64,
    /// Fridericia-corrected QTc (ms).
    pub fridericia_ms: f64,
    /// Framingham-corrected QTc (ms).
    pub framingham_ms: f64,
    /// Hodges-corrected QTc (ms).
    pub hodges_ms: f64,
}

fn validate_qt_rr(qt_ms: f64, rr_ms: f64) -> Result<()> {
    if !qt_ms.is_finite() || qt_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "qt_ms",
            reason: "must be finite and > 0.0 ms",
        });
    }
    if !rr_ms.is_finite() || rr_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "rr_ms",
            reason: "must be finite and > 0.0 ms",
        });
    }
    Ok(())
}

/// Computes heart-rate-corrected QT interval (`QTc`, ms) using the selected [`QtcFormula`].
pub fn correct_qt(qt_ms: f64, rr_ms: f64, formula: QtcFormula) -> Result<f64> {
    validate_qt_rr(qt_ms, rr_ms)?;
    let rr_sec = rr_ms / 1000.0;
    let hr_bpm = 60_000.0 / rr_ms;

    let qtc = match formula {
        QtcFormula::Bazett => qt_ms / rr_sec.sqrt(),
        QtcFormula::Fridericia => qt_ms / rr_sec.cbrt(),
        QtcFormula::Framingham => qt_ms + 154.0 * (1.0 - rr_sec),
        QtcFormula::Hodges => qt_ms + 1.75 * (hr_bpm - 60.0),
    };
    Ok(qtc)
}

/// Computes all four standard clinical QTc formulas simultaneously.
pub fn compute_qtc_all(qt_ms: f64, rr_ms: f64) -> Result<QtcSummary> {
    validate_qt_rr(qt_ms, rr_ms)?;
    Ok(QtcSummary {
        qt_ms,
        rr_ms,
        heart_rate_bpm: 60_000.0 / rr_ms,
        bazett_ms: correct_qt(qt_ms, rr_ms, QtcFormula::Bazett)?,
        fridericia_ms: correct_qt(qt_ms, rr_ms, QtcFormula::Fridericia)?,
        framingham_ms: correct_qt(qt_ms, rr_ms, QtcFormula::Framingham)?,
        hodges_ms: correct_qt(qt_ms, rr_ms, QtcFormula::Hodges)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_formulas_equal_raw_qt_at_60_bpm() {
        let s = compute_qtc_all(400.0, 1000.0).unwrap();
        assert!((s.heart_rate_bpm - 60.0).abs() < 1e-12);
        assert!((s.bazett_ms - 400.0).abs() < 1e-12);
        assert!((s.fridericia_ms - 400.0).abs() < 1e-12);
        assert!((s.framingham_ms - 400.0).abs() < 1e-12);
        assert!((s.hodges_ms - 400.0).abs() < 1e-12);
    }

    #[test]
    fn matches_known_clinical_tachycardia_values() {
        // QT = 360 ms at HR = 100 BPM (RR = 600 ms)
        let s = compute_qtc_all(360.0, 600.0).unwrap();
        assert!((s.heart_rate_bpm - 100.0).abs() < 1e-12);
        assert!((s.bazett_ms - 360.0 / 0.6_f64.sqrt()).abs() < 1e-9);
        assert!((s.fridericia_ms - 360.0 / 0.6_f64.cbrt()).abs() < 1e-9);
        assert!((s.framingham_ms - (360.0 + 154.0 * 0.4)).abs() < 1e-9);
        assert!((s.hodges_ms - (360.0 + 1.75 * 40.0)).abs() < 1e-9);
        // Known clinical behavior: Bazett over-corrects relative to Fridericia at high HR
        assert!(s.bazett_ms > s.fridericia_ms);
    }

    #[test]
    fn rejects_non_positive_or_non_finite_intervals() {
        assert!(correct_qt(0.0, 800.0, QtcFormula::Bazett).is_err());
        assert!(correct_qt(400.0, -500.0, QtcFormula::Fridericia).is_err());
        assert!(compute_qtc_all(f64::NAN, 800.0).is_err());
    }
}
