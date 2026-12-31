//! PPG hemodynamic estimators: ECG-to-PPG Pulse Transit Time (PTT), Pulse Wave Velocity (PWV),
//! and dual-wavelength Red/IR SpO2 ratio-of-ratios (`R`) estimation.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::{mean, median, std_dev};

/// Summary of beat-to-beat Pulse Transit Time (PTT) measurements.
#[derive(Debug, Clone, PartialEq)]
pub struct PttSummary {
    /// Matched beat-to-beat PTT values in milliseconds.
    pub beat_ptt_ms: Vec<f64>,
    /// Mean PTT in milliseconds (`None` if no valid beat pairs matched).
    pub mean_ptt_ms: Option<f64>,
    /// Median PTT in milliseconds (`None` if no valid beat pairs matched).
    pub median_ptt_ms: Option<f64>,
    /// Sample standard deviation of PTT in milliseconds (`None` if fewer than 2 beats matched).
    pub std_ptt_ms: Option<f64>,
}

/// Dual-wavelength pulse oximetry ratio-of-ratios (`R`) and empirical SpO2 estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spo2Estimate {
    /// Normalized AC/DC perfusion index of the Red channel (`AC_red / DC_red`).
    pub pi_red: f64,
    /// Normalized AC/DC perfusion index of the Infrared channel (`AC_ir / DC_ir`).
    pub pi_ir: f64,
    /// Ratio of ratios `R = (AC_red / DC_red) / (AC_ir / DC_ir)`.
    pub r_ratio: f64,
    /// Empirical linear SpO2 estimate (`clamp(110 - 25 * R, 0, 100)`), in percent.
    pub spo2_percent: f64,
}

/// Computes beat-to-beat Pulse Transit Time (PTT, ms) from synchronized ECG R-peaks
/// and PPG pulse landmarks (foot onsets or systolic peaks).
///
/// Each ECG R-peak is paired with the first PPG landmark strictly after it whose delay
/// falls within `[min_ptt_ms, max_ptt_ms]`.
pub fn compute_ptt_ms(
    ecg_r_peaks: &[usize],
    ppg_landmarks: &[usize],
    sample_rate: f64,
    min_ptt_ms: f64,
    max_ptt_ms: f64,
) -> Result<PttSummary> {
    validate_sample_rate(sample_rate)?;
    if !min_ptt_ms.is_finite() || !max_ptt_ms.is_finite() || min_ptt_ms <= 0.0 || max_ptt_ms <= min_ptt_ms {
        return Err(BiosignalError::InvalidParameter {
            name: "min_ptt_ms/max_ptt_ms",
            reason: "must be finite with 0 < min_ptt_ms < max_ptt_ms",
        });
    }
    if ecg_r_peaks.is_empty() || ppg_landmarks.is_empty() {
        return Ok(PttSummary {
            beat_ptt_ms: Vec::new(),
            mean_ptt_ms: None,
            median_ptt_ms: None,
            std_ptt_ms: None,
        });
    }

    let mut beat_ptt_ms = Vec::new();
    let mut j = 0usize;

    for &r_idx in ecg_r_peaks {
        while j < ppg_landmarks.len() && ppg_landmarks[j] <= r_idx {
            j += 1;
        }
        let mut k = j;
        while k < ppg_landmarks.len() {
            let dt_ms = (ppg_landmarks[k] - r_idx) as f64 * 1000.0 / sample_rate;
            if dt_ms < min_ptt_ms {
                k += 1;
                continue;
            }
            if dt_ms <= max_ptt_ms {
                beat_ptt_ms.push(dt_ms);
                j = k + 1;
            }
            break;
        }
    }

    let mean_ptt_ms = if !beat_ptt_ms.is_empty() {
        Some(mean(&beat_ptt_ms)?)
    } else {
        None
    };
    let median_ptt_ms = if !beat_ptt_ms.is_empty() {
        Some(median(&beat_ptt_ms)?)
    } else {
        None
    };
    let std_ptt_ms = if beat_ptt_ms.len() >= 2 {
        Some(std_dev(&beat_ptt_ms)?)
    } else {
        None
    };

    Ok(PttSummary {
        beat_ptt_ms,
        mean_ptt_ms,
        median_ptt_ms,
        std_ptt_ms,
    })
}

/// Computes arterial Pulse Wave Velocity (PWV, m/s) from arterial path length (m) and PTT (ms).
pub fn pulse_wave_velocity_m_s(path_length_m: f64, ptt_ms: f64) -> Result<f64> {
    if !path_length_m.is_finite() || path_length_m <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "path_length_m",
            reason: "must be finite and > 0.0 m",
        });
    }
    if !ptt_ms.is_finite() || ptt_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "ptt_ms",
            reason: "must be finite and > 0.0 ms",
        });
    }
    Ok(path_length_m / (ptt_ms / 1000.0))
}

/// Estimates dual-wavelength Red/IR ratio-of-ratios (`R`) and empirical SpO2 (%)
/// from synchronized positive-DC photoplethysmogram channels.
///
/// Uses sample standard deviation as the AC pulsatile amplitude estimator and arithmetic
/// mean as the DC baseline estimator, then applies the standard linear calibration
/// `SpO2 = clamp(110.0 - 25.0 * R, 0.0, 100.0)`.
pub fn estimate_spo2_ratio(red: &[f64], ir: &[f64]) -> Result<Spo2Estimate> {
    if red.is_empty() || ir.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if red.len() != ir.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: red.len(),
            actual: ir.len(),
        });
    }
    if red.len() < 4 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: red.len(),
        });
    }
    validate_finite(red)?;
    validate_finite(ir)?;

    let dc_red = mean(red)?;
    let dc_ir = mean(ir)?;
    if dc_red <= 0.0 || dc_ir <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "red/ir",
            reason: "DC mean of both Red and IR PPG channels must be strictly positive",
        });
    }

    let ac_red = std_dev(red)?;
    let ac_ir = std_dev(ir)?;
    if ac_ir <= 1e-12 {
        return Err(BiosignalError::InvalidParameter {
            name: "ir",
            reason: "IR channel has near-zero pulsatile AC component",
        });
    }

    let pi_red = ac_red / dc_red;
    let pi_ir = ac_ir / dc_ir;
    let r_ratio = pi_red / pi_ir;
    let spo2_percent = (110.0 - 25.0 * r_ratio).clamp(0.0, 100.0);

    Ok(Spo2Estimate {
        pi_red,
        pi_ir,
        r_ratio,
        spo2_percent,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn computes_ptt_and_pwv_from_synchronized_rpeaks_and_ppg_feet() {
        // 250 Hz: R-peaks every 250 samples (1.0 s), PPG foot delayed by 50 samples (200 ms)
        let r_peaks = vec![100, 350, 600, 850];
        let ppg_feet = vec![150, 400, 650, 900];

        let summary = compute_ptt_ms(&r_peaks, &ppg_feet, 250.0, 50.0, 500.0).unwrap();
        assert_eq!(summary.beat_ptt_ms.len(), 4);
        assert!((summary.mean_ptt_ms.unwrap() - 200.0).abs() < 1e-9);
        assert!((summary.median_ptt_ms.unwrap() - 200.0).abs() < 1e-9);
        assert!(summary.std_ptt_ms.unwrap() < 1e-9);

        let pwv = pulse_wave_velocity_m_s(0.8, 200.0).unwrap();
        assert!((pwv - 4.0).abs() < 1e-12);
    }

    #[test]
    fn estimates_spo2_ratio_for_normoxic_and_hypoxic_waveforms() {
        let n = 500; // 5.0 s = 6 exact cycles at 1.2 Hz -> zero mean AC component
        let fs = 100.0;
        // Normoxic: R = 0.5 -> SpO2 = 110 - 25 * 0.5 = 97.5%
        let mut red_norm = Vec::with_capacity(n);
        let mut ir_norm = Vec::with_capacity(n);
        for i in 0..n {
            let s = (TAU * 1.2 * i as f64 / fs).sin();
            red_norm.push(1000.0 + 10.0 * s); // AC/DC = 0.01 * std(s)
            ir_norm.push(1000.0 + 20.0 * s);  // AC/DC = 0.02 * std(s) -> R = 0.5
        }
        let est = estimate_spo2_ratio(&red_norm, &ir_norm).unwrap();
        assert!((est.r_ratio - 0.5).abs() < 1e-9);
        assert!((est.spo2_percent - 97.5).abs() < 1e-9);

        // Hypoxic: R = 1.0 -> SpO2 = 85.0%
        let red_hyp: Vec<f64> = (0..n)
            .map(|i| 1000.0 + 20.0 * (TAU * 1.2 * i as f64 / fs).sin())
            .collect();
        let est_hyp = estimate_spo2_ratio(&red_hyp, &ir_norm).unwrap();
        assert!((est_hyp.r_ratio - 1.0).abs() < 1e-9);
        assert!((est_hyp.spo2_percent - 85.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_invalid_spo2_and_ptt_inputs() {
        assert!(estimate_spo2_ratio(&[-1.0; 10], &[100.0; 10]).is_err());
        assert!(estimate_spo2_ratio(&[100.0; 10], &[100.0; 10]).is_err());
        assert!(compute_ptt_ms(&[10], &[20], 100.0, 300.0, 100.0).is_err());
    }
}
