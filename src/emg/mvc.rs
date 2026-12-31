//! Surface EMG Maximum Voluntary Contraction (MVC) normalization and agonist-antagonist
//! muscle Co-Contraction Index (CCI, Rudolph et al. 2000).

use crate::emg::emg_rms_envelope;
use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Result of MVC calibration from a reference maximum-effort sEMG trial.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MvcCalibration {
    /// Peak sliding-window RMS amplitude observed during the MVC trial.
    pub mvc_rms: f64,
    /// Sample index where the peak MVC RMS window occurred.
    pub peak_index: usize,
    /// Sliding RMS window length in samples used for calibration.
    pub window_samples: usize,
}

/// Result of agonist-antagonist muscle Co-Contraction Index (CCI) analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct CciResult {
    /// Instantaneous Rudolph Co-Contraction Index at each sample (`%MVC` scale):
    /// `CCI[t] = (low[t] / high[t]) * (low[t] + high[t])`.
    pub cci_trace: Vec<f64>,
    /// Mean Co-Contraction Index across the recording.
    pub mean_cci: f64,
    /// Peak Co-Contraction Index across the recording.
    pub peak_cci: f64,
    /// Falconer & Winter (1985) overlap ratio `2 * sum(min(a, b)) / sum(a + b) * 100` in `[0, 100]`.
    pub overlap_ratio_pct: f64,
}

/// Calibrates the Maximum Voluntary Contraction (MVC) peak RMS amplitude from a reference trial
/// using a sliding RMS window of `window_ms` milliseconds (typically `250.0`–`500.0` ms).
pub fn calibrate_mvc(
    mvc_trial: &[f64],
    sample_rate: f64,
    window_ms: f64,
) -> Result<MvcCalibration> {
    validate_sample_rate(sample_rate)?;
    if mvc_trial.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(mvc_trial)?;
    if !window_ms.is_finite() || window_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "window_ms",
            reason: "must be finite and > 0.0",
        });
    }

    let window_samples = ((window_ms * 1e-3 * sample_rate).round() as usize)
        .max(1)
        .min(mvc_trial.len());
    let env = emg_rms_envelope(mvc_trial, window_samples)?;

    let mut peak_index = window_samples - 1;
    let mut mvc_rms = 0.0_f64;
    for (i, &v) in env.iter().enumerate().skip(window_samples - 1) {
        if v > mvc_rms {
            mvc_rms = v;
            peak_index = i;
        }
    }
    if mvc_rms <= 1e-15 {
        return Err(BiosignalError::InvalidParameter {
            name: "mvc_trial",
            reason: "MVC trial has zero amplitude",
        });
    }

    Ok(MvcCalibration {
        mvc_rms,
        peak_index,
        window_samples,
    })
}

/// Normalizes an sEMG RMS activation envelope to `%MVC` (`100 * envelope[t] / mvc_rms`).
pub fn normalize_percent_mvc(envelope: &[f64], mvc_rms: f64) -> Result<Vec<f64>> {
    if envelope.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(envelope)?;
    if !mvc_rms.is_finite() || mvc_rms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "mvc_rms",
            reason: "must be finite and > 0.0",
        });
    }
    Ok(envelope.iter().map(|&v| (v / mvc_rms) * 100.0).collect())
}

/// Computes Rudolph's instantaneous Co-Contraction Index (`CCI`) and Falconer-Winter overlap
/// ratio between two synchronized, non-negative normalized muscle activation envelopes
/// (e.g., `%MVC` envelopes of agonist and antagonist muscles).
pub fn compute_co_contraction_index(
    agonist_env: &[f64],
    antagonist_env: &[f64],
) -> Result<CciResult> {
    if agonist_env.is_empty() || antagonist_env.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if agonist_env.len() != antagonist_env.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: agonist_env.len(),
            actual: antagonist_env.len(),
        });
    }
    validate_finite(agonist_env)?;
    validate_finite(antagonist_env)?;

    let mut cci_trace = Vec::with_capacity(agonist_env.len());
    let mut sum_cci = 0.0;
    let mut peak_cci = 0.0_f64;
    let mut sum_min = 0.0;
    let mut sum_total = 0.0;

    for (&a, &b) in agonist_env.iter().zip(antagonist_env.iter()) {
        let a_pos = a.max(0.0);
        let b_pos = b.max(0.0);
        let low = a_pos.min(b_pos);
        let high = a_pos.max(b_pos);
        let cci = if high > 1e-12 {
            (low / high) * (low + high)
        } else {
            0.0
        };
        cci_trace.push(cci);
        sum_cci += cci;
        if cci > peak_cci {
            peak_cci = cci;
        }
        sum_min += low;
        sum_total += a_pos + b_pos;
    }

    let mean_cci = sum_cci / cci_trace.len() as f64;
    let overlap_ratio_pct = if sum_total > 1e-12 {
        (2.0 * sum_min / sum_total) * 100.0
    } else {
        0.0
    };

    Ok(CciResult {
        cci_trace,
        mean_cci,
        peak_cci,
        overlap_ratio_pct,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn mvc_normalization_and_co_contraction_index_match_analytical_values() {
        let fs = 1000.0;
        let mvc_sig = sine_wave(80.0, 2.0, 0.0, 2.0, fs).unwrap();
        let cal = calibrate_mvc(mvc_sig.samples(), fs, 250.0).unwrap();
        assert!((cal.mvc_rms - std::f64::consts::SQRT_2).abs() < 0.05);

        // Equal 50% MVC co-activation -> Rudolph CCI = (50/50)*(50+50) = 100, overlap = 100%
        let env_a = vec![50.0; 100];
        let env_b = vec![50.0; 100];
        let cci_eq = compute_co_contraction_index(&env_a, &env_b).unwrap();
        assert!((cci_eq.mean_cci - 100.0).abs() < 1e-9);
        assert!((cci_eq.overlap_ratio_pct - 100.0).abs() < 1e-9);

        // Pure reciprocal activation (antagonist silent) -> CCI = 0, overlap = 0%
        let env_zero = vec![0.0; 100];
        let cci_recip = compute_co_contraction_index(&env_a, &env_zero).unwrap();
        assert!(cci_recip.mean_cci.abs() < 1e-12);
        assert!(cci_recip.overlap_ratio_pct.abs() < 1e-12);
    }
}
