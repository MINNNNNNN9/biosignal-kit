//! Electrodermal Activity (EDA / GSR) tonic-phasic decomposition and SCR peak detection.

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};

/// Result of EDA tonic-phasic decomposition and skin conductance response (SCR) detection.
#[derive(Debug, Clone, PartialEq)]
pub struct EdaAnalysis {
    /// Slowly varying tonic component (Skin Conductance Level, SCL).
    pub tonic: Vec<f64>,
    /// Rapid phasic component (Skin Conductance Response, SCR = raw - tonic).
    pub phasic: Vec<f64>,
    /// Sample indices of detected SCR peaks.
    pub scr_peaks: Vec<usize>,
    /// Phasic amplitudes (above baseline) at each detected SCR peak.
    pub scr_amplitudes: Vec<f64>,
}

/// Decomposes an EDA signal into tonic (SCL) and phasic (SCR) components using a zero-phase
/// 0.05 Hz low-pass filter, and detects phasic SCR peaks above `min_amplitude` with at least
/// `min_distance_secs` separation.
pub fn analyze_eda(
    samples: &[f64],
    sample_rate: f64,
    min_amplitude: f64,
    min_distance_secs: f64,
) -> Result<EdaAnalysis> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 2.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "EDA analysis requires sample_rate >= 2.0 Hz",
        });
    }
    if samples.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;
    if !min_amplitude.is_finite() || min_amplitude <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_amplitude",
            reason: "must be finite and > 0.0",
        });
    }
    if !min_distance_secs.is_finite() || min_distance_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_distance_secs",
            reason: "must be finite and > 0.0",
        });
    }

    let lp = SosCascade::butterworth_lowpass(sample_rate, 0.05, 2)?;
    let tonic = lp.filtfilt(samples)?;
    let phasic: Vec<f64> = samples
        .iter()
        .zip(tonic.iter())
        .map(|(&raw, &ton)| raw - ton)
        .collect();

    let min_dist = ((min_distance_secs * sample_rate).round() as usize).max(1);
    let mut scr_peaks: Vec<usize> = Vec::new();

    for i in 1..(phasic.len() - 1) {
        if phasic[i] >= min_amplitude
            && phasic[i] >= phasic[i - 1]
            && phasic[i] > phasic[i + 1]
        {
            if let Some(&last) = scr_peaks.last() {
                if i - last < min_dist {
                    if phasic[i] > phasic[last] {
                        *scr_peaks.last_mut().unwrap() = i;
                    }
                    continue;
                }
            }
            scr_peaks.push(i);
        }
    }

    let scr_amplitudes = scr_peaks.iter().map(|&idx| phasic[idx]).collect();

    Ok(EdaAnalysis {
        tonic,
        phasic,
        scr_peaks,
        scr_amplitudes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_tonic_drift_and_detects_two_scr_responses() {
        let fs = 10.0;
        let n = 600; // 60 seconds
        let mut eda = vec![0.0; n];

        for (i, sample) in eda.iter_mut().enumerate() {
            let t = i as f64 / fs;
            // Slow tonic baseline drift from 2.0 uS to 2.5 uS
            let tonic = 2.0 + 0.5 * (t / 60.0);
            // Two phasic SCR bumps at t = 15 s and t = 40 s
            let scr1 = 0.45 * (-0.5 * ((t - 15.0) / 1.2).powi(2)).exp();
            let scr2 = 0.35 * (-0.5 * ((t - 40.0) / 1.2).powi(2)).exp();
            *sample = tonic + scr1 + scr2;
        }

        let res = analyze_eda(&eda, fs, 0.1, 3.0).unwrap();
        assert_eq!(res.scr_peaks.len(), 2, "expected 2 SCR peaks, got {:?}", res.scr_peaks);
        assert!((res.scr_peaks[0] as f64 / fs - 15.0).abs() < 0.5);
        assert!((res.scr_peaks[1] as f64 / fs - 40.0).abs() < 0.5);
    }
}
