//! Clinical ECG Signal Quality Indices (Clifford et al., 2012): kSQI, pSQI, and basSQI.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::{bandpower, welch_psd};
use crate::stats::{mean, population_std_dev};
use crate::window::WindowType;

/// Clinical ECG Signal Quality Index metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct EcgSqi {
    /// Excess kurtosis (`kSQI`): clean ECG typically exhibits `> 5.0`; Gaussian noise is near `0.0`.
    pub k_sqi: f64,
    /// Relative QRS spectral power (`P(5..15 Hz) / P(5..40 Hz)`).
    pub p_sqi: f64,
    /// Baseline stability index (`1.0 - P(0..1 Hz) / P(0..40 Hz)`), approaching `1.0` without drift.
    pub bas_sqi: f64,
}

/// Computes `kSQI`, `pSQI`, and `basSQI` for an ECG segment (`sample_rate >= 100.0 Hz`).
pub fn compute_ecg_sqi(samples: &[f64], sample_rate: f64) -> Result<EcgSqi> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 100.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "ECG SQI requires sample_rate >= 100.0 Hz",
        });
    }
    if samples.len() < 32 {
        return Err(BiosignalError::InsufficientSamples {
            required: 32,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let m = mean(samples)?;
    let sd = population_std_dev(samples)?;
    if sd <= 1e-15 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "cannot compute ECG SQI for a constant signal",
        });
    }

    let m4: f64 = samples
        .iter()
        .map(|&x| {
            let z = (x - m) / sd;
            z * z * z * z
        })
        .sum::<f64>()
        / samples.len() as f64;
    let k_sqi = m4 - 3.0;

    let seg_len = ((2.0 * sample_rate).round() as usize)
        .min(samples.len())
        .max(2);
    let est = welch_psd(samples, sample_rate, seg_len, seg_len / 2, WindowType::Hann)?;

    let p_qrs = bandpower(&est.freqs_hz, &est.psd, 5.0, 15.0)?;
    let p_5_40 = bandpower(&est.freqs_hz, &est.psd, 5.0, 40.0)?;
    let p_0_1 = bandpower(&est.freqs_hz, &est.psd, 0.0, 1.0)?;
    let p_0_40 = bandpower(&est.freqs_hz, &est.psd, 0.0, 40.0)?;

    let p_sqi = if p_5_40 > 1e-18 { p_qrs / p_5_40 } else { 0.0 };
    let bas_sqi = if p_0_40 > 1e-18 {
        (1.0 - p_0_1 / p_0_40).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(EcgSqi {
        k_sqi,
        p_sqi,
        bas_sqi,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};
    use crate::synth::gaussian_noise;

    #[test]
    fn clean_ecg_outscores_white_noise_on_ksqi_and_psqi() {
        let ecg = generate_ecg(&EcgConfig {
            heart_rate_bpm: 72.0,
            duration_secs: 10.0,
            sample_rate: 250.0,
            noise_std: 0.01,
            ..Default::default()
        })
        .unwrap();
        let noise = gaussian_noise(0.5, 10.0, 250.0, 42).unwrap();

        let sqi_ecg = compute_ecg_sqi(ecg.signal.samples(), 250.0).unwrap();
        let sqi_noise = compute_ecg_sqi(noise.samples(), 250.0).unwrap();

        assert!(sqi_ecg.k_sqi > 5.0, "expected clean ECG kSQI > 5, got {}", sqi_ecg.k_sqi);
        assert!(sqi_noise.k_sqi.abs() < 1.0, "expected noise kSQI ~ 0, got {}", sqi_noise.k_sqi);
        assert!(sqi_ecg.p_sqi > sqi_noise.p_sqi * 1.5);
        assert!(sqi_ecg.bas_sqi > 0.90);
    }
}
