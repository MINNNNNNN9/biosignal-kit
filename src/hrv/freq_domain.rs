//! Frequency-domain Heart Rate Variability (HRV) metrics using Lomb-Scargle PSD.
//!
//! Band definitions follow the Task Force (1996) standard:
//! - VLF: `0.0033..=0.04` Hz
//! - LF: `0.04..=0.15` Hz
//! - HF: `0.15..=0.40` Hz

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::spectral::{bandpower, lomb_scargle, peak_frequency_in_band};

/// Frequency-domain HRV metrics computed from RR/NN intervals (in ms^2).
#[derive(Debug, Clone, PartialEq)]
pub struct FrequencyDomainHrv {
    /// Very-low-frequency power (`0.0033..=0.04 Hz`, in ms^2).
    pub vlf_power_ms2: f64,
    /// Low-frequency power (`0.04..=0.15 Hz`, in ms^2).
    pub lf_power_ms2: f64,
    /// High-frequency power (`0.15..=0.40 Hz`, in ms^2).
    pub hf_power_ms2: f64,
    /// Total spectral power across `0.0033..=0.40 Hz` (in ms^2).
    pub total_power_ms2: f64,
    /// Sympathovagal balance ratio (`LF / HF`), or `None` if HF power is zero.
    pub lf_hf_ratio: Option<f64>,
    /// Normalized LF power (`100 * LF / (LF + HF)` in n.u.).
    pub lf_nu: f64,
    /// Normalized HF power (`100 * HF / (LF + HF)` in n.u.).
    pub hf_nu: f64,
    /// Peak frequency inside the LF band (Hz).
    pub lf_peak_hz: Option<f64>,
    /// Peak frequency inside the HF band (Hz).
    pub hf_peak_hz: Option<f64>,
}

/// Computes frequency-domain HRV metrics directly from RR/NN intervals (ms) via Lomb-Scargle PSD.
///
/// Requires at least 8 intervals so the cumulative beat timeline can resolve autonomic bands.
pub fn compute_frequency_domain_hrv(rr_ms: &[f64]) -> Result<FrequencyDomainHrv> {
    if rr_ms.len() < 8 {
        return Err(BiosignalError::InsufficientSamples {
            required: 8,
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

    // Build cumulative beat timestamps (seconds) from RR intervals (ms).
    let mut times_sec = Vec::with_capacity(rr_ms.len());
    let mut acc_sec = 0.0;
    for &rr in rr_ms {
        acc_sec += rr / 1000.0;
        times_sec.push(acc_sec);
    }

    // Fine 0.001 Hz frequency grid from 0.003 Hz to 0.450 Hz.
    let freqs_hz: Vec<f64> = (3..=450).map(|i| i as f64 * 0.001).collect();
    let est = lomb_scargle(&times_sec, rr_ms, &freqs_hz)?;

    let vlf_power_ms2 = bandpower(&est.freqs_hz, &est.psd, 0.0033, 0.04)?;
    let lf_power_ms2 = bandpower(&est.freqs_hz, &est.psd, 0.04, 0.15)?;
    let hf_power_ms2 = bandpower(&est.freqs_hz, &est.psd, 0.15, 0.40)?;
    let total_power_ms2 = bandpower(&est.freqs_hz, &est.psd, 0.0033, 0.40)?;

    let lf_hf_sum = lf_power_ms2 + hf_power_ms2;
    let (lf_nu, hf_nu) = if lf_hf_sum > 1e-15 {
        (
            100.0 * lf_power_ms2 / lf_hf_sum,
            100.0 * hf_power_ms2 / lf_hf_sum,
        )
    } else {
        (0.0, 0.0)
    };
    let lf_hf_ratio = if hf_power_ms2 > 1e-15 {
        Some(lf_power_ms2 / hf_power_ms2)
    } else {
        None
    };

    let lf_peak_hz = peak_frequency_in_band(&est.freqs_hz, &est.psd, 0.04, 0.15)?.map(|(f, _)| f);
    let hf_peak_hz = peak_frequency_in_band(&est.freqs_hz, &est.psd, 0.15, 0.40)?.map(|(f, _)| f);

    Ok(FrequencyDomainHrv {
        vlf_power_ms2,
        lf_power_ms2,
        hf_power_ms2,
        total_power_ms2,
        lf_hf_ratio,
        lf_nu,
        hf_nu,
        lf_peak_hz,
        hf_peak_hz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn hf_modulated_rr_series_yields_dominant_hf_power() {
        let mut rr = Vec::new();
        let mut t = 0.0;
        while t < 180.0 {
            // Pure 0.25 Hz parasympathetic (HF) respiratory modulation
            let interval = 850.0 + 40.0 * (TAU * 0.25 * t).sin();
            rr.push(interval);
            t += interval / 1000.0;
        }

        let freq = compute_frequency_domain_hrv(&rr).unwrap();
        assert!(freq.hf_power_ms2 > freq.lf_power_ms2 * 5.0);
        assert!(freq.hf_nu > 80.0);
        assert!((freq.lf_nu + freq.hf_nu - 100.0).abs() < 1e-9);
        assert!((freq.hf_peak_hz.unwrap() - 0.25).abs() < 0.01);
    }

    #[test]
    fn lf_modulated_rr_series_yields_dominant_lf_power() {
        let mut rr = Vec::new();
        let mut t = 0.0;
        while t < 180.0 {
            // Pure 0.10 Hz Mayer-wave (LF) modulation
            let interval = 850.0 + 40.0 * (TAU * 0.10 * t).sin();
            rr.push(interval);
            t += interval / 1000.0;
        }

        let freq = compute_frequency_domain_hrv(&rr).unwrap();
        assert!(freq.lf_power_ms2 > freq.hf_power_ms2 * 5.0);
        assert!(freq.lf_nu > 80.0);
        assert!(freq.lf_hf_ratio.unwrap() > 5.0);
        assert!((freq.lf_peak_hz.unwrap() - 0.10).abs() < 0.01);
    }

    #[test]
    fn rejects_too_few_intervals() {
        assert!(compute_frequency_domain_hrv(&[800.0; 5]).is_err());
    }
}
