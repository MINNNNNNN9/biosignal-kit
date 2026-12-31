//! Surface Electromyography (sEMG) time- and frequency-domain activation, onset, and fatigue metrics.

pub mod mvc;
pub mod onset;

pub use mvc::{
    calibrate_mvc, compute_co_contraction_index, normalize_percent_mvc, CciResult, MvcCalibration,
};
pub use onset::{detect_emg_onsets, EmgBurst, EmgOnsetConfig};

use crate::eeg::median_frequency;
use crate::error::{BiosignalError, Result};
use crate::filter::moving_average;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::welch_psd;
use crate::stats::rms;
use crate::window::WindowType;

/// Summary activation and spectral fatigue metrics for an sEMG epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct EmgFeatures {
    /// Mean Absolute Value (MAV).
    pub mav: f64,
    /// Integrated EMG (`sum(|x|) / sample_rate`).
    pub iemg: f64,
    /// Root-Mean-Square (RMS) amplitude.
    pub rms: f64,
    /// Zero-crossing rate in crossings per second (Hz).
    pub zero_crossing_rate_hz: f64,
    /// Median Frequency (MDF, Hz) — shifts downward during muscular fatigue.
    pub median_frequency_hz: f64,
    /// Mean Power Frequency (MNF, Hz).
    pub mean_frequency_hz: f64,
}

/// Computes the sliding RMS activation envelope of an EMG signal using `window` samples.
pub fn emg_rms_envelope(samples: &[f64], window: usize) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    let sq: Vec<f64> = samples.iter().map(|&x| x * x).collect();
    let ma = moving_average(&sq, window)?;
    Ok(ma.into_iter().map(|v| v.max(0.0).sqrt()).collect())
}

/// Computes time-domain activation and spectral fatigue metrics (MDF / MNF) for an sEMG segment.
pub fn analyze_emg(samples: &[f64], sample_rate: f64) -> Result<EmgFeatures> {
    validate_sample_rate(sample_rate)?;
    if samples.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let abs_sum: f64 = samples.iter().map(|&x| x.abs()).sum();
    let mav = abs_sum / samples.len() as f64;
    let iemg = abs_sum / sample_rate;
    let rms_val = rms(samples)?;

    let crossings = samples
        .windows(2)
        .filter(|w| (w[0] > 0.0 && w[1] < 0.0) || (w[0] < 0.0 && w[1] > 0.0))
        .count();
    let duration_secs = samples.len() as f64 / sample_rate;
    let zero_crossing_rate_hz = crossings as f64 / duration_secs;

    let seg_len = (256usize).min(samples.len()).max(2);
    let est = welch_psd(samples, sample_rate, seg_len, seg_len / 2, WindowType::Hann)?;
    let median_frequency_hz = median_frequency(&est.freqs_hz, &est.psd)?;

    let total_p: f64 = est.psd.iter().sum();
    let mean_frequency_hz = if total_p > 1e-18 {
        est.freqs_hz
            .iter()
            .zip(est.psd.iter())
            .map(|(&f, &p)| f * p)
            .sum::<f64>()
            / total_p
    } else {
        0.0
    };

    Ok(EmgFeatures {
        mav,
        iemg,
        rms: rms_val,
        zero_crossing_rate_hz,
        median_frequency_hz,
        mean_frequency_hz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn fatigued_lower_frequency_emg_shows_lower_mdf_and_mnf() {
        let fs = 1000.0;
        let fresh = sine_wave(120.0, 1.0, 0.0, 2.0, fs).unwrap();
        let fatigued = sine_wave(60.0, 1.0, 0.0, 2.0, fs).unwrap();

        let f_fresh = analyze_emg(fresh.samples(), fs).unwrap();
        let f_fatigued = analyze_emg(fatigued.samples(), fs).unwrap();

        assert!(f_fresh.median_frequency_hz > f_fatigued.median_frequency_hz + 40.0);
        assert!(f_fresh.mean_frequency_hz > f_fatigued.mean_frequency_hz + 40.0);
        assert!(f_fresh.zero_crossing_rate_hz > f_fatigued.zero_crossing_rate_hz * 1.8);
    }

    #[test]
    fn emg_rms_envelope_tracks_amplitude() {
        let sig = sine_wave(80.0, 2.0, 0.0, 1.0, 1000.0).unwrap();
        let env = emg_rms_envelope(sig.samples(), 100).unwrap();
        assert_eq!(env.len(), sig.len());
        // RMS of sine amplitude 2.0 is sqrt(2) ~ 1.414
        assert!((env[500] - std::f64::consts::SQRT_2).abs() < 0.05);
    }
}
