//! Photoplethysmogram (PPG) pulse wave analysis: systolic peak detection,
//! pulse foot (onset) localization, systolic rise time, and pulse rate estimation.

pub mod blood_pressure;
pub mod hemodynamics;
pub mod morphology;
pub mod odi;
pub mod sqi;
pub mod stiffness;

pub use blood_pressure::{
    calibrate_ptt_bp, estimate_bp_from_ptt, BpCalibration, BpCalibrationPoint, BpEstimate,
    BpModelKind,
};
pub use hemodynamics::{
    compute_ptt_ms, estimate_spo2_ratio, pulse_wave_velocity_m_s, PttSummary, Spo2Estimate,
};
pub use morphology::{analyze_ppg_apg, compute_apg, ApgSummary, ApgWaves};
pub use odi::{compute_spo2_odi, DesaturationEvent, OdiConfig, OdiSeverity, OdiSummary};
pub use sqi::{compute_ppg_sqi, PpgSqi};
pub use stiffness::{analyze_arterial_stiffness, ArterialStiffnessSummary, BeatStiffness};

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::{median, percentile};

/// Detected PPG pulse features across a recording.
#[derive(Debug, Clone, PartialEq)]
pub struct PpgFeatures {
    /// Sample indices of detected primary systolic peaks.
    pub systolic_peaks: Vec<usize>,
    /// Sample indices of pulse feet (diastolic minima preceding each systolic peak).
    pub pulse_onsets: Vec<usize>,
    /// Inter-beat pulse-to-pulse intervals (PPI) in milliseconds.
    pub ppi_ms: Vec<f64>,
    /// Mean pulse rate in beats per minute (`None` if fewer than 2 peaks detected).
    pub mean_pulse_rate_bpm: Option<f64>,
    /// Mean systolic upstroke (onset-to-peak) rise time in milliseconds.
    pub mean_rise_time_ms: Option<f64>,
}

/// Detects primary systolic peaks and preceding pulse feet in a PPG waveform.
///
/// Uses a zero-phase 4th-order Butterworth band-pass filter (`0.5..=8.0 Hz`) to remove
/// baseline drift and high-frequency noise, followed by adaptive peak thresholding with
/// a 300 ms physiological refractory period to suppress dicrotic-wave false positives.
pub fn analyze_ppg(samples: &[f64], sample_rate: f64) -> Result<PpgFeatures> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 25.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "PPG analysis requires sample_rate >= 25.0 Hz",
        });
    }
    if samples.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let high_cut = 8.0_f64.min(sample_rate * 0.4);
    let bp = SosCascade::butterworth_bandpass(sample_rate, 0.5, high_cut, 2)?;
    let filtered = bp.filtfilt(samples)?;

    let med = median(&filtered)?;
    let p95 = percentile(&filtered, 95.0)?;
    if p95 <= med {
        return Ok(PpgFeatures {
            systolic_peaks: Vec::new(),
            pulse_onsets: Vec::new(),
            ppi_ms: Vec::new(),
            mean_pulse_rate_bpm: None,
            mean_rise_time_ms: None,
        });
    }
    let threshold = med + 0.35 * (p95 - med);
    let refractory = ((0.300 * sample_rate).round() as usize).max(1);

    let mut systolic_peaks: Vec<usize> = Vec::new();
    for i in 1..(filtered.len() - 1) {
        if filtered[i] > threshold
            && filtered[i] >= filtered[i - 1]
            && filtered[i] > filtered[i + 1]
        {
            if let Some(&last) = systolic_peaks.last() {
                if i - last < refractory {
                    if filtered[i] > filtered[last] {
                        *systolic_peaks.last_mut().unwrap() = i;
                    }
                    continue;
                }
            }
            systolic_peaks.push(i);
        }
    }

    // Locate the preceding diastolic foot (local minimum) within 0.35 s before each systolic peak.
    let onset_lookback = ((0.350 * sample_rate).round() as usize).max(1);
    let mut pulse_onsets = Vec::with_capacity(systolic_peaks.len());
    let mut rise_times = Vec::with_capacity(systolic_peaks.len());

    for &pk in &systolic_peaks {
        let start = pk.saturating_sub(onset_lookback);
        let mut min_idx = start;
        let mut min_val = f64::INFINITY;
        for (idx, &val) in filtered.iter().enumerate().take(pk + 1).skip(start) {
            if val < min_val {
                min_val = val;
                min_idx = idx;
            }
        }
        pulse_onsets.push(min_idx);
        if pk > min_idx {
            rise_times.push((pk - min_idx) as f64 * 1000.0 / sample_rate);
        }
    }

    let ppi_ms: Vec<f64> = systolic_peaks
        .windows(2)
        .map(|w| (w[1] - w[0]) as f64 * 1000.0 / sample_rate)
        .collect();

    let mean_pulse_rate_bpm = if !ppi_ms.is_empty() {
        let mean_ppi = ppi_ms.iter().sum::<f64>() / ppi_ms.len() as f64;
        Some(60_000.0 / mean_ppi)
    } else {
        None
    };

    let mean_rise_time_ms = if !rise_times.is_empty() {
        Some(rise_times.iter().sum::<f64>() / rise_times.len() as f64)
    } else {
        None
    };

    Ok(PpgFeatures {
        systolic_peaks,
        pulse_onsets,
        ppi_ms,
        mean_pulse_rate_bpm,
        mean_rise_time_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ppg::{generate_ppg, PpgConfig};

    #[test]
    fn detects_systolic_peaks_without_dicrotic_false_positives() {
        let ppg = generate_ppg(&PpgConfig {
            pulse_rate_bpm: 72.0,
            duration_secs: 10.0,
            sample_rate: 100.0,
            dicrotic_ratio: 0.40,
            noise_std: 0.02,
            seed: 99,
        })
        .unwrap();

        let feat = analyze_ppg(ppg.signal.samples(), ppg.signal.sample_rate()).unwrap();
        assert_eq!(feat.systolic_peaks.len(), ppg.systolic_peaks.len());
        let bpm = feat.mean_pulse_rate_bpm.unwrap();
        assert!((bpm - 72.0).abs() < 1.0, "expected ~72 BPM, got {bpm}");
        let rise = feat.mean_rise_time_ms.unwrap();
        assert!(rise > 80.0 && rise < 300.0, "unexpected rise time: {rise} ms");
    }

    #[test]
    fn rejects_low_sample_rate_and_short_signal() {
        assert!(analyze_ppg(&[0.0; 50], 10.0).is_err());
        assert!(analyze_ppg(&[0.0; 5], 100.0).is_err());
    }
}
