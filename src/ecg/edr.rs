//! ECG-Derived Respiration (EDR) from single-lead ECG R-peak amplitude and QRS area modulation.

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::normalize::remove_mean;
use crate::signal::{validate_finite, validate_sample_rate, Signal};
use crate::spectral::bandpower::peak_frequency_in_band;
use crate::spectral::fft::fft_real;
use crate::window::{generate_window, window_power, WindowType};

/// Method used to extract beat-by-beat respiratory modulation from an ECG waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdrMethod {
    /// Baseline-corrected R-peak amplitude at each heartbeat.
    RPeakAmplitude,
    /// Baseline-corrected signed area integrated across the QRS complex.
    QrsArea,
}

/// Configuration for ECG-Derived Respiration (EDR) extraction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdrConfig {
    /// Beat-wise extraction method.
    pub method: EdrMethod,
    /// Target uniform sampling rate (Hz) for the interpolated EDR waveform.
    pub resample_rate_hz: f64,
    /// Half-width (ms) around each R-peak used when integrating QRS area.
    pub qrs_half_window_ms: f64,
    /// Lower respiratory frequency bound (Hz) for filtering and rate estimation.
    pub min_resp_hz: f64,
    /// Upper respiratory frequency bound (Hz) for filtering and rate estimation.
    pub max_resp_hz: f64,
}

impl Default for EdrConfig {
    fn default() -> Self {
        Self {
            method: EdrMethod::RPeakAmplitude,
            resample_rate_hz: 4.0,
            qrs_half_window_ms: 40.0,
            min_resp_hz: 0.10,
            max_resp_hz: 0.50,
        }
    }
}

/// Output of ECG-Derived Respiration extraction.
#[derive(Debug, Clone, PartialEq)]
pub struct EdrResult {
    /// Beat timestamps in seconds corresponding to each R-peak.
    pub beat_times_sec: Vec<f64>,
    /// Raw beat-wise EDR measurements (amplitude or QRS area).
    pub beat_values: Vec<f64>,
    /// Uniformly resampled, respiratory-bandpass-filtered EDR waveform.
    pub edr_signal: Signal,
    /// Estimated respiratory rate in breaths per minute from the dominant PSD peak.
    pub respiration_rate_bpm: Option<f64>,
}

fn local_pr_baseline(samples: &[f64], r_idx: usize, sample_rate: f64) -> f64 {
    let start_offset = (0.080 * sample_rate).round() as usize;
    let end_offset = (0.040 * sample_rate).round() as usize;
    if r_idx >= start_offset && start_offset > end_offset {
        let lo = r_idx - start_offset;
        let hi = r_idx - end_offset;
        let sum: f64 = samples[lo..hi].iter().copied().sum();
        sum / (hi - lo) as f64
    } else {
        0.0
    }
}

fn estimate_dominant_resp_bpm(
    edr: &[f64],
    fs: f64,
    min_hz: f64,
    max_hz: f64,
) -> Result<Option<f64>> {
    if edr.len() < 8 {
        return Ok(None);
    }
    let centered = remove_mean(edr)?;
    let win = generate_window(WindowType::Hann, centered.len())?;
    let win_energy = window_power(&win);
    let n_fft = centered.len().next_power_of_two().max(1024);
    let mut padded = vec![0.0; n_fft];
    for (i, (&x, &w)) in centered.iter().zip(win.iter()).enumerate() {
        padded[i] = x * w;
    }

    let spectrum = fft_real(&padded)?;
    let n_bins = n_fft / 2 + 1;
    let scale = 1.0 / (fs * win_energy);
    let mut freqs = Vec::with_capacity(n_bins);
    let mut psd = Vec::with_capacity(n_bins);
    for (k, bin) in spectrum.iter().take(n_bins).enumerate() {
        freqs.push(k as f64 * fs / n_fft as f64);
        let mut p = bin.norm_sqr() * scale;
        if k > 0 && k < n_fft / 2 {
            p *= 2.0;
        }
        psd.push(p);
    }

    let peak = peak_frequency_in_band(&freqs, &psd, min_hz, max_hz)?;
    Ok(peak.and_then(|(f, p)| (p > 0.0).then_some(f * 60.0)))
}

/// Extracts an ECG-Derived Respiration (EDR) waveform and estimates respiratory rate
/// from a single-lead ECG and its detected R-peak sample indices.
pub fn extract_edr(
    ecg: &[f64],
    sample_rate: f64,
    r_peaks: &[usize],
    config: EdrConfig,
) -> Result<EdrResult> {
    validate_sample_rate(sample_rate)?;
    if ecg.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(ecg)?;

    if r_peaks.len() < 4 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: r_peaks.len(),
        });
    }
    if !config.resample_rate_hz.is_finite() || config.resample_rate_hz <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "resample_rate_hz",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.qrs_half_window_ms.is_finite() || config.qrs_half_window_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "qrs_half_window_ms",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.min_resp_hz.is_finite()
        || !config.max_resp_hz.is_finite()
        || config.min_resp_hz <= 0.0
        || config.min_resp_hz >= config.max_resp_hz
        || config.max_resp_hz >= 0.5 * config.resample_rate_hz
    {
        return Err(BiosignalError::InvalidParameter {
            name: "resp_band",
            reason: "must satisfy 0 < min_resp_hz < max_resp_hz < resample_rate_hz / 2",
        });
    }

    for (k, &idx) in r_peaks.iter().enumerate() {
        if idx >= ecg.len() {
            return Err(BiosignalError::InvalidParameter {
                name: "r_peaks",
                reason: "R-peak index exceeds ECG signal length",
            });
        }
        if k > 0 && idx <= r_peaks[k - 1] {
            return Err(BiosignalError::InvalidParameter {
                name: "r_peaks",
                reason: "R-peak indices must be strictly increasing",
            });
        }
    }

    let half_w = ((config.qrs_half_window_ms * 1e-3 * sample_rate).round() as usize).max(1);
    let mut beat_times_sec = Vec::with_capacity(r_peaks.len());
    let mut beat_values = Vec::with_capacity(r_peaks.len());

    for &r_idx in r_peaks {
        beat_times_sec.push(r_idx as f64 / sample_rate);
        let base = local_pr_baseline(ecg, r_idx, sample_rate);
        let val = match config.method {
            EdrMethod::RPeakAmplitude => ecg[r_idx] - base,
            EdrMethod::QrsArea => {
                let lo = r_idx.saturating_sub(half_w);
                let hi = (r_idx + half_w).min(ecg.len() - 1);
                let area: f64 = ecg[lo..=hi].iter().map(|&v| v - base).sum::<f64>() / sample_rate;
                area
            }
        };
        beat_values.push(val);
    }

    let t_start = beat_times_sec[0];
    let t_end = *beat_times_sec.last().unwrap();
    let duration = t_end - t_start;
    let n_out = ((duration * config.resample_rate_hz).floor() as usize) + 1;
    if n_out < 4 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: n_out,
        });
    }

    // Piecewise linear interpolation of irregular beat-wise EDR onto uniform grid.
    let mut uniform = Vec::with_capacity(n_out);
    let mut seg = 0usize;
    for i in 0..n_out {
        let t = t_start + i as f64 / config.resample_rate_hz;
        while seg + 1 < beat_times_sec.len() - 1 && beat_times_sec[seg + 1] < t {
            seg += 1;
        }
        let t0 = beat_times_sec[seg];
        let t1 = beat_times_sec[seg + 1];
        let alpha = if t1 > t0 {
            ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        uniform.push(beat_values[seg] * (1.0 - alpha) + beat_values[seg + 1] * alpha);
    }

    let centered = remove_mean(&uniform)?;
    let filtered = if centered.len() >= 20 {
        let bp = SosCascade::butterworth_bandpass(
            config.resample_rate_hz,
            config.min_resp_hz,
            config.max_resp_hz,
            2,
        )?;
        bp.filtfilt(&centered)?
    } else {
        centered
    };

    let respiration_rate_bpm = estimate_dominant_resp_bpm(
        &filtered,
        config.resample_rate_hz,
        config.min_resp_hz,
        config.max_resp_hz,
    )?;
    let edr_signal = Signal::new(filtered, config.resample_rate_hz)?;

    Ok(EdrResult {
        beat_times_sec,
        beat_values,
        edr_signal,
        respiration_rate_bpm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn synthetic_modulated_ecg(
        fs: f64,
        duration_sec: f64,
        hr_bpm: f64,
        resp_hz: f64,
    ) -> (Vec<f64>, Vec<usize>) {
        let n = (fs * duration_sec).round() as usize;
        let mut ecg = vec![0.0; n];
        let rr_samples = (fs * 60.0 / hr_bpm).round() as usize;
        let mut r_peaks = Vec::new();
        let sigma_qrs = 0.012 * fs;

        let mut r = rr_samples;
        while r + rr_samples / 2 < n {
            r_peaks.push(r);
            let t_r = r as f64 / fs;
            let amp = 1.0 + 0.25 * (TAU * resp_hz * t_r).sin();
            let lo = r.saturating_sub((0.06 * fs) as usize);
            let hi = (r + (0.06 * fs) as usize).min(n - 1);
            for (i, sample) in ecg.iter_mut().enumerate().take(hi + 1).skip(lo) {
                let d = i as f64 - r as f64;
                *sample += amp * (-0.5 * (d / sigma_qrs).powi(2)).exp();
            }
            r += rr_samples;
        }
        (ecg, r_peaks)
    }

    #[test]
    fn r_peak_amplitude_edr_recovers_respiration_rate() {
        // 0.25 Hz respiration = 15.0 breaths/min
        let (ecg, r_peaks) = synthetic_modulated_ecg(250.0, 40.0, 72.0, 0.25);
        let res = extract_edr(&ecg, 250.0, &r_peaks, EdrConfig::default()).unwrap();
        let bpm = res.respiration_rate_bpm.expect("expected respiration rate");
        assert!(
            (bpm - 15.0).abs() < 1.0,
            "expected ~15.0 bpm, got {bpm:.2} bpm"
        );
    }

    #[test]
    fn qrs_area_edr_recovers_respiration_rate() {
        // 0.20 Hz respiration = 12.0 breaths/min
        let (ecg, r_peaks) = synthetic_modulated_ecg(250.0, 40.0, 68.0, 0.20);
        let cfg = EdrConfig {
            method: EdrMethod::QrsArea,
            ..EdrConfig::default()
        };
        let res = extract_edr(&ecg, 250.0, &r_peaks, cfg).unwrap();
        let bpm = res.respiration_rate_bpm.expect("expected respiration rate");
        assert!(
            (bpm - 12.0).abs() < 1.0,
            "expected ~12.0 bpm, got {bpm:.2} bpm"
        );
    }

    #[test]
    fn rejects_unsorted_or_too_few_r_peaks() {
        let ecg = vec![0.0; 500];
        assert!(extract_edr(&ecg, 100.0, &[10, 50, 90], EdrConfig::default()).is_err());
        assert!(extract_edr(&ecg, 100.0, &[10, 90, 50, 120], EdrConfig::default()).is_err());
    }
}
