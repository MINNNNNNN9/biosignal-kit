//! T-Wave Alternans (TWA) quantification via the Modified Moving Average (MMA) method.
//!
//! Follows the Nearing & Verrier (2002) recursive beat-updating framework, separating
//! even and odd beats into two adaptive ST-T templates and measuring peak beat-to-beat
//! repolarization divergence.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Configuration for Modified Moving Average (MMA) T-Wave Alternans analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwaConfig {
    /// Start of the ST-T analysis window relative to each R-peak, in milliseconds.
    pub window_start_ms: f64,
    /// End of the ST-T analysis window relative to each R-peak, in milliseconds.
    pub window_end_ms: f64,
    /// Recursive template update factor (standard MMA uses `1/8 = 0.125`).
    pub update_factor: f64,
    /// Start of the pre-R isoelectric baseline window (ms, negative = before R-peak).
    pub baseline_start_ms: f64,
    /// End of the pre-R isoelectric baseline window (ms, negative = before R-peak).
    pub baseline_end_ms: f64,
}

impl Default for TwaConfig {
    fn default() -> Self {
        Self {
            window_start_ms: 80.0,
            window_end_ms: 380.0,
            update_factor: 0.125,
            baseline_start_ms: -80.0,
            baseline_end_ms: -40.0,
        }
    }
}

/// Output of Modified Moving Average (MMA) T-Wave Alternans analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct TwaResult {
    /// Final recursive ST-T template for even-indexed beats.
    pub even_template: Vec<f64>,
    /// Final recursive ST-T template for odd-indexed beats.
    pub odd_template: Vec<f64>,
    /// Pointwise absolute difference `|even_template[i] - odd_template[i]|`.
    pub alternans_waveform: Vec<f64>,
    /// Maximum beat-to-beat T-wave alternans amplitude (same units as input ECG).
    pub twa_peak_amplitude: f64,
    /// Mean absolute alternans amplitude across the ST-T window.
    pub twa_mean_amplitude: f64,
    /// Latency (ms post-R-peak) at which `twa_peak_amplitude` occurs.
    pub peak_latency_ms: f64,
    /// Total number of valid beats incorporated into the MMA templates.
    pub beats_used: usize,
}

/// Computes T-Wave Alternans (TWA) from an ECG signal and detected R-peak indices
/// using the Modified Moving Average (MMA) method.
pub fn compute_twa_mma(
    ecg: &[f64],
    sample_rate: f64,
    r_peaks: &[usize],
    config: TwaConfig,
) -> Result<TwaResult> {
    validate_sample_rate(sample_rate)?;
    if ecg.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(ecg)?;

    if !config.window_start_ms.is_finite()
        || !config.window_end_ms.is_finite()
        || config.window_start_ms < 0.0
        || config.window_start_ms >= config.window_end_ms
    {
        return Err(BiosignalError::InvalidParameter {
            name: "window_ms",
            reason: "must satisfy 0.0 <= window_start_ms < window_end_ms",
        });
    }
    if !config.update_factor.is_finite()
        || config.update_factor <= 0.0
        || config.update_factor > 1.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "update_factor",
            reason: "must be finite and in (0.0, 1.0]",
        });
    }
    if !config.baseline_start_ms.is_finite()
        || !config.baseline_end_ms.is_finite()
        || config.baseline_start_ms >= config.baseline_end_ms
        || config.baseline_end_ms > 0.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "baseline_ms",
            reason: "must satisfy baseline_start_ms < baseline_end_ms <= 0.0",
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

    let start_off = (config.window_start_ms * 1e-3 * sample_rate).round() as usize;
    let end_off = (config.window_end_ms * 1e-3 * sample_rate).round() as usize;
    if end_off <= start_off {
        return Err(BiosignalError::InvalidParameter {
            name: "window_ms",
            reason: "ST-T window spans fewer than 2 samples at this sample rate",
        });
    }
    let win_len = end_off - start_off + 1;

    let base_start_off = (-config.baseline_start_ms * 1e-3 * sample_rate).round() as usize;
    let base_end_off = (-config.baseline_end_ms * 1e-3 * sample_rate).round() as usize;

    let mut even_template: Option<Vec<f64>> = None;
    let mut odd_template: Option<Vec<f64>> = None;
    let mut even_count = 0usize;
    let mut odd_count = 0usize;

    for (beat_idx, &r) in r_peaks.iter().enumerate() {
        if r < base_start_off || r + end_off >= ecg.len() {
            continue;
        }
        let baseline = if base_start_off > base_end_off {
            let b_lo = r - base_start_off;
            let b_hi = r - base_end_off;
            ecg[b_lo..b_hi].iter().copied().sum::<f64>() / (b_hi - b_lo) as f64
        } else {
            0.0
        };

        let slice = &ecg[(r + start_off)..=(r + end_off)];
        if beat_idx % 2 == 0 {
            match &mut even_template {
                None => {
                    even_template = Some(slice.iter().map(|&v| v - baseline).collect());
                }
                Some(tmpl) => {
                    for (t, &v) in tmpl.iter_mut().zip(slice.iter()) {
                        let sample = v - baseline;
                        *t += config.update_factor * (sample - *t);
                    }
                }
            }
            even_count += 1;
        } else {
            match &mut odd_template {
                None => {
                    odd_template = Some(slice.iter().map(|&v| v - baseline).collect());
                }
                Some(tmpl) => {
                    for (t, &v) in tmpl.iter_mut().zip(slice.iter()) {
                        let sample = v - baseline;
                        *t += config.update_factor * (sample - *t);
                    }
                }
            }
            odd_count += 1;
        }
    }

    let beats_used = even_count + odd_count;
    if even_count < 2 || odd_count < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: beats_used,
        });
    }

    let even_template = even_template.unwrap();
    let odd_template = odd_template.unwrap();
    let mut alternans_waveform = Vec::with_capacity(win_len);
    let mut twa_peak_amplitude = 0.0;
    let mut peak_idx = 0usize;
    let mut sum_alt = 0.0;

    for (i, (&e, &o)) in even_template.iter().zip(odd_template.iter()).enumerate() {
        let diff = (e - o).abs();
        alternans_waveform.push(diff);
        sum_alt += diff;
        if diff > twa_peak_amplitude {
            twa_peak_amplitude = diff;
            peak_idx = i;
        }
    }

    let twa_mean_amplitude = sum_alt / win_len as f64;
    let peak_latency_ms = (start_off + peak_idx) as f64 / sample_rate * 1000.0;

    Ok(TwaResult {
        even_template,
        odd_template,
        alternans_waveform,
        twa_peak_amplitude,
        twa_mean_amplitude,
        peak_latency_ms,
        beats_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_ecg_with_twa(fs: f64, n_beats: usize, twa_amp: f64) -> (Vec<f64>, Vec<usize>) {
        let rr = (0.85 * fs).round() as usize;
        let total = (n_beats + 2) * rr;
        let mut ecg = vec![0.0; total];
        let mut r_peaks = Vec::with_capacity(n_beats);

        let t_offset = (0.240 * fs).round() as isize;
        let sigma_r = 0.012 * fs;
        let sigma_t = 0.045 * fs;

        for b in 0..n_beats {
            let r = (b + 1) * rr;
            r_peaks.push(r);
            let t_amp = if b % 2 == 0 {
                0.30 + 0.5 * twa_amp
            } else {
                0.30 - 0.5 * twa_amp
            };
            let lo = r.saturating_sub((0.1 * fs) as usize);
            let hi = (r + (0.45 * fs) as usize).min(total - 1);
            for (i, sample) in ecg.iter_mut().enumerate().take(hi + 1).skip(lo) {
                let d_r = i as f64 - r as f64;
                let d_t = i as f64 - (r as isize + t_offset) as f64;
                *sample += 1.0 * (-0.5 * (d_r / sigma_r).powi(2)).exp()
                    + t_amp * (-0.5 * (d_t / sigma_t).powi(2)).exp();
            }
        }
        (ecg, r_peaks)
    }

    #[test]
    fn detects_injected_t_wave_alternans_amplitude_and_latency() {
        let fs = 250.0;
        let (ecg, r_peaks) = synthetic_ecg_with_twa(fs, 20, 0.08);
        let res = compute_twa_mma(&ecg, fs, &r_peaks, TwaConfig::default()).unwrap();

        assert_eq!(res.beats_used, 20);
        assert!(
            (res.twa_peak_amplitude - 0.08).abs() < 0.005,
            "expected TWA ~0.08, got {}",
            res.twa_peak_amplitude
        );
        assert!(
            (res.peak_latency_ms - 240.0).abs() < 12.0,
            "expected peak latency ~240 ms, got {} ms",
            res.peak_latency_ms
        );
    }

    #[test]
    fn zero_alternans_yields_near_zero_twa() {
        let fs = 250.0;
        let (ecg, r_peaks) = synthetic_ecg_with_twa(fs, 16, 0.0);
        let res = compute_twa_mma(&ecg, fs, &r_peaks, TwaConfig::default()).unwrap();
        assert!(res.twa_peak_amplitude < 1e-6);
    }

    #[test]
    fn rejects_invalid_config_and_insufficient_beats() {
        let (ecg, r_peaks) = synthetic_ecg_with_twa(250.0, 2, 0.05);
        assert!(compute_twa_mma(&ecg, 250.0, &r_peaks, TwaConfig::default()).is_err());

        let (ecg2, r_peaks2) = synthetic_ecg_with_twa(250.0, 8, 0.05);
        assert!(compute_twa_mma(
            &ecg2,
            250.0,
            &r_peaks2,
            TwaConfig {
                update_factor: 0.0,
                ..TwaConfig::default()
            }
        )
        .is_err());
    }
}
