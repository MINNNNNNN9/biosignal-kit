//! Electrooculogram (EOG) analysis: blink detection, saccade velocity/amplitude
//! detection, and OLS linear-regression ocular artifact removal from EEG channels.

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::median;

/// Configuration for EOG blink and saccade detection.
#[derive(Debug, Clone, PartialEq)]
pub struct EogConfig {
    /// Lower band-pass cutoff for blink detection in Hz (default `0.5`).
    pub blink_low_hz: f64,
    /// Upper band-pass cutoff for blink detection in Hz (default `10.0`).
    pub blink_high_hz: f64,
    /// Robust z-score threshold for blink peaks (default `3.0`).
    pub blink_threshold_z: f64,
    /// Minimum physiological blink duration in seconds (default `0.05`).
    pub min_blink_duration_sec: f64,
    /// Maximum physiological blink duration in seconds (default `0.7`).
    pub max_blink_duration_sec: f64,
    /// Minimum separation between consecutive blink peaks in seconds (default `0.25`).
    pub min_blink_separation_sec: f64,
    /// Robust z-score threshold on absolute eye velocity for saccade detection (default `3.5`).
    pub saccade_velocity_threshold_z: f64,
    /// Minimum saccade duration in seconds (default `0.015`).
    pub min_saccade_duration_sec: f64,
    /// Maximum saccade duration in seconds (default `0.25`).
    pub max_saccade_duration_sec: f64,
}

impl Default for EogConfig {
    fn default() -> Self {
        Self {
            blink_low_hz: 0.5,
            blink_high_hz: 10.0,
            blink_threshold_z: 3.0,
            min_blink_duration_sec: 0.05,
            max_blink_duration_sec: 0.7,
            min_blink_separation_sec: 0.25,
            saccade_velocity_threshold_z: 3.5,
            min_saccade_duration_sec: 0.015,
            max_saccade_duration_sec: 0.25,
        }
    }
}

/// Detected vertical EOG eye blink event.
#[derive(Debug, Clone, PartialEq)]
pub struct EogBlink {
    /// Sample index of the blink peak deflection.
    pub peak_index: usize,
    /// Sample index of blink onset.
    pub start_index: usize,
    /// Sample index of blink offset.
    pub end_index: usize,
    /// Blink duration in seconds.
    pub duration_sec: f64,
    /// Peak amplitude in the band-passed EOG channel (signed).
    pub peak_amplitude: f64,
}

/// Detected rapid eye movement (saccade) event.
#[derive(Debug, Clone, PartialEq)]
pub struct EogSaccade {
    /// Sample index of saccade onset.
    pub start_index: usize,
    /// Sample index of saccade offset.
    pub end_index: usize,
    /// Sample index of peak eye velocity.
    pub peak_velocity_index: usize,
    /// Saccade duration in seconds.
    pub duration_sec: f64,
    /// Net amplitude shift (`filtered[end] - filtered[start]`).
    pub amplitude: f64,
    /// Peak signed velocity in signal units per second.
    pub peak_velocity: f64,
}

/// Result of OLS linear-regression ocular artifact removal from an EEG channel.
#[derive(Debug, Clone, PartialEq)]
pub struct EogRegressionResult {
    /// EEG signal after subtracting projected EOG components.
    pub cleaned_eeg: Vec<f64>,
    /// Fitted OLS regression weights for each EOG reference channel.
    pub coefficients: Vec<f64>,
    /// Fraction of EEG variance explained by the EOG reference channels `[0, 1]`.
    pub r_squared: f64,
}

fn robust_scale(values: &[f64]) -> Result<(f64, f64)> {
    let med = median(values)?;
    let abs_dev: Vec<f64> = values.iter().map(|&v| (v - med).abs()).collect();
    let mad = median(&abs_dev)?;
    let sigma = if mad > 1e-12 {
        mad / 0.674_489_750_196_081_7
    } else {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let var = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
        var.sqrt()
    };
    Ok((med, sigma))
}

/// Detects eye blinks in a vertical EOG (VEOG) channel using band-pass filtering
/// and robust MAD-based amplitude thresholding.
pub fn detect_blinks(
    veog: &[f64],
    sample_rate: f64,
    config: &EogConfig,
) -> Result<Vec<EogBlink>> {
    validate_sample_rate(sample_rate)?;
    if veog.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: veog.len(),
        });
    }
    validate_finite(veog)?;
    if !config.blink_threshold_z.is_finite() || config.blink_threshold_z <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "blink_threshold_z",
            reason: "must be finite and > 0.0",
        });
    }

    let high = config.blink_high_hz.min(sample_rate * 0.45);
    let low = config.blink_low_hz.min(high * 0.5);
    let bp = SosCascade::butterworth_bandpass(sample_rate, low, high, 2)?;
    let filtered = bp.filtfilt(veog)?;

    let (med, sigma) = robust_scale(&filtered)?;
    if sigma <= 1e-12 {
        return Ok(Vec::new());
    }

    let z_abs: Vec<f64> = filtered.iter().map(|&x| (x - med).abs() / sigma).collect();
    let half_thr = 0.4 * config.blink_threshold_z;
    let min_sep = ((config.min_blink_separation_sec * sample_rate).round() as usize).max(1);

    let mut blinks: Vec<EogBlink> = Vec::new();
    let mut i = 1;
    while i + 1 < z_abs.len() {
        if z_abs[i] >= config.blink_threshold_z
            && z_abs[i] >= z_abs[i - 1]
            && z_abs[i] > z_abs[i + 1]
        {
            let mut start = i;
            while start > 0 && z_abs[start] > half_thr {
                start -= 1;
            }
            let mut end = i;
            while end + 1 < z_abs.len() && z_abs[end] > half_thr {
                end += 1;
            }
            let duration_sec = (end - start) as f64 / sample_rate;
            if duration_sec >= config.min_blink_duration_sec
                && duration_sec <= config.max_blink_duration_sec
            {
                let candidate = EogBlink {
                    peak_index: i,
                    start_index: start,
                    end_index: end,
                    duration_sec,
                    peak_amplitude: filtered[i],
                };
                if let Some(last) = blinks.last_mut() {
                    if candidate.peak_index - last.peak_index < min_sep {
                        if candidate.peak_amplitude.abs() > last.peak_amplitude.abs() {
                            *last = candidate;
                        }
                        i = end + 1;
                        continue;
                    }
                }
                blinks.push(candidate);
            }
            i = end + 1;
        } else {
            i += 1;
        }
    }

    Ok(blinks)
}

/// Detects rapid eye movements (saccades) in a horizontal or vertical EOG channel
/// using low-pass smoothing and robust eye-velocity thresholding.
pub fn detect_saccades(
    eog: &[f64],
    sample_rate: f64,
    config: &EogConfig,
) -> Result<Vec<EogSaccade>> {
    validate_sample_rate(sample_rate)?;
    if eog.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: eog.len(),
        });
    }
    validate_finite(eog)?;
    if !config.saccade_velocity_threshold_z.is_finite()
        || config.saccade_velocity_threshold_z <= 0.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "saccade_velocity_threshold_z",
            reason: "must be finite and > 0.0",
        });
    }

    let lp_cut = 20.0_f64.min(sample_rate * 0.4);
    let lp = SosCascade::butterworth_lowpass(sample_rate, lp_cut, 2)?;
    let smoothed = lp.filtfilt(eog)?;

    let n = smoothed.len();
    let mut velocity = vec![0.0; n];
    for i in 1..(n - 1) {
        velocity[i] = 0.5 * (smoothed[i + 1] - smoothed[i - 1]) * sample_rate;
    }

    let (_, sigma_v) = robust_scale(&velocity)?;
    if sigma_v <= 1e-12 {
        return Ok(Vec::new());
    }

    let mut saccades = Vec::new();
    let mut i = 1;
    while i + 1 < n {
        if velocity[i].abs() / sigma_v >= config.saccade_velocity_threshold_z {
            let start = i;
            let mut peak_idx = i;
            let mut peak_abs = velocity[i].abs();
            while i + 1 < n && velocity[i].abs() / sigma_v >= config.saccade_velocity_threshold_z {
                if velocity[i].abs() > peak_abs {
                    peak_abs = velocity[i].abs();
                    peak_idx = i;
                }
                i += 1;
            }
            let end = i.saturating_sub(1).max(start);
            let duration_sec = (end - start).max(1) as f64 / sample_rate;
            if duration_sec >= config.min_saccade_duration_sec
                && duration_sec <= config.max_saccade_duration_sec
            {
                saccades.push(EogSaccade {
                    start_index: start,
                    end_index: end,
                    peak_velocity_index: peak_idx,
                    duration_sec,
                    amplitude: smoothed[end] - smoothed[start],
                    peak_velocity: velocity[peak_idx],
                });
            }
        } else {
            i += 1;
        }
    }

    Ok(saccades)
}

/// Removes ocular artifacts from a single EEG channel by ordinary least-squares (OLS)
/// regression against one or more simultaneously recorded EOG reference channels.
pub fn regress_out_eog(eeg: &[f64], eog_channels: &[&[f64]]) -> Result<EogRegressionResult> {
    if eeg.len() < 4 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: eeg.len(),
        });
    }
    validate_finite(eeg)?;
    if eog_channels.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "eog_channels",
            reason: "at least one EOG reference channel is required",
        });
    }
    let n = eeg.len();
    for ch in eog_channels {
        if ch.len() != n {
            return Err(BiosignalError::LengthMismatch {
                expected: n,
                actual: ch.len(),
            });
        }
        validate_finite(ch)?;
    }

    let k = eog_channels.len();
    let eeg_mean = eeg.iter().sum::<f64>() / n as f64;
    let eog_means: Vec<f64> = eog_channels
        .iter()
        .map(|ch| ch.iter().sum::<f64>() / n as f64)
        .collect();

    // Form normal equations: (X^T X) beta = X^T y on zero-mean centered data.
    let mut xtx = vec![vec![0.0; k]; k];
    let mut xty = vec![0.0; k];
    let mut ss_tot = 0.0;

    for t in 0..n {
        let yt = eeg[t] - eeg_mean;
        ss_tot += yt * yt;
        for i in 0..k {
            let xi = eog_channels[i][t] - eog_means[i];
            xty[i] += xi * yt;
            for j in i..k {
                let xj = eog_channels[j][t] - eog_means[j];
                xtx[i][j] += xi * xj;
            }
        }
    }
    for i in 0..k {
        for j in 0..i {
            xtx[i][j] = xtx[j][i];
        }
        // Tiny Tikhonov stabilization for collinear or near-constant EOG channels.
        xtx[i][i] += 1e-12;
    }

    let coefficients = solve_linear_system(&mut xtx, &mut xty)?;

    let mut cleaned_eeg = Vec::with_capacity(n);
    let mut ss_res = 0.0;
    for t in 0..n {
        let mut proj_raw = 0.0;
        let mut proj_centered = 0.0;
        for (i, &beta) in coefficients.iter().enumerate() {
            proj_raw += beta * eog_channels[i][t];
            proj_centered += beta * (eog_channels[i][t] - eog_means[i]);
        }
        let cleaned = eeg[t] - proj_raw;
        let resid = (eeg[t] - eeg_mean) - proj_centered;
        ss_res += resid * resid;
        cleaned_eeg.push(cleaned);
    }

    let r_squared = if ss_tot > 1e-18 {
        (1.0 - ss_res / ss_tot).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(EogRegressionResult {
        cleaned_eeg,
        coefficients,
        r_squared,
    })
}

fn solve_linear_system(a: &mut [Vec<f64>], b: &mut [f64]) -> Result<Vec<f64>> {
    let k = b.len();
    for col in 0..k {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > max_val {
                max_val = r_vals[col].abs();
                pivot_row = row;
            }
        }
        if max_val <= 1e-18 {
            return Err(BiosignalError::InvalidParameter {
                name: "eog_channels",
                reason: "singular EOG covariance matrix in OLS regression",
            });
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let pivot = a[col][col];
        for row in (col + 1)..k {
            let factor = a[row][col] / pivot;
            for c in col..k {
                a[row][c] -= factor * a[col][c];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0; k];
    for row in (0..k).rev() {
        let mut sum = b[row];
        for c in (row + 1)..k {
            sum -= a[row][c] * x[c];
        }
        x[row] = sum / a[row][row];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn detects_synthetic_blinks_and_saccades() {
        let fs = 200.0;
        let n = 200 * 10;
        let mut veog = vec![0.0; n];
        let mut heog = vec![0.0; n];

        // Small deterministic noise
        let mut state: u64 = 0x55AA_1234_9876_5432;
        for i in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
            veog[i] = 2.0 * u;
            heog[i] = 1.5 * u;
        }

        // Inject 3 Gaussian blinks at t = 2.0, 5.0, 8.0 s (width ~80 ms, amplitude 150 uV).
        for &t0 in &[2.0_f64, 5.0, 8.0] {
            for (i, sample) in veog.iter_mut().enumerate() {
                let t = i as f64 / fs;
                *sample += 150.0 * (-0.5 * ((t - t0) / 0.06).powi(2)).exp();
            }
        }

        // Inject 2 rapid sigmoid saccade steps in HEOG at t = 3.0 s (+120 uV) and t = 7.0 s (-120 uV).
        for (i, sample) in heog.iter_mut().enumerate() {
            let t = i as f64 / fs;
            *sample += 120.0 / (1.0 + (-(t - 3.0) / 0.015).exp());
            *sample -= 120.0 / (1.0 + (-(t - 7.0) / 0.015).exp());
        }

        let cfg = EogConfig::default();
        let blinks = detect_blinks(&veog, fs, &cfg).unwrap();
        assert_eq!(blinks.len(), 3, "expected 3 blinks, got {blinks:?}");

        let saccades = detect_saccades(&heog, fs, &cfg).unwrap();
        assert_eq!(saccades.len(), 2, "expected 2 saccades, got {saccades:?}");
        assert!(saccades[0].amplitude > 60.0);
        assert!(saccades[1].amplitude < -60.0);
    }

    #[test]
    fn ols_regression_removes_eog_contamination_from_eeg() {
        let fs = 200.0;
        let n = 1000;
        let mut clean_eeg = Vec::with_capacity(n);
        let mut veog = Vec::with_capacity(n);
        let mut heog = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64 / fs;
            clean_eeg.push(10.0 * (2.0 * PI * 10.0 * t).sin());
            veog.push(120.0 * (-0.5 * ((t - 2.0) / 0.08).powi(2)).exp());
            heog.push(80.0 / (1.0 + (-(t - 3.5) / 0.02).exp()));
        }

        let contaminated: Vec<f64> = (0..n)
            .map(|i| clean_eeg[i] + 0.35 * veog[i] - 0.20 * heog[i])
            .collect();

        let res = regress_out_eog(&contaminated, &[&veog, &heog]).unwrap();
        assert!((res.coefficients[0] - 0.35).abs() < 0.02);
        assert!((res.coefficients[1] + 0.20).abs() < 0.02);
        assert!(res.r_squared > 0.7);

        let mse: f64 = res
            .cleaned_eeg
            .iter()
            .zip(clean_eeg.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64;
        assert!(mse < 1.0, "expected low residual MSE, got {mse}");
    }
}
