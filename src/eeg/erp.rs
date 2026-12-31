//! Event-Related Potential (ERP) epoching, baseline correction, artifact rejection,
//! grand-average waveform estimation, and component latency/amplitude extraction.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Configuration for Event-Related Potential (ERP) epoching and averaging.
#[derive(Debug, Clone, PartialEq)]
pub struct ErpConfig {
    /// Pre-stimulus baseline window duration in seconds (`>= 0.0`, default `0.2` s).
    pub pre_stimulus_sec: f64,
    /// Post-stimulus response window duration in seconds (`> 0.0`, default `0.8` s).
    pub post_stimulus_sec: f64,
    /// Whether to subtract the pre-stimulus mean from each epoch (default `true`).
    pub baseline_correction: bool,
    /// Optional peak-to-peak amplitude threshold for artifact rejection (`None` disables rejection).
    pub max_peak_to_peak: Option<f64>,
}

impl Default for ErpConfig {
    fn default() -> Self {
        Self {
            pre_stimulus_sec: 0.2,
            post_stimulus_sec: 0.8,
            baseline_correction: true,
            max_peak_to_peak: None,
        }
    }
}

/// Grand-average Event-Related Potential result across stimulus-locked trials.
#[derive(Debug, Clone, PartialEq)]
pub struct ErpResult {
    /// Time axis relative to stimulus onset (`0.0` s) in seconds.
    pub times_sec: Vec<f64>,
    /// Grand-average ERP waveform across accepted trials.
    pub average: Vec<f64>,
    /// Standard error of the mean across accepted trials at each sample (`0.0` if 1 trial).
    pub std_error: Vec<f64>,
    /// Number of trials included in the grand average.
    pub accepted_trials: usize,
    /// Number of triggers skipped due to out-of-bounds boundaries or artifact rejection.
    pub rejected_trials: usize,
    /// Trigger sample indices of accepted trials.
    pub accepted_triggers: Vec<usize>,
}

/// Target polarity for ERP component peak localization (e.g., N100 vs. P300).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErpPolarity {
    /// Localize the maximum (most positive) deflection in the time window (e.g., P300).
    Positive,
    /// Localize the minimum (most negative) deflection in the time window (e.g., N100, N400).
    Negative,
}

/// Extracted ERP component summary over a target post-stimulus latency window.
#[derive(Debug, Clone, PartialEq)]
pub struct ErpComponent {
    /// Peak amplitude within the specified window.
    pub peak_amplitude: f64,
    /// Latency of the peak in seconds relative to stimulus onset.
    pub peak_latency_sec: f64,
    /// Sample index of the peak within [`ErpResult::average`].
    pub peak_index: usize,
    /// Arithmetic mean amplitude across the specified window.
    pub mean_amplitude: f64,
    /// Signed area under the ERP curve (trapezoidal integral in amplitude * seconds).
    pub area_under_curve: f64,
}

/// Extracts stimulus-locked epochs, applies optional pre-stimulus baseline correction
/// and peak-to-peak artifact rejection, and computes the grand-average ERP and standard error.
pub fn compute_erp(
    samples: &[f64],
    sample_rate: f64,
    triggers: &[usize],
    config: &ErpConfig,
) -> Result<ErpResult> {
    validate_sample_rate(sample_rate)?;
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;

    if !config.pre_stimulus_sec.is_finite() || config.pre_stimulus_sec < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "pre_stimulus_sec",
            reason: "must be finite and >= 0.0",
        });
    }
    if !config.post_stimulus_sec.is_finite() || config.post_stimulus_sec <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "post_stimulus_sec",
            reason: "must be finite and > 0.0",
        });
    }
    if let Some(limit) = config.max_peak_to_peak {
        if !limit.is_finite() || limit <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "max_peak_to_peak",
                reason: "must be finite and > 0.0 when specified",
            });
        }
    }
    if triggers.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "triggers",
            reason: "at least one stimulus trigger index is required",
        });
    }

    let pre_samples = (config.pre_stimulus_sec * sample_rate).round() as usize;
    let post_samples = (config.post_stimulus_sec * sample_rate).round() as usize;
    let epoch_len = pre_samples + post_samples + 1;

    if samples.len() < epoch_len {
        return Err(BiosignalError::InsufficientSamples {
            required: epoch_len,
            actual: samples.len(),
        });
    }

    let mut epochs: Vec<Vec<f64>> = Vec::with_capacity(triggers.len());
    let mut accepted_triggers = Vec::with_capacity(triggers.len());
    let mut rejected_trials = 0usize;

    for &trig in triggers {
        if trig < pre_samples || trig + post_samples >= samples.len() {
            rejected_trials += 1;
            continue;
        }
        let raw = &samples[(trig - pre_samples)..=(trig + post_samples)];
        let baseline = if config.baseline_correction && pre_samples > 0 {
            raw[..pre_samples].iter().sum::<f64>() / pre_samples as f64
        } else {
            0.0
        };

        let mut epoch = Vec::with_capacity(epoch_len);
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &x in raw {
            let v = x - baseline;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            epoch.push(v);
        }

        if let Some(limit) = config.max_peak_to_peak {
            if (max_v - min_v) > limit {
                rejected_trials += 1;
                continue;
            }
        }

        epochs.push(epoch);
        accepted_triggers.push(trig);
    }

    if epochs.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "triggers",
            reason: "no valid epochs remained after boundary and artifact rejection",
        });
    }

    let n_trials = epochs.len();
    let n_f = n_trials as f64;
    let mut average = vec![0.0; epoch_len];
    for ep in &epochs {
        for (avg, &v) in average.iter_mut().zip(ep.iter()) {
            *avg += v;
        }
    }
    for avg in &mut average {
        *avg /= n_f;
    }

    let mut std_error = vec![0.0; epoch_len];
    if n_trials >= 2 {
        for ep in &epochs {
            for ((se, &v), &m) in std_error.iter_mut().zip(ep.iter()).zip(average.iter()) {
                let d = v - m;
                *se += d * d;
            }
        }
        let denom = (n_f - 1.0) * n_f;
        for se in &mut std_error {
            *se = (*se / denom).sqrt();
        }
    }

    let times_sec: Vec<f64> = (0..epoch_len)
        .map(|i| (i as isize - pre_samples as isize) as f64 / sample_rate)
        .collect();

    Ok(ErpResult {
        times_sec,
        average,
        std_error,
        accepted_trials: n_trials,
        rejected_trials,
        accepted_triggers,
    })
}

/// Extracts peak amplitude, peak latency, mean amplitude, and area under the curve
/// for an ERP component within `[window_start_sec, window_end_sec]`.
pub fn extract_erp_component(
    erp: &ErpResult,
    window_start_sec: f64,
    window_end_sec: f64,
    polarity: ErpPolarity,
) -> Result<ErpComponent> {
    if erp.average.is_empty() || erp.average.len() != erp.times_sec.len() {
        return Err(BiosignalError::InvalidParameter {
            name: "erp",
            reason: "ERP average and times_sec must be non-empty and equal length",
        });
    }
    if !window_start_sec.is_finite()
        || !window_end_sec.is_finite()
        || window_end_sec <= window_start_sec
    {
        return Err(BiosignalError::InvalidParameter {
            name: "window",
            reason: "window_end_sec must be finite and > window_start_sec",
        });
    }

    let indices: Vec<usize> = erp
        .times_sec
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t >= window_start_sec && t <= window_end_sec).then_some(i))
        .collect();

    if indices.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "window",
            reason: "no ERP samples fall inside the requested latency window",
        });
    }

    let mut peak_index = indices[0];
    let mut peak_amplitude = erp.average[peak_index];
    let mut sum = 0.0;

    for &idx in &indices {
        let v = erp.average[idx];
        sum += v;
        let is_better = match polarity {
            ErpPolarity::Positive => v > peak_amplitude,
            ErpPolarity::Negative => v < peak_amplitude,
        };
        if is_better {
            peak_amplitude = v;
            peak_index = idx;
        }
    }

    let mean_amplitude = sum / indices.len() as f64;
    let mut area_under_curve = 0.0;
    for pair in indices.windows(2) {
        let dt = erp.times_sec[pair[1]] - erp.times_sec[pair[0]];
        area_under_curve += 0.5 * (erp.average[pair[0]] + erp.average[pair[1]]) * dt;
    }

    Ok(ErpComponent {
        peak_amplitude,
        peak_latency_sec: erp.times_sec[peak_index],
        peak_index,
        mean_amplitude,
        area_under_curve,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_n100_and_p300_components_and_rejects_artifact_trial() {
        let fs = 250.0;
        let n = 250 * 25;
        let mut eeg = vec![0.0; n];

        // Deterministic broadband pseudo-noise across background.
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        for s in &mut eeg {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
            *s = 2.0 * u;
        }

        // 12 stimulus triggers spaced 1.5 s apart, plus 1 corrupted trial.
        let triggers: Vec<usize> = (0..12).map(|k| 250 + k * 375).collect();
        for (trial_idx, &trig) in triggers.iter().enumerate() {
            let dc_offset = (trial_idx as f64 - 5.0) * 3.0;
            for rel in -50isize..=200isize {
                let idx = (trig as isize + rel) as usize;
                let t = rel as f64 / fs;
                // N100 at 0.10 s (-8 uV) and P300 at 0.30 s (+14 uV)
                let n100 = -8.0 * (-0.5 * ((t - 0.10) / 0.02).powi(2)).exp();
                let p300 = 14.0 * (-0.5 * ((t - 0.30) / 0.04).powi(2)).exp();
                eeg[idx] += dc_offset + n100 + p300;
            }
        }
        // Inject large artifact spike into trial 4.
        eeg[triggers[4] + 20] += 150.0;

        let cfg = ErpConfig {
            pre_stimulus_sec: 0.2,
            post_stimulus_sec: 0.8,
            baseline_correction: true,
            max_peak_to_peak: Some(80.0),
        };
        let erp = compute_erp(&eeg, fs, &triggers, &cfg).unwrap();
        assert_eq!(erp.accepted_trials, 11);
        assert_eq!(erp.rejected_trials, 1);

        let n100 = extract_erp_component(&erp, 0.06, 0.15, ErpPolarity::Negative).unwrap();
        assert!((n100.peak_latency_sec - 0.10).abs() <= 0.012);
        assert!(n100.peak_amplitude < -6.5);

        let p300 = extract_erp_component(&erp, 0.22, 0.42, ErpPolarity::Positive).unwrap();
        assert!((p300.peak_latency_sec - 0.30).abs() <= 0.016);
        assert!(p300.peak_amplitude > 12.5);
        assert!(p300.area_under_curve > 0.5);
    }

    #[test]
    fn validates_parameters_and_boundary_rejection() {
        let eeg = vec![0.0; 500];
        let cfg = ErpConfig::default();
        assert!(compute_erp(&eeg, 250.0, &[], &cfg).is_err());
        // Trigger too close to start -> all rejected -> error
        assert!(compute_erp(&eeg, 250.0, &[10], &cfg).is_err());
    }
}
