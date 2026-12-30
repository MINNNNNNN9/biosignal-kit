//! Synthetic ECG PQRST waveform generator using a 5-Gaussian beat morphology model.

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::signal::Signal;
use crate::synth::{duration_to_len, DeterministicRng};

/// Configuration for synthetic ECG generation.
#[derive(Debug, Clone)]
pub struct EcgConfig {
    /// Mean heart rate in beats per minute (valid range: `20.0..=240.0`).
    pub heart_rate_bpm: f64,
    /// Total signal duration in seconds.
    pub duration_secs: f64,
    /// Sampling rate in Hz.
    pub sample_rate: f64,
    /// Optional additive Gaussian white noise standard deviation (mV).
    pub noise_std: f64,
    /// Optional respiratory baseline wander amplitude (mV).
    pub baseline_wander_amp: f64,
    /// Optional powerline interference frequency (Hz, e.g., 50.0 or 60.0) and amplitude (mV).
    pub powerline_interference: Option<(f64, f64)>,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for EcgConfig {
    fn default() -> Self {
        Self {
            heart_rate_bpm: 72.0,
            duration_secs: 10.0,
            sample_rate: 250.0,
            noise_std: 0.0,
            baseline_wander_amp: 0.0,
            powerline_interference: None,
            seed: 42,
        }
    }
}

/// Generated synthetic ECG signal bundled with exact ground-truth R-peak sample indices.
#[derive(Debug, Clone)]
pub struct SyntheticEcg {
    /// Synthesized ECG waveform (in mV).
    pub signal: Signal,
    /// Ground-truth R-peak sample indices.
    pub r_peaks: Vec<usize>,
}

/// Evaluates a single PQRST beat morphology centered at `dt = 0.0` (R-peak at `dt = 0`).
fn pqrst_beat(dt: f64) -> f64 {
    // (offset_sec, amplitude_mV, width_sec)
    const WAVES: [(f64, f64, f64); 5] = [
        (-0.16, 0.12, 0.025), // P wave
        (-0.04, -0.15, 0.010), // Q wave
        (0.00, 1.20, 0.012),  // R wave
        (0.04, -0.25, 0.012), // S wave
        (0.24, 0.30, 0.045),  // T wave
    ];
    let mut sum = 0.0;
    for &(center, amp, width) in &WAVES {
        let z = (dt - center) / width;
        sum += amp * (-0.5 * z * z).exp();
    }
    sum
}

/// Generates a synthetic ECG signal with known R-peak locations.
pub fn generate_ecg(config: &EcgConfig) -> Result<SyntheticEcg> {
    if !config.heart_rate_bpm.is_finite() || !(20.0..=240.0).contains(&config.heart_rate_bpm) {
        return Err(BiosignalError::InvalidParameter {
            name: "heart_rate_bpm",
            reason: "must be finite and within [20.0, 240.0] BPM",
        });
    }
    if !config.noise_std.is_finite() || config.noise_std < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "noise_std",
            reason: "must be finite and >= 0.0",
        });
    }
    if !config.baseline_wander_amp.is_finite() || config.baseline_wander_amp < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "baseline_wander_amp",
            reason: "must be finite and >= 0.0",
        });
    }

    let len = duration_to_len(config.duration_secs, config.sample_rate)?;
    let rr_sec = 60.0 / config.heart_rate_bpm;

    // Place first R-peak at half an RR interval so the leading P wave is intact.
    let mut beat_times = Vec::new();
    let mut t_peak = 0.5 * rr_sec;
    while t_peak < config.duration_secs {
        beat_times.push(t_peak);
        t_peak += rr_sec;
    }

    let r_peaks: Vec<usize> = beat_times
        .iter()
        .map(|&t| (t * config.sample_rate).round() as usize)
        .filter(|&idx| idx < len)
        .collect();

    let mut rng = DeterministicRng::new(config.seed);
    let mut samples = vec![0.0; len];

    for (i, sample) in samples.iter_mut().enumerate() {
        let t = i as f64 / config.sample_rate;
        let mut val = 0.0;
        for &bt in &beat_times {
            let dt = t - bt;
            if dt.abs() < 0.45 {
                val += pqrst_beat(dt);
            }
        }
        if config.baseline_wander_amp > 0.0 {
            val += config.baseline_wander_amp
                * (0.7 * (TAU * 0.2 * t).sin() + 0.3 * (TAU * 0.35 * t + 0.5).sin());
        }
        if let Some((freq, amp)) = config.powerline_interference {
            val += amp * (TAU * freq * t).sin();
        }
        if config.noise_std > 0.0 {
            val += rng.next_gaussian() * config.noise_std;
        }
        *sample = val;
    }

    let signal = Signal::new(samples, config.sample_rate)?
        .with_label("Synthetic ECG")
        .with_unit("mV");

    Ok(SyntheticEcg { signal, r_peaks })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_r_peak_count_and_amplitudes() {
        let cfg = EcgConfig {
            heart_rate_bpm: 60.0,
            duration_secs: 10.0,
            sample_rate: 250.0,
            ..Default::default()
        };
        let ecg = generate_ecg(&cfg).unwrap();
        assert_eq!(ecg.signal.len(), 2500);
        assert_eq!(ecg.r_peaks.len(), 10);

        for &idx in &ecg.r_peaks {
            let v = ecg.signal.samples()[idx];
            assert!(v > 1.0, "expected R-peak > 1.0 mV, got {v}");
        }
    }

    #[test]
    fn rejects_out_of_range_heart_rate() {
        let cfg = EcgConfig {
            heart_rate_bpm: 5.0,
            ..Default::default()
        };
        assert!(generate_ecg(&cfg).is_err());
    }
}
