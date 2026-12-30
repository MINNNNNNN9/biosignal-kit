//! Synthetic photoplethysmogram (PPG) arterial pulse waveform generator.

use crate::error::{BiosignalError, Result};
use crate::signal::Signal;
use crate::synth::{duration_to_len, DeterministicRng};

/// Configuration for synthetic PPG generation.
#[derive(Debug, Clone)]
pub struct PpgConfig {
    /// Mean pulse rate in beats per minute (valid range: `30.0..=220.0`).
    pub pulse_rate_bpm: f64,
    /// Total signal duration in seconds.
    pub duration_secs: f64,
    /// Sampling rate in Hz.
    pub sample_rate: f64,
    /// Relative amplitude of the diastolic (dicrotic) reflection wave (`0.0..=0.8`).
    pub dicrotic_ratio: f64,
    /// Optional additive Gaussian white noise standard deviation.
    pub noise_std: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl Default for PpgConfig {
    fn default() -> Self {
        Self {
            pulse_rate_bpm: 70.0,
            duration_secs: 10.0,
            sample_rate: 100.0,
            dicrotic_ratio: 0.35,
            noise_std: 0.0,
            seed: 42,
        }
    }
}

/// Generated synthetic PPG waveform bundled with ground-truth systolic peak indices.
#[derive(Debug, Clone)]
pub struct SyntheticPpg {
    /// Synthesized PPG signal (arbitrary units).
    pub signal: Signal,
    /// Ground-truth systolic peak sample indices.
    pub systolic_peaks: Vec<usize>,
}

/// Evaluates a single PPG pulse cycle parameterized by normalized beat phase `u in [0, 1)`.
fn ppg_pulse(u: f64, dicrotic_ratio: f64) -> f64 {
    let sys_z = (u - 0.22) / 0.085;
    let dia_z = (u - 0.52) / 0.12;
    (-0.5 * sys_z * sys_z).exp() + dicrotic_ratio * (-0.5 * dia_z * dia_z).exp()
}

/// Generates a synthetic PPG signal with known systolic peak locations.
pub fn generate_ppg(config: &PpgConfig) -> Result<SyntheticPpg> {
    if !config.pulse_rate_bpm.is_finite() || !(30.0..=220.0).contains(&config.pulse_rate_bpm) {
        return Err(BiosignalError::InvalidParameter {
            name: "pulse_rate_bpm",
            reason: "must be finite and within [30.0, 220.0] BPM",
        });
    }
    if !config.dicrotic_ratio.is_finite() || !(0.0..=0.8).contains(&config.dicrotic_ratio) {
        return Err(BiosignalError::InvalidParameter {
            name: "dicrotic_ratio",
            reason: "must be finite and within [0.0, 0.8]",
        });
    }
    if !config.noise_std.is_finite() || config.noise_std < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "noise_std",
            reason: "must be finite and >= 0.0",
        });
    }

    let len = duration_to_len(config.duration_secs, config.sample_rate)?;
    let period = 60.0 / config.pulse_rate_bpm;
    let mut rng = DeterministicRng::new(config.seed);

    let mut samples = Vec::with_capacity(len);
    for i in 0..len {
        let t = i as f64 / config.sample_rate;
        let phase = (t % period) / period;
        let mut val = ppg_pulse(phase, config.dicrotic_ratio);
        if config.noise_std > 0.0 {
            val += rng.next_gaussian() * config.noise_std;
        }
        samples.push(val);
    }

    let mut systolic_peaks = Vec::new();
    let mut beat_start = 0.0;
    while beat_start + 0.22 * period < config.duration_secs {
        let idx = ((beat_start + 0.22 * period) * config.sample_rate).round() as usize;
        if idx < len {
            systolic_peaks.push(idx);
        }
        beat_start += period;
    }

    let signal = Signal::new(samples, config.sample_rate)?
        .with_label("Synthetic PPG")
        .with_unit("au");

    Ok(SyntheticPpg {
        signal,
        systolic_peaks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_expected_ppg_peaks_and_positive_morphology() {
        let cfg = PpgConfig {
            pulse_rate_bpm: 60.0,
            duration_secs: 5.0,
            sample_rate: 100.0,
            ..Default::default()
        };
        let ppg = generate_ppg(&cfg).unwrap();
        assert_eq!(ppg.signal.len(), 500);
        assert_eq!(ppg.systolic_peaks.len(), 5);
        for &idx in &ppg.systolic_peaks {
            assert!(ppg.signal.samples()[idx] > 0.95);
        }
    }

    #[test]
    fn rejects_invalid_dicrotic_ratio() {
        let cfg = PpgConfig {
            dicrotic_ratio: 1.5,
            ..Default::default()
        };
        assert!(generate_ppg(&cfg).is_err());
    }
}
