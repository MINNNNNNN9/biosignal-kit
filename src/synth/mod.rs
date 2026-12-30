//! Deterministic synthetic physiological signal and noise generators.
//!
//! All stochastic generators use an explicit seed (xorshift64* + Box-Muller)
//! so tests and benchmarks are 100% reproducible without external crate dependencies.

pub mod ecg;
pub mod ppg;

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_sample_rate, Signal};

/// Lightweight deterministic PRNG (xorshift64*) for reproducible noise synthesis.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    /// Creates a new PRNG with the given seed (zero is remapped to a non-zero constant).
    pub fn new(seed: u64) -> Self {
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    /// Generates the next `u64` pseudorandom value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Generates a uniform float in `(0.0, 1.0)`.
    pub fn next_f64_open(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.clamp(1e-15, 1.0 - 1e-15)
    }

    /// Generates a standard normal `N(0, 1)` sample via the Box-Muller transform.
    pub fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64_open();
        let u2 = self.next_f64_open();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Validates duration and returns the corresponding sample count.
pub(crate) fn duration_to_len(duration_secs: f64, sample_rate: f64) -> Result<usize> {
    validate_sample_rate(sample_rate)?;
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "duration_secs",
            reason: "must be finite and > 0.0",
        });
    }
    let len = (duration_secs * sample_rate).round() as usize;
    if len == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "duration_secs",
            reason: "duration is too short to produce at least one sample",
        });
    }
    Ok(len)
}

/// Generates a pure sine wave `amplitude * sin(2 * pi * freq_hz * t + phase_rad)`.
pub fn sine_wave(
    freq_hz: f64,
    amplitude: f64,
    phase_rad: f64,
    duration_secs: f64,
    sample_rate: f64,
) -> Result<Signal> {
    if !freq_hz.is_finite() || freq_hz < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "freq_hz",
            reason: "must be finite and >= 0.0",
        });
    }
    if !amplitude.is_finite() || !phase_rad.is_finite() {
        return Err(BiosignalError::InvalidParameter {
            name: "amplitude/phase_rad",
            reason: "must be finite",
        });
    }
    let len = duration_to_len(duration_secs, sample_rate)?;
    let samples: Vec<f64> = (0..len)
        .map(|i| {
            let t = i as f64 / sample_rate;
            amplitude * (TAU * freq_hz * t + phase_rad).sin()
        })
        .collect();
    Signal::new(samples, sample_rate)
}

/// Generates deterministic zero-mean Gaussian white noise with standard deviation `std_dev`.
pub fn gaussian_noise(
    std_dev: f64,
    duration_secs: f64,
    sample_rate: f64,
    seed: u64,
) -> Result<Signal> {
    if !std_dev.is_finite() || std_dev < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "std_dev",
            reason: "must be finite and >= 0.0",
        });
    }
    let len = duration_to_len(duration_secs, sample_rate)?;
    let mut rng = DeterministicRng::new(seed);
    let samples: Vec<f64> = (0..len).map(|_| rng.next_gaussian() * std_dev).collect();
    Signal::new(samples, sample_rate)
}

/// Generates low-frequency respiratory baseline wander (sum of 0.15 Hz and 0.30 Hz drift).
pub fn baseline_wander(
    amplitude: f64,
    duration_secs: f64,
    sample_rate: f64,
) -> Result<Signal> {
    if !amplitude.is_finite() || amplitude < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "amplitude",
            reason: "must be finite and >= 0.0",
        });
    }
    let len = duration_to_len(duration_secs, sample_rate)?;
    let samples: Vec<f64> = (0..len)
        .map(|i| {
            let t = i as f64 / sample_rate;
            amplitude * (0.7 * (TAU * 0.15 * t).sin() + 0.3 * (TAU * 0.30 * t + 0.8).sin())
        })
        .collect();
    Signal::new(samples, sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::{mean, std_dev};

    #[test]
    fn sine_wave_has_expected_length_and_peak() {
        let sig = sine_wave(10.0, 2.0, 0.0, 1.0, 1000.0).unwrap();
        assert_eq!(sig.len(), 1000);
        let max_v = sig
            .samples()
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((max_v - 2.0).abs() < 1e-3);
    }

    #[test]
    fn gaussian_noise_is_reproducible_and_matches_distribution() {
        let a = gaussian_noise(0.5, 10.0, 500.0, 42).unwrap();
        let b = gaussian_noise(0.5, 10.0, 500.0, 42).unwrap();
        assert_eq!(a, b);
        assert!(mean(a.samples()).unwrap().abs() < 0.05);
        assert!((std_dev(a.samples()).unwrap() - 0.5).abs() < 0.05);
    }

    #[test]
    fn baseline_wander_stays_bounded_by_amplitude() {
        let sig = baseline_wander(0.4, 20.0, 100.0).unwrap();
        assert_eq!(sig.len(), 2000);
        assert!(sig.samples().iter().all(|&x| x.abs() <= 0.4001));
    }
}
