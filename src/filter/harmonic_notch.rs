//! Cascaded harmonic notch filter bank for suppressing powerline interference
//! (50 Hz or 60 Hz) and its integer harmonics (`2*f0`, `3*f0`, ...) below Nyquist.

use crate::error::{BiosignalError, Result};
use crate::filter::{filtfilt, Biquad};
use crate::signal::{validate_finite, validate_sample_rate};

/// A bank of cascaded second-order notch biquads targeting a fundamental mains frequency
/// and its harmonics up to `max_harmonics` (automatically capped below Nyquist).
#[derive(Debug, Clone)]
pub struct HarmonicNotchBank {
    notch_freqs_hz: Vec<f64>,
    sections: Vec<Biquad>,
}

impl HarmonicNotchBank {
    /// Builds a harmonic notch bank for `fundamental_hz` (e.g., `50.0` or `60.0` Hz),
    /// quality factor `q` (e.g., `30.0`), and up to `max_harmonics` harmonics (at least 1).
    ///
    /// Harmonics at or above `0.98 * (sample_rate / 2)` are omitted automatically.
    pub fn new(
        sample_rate: f64,
        fundamental_hz: f64,
        q: f64,
        max_harmonics: usize,
    ) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if !fundamental_hz.is_finite()
            || fundamental_hz <= 0.0
            || fundamental_hz >= 0.49 * sample_rate
        {
            return Err(BiosignalError::InvalidParameter {
                name: "fundamental_hz",
                reason: "must be finite and strictly below 0.49 * sample_rate",
            });
        }
        if !q.is_finite() || q <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "q",
                reason: "notch quality factor Q must be finite and > 0.0",
            });
        }
        if max_harmonics == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "max_harmonics",
                reason: "must be >= 1",
            });
        }

        let nyquist_margin = 0.49 * sample_rate;
        let mut notch_freqs_hz = Vec::new();
        let mut sections = Vec::new();

        for h in 1..=max_harmonics {
            let freq = fundamental_hz * h as f64;
            if freq >= nyquist_margin {
                break;
            }
            sections.push(Biquad::notch(sample_rate, freq, q)?);
            notch_freqs_hz.push(freq);
        }

        Ok(Self {
            notch_freqs_hz,
            sections,
        })
    }

    /// Returns the actual notch center frequencies (Hz) included below Nyquist.
    pub fn notch_frequencies_hz(&self) -> &[f64] {
        &self.notch_freqs_hz
    }

    /// Resets internal delay states of all notch sections.
    pub fn reset(&mut self) {
        for sec in &mut self.sections {
            sec.reset();
        }
    }

    /// Filters a single sample causally through all harmonic notch sections.
    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let mut y = x;
        for sec in &mut self.sections {
            y = sec.process_sample(y);
        }
        y
    }

    /// Filters a slice causally through all harmonic notch sections.
    pub fn filter_slice(&mut self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(samples)?;
        Ok(samples.iter().map(|&x| self.process_sample(x)).collect())
    }

    /// Applies zero-phase forward-backward notch filtering across all harmonics.
    pub fn filtfilt(&self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.len() < 4 {
            return Err(BiosignalError::InsufficientSamples {
                required: 4,
                actual: samples.len(),
            });
        }
        validate_finite(samples)?;
        let mut buf = samples.to_vec();
        for section in &self.sections {
            buf = filtfilt(&buf, section)?;
        }
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn suppresses_60hz_and_harmonics_while_preserving_physiological_signal() {
        let fs = 500.0;
        let n = 1500;
        let clean: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                1.0 * (2.0 * PI * 10.0 * t).sin() + 0.5 * (2.0 * PI * 25.0 * t).sin()
            })
            .collect();
        let noisy: Vec<f64> = clean
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let t = i as f64 / fs;
                c + 2.0 * (2.0 * PI * 60.0 * t).sin()
                    + 1.0 * (2.0 * PI * 120.0 * t).sin()
                    + 0.6 * (2.0 * PI * 180.0 * t).sin()
            })
            .collect();

        // fs = 500 -> Nyquist = 250 Hz -> 60, 120, 180, 240 Hz (4 harmonics)
        let bank = HarmonicNotchBank::new(fs, 60.0, 30.0, 6).unwrap();
        assert_eq!(bank.notch_frequencies_hz(), &[60.0, 120.0, 180.0, 240.0]);

        let filtered = bank.filtfilt(&noisy).unwrap();
        let mse: f64 = filtered[250..1250]
            .iter()
            .zip(clean[250..1250].iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / 1000.0;
        assert!(mse < 0.005, "expected harmonics suppressed (MSE < 0.005), got {mse}");
    }

    #[test]
    fn rejects_invalid_fundamental_q_or_harmonics() {
        assert!(HarmonicNotchBank::new(100.0, 60.0, 30.0, 3).is_err());
        assert!(HarmonicNotchBank::new(500.0, 60.0, 0.0, 3).is_err());
        assert!(HarmonicNotchBank::new(500.0, 60.0, 30.0, 0).is_err());
    }
}
