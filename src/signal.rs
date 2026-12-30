//! Core single-channel uniformly sampled physiological signal representation.

use crate::error::{BiosignalError, Result};

/// Validates that a sampling rate is finite and strictly positive.
pub fn validate_sample_rate(sample_rate: f64) -> Result<()> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        return Err(BiosignalError::InvalidSampleRate(sample_rate));
    }
    Ok(())
}

/// Validates that every sample in a slice is finite (`!is_nan() && !is_infinite()`).
pub fn validate_finite(samples: &[f64]) -> Result<()> {
    for (index, &value) in samples.iter().enumerate() {
        if !value.is_finite() {
            return Err(BiosignalError::NonFiniteSample { index });
        }
    }
    Ok(())
}

/// A uniformly sampled single-channel biomedical signal.
#[derive(Debug, Clone, PartialEq)]
pub struct Signal {
    samples: Vec<f64>,
    sample_rate: f64,
    label: Option<String>,
    unit: Option<String>,
}

impl Signal {
    /// Creates a new validated [`Signal`] with the given samples and sampling rate (Hz).
    pub fn new(samples: Vec<f64>, sample_rate: f64) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        validate_finite(&samples)?;
        Ok(Self {
            samples,
            sample_rate,
            label: None,
            unit: None,
        })
    }

    /// Attaches a human-readable channel label (e.g., `"ECG II"`, `"PPG"`).
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Attaches a physical unit string (e.g., `"mV"`, `"uV"`).
    pub fn with_unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = Some(unit.into());
        self
    }

    /// Returns the underlying sample slice.
    pub fn samples(&self) -> &[f64] {
        &self.samples
    }

    /// Consumes the signal and returns its owned sample vector.
    pub fn into_samples(self) -> Vec<f64> {
        self.samples
    }

    /// Returns the sampling rate in Hz.
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Returns the Nyquist frequency (`sample_rate / 2.0`) in Hz.
    pub fn nyquist_hz(&self) -> f64 {
        self.sample_rate * 0.5
    }

    /// Returns the optional channel label.
    pub fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    /// Returns the optional physical unit.
    pub fn unit(&self) -> Option<&str> {
        self.unit.as_deref()
    }

    /// Returns the number of samples.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Returns `true` if the signal contains zero samples.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Returns total signal duration in seconds (`len / sample_rate`).
    pub fn duration_secs(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate
    }

    /// Returns the timestamp in seconds corresponding to a sample index.
    pub fn time_at(&self, index: usize) -> f64 {
        index as f64 / self.sample_rate
    }

    /// Extracts a time-bounded sub-signal `[start_sec, end_sec)`.
    pub fn slice_seconds(&self, start_sec: f64, end_sec: f64) -> Result<Self> {
        if !start_sec.is_finite() || start_sec < 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "start_sec",
                reason: "must be finite and >= 0.0",
            });
        }
        if !end_sec.is_finite() || end_sec < start_sec {
            return Err(BiosignalError::InvalidParameter {
                name: "end_sec",
                reason: "must be finite and >= start_sec",
            });
        }

        let start_idx = ((start_sec * self.sample_rate).round() as usize).min(self.samples.len());
        let end_idx = ((end_sec * self.sample_rate).round() as usize).min(self.samples.len());

        Ok(Self {
            samples: self.samples[start_idx..end_idx].to_vec(),
            sample_rate: self.sample_rate,
            label: self.label.clone(),
            unit: self.unit.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_valid_signal_with_metadata() {
        let sig = Signal::new(vec![0.0, 0.5, 1.0, 0.5], 250.0)
            .unwrap()
            .with_label("ECG II")
            .with_unit("mV");

        assert_eq!(sig.len(), 4);
        assert!(!sig.is_empty());
        assert_eq!(sig.sample_rate(), 250.0);
        assert_eq!(sig.nyquist_hz(), 125.0);
        assert_eq!(sig.label(), Some("ECG II"));
        assert_eq!(sig.unit(), Some("mV"));
        assert!((sig.duration_secs() - 0.016).abs() < 1e-12);
        assert!((sig.time_at(2) - 0.008).abs() < 1e-12);
    }

    #[test]
    fn rejects_invalid_sample_rate_and_non_finite_values() {
        assert_eq!(
            Signal::new(vec![1.0], 0.0),
            Err(BiosignalError::InvalidSampleRate(0.0))
        );
        assert_eq!(
            Signal::new(vec![1.0], -250.0),
            Err(BiosignalError::InvalidSampleRate(-250.0))
        );
        assert_eq!(
            Signal::new(vec![1.0, f64::NAN, 2.0], 100.0),
            Err(BiosignalError::NonFiniteSample { index: 1 })
        );
        assert_eq!(
            Signal::new(vec![f64::INFINITY], 100.0),
            Err(BiosignalError::NonFiniteSample { index: 0 })
        );
    }

    #[test]
    fn slices_signal_by_seconds_preserving_metadata() {
        let samples: Vec<f64> = (0..100).map(|i| i as f64).collect();
        let sig = Signal::new(samples, 10.0)
            .unwrap()
            .with_label("PPG")
            .with_unit("au");

        let sub = sig.slice_seconds(2.0, 5.0).unwrap();
        assert_eq!(sub.len(), 30);
        assert_eq!(sub.samples()[0], 20.0);
        assert_eq!(sub.samples()[29], 49.0);
        assert_eq!(sub.label(), Some("PPG"));
        assert_eq!(sub.unit(), Some("au"));
    }

    #[test]
    fn rejects_invalid_slice_bounds() {
        let sig = Signal::new(vec![1.0, 2.0, 3.0], 10.0).unwrap();
        assert!(sig.slice_seconds(-1.0, 1.0).is_err());
        assert!(sig.slice_seconds(2.0, 1.0).is_err());
    }
}
