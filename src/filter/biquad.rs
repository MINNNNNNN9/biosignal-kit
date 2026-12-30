//! Second-order IIR (biquad) digital filters using Direct Form II Transposed.

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// A second-order IIR biquad filter with normalized coefficients (`a0 = 1.0`).
#[derive(Debug, Clone)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

fn validate_cutoff_and_q(sample_rate: f64, freq_hz: f64, q: f64) -> Result<()> {
    validate_sample_rate(sample_rate)?;
    if !freq_hz.is_finite() || freq_hz <= 0.0 || freq_hz >= sample_rate * 0.5 {
        return Err(BiosignalError::InvalidParameter {
            name: "freq_hz",
            reason: "must be strictly between 0 and Nyquist frequency (sample_rate / 2)",
        });
    }
    if !q.is_finite() || q <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "q",
            reason: "quality factor must be finite and > 0.0",
        });
    }
    Ok(())
}

impl Biquad {
    /// Constructs a biquad from unnormalized transfer function coefficients.
    pub fn from_coefficients(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Result<Self> {
        if !a0.is_finite() || a0 == 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "a0",
                reason: "must be finite and non-zero",
            });
        }
        Ok(Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
            z1: 0.0,
            z2: 0.0,
        })
    }

    /// Designs a 2nd-order low-pass biquad filter (use `q = FRAC_1_SQRT_2` for Butterworth).
    pub fn lowpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Result<Self> {
        validate_cutoff_and_q(sample_rate, cutoff_hz, q)?;
        let w0 = TAU * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);

        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = (1.0 - cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_coefficients(b0, b1, b2, a0, a1, a2)
    }

    /// Designs a 2nd-order high-pass biquad filter (use `q = FRAC_1_SQRT_2` for Butterworth).
    pub fn highpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Result<Self> {
        validate_cutoff_and_q(sample_rate, cutoff_hz, q)?;
        let w0 = TAU * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);

        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = (1.0 + cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_coefficients(b0, b1, b2, a0, a1, a2)
    }

    /// Designs a constant-0-dB-peak-gain band-pass biquad filter centered at `center_hz`.
    pub fn bandpass(sample_rate: f64, center_hz: f64, q: f64) -> Result<Self> {
        validate_cutoff_and_q(sample_rate, center_hz, q)?;
        let w0 = TAU * center_hz / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);

        let b0 = alpha;
        let b1 = 0.0;
        let b2 = -alpha;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_coefficients(b0, b1, b2, a0, a1, a2)
    }

    /// Designs a narrow band-stop (notch) filter (e.g., 50 Hz or 60 Hz powerline hum removal).
    pub fn notch(sample_rate: f64, notch_hz: f64, q: f64) -> Result<Self> {
        validate_cutoff_and_q(sample_rate, notch_hz, q)?;
        let w0 = TAU * notch_hz / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);

        let b0 = 1.0;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        Self::from_coefficients(b0, b1, b2, a0, a1, a2)
    }

    /// Resets the internal filter delay state to zero.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Processes a single sample using Direct Form II Transposed.
    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Filters a slice of samples causally (resetting state before processing).
    pub fn filter_slice(&mut self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(samples)?;
        self.reset();
        Ok(samples.iter().map(|&x| self.process_sample(x)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

    use crate::stats::rms;
    use crate::synth::sine_wave;

    #[test]
    fn notch_60hz_suppresses_powerline_and_preserves_5hz_signal() {
        let fs = 500.0;
        let sig_5hz = sine_wave(5.0, 1.0, 0.0, 4.0, fs).unwrap();
        let hum_60hz = sine_wave(60.0, 1.0, 0.0, 4.0, fs).unwrap();

        let mut notch = Biquad::notch(fs, 60.0, 30.0).unwrap();
        let out_5hz = notch.filter_slice(sig_5hz.samples()).unwrap();
        let out_60hz = notch.filter_slice(hum_60hz.samples()).unwrap();

        // Compare steady-state second half of the signal.
        let rms_5hz = rms(&out_5hz[1000..]).unwrap();
        let rms_60hz = rms(&out_60hz[1000..]).unwrap();
        assert!(rms_5hz > 0.68, "5 Hz signal should pass cleanly, got {rms_5hz}");
        assert!(rms_60hz < 0.02, "60 Hz hum should be heavily attenuated, got {rms_60hz}");
    }

    #[test]
    fn lowpass_attenuates_high_frequency_noise() {
        let fs = 500.0;
        let low = sine_wave(2.0, 1.0, 0.0, 4.0, fs).unwrap();
        let high = sine_wave(100.0, 1.0, 0.0, 4.0, fs).unwrap();

        let mut lp = Biquad::lowpass(fs, 15.0, FRAC_1_SQRT_2).unwrap();
        let out_low = lp.filter_slice(low.samples()).unwrap();
        let out_high = lp.filter_slice(high.samples()).unwrap();

        assert!(rms(&out_low[500..]).unwrap() > 0.65);
        assert!(rms(&out_high[500..]).unwrap() < 0.05);
    }

    #[test]
    fn highpass_removes_low_frequency_drift() {
        let fs = 250.0;
        let drift = sine_wave(0.1, 1.0, 0.0, 10.0, fs).unwrap();
        let qrs = sine_wave(15.0, 1.0, 0.0, 10.0, fs).unwrap();

        let mut hp = Biquad::highpass(fs, 2.0, FRAC_1_SQRT_2).unwrap();
        let out_drift = hp.filter_slice(drift.samples()).unwrap();
        let out_qrs = hp.filter_slice(qrs.samples()).unwrap();

        assert!(rms(&out_drift[1000..]).unwrap() < 0.05);
        assert!(rms(&out_qrs[1000..]).unwrap() > 0.68);
    }

    #[test]
    fn rejects_invalid_nyquist_cutoff_or_q() {
        assert!(Biquad::lowpass(250.0, 125.0, 0.707).is_err());
        assert!(Biquad::notch(250.0, 0.0, 30.0).is_err());
        assert!(Biquad::bandpass(250.0, 10.0, -1.0).is_err());
    }
}
