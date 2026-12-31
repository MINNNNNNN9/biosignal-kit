//! Windowed-sinc linear-phase FIR filter design (lowpass, highpass, bandpass) and convolution.

use std::f64::consts::{PI, TAU};

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::window::{generate_window, WindowType};

/// Linear-phase Finite Impulse Response (FIR) filter.
#[derive(Debug, Clone, PartialEq)]
pub struct FirFilter {
    taps: Vec<f64>,
}

fn validate_odd_taps(num_taps: usize) -> Result<()> {
    if num_taps < 3 || num_taps % 2 == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "num_taps",
            reason: "Type-I linear-phase FIR requires an odd number of taps >= 3",
        });
    }
    Ok(())
}

fn validate_cutoff(cutoff_hz: f64, sample_rate: f64, name: &'static str) -> Result<()> {
    let nyquist = sample_rate * 0.5;
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= nyquist {
        return Err(BiosignalError::InvalidParameter {
            name,
            reason: "cutoff frequency must be finite and strictly within (0, Nyquist)",
        });
    }
    Ok(())
}

fn sinc_norm(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

fn design_lowpass_taps(
    num_taps: usize,
    cutoff_hz: f64,
    sample_rate: f64,
    window: WindowType,
) -> Result<Vec<f64>> {
    validate_odd_taps(num_taps)?;
    validate_sample_rate(sample_rate)?;
    validate_cutoff(cutoff_hz, sample_rate, "cutoff_hz")?;

    let win = generate_window(window, num_taps)?;
    let fc = cutoff_hz / sample_rate;
    let center = ((num_taps - 1) / 2) as f64;

    let mut taps: Vec<f64> = (0..num_taps)
        .map(|n| {
            let m = n as f64 - center;
            2.0 * fc * sinc_norm(2.0 * fc * m) * win[n]
        })
        .collect();

    let sum: f64 = taps.iter().sum();
    if sum.abs() > 1e-15 {
        for h in &mut taps {
            *h /= sum;
        }
    }
    Ok(taps)
}

impl FirFilter {
    /// Creates an FIR filter directly from custom finite impulse response coefficients.
    pub fn from_taps(taps: Vec<f64>) -> Result<Self> {
        if taps.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(&taps)?;
        Ok(Self { taps })
    }

    /// Designs a Type-I windowed-sinc lowpass FIR filter with unity DC gain.
    pub fn lowpass(
        num_taps: usize,
        cutoff_hz: f64,
        sample_rate: f64,
        window: WindowType,
    ) -> Result<Self> {
        let taps = design_lowpass_taps(num_taps, cutoff_hz, sample_rate, window)?;
        Ok(Self { taps })
    }

    /// Designs a Type-I windowed-sinc highpass FIR filter via spectral inversion.
    pub fn highpass(
        num_taps: usize,
        cutoff_hz: f64,
        sample_rate: f64,
        window: WindowType,
    ) -> Result<Self> {
        let mut taps = design_lowpass_taps(num_taps, cutoff_hz, sample_rate, window)?;
        let center = (num_taps - 1) / 2;
        for h in &mut taps {
            *h = -*h;
        }
        taps[center] += 1.0;
        Ok(Self { taps })
    }

    /// Designs a Type-I windowed-sinc bandpass FIR filter with unity gain at the band center.
    pub fn bandpass(
        num_taps: usize,
        low_hz: f64,
        high_hz: f64,
        sample_rate: f64,
        window: WindowType,
    ) -> Result<Self> {
        validate_odd_taps(num_taps)?;
        validate_sample_rate(sample_rate)?;
        validate_cutoff(low_hz, sample_rate, "low_hz")?;
        validate_cutoff(high_hz, sample_rate, "high_hz")?;
        if low_hz >= high_hz {
            return Err(BiosignalError::InvalidParameter {
                name: "low_hz",
                reason: "low_hz must be strictly less than high_hz",
            });
        }

        let lp_high = design_lowpass_taps(num_taps, high_hz, sample_rate, window)?;
        let lp_low = design_lowpass_taps(num_taps, low_hz, sample_rate, window)?;
        let mut taps: Vec<f64> = lp_high
            .iter()
            .zip(lp_low.iter())
            .map(|(&h, &l)| h - l)
            .collect();

        // Normalize gain at center frequency f0 = (low_hz + high_hz) / 2
        let f0 = 0.5 * (low_hz + high_hz) / sample_rate;
        let center = ((num_taps - 1) / 2) as f64;
        let gain_f0: f64 = taps
            .iter()
            .enumerate()
            .map(|(n, &h)| h * (TAU * f0 * (n as f64 - center)).cos())
            .sum();

        if gain_f0.abs() > 1e-12 {
            for h in &mut taps {
                *h /= gain_f0;
            }
        }

        Ok(Self { taps })
    }

    /// Returns the FIR impulse response coefficients.
    pub fn taps(&self) -> &[f64] {
        &self.taps
    }

    /// Returns the constant group delay in samples (`(num_taps - 1) / 2`).
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps.len() - 1) as f64 * 0.5
    }

    /// Applies causal direct FIR convolution, returning an output of the same length as `samples`.
    pub fn filter(&self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(samples)?;

        let n = samples.len();
        let m = self.taps.len();
        let mut out = vec![0.0; n];

        for (i, dst) in out.iter_mut().enumerate() {
            let k_max = m.min(i + 1);
            let mut acc = 0.0;
            for k in 0..k_max {
                acc += self.taps[k] * samples[i - k];
            }
            *dst = acc;
        }
        Ok(out)
    }

    /// Applies delay-compensated (centered) linear-phase FIR filtering with edge clamping.
    pub fn filter_centered(&self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(samples)?;

        let n = samples.len();
        let m = self.taps.len();
        let half = (m / 2) as isize;
        let last = (n - 1) as isize;
        let mut out = vec![0.0; n];

        for (i, dst) in out.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (k, &h) in self.taps.iter().enumerate() {
                let idx = (i as isize + half - k as isize).clamp(0, last) as usize;
                acc += h * samples[idx];
            }
            *dst = acc;
        }
        Ok(out)
    }
}

/// Computes the full linear convolution `signal * kernel` of length `signal.len() + kernel.len() - 1`.
pub fn convolve(signal: &[f64], kernel: &[f64]) -> Result<Vec<f64>> {
    if signal.is_empty() || kernel.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(signal)?;
    validate_finite(kernel)?;

    let out_len = signal.len() + kernel.len() - 1;
    let mut out = vec![0.0; out_len];
    for (i, &x) in signal.iter().enumerate() {
        for (j, &h) in kernel.iter().enumerate() {
            out[i + j] += x * h;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::rms;

    fn sine(freq_hz: f64, fs: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (TAU * freq_hz * i as f64 / fs).sin())
            .collect()
    }

    #[test]
    fn lowpass_and_highpass_attenuate_stopband_tones() {
        let fs = 250.0;
        let n = 1000;
        let low = sine(3.0, fs, n);
        let high = sine(60.0, fs, n);
        let mixed: Vec<f64> = low.iter().zip(high.iter()).map(|(a, b)| a + b).collect();

        let lp = FirFilter::lowpass(101, 15.0, fs, WindowType::Hamming).unwrap();
        assert_eq!(lp.group_delay_samples(), 50.0);
        let lp_out = lp.filter_centered(&mixed).unwrap();
        let lp_err: Vec<f64> = lp_out[100..900]
            .iter()
            .zip(low[100..900].iter())
            .map(|(a, b)| a - b)
            .collect();
        assert!(rms(&lp_err).unwrap() < 0.03);

        let hp = FirFilter::highpass(101, 30.0, fs, WindowType::Hamming).unwrap();
        let hp_out = hp.filter_centered(&mixed).unwrap();
        let hp_err: Vec<f64> = hp_out[100..900]
            .iter()
            .zip(high[100..900].iter())
            .map(|(a, b)| a - b)
            .collect();
        assert!(rms(&hp_err).unwrap() < 0.03);
    }

    #[test]
    fn bandpass_isolates_middle_frequency() {
        let fs = 250.0;
        let n = 1000;
        let mid = sine(20.0, fs, n);
        let mixed: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (TAU * 2.0 * t).sin() + (TAU * 20.0 * t).sin() + (TAU * 75.0 * t).sin()
            })
            .collect();

        let bp = FirFilter::bandpass(121, 12.0, 30.0, fs, WindowType::Blackman).unwrap();
        let out = bp.filter_centered(&mixed).unwrap();
        let err: Vec<f64> = out[150..850]
            .iter()
            .zip(mid[150..850].iter())
            .map(|(a, b)| a - b)
            .collect();
        assert!(rms(&err).unwrap() < 0.05);
    }

    #[test]
    fn convolve_and_validation_behave_correctly() {
        let c = convolve(&[1.0, 2.0, 3.0], &[0.5, 0.5]).unwrap();
        assert_eq!(c, vec![0.5, 1.5, 2.5, 1.5]);

        assert!(FirFilter::lowpass(10, 10.0, 100.0, WindowType::Hann).is_err());
        assert!(FirFilter::lowpass(11, 50.0, 100.0, WindowType::Hann).is_err());
        assert!(FirFilter::bandpass(11, 20.0, 10.0, 100.0, WindowType::Hann).is_err());
    }
}
