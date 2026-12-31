//! Analytic Morlet Continuous Wavelet Transform (CWT) for time-frequency scalogram analysis.

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::fft::{fft_real, ifft_radix2, Complex64};

/// Result of an analytic Morlet Continuous Wavelet Transform.
#[derive(Debug, Clone, PartialEq)]
pub struct MorletCwt {
    /// Center frequencies in Hz for each scale row.
    pub freqs_hz: Vec<f64>,
    /// Sample timestamps in seconds (`times_sec.len() == samples.len()`).
    pub times_sec: Vec<f64>,
    /// Complex CWT coefficients indexed as `coefficients[freq_idx][sample_idx]`.
    pub coefficients: Vec<Vec<Complex64>>,
    /// Instantaneous scalogram power (`|W(f, t)|^2`) indexed as `power[freq_idx][sample_idx]`.
    pub power: Vec<Vec<f64>>,
}

impl MorletCwt {
    /// Returns the frequency (Hz) with maximum scalogram power at `sample_idx`.
    pub fn peak_freq_at(&self, sample_idx: usize) -> Option<f64> {
        let mut best_idx = None;
        let mut best_power = f64::NEG_INFINITY;
        for (f_idx, row) in self.power.iter().enumerate() {
            let &p = row.get(sample_idx)?;
            if p > best_power {
                best_power = p;
                best_idx = Some(f_idx);
            }
        }
        best_idx.and_then(|i| self.freqs_hz.get(i).copied())
    }
}

/// Generates `count` logarithmically spaced frequencies in `[f_min, f_max]` (Hz).
pub fn log_spaced_freqs(f_min: f64, f_max: f64, count: usize) -> Result<Vec<f64>> {
    if !f_min.is_finite() || !f_max.is_finite() || f_min <= 0.0 || f_max <= f_min {
        return Err(BiosignalError::InvalidParameter {
            name: "f_min/f_max",
            reason: "must be finite with 0 < f_min < f_max",
        });
    }
    if count < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "count",
            reason: "must be >= 2",
        });
    }
    let ln_min = f_min.ln();
    let ln_max = f_max.ln();
    let denom = (count - 1) as f64;
    Ok((0..count)
        .map(|i| (ln_min + (ln_max - ln_min) * (i as f64 / denom)).exp())
        .collect())
}

/// Computes the amplitude-normalized analytic Morlet Continuous Wavelet Transform via FFT.
///
/// Typical `omega0` (central wavenumber / cycles parameter) is `6.0` for biomedical EEG/ECG.
pub fn morlet_cwt(
    samples: &[f64],
    sample_rate: f64,
    freqs_hz: &[f64],
    omega0: f64,
) -> Result<MorletCwt> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_sample_rate(sample_rate)?;
    validate_finite(samples)?;

    if freqs_hz.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "freqs_hz",
            reason: "must contain at least one target frequency",
        });
    }
    let nyquist = 0.5 * sample_rate;
    for &f in freqs_hz {
        if !f.is_finite() || f <= 0.0 || f >= nyquist {
            return Err(BiosignalError::InvalidParameter {
                name: "freqs_hz",
                reason: "every frequency must satisfy 0 < f < sample_rate / 2",
            });
        }
    }
    if !omega0.is_finite() || omega0 < 1.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "omega0",
            reason: "must be finite and >= 1.0",
        });
    }

    let n = samples.len();
    let n_fft = n.next_power_of_two().max(8);
    let mut padded = vec![0.0; n_fft];
    padded[..n].copy_from_slice(samples);

    let x_fft = fft_real(&padded)?;
    let half = n_fft / 2;
    let df_omega = TAU * sample_rate / n_fft as f64;

    let mut coefficients = Vec::with_capacity(freqs_hz.len());
    let mut power = Vec::with_capacity(freqs_hz.len());
    let mut prod = vec![Complex64::new(0.0, 0.0); n_fft];

    for &f in freqs_hz {
        let scale = omega0 / (TAU * f);
        prod.fill(Complex64::new(0.0, 0.0));

        for k in 1..=half {
            let omega_k = k as f64 * df_omega;
            let diff = scale * omega_k - omega0;
            let gain = (-0.5 * diff * diff).exp();
            let weight = if k == half { gain } else { 2.0 * gain };
            prod[k] = Complex64::new(x_fft[k].re * weight, x_fft[k].im * weight);
        }

        let analytic = ifft_radix2(&prod)?;
        let row_c = analytic[..n].to_vec();
        let row_p: Vec<f64> = row_c.iter().map(|c| c.norm_sqr()).collect();
        coefficients.push(row_c);
        power.push(row_p);
    }

    let times_sec: Vec<f64> = (0..n).map(|i| i as f64 / sample_rate).collect();

    Ok(MorletCwt {
        freqs_hz: freqs_hz.to_vec(),
        times_sec,
        coefficients,
        power,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morlet_cwt_tracks_two_frequency_bursts_in_time_and_amplitude() {
        let fs = 256.0;
        let n = 512; // 2.0 seconds
        let mut sig = vec![0.0; n];
        for (i, slot) in sig.iter_mut().enumerate() {
            let t = i as f64 / fs;
            if t < 1.0 {
                *slot = (TAU * 10.0 * t).cos();
            } else {
                *slot = (TAU * 32.0 * t).cos();
            }
        }

        let freqs = log_spaced_freqs(4.0, 64.0, 25).unwrap();
        let cwt = morlet_cwt(&sig, fs, &freqs, 6.0).unwrap();
        assert_eq!(cwt.power.len(), 25);
        assert_eq!(cwt.power[0].len(), n);

        // At t = 0.5 s (sample 128), dominant frequency should be ~10 Hz
        let f_early = cwt.peak_freq_at(128).unwrap();
        assert!(
            (f_early - 10.0).abs() < 2.0,
            "expected ~10 Hz at t=0.5s, got {f_early}"
        );

        // At t = 1.5 s (sample 384), dominant frequency should be ~32 Hz
        let f_late = cwt.peak_freq_at(384).unwrap();
        assert!(
            (f_late - 32.0).abs() < 4.0,
            "expected ~32 Hz at t=1.5s, got {f_late}"
        );
    }

    #[test]
    fn rejects_invalid_cwt_inputs() {
        assert!(log_spaced_freqs(10.0, 5.0, 10).is_err());
        assert!(morlet_cwt(&[0.0; 64], 100.0, &[60.0], 6.0).is_err());
        assert!(morlet_cwt(&[0.0; 64], 100.0, &[10.0], 0.5).is_err());
    }
}
