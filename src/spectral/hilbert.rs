//! FFT-based Hilbert transform: analytic signal, instantaneous envelope, phase, and frequency.

use std::f64::consts::{PI, TAU};

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::fft::{fft_real, ifft_radix2, Complex64};

/// Combined Hilbert transform analysis output.
#[derive(Debug, Clone, PartialEq)]
pub struct HilbertTransform {
    /// Complex analytic signal `z[n] = x[n] + j * H{x}[n]`.
    pub analytic: Vec<Complex64>,
    /// Instantaneous amplitude envelope `|z[n]|`.
    pub envelope: Vec<f64>,
    /// Wrapped instantaneous phase `atan2(Im(z), Re(z))` in radians `[-pi, pi]`.
    pub phase: Vec<f64>,
    /// Continuous unwrapped phase in radians.
    pub unwrapped_phase: Vec<f64>,
    /// Instantaneous frequency in Hz (length `n - 1`).
    pub instantaneous_freq_hz: Vec<f64>,
}

/// Computes the discrete-time analytic signal via radix-2 FFT (Marple's frequency-domain method).
///
/// The real part matches the input signal and the imaginary part is its Hilbert transform.
pub fn analytic_signal(samples: &[f64]) -> Result<Vec<Complex64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;

    let mut spectrum = fft_real(samples)?;
    let n_fft = spectrum.len();
    let half = n_fft / 2;

    if n_fft > 1 {
        for c in spectrum.iter_mut().take(half).skip(1) {
            c.re *= 2.0;
            c.im *= 2.0;
        }
        for c in spectrum.iter_mut().skip(half + 1) {
            c.re = 0.0;
            c.im = 0.0;
        }
    }

    let mut analytic = ifft_radix2(&spectrum)?;
    analytic.truncate(samples.len());
    Ok(analytic)
}

/// Computes the instantaneous amplitude envelope `|z[n]|` of a real signal.
pub fn instantaneous_envelope(samples: &[f64]) -> Result<Vec<f64>> {
    let z = analytic_signal(samples)?;
    Ok(z.into_iter().map(Complex64::norm).collect())
}

/// Computes the wrapped instantaneous phase `atan2(Im(z), Re(z))` in `[-pi, pi]` radians.
pub fn instantaneous_phase(samples: &[f64]) -> Result<Vec<f64>> {
    let z = analytic_signal(samples)?;
    Ok(z.into_iter().map(|c| c.im.atan2(c.re)).collect())
}

/// Unwraps a phase sequence in radians by removing `2*pi` discontinuities.
pub fn unwrap_phase(phase: &[f64]) -> Result<Vec<f64>> {
    if phase.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(phase)?;

    let mut out = Vec::with_capacity(phase.len());
    out.push(phase[0]);
    let mut offset = 0.0;

    for i in 1..phase.len() {
        let mut diff = phase[i] - phase[i - 1];
        while diff > PI {
            offset -= TAU;
            diff -= TAU;
        }
        while diff < -PI {
            offset += TAU;
            diff += TAU;
        }
        out.push(phase[i] + offset);
    }

    Ok(out)
}

/// Computes the instantaneous frequency in Hz (`(1 / 2pi) * d(phase)/dt`), returning `n - 1` samples.
pub fn instantaneous_frequency(samples: &[f64], sample_rate: f64) -> Result<Vec<f64>> {
    validate_sample_rate(sample_rate)?;
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }
    let wrapped = instantaneous_phase(samples)?;
    let unwrapped = unwrap_phase(&wrapped)?;
    let scale = sample_rate / TAU;
    Ok(unwrapped
        .windows(2)
        .map(|w| (w[1] - w[0]) * scale)
        .collect())
}

/// Runs a complete Hilbert transform analysis (analytic signal, envelope, phase, and frequency).
pub fn hilbert_analysis(samples: &[f64], sample_rate: f64) -> Result<HilbertTransform> {
    validate_sample_rate(sample_rate)?;
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }

    let analytic = analytic_signal(samples)?;
    let envelope: Vec<f64> = analytic.iter().map(|c| c.norm()).collect();
    let phase: Vec<f64> = analytic.iter().map(|c| c.im.atan2(c.re)).collect();
    let unwrapped_phase = unwrap_phase(&phase)?;
    let scale = sample_rate / TAU;
    let instantaneous_freq_hz: Vec<f64> = unwrapped_phase
        .windows(2)
        .map(|w| (w[1] - w[0]) * scale)
        .collect();

    Ok(HilbertTransform {
        analytic,
        envelope,
        phase,
        unwrapped_phase,
        instantaneous_freq_hz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn analytic_signal_of_cosine_has_constant_envelope_and_exact_frequency() {
        // 10 Hz cosine at 256 Hz over 2.0 s (512 samples, exact power of two)
        let fs = 256.0;
        let n = 512;
        let freq = 10.0;
        let amp = 2.5;
        let x: Vec<f64> = (0..n)
            .map(|i| amp * (TAU * freq * i as f64 / fs).cos())
            .collect();

        let res = hilbert_analysis(&x, fs).unwrap();
        assert_eq!(res.analytic.len(), n);
        assert_eq!(res.instantaneous_freq_hz.len(), n - 1);

        // Interior samples avoid edge effects
        for i in 32..(n - 32) {
            assert!((res.analytic[i].re - x[i]).abs() < 1e-10);
            assert!((res.envelope[i] - amp).abs() < 1e-2);
            assert!((res.instantaneous_freq_hz[i] - freq).abs() < 1e-2);
        }
    }

    #[test]
    fn envelope_tracks_amplitude_modulated_carrier() {
        let fs = 256.0;
        let n = 512;
        let carrier_hz = 24.0;
        let mod_hz = 2.0;
        let mut x = Vec::with_capacity(n);
        let mut expected_env = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64 / fs;
            let env = 1.0 + 0.5 * (TAU * mod_hz * t).cos();
            expected_env.push(env);
            x.push(env * (TAU * carrier_hz * t).cos());
        }

        let env = instantaneous_envelope(&x).unwrap();
        for i in 40..(n - 40) {
            assert!(
                (env[i] - expected_env[i]).abs() < 0.05,
                "at sample {i}: got {}, expected {}",
                env[i],
                expected_env[i]
            );
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(analytic_signal(&[]).is_err());
        assert!(instantaneous_frequency(&[1.0], 100.0).is_err());
        let sig = sine_wave(5.0, 1.0, 0.0, 1.0, 128.0).unwrap();
        assert!(hilbert_analysis(sig.samples(), 0.0).is_err());
    }
}
