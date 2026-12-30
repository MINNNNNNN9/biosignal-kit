//! Adaptive LMS/NLMS filtering and sinusoidal powerline interference cancellation.

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Output of an adaptive noise cancellation pass.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveResult {
    /// Residual cleaned signal `e[n] = d[n] - y[n]`.
    pub cleaned: Vec<f64>,
    /// Adaptive filter estimate `y[n]` of the correlated interference.
    pub interference_estimate: Vec<f64>,
    /// Final converged FIR filter weights.
    pub weights: Vec<f64>,
}

/// Normalized Least Mean Squares (NLMS) adaptive FIR filter.
#[derive(Debug, Clone)]
pub struct NlmsFilter {
    weights: Vec<f64>,
    buffer: Vec<f64>,
    mu: f64,
    epsilon: f64,
}

impl NlmsFilter {
    /// Creates a new NLMS adaptive filter with `num_taps` weights, step size `mu` in `(0, 2)`,
    /// and numerical regularization `epsilon > 0`.
    pub fn new(num_taps: usize, mu: f64, epsilon: f64) -> Result<Self> {
        if num_taps == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "num_taps",
                reason: "must be >= 1",
            });
        }
        if !mu.is_finite() || mu <= 0.0 || mu >= 2.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "mu",
                reason: "must be finite and strictly within (0.0, 2.0)",
            });
        }
        if !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "epsilon",
                reason: "must be finite and > 0.0",
            });
        }
        Ok(Self {
            weights: vec![0.0; num_taps],
            buffer: vec![0.0; num_taps],
            mu,
            epsilon,
        })
    }

    /// Processes a single `(reference, primary)` sample pair and returns `(estimate, error)`.
    pub fn process_sample(&mut self, reference: f64, primary: f64) -> (f64, f64) {
        self.buffer.rotate_right(1);
        self.buffer[0] = reference;

        let mut y = 0.0;
        let mut norm_sq = 0.0;
        for (w, &x) in self.weights.iter().zip(self.buffer.iter()) {
            y += w * x;
            norm_sq += x * x;
        }

        let err = primary - y;
        let step = self.mu * err / (norm_sq + self.epsilon);
        for (w, &x) in self.weights.iter_mut().zip(self.buffer.iter()) {
            *w += step * x;
        }

        (y, err)
    }

    /// Returns a slice of the current filter weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Filters a full `(reference, primary)` signal pair, returning the cleaned residual `e[n]`.
    pub fn filter(&mut self, reference: &[f64], primary: &[f64]) -> Result<AdaptiveResult> {
        if reference.is_empty() || primary.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        if reference.len() != primary.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: primary.len(),
                actual: reference.len(),
            });
        }
        validate_finite(reference)?;
        validate_finite(primary)?;

        let mut cleaned = Vec::with_capacity(primary.len());
        let mut interference_estimate = Vec::with_capacity(primary.len());

        for (&r, &d) in reference.iter().zip(primary.iter()) {
            let (y, e) = self.process_sample(r, d);
            interference_estimate.push(y);
            cleaned.push(e);
        }

        Ok(AdaptiveResult {
            cleaned,
            interference_estimate,
            weights: self.weights.clone(),
        })
    }
}

/// Adaptive 2-weight quadrature LMS/NLMS sinusoidal powerline canceller (50 Hz / 60 Hz).
///
/// Tracks the exact amplitude and phase of a single sinusoidal interferer at `line_freq_hz`
/// using orthogonal `[cos(2*pi*f*t), sin(2*pi*f*t)]` references (Widrow adaptive notch).
pub fn cancel_powerline_nlms(
    samples: &[f64],
    sample_rate: f64,
    line_freq_hz: f64,
    mu: f64,
) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_sample_rate(sample_rate)?;
    if !line_freq_hz.is_finite() || line_freq_hz <= 0.0 || line_freq_hz >= sample_rate * 0.5 {
        return Err(BiosignalError::InvalidParameter {
            name: "line_freq_hz",
            reason: "must be finite and strictly between 0 and Nyquist frequency",
        });
    }
    if !mu.is_finite() || mu <= 0.0 || mu >= 1.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "mu",
            reason: "must be finite and strictly within (0.0, 1.0)",
        });
    }
    validate_finite(samples)?;

    let mut w_cos = 0.0_f64;
    let mut w_sin = 0.0_f64;
    let mut cleaned = Vec::with_capacity(samples.len());
    let omega = TAU * line_freq_hz / sample_rate;

    for (n, &d) in samples.iter().enumerate() {
        let phase = omega * n as f64;
        let x1 = phase.cos();
        let x2 = phase.sin();
        // Since x1^2 + x2^2 == 1.0 identically, NLMS normalization is unity.
        let y = w_cos * x1 + w_sin * x2;
        let err = d - y;
        w_cos += mu * err * x1;
        w_sin += mu * err * x2;
        cleaned.push(err);
    }

    Ok(cleaned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nlms_cancels_correlated_noise_reference() {
        let n = 800;
        let mut primary = Vec::with_capacity(n);
        let mut reference = Vec::with_capacity(n);
        let mut clean = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64 / 200.0;
            let s = (TAU * 2.0 * t).sin();
            let noise_ref = (TAU * 50.0 * t).sin();
            let coupled = 0.8 * noise_ref;
            clean.push(s);
            reference.push(noise_ref);
            primary.push(s + coupled);
        }

        let mut nlms = NlmsFilter::new(4, 0.05, 1e-6).unwrap();
        let res = nlms.filter(&reference, &primary).unwrap();

        // Check steady-state residual (second half) matches clean signal closely
        let mse_before: f64 = primary[400..]
            .iter()
            .zip(&clean[400..])
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / 400.0;
        let mse_after: f64 = res.cleaned[400..]
            .iter()
            .zip(&clean[400..])
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / 400.0;

        assert!(
            mse_after < mse_before * 0.02,
            "expected >98% interference reduction: before={mse_before:.4}, after={mse_after:.6}"
        );
    }

    #[test]
    fn quadrature_powerline_canceller_removes_60hz_hum() {
        let fs = 500.0;
        let n = 1500; // 3 seconds
        let mut clean = Vec::with_capacity(n);
        let mut noisy = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64 / fs;
            let s = (TAU * 1.5 * t).sin();
            let hum = 0.6 * (TAU * 60.0 * t + 0.7).sin();
            clean.push(s);
            noisy.push(s + hum);
        }

        let cleaned = cancel_powerline_nlms(&noisy, fs, 60.0, 0.05).unwrap();
        let err_rms = (cleaned[1000..]
            .iter()
            .zip(&clean[1000..])
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / 500.0)
            .sqrt();

        assert!(
            err_rms < 0.02,
            "expected steady-state RMS error < 0.02, got {err_rms:.5}"
        );
    }

    #[test]
    fn rejects_invalid_adaptive_parameters() {
        assert!(NlmsFilter::new(0, 0.1, 1e-6).is_err());
        assert!(NlmsFilter::new(4, 2.0, 1e-6).is_err());
        assert!(NlmsFilter::new(4, 0.1, 0.0).is_err());
        assert!(cancel_powerline_nlms(&[0.0; 10], 100.0, 60.0, 0.05).is_err());
    }
}
