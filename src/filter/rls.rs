//! Recursive Least Squares (RLS) adaptive filter for fast-converging biomedical artifact cancellation.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Output of batch RLS adaptive filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct RlsResult {
    /// Estimated artifact component `y[n] = w^T x[n]`.
    pub estimated_noise: Vec<f64>,
    /// Cleaned error signal `e[n] = primary[n] - y[n]`.
    pub cleaned: Vec<f64>,
    /// Final converged filter tap weights.
    pub weights: Vec<f64>,
}

/// Exponentially weighted Recursive Least Squares (RLS) adaptive FIR filter.
#[derive(Debug, Clone)]
pub struct RlsFilter {
    taps: usize,
    lambda: f64,
    weights: Vec<f64>,
    /// Flattened `taps x taps` inverse correlation matrix `P`.
    p_inv: Vec<f64>,
    /// Delay line holding `[x[n], x[n-1], ..., x[n-taps+1]]`.
    buffer: Vec<f64>,
}

impl RlsFilter {
    /// Creates an RLS adaptive filter with `taps` FIR weights, exponential forgetting factor
    /// `lambda` in `(0.0, 1.0]` (typically `0.98..=0.9999`), and initial regularization `delta > 0.0`
    /// (`P(0) = (1 / delta) * I`).
    pub fn new(taps: usize, lambda: f64, delta: f64) -> Result<Self> {
        if taps == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "taps",
                reason: "RLS filter taps must be >= 1",
            });
        }
        if !lambda.is_finite() || lambda <= 0.0 || lambda > 1.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "lambda",
                reason: "forgetting factor lambda must be in (0.0, 1.0]",
            });
        }
        if !delta.is_finite() || delta <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "delta",
                reason: "initial regularization delta must be finite and > 0.0",
            });
        }

        let mut p_inv = vec![0.0; taps * taps];
        let inv_delta = 1.0 / delta;
        for i in 0..taps {
            p_inv[i * taps + i] = inv_delta;
        }

        Ok(Self {
            taps,
            lambda,
            weights: vec![0.0; taps],
            p_inv,
            buffer: vec![0.0; taps],
        })
    }

    /// Returns the current filter tap weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Processes a single `(reference_sample, primary_sample)` pair, returning
    /// `(estimated_noise, cleaned_error)`.
    pub fn step(&mut self, reference: f64, primary: f64) -> Result<(f64, f64)> {
        if !reference.is_finite() || !primary.is_finite() {
            return Err(BiosignalError::NonFiniteSample { index: 0 });
        }

        // Shift delay line right and insert newest reference sample at index 0
        for i in (1..self.taps).rev() {
            self.buffer[i] = self.buffer[i - 1];
        }
        self.buffer[0] = reference;

        // A priori output y = w^T x and error e = d - y
        let mut y = 0.0;
        for (w, &x) in self.weights.iter().zip(self.buffer.iter()) {
            y += w * x;
        }
        let err = primary - y;

        // pi = P * x
        let mut pi = vec![0.0; self.taps];
        for (r, pi_r) in pi.iter_mut().enumerate().take(self.taps) {
            let row = r * self.taps;
            let mut acc = 0.0;
            for (c, &xc) in self.buffer.iter().enumerate().take(self.taps) {
                acc += self.p_inv[row + c] * xc;
            }
            *pi_r = acc;
        }

        // Gain vector k = pi / (lambda + x^T * pi)
        let mut denom = self.lambda;
        for (&x, &p) in self.buffer.iter().zip(pi.iter()) {
            denom += x * p;
        }
        let inv_denom = 1.0 / denom.max(1e-18);
        let mut gain = vec![0.0; self.taps];
        for i in 0..self.taps {
            gain[i] = pi[i] * inv_denom;
        }

        // Update weights: w <- w + k * err
        for i in 0..self.taps {
            self.weights[i] += gain[i] * err;
        }

        // Update inverse correlation matrix: P <- (P - k * pi^T) / lambda
        // (symmetrized to guard against floating-point drift)
        let inv_lambda = 1.0 / self.lambda;
        for (r, &kr) in gain.iter().enumerate().take(self.taps) {
            let row = r * self.taps;
            for (c, &pic) in pi.iter().enumerate().take(self.taps) {
                self.p_inv[row + c] = (self.p_inv[row + c] - kr * pic) * inv_lambda;
            }
        }
        for r in 0..self.taps {
            for c in (r + 1)..self.taps {
                let avg = 0.5 * (self.p_inv[r * self.taps + c] + self.p_inv[c * self.taps + r]);
                self.p_inv[r * self.taps + c] = avg;
                self.p_inv[c * self.taps + r] = avg;
            }
        }

        Ok((y, err))
    }

    /// Filters a full `(reference, primary)` pair of equal-length slices.
    pub fn filter(&mut self, reference: &[f64], primary: &[f64]) -> Result<RlsResult> {
        if reference.is_empty() || primary.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        if reference.len() != primary.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: reference.len(),
                actual: primary.len(),
            });
        }
        validate_finite(reference)?;
        validate_finite(primary)?;

        let mut estimated_noise = Vec::with_capacity(primary.len());
        let mut cleaned = Vec::with_capacity(primary.len());
        for (&r, &d) in reference.iter().zip(primary.iter()) {
            let (y, e) = self.step(r, d)?;
            estimated_noise.push(y);
            cleaned.push(e);
        }

        Ok(RlsResult {
            estimated_noise,
            cleaned,
            weights: self.weights.clone(),
        })
    }
}

/// Convenience helper cancelling an interference reference from `primary` via RLS.
pub fn cancel_artifact_rls(
    primary: &[f64],
    reference: &[f64],
    taps: usize,
    lambda: f64,
    delta: f64,
) -> Result<RlsResult> {
    let mut rls = RlsFilter::new(taps, lambda, delta)?;
    rls.filter(reference, primary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::rms;
    use std::f64::consts::TAU;

    #[test]
    fn rls_rapidly_cancels_correlated_motion_and_powerline_interference() {
        let fs = 250.0;
        let n = 1000;
        let mut clean = Vec::with_capacity(n);
        let mut reference = Vec::with_capacity(n);
        let mut primary = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64 / fs;
            let sig = 0.8 * (TAU * 2.0 * t).sin();
            let ref_i = (TAU * 50.0 * t).sin();
            // Phase-shifted and scaled interference in primary channel
            let artifact = 1.5 * (TAU * 50.0 * t + 0.7).sin();
            clean.push(sig);
            reference.push(ref_i);
            primary.push(sig + artifact);
        }

        let res = cancel_artifact_rls(&primary, &reference, 4, 0.99, 0.1).unwrap();

        // After brief convergence (first 100 samples), cleaned should match clean closely
        let err_tail: Vec<f64> = res.cleaned[100..]
            .iter()
            .zip(clean[100..].iter())
            .map(|(&c, &truth)| c - truth)
            .collect();
        let residual_rms = rms(&err_tail).unwrap();
        assert!(
            residual_rms < 0.05,
            "expected RLS residual RMS < 0.05, got {residual_rms}"
        );
    }

    #[test]
    fn rejects_invalid_rls_parameters() {
        assert!(RlsFilter::new(0, 0.99, 0.1).is_err());
        assert!(RlsFilter::new(4, 1.05, 0.1).is_err());
        assert!(RlsFilter::new(4, 0.99, 0.0).is_err());
    }
}
