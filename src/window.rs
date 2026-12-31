//! Window functions for spectral estimation and FIR filter design.

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Supported taper window types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowType {
    /// Rectangular (unweighted) window.
    Rectangular,
    /// Hann (raised cosine) window — default choice for Welch PSD.
    Hann,
    /// Hamming window — reduced first sidelobe amplitude.
    Hamming,
    /// Blackman window — high sidelobe suppression (~-58 dB).
    Blackman,
    /// Bartlett (triangular) window.
    Bartlett,
}

/// Generates a symmetric window of length `len`.
pub fn generate_window(kind: WindowType, len: usize) -> Result<Vec<f64>> {
    if len == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "len",
            reason: "window length must be >= 1",
        });
    }
    if len == 1 {
        return Ok(vec![1.0]);
    }

    let denom = (len - 1) as f64;
    let coeffs = (0..len)
        .map(|n| {
            let u = n as f64 / denom;
            match kind {
                WindowType::Rectangular => 1.0,
                WindowType::Hann => 0.5 * (1.0 - (TAU * u).cos()),
                WindowType::Hamming => 0.54 - 0.46 * (TAU * u).cos(),
                WindowType::Blackman => {
                    0.42 - 0.5 * (TAU * u).cos() + 0.08 * (2.0 * TAU * u).cos()
                }
                WindowType::Bartlett => 1.0 - (2.0 * u - 1.0).abs(),
            }
        })
        .collect();

    Ok(coeffs)
}

/// Applies a window function element-wise to a finite signal slice.
pub fn apply_window(samples: &[f64], kind: WindowType) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    let win = generate_window(kind, samples.len())?;
    Ok(samples.iter().zip(win.iter()).map(|(&x, &w)| x * w).collect())
}

/// Returns the squared L2 energy (`sum(w[n]^2)`) used to normalize periodogram / Welch PSD estimates.
pub fn window_power(window: &[f64]) -> f64 {
    window.iter().map(|&w| w * w).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hann_window_is_symmetric_with_zero_endpoints_and_unit_center() {
        let w = generate_window(WindowType::Hann, 9).unwrap();
        assert!(w[0].abs() < 1e-12);
        assert!(w[8].abs() < 1e-12);
        assert!((w[4] - 1.0).abs() < 1e-12);
        for i in 0..4 {
            assert!((w[i] - w[8 - i]).abs() < 1e-12);
        }
    }

    #[test]
    fn hamming_blackman_and_bartlett_match_expected_endpoints() {
        let ham = generate_window(WindowType::Hamming, 11).unwrap();
        assert!((ham[0] - 0.08).abs() < 1e-12);
        assert!((ham[5] - 1.0).abs() < 1e-12);

        let blk = generate_window(WindowType::Blackman, 11).unwrap();
        assert!(blk[0].abs() < 1e-12);
        assert!((blk[5] - 1.0).abs() < 1e-12);

        let bar = generate_window(WindowType::Bartlett, 5).unwrap();
        assert!((bar[0] - 0.0).abs() < 1e-12);
        assert!((bar[1] - 0.5).abs() < 1e-12);
        assert!((bar[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn apply_window_and_power_work_on_unit_signal() {
        let ones = vec![1.0; 16];
        let windowed = apply_window(&ones, WindowType::Rectangular).unwrap();
        assert!((window_power(&windowed) - 16.0).abs() < 1e-12);
        assert!(generate_window(WindowType::Hann, 0).is_err());
    }
}
