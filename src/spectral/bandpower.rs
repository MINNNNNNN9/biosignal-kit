//! Bandpower integration and peak-frequency extraction over Power Spectral Density estimates.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Integrates PSD over `[low_hz, high_hz]` using the trapezoidal rule.
///
/// Requires `freqs_hz` and `psd` to have identical lengths (`>= 2`), finite values,
/// strictly increasing frequencies, and `0.0 <= low_hz < high_hz`.
pub fn bandpower(freqs_hz: &[f64], psd: &[f64], low_hz: f64, high_hz: f64) -> Result<f64> {
    if freqs_hz.len() != psd.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: freqs_hz.len(),
            actual: psd.len(),
        });
    }
    if freqs_hz.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: freqs_hz.len(),
        });
    }
    validate_finite(freqs_hz)?;
    validate_finite(psd)?;
    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz < 0.0 || low_hz >= high_hz {
        return Err(BiosignalError::InvalidParameter {
            name: "band",
            reason: "must satisfy 0.0 <= low_hz < high_hz with finite bounds",
        });
    }

    let mut total = 0.0;
    for i in 0..(freqs_hz.len() - 1) {
        let f0 = freqs_hz[i];
        let f1 = freqs_hz[i + 1];
        if f1 <= f0 {
            return Err(BiosignalError::InvalidParameter {
                name: "freqs_hz",
                reason: "frequency grid must be strictly increasing",
            });
        }
        if f1 <= low_hz || f0 >= high_hz {
            continue;
        }
        let p0 = psd[i];
        let p1 = psd[i + 1];
        let df = f1 - f0;

        // Clip segment [f0, f1] to [low_hz, high_hz] with linear interpolation at boundaries.
        let a = f0.max(low_hz);
        let b = f1.min(high_hz);
        let pa = p0 + (p1 - p0) * ((a - f0) / df);
        let pb = p0 + (p1 - p0) * ((b - f0) / df);
        total += 0.5 * (pa + pb) * (b - a);
    }

    Ok(total)
}

/// Returns the `(frequency_hz, psd_value)` of the maximum PSD bin inside `[low_hz, high_hz]`.
pub fn peak_frequency_in_band(
    freqs_hz: &[f64],
    psd: &[f64],
    low_hz: f64,
    high_hz: f64,
) -> Result<Option<(f64, f64)>> {
    if freqs_hz.len() != psd.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: freqs_hz.len(),
            actual: psd.len(),
        });
    }
    validate_finite(freqs_hz)?;
    validate_finite(psd)?;
    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz < 0.0 || low_hz >= high_hz {
        return Err(BiosignalError::InvalidParameter {
            name: "band",
            reason: "must satisfy 0.0 <= low_hz < high_hz with finite bounds",
        });
    }

    let mut best: Option<(f64, f64)> = None;
    for (&f, &p) in freqs_hz.iter().zip(psd.iter()) {
        if f >= low_hz && f <= high_hz {
            match best {
                None => best = Some((f, p)),
                Some((_, best_p)) if p > best_p => best = Some((f, p)),
                _ => {}
            }
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trapezoidal_bandpower_interpolates_fractional_boundaries_exactly() {
        // Constant PSD = 3.0 across 0..=10 Hz -> integral over [2.5, 6.5] = 3.0 * 4.0 = 12.0
        let freqs: Vec<f64> = (0..=10).map(|i| i as f64).collect();
        let psd = vec![3.0; 11];
        let power = bandpower(&freqs, &psd, 2.5, 6.5).unwrap();
        assert!((power - 12.0).abs() < 1e-12);
    }

    #[test]
    fn peak_frequency_in_band_isolates_local_band_maximum() {
        let freqs = [0.0, 0.05, 0.10, 0.15, 0.25, 0.35];
        let psd = [100.0, 2.0, 8.5, 3.0, 12.0, 1.0];
        let lf_peak = peak_frequency_in_band(&freqs, &psd, 0.04, 0.15)
            .unwrap()
            .unwrap();
        assert!((lf_peak.0 - 0.10).abs() < 1e-12);
        assert!((lf_peak.1 - 8.5).abs() < 1e-12);

        let hf_peak = peak_frequency_in_band(&freqs, &psd, 0.15, 0.40)
            .unwrap()
            .unwrap();
        assert!((hf_peak.0 - 0.25).abs() < 1e-12);
    }

    #[test]
    fn rejects_mismatched_lengths_and_invalid_bounds() {
        assert!(bandpower(&[0.0, 1.0], &[1.0], 0.0, 1.0).is_err());
        assert!(bandpower(&[0.0, 1.0], &[1.0, 1.0], 1.0, 0.5).is_err());
    }
}
