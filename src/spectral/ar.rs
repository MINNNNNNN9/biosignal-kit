//! Parametric Autoregressive (AR) spectral estimation using Burg's maximum-entropy method.

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::PsdEstimate;

/// Fitted Autoregressive AR(p) model estimated via Burg's algorithm.
#[derive(Debug, Clone, PartialEq)]
pub struct ArModel {
    /// Model order `p`.
    pub order: usize,
    /// Monic AR denominator polynomial `[1.0, a_1, ..., a_p]`.
    pub ar_coeffs: Vec<f64>,
    /// Partial autocorrelation / reflection coefficients `[k_1, ..., k_p]`, each with `|k_m| < 1`.
    pub reflection_coeffs: Vec<f64>,
    /// White-noise driving innovation (prediction error) variance `sigma^2`.
    pub prediction_error_var: f64,
    /// Arithmetic mean subtracted from the input signal before fitting.
    pub mean: f64,
}

/// Estimates an AR(`order`) model from `samples` using Burg's reflection-coefficient recursion.
///
/// Guarantees a minimum-phase, stable all-pole model (`|k_m| < 1`) suitable for
/// high-resolution short-segment physiological spectral estimation (e.g., HRV LF/HF, EEG).
pub fn burg_ar(samples: &[f64], order: usize) -> Result<ArModel> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if order == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "order",
            reason: "AR model order must be >= 1",
        });
    }
    if samples.len() <= order + 1 {
        return Err(BiosignalError::InsufficientSamples {
            required: order + 2,
            actual: samples.len(),
        });
    }

    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    let centered: Vec<f64> = samples.iter().map(|&x| x - mean).collect();

    let mut ef = centered.clone();
    let mut eb = centered;
    let mut rho = ef.iter().map(|&x| x * x).sum::<f64>() / n as f64;

    let mut a = vec![1.0];
    let mut reflection_coeffs = Vec::with_capacity(order);

    for m in 1..=order {
        let mut num = 0.0;
        let mut den = 0.0;
        for i in m..n {
            let f = ef[i];
            let b = eb[i - 1];
            num += f * b;
            den += f * f + b * b;
        }

        let k_m = if den > 1e-30 {
            (-2.0 * num / den).clamp(-0.999_999, 0.999_999)
        } else {
            0.0
        };
        reflection_coeffs.push(k_m);

        // Levinson-Durbin update of AR polynomial coefficients.
        let mut a_next = vec![0.0; m + 1];
        a_next[0] = 1.0;
        for j in 1..m {
            a_next[j] = a[j] + k_m * a[m - j];
        }
        a_next[m] = k_m;
        a = a_next;

        // Update forward and backward prediction errors in reverse order.
        for i in (m..n).rev() {
            let f_prev = ef[i];
            let b_prev = eb[i - 1];
            ef[i] = f_prev + k_m * b_prev;
            eb[i] = b_prev + k_m * f_prev;
        }

        rho *= (1.0 - k_m * k_m).max(0.0);
    }

    Ok(ArModel {
        order,
        ar_coeffs: a,
        reflection_coeffs,
        prediction_error_var: rho,
        mean,
    })
}

/// Evaluates the one-sided parametric Power Spectral Density (PSD) of a fitted [`ArModel`]
/// over `n_freqs` linearly spaced frequency bins in `[0, sample_rate / 2]`.
pub fn ar_psd(model: &ArModel, sample_rate: f64, n_freqs: usize) -> Result<PsdEstimate> {
    validate_sample_rate(sample_rate)?;
    if n_freqs < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "n_freqs",
            reason: "must be >= 2",
        });
    }
    if model.ar_coeffs.is_empty() || !model.prediction_error_var.is_finite() {
        return Err(BiosignalError::InvalidParameter {
            name: "model",
            reason: "AR model coefficients must be non-empty and finite",
        });
    }

    let nyquist = 0.5 * sample_rate;
    let mut freqs_hz = Vec::with_capacity(n_freqs);
    let mut psd = Vec::with_capacity(n_freqs);

    for idx in 0..n_freqs {
        let freq = nyquist * (idx as f64) / (n_freqs - 1) as f64;
        let omega = 2.0 * PI * freq / sample_rate;
        let mut re = 0.0;
        let mut im = 0.0;
        for (k, &ak) in model.ar_coeffs.iter().enumerate() {
            let angle = omega * k as f64;
            re += ak * angle.cos();
            im -= ak * angle.sin();
        }
        let denom_mag_sq = (re * re + im * im).max(1e-30);
        let two_sided = (model.prediction_error_var / sample_rate) / denom_mag_sq;
        let one_sided = if idx == 0 || idx == n_freqs - 1 {
            two_sided
        } else {
            2.0 * two_sided
        };
        freqs_hz.push(freq);
        psd.push(one_sided);
    }

    Ok(PsdEstimate { freqs_hz, psd })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn burg_ar_psd_resolves_two_closely_spaced_sinusoids() {
        let fs = 200.0;
        let n = 256;
        let mut x = Vec::with_capacity(n);
        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        for i in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = (((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5) * 0.05;
            let t = i as f64 / fs;
            x.push(
                1.0 * (2.0 * PI * 10.0 * t).sin() + 0.8 * (2.0 * PI * 22.0 * t).sin() + noise,
            );
        }

        let model = burg_ar(&x, 12).unwrap();
        assert_eq!(model.order, 12);
        assert_eq!(model.ar_coeffs.len(), 13);
        assert!(model.reflection_coeffs.iter().all(|&k| k.abs() < 1.0));
        assert!(model.prediction_error_var >= 0.0);

        let est = ar_psd(&model, fs, 513).unwrap();
        // Find dominant peak near 10 Hz
        let mut best_10_idx = 0usize;
        let mut best_10_val = -1.0;
        for (i, (&f, &p)) in est.freqs_hz.iter().zip(est.psd.iter()).enumerate() {
            if (7.0..=13.0).contains(&f) && p > best_10_val {
                best_10_val = p;
                best_10_idx = i;
            }
        }
        assert!(
            (est.freqs_hz[best_10_idx] - 10.0).abs() < 0.5,
            "expected peak near 10 Hz, got {} Hz",
            est.freqs_hz[best_10_idx]
        );

        // Find secondary peak near 22 Hz
        let mut best_22_idx = 0usize;
        let mut best_22_val = -1.0;
        for (i, (&f, &p)) in est.freqs_hz.iter().zip(est.psd.iter()).enumerate() {
            if (19.0..=25.0).contains(&f) && p > best_22_val {
                best_22_val = p;
                best_22_idx = i;
            }
        }
        assert!(
            (est.freqs_hz[best_22_idx] - 22.0).abs() < 0.5,
            "expected peak near 22 Hz, got {} Hz",
            est.freqs_hz[best_22_idx]
        );
    }

    #[test]
    fn validates_order_and_sample_length() {
        assert!(burg_ar(&[1.0; 20], 0).is_err());
        assert!(burg_ar(&[1.0; 5], 5).is_err());
    }
}
