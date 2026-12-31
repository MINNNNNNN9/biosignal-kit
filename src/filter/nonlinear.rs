//! Nonlinear impulse-rejection filters: sliding median filter and Hampel outlier filter.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::stats::median;

/// Applies a centered sliding median filter of odd width `window` (`window >= 1 && window % 2 == 1`).
///
/// Uses clamped edge indices at signal boundaries so output length matches input length.
pub fn median_filter(samples: &[f64], window: usize) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if window == 0 || window % 2 == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "window",
            reason: "median filter window size must be a positive odd integer",
        });
    }

    let half = window / 2;
    let n = samples.len();
    let mut out = Vec::with_capacity(n);
    let mut buf = Vec::with_capacity(window);

    for i in 0..n {
        buf.clear();
        for offset in 0..window {
            let idx = (i + offset).saturating_sub(half).min(n - 1);
            buf.push(samples[idx]);
        }
        out.push(median(&buf)?);
    }

    Ok(out)
}

/// Result of a Hampel spike-rejection filter pass.
#[derive(Debug, Clone, PartialEq)]
pub struct HampelResult {
    /// Cleaned signal with detected outlier spikes replaced by local window medians.
    pub cleaned: Vec<f64>,
    /// Sample indices flagged and replaced as outliers.
    pub outlier_indices: Vec<usize>,
}

/// Applies a Hampel filter with half-window `half_window` (window size `2 * half_window + 1`)
/// and threshold `n_sigma` (typically `3.0`).
///
/// Replaces `x[i]` with the local median whenever `|x[i] - med| > n_sigma * 1.4826 * MAD`.
pub fn hampel_filter(
    samples: &[f64],
    half_window: usize,
    n_sigma: f64,
) -> Result<HampelResult> {
    const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;

    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if half_window == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "half_window",
            reason: "must be >= 1",
        });
    }
    if !n_sigma.is_finite() || n_sigma <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "n_sigma",
            reason: "must be finite and > 0.0",
        });
    }

    let n = samples.len();
    let mut cleaned = samples.to_vec();
    let mut outlier_indices = Vec::new();
    let mut buf = Vec::with_capacity(2 * half_window + 1);
    let mut devs = Vec::with_capacity(2 * half_window + 1);

    for (i, &x) in samples.iter().enumerate() {
        let start = i.saturating_sub(half_window);
        let end = (i + half_window + 1).min(n);
        buf.clear();
        buf.extend_from_slice(&samples[start..end]);

        let med = median(&buf)?;
        devs.clear();
        for &v in &buf {
            devs.push((v - med).abs());
        }
        let local_mad = median(&devs)?;
        let sigma_est = MAD_TO_SIGMA * local_mad;

        let is_outlier = if sigma_est > 1e-15 {
            (x - med).abs() > n_sigma * sigma_est
        } else {
            (x - med).abs() > 1e-12
        };

        if is_outlier {
            cleaned[i] = med;
            outlier_indices.push(i);
        }
    }

    Ok(HampelResult {
        cleaned,
        outlier_indices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_filter_eliminates_single_impulse_spike() {
        let x = [1.0, 1.0, 1.0, 50.0, 1.0, 1.0, 1.0];
        let y = median_filter(&x, 3).unwrap();
        assert_eq!(y, vec![1.0; 7]);
    }

    #[test]
    fn hampel_filter_flags_and_replaces_only_motion_spikes() {
        let mut x: Vec<f64> = (0..25).map(|i| 10.0 + 0.1 * (i as f64)).collect();
        x[12] = 99.0; // isolated artifact spike

        let res = hampel_filter(&x, 3, 3.0).unwrap();
        assert_eq!(res.outlier_indices, vec![12]);
        assert!((res.cleaned[12] - 11.2).abs() < 0.25);
        // Non-spike points remain untouched
        assert!((res.cleaned[5] - x[5]).abs() < 1e-12);
    }

    #[test]
    fn rejects_even_median_window_and_invalid_hampel_args() {
        assert!(median_filter(&[1.0, 2.0, 3.0], 4).is_err());
        assert!(hampel_filter(&[1.0, 2.0, 3.0], 0, 3.0).is_err());
        assert!(hampel_filter(&[1.0, 2.0, 3.0], 2, 0.0).is_err());
    }
}
