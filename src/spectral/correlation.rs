//! Cross-correlation, autocorrelation, and time-delay (lag) estimation.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Result of a discrete cross-correlation or autocorrelation computation.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossCorrelation {
    /// Lag indices in samples.
    pub lags: Vec<isize>,
    /// Correlation values aligned with [`Self::lags`].
    pub values: Vec<f64>,
}

/// Estimated time delay between two physiological signals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LagEstimate {
    /// Integer sample lag maximizing cross-correlation.
    ///
    /// Positive values indicate that `y` is delayed relative to `x`
    /// (`y[n] ≈ x[n - lag]`).
    pub lag_samples: isize,
    /// Time delay in seconds (`lag_samples / sample_rate`).
    pub lag_seconds: f64,
    /// Peak normalized cross-correlation value at `lag_samples`.
    pub peak_correlation: f64,
}

/// Computes the discrete cross-correlation between `x` and `y`.
///
/// For each lag `k` in `-max_lag..=max_lag`, computes
/// `sum_n (x[n] * y[n + k])` over all overlapping indices.
/// With this convention, if `y[n] = x[n - d]` (`y` lags behind `x` by `d > 0`
/// samples), the correlation peak occurs at `lag = +d`.
///
/// When `normalized` is `true`, both signals are mean-centered and scaled by
/// `sqrt(sum((x - mean_x)^2) * sum((y - mean_y)^2))` so that identical signals
/// yield `1.0` at lag `0`.
pub fn cross_correlation(
    x: &[f64],
    y: &[f64],
    max_lag: Option<usize>,
    normalized: bool,
) -> Result<CrossCorrelation> {
    if x.is_empty() || y.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if x.len() != y.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    validate_finite(x)?;
    validate_finite(y)?;

    let n = x.len();
    let limit = max_lag.unwrap_or(n - 1).min(n - 1);

    let (xs, ys, denom): (Vec<f64>, Vec<f64>, f64) = if normalized {
        let mean_x = x.iter().sum::<f64>() / n as f64;
        let mean_y = y.iter().sum::<f64>() / n as f64;
        let xc: Vec<f64> = x.iter().map(|&v| v - mean_x).collect();
        let yc: Vec<f64> = y.iter().map(|&v| v - mean_y).collect();
        let energy_x: f64 = xc.iter().map(|&v| v * v).sum();
        let energy_y: f64 = yc.iter().map(|&v| v * v).sum();
        (xc, yc, (energy_x * energy_y).sqrt())
    } else {
        (x.to_vec(), y.to_vec(), 1.0)
    };

    let limit_i = limit as isize;
    let total = 2 * limit + 1;
    let mut lags = Vec::with_capacity(total);
    let mut values = Vec::with_capacity(total);

    for lag in -limit_i..=limit_i {
        let mut acc = 0.0;
        if lag >= 0 {
            let k = lag as usize;
            for i in 0..(n - k) {
                acc += xs[i] * ys[i + k];
            }
        } else {
            let k = (-lag) as usize;
            for i in k..n {
                acc += xs[i] * ys[i - k];
            }
        }

        let val = if normalized {
            if denom > 0.0 {
                (acc / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        } else {
            acc
        };

        lags.push(lag);
        values.push(val);
    }

    Ok(CrossCorrelation { lags, values })
}

/// Computes the one-sided autocorrelation of `x` for lags `0..=max_lag`.
pub fn autocorrelation(
    x: &[f64],
    max_lag: Option<usize>,
    normalized: bool,
) -> Result<CrossCorrelation> {
    if x.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(x)?;

    let n = x.len();
    let limit = max_lag.unwrap_or(n - 1).min(n - 1);

    let (xs, denom): (Vec<f64>, f64) = if normalized {
        let mean_x = x.iter().sum::<f64>() / n as f64;
        let xc: Vec<f64> = x.iter().map(|&v| v - mean_x).collect();
        let energy: f64 = xc.iter().map(|&v| v * v).sum();
        (xc, energy)
    } else {
        (x.to_vec(), 1.0)
    };

    let mut lags = Vec::with_capacity(limit + 1);
    let mut values = Vec::with_capacity(limit + 1);

    for k in 0..=limit {
        let mut acc = 0.0;
        for i in 0..(n - k) {
            acc += xs[i] * xs[i + k];
        }
        let val = if normalized {
            if denom > 0.0 {
                (acc / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            }
        } else {
            acc
        };
        lags.push(k as isize);
        values.push(val);
    }

    Ok(CrossCorrelation { lags, values })
}

/// Estimates the time delay between `x` and `y` via normalized cross-correlation peak detection.
pub fn estimate_lag(
    x: &[f64],
    y: &[f64],
    sample_rate: f64,
    max_lag: Option<usize>,
) -> Result<LagEstimate> {
    validate_sample_rate(sample_rate)?;
    let cc = cross_correlation(x, y, max_lag, true)?;

    let (best_idx, &peak_correlation) = cc
        .values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .ok_or(BiosignalError::EmptySignal)?;

    let lag_samples = cc.lags[best_idx];
    Ok(LagEstimate {
        lag_samples,
        lag_seconds: lag_samples as f64 / sample_rate,
        peak_correlation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn estimate_lag_recovers_exact_positive_and_negative_delays() {
        let n = 256;
        let mut x = vec![0.0; n];
        for (i, sample) in x.iter_mut().enumerate().take(120).skip(60) {
            let t = (i as f64 - 90.0) / 8.0;
            *sample = (-0.5 * t * t).exp();
        }

        // y is delayed by +12 samples relative to x (y[n] = x[n - 12])
        let mut y = vec![0.0; n];
        for i in 12..n {
            y[i] = x[i - 12];
        }

        let est = estimate_lag(&x, &y, 100.0, Some(30)).unwrap();
        assert_eq!(est.lag_samples, 12);
        assert!((est.lag_seconds - 0.12).abs() < 1e-12);
        assert!(est.peak_correlation > 0.99);

        // Swapping x and y reverses the lag sign
        let rev = estimate_lag(&y, &x, 100.0, Some(30)).unwrap();
        assert_eq!(rev.lag_samples, -12);
    }

    #[test]
    fn autocorrelation_peaks_at_zero_and_period() {
        // 5 Hz sine at 100 Hz -> period = 20 samples
        let sig = sine_wave(5.0, 1.0, 0.0, 2.0, 100.0).unwrap();
        let ac = autocorrelation(sig.samples(), Some(40), true).unwrap();

        assert_eq!(ac.lags[0], 0);
        assert!((ac.values[0] - 1.0).abs() < 1e-12);
        assert!(ac.values[20] > 0.85);
        assert!(ac.values[10] < -0.85);
    }

    #[test]
    fn rejects_empty_or_mismatched_inputs() {
        assert_eq!(
            cross_correlation(&[], &[], None, true),
            Err(BiosignalError::EmptySignal)
        );
        assert_eq!(
            cross_correlation(&[1.0, 2.0], &[1.0], None, true),
            Err(BiosignalError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
        assert!(estimate_lag(&[1.0, 2.0], &[1.0, 2.0], 0.0, None).is_err());
    }
}
