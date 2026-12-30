//! Basic time-domain filters: moving average, exponential moving average (EMA), and DC blocker.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Applies a causal simple moving average (boxcar) filter of width `window`.
pub fn moving_average(samples: &[f64], window: usize) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if window == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "window",
            reason: "window size must be >= 1",
        });
    }
    let mut out = Vec::with_capacity(samples.len());
    let mut acc = 0.0;
    for (i, &x) in samples.iter().enumerate() {
        acc += x;
        if i >= window {
            acc -= samples[i - window];
        }
        let denom = (i + 1).min(window) as f64;
        out.push(acc / denom);
    }
    Ok(out)
}

/// Applies a first-order exponential moving average (`y[n] = alpha * x[n] + (1 - alpha) * y[n-1]`).
pub fn exponential_moving_average(samples: &[f64], alpha: f64) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if !alpha.is_finite() || !(0.0 < alpha && alpha <= 1.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "alpha",
            reason: "must be finite and within (0.0, 1.0]",
        });
    }
    let mut out = Vec::with_capacity(samples.len());
    let mut prev = samples[0];
    out.push(prev);
    for &x in &samples[1..] {
        prev = alpha * x + (1.0 - alpha) * prev;
        out.push(prev);
    }
    Ok(out)
}

/// Applies a first-order recursive DC blocker (`y[n] = x[n] - x[n-1] + r * y[n-1]`).
///
/// Typical `r` values are `0.95..0.995` (higher `r` produces a lower cutoff frequency).
pub fn dc_blocker(samples: &[f64], r: f64) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if !r.is_finite() || !(0.0..1.0).contains(&r) {
        return Err(BiosignalError::InvalidParameter {
            name: "r",
            reason: "pole radius must be finite and within [0.0, 1.0)",
        });
    }
    let mut out = Vec::with_capacity(samples.len());
    let mut prev_x = samples[0];
    let mut prev_y = 0.0;
    out.push(0.0);
    for &x in &samples[1..] {
        let y = x - prev_x + r * prev_y;
        out.push(y);
        prev_x = x;
        prev_y = y;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::mean;

    #[test]
    fn moving_average_computes_exact_causal_means() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = moving_average(&x, 3).unwrap();
        let expected = [1.0, 1.5, 2.0, 3.0, 4.0];
        for (a, b) in y.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn ema_smooths_step_response_monotonically() {
        let x = [0.0, 1.0, 1.0, 1.0, 1.0];
        let y = exponential_moving_average(&x, 0.5).unwrap();
        assert!((y[0] - 0.0).abs() < 1e-12);
        assert!((y[1] - 0.5).abs() < 1e-12);
        assert!((y[2] - 0.75).abs() < 1e-12);
        assert!((y[3] - 0.875).abs() < 1e-12);
    }

    #[test]
    fn dc_blocker_attenuates_constant_offset() {
        let x: Vec<f64> = (0..500)
            .map(|i| 5.0 + (2.0 * std::f64::consts::PI * 5.0 * (i as f64 / 250.0)).sin())
            .collect();
        let y = dc_blocker(&x, 0.98).unwrap();
        // After transient settles, mean should be near zero.
        assert!(mean(&y[250..]).unwrap().abs() < 0.05);
    }

    #[test]
    fn rejects_invalid_filter_parameters() {
        assert!(moving_average(&[1.0, 2.0], 0).is_err());
        assert!(exponential_moving_average(&[1.0, 2.0], 0.0).is_err());
        assert!(exponential_moving_average(&[1.0, 2.0], 1.1).is_err());
        assert!(dc_blocker(&[1.0, 2.0], 1.0).is_err());
    }
}
