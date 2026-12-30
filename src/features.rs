//! Time-domain nonlinear and morphological signal features: ZCR, Line Length, TKEO, and Higuchi Fractal Dimension.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Computes the Zero-Crossing Rate (ZCR) in `[0.0, 1.0]`.
///
/// Counts sign changes across consecutive non-zero samples (correctly treating
/// `[-1, 0, +1]` as a single crossing and `[+1, 0, +1]` as zero crossings),
/// divided by `samples.len() - 1`.
pub fn zero_crossing_rate(samples: &[f64]) -> Result<f64> {
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let mut crossings = 0usize;
    let mut prev_sign: i8 = 0;

    for &x in samples {
        let sign = if x > 0.0 {
            1
        } else if x < 0.0 {
            -1
        } else {
            0
        };
        if sign != 0 {
            if prev_sign != 0 && sign != prev_sign {
                crossings += 1;
            }
            prev_sign = sign;
        }
    }

    Ok(crossings as f64 / (samples.len() - 1) as f64)
}

/// Computes total Line Length (`sum |x[i] - x[i - 1]|`), widely used for seizure and EMG burst detection.
pub fn line_length(samples: &[f64]) -> Result<f64> {
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let total: f64 = samples.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    Ok(total)
}

/// Computes length-normalized Line Length (`line_length(x) / (N - 1)`).
pub fn normalized_line_length(samples: &[f64]) -> Result<f64> {
    let ll = line_length(samples)?;
    Ok(ll / (samples.len() - 1) as f64)
}

/// Computes the discrete Teager-Kaiser Energy Operator (TKEO):
/// `psi[n] = x[n]^2 - x[n - 1] * x[n + 1]` for interior samples `1..N-1`, with `0.0` at endpoints.
pub fn tkeo(samples: &[f64]) -> Result<Vec<f64>> {
    if samples.len() < 3 {
        return Err(BiosignalError::InsufficientSamples {
            required: 3,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let n = samples.len();
    let mut out = vec![0.0; n];
    for i in 1..(n - 1) {
        out[i] = samples[i] * samples[i] - samples[i - 1] * samples[i + 1];
    }
    Ok(out)
}

/// Computes the mean interior Teager-Kaiser Energy Operator over `1..N-1`.
pub fn mean_tkeo(samples: &[f64]) -> Result<f64> {
    let energy = tkeo(samples)?;
    let interior = &energy[1..(energy.len() - 1)];
    Ok(interior.iter().sum::<f64>() / interior.len() as f64)
}

/// Estimates the Higuchi Fractal Dimension (HFD) of a time series in `[1.0, 2.0]`.
///
/// Uses Higuchi's (1988) algorithm over scales `k = 1..=k_max` and fits the slope
/// of `ln(L(k))` against `ln(1 / k)` via ordinary least squares.
/// Returns `1.0` for constant (zero-variation) signals.
pub fn higuchi_fractal_dimension(samples: &[f64], k_max: usize) -> Result<f64> {
    if k_max < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "k_max",
            reason: "k_max must be >= 2",
        });
    }
    if samples.len() < k_max * 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: k_max * 2,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let n = samples.len();
    let mut log_inv_k = Vec::with_capacity(k_max);
    let mut log_lk = Vec::with_capacity(k_max);

    for k in 1..=k_max {
        let mut sum_lm = 0.0;
        let mut valid_m = 0usize;

        for m in 0..k {
            let num_steps = (n - 1 - m) / k;
            if num_steps == 0 {
                continue;
            }
            let mut dist = 0.0;
            for i in 1..=num_steps {
                dist += (samples[m + i * k] - samples[m + (i - 1) * k]).abs();
            }
            let norm = (n - 1) as f64 / (num_steps as f64 * (k * k) as f64);
            sum_lm += dist * norm;
            valid_m += 1;
        }

        if valid_m > 0 {
            let lk = sum_lm / valid_m as f64;
            if lk > 0.0 {
                log_inv_k.push(-(k as f64).ln());
                log_lk.push(lk.ln());
            }
        }
    }

    if log_lk.len() < 2 {
        return Ok(1.0);
    }

    let m_len = log_inv_k.len() as f64;
    let mean_x = log_inv_k.iter().sum::<f64>() / m_len;
    let mean_y = log_lk.iter().sum::<f64>() / m_len;

    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in log_inv_k.iter().zip(log_lk.iter()) {
        let dx = x - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }

    if den.abs() < 1e-15 {
        return Ok(1.0);
    }

    Ok(num / den)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn zcr_and_line_length_reflect_signal_frequency() {
        let fs = 200.0;
        let n = 400;
        let slow: Vec<f64> = (0..n).map(|i| (TAU * 2.0 * i as f64 / fs).sin()).collect();
        let fast: Vec<f64> = (0..n).map(|i| (TAU * 20.0 * i as f64 / fs).sin()).collect();

        let zcr_slow = zero_crossing_rate(&slow).unwrap();
        let zcr_fast = zero_crossing_rate(&fast).unwrap();
        assert!(zcr_fast > zcr_slow * 8.0);

        let ll_slow = line_length(&slow).unwrap();
        let ll_fast = line_length(&fast).unwrap();
        assert!(ll_fast > ll_slow * 8.0);

        // Exact zero sample between opposite signs counts as 1 crossing
        let simple = [-1.0, 0.0, 1.0, 0.0, 1.0];
        assert!((zero_crossing_rate(&simple).unwrap() - 0.25).abs() < 1e-12);
    }

    #[test]
    fn tkeo_matches_analytical_sinusoid_energy() {
        let amp = 2.0;
        let omega = 0.25;
        let x: Vec<f64> = (0..100).map(|n| amp * (omega * n as f64).cos()).collect();
        let expected = amp * amp * omega.sin().powi(2);

        let energy = tkeo(&x).unwrap();
        for &val in &energy[1..99] {
            assert!((val - expected).abs() < 1e-12);
        }
        assert!((mean_tkeo(&x).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn higuchi_fd_separates_smooth_wave_from_rough_signal() {
        let n = 512;
        let smooth: Vec<f64> = (0..n)
            .map(|i| (TAU * 2.0 * i as f64 / n as f64).sin())
            .collect();

        // Deterministic pseudo-random rough waveform (LCG)
        let mut state: u64 = 123456789;
        let mut rough = Vec::with_capacity(n);
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 33) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
            rough.push(u);
        }

        let hfd_smooth = higuchi_fractal_dimension(&smooth, 10).unwrap();
        let hfd_rough = higuchi_fractal_dimension(&rough, 10).unwrap();

        assert!(
            (0.95..=1.15).contains(&hfd_smooth),
            "expected smooth HFD near 1.0, got {hfd_smooth}"
        );
        assert!(
            hfd_rough > 1.75 && hfd_rough <= 2.1,
            "expected rough HFD near 2.0, got {hfd_rough}"
        );
    }

    #[test]
    fn rejects_insufficient_samples() {
        assert!(zero_crossing_rate(&[1.0]).is_err());
        assert!(line_length(&[1.0]).is_err());
        assert!(tkeo(&[1.0, 2.0]).is_err());
        assert!(higuchi_fractal_dimension(&[1.0, 2.0, 3.0], 2).is_err());
    }
}
