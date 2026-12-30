//! Descriptive, robust, and normalization statistics for physiological signals.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Computes the arithmetic mean of a non-empty finite slice.
pub fn mean(samples: &[f64]) -> Result<f64> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    let sum: f64 = samples.iter().sum();
    Ok(sum / samples.len() as f64)
}

/// Computes the sum of squared deviations from the mean using Welford's algorithm.
fn welford_m2(samples: &[f64]) -> Result<(f64, f64)> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for (i, &x) in samples.iter().enumerate() {
        let count = (i + 1) as f64;
        let delta = x - mean;
        mean += delta / count;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    Ok((mean, m2))
}

/// Computes the unbiased sample variance (`ddof = 1`) using Welford's algorithm.
pub fn variance(samples: &[f64]) -> Result<f64> {
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }
    let (_, m2) = welford_m2(samples)?;
    Ok(m2 / (samples.len() - 1) as f64)
}

/// Computes the population variance (`ddof = 0`) using Welford's algorithm.
pub fn population_variance(samples: &[f64]) -> Result<f64> {
    let (_, m2) = welford_m2(samples)?;
    Ok(m2 / samples.len() as f64)
}

/// Computes the unbiased sample standard deviation (`ddof = 1`).
pub fn std_dev(samples: &[f64]) -> Result<f64> {
    Ok(variance(samples)?.sqrt())
}

/// Computes the population standard deviation (`ddof = 0`).
pub fn population_std_dev(samples: &[f64]) -> Result<f64> {
    Ok(population_variance(samples)?.sqrt())
}

/// Computes the root-mean-square (RMS) amplitude of a signal.
pub fn rms(samples: &[f64]) -> Result<f64> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    let mean_sq = samples.iter().map(|&x| x * x).sum::<f64>() / samples.len() as f64;
    Ok(mean_sq.sqrt())
}

/// Computes the peak-to-peak amplitude (`max - min`).
pub fn peak_to_peak(samples: &[f64]) -> Result<f64> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &x in samples {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    Ok(max_v - min_v)
}

/// Computes the `q`-th percentile (`0.0 <= q <= 100.0`) using linear interpolation.
pub fn percentile(samples: &[f64], q: f64) -> Result<f64> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if !q.is_finite() || !(0.0..=100.0).contains(&q) {
        return Err(BiosignalError::InvalidParameter {
            name: "q",
            reason: "percentile must be within [0.0, 100.0]",
        });
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    if sorted.len() == 1 {
        return Ok(sorted[0]);
    }
    let pos = (q / 100.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    Ok(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

/// Computes the median (50th percentile) of a signal.
pub fn median(samples: &[f64]) -> Result<f64> {
    percentile(samples, 50.0)
}

/// Computes the interquartile range (`Q3 - Q1`).
pub fn iqr(samples: &[f64]) -> Result<f64> {
    let q75 = percentile(samples, 75.0)?;
    let q25 = percentile(samples, 25.0)?;
    Ok(q75 - q25)
}

/// Computes the median absolute deviation (`median(|x - median(x)|)`).
pub fn mad(samples: &[f64]) -> Result<f64> {
    let med = median(samples)?;
    let deviations: Vec<f64> = samples.iter().map(|&x| (x - med).abs()).collect();
    median(&deviations)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptive_stats_match_known_values() {
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert!((mean(&data).unwrap() - 5.0).abs() < 1e-12);
        assert!((population_variance(&data).unwrap() - 4.0).abs() < 1e-12);
        assert!((population_std_dev(&data).unwrap() - 2.0).abs() < 1e-12);
        assert!((variance(&data).unwrap() - (32.0 / 7.0)).abs() < 1e-12);
        assert!((std_dev(&data).unwrap() - (32.0_f64 / 7.0).sqrt()).abs() < 1e-12);
        assert!((peak_to_peak(&data).unwrap() - 7.0).abs() < 1e-12);
    }

    #[test]
    fn rms_of_symmetric_square_wave_equals_amplitude() {
        let data = [3.0, -3.0, 3.0, -3.0];
        assert!((rms(&data).unwrap() - 3.0).abs() < 1e-12);
    }

    #[test]
    fn handles_empty_and_single_element_errors() {
        assert_eq!(mean(&[]), Err(BiosignalError::EmptySignal));
        assert_eq!(rms(&[]), Err(BiosignalError::EmptySignal));
        assert_eq!(peak_to_peak(&[]), Err(BiosignalError::EmptySignal));
        assert_eq!(
            variance(&[42.0]),
            Err(BiosignalError::InsufficientSamples {
                required: 2,
                actual: 1
            })
        );
        assert!((population_variance(&[42.0]).unwrap()).abs() < 1e-12);
    }

    #[test]
    fn robust_statistics_handle_outliers_and_interpolation() {
        let odd = [10.0, 1.0, 3.0, 2.0, 100.0];
        assert!((median(&odd).unwrap() - 3.0).abs() < 1e-12);
        assert!((mad(&odd).unwrap() - 2.0).abs() < 1e-12);

        let even = [1.0, 2.0, 3.0, 4.0];
        assert!((median(&even).unwrap() - 2.5).abs() < 1e-12);
        assert!((percentile(&even, 0.0).unwrap() - 1.0).abs() < 1e-12);
        assert!((percentile(&even, 100.0).unwrap() - 4.0).abs() < 1e-12);
        assert!((iqr(&even).unwrap() - 1.5).abs() < 1e-12);
    }

    #[test]
    fn percentile_rejects_out_of_range_q() {
        assert!(percentile(&[1.0, 2.0], -0.1).is_err());
        assert!(percentile(&[1.0, 2.0], 100.1).is_err());
        assert!(percentile(&[1.0, 2.0], f64::NAN).is_err());
    }
}
