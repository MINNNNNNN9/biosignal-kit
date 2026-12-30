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
}
