//! Signal normalization and detrending transforms.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::stats::{mad, mean, median, population_std_dev};

/// Standardizes a signal to zero mean and unit population standard deviation (`(x - mean) / std`).
///
/// Returns an error if the signal is constant (zero standard deviation).
pub fn z_score(samples: &[f64]) -> Result<Vec<f64>> {
    let m = mean(samples)?;
    let sd = population_std_dev(samples)?;
    if sd == 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "cannot z-score normalize a constant signal with zero standard deviation",
        });
    }
    Ok(samples.iter().map(|&x| (x - m) / sd).collect())
}

/// Scales a signal linearly into `[target_min, target_max]`.
///
/// Returns an error if `target_min >= target_max` or if the input signal is constant.
pub fn min_max_scale(samples: &[f64], target_min: f64, target_max: f64) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if !target_min.is_finite() || !target_max.is_finite() || target_min >= target_max {
        return Err(BiosignalError::InvalidParameter {
            name: "target_range",
            reason: "target_min and target_max must be finite with target_min < target_max",
        });
    }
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
    let span = max_v - min_v;
    if span == 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "cannot min-max scale a constant signal",
        });
    }
    let target_span = target_max - target_min;
    Ok(samples
        .iter()
        .map(|&x| target_min + ((x - min_v) / span) * target_span)
        .collect())
}

/// Robustly standardizes a signal using median and scaled MAD (`0.67448975 * (x - median) / MAD`).
///
/// Ideal for noisy ECG/PPG segments with motion artifacts or spike outliers.
pub fn robust_z_score(samples: &[f64]) -> Result<Vec<f64>> {
    const MAD_SCALE: f64 = 0.674_489_750_196_081_7;
    let med = median(samples)?;
    let dev = mad(samples)?;
    if dev == 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "cannot compute robust z-score when MAD is zero",
        });
    }
    Ok(samples
        .iter()
        .map(|&x| MAD_SCALE * (x - med) / dev)
        .collect())
}

/// Removes the mean (DC offset) from a signal.
pub fn remove_mean(samples: &[f64]) -> Result<Vec<f64>> {
    let m = mean(samples)?;
    Ok(samples.iter().map(|&x| x - m).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_score_produces_zero_mean_unit_std() {
        let data = [10.0, 20.0, 30.0, 40.0, 50.0];
        let z = z_score(&data).unwrap();
        assert!(mean(&z).unwrap().abs() < 1e-12);
        assert!((population_std_dev(&z).unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn min_max_scale_maps_extrema_exactly() {
        let data = [-5.0, 0.0, 5.0, 15.0];
        let scaled = min_max_scale(&data, -1.0, 1.0).unwrap();
        assert!((scaled[0] - (-1.0)).abs() < 1e-12);
        assert!((scaled[3] - 1.0).abs() < 1e-12);
        assert!((scaled[1] - (-0.5)).abs() < 1e-12);
    }

    #[test]
    fn robust_z_score_resists_single_outlier() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 1000.0];
        let rz = robust_z_score(&data).unwrap();
        assert!(rz[2].abs() < 0.5);
        assert!(rz[5] > 400.0);
    }

    #[test]
    fn constant_signal_returns_error_on_scale_transforms() {
        let flat = [7.0, 7.0, 7.0];
        assert!(z_score(&flat).is_err());
        assert!(min_max_scale(&flat, 0.0, 1.0).is_err());
        assert!(robust_z_score(&flat).is_err());
        assert_eq!(remove_mean(&flat).unwrap(), vec![0.0, 0.0, 0.0]);
    }
}
