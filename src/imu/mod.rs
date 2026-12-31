//! Triaxial accelerometer & 6-DOF IMU analysis: Vector Magnitude (VM), ENMO, step detection,
//! activity intensity, and Madgwick AHRS orientation estimation.

pub mod orientation;

pub use orientation::{
    estimate_orientation_6dof, EulerAngles, MadgwickFilter, Quaternion,
};

use crate::error::{BiosignalError, Result};
use crate::filter::basic::moving_average;
use crate::signal::{validate_finite, validate_sample_rate};

/// Physical activity intensity level derived from wrist/waist ENMO (in milli-g).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivityIntensity {
    /// Resting or seated behavior.
    Sedentary,
    /// Light physical activity (slow movement, household tasks).
    Light,
    /// Moderate physical activity (brisk walking).
    Moderate,
    /// Vigorous physical activity (running, high-intensity exercise).
    Vigorous,
}

/// ENMO cut-points in milli-g (`mg`) for classifying physical activity intensity.
///
/// Defaults follow Hildebrand et al. (2014) adult wrist accelerometer thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActivityThresholds {
    /// Lower bound for light activity in milli-g.
    pub light_mg: f64,
    /// Lower bound for moderate activity in milli-g.
    pub moderate_mg: f64,
    /// Lower bound for vigorous activity in milli-g.
    pub vigorous_mg: f64,
}

impl Default for ActivityThresholds {
    fn default() -> Self {
        Self {
            light_mg: 44.8,
            moderate_mg: 100.6,
            vigorous_mg: 428.8,
        }
    }
}

/// Configuration for triaxial accelerometer step detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepConfig {
    /// Minimum dynamic acceleration peak amplitude (in `g`) above mean vector magnitude.
    pub min_peak_g: f64,
    /// Minimum refractory interval between consecutive steps in seconds.
    pub min_step_interval_sec: f64,
    /// Moving-average smoothing window in seconds (suppresses high-frequency jitter).
    pub smooth_window_sec: f64,
}

impl Default for StepConfig {
    fn default() -> Self {
        Self {
            min_peak_g: 0.15,
            min_step_interval_sec: 0.30,
            smooth_window_sec: 0.10,
        }
    }
}

/// Summary of detected gait steps and cadence.
#[derive(Debug, Clone, PartialEq)]
pub struct StepSummary {
    /// Sample indices of detected step peaks.
    pub step_indices: Vec<usize>,
    /// Total number of detected steps.
    pub step_count: usize,
    /// Average cadence in steps per minute (SPM).
    pub cadence_spm: f64,
}

fn validate_triaxial(x: &[f64], y: &[f64], z: &[f64]) -> Result<()> {
    if x.is_empty() || y.is_empty() || z.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if x.len() != y.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    if x.len() != z.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: x.len(),
            actual: z.len(),
        });
    }
    validate_finite(x)?;
    validate_finite(y)?;
    validate_finite(z)?;
    Ok(())
}

/// Computes the Euclidean Vector Magnitude `VM[n] = sqrt(x^2 + y^2 + z^2)` in `g`.
pub fn vector_magnitude(x: &[f64], y: &[f64], z: &[f64]) -> Result<Vec<f64>> {
    validate_triaxial(x, y, z)?;
    Ok(x.iter()
        .zip(y.iter())
        .zip(z.iter())
        .map(|((&ax, &ay), &az)| (ax * ax + ay * ay + az * az).sqrt())
        .collect())
}

/// Computes Euclidean Norm Minus One (`ENMO[n] = max(0.0, VM[n] - 1.0)`) in `g`.
pub fn enmo(x: &[f64], y: &[f64], z: &[f64]) -> Result<Vec<f64>> {
    let vm = vector_magnitude(x, y, z)?;
    Ok(vm.into_iter().map(|v| (v - 1.0).max(0.0)).collect())
}

/// Classifies an epoch's mean ENMO (in `g`) into an [`ActivityIntensity`] level.
pub fn classify_activity(
    mean_enmo_g: f64,
    thresholds: ActivityThresholds,
) -> Result<ActivityIntensity> {
    if !mean_enmo_g.is_finite() || mean_enmo_g < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "mean_enmo_g",
            reason: "mean ENMO must be finite and >= 0.0",
        });
    }
    if !(thresholds.light_mg.is_finite()
        && thresholds.moderate_mg.is_finite()
        && thresholds.vigorous_mg.is_finite()
        && 0.0 <= thresholds.light_mg
        && thresholds.light_mg < thresholds.moderate_mg
        && thresholds.moderate_mg < thresholds.vigorous_mg)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "thresholds",
            reason: "activity thresholds must be finite and strictly increasing",
        });
    }

    let mg = mean_enmo_g * 1000.0;
    Ok(if mg < thresholds.light_mg {
        ActivityIntensity::Sedentary
    } else if mg < thresholds.moderate_mg {
        ActivityIntensity::Light
    } else if mg < thresholds.vigorous_mg {
        ActivityIntensity::Moderate
    } else {
        ActivityIntensity::Vigorous
    })
}

/// Detects gait steps from triaxial acceleration (in `g`) via dynamic VM peak detection.
pub fn detect_steps(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    sample_rate: f64,
    config: StepConfig,
) -> Result<StepSummary> {
    validate_triaxial(x, y, z)?;
    validate_sample_rate(sample_rate)?;
    if !config.min_peak_g.is_finite() || config.min_peak_g <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_peak_g",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.min_step_interval_sec.is_finite() || config.min_step_interval_sec <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_step_interval_sec",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.smooth_window_sec.is_finite() || config.smooth_window_sec < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "smooth_window_sec",
            reason: "must be finite and >= 0.0",
        });
    }
    if x.len() < 3 {
        return Err(BiosignalError::InsufficientSamples {
            required: 3,
            actual: x.len(),
        });
    }

    let vm = vector_magnitude(x, y, z)?;
    let mean_vm = vm.iter().sum::<f64>() / vm.len() as f64;
    let dynamic: Vec<f64> = vm.iter().map(|&v| v - mean_vm).collect();

    let smooth_len = ((config.smooth_window_sec * sample_rate).round() as usize)
        .max(1)
        .min(dynamic.len());
    let smoothed = if smooth_len > 1 {
        moving_average(&dynamic, smooth_len)?
    } else {
        dynamic
    };

    let min_dist = ((config.min_step_interval_sec * sample_rate).round() as usize).max(1);
    let mut step_indices: Vec<usize> = Vec::new();

    for i in 1..(smoothed.len() - 1) {
        let val = smoothed[i];
        if val >= config.min_peak_g && val >= smoothed[i - 1] && val > smoothed[i + 1] {
            if let Some(&last_idx) = step_indices.last() {
                if i - last_idx < min_dist {
                    if val > smoothed[last_idx] {
                        *step_indices.last_mut().unwrap() = i;
                    }
                    continue;
                }
            }
            step_indices.push(i);
        }
    }

    let step_count = step_indices.len();
    let duration_min = (x.len() as f64 / sample_rate) / 60.0;
    let cadence_spm = if duration_min > 0.0 {
        step_count as f64 / duration_min
    } else {
        0.0
    };

    Ok(StepSummary {
        step_indices,
        step_count,
        cadence_spm,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn resting_accelerometer_has_unit_vm_zero_enmo_and_sedentary_class() {
        let n = 200;
        let x = vec![0.0; n];
        let y = vec![0.0; n];
        let z = vec![1.0; n];

        let vm = vector_magnitude(&x, &y, &z).unwrap();
        let e = enmo(&x, &y, &z).unwrap();
        assert!(vm.iter().all(|&v| (v - 1.0).abs() < 1e-12));
        assert!(e.iter().all(|&v| v.abs() < 1e-12));

        let mean_e = e.iter().sum::<f64>() / e.len() as f64;
        assert_eq!(
            classify_activity(mean_e, ActivityThresholds::default()).unwrap(),
            ActivityIntensity::Sedentary
        );
    }

    #[test]
    fn walking_signal_detects_expected_steps_and_activity_intensity() {
        // 10 s at 50 Hz, 2.0 Hz gait -> ~20 steps (120 SPM)
        let fs = 50.0;
        let n = 500;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);

        for i in 0..n {
            let t = i as f64 / fs;
            x.push(0.1 * (TAU * 2.0 * t).cos());
            y.push(0.05 * (TAU * 1.0 * t).sin());
            z.push(1.0 + 0.45 * (TAU * 2.0 * t).sin());
        }

        let summary = detect_steps(&x, &y, &z, fs, StepConfig::default()).unwrap();
        assert!((19..=21).contains(&summary.step_count), "got {}", summary.step_count);
        assert!((110.0..=130.0).contains(&summary.cadence_spm));

        let e = enmo(&x, &y, &z).unwrap();
        let mean_e = e.iter().sum::<f64>() / e.len() as f64;
        let intensity = classify_activity(mean_e, ActivityThresholds::default()).unwrap();
        assert_eq!(intensity, ActivityIntensity::Moderate);
    }

    #[test]
    fn rejects_mismatched_axes_and_invalid_thresholds() {
        assert!(vector_magnitude(&[1.0], &[1.0, 2.0], &[1.0]).is_err());
        assert!(classify_activity(-0.1, ActivityThresholds::default()).is_err());
        assert!(classify_activity(
            0.2,
            ActivityThresholds {
                light_mg: 200.0,
                moderate_mg: 100.0,
                vigorous_mg: 400.0,
            }
        )
        .is_err());
    }
}
