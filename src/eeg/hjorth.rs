//! Hjorth time-domain EEG descriptors: Activity, Mobility, and Complexity (Hjorth, 1970).

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::stats::population_variance;

/// Hjorth parameters describing signal variance, mean frequency, and bandwidth.
#[derive(Debug, Clone, PartialEq)]
pub struct HjorthParameters {
    /// Signal variance `Var(x)`.
    pub activity: f64,
    /// Square root of the ratio of first-derivative variance to signal variance.
    pub mobility: f64,
    /// Ratio of first-derivative mobility to signal mobility (`~1.0` for a pure sinusoid).
    pub complexity: f64,
}

/// Computes Hjorth Activity, Mobility, and Complexity from a finite signal slice (`len >= 4`).
pub fn compute_hjorth(samples: &[f64]) -> Result<HjorthParameters> {
    if samples.len() < 4 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let activity = population_variance(samples)?;
    if activity <= 1e-18 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "cannot compute Hjorth parameters for a constant signal",
        });
    }

    let d1: Vec<f64> = samples.windows(2).map(|w| w[1] - w[0]).collect();
    let var_d1 = population_variance(&d1)?;
    if var_d1 <= 1e-18 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "first derivative variance is zero (linear ramp)",
        });
    }

    let d2: Vec<f64> = d1.windows(2).map(|w| w[1] - w[0]).collect();
    let var_d2 = population_variance(&d2)?;

    let mobility = (var_d1 / activity).sqrt();
    let mobility_d1 = (var_d2 / var_d1).sqrt();
    let complexity = mobility_d1 / mobility;

    Ok(HjorthParameters {
        activity,
        mobility,
        complexity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{gaussian_noise, sine_wave};

    #[test]
    fn pure_sine_has_complexity_near_one_and_higher_freq_has_higher_mobility() {
        let slow = sine_wave(5.0, 1.0, 0.0, 4.0, 256.0).unwrap();
        let fast = sine_wave(20.0, 1.0, 0.0, 4.0, 256.0).unwrap();

        let h_slow = compute_hjorth(slow.samples()).unwrap();
        let h_fast = compute_hjorth(fast.samples()).unwrap();

        assert!((h_slow.complexity - 1.0).abs() < 0.05);
        assert!((h_fast.complexity - 1.0).abs() < 0.05);
        assert!(h_fast.mobility > h_slow.mobility * 3.5);
    }

    #[test]
    fn broadband_noise_has_higher_complexity_than_sine() {
        let sine = sine_wave(10.0, 1.0, 0.0, 4.0, 256.0).unwrap();
        let noise = gaussian_noise(1.0, 4.0, 256.0, 7).unwrap();

        let h_sine = compute_hjorth(sine.samples()).unwrap();
        let h_noise = compute_hjorth(noise.samples()).unwrap();
        assert!(h_noise.complexity > h_sine.complexity * 1.15);
    }
}
