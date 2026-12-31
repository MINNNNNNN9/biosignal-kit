//! Approximate Entropy (ApEn) and Sample Entropy (SampEn) for physiological complexity analysis.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

fn chebyshev_within(a: &[f64], b: &[f64], r: f64) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| (x - y).abs() <= r)
}

fn validate_entropy_args(samples: &[f64], m: usize, r: f64) -> Result<()> {
    if m == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "m",
            reason: "embedding dimension m must be >= 1",
        });
    }
    if !r.is_finite() || r <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "r",
            reason: "tolerance radius r must be finite and > 0.0",
        });
    }
    if samples.len() <= m + 1 {
        return Err(BiosignalError::InsufficientSamples {
            required: m + 2,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;
    Ok(())
}

/// Computes Approximate Entropy `ApEn(m, r)` using Chebyshev (`L_inf`) template distance.
///
/// Typical HRV parameters are `m = 2` and `r = 0.2 * std_dev(samples)`.
pub fn approximate_entropy(samples: &[f64], m: usize, r: f64) -> Result<f64> {
    validate_entropy_args(samples, m, r)?;

    let phi = |dim: usize| -> f64 {
        let count = samples.len() - dim + 1;
        let mut sum_ln = 0.0;
        for i in 0..count {
            let mut matches = 0usize;
            let ti = &samples[i..i + dim];
            for j in 0..count {
                if chebyshev_within(ti, &samples[j..j + dim], r) {
                    matches += 1;
                }
            }
            sum_ln += (matches as f64 / count as f64).ln();
        }
        sum_ln / count as f64
    };

    Ok(phi(m) - phi(m + 1))
}

/// Computes Sample Entropy `SampEn(m, r)` excluding self-matches (Richman & Moorman, 2000).
///
/// Returns `Ok(None)` if zero template matches exist at length `m` or `m + 1`.
pub fn sample_entropy(samples: &[f64], m: usize, r: f64) -> Result<Option<f64>> {
    validate_entropy_args(samples, m, r)?;

    let n = samples.len();
    let max_i = n - m;
    let mut b_matches = 0u64;
    let mut a_matches = 0u64;

    for i in 0..max_i {
        for j in (i + 1)..max_i {
            if chebyshev_within(&samples[i..i + m], &samples[j..j + m], r) {
                b_matches += 1;
                if (samples[i + m] - samples[j + m]).abs() <= r {
                    a_matches += 1;
                }
            }
        }
    }

    if b_matches == 0 || a_matches == 0 {
        return Ok(None);
    }

    Ok(Some(-((a_matches as f64) / (b_matches as f64)).ln()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::std_dev;
    use crate::synth::{gaussian_noise, sine_wave};

    #[test]
    fn white_noise_has_much_higher_entropy_than_periodic_sine() {
        let sine = sine_wave(1.0, 1.0, 0.0, 2.0, 50.0).unwrap();
        let noise = gaussian_noise(1.0, 2.0, 50.0, 77).unwrap();

        let r_sine = 0.2 * std_dev(sine.samples()).unwrap();
        let r_noise = 0.2 * std_dev(noise.samples()).unwrap();

        let ap_sine = approximate_entropy(sine.samples(), 2, r_sine).unwrap();
        let ap_noise = approximate_entropy(noise.samples(), 2, r_noise).unwrap();
        assert!(
            ap_noise > ap_sine * 2.0,
            "expected noise ApEn ({ap_noise}) >> sine ApEn ({ap_sine})"
        );

        let se_sine = sample_entropy(sine.samples(), 2, r_sine).unwrap().unwrap();
        let se_noise = sample_entropy(noise.samples(), 2, r_noise).unwrap().unwrap();
        assert!(
            se_noise > se_sine * 3.0,
            "expected noise SampEn ({se_noise}) >> sine SampEn ({se_sine})"
        );
    }

    #[test]
    fn rejects_invalid_embedding_or_tolerance() {
        assert!(approximate_entropy(&[1.0; 10], 0, 0.2).is_err());
        assert!(sample_entropy(&[1.0; 10], 2, 0.0).is_err());
        assert!(sample_entropy(&[1.0, 2.0, 3.0], 2, 0.2).is_err());
    }
}
