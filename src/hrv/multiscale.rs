//! Multiscale Sample Entropy (MSE) via coarse-graining (Costa et al., 2002).

use crate::error::{BiosignalError, Result};
use crate::hrv::sample_entropy;
use crate::signal::validate_finite;
use crate::stats::std_dev;

/// Result of Multiscale Sample Entropy analysis across coarse-graining scales `1..=max_scale`.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiscaleEntropy {
    /// Coarse-graining scale factors (`1, 2, ..., max_scale`).
    pub scales: Vec<usize>,
    /// Sample Entropy at each scale (`None` if zero template matches occurred at that scale).
    pub entropies: Vec<Option<f64>>,
    /// Complexity Index (CI): sum of defined Sample Entropy values across all scales.
    pub complexity_index: f64,
}

/// Coarse-grains a time series by averaging non-overlapping consecutive blocks of `scale` samples.
pub fn coarse_grain(samples: &[f64], scale: usize) -> Result<Vec<f64>> {
    if scale == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "scale",
            reason: "coarse-graining scale must be >= 1",
        });
    }
    if samples.len() < scale {
        return Err(BiosignalError::InsufficientSamples {
            required: scale,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    if scale == 1 {
        return Ok(samples.to_vec());
    }

    let n_blocks = samples.len() / scale;
    let inv = 1.0 / scale as f64;
    let mut out = Vec::with_capacity(n_blocks);
    for chunk in samples.chunks_exact(scale) {
        out.push(chunk.iter().sum::<f64>() * inv);
    }
    Ok(out)
}

/// Computes Multiscale Sample Entropy `MSE(m, r_fraction, 1..=max_scale)`.
///
/// Uses a fixed tolerance radius `r = r_fraction * std_dev(samples)` across all scales
/// following Costa et al. (2002) (typical HRV parameters: `m = 2`, `r_fraction = 0.15` or `0.20`).
pub fn multiscale_sample_entropy(
    samples: &[f64],
    m: usize,
    r_fraction: f64,
    max_scale: usize,
) -> Result<MultiscaleEntropy> {
    if m == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "m",
            reason: "embedding dimension m must be >= 1",
        });
    }
    if !r_fraction.is_finite() || r_fraction <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "r_fraction",
            reason: "tolerance fraction must be finite and > 0.0",
        });
    }
    if max_scale == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "max_scale",
            reason: "max_scale must be >= 1",
        });
    }
    let min_required = (m + 2) * max_scale;
    if samples.len() < min_required {
        return Err(BiosignalError::InsufficientSamples {
            required: min_required,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let sd = std_dev(samples)?;
    if sd <= 1e-15 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "cannot compute multiscale entropy on a constant signal",
        });
    }
    let r = r_fraction * sd;

    let mut scales = Vec::with_capacity(max_scale);
    let mut entropies = Vec::with_capacity(max_scale);
    let mut complexity_index = 0.0;

    for scale in 1..=max_scale {
        let cg = coarse_grain(samples, scale)?;
        let se = sample_entropy(&cg, m, r)?;
        if let Some(val) = se {
            complexity_index += val;
        }
        scales.push(scale);
        entropies.push(se);
    }

    Ok(MultiscaleEntropy {
        scales,
        entropies,
        complexity_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::{gaussian_noise, sine_wave};

    #[test]
    fn white_noise_entropy_decreases_across_coarse_scales_and_exceeds_sine_ci() {
        let noise = gaussian_noise(1.0, 12.0, 50.0, 31).unwrap();
        let sine = sine_wave(1.0, 1.0, 0.0, 12.0, 50.0).unwrap();

        let mse_noise = multiscale_sample_entropy(noise.samples(), 2, 0.2, 5).unwrap();
        let mse_sine = multiscale_sample_entropy(sine.samples(), 2, 0.2, 5).unwrap();

        assert_eq!(mse_noise.scales, vec![1, 2, 3, 4, 5]);
        let s1 = mse_noise.entropies[0].unwrap();
        let s5 = mse_noise.entropies[4].unwrap();
        // Classic Costa et al. property: white noise SampEn monotonically decreases with scale
        assert!(
            s1 > s5,
            "expected white noise SampEn at scale 1 ({s1}) > scale 5 ({s5})"
        );
        assert!(
            mse_noise.complexity_index > mse_sine.complexity_index,
            "expected noise CI ({}) > sine CI ({})",
            mse_noise.complexity_index,
            mse_sine.complexity_index
        );
    }

    #[test]
    fn rejects_invalid_mse_arguments() {
        assert!(coarse_grain(&[1.0, 2.0, 3.0], 0).is_err());
        assert!(multiscale_sample_entropy(&[1.0; 100], 2, 0.2, 3).is_err()); // constant signal
        assert!(multiscale_sample_entropy(&[1.0, 2.0, 3.0, 4.0], 2, 0.2, 3).is_err());
    }
}
