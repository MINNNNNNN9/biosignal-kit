//! Discrete Wavelet Transform (Haar & Daubechies `db4`), multi-level decomposition,
//! inverse reconstruction, and VisuShrink soft-thresholding wavelet denoising.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Supported orthogonal discrete wavelet families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveletFamily {
    /// 2-tap Haar orthogonal wavelet.
    Haar,
    /// 8-tap Daubechies `db4` orthogonal wavelet.
    Db4,
}

impl WaveletFamily {
    /// Returns orthonormal low-pass (`h`) and high-pass (`g`) decomposition filter taps.
    fn filters(self) -> (&'static [f64], &'static [f64]) {
        const HAAR_H: [f64; 2] = [
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ];
        const HAAR_G: [f64; 2] = [
            std::f64::consts::FRAC_1_SQRT_2,
            -std::f64::consts::FRAC_1_SQRT_2,
        ];

        // Standard orthonormal Daubechies db4 scaling (low-pass) and wavelet (high-pass) taps.
        const DB4_H: [f64; 8] = [
            -0.010_597_401_785_069_032,
            0.032_883_011_666_885_2,
            0.030_841_381_835_560_764,
            -0.187_034_811_719_093_09,
            -0.027_983_769_416_859_854,
            0.630_880_767_929_858_9,
            0.714_846_570_552_915_7,
            0.230_377_813_308_896_5,
        ];
        const DB4_G: [f64; 8] = [
            0.230_377_813_308_896_5,
            -0.714_846_570_552_915_7,
            0.630_880_767_929_858_9,
            0.027_983_769_416_859_854,
            -0.187_034_811_719_093_09,
            -0.030_841_381_835_560_764,
            0.032_883_011_666_885_2,
            0.010_597_401_785_069_032,
        ];

        match self {
            Self::Haar => (&HAAR_H, &HAAR_G),
            Self::Db4 => (&DB4_H, &DB4_G),
        }
    }
}

/// Multi-level Discrete Wavelet Transform decomposition result.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveletDecomposition {
    /// Wavelet family used for the transform.
    pub family: WaveletFamily,
    /// Original input signal length before padding to a multiple of `2^levels`.
    pub original_len: usize,
    /// Coarsest-level approximation coefficients (`cA_L`).
    pub approx: Vec<f64>,
    /// Detail coefficients ordered from finest (`details[0]` = `cD_1`) to coarsest (`cD_L`).
    pub details: Vec<Vec<f64>>,
}

/// Single-level periodic orthogonal DWT step on an even-length slice.
pub fn dwt_step(samples: &[f64], family: WaveletFamily) -> Result<(Vec<f64>, Vec<f64>)> {
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }
    if !samples.len().is_multiple_of(2) {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "single-level periodic DWT requires an even-length slice",
        });
    }
    validate_finite(samples)?;

    let (h, g) = family.filters();
    let n = samples.len();
    let half = n / 2;
    let mut approx = vec![0.0; half];
    let mut detail = vec![0.0; half];

    for i in 0..half {
        let base = 2 * i;
        let mut a = 0.0;
        let mut d = 0.0;
        for (k, (&hk, &gk)) in h.iter().zip(g.iter()).enumerate() {
            let x = samples[(base + k) % n];
            a += hk * x;
            d += gk * x;
        }
        approx[i] = a;
        detail[i] = d;
    }

    Ok((approx, detail))
}

/// Single-level periodic orthogonal inverse DWT step reconstructing a `2 * approx.len()` signal.
pub fn idwt_step(approx: &[f64], detail: &[f64], family: WaveletFamily) -> Result<Vec<f64>> {
    if approx.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if approx.len() != detail.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: approx.len(),
            actual: detail.len(),
        });
    }
    validate_finite(approx)?;
    validate_finite(detail)?;

    let (h, g) = family.filters();
    let half = approx.len();
    let n = half * 2;
    let mut out = vec![0.0; n];

    for i in 0..half {
        let base = 2 * i;
        let a = approx[i];
        let d = detail[i];
        for (k, (&hk, &gk)) in h.iter().zip(g.iter()).enumerate() {
            out[(base + k) % n] += hk * a + gk * d;
        }
    }

    Ok(out)
}

/// Performs a multi-level orthogonal Discrete Wavelet Transform up to `levels` scales.
///
/// Automatically edge-pads signals whose length is not divisible by `2^levels` and stores
/// `original_len` so [`idwt_multilevel`] restores the exact original length.
pub fn dwt_multilevel(
    samples: &[f64],
    family: WaveletFamily,
    levels: usize,
) -> Result<WaveletDecomposition> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if levels == 0 || levels > 20 {
        return Err(BiosignalError::InvalidParameter {
            name: "levels",
            reason: "levels must be within 1..=20",
        });
    }
    validate_finite(samples)?;

    let block = 1usize << levels;
    let padded_len = samples.len().div_ceil(block) * block;
    let mut current = Vec::with_capacity(padded_len);
    current.extend_from_slice(samples);
    if padded_len > samples.len() {
        let last = *samples.last().unwrap();
        current.resize(padded_len, last);
    }

    let mut details = Vec::with_capacity(levels);
    for _ in 0..levels {
        let (a, d) = dwt_step(&current, family)?;
        details.push(d);
        current = a;
    }

    Ok(WaveletDecomposition {
        family,
        original_len: samples.len(),
        approx: current,
        details,
    })
}

/// Reconstructs a time-domain signal from a [`WaveletDecomposition`].
pub fn idwt_multilevel(decomp: &WaveletDecomposition) -> Result<Vec<f64>> {
    if decomp.details.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let mut current = decomp.approx.clone();
    for detail in decomp.details.iter().rev() {
        current = idwt_step(&current, detail, decomp.family)?;
    }
    current.truncate(decomp.original_len);
    Ok(current)
}

fn median_abs(values: &[f64]) -> f64 {
    let mut abs_vals: Vec<f64> = values.iter().map(|v| v.abs()).collect();
    abs_vals.sort_by(|a, b| a.total_cmp(b));
    let n = abs_vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        abs_vals[n / 2]
    } else {
        0.5 * (abs_vals[n / 2 - 1] + abs_vals[n / 2])
    }
}

fn soft_threshold(x: f64, lambda: f64) -> f64 {
    if x > lambda {
        x - lambda
    } else if x < -lambda {
        x + lambda
    } else {
        0.0
    }
}

/// Denoises a biomedical signal via multi-level DWT with VisuShrink soft thresholding.
///
/// Estimates noise `sigma` from the finest detail level via `MAD / 0.6745` and applies
/// `threshold = threshold_scale * sigma * sqrt(2 * ln(N))` across all detail levels.
pub fn wavelet_denoise(
    samples: &[f64],
    family: WaveletFamily,
    levels: usize,
    threshold_scale: f64,
) -> Result<Vec<f64>> {
    if !threshold_scale.is_finite() || threshold_scale < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "threshold_scale",
            reason: "must be finite and >= 0.0",
        });
    }
    let mut decomp = dwt_multilevel(samples, family, levels)?;
    let mad = median_abs(&decomp.details[0]);
    let sigma = mad / 0.674_489_75;
    let n = samples.len().max(2) as f64;
    let lambda = threshold_scale * sigma * (2.0 * n.ln()).sqrt();

    for detail in &mut decomp.details {
        for coeff in detail.iter_mut() {
            *coeff = soft_threshold(*coeff, lambda);
        }
    }

    idwt_multilevel(&decomp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;
    use std::f64::consts::TAU;

    #[test]
    fn haar_and_db4_multilevel_dwt_reconstruct_exact() {
        let sig: Vec<f64> = (0..137)
            .map(|i| (TAU * 0.05 * i as f64).sin() + 0.3 * (TAU * 0.17 * i as f64).cos())
            .collect();

        for family in [WaveletFamily::Haar, WaveletFamily::Db4] {
            let decomp = dwt_multilevel(&sig, family, 3).unwrap();
            let rec = idwt_multilevel(&decomp).unwrap();
            assert_eq!(rec.len(), sig.len());
            let max_err = sig
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-11,
                "family {family:?} reconstruction error too high: {max_err}"
            );
        }
    }

    #[test]
    fn wavelet_denoising_reduces_rmse_on_noisy_sinusoid() {
        let n = 512;
        let clean: Vec<f64> = (0..n)
            .map(|i| (TAU * 4.0 * i as f64 / n as f64).sin())
            .collect();
        let mut rng = DeterministicRng::new(77);
        let noisy: Vec<f64> = clean
            .iter()
            .map(|&c| c + 0.35 * rng.next_gaussian())
            .collect();

        let denoised = wavelet_denoise(&noisy, WaveletFamily::Db4, 4, 1.0).unwrap();

        let rmse_noisy = (clean
            .iter()
            .zip(noisy.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        let rmse_denoised = (clean
            .iter()
            .zip(denoised.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();

        assert!(
            rmse_denoised < rmse_noisy * 0.5,
            "expected wavelet denoising to halve RMSE: noisy={rmse_noisy:.4}, denoised={rmse_denoised:.4}"
        );
    }

    #[test]
    fn rejects_invalid_wavelet_parameters() {
        assert!(dwt_step(&[1.0, 2.0, 3.0], WaveletFamily::Haar).is_err());
        assert!(dwt_multilevel(&[1.0; 16], WaveletFamily::Db4, 0).is_err());
        assert!(wavelet_denoise(&[1.0; 16], WaveletFamily::Db4, 2, -0.5).is_err());
    }
}
