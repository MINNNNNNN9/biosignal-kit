//! Discrete Wavelet Transform (DWT) and inverse transform (IDWT) for biomedical signals.
//!
//! Supports orthogonal Haar and Daubechies-4 (`db4`) wavelets with periodic boundary
//! extension, providing exact reconstruction and Parseval energy preservation.

pub mod denoise;

pub use denoise::{
    apply_threshold, visushrink_denoise, wavedec, waverec, ThresholdMode, WaveletDecomposition,
};

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Supported orthogonal discrete wavelet families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wavelet {
    /// 2-tap Haar wavelet (order 1 Daubechies).
    Haar,
    /// 4-tap Daubechies-4 (`db4`) wavelet, widely used for ECG/EEG analysis.
    Db4,
}

impl Wavelet {
    /// Returns the orthonormal scaling (low-pass) and wavelet (high-pass) filter coefficients.
    pub fn filters(self) -> (&'static [f64], &'static [f64]) {
        const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
        const HAAR_H: [f64; 2] = [INV_SQRT2, INV_SQRT2];
        const HAAR_G: [f64; 2] = [INV_SQRT2, -INV_SQRT2];

        // Daubechies-4 orthonormal filter taps:
        // h0 = (1 + sqrt(3)) / (4*sqrt(2))
        // h1 = (3 + sqrt(3)) / (4*sqrt(2))
        // h2 = (3 - sqrt(3)) / (4*sqrt(2))
        // h3 = (1 - sqrt(3)) / (4*sqrt(2))
        const DB4_H: [f64; 4] = [
            0.482_962_913_144_534_16,
            0.836_516_303_737_807_9,
            0.224_143_868_042_013_4,
            -0.129_409_522_551_260_37,
        ];
        const DB4_G: [f64; 4] = [
            -0.129_409_522_551_260_37,
            -0.224_143_868_042_013_4,
            0.836_516_303_737_807_9,
            -0.482_962_913_144_534_16,
        ];

        match self {
            Self::Haar => (&HAAR_H, &HAAR_G),
            Self::Db4 => (&DB4_H, &DB4_G),
        }
    }

    /// Returns the number of taps in this wavelet's filter bank.
    pub fn filter_len(self) -> usize {
        self.filters().0.len()
    }
}

/// Output of a single-level discrete wavelet decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct DwtLevel {
    /// Low-frequency approximation coefficients (`cA`).
    pub approx: Vec<f64>,
    /// High-frequency detail coefficients (`cD`).
    pub detail: Vec<f64>,
}

/// Computes a single-level periodic orthogonal Discrete Wavelet Transform (DWT).
///
/// The input length must be even and at least `wavelet.filter_len()`.
pub fn dwt_single(samples: &[f64], wavelet: Wavelet) -> Result<DwtLevel> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let (h, g) = wavelet.filters();
    let n = samples.len();
    if n < h.len() {
        return Err(BiosignalError::InsufficientSamples {
            required: h.len(),
            actual: n,
        });
    }
    if !n.is_multiple_of(2) {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "length must be even for single-level periodic DWT",
        });
    }
    validate_finite(samples)?;

    let half = n / 2;
    let mut approx = vec![0.0; half];
    let mut detail = vec![0.0; half];

    for k in 0..half {
        let base = 2 * k;
        let mut a = 0.0;
        let mut d = 0.0;
        for m in 0..h.len() {
            let x = samples[(base + m) % n];
            a += h[m] * x;
            d += g[m] * x;
        }
        approx[k] = a;
        detail[k] = d;
    }

    Ok(DwtLevel { approx, detail })
}

/// Computes the exact inverse periodic orthogonal Discrete Wavelet Transform (IDWT).
///
/// `approx` and `detail` must have equal, non-empty lengths such that `2 * approx.len() >= wavelet.filter_len()`.
pub fn idwt_single(approx: &[f64], detail: &[f64], wavelet: Wavelet) -> Result<Vec<f64>> {
    if approx.len() != detail.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: approx.len(),
            actual: detail.len(),
        });
    }
    if approx.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let (h, g) = wavelet.filters();
    let n = approx.len() * 2;
    if n < h.len() {
        return Err(BiosignalError::InsufficientSamples {
            required: h.len() / 2,
            actual: approx.len(),
        });
    }
    validate_finite(approx)?;
    validate_finite(detail)?;

    let mut out = vec![0.0; n];
    for k in 0..approx.len() {
        let a = approx[k];
        let d = detail[k];
        let base = 2 * k;
        for m in 0..h.len() {
            out[(base + m) % n] += h[m] * a + g[m] * d;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn haar_dwt_idwt_perfect_reconstruction_and_energy() {
        let signal = vec![1.0, 3.0, -2.0, 4.0, 0.5, -1.5, 2.5, 0.0];
        let level = dwt_single(&signal, Wavelet::Haar).unwrap();
        assert_eq!(level.approx.len(), 4);
        assert_eq!(level.detail.len(), 4);

        // Parseval energy preservation
        let e_in: f64 = signal.iter().map(|x| x * x).sum();
        let e_out: f64 = level
            .approx
            .iter()
            .chain(level.detail.iter())
            .map(|x| x * x)
            .sum();
        assert!((e_in - e_out).abs() < 1e-12);

        let recon = idwt_single(&level.approx, &level.detail, Wavelet::Haar).unwrap();
        for (orig, rec) in signal.iter().zip(recon.iter()) {
            assert!((orig - rec).abs() < 1e-12);
        }
    }

    #[test]
    fn db4_dwt_idwt_perfect_reconstruction_and_vanishing_moments() {
        // Linear ramp should produce near-zero interior detail coefficients for db4 (2 vanishing moments)
        let signal: Vec<f64> = (0..32).map(|i| 2.0 * i as f64 + 1.0).collect();
        let level = dwt_single(&signal, Wavelet::Db4).unwrap();

        // Interior detail coefficients (excluding periodic boundary wrap at end) must be ~0
        for &d in &level.detail[..14] {
            assert!(d.abs() < 1e-11, "expected vanishing detail, got {d}");
        }

        let recon = idwt_single(&level.approx, &level.detail, Wavelet::Db4).unwrap();
        for (orig, rec) in signal.iter().zip(recon.iter()) {
            assert!((orig - rec).abs() < 1e-11);
        }
    }

    #[test]
    fn rejects_odd_length_and_mismatched_coefficients() {
        assert!(dwt_single(&[1.0, 2.0, 3.0], Wavelet::Haar).is_err());
        assert!(dwt_single(&[1.0, 2.0], Wavelet::Db4).is_err());
        assert!(idwt_single(&[1.0, 2.0], &[1.0], Wavelet::Haar).is_err());
    }
}
