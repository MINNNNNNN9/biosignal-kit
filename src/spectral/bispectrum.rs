//! Higher-order spectral analysis: Welch-averaged Bispectrum and normalized squared Bicoherence
//! for detecting quadratic phase coupling (QPC) in EEG and biomedical signals.

use crate::error::{BiosignalError, Result};
use crate::normalize::remove_mean;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::fft::{fft_real, Complex64};
use crate::window::{generate_window, WindowType};

/// Result of Welch-averaged Bispectrum and Bicoherence estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct BispectrumResult {
    /// One-sided frequency axis in Hz (`0..=Nyquist`, length `n_bins`).
    pub freqs_hz: Vec<f64>,
    /// Complex bispectrum `B[k1][k2] = E[X(k1) * X(k2) * conj(X(k1 + k2))]` for `k1 + k2 < n_bins`
    /// (`0.0` outside the valid triangle).
    pub bispectrum: Vec<Vec<Complex64>>,
    /// Normalized squared bicoherence `b^2[k1][k2]` in `[0.0, 1.0]`.
    pub bicoherence_sq: Vec<Vec<f64>>,
    /// Number of overlapping segments averaged.
    pub num_segments: usize,
}

impl BispectrumResult {
    /// Returns the peak `(f1_hz, f2_hz, bicoherence_sq)` inside the principal non-redundant
    /// triangle `0 < k2 <= k1` with `k1 + k2 < n_bins`.
    pub fn peak_bicoherence(&self) -> Option<(f64, f64, f64)> {
        let n_bins = self.freqs_hz.len();
        let mut best: Option<(f64, f64, f64)> = None;
        for k1 in 1..n_bins {
            for k2 in 1..=k1 {
                if k1 + k2 >= n_bins {
                    continue;
                }
                let val = self.bicoherence_sq[k1][k2];
                match best {
                    None => best = Some((self.freqs_hz[k1], self.freqs_hz[k2], val)),
                    Some((_, _, b)) if val > b => {
                        best = Some((self.freqs_hz[k1], self.freqs_hz[k2], val))
                    }
                    _ => {}
                }
            }
        }
        best
    }
}

/// Computes the Welch-averaged Bispectrum and Kim-Powers normalized squared Bicoherence
/// `b^2(f1, f2) = |E[X(f1) X(f2) X*(f1+f2)]|^2 / (E[|X(f1) X(f2)|^2] * E[|X(f1+f2)|^2])`.
pub fn compute_bispectrum(
    samples: &[f64],
    sample_rate: f64,
    segment_len: usize,
    overlap: usize,
    window: WindowType,
) -> Result<BispectrumResult> {
    validate_sample_rate(sample_rate)?;
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if segment_len < 8 || !segment_len.is_power_of_two() {
        return Err(BiosignalError::InvalidParameter {
            name: "segment_len",
            reason: "must be a power of two >= 8",
        });
    }
    if overlap >= segment_len {
        return Err(BiosignalError::InvalidParameter {
            name: "overlap",
            reason: "must be strictly less than segment_len",
        });
    }
    if samples.len() < segment_len {
        return Err(BiosignalError::InsufficientSamples {
            required: segment_len,
            actual: samples.len(),
        });
    }

    let step = segment_len - overlap;
    let win = generate_window(window, segment_len)?;
    let n_bins = segment_len / 2 + 1;

    let freqs_hz: Vec<f64> = (0..n_bins)
        .map(|k| k as f64 * sample_rate / segment_len as f64)
        .collect();

    let mut bisp_acc = vec![vec![Complex64::new(0.0, 0.0); n_bins]; n_bins];
    let mut denom_p12 = vec![vec![0.0; n_bins]; n_bins];
    let mut denom_p3 = vec![0.0; n_bins];
    let mut num_segments = 0usize;

    let mut start = 0usize;
    while start + segment_len <= samples.len() {
        let centered = remove_mean(&samples[start..start + segment_len])?;
        let windowed: Vec<f64> = centered.iter().zip(win.iter()).map(|(&x, &w)| x * w).collect();
        let spec = fft_real(&windowed)?;

        for k3 in 0..n_bins {
            denom_p3[k3] += spec[k3].norm_sqr();
        }
        for k1 in 0..n_bins {
            let x1 = spec[k1];
            for k2 in 0..n_bins {
                let k3 = k1 + k2;
                if k3 >= n_bins {
                    break;
                }
                let x2 = spec[k2];
                let x12 = x1 * x2;
                let prod = x12 * spec[k3].conj();
                bisp_acc[k1][k2] = bisp_acc[k1][k2] + prod;
                denom_p12[k1][k2] += x12.norm_sqr();
            }
        }
        num_segments += 1;
        start += step;
    }

    let inv_seg = 1.0 / num_segments as f64;
    let mut bispectrum = vec![vec![Complex64::new(0.0, 0.0); n_bins]; n_bins];
    let mut bicoherence_sq = vec![vec![0.0; n_bins]; n_bins];

    for k1 in 0..n_bins {
        for k2 in 0..n_bins {
            let k3 = k1 + k2;
            if k3 >= n_bins {
                break;
            }
            let raw = bisp_acc[k1][k2];
            let b = Complex64::new(raw.re * inv_seg, raw.im * inv_seg);
            bispectrum[k1][k2] = b;
            let p12 = denom_p12[k1][k2] * inv_seg;
            let p3 = denom_p3[k3] * inv_seg;
            let denom = p12 * p3;
            if denom > 1e-24 {
                bicoherence_sq[k1][k2] = (b.norm_sqr() / denom).clamp(0.0, 1.0);
            }
        }
    }

    Ok(BispectrumResult {
        freqs_hz,
        bispectrum,
        bicoherence_sq,
        num_segments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;
    use std::f64::consts::TAU;

    #[test]
    fn bicoherence_detects_quadratic_phase_coupling_vs_uncoupled_phases() {
        let fs = 128.0;
        let seg_len = 64; // df = 2.0 Hz
        let n_segs = 40;
        let mut rng = DeterministicRng::new(42);

        // Coupled signal: f1=10 Hz (bin 5), f2=16 Hz (bin 8), f3=26 Hz (bin 13) with phi3 = phi1 + phi2
        let mut coupled = Vec::with_capacity(seg_len * n_segs);
        let mut uncoupled = Vec::with_capacity(seg_len * n_segs);

        for _ in 0..n_segs {
            let phi1 = TAU * rng.next_f64_open();
            let phi2 = TAU * rng.next_f64_open();
            let phi3_rand = TAU * rng.next_f64_open();
            for i in 0..seg_len {
                let t = i as f64 / fs;
                let base = (TAU * 10.0 * t + phi1).cos() + (TAU * 16.0 * t + phi2).cos();
                coupled.push(base + (TAU * 26.0 * t + phi1 + phi2).cos());
                uncoupled.push(base + (TAU * 26.0 * t + phi3_rand).cos());
            }
        }

        let res_c = compute_bispectrum(&coupled, fs, seg_len, 0, WindowType::Hann).unwrap();
        let res_u = compute_bispectrum(&uncoupled, fs, seg_len, 0, WindowType::Hann).unwrap();

        let b2_coupled = res_c.bicoherence_sq[8][5];
        let b2_uncoupled = res_u.bicoherence_sq[8][5];
        assert!(
            b2_coupled > 0.85,
            "expected high bicoherence for QPC, got {b2_coupled}"
        );
        assert!(
            b2_uncoupled < 0.25,
            "expected low bicoherence for random phase, got {b2_uncoupled}"
        );

        let (pf1, pf2, pval) = res_c.peak_bicoherence().unwrap();
        assert!((pf1 - 16.0).abs() < 1e-6);
        assert!((pf2 - 10.0).abs() < 1e-6);
        assert!(pval > 0.85);
    }
}
