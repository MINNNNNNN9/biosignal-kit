//! Wavelet Packet Decomposition (WPD): full binary sub-band decomposition,
//! exact reconstruction, sub-band energy distribution, and Shannon wavelet packet entropy.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::spectral::wavelet::{dwt_step, idwt_step, WaveletFamily};

/// Full binary Wavelet Packet Decomposition tree at a fixed depth `levels`.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveletPacketTree {
    /// Orthogonal wavelet family (`Haar` or `Db4`).
    pub family: WaveletFamily,
    /// Decomposition depth `L` (`2^L` leaf sub-band nodes).
    pub levels: usize,
    /// Original signal length before edge-padding to a multiple of `2^levels`.
    pub original_len: usize,
    /// Terminal leaf packet coefficients (`2^levels` nodes in binary path order).
    pub leaves: Vec<Vec<f64>>,
}

impl WaveletPacketTree {
    /// Returns the number of terminal sub-band packet nodes (`2^levels`).
    pub fn num_leaves(&self) -> usize {
        self.leaves.len()
    }

    /// Computes the raw squared-L2 energy of each terminal packet node.
    pub fn leaf_energies(&self) -> Vec<f64> {
        self.leaves
            .iter()
            .map(|coeffs| coeffs.iter().map(|&c| c * c).sum())
            .collect()
    }

    /// Computes the normalized relative energy distribution across terminal packet nodes.
    pub fn relative_energies(&self) -> Vec<f64> {
        let energies = self.leaf_energies();
        let total: f64 = energies.iter().sum();
        if total <= 1e-18 {
            vec![0.0; energies.len()]
        } else {
            energies.into_iter().map(|e| e / total).collect()
        }
    }

    /// Computes normalized Shannon wavelet packet entropy in `[0.0, 1.0]` over terminal sub-band energies.
    pub fn shannon_entropy(&self) -> f64 {
        let probs = self.relative_energies();
        let m = probs.len();
        if m <= 1 {
            return 0.0;
        }
        let mut h = 0.0;
        for p in probs {
            if p > 0.0 {
                h -= p * p.ln();
            }
        }
        h / (m as f64).ln()
    }
}

/// Performs a full `levels`-deep Wavelet Packet Decomposition using orthogonal DWT filter banks.
///
/// Signals whose length is not divisible by `2^levels` are edge-padded with their final sample;
/// [`wpd_reconstruct`] truncates back to `original_len`.
pub fn wpd_decompose(
    samples: &[f64],
    family: WaveletFamily,
    levels: usize,
) -> Result<WaveletPacketTree> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if levels == 0 || levels > 10 {
        return Err(BiosignalError::InvalidParameter {
            name: "levels",
            reason: "WPD levels must be within 1..=10",
        });
    }
    validate_finite(samples)?;

    let block = 1usize << levels;
    let padded_len = samples.len().div_ceil(block) * block;
    let mut root = Vec::with_capacity(padded_len);
    root.extend_from_slice(samples);
    if padded_len > samples.len() {
        let last = *samples.last().unwrap();
        root.resize(padded_len, last);
    }

    let mut current_level = vec![root];
    for _ in 0..levels {
        let mut next_level = Vec::with_capacity(current_level.len() * 2);
        for node in &current_level {
            let (a, d) = dwt_step(node, family)?;
            next_level.push(a);
            next_level.push(d);
        }
        current_level = next_level;
    }

    Ok(WaveletPacketTree {
        family,
        levels,
        original_len: samples.len(),
        leaves: current_level,
    })
}

/// Reconstructs the time-domain signal from all terminal leaf packets of a [`WaveletPacketTree`].
pub fn wpd_reconstruct(tree: &WaveletPacketTree) -> Result<Vec<f64>> {
    let expected = 1usize << tree.levels;
    if tree.leaves.len() != expected {
        return Err(BiosignalError::LengthMismatch {
            expected,
            actual: tree.leaves.len(),
        });
    }

    let mut current = tree.leaves.clone();
    while current.len() > 1 {
        let mut parent = Vec::with_capacity(current.len() / 2);
        for pair in current.as_chunks::<2>().0 {
            parent.push(idwt_step(&pair[0], &pair[1], tree.family)?);
        }
        current = parent;
    }

    let mut out = current.pop().ok_or(BiosignalError::EmptySignal)?;
    out.truncate(tree.original_len);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn wpd_conserves_energy_and_reconstructs_exactly() {
        let sig: Vec<f64> = (0..128)
            .map(|i| (TAU * 0.04 * i as f64).sin() + 0.5 * (TAU * 0.31 * i as f64).cos())
            .collect();
        let total_energy: f64 = sig.iter().map(|&x| x * x).sum();

        for family in [WaveletFamily::Haar, WaveletFamily::Db4] {
            let tree = wpd_decompose(&sig, family, 3).unwrap();
            assert_eq!(tree.num_leaves(), 8);

            let packet_energy: f64 = tree.leaf_energies().iter().sum();
            assert!(
                (packet_energy - total_energy).abs() < 1e-8,
                "Parseval energy mismatch: {packet_energy} vs {total_energy}"
            );

            let rec = wpd_reconstruct(&tree).unwrap();
            let max_err = sig
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_err < 1e-11, "WPD reconstruction error: {max_err}");
        }
    }

    #[test]
    fn shannon_entropy_distinguishes_pure_tone_from_broadband_noise() {
        let n = 256;
        let pure_tone: Vec<f64> = (0..n)
            .map(|i| (TAU * 0.03 * i as f64).sin())
            .collect();
        let mut state: u64 = 0x1122_3344_5566_7788;
        let broadband: Vec<f64> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5
            })
            .collect();

        let h_tone = wpd_decompose(&pure_tone, WaveletFamily::Db4, 3)
            .unwrap()
            .shannon_entropy();
        let h_noise = wpd_decompose(&broadband, WaveletFamily::Db4, 3)
            .unwrap()
            .shannon_entropy();

        assert!(
            h_noise > h_tone + 0.3,
            "expected broadband entropy ({h_noise}) >> tone entropy ({h_tone})"
        );
    }

    #[test]
    fn rejects_invalid_wpd_levels() {
        assert!(wpd_decompose(&[1.0; 32], WaveletFamily::Haar, 0).is_err());
        assert!(wpd_decompose(&[1.0; 32], WaveletFamily::Haar, 11).is_err());
    }
}
