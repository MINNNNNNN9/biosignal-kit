//! FastICA blind source separation for multi-channel physiological signals (e.g., EEG EOG/EMG artifact removal).

use crate::error::{BiosignalError, Result};
use crate::linalg::Matrix;
use crate::multichannel::pca::compute_pca;
use crate::multichannel::MultiChannelSignal;
use crate::signal::Signal;
use crate::synth::DeterministicRng;

/// Configuration for deflationary FastICA (`logcosh` / `tanh` contrast function).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FastIcaConfig {
    /// Number of independent components to extract (`None` uses all channels).
    pub n_components: Option<usize>,
    /// Maximum fixed-point iterations per component (default `200`).
    pub max_iters: usize,
    /// Convergence tolerance on `1 - |<w_new, w_old>|` (default `1e-5`).
    pub tol: f64,
    /// Deterministic PRNG seed for reproducible initial weights (default `42`).
    pub seed: u64,
}

impl Default for FastIcaConfig {
    fn default() -> Self {
        Self {
            n_components: None,
            max_iters: 200,
            tol: 1e-5,
            seed: 42,
        }
    }
}

/// Fitted FastICA decomposition model and extracted independent source signals.
#[derive(Debug, Clone, PartialEq)]
pub struct FastIcaModel {
    /// Per-channel arithmetic means removed prior to whitening.
    pub means: Vec<f64>,
    /// Full unmixing matrix `W` (`K x C`) mapping centered observations to independent sources.
    pub unmixing_matrix: Matrix,
    /// Mixing matrix `A` (`C x K`) mapping independent sources back to centered observations.
    pub mixing_matrix: Matrix,
    /// Extracted independent source waveforms (`IC1..ICK`).
    pub sources: MultiChannelSignal,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn normalize_unit(v: &mut [f64]) {
    let norm = dot(v, v).sqrt();
    if norm > 1e-15 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Performs FastICA blind source separation on a synchronized [`MultiChannelSignal`].
pub fn fast_ica(recording: &MultiChannelSignal, config: FastIcaConfig) -> Result<FastIcaModel> {
    if config.max_iters == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "max_iters",
            reason: "max_iters must be >= 1",
        });
    }
    if !config.tol.is_finite() || config.tol <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "tol",
            reason: "tol must be finite and > 0.0",
        });
    }

    let pca = compute_pca(recording, config.n_components)?;
    let whitened = pca.whiten(recording)?;
    let k = whitened.num_channels();
    let n = whitened.num_samples();
    let inv_n = 1.0 / n as f64;

    let z_rows: Vec<&[f64]> = whitened.channels().iter().map(Signal::samples).collect();
    let mut rng = DeterministicRng::new(config.seed);
    let mut w_rows: Vec<Vec<f64>> = Vec::with_capacity(k);

    for p in 0..k {
        let mut w: Vec<f64> = (0..k).map(|_| rng.next_gaussian()).collect();
        // Initial orthogonalization against previous components
        for prev in &w_rows {
            let proj = dot(&w, prev);
            for (wi, &pi) in w.iter_mut().zip(prev.iter()) {
                *wi -= proj * pi;
            }
        }
        normalize_unit(&mut w);

        for _ in 0..config.max_iters {
            let mut w_new = vec![0.0; k];
            let mut mean_g_prime = 0.0;

            for t in 0..n {
                let mut u = 0.0;
                for i in 0..k {
                    u += w[i] * z_rows[i][t];
                }
                let g = u.tanh();
                let g_prime = 1.0 - g * g;
                mean_g_prime += g_prime;
                for i in 0..k {
                    w_new[i] += z_rows[i][t] * g;
                }
            }

            mean_g_prime *= inv_n;
            for i in 0..k {
                w_new[i] = w_new[i] * inv_n - mean_g_prime * w[i];
            }

            // Deflationary Gram-Schmidt orthogonalization
            for prev in w_rows.iter().take(p) {
                let proj = dot(&w_new, prev);
                for (wi, &pi) in w_new.iter_mut().zip(prev.iter()) {
                    *wi -= proj * pi;
                }
            }
            normalize_unit(&mut w_new);

            let cos_sim = dot(&w_new, &w).abs();
            w = w_new;
            if (1.0 - cos_sim).abs() < config.tol {
                break;
            }
        }

        w_rows.push(w);
    }

    let w_ica = Matrix::from_rows(&w_rows)?;
    let z_mat = Matrix::from_rows(
        &whitened
            .channels()
            .iter()
            .map(|ch| ch.samples().to_vec())
            .collect::<Vec<_>>(),
    )?;

    let s_mat = w_ica.matmul(&z_mat)?;
    let s_slice = s_mat.as_slice();
    let mut source_channels = Vec::with_capacity(k);
    for r in 0..k {
        let row = s_slice[r * n..(r + 1) * n].to_vec();
        source_channels.push(
            Signal::new(row, recording.sample_rate())?.with_label(format!("IC{}", r + 1)),
        );
    }

    let unmixing_matrix = w_ica.matmul(&pca.whitening_matrix)?;
    let mixing_matrix = pca.dewhitening_matrix.matmul(&w_ica.transpose())?;

    Ok(FastIcaModel {
        means: pca.means,
        unmixing_matrix,
        mixing_matrix,
        sources: MultiChannelSignal::new(source_channels)?,
    })
}

impl FastIcaModel {
    /// Reconstructs channel-space signals after zeroing out artifact component indices
    /// (e.g., ocular blink or muscle artifact ICs).
    pub fn reconstruct_excluding(&self, exclude_indices: &[usize]) -> Result<MultiChannelSignal> {
        let k = self.sources.num_channels();
        let n = self.sources.num_samples();
        let c = self.means.len();

        let mut s_clean = Vec::with_capacity(k * n);
        for (idx, ch) in self.sources.channels().iter().enumerate() {
            if exclude_indices.contains(&idx) {
                s_clean.extend(std::iter::repeat_n(0.0, n));
            } else {
                s_clean.extend_from_slice(ch.samples());
            }
        }

        let s_mat = Matrix::from_flat(k, n, s_clean)?;
        let rec_centered = self.mixing_matrix.matmul(&s_mat)?;
        let slice = rec_centered.as_slice();

        let mut channels = Vec::with_capacity(c);
        for r in 0..c {
            let m = self.means[r];
            let row: Vec<f64> = slice[r * n..(r + 1) * n].iter().map(|&v| v + m).collect();
            channels.push(
                Signal::new(row, self.sources.sample_rate())?.with_label(format!("CH{}", r + 1)),
            );
        }

        MultiChannelSignal::new(channels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn abs_pearson(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len() as f64;
        let mx = x.iter().sum::<f64>() / n;
        let my = y.iter().sum::<f64>() / n;
        let mut num = 0.0;
        let mut dx = 0.0;
        let mut dy = 0.0;
        for (&a, &b) in x.iter().zip(y.iter()) {
            let xa = a - mx;
            let yb = b - my;
            num += xa * yb;
            dx += xa * xa;
            dy += yb * yb;
        }
        (num / (dx * dy).sqrt()).abs()
    }

    #[test]
    fn fast_ica_separates_mixed_sinusoid_and_sawtooth_sources() {
        let fs = 200.0;
        let n = 1000;
        // Independent non-Gaussian sources: 7 Hz sine + 3.1 Hz sawtooth (proxy for periodic blink/artifact)
        let s1: Vec<f64> = (0..n)
            .map(|i| (TAU * 7.0 * i as f64 / fs).sin())
            .collect();
        let s2: Vec<f64> = (0..n)
            .map(|i| {
                let phase = (3.1 * i as f64 / fs) % 1.0;
                2.0 * phase - 1.0
            })
            .collect();

        // Instantaneous linear mixing
        let x1: Vec<f64> = (0..n).map(|i| 0.8 * s1[i] + 0.6 * s2[i]).collect();
        let x2: Vec<f64> = (0..n).map(|i| -0.5 * s1[i] + 0.9 * s2[i]).collect();

        let mixed = MultiChannelSignal::from_rows(
            vec!["Fp1".into(), "Fp2".into()],
            vec![x1, x2],
            fs,
        )
        .unwrap();

        let ica = fast_ica(&mixed, FastIcaConfig::default()).unwrap();
        let ic0 = ica.sources.channel(0).unwrap().samples();
        let ic1 = ica.sources.channel(1).unwrap().samples();

        // One IC matches s1 and the other matches s2 (up to permutation and sign)
        let best_s1 = abs_pearson(ic0, &s1).max(abs_pearson(ic1, &s1));
        let best_s2 = abs_pearson(ic0, &s2).max(abs_pearson(ic1, &s2));
        assert!(best_s1 > 0.97, "expected s1 recovery > 0.97, got {best_s1}");
        assert!(best_s2 > 0.97, "expected s2 recovery > 0.97, got {best_s2}");

        // Removing the artifact (s2) IC leaves s1 cleanly on both channels
        let artifact_idx = if abs_pearson(ic0, &s2) > abs_pearson(ic1, &s2) {
            0
        } else {
            1
        };
        let cleaned = ica.reconstruct_excluding(&[artifact_idx]).unwrap();
        assert!(abs_pearson(cleaned.channel(0).unwrap().samples(), &s1) > 0.97);
    }
}
