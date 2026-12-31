//! Multi-channel Principal Component Analysis (PCA), whitening, and reconstruction.

use crate::error::{BiosignalError, Result};
use crate::linalg::{jacobi_eigen_symmetric, Matrix};
use crate::multichannel::MultiChannelSignal;
use crate::signal::Signal;

/// Fitted Principal Component Analysis model for synchronized multi-channel signals.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaModel {
    /// Per-channel arithmetic means removed prior to projection.
    pub means: Vec<f64>,
    /// Retained eigenvalues (component variances) sorted descending.
    pub eigenvalues: Vec<f64>,
    /// Fraction of total variance explained by each retained component.
    pub explained_variance_ratio: Vec<f64>,
    /// Projection matrix `W` of shape `(n_components, n_channels)` whose rows are unit eigenvectors.
    pub components: Matrix,
    /// Whitening matrix `diag(1 / sqrt(lambda)) * W` of shape `(n_components, n_channels)`.
    pub whitening_matrix: Matrix,
    /// Dewhitening matrix `W^T * diag(sqrt(lambda))` of shape `(n_channels, n_components)`.
    pub dewhitening_matrix: Matrix,
}

fn recording_to_centered_matrix(recording: &MultiChannelSignal, means: &[f64]) -> Result<Matrix> {
    let c = recording.num_channels();
    let n = recording.num_samples();
    if means.len() != c {
        return Err(BiosignalError::LengthMismatch {
            expected: means.len(),
            actual: c,
        });
    }
    let mut data = Vec::with_capacity(c * n);
    for (ch, &m) in recording.channels().iter().zip(means.iter()) {
        for &x in ch.samples() {
            data.push(x - m);
        }
    }
    Matrix::from_flat(c, n, data)
}

fn matrix_to_recording(
    mat: &Matrix,
    sample_rate: f64,
    label_prefix: &str,
) -> Result<MultiChannelSignal> {
    let c = mat.rows();
    let n = mat.cols();
    let slice = mat.as_slice();
    let mut channels = Vec::with_capacity(c);
    for r in 0..c {
        let row = slice[r * n..(r + 1) * n].to_vec();
        channels.push(Signal::new(row, sample_rate)?.with_label(format!("{label_prefix}{}", r + 1)));
    }
    MultiChannelSignal::new(channels)
}

/// Fits a multi-channel PCA model via symmetric Jacobi eigendecomposition of the channel covariance matrix.
pub fn compute_pca(
    recording: &MultiChannelSignal,
    n_components: Option<usize>,
) -> Result<PcaModel> {
    let c = recording.num_channels();
    let n = recording.num_samples();
    if n < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }

    let k = n_components.unwrap_or(c);
    if k == 0 || k > c {
        return Err(BiosignalError::InvalidParameter {
            name: "n_components",
            reason: "n_components must be within 1..=num_channels",
        });
    }

    let means: Vec<f64> = recording
        .channels()
        .iter()
        .map(|ch| ch.samples().iter().sum::<f64>() / n as f64)
        .collect();

    let centered = recording_to_centered_matrix(recording, &means)?;
    let cov = centered.covariance_rows()?;
    let eig = jacobi_eigen_symmetric(&cov, (c * c * 50).max(200), 1e-12)?;

    let total_var: f64 = eig.eigenvalues.iter().map(|&v| v.max(0.0)).sum();
    let eigenvalues: Vec<f64> = eig.eigenvalues[..k].iter().map(|&v| v.max(0.0)).collect();
    let explained_variance_ratio: Vec<f64> = eigenvalues
        .iter()
        .map(|&v| if total_var > 1e-15 { v / total_var } else { 0.0 })
        .collect();

    let mut components = Matrix::zeros(k, c)?;
    let mut whitening_matrix = Matrix::zeros(k, c)?;
    let mut dewhitening_matrix = Matrix::zeros(c, k)?;

    for (j, &lam) in eigenvalues.iter().enumerate().take(k) {
        let inv_sqrt = if lam > 1e-12 { 1.0 / lam.sqrt() } else { 0.0 };
        let sqrt_lam = lam.sqrt();
        for r in 0..c {
            let v_rj = eig.eigenvectors.get(r, j);
            components.set(j, r, v_rj);
            whitening_matrix.set(j, r, v_rj * inv_sqrt);
            dewhitening_matrix.set(r, j, v_rj * sqrt_lam);
        }
    }

    Ok(PcaModel {
        means,
        eigenvalues,
        explained_variance_ratio,
        components,
        whitening_matrix,
        dewhitening_matrix,
    })
}

impl PcaModel {
    /// Projects a synchronized multi-channel recording onto the retained principal components.
    pub fn transform(&self, recording: &MultiChannelSignal) -> Result<MultiChannelSignal> {
        let centered = recording_to_centered_matrix(recording, &self.means)?;
        let projected = self.components.matmul(&centered)?;
        matrix_to_recording(&projected, recording.sample_rate(), "PC")
    }

    /// Transforms a synchronized multi-channel recording into unit-variance uncorrelated whitened components.
    pub fn whiten(&self, recording: &MultiChannelSignal) -> Result<MultiChannelSignal> {
        let centered = recording_to_centered_matrix(recording, &self.means)?;
        let whitened = self.whitening_matrix.matmul(&centered)?;
        matrix_to_recording(&whitened, recording.sample_rate(), "W")
    }

    /// Reconstructs channel-space signals from principal component projections (`W^T * Z + mean`).
    pub fn inverse_transform(&self, projected: &MultiChannelSignal) -> Result<MultiChannelSignal> {
        let k = self.components.rows();
        if projected.num_channels() != k {
            return Err(BiosignalError::LengthMismatch {
                expected: k,
                actual: projected.num_channels(),
            });
        }
        let n = projected.num_samples();
        let mut z_data = Vec::with_capacity(k * n);
        for ch in projected.channels() {
            z_data.extend_from_slice(ch.samples());
        }
        let z = Matrix::from_flat(k, n, z_data)?;
        let rec_centered = self.components.transpose().matmul(&z)?;

        let c = self.means.len();
        let slice = rec_centered.as_slice();
        let mut channels = Vec::with_capacity(c);
        for r in 0..c {
            let m = self.means[r];
            let row: Vec<f64> = slice[r * n..(r + 1) * n].iter().map(|&v| v + m).collect();
            channels.push(
                Signal::new(row, projected.sample_rate())?.with_label(format!("CH{}", r + 1)),
            );
        }
        MultiChannelSignal::new(channels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn pca_whitening_decorrelates_mixed_channels_and_reconstructs_exact() {
        let fs = 200.0;
        let n = 400;
        let s1: Vec<f64> = (0..n).map(|i| (TAU * 5.0 * i as f64 / fs).sin()).collect();
        let s2: Vec<f64> = (0..n).map(|i| (TAU * 13.0 * i as f64 / fs).cos()).collect();

        // Linearly mixed 3-channel observation (rank 2)
        let ch1: Vec<f64> = (0..n).map(|i| 1.2 * s1[i] + 0.5 * s2[i] + 0.2).collect();
        let ch2: Vec<f64> = (0..n).map(|i| -0.8 * s1[i] + 1.1 * s2[i] - 0.1).collect();
        let ch3: Vec<f64> = (0..n).map(|i| 0.4 * s1[i] + 0.7 * s2[i]).collect();

        let rec = MultiChannelSignal::from_rows(
            vec!["C1".into(), "C2".into(), "C3".into()],
            vec![ch1, ch2, ch3],
            fs,
        )
        .unwrap();

        let pca = compute_pca(&rec, Some(2)).unwrap();
        let explained: f64 = pca.explained_variance_ratio.iter().sum();
        assert!(explained > 0.9999, "rank-2 data should be fully explained by 2 PCs");

        // Whitened covariance must be ~I_2
        let white = pca.whiten(&rec).unwrap();
        let w_mat = Matrix::from_rows(&[
            white.channel(0).unwrap().samples().to_vec(),
            white.channel(1).unwrap().samples().to_vec(),
        ])
        .unwrap();
        let w_cov = w_mat.covariance_rows().unwrap();
        assert!((w_cov.get(0, 0) - 1.0).abs() < 1e-6);
        assert!((w_cov.get(1, 1) - 1.0).abs() < 1e-6);
        assert!(w_cov.get(0, 1).abs() < 1e-6);

        // Inverse transform recovers original rank-2 recording exactly
        let proj = pca.transform(&rec).unwrap();
        let reconstructed = pca.inverse_transform(&proj).unwrap();
        for ch_idx in 0..3 {
            let orig = rec.channel(ch_idx).unwrap().samples();
            let recon = reconstructed.channel(ch_idx).unwrap().samples();
            for (&a, &b) in orig.iter().zip(recon.iter()) {
                assert!((a - b).abs() < 1e-9);
            }
        }
    }
}
