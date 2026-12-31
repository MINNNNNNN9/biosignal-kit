//! Artifact Subspace Reconstruction (ASR) for multi-channel EEG high-amplitude artifact removal
//! (Mullen et al. 2015).
//!
//! Calibrates a clean EEG subspace mixing matrix `M` (`C = M M^T`) and per-component RMS
//! thresholds from a clean reference segment, then slides across incoming multi-channel EEG
//! windows to reject principal components exceeding `cutoff_sd` standard deviations and
//! reconstruct the missing subspace via the clean mixing geometry.

use crate::error::{BiosignalError, Result};
use crate::linalg::{jacobi_eigen_symmetric, Matrix};
use crate::signal::validate_finite;

/// Configuration for Artifact Subspace Reconstruction (ASR).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AsrConfig {
    /// Rejection threshold in standard deviations above calibration component RMS (commonly `5.0`–`20.0`).
    pub cutoff_sd: f64,
    /// Sliding window length in samples for calibration and cleaning.
    pub window_len: usize,
    /// Step size in samples between consecutive sliding windows (`1..=window_len`).
    pub step_len: usize,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self {
            cutoff_sd: 5.0,
            window_len: 128,
            step_len: 64,
        }
    }
}

/// Calibrated Artifact Subspace Reconstruction (ASR) spatial model.
#[derive(Debug, Clone, PartialEq)]
pub struct AsrModel {
    num_channels: usize,
    /// Symmetric square-root mixing matrix `M = V * diag(sqrt(lambda)) * V^T`.
    mixing: Matrix,
    /// Calibration eigenvector basis `V` (columns are clean spatial components).
    basis: Matrix,
    /// Per-component threshold `t_i = mean_rms_i + cutoff_sd * sd_rms_i`.
    thresholds: Vec<f64>,
    config: AsrConfig,
}

fn validate_channels(channels: &[Vec<f64>]) -> Result<(usize, usize)> {
    if channels.len() < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "channels",
            reason: "ASR requires at least 2 channels",
        });
    }
    let n = channels[0].len();
    if n == 0 {
        return Err(BiosignalError::EmptySignal);
    }
    for ch in channels {
        if ch.len() != n {
            return Err(BiosignalError::LengthMismatch {
                expected: n,
                actual: ch.len(),
            });
        }
        validate_finite(ch)?;
    }
    Ok((channels.len(), n))
}

fn window_covariance(channels: &[Vec<f64>], start: usize, len: usize) -> Result<Matrix> {
    let c = channels.len();
    let mut means = vec![0.0; c];
    for (i, ch) in channels.iter().enumerate() {
        means[i] = ch[start..start + len].iter().copied().sum::<f64>() / len as f64;
    }
    let denom = (len.saturating_sub(1)).max(1) as f64;
    let mut cov = Matrix::zeros(c, c)?;
    for i in 0..c {
        for j in i..c {
            let mut acc = 0.0;
            for t in start..(start + len) {
                acc += (channels[i][t] - means[i]) * (channels[j][t] - means[j]);
            }
            let val = acc / denom;
            cov.set(i, j, val);
            cov.set(j, i, val);
        }
    }
    Ok(cov)
}

/// Computes the Moore-Penrose pseudoinverse of a small `C x C` matrix via `A^+ = (A^T A + eps I)^-1 A^T`
/// using symmetric eigendecomposition on `A^T A`.
fn pseudo_inverse(a: &Matrix, tol: f64) -> Result<Matrix> {
    let at = a.transpose();
    let ata = at.matmul(a)?;
    let eig = jacobi_eigen_symmetric(&ata, 200, 1e-12)?;
    let n = a.cols();
    let mut d_inv = Matrix::zeros(n, n)?;
    let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let cut = (max_ev * tol).max(1e-12);
    for (i, &ev) in eig.eigenvalues.iter().enumerate() {
        if ev > cut {
            d_inv.set(i, i, 1.0 / ev);
        }
    }
    let inv_ata = eig
        .eigenvectors
        .matmul(&d_inv)?
        .matmul(&eig.eigenvectors.transpose())?;
    inv_ata.matmul(&at)
}

impl AsrModel {
    /// Calibrates an ASR spatial model from a clean multi-channel EEG reference segment.
    pub fn fit(clean_channels: &[Vec<f64>], config: AsrConfig) -> Result<Self> {
        let (c, n) = validate_channels(clean_channels)?;
        if !config.cutoff_sd.is_finite() || config.cutoff_sd <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "cutoff_sd",
                reason: "must be finite and > 0.0",
            });
        }
        if config.window_len < 4 || config.window_len > n {
            return Err(BiosignalError::InvalidParameter {
                name: "window_len",
                reason: "must be >= 4 and <= calibration signal length",
            });
        }
        if config.step_len == 0 || config.step_len > config.window_len {
            return Err(BiosignalError::InvalidParameter {
                name: "step_len",
                reason: "must be in 1..=window_len",
            });
        }

        let cov = window_covariance(clean_channels, 0, n)?;
        let eig = jacobi_eigen_symmetric(&cov, 300, 1e-12)?;

        // Symmetric square-root mixing matrix M = V * diag(sqrt(max(lambda, 1e-12))) * V^T
        let mut sqrt_d = Matrix::zeros(c, c)?;
        for (i, &ev) in eig.eigenvalues.iter().enumerate() {
            sqrt_d.set(i, i, ev.max(1e-12).sqrt());
        }
        let mixing = eig
            .eigenvectors
            .matmul(&sqrt_d)?
            .matmul(&eig.eigenvectors.transpose())?;
        let vt = eig.eigenvectors.transpose();

        // Compute per-component sliding-window RMS distribution on calibration data
        let mut win_rms: Vec<Vec<f64>> = vec![Vec::new(); c];
        let mut start = 0usize;
        while start + config.window_len <= n {
            let mut sum_sq = vec![0.0; c];
            for t in start..(start + config.window_len) {
                let sample: Vec<f64> = clean_channels.iter().map(|ch| ch[t]).collect();
                let proj = vt.mul_vec(&sample)?;
                for (k, &p) in proj.iter().enumerate() {
                    sum_sq[k] += p * p;
                }
            }
            for k in 0..c {
                win_rms[k].push((sum_sq[k] / config.window_len as f64).sqrt());
            }
            start += config.step_len;
        }

        let mut thresholds = Vec::with_capacity(c);
        for rms_vals in &win_rms {
            let m = rms_vals.len() as f64;
            let mean = rms_vals.iter().copied().sum::<f64>() / m;
            let var = if rms_vals.len() >= 2 {
                rms_vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (m - 1.0)
            } else {
                0.0
            };
            let sd = var.sqrt().max(mean * 0.15);
            thresholds.push(mean + config.cutoff_sd * sd);
        }

        Ok(Self {
            num_channels: c,
            mixing,
            basis: eig.eigenvectors,
            thresholds,
            config,
        })
    }

    /// Returns the per-component RMS rejection thresholds learned during calibration.
    pub fn thresholds(&self) -> &[f64] {
        &self.thresholds
    }

    /// Cleans a multi-channel EEG recording using overlap-add ASR subspace reconstruction.
    pub fn clean(&self, channels: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        let (c, n) = validate_channels(channels)?;
        if c != self.num_channels {
            return Err(BiosignalError::LengthMismatch {
                expected: self.num_channels,
                actual: c,
            });
        }
        if n < self.config.window_len {
            return Err(BiosignalError::InsufficientSamples {
                required: self.config.window_len,
                actual: n,
            });
        }

        let mut out = vec![vec![0.0; n]; c];
        let mut weights = vec![0.0; n];
        let win_len = self.config.window_len;
        let step = self.config.step_len;

        // Build list of window start indices covering [0, n)
        let mut starts = Vec::new();
        let mut s = 0usize;
        while s + win_len <= n {
            starts.push(s);
            s += step;
        }
        if *starts.last().unwrap() + win_len < n {
            starts.push(n - win_len);
        }

        // Raised-cosine taper for smooth overlap-add blending
        let taper: Vec<f64> = (0..win_len)
            .map(|i| {
                let x = std::f64::consts::PI * (i as f64 + 0.5) / win_len as f64;
                x.sin().powi(2).max(1e-6)
            })
            .collect();

        for &start in &starts {
            let cov_w = window_covariance(channels, start, win_len)?;
            let eig_w = jacobi_eigen_symmetric(&cov_w, 250, 1e-12)?;
            let v_w = &eig_w.eigenvectors;
            let v_wt = v_w.transpose();

            // Project calibration thresholds into current window's eigenvector directions
            // Direction k in calibration basis: b_k = V_cal^T * v_w[:, k]
            let align = self.basis.transpose().matmul(v_w)?;
            let mut keep = vec![true; c];
            let mut any_rejected = false;

            for (k, &ev) in eig_w.eigenvalues.iter().enumerate() {
                let mut thresh_sq = 0.0;
                for (j, &t_j) in self.thresholds.iter().enumerate() {
                    let a = align.get(j, k);
                    thresh_sq += (a * t_j) * (a * t_j);
                }
                if ev > thresh_sq {
                    keep[k] = false;
                    any_rejected = true;
                }
            }

            // Compute reconstruction matrix R: identity if clean, else M * (K * V_w^T * M)^+ * K * V_w^T
            let recon = if !any_rejected {
                Matrix::identity(c)?
            } else {
                let mut k_mat = Matrix::zeros(c, c)?;
                for (idx, &is_kept) in keep.iter().enumerate() {
                    if is_kept {
                        k_mat.set(idx, idx, 1.0);
                    }
                }
                let kv_t = k_mat.matmul(&v_wt)?;
                let kv_tm = kv_t.matmul(&self.mixing)?;
                let pinv = pseudo_inverse(&kv_tm, 1e-6)?;
                self.mixing.matmul(&pinv)?.matmul(&kv_t)?
            };

            for (offset, &w) in taper.iter().enumerate().take(win_len) {
                let t = start + offset;
                let sample: Vec<f64> = channels.iter().map(|ch| ch[t]).collect();
                let cleaned = recon.mul_vec(&sample)?;
                for ch_idx in 0..c {
                    out[ch_idx][t] += w * cleaned[ch_idx];
                }
                weights[t] += w;
            }
        }

        for ch_out in &mut out {
            for (val, &w) in ch_out.iter_mut().zip(weights.iter()) {
                if w > 0.0 {
                    *val /= w;
                }
            }
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::rms;
    use std::f64::consts::TAU;

    #[test]
    fn asr_preserves_clean_eeg_and_suppresses_high_amplitude_artifact_burst() {
        let fs = 128.0;
        let n = 512;
        let mut clean = vec![vec![0.0; n]; 4];
        for t in 0..n {
            let sec = t as f64 / fs;
            let s1 = (TAU * 10.0 * sec).sin();
            let s2 = 0.7 * (TAU * 6.0 * sec + 0.5).cos();
            clean[0][t] = 0.9 * s1 + 0.4 * s2;
            clean[1][t] = 0.8 * s1 - 0.5 * s2;
            clean[2][t] = -0.6 * s1 + 0.8 * s2;
            clean[3][t] = 0.5 * s1 + 0.7 * s2;
        }

        let cfg = AsrConfig {
            cutoff_sd: 4.0,
            window_len: 64,
            step_len: 32,
        };
        let model = AsrModel::fit(&clean, cfg).unwrap();

        // Inject large localized transient artifact burst on channel 0 during samples 200..260
        let mut corrupted = clean.clone();
        for (t, sample) in corrupted[0].iter_mut().enumerate().take(260).skip(200) {
            let sec = t as f64 / fs;
            *sample += 18.0 * (TAU * 2.0 * sec).sin();
        }

        let cleaned = model.clean(&corrupted).unwrap();
        let burst_before = rms(&corrupted[0][200..260]).unwrap();
        let burst_after = rms(&cleaned[0][200..260]).unwrap();
        assert!(
            burst_after < burst_before * 0.25,
            "expected ASR to suppress burst ({burst_after} vs {burst_before})"
        );

        // Clean region (samples 0..128) should remain virtually unchanged
        let diff_clean: Vec<f64> = cleaned[0][0..128]
            .iter()
            .zip(clean[0][0..128].iter())
            .map(|(&a, &b)| a - b)
            .collect();
        assert!(rms(&diff_clean).unwrap() < 1e-6);
    }
}
