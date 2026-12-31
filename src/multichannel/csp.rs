//! Common Spatial Patterns (CSP) for two-class Brain-Computer Interface (BCI)
//! multi-channel EEG spatial filtering and log-variance feature extraction.

use crate::error::{BiosignalError, Result};
use crate::linalg::{jacobi_eigen_symmetric, Matrix};

/// Fitted two-class Common Spatial Patterns (CSP) spatial filter bank.
#[derive(Debug, Clone, PartialEq)]
pub struct CspModel {
    /// Selected spatial filters (`K x C`, where each row projects `C` EEG channels).
    pub filters: Matrix,
    /// Generalized eigenvalues corresponding to the selected filters (in `(0, 1)`).
    pub eigenvalues: Vec<f64>,
    /// Number of input EEG channels `C`.
    pub num_channels: usize,
}

impl CspModel {
    /// Projects a `C x N` multi-channel trial through the selected CSP spatial filters (`K x N`).
    pub fn transform(&self, trial: &Matrix) -> Result<Matrix> {
        if trial.rows() != self.num_channels {
            return Err(BiosignalError::LengthMismatch {
                expected: self.num_channels,
                actual: trial.rows(),
            });
        }
        self.filters.matmul(trial)
    }

    /// Extracts standard BCI log-normalized variance features `ln(var_k / sum_j var_j)`
    /// for a `C x N` multi-channel trial.
    pub fn log_variance_features(&self, trial: &Matrix) -> Result<Vec<f64>> {
        let projected = self.transform(trial)?;
        let k = projected.rows();
        let n = projected.cols();
        if n < 2 {
            return Err(BiosignalError::InsufficientSamples {
                required: 2,
                actual: n,
            });
        }

        let mut vars = Vec::with_capacity(k);
        let mut total_var = 0.0;
        let slice = projected.as_slice();
        for r in 0..k {
            let row = &slice[r * n..(r + 1) * n];
            let mean = row.iter().sum::<f64>() / n as f64;
            let var = row.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
            let clamped = var.max(1e-18);
            vars.push(clamped);
            total_var += clamped;
        }

        Ok(vars.into_iter().map(|v| (v / total_var).ln()).collect())
    }
}

fn average_normalized_covariance(trials: &[Matrix], expected_channels: usize) -> Result<Matrix> {
    if trials.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let mut avg = Matrix::zeros(expected_channels, expected_channels)?;
    for trial in trials {
        if trial.rows() != expected_channels {
            return Err(BiosignalError::LengthMismatch {
                expected: expected_channels,
                actual: trial.rows(),
            });
        }
        let cov = trial.covariance_rows()?;
        let mut trace = 0.0;
        for i in 0..expected_channels {
            trace += cov.get(i, i);
        }
        if trace <= 1e-18 {
            return Err(BiosignalError::InvalidParameter {
                name: "trials",
                reason: "trial covariance trace must be strictly positive",
            });
        }
        let inv_trace = 1.0 / trace;
        for r in 0..expected_channels {
            for c in 0..expected_channels {
                let acc = avg.get(r, c) + cov.get(r, c) * inv_trace;
                avg.set(r, c, acc);
            }
        }
    }

    let inv_n = 1.0 / trials.len() as f64;
    for r in 0..expected_channels {
        for c in 0..expected_channels {
            avg.set(r, c, avg.get(r, c) * inv_n);
        }
    }
    Ok(avg)
}

/// Fits a two-class Common Spatial Patterns (CSP) model (Ramoser et al., 2000).
///
/// Selects `num_pairs` filters maximizing class A variance relative to class B (largest eigenvalues)
/// and `num_pairs` filters maximizing class B variance relative to class A (smallest eigenvalues),
/// yielding `2 * num_pairs` rows in [`CspModel::filters`].
pub fn fit_csp(
    class_a_trials: &[Matrix],
    class_b_trials: &[Matrix],
    num_pairs: usize,
) -> Result<CspModel> {
    if class_a_trials.is_empty() || class_b_trials.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let c = class_a_trials[0].rows();
    if c < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "channels",
            reason: "CSP requires at least 2 channels",
        });
    }
    if num_pairs == 0 || 2 * num_pairs > c {
        return Err(BiosignalError::InvalidParameter {
            name: "num_pairs",
            reason: "must satisfy 1 <= num_pairs and 2 * num_pairs <= num_channels",
        });
    }

    let cov_a = average_normalized_covariance(class_a_trials, c)?;
    let cov_b = average_normalized_covariance(class_b_trials, c)?;

    // Composite covariance C_c = C_a + C_b (+ tiny Tikhonov regularization).
    let mut cov_c = Matrix::zeros(c, c)?;
    for r in 0..c {
        for col in 0..c {
            let mut val = cov_a.get(r, col) + cov_b.get(r, col);
            if r == col {
                val += 1e-10;
            }
            cov_c.set(r, col, val);
        }
    }

    // Whitening transform P = Lambda^{-1/2} * U^T
    let eig_c = jacobi_eigen_symmetric(&cov_c, 500, 1e-12)?;
    let mut inv_sqrt = Matrix::zeros(c, c)?;
    for (i, &ev) in eig_c.eigenvalues.iter().enumerate().take(c) {
        let lam = ev.max(1e-12);
        inv_sqrt.set(i, i, 1.0 / lam.sqrt());
    }
    let p = inv_sqrt.matmul(&eig_c.eigenvectors.transpose())?;

    // Whitened class A covariance: S_a = P * C_a * P^T
    let s_a = p.matmul(&cov_a)?.matmul(&p.transpose())?;
    let eig_a = jacobi_eigen_symmetric(&s_a, 500, 1e-12)?;

    // Full spatial filter matrix W = B^T * P (rows ordered by descending class-A eigenvalue).
    let w_full = eig_a.eigenvectors.transpose().matmul(&p)?;

    // Select top `num_pairs` and bottom `num_pairs` rows.
    let mut selected_indices = Vec::with_capacity(2 * num_pairs);
    for i in 0..num_pairs {
        selected_indices.push(i);
    }
    for i in (c - num_pairs)..c {
        selected_indices.push(i);
    }

    let mut filters = Matrix::zeros(2 * num_pairs, c)?;
    let mut eigenvalues = Vec::with_capacity(2 * num_pairs);
    for (out_r, &src_r) in selected_indices.iter().enumerate() {
        eigenvalues.push(eig_a.eigenvalues[src_r]);
        for col in 0..c {
            filters.set(out_r, col, w_full.get(src_r, col));
        }
    }

    Ok(CspModel {
        filters,
        eigenvalues,
        num_channels: c,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn make_trial(fs: f64, n: usize, amp_left: f64, amp_right: f64, phase: f64) -> Matrix {
        // 4 channels: C3/C4-like spatial mixing of left & right motor rhythms + background
        let mut rows = vec![vec![0.0; n]; 4];
        for t_idx in 0..n {
            let t = t_idx as f64 / fs;
            let s_left = amp_left * (2.0 * PI * 10.0 * t + phase).sin();
            let s_right = amp_right * (2.0 * PI * 12.0 * t + 0.7 * phase).sin();
            let bg1 = 0.2 * (2.0 * PI * 6.0 * t + 0.3).sin();
            let bg2 = 0.2 * (2.0 * PI * 17.0 * t + 1.1).cos();

            rows[0][t_idx] = 0.9 * s_left + 0.1 * s_right + bg1;
            rows[1][t_idx] = 0.7 * s_left + 0.3 * s_right + bg2;
            rows[2][t_idx] = 0.2 * s_left + 0.8 * s_right + bg1;
            rows[3][t_idx] = 0.1 * s_left + 0.95 * s_right - bg2;
        }
        Matrix::from_rows(&rows).unwrap()
    }

    #[test]
    fn csp_separates_two_motor_imagery_classes_with_opposite_log_variance_profiles() {
        let fs = 200.0;
        let n = 400;
        let class_a: Vec<Matrix> = (0..4)
            .map(|k| make_trial(fs, n, 4.0, 0.5, k as f64 * 0.4))
            .collect();
        let class_b: Vec<Matrix> = (0..4)
            .map(|k| make_trial(fs, n, 0.5, 4.0, k as f64 * 0.4 + 0.2))
            .collect();

        let model = fit_csp(&class_a, &class_b, 1).unwrap();
        assert_eq!(model.filters.rows(), 2);
        assert_eq!(model.filters.cols(), 4);
        // Top eigenvalue close to 1 (class A dominant), bottom close to 0 (class B dominant)
        assert!(model.eigenvalues[0] > 0.85);
        assert!(model.eigenvalues[1] < 0.15);

        let feat_a = model.log_variance_features(&class_a[0]).unwrap();
        let feat_b = model.log_variance_features(&class_b[0]).unwrap();
        // Class A has higher variance on filter 0 than filter 1; Class B has the opposite.
        assert!(feat_a[0] > feat_a[1] + 1.5, "feat_a={feat_a:?}");
        assert!(feat_b[1] > feat_b[0] + 1.5, "feat_b={feat_b:?}");
    }

    #[test]
    fn rejects_invalid_num_pairs() {
        let t = make_trial(100.0, 100, 1.0, 1.0, 0.0);
        assert!(fit_csp(std::slice::from_ref(&t), std::slice::from_ref(&t), 0).is_err());
        assert!(fit_csp(std::slice::from_ref(&t), std::slice::from_ref(&t), 3).is_err());
    }
}
