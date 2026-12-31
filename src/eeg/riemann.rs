//! Riemannian geometry primitives for Symmetric Positive-Definite (SPD) EEG covariance matrices
//! in Brain-Computer Interfaces (Barachant et al. 2012): matrix log/exp, Log-Euclidean distance
//! and mean, and tangent-space feature projection.

use crate::error::{BiosignalError, Result};
use crate::linalg::{jacobi_eigen_symmetric, Matrix};

fn ensure_spd_eigen(a: &Matrix) -> Result<crate::linalg::SymmetricEigen> {
    if a.rows() != a.cols() {
        return Err(BiosignalError::InvalidParameter {
            name: "matrix",
            reason: "SPD operations require a square symmetric matrix",
        });
    }
    let eig = jacobi_eigen_symmetric(a, 300, 1e-12)?;
    if eig.eigenvalues.iter().any(|&ev| ev <= 1e-12) {
        return Err(BiosignalError::InvalidParameter {
            name: "matrix",
            reason: "matrix is not strictly symmetric positive-definite",
        });
    }
    Ok(eig)
}

/// Computes the matrix logarithm `log(A) = V * diag(ln(lambda)) * V^T` of an SPD matrix `A`.
pub fn spd_log(a: &Matrix) -> Result<Matrix> {
    let eig = ensure_spd_eigen(a)?;
    let n = a.rows();
    let mut d = Matrix::zeros(n, n)?;
    for (i, &ev) in eig.eigenvalues.iter().enumerate() {
        d.set(i, i, ev.ln());
    }
    eig.eigenvectors
        .matmul(&d)?
        .matmul(&eig.eigenvectors.transpose())
}

/// Computes the matrix exponential `exp(S) = V * diag(exp(lambda)) * V^T` of a symmetric matrix `S`.
pub fn spd_exp(s: &Matrix) -> Result<Matrix> {
    if s.rows() != s.cols() {
        return Err(BiosignalError::InvalidParameter {
            name: "matrix",
            reason: "matrix exponential requires a square symmetric matrix",
        });
    }
    let eig = jacobi_eigen_symmetric(s, 300, 1e-12)?;
    let n = s.rows();
    let mut d = Matrix::zeros(n, n)?;
    for (i, &ev) in eig.eigenvalues.iter().enumerate() {
        d.set(i, i, ev.exp());
    }
    eig.eigenvectors
        .matmul(&d)?
        .matmul(&eig.eigenvectors.transpose())
}

/// Computes the symmetric inverse square root `A^{-1/2}` of an SPD matrix `A`.
pub fn spd_inv_sqrt(a: &Matrix) -> Result<Matrix> {
    let eig = ensure_spd_eigen(a)?;
    let n = a.rows();
    let mut d = Matrix::zeros(n, n)?;
    for (i, &ev) in eig.eigenvalues.iter().enumerate() {
        d.set(i, i, 1.0 / ev.sqrt());
    }
    eig.eigenvectors
        .matmul(&d)?
        .matmul(&eig.eigenvectors.transpose())
}

/// Computes the Log-Euclidean Riemannian distance `||log(A) - log(B)||_F` between two SPD matrices.
pub fn log_euclidean_distance(a: &Matrix, b: &Matrix) -> Result<f64> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(BiosignalError::LengthMismatch {
            expected: a.rows(),
            actual: b.rows(),
        });
    }
    let la = spd_log(a)?;
    let lb = spd_log(b)?;
    let mut sq = 0.0;
    for r in 0..la.rows() {
        for c in 0..la.cols() {
            let d = la.get(r, c) - lb.get(r, c);
            sq += d * d;
        }
    }
    Ok(sq.sqrt())
}

/// Computes the Log-Euclidean Fréchet mean `exp((1/N) * sum_i log(C_i))` of a slice of SPD matrices.
pub fn log_euclidean_mean(matrices: &[Matrix]) -> Result<Matrix> {
    if matrices.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let n = matrices[0].rows();
    let mut avg_log = Matrix::zeros(n, n)?;
    let inv_k = 1.0 / matrices.len() as f64;

    for m in matrices {
        if m.rows() != n || m.cols() != n {
            return Err(BiosignalError::LengthMismatch {
                expected: n,
                actual: m.rows(),
            });
        }
        let lm = spd_log(m)?;
        for r in 0..n {
            for c in 0..n {
                avg_log.set(r, c, avg_log.get(r, c) + lm.get(r, c) * inv_k);
            }
        }
    }
    spd_exp(&avg_log)
}

/// Projects an SPD covariance matrix `C` into the Euclidean tangent space at reference SPD matrix
/// `reference` (e.g., the Log-Euclidean mean), returning the `n * (n + 1) / 2` upper-triangular
/// feature vector with off-diagonal entries scaled by `sqrt(2)` to preserve Frobenius norm.
pub fn tangent_space_project(cov: &Matrix, reference: &Matrix) -> Result<Vec<f64>> {
    if cov.rows() != reference.rows() || cov.cols() != reference.cols() {
        return Err(BiosignalError::LengthMismatch {
            expected: reference.rows(),
            actual: cov.rows(),
        });
    }
    let ref_inv_sqrt = spd_inv_sqrt(reference)?;
    let whitened = ref_inv_sqrt.matmul(cov)?.matmul(&ref_inv_sqrt)?;
    let s = spd_log(&whitened)?;

    let n = s.rows();
    let mut feat = Vec::with_capacity(n * (n + 1) / 2);
    for r in 0..n {
        for c in r..n {
            let val = s.get(r, c);
            if r == c {
                feat.push(val);
            } else {
                feat.push(std::f64::consts::SQRT_2 * val);
            }
        }
    }
    Ok(feat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spd_exp_inverts_spd_log_and_tangent_projection_at_self_is_zero() {
        let a = Matrix::from_rows(&[
            vec![3.0, 0.8, 0.2],
            vec![0.8, 2.5, 0.4],
            vec![0.2, 0.4, 1.8],
        ])
        .unwrap();

        let rec = spd_exp(&spd_log(&a).unwrap()).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert!((rec.get(r, c) - a.get(r, c)).abs() < 1e-10);
            }
        }

        let ts_zero = tangent_space_project(&a, &a).unwrap();
        assert_eq!(ts_zero.len(), 6);
        assert!(ts_zero.iter().all(|&v| v.abs() < 1e-10));
    }

    #[test]
    fn log_euclidean_mean_and_distance_satisfy_metric_properties() {
        let c1 = Matrix::from_rows(&[vec![2.0, 0.5], vec![0.5, 1.5]]).unwrap();
        let c2 = Matrix::from_rows(&[vec![4.0, -0.4], vec![-0.4, 3.0]]).unwrap();

        let mean = log_euclidean_mean(&[c1.clone(), c2.clone()]).unwrap();
        let d1 = log_euclidean_distance(&c1, &mean).unwrap();
        let d2 = log_euclidean_distance(&c2, &mean).unwrap();
        let d12 = log_euclidean_distance(&c1, &c2).unwrap();

        // Midpoint in Log-Euclidean geometry is equidistant from both endpoints
        assert!((d1 - d2).abs() < 1e-10);
        assert!((d1 + d2 - d12).abs() < 1e-10);
    }

    #[test]
    fn rejects_non_spd_matrix() {
        let non_spd = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 1.0]]).unwrap();
        assert!(spd_log(&non_spd).is_err());
    }
}
