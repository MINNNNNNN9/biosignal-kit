//! Lightweight pure-Rust linear algebra primitives: dense matrix operations,
//! cyclic Jacobi symmetric eigendecomposition, Cholesky factorization, and linear solver.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Row-major dense 64-bit floating-point matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

/// Eigendecomposition of a real symmetric matrix (`A = V * diag(eigenvalues) * V^T`).
///
/// Eigenvalues are sorted in descending order; column `j` of [`Self::eigenvectors`]
/// is the unit-length eigenvector corresponding to `eigenvalues[j]`.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues in descending order.
    pub eigenvalues: Vec<f64>,
    /// Orthogonal eigenvector matrix (each column is an eigenvector).
    pub eigenvectors: Matrix,
}

impl Matrix {
    /// Creates a `rows x cols` matrix filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "dimensions",
                reason: "matrix dimensions must be >= 1",
            });
        }
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        })
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        Ok(m)
    }

    /// Creates a validated matrix from row slices.
    pub fn from_rows(rows_data: &[Vec<f64>]) -> Result<Self> {
        if rows_data.is_empty() || rows_data[0].is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        let rows = rows_data.len();
        let cols = rows_data[0].len();
        let mut data = Vec::with_capacity(rows * cols);
        for row in rows_data {
            if row.len() != cols {
                return Err(BiosignalError::LengthMismatch {
                    expected: cols,
                    actual: row.len(),
                });
            }
            validate_finite(row)?;
            data.extend_from_slice(row);
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix from a flat row-major vector.
    pub fn from_flat(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "dimensions",
                reason: "matrix dimensions must be >= 1",
            });
        }
        if data.len() != rows * cols {
            return Err(BiosignalError::LengthMismatch {
                expected: rows * cols,
                actual: data.len(),
            });
        }
        validate_finite(&data)?;
        Ok(Self { rows, cols, data })
    }

    /// Returns the number of rows.
    #[inline]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    #[inline]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the underlying row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns entry `(r, c)`.
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    /// Sets entry `(r, c)`.
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    /// Returns the transpose `A^T`.
    pub fn transpose(&self) -> Self {
        let mut data = vec![0.0; self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                data[c * self.rows + r] = self.get(r, c);
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }

    /// Computes matrix product `self * rhs`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(BiosignalError::LengthMismatch {
                expected: self.cols,
                actual: rhs.rows,
            });
        }
        let mut out = vec![0.0; self.rows * rhs.cols];
        for r in 0..self.rows {
            let row_off = r * self.cols;
            let out_off = r * rhs.cols;
            for k in 0..self.cols {
                let a = self.data[row_off + k];
                let rhs_off = k * rhs.cols;
                for c in 0..rhs.cols {
                    out[out_off + c] += a * rhs.data[rhs_off + c];
                }
            }
        }
        Ok(Self {
            rows: self.rows,
            cols: rhs.cols,
            data: out,
        })
    }

    /// Computes matrix-vector product `self * x`.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.cols != x.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: self.cols,
                actual: x.len(),
            });
        }
        validate_finite(x)?;
        let mut out = vec![0.0; self.rows];
        for (r, dst) in out.iter_mut().enumerate() {
            let off = r * self.cols;
            let mut acc = 0.0;
            for (c, &xv) in x.iter().enumerate() {
                acc += self.data[off + c] * xv;
            }
            *dst = acc;
        }
        Ok(out)
    }

    /// Computes the `C x C` unbiased sample covariance matrix of a `C x N` channel-by-sample matrix.
    pub fn covariance_rows(&self) -> Result<Self> {
        if self.cols < 2 {
            return Err(BiosignalError::InsufficientSamples {
                required: 2,
                actual: self.cols,
            });
        }
        let c = self.rows;
        let n = self.cols;
        let mut means = vec![0.0; c];
        for (r, m) in means.iter_mut().enumerate() {
            let row = &self.data[r * n..(r + 1) * n];
            *m = row.iter().sum::<f64>() / n as f64;
        }

        let denom = (n - 1) as f64;
        let mut cov = Self::zeros(c, c)?;
        for i in 0..c {
            let row_i = &self.data[i * n..(i + 1) * n];
            let mi = means[i];
            for j in i..c {
                let row_j = &self.data[j * n..(j + 1) * n];
                let mj = means[j];
                let mut acc = 0.0;
                for t in 0..n {
                    acc += (row_i[t] - mi) * (row_j[t] - mj);
                }
                let val = acc / denom;
                cov.set(i, j, val);
                cov.set(j, i, val);
            }
        }
        Ok(cov)
    }
}

/// Computes all eigenvalues and eigenvectors of a real symmetric matrix using Jacobi rotations.
pub fn jacobi_eigen_symmetric(
    matrix: &Matrix,
    max_iters: usize,
    tol: f64,
) -> Result<SymmetricEigen> {
    if matrix.rows != matrix.cols {
        return Err(BiosignalError::InvalidParameter {
            name: "matrix",
            reason: "symmetric eigendecomposition requires a square matrix",
        });
    }
    if max_iters == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "max_iters",
            reason: "max_iters must be >= 1",
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "tol",
            reason: "tolerance must be finite and > 0.0",
        });
    }

    let n = matrix.rows;
    let mut a = matrix.clone();
    let mut v = Matrix::identity(n)?;

    // Symmetrize input numerically
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a.get(i, j) + a.get(j, i));
            a.set(i, j, avg);
            a.set(j, i, avg);
        }
    }

    for _ in 0..max_iters {
        // Locate largest off-diagonal element
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0_f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = a.get(i, j).abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }

        if max_off < tol || n <= 1 {
            break;
        }

        let app = a.get(p, p);
        let aqq = a.get(q, q);
        let apq = a.get(p, q);
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let cos = 1.0 / (1.0 + t * t).sqrt();
        let sin = t * cos;

        // Update matrix A
        a.set(p, p, app - t * apq);
        a.set(q, q, aqq + t * apq);
        a.set(p, q, 0.0);
        a.set(q, p, 0.0);

        for r in 0..n {
            if r != p && r != q {
                let arp = a.get(r, p);
                let arq = a.get(r, q);
                let new_rp = cos * arp - sin * arq;
                let new_rq = sin * arp + cos * arq;
                a.set(r, p, new_rp);
                a.set(p, r, new_rp);
                a.set(r, q, new_rq);
                a.set(q, r, new_rq);
            }
        }

        // Accumulate eigenvectors V
        for r in 0..n {
            let vrp = v.get(r, p);
            let vrq = v.get(r, q);
            v.set(r, p, cos * vrp - sin * vrq);
            v.set(r, q, sin * vrp + cos * vrq);
        }
    }

    // Sort eigenvalues descending and permute eigenvector columns accordingly
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a.get(j, j).total_cmp(&a.get(i, i)));

    let eigenvalues: Vec<f64> = order.iter().map(|&idx| a.get(idx, idx)).collect();
    let mut eigenvectors = Matrix::zeros(n, n)?;
    for (new_col, &old_col) in order.iter().enumerate() {
        for r in 0..n {
            eigenvectors.set(r, new_col, v.get(r, old_col));
        }
    }

    Ok(SymmetricEigen {
        eigenvalues,
        eigenvectors,
    })
}

/// Computes the lower-triangular Cholesky factor `L` such that `L * L^T = A`.
///
/// Returns an error if `A` is not square or not symmetric positive-definite.
pub fn cholesky(a: &Matrix) -> Result<Matrix> {
    if a.rows != a.cols {
        return Err(BiosignalError::InvalidParameter {
            name: "a",
            reason: "Cholesky decomposition requires a square matrix",
        });
    }
    let n = a.rows;
    let mut l = Matrix::zeros(n, n)?;

    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l.get(i, k) * l.get(j, k);
            }
            if i == j {
                let diag = a.get(i, i) - sum;
                if diag <= 1e-15 {
                    return Err(BiosignalError::InvalidParameter {
                        name: "a",
                        reason: "matrix is not symmetric positive-definite",
                    });
                }
                l.set(i, j, diag.sqrt());
            } else {
                l.set(i, j, (a.get(i, j) - sum) / l.get(j, j));
            }
        }
    }

    Ok(l)
}

/// Solves the linear system `A * x = b` via Gaussian elimination with partial pivoting.
pub fn solve_linear(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    if a.rows != a.cols {
        return Err(BiosignalError::InvalidParameter {
            name: "a",
            reason: "linear solver requires a square matrix",
        });
    }
    if a.rows != b.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: a.rows,
            actual: b.len(),
        });
    }
    validate_finite(b)?;

    let n = a.rows;
    let mut aug = vec![vec![0.0; n + 1]; n];
    for (r, row) in aug.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().take(n).enumerate() {
            *cell = a.get(r, c);
        }
        row[n] = b[r];
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            let val = row[col].abs();
            if val > max_val {
                max_val = val;
                pivot_row = r;
            }
        }
        if max_val < 1e-14 {
            return Err(BiosignalError::InvalidParameter {
                name: "a",
                reason: "matrix is singular or ill-conditioned",
            });
        }
        if pivot_row != col {
            aug.swap(col, pivot_row);
        }

        let pivot = aug[col][col];
        for r in (col + 1)..n {
            let factor = aug[r][col] / pivot;
            aug[r][col] = 0.0;
            for c in (col + 1)..=n {
                aug[r][c] -= factor * aug[col][c];
            }
        }
    }

    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut sum = aug[r][n];
        for c in (r + 1)..n {
            sum -= aug[r][c] * x[c];
        }
        x[r] = sum / aug[r][r];
    }

    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_recovers_eigenvalues_and_reconstructs_symmetric_matrix() {
        let a = Matrix::from_rows(&[
            vec![4.0, 1.0, 2.0],
            vec![1.0, 3.0, 0.5],
            vec![2.0, 0.5, 2.0],
        ])
        .unwrap();

        let eig = jacobi_eigen_symmetric(&a, 200, 1e-12).unwrap();
        assert!(eig.eigenvalues[0] >= eig.eigenvalues[1]);
        assert!(eig.eigenvalues[1] >= eig.eigenvalues[2]);

        // Reconstruct V * diag(lambda) * V^T == A
        let mut d = Matrix::zeros(3, 3).unwrap();
        for (i, &lam) in eig.eigenvalues.iter().enumerate().take(3) {
            d.set(i, i, lam);
        }
        let rec = eig
            .eigenvectors
            .matmul(&d)
            .unwrap()
            .matmul(&eig.eigenvectors.transpose())
            .unwrap();

        for r in 0..3 {
            for c in 0..3 {
                assert!((rec.get(r, c) - a.get(r, c)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn cholesky_and_linear_solver_match_exact_solutions() {
        let spd = Matrix::from_rows(&[
            vec![4.0, 2.0, 0.0],
            vec![2.0, 5.0, 2.0],
            vec![0.0, 2.0, 5.0],
        ])
        .unwrap();

        let l = cholesky(&spd).unwrap();
        let prod = l.matmul(&l.transpose()).unwrap();
        for r in 0..3 {
            for c in 0..3 {
                assert!((prod.get(r, c) - spd.get(r, c)).abs() < 1e-12);
            }
        }

        let b = [8.0, 18.0, 19.0]; // exact x = [1.0, 2.0, 3.0]
        let x = solve_linear(&spd, &b).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12);
        assert!((x[1] - 2.0).abs() < 1e-12);
        assert!((x[2] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_non_spd_and_singular_matrices() {
        let non_spd = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 1.0]]).unwrap();
        assert!(cholesky(&non_spd).is_err());

        let singular = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 4.0]]).unwrap();
        assert!(solve_linear(&singular, &[3.0, 6.0]).is_err());
    }
}
