//! Pure-Rust Brain-Computer Interface (BCI) classifiers:
//! - Regularized Linear Discriminant Analysis ([`LdaClassifier`]) for CSP log-variance or tangent-space features.
//! - Riemannian Minimum Distance to Mean ([`RiemannianMdmClassifier`]) operating directly on SPD covariance matrices.

use crate::eeg::riemann::{log_euclidean_distance, log_euclidean_mean};
use crate::error::{BiosignalError, Result};
use crate::linalg::{solve_linear, Matrix};
use crate::signal::validate_finite;

/// Binary shrinkage-regularized Linear Discriminant Analysis (LDA) classifier.
#[derive(Debug, Clone, PartialEq)]
pub struct LdaClassifier {
    /// Separating hyperplane weight vector `w`.
    pub weights: Vec<f64>,
    /// Decision bias `b` such that `score(x) = w^T x + b >= 0` predicts class `true` (class 1).
    pub bias: f64,
}

impl LdaClassifier {
    /// Fits a binary regularized LDA classifier on feature vectors `features` and boolean `labels`
    /// (`false` = class 0, `true` = class 1) with Ledoit-style shrinkage `shrinkage` in `[0.0, 1.0]`.
    pub fn fit(features: &[Vec<f64>], labels: &[bool], shrinkage: f64) -> Result<Self> {
        if features.is_empty() || labels.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        if features.len() != labels.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: features.len(),
                actual: labels.len(),
            });
        }
        if !shrinkage.is_finite() || !(0.0..=1.0).contains(&shrinkage) {
            return Err(BiosignalError::InvalidParameter {
                name: "shrinkage",
                reason: "shrinkage must be finite and in [0.0, 1.0]",
            });
        }
        let d = features[0].len();
        if d == 0 {
            return Err(BiosignalError::EmptySignal);
        }
        for row in features {
            if row.len() != d {
                return Err(BiosignalError::LengthMismatch {
                    expected: d,
                    actual: row.len(),
                });
            }
            validate_finite(row)?;
        }

        let mut c0: Vec<&[f64]> = Vec::new();
        let mut c1: Vec<&[f64]> = Vec::new();
        for (x, &y) in features.iter().zip(labels.iter()) {
            if y {
                c1.push(x.as_slice());
            } else {
                c0.push(x.as_slice());
            }
        }
        if c0.len() < 2 || c1.len() < 2 {
            return Err(BiosignalError::InsufficientSamples {
                required: 2,
                actual: c0.len().min(c1.len()),
            });
        }

        let mean_of = |class_rows: &[&[f64]]| -> Vec<f64> {
            let mut m = vec![0.0; d];
            let inv = 1.0 / class_rows.len() as f64;
            for row in class_rows {
                for (mi, &v) in m.iter_mut().zip(row.iter()) {
                    *mi += v * inv;
                }
            }
            m
        };

        let m0 = mean_of(&c0);
        let m1 = mean_of(&c1);

        // Pooled within-class scatter matrix S_w / (N - 2)
        let mut cov = Matrix::zeros(d, d)?;
        let denom = (features.len() - 2) as f64;
        for (class_rows, mean) in [(&c0, &m0), (&c1, &m1)] {
            for row in class_rows {
                for r in 0..d {
                    let dr = row[r] - mean[r];
                    for c in r..d {
                        let val = cov.get(r, c) + dr * (row[c] - mean[c]) / denom;
                        cov.set(r, c, val);
                        if c != r {
                            cov.set(c, r, val);
                        }
                    }
                }
            }
        }

        // Apply isotropic shrinkage: Sigma_reg = (1 - gamma) * Sigma + gamma * (trace(Sigma)/d) * I
        let avg_var: f64 = (0..d).map(|i| cov.get(i, i)).sum::<f64>() / d as f64;
        let reg_floor = (avg_var * 1e-6).max(1e-9);
        for r in 0..d {
            for c in 0..d {
                let mut v = (1.0 - shrinkage) * cov.get(r, c);
                if r == c {
                    v += shrinkage * avg_var + reg_floor;
                }
                cov.set(r, c, v);
            }
        }

        let diff: Vec<f64> = m1.iter().zip(m0.iter()).map(|(&a, &b)| a - b).collect();
        let weights = solve_linear(&cov, &diff)?;

        let mid: Vec<f64> = m1
            .iter()
            .zip(m0.iter())
            .map(|(&a, &b)| 0.5 * (a + b))
            .collect();
        let mut bias = 0.0;
        for (&w, &m) in weights.iter().zip(mid.iter()) {
            bias -= w * m;
        }

        Ok(Self { weights, bias })
    }

    /// Evaluates the signed linear discriminant score `w^T x + b`.
    pub fn decision_function(&self, x: &[f64]) -> Result<f64> {
        if x.len() != self.weights.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: self.weights.len(),
                actual: x.len(),
            });
        }
        validate_finite(x)?;
        let dot: f64 = self
            .weights
            .iter()
            .zip(x.iter())
            .map(|(&w, &xv)| w * xv)
            .sum();
        Ok(dot + self.bias)
    }

    /// Predicts class (`true` if score >= 0.0, else `false`).
    pub fn predict(&self, x: &[f64]) -> Result<bool> {
        Ok(self.decision_function(x)? >= 0.0)
    }

    /// Computes classification accuracy (`0.0..=1.0`) over a labeled evaluation set.
    pub fn score_accuracy(&self, features: &[Vec<f64>], labels: &[bool]) -> Result<f64> {
        if features.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        if features.len() != labels.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: features.len(),
                actual: labels.len(),
            });
        }
        let mut correct = 0usize;
        for (x, &y) in features.iter().zip(labels.iter()) {
            if self.predict(x)? == y {
                correct += 1;
            }
        }
        Ok(correct as f64 / features.len() as f64)
    }
}

/// Multi-class Riemannian Minimum Distance to Mean (MDM) classifier on SPD covariance matrices
/// using the Log-Euclidean metric (`Barachant et al. 2012`).
#[derive(Debug, Clone, PartialEq)]
pub struct RiemannianMdmClassifier {
    /// Distinct class labels in ascending order.
    pub class_labels: Vec<usize>,
    /// Log-Euclidean Riemannian centroid (SPD matrix) per class.
    pub prototypes: Vec<Matrix>,
}

impl RiemannianMdmClassifier {
    /// Fits a multi-class Riemannian MDM classifier from trial SPD covariance matrices and integer class labels.
    pub fn fit(covariances: &[Matrix], labels: &[usize]) -> Result<Self> {
        if covariances.is_empty() || labels.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        if covariances.len() != labels.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: covariances.len(),
                actual: labels.len(),
            });
        }

        let mut unique_labels: Vec<usize> = labels.to_vec();
        unique_labels.sort_unstable();
        unique_labels.dedup();
        if unique_labels.len() < 2 {
            return Err(BiosignalError::InvalidParameter {
                name: "labels",
                reason: "MDM classifier requires at least 2 distinct classes",
            });
        }

        let mut prototypes = Vec::with_capacity(unique_labels.len());
        for &cls in &unique_labels {
            let class_covs: Vec<Matrix> = covariances
                .iter()
                .zip(labels.iter())
                .filter(|&(_, &l)| l == cls)
                .map(|(c, _)| c.clone())
                .collect();
            prototypes.push(log_euclidean_mean(&class_covs)?);
        }

        Ok(Self {
            class_labels: unique_labels,
            prototypes,
        })
    }

    /// Returns `(class_label, distance)` to every class prototype for a query SPD covariance matrix.
    pub fn predict_distances(&self, cov: &Matrix) -> Result<Vec<(usize, f64)>> {
        let mut out = Vec::with_capacity(self.class_labels.len());
        for (&cls, proto) in self.class_labels.iter().zip(self.prototypes.iter()) {
            out.push((cls, log_euclidean_distance(cov, proto)?));
        }
        Ok(out)
    }

    /// Predicts the class label with minimum Log-Euclidean Riemannian distance.
    pub fn predict(&self, cov: &Matrix) -> Result<usize> {
        let dists = self.predict_distances(cov)?;
        let (best_cls, _) = dists
            .into_iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        Ok(best_cls)
    }

    /// Computes multi-class classification accuracy (`0.0..=1.0`) on an evaluation set.
    pub fn score_accuracy(&self, covariances: &[Matrix], labels: &[usize]) -> Result<f64> {
        if covariances.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        if covariances.len() != labels.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: covariances.len(),
                actual: labels.len(),
            });
        }
        let mut correct = 0usize;
        for (c, &y) in covariances.iter().zip(labels.iter()) {
            if self.predict(c)? == y {
                correct += 1;
            }
        }
        Ok(correct as f64 / covariances.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lda_separates_two_linearly_separable_clusters() {
        let features = vec![
            vec![-2.0, 0.2],
            vec![-1.8, -0.3],
            vec![-2.2, 0.5],
            vec![-1.5, -0.1],
            vec![2.1, -0.2],
            vec![1.7, 0.4],
            vec![2.3, 0.1],
            vec![1.9, -0.5],
        ];
        let labels = [false, false, false, false, true, true, true, true];
        let lda = LdaClassifier::fit(&features, &labels, 0.1).unwrap();
        assert!((lda.score_accuracy(&features, &labels).unwrap() - 1.0).abs() < 1e-12);
        assert!(!lda.predict(&[-1.9, 0.0]).unwrap());
        assert!(lda.predict(&[2.0, 0.0]).unwrap());
    }

    #[test]
    fn riemannian_mdm_classifies_spd_covariance_classes() {
        let c0a = Matrix::from_rows(&[vec![3.0, 0.2], vec![0.2, 1.0]]).unwrap();
        let c0b = Matrix::from_rows(&[vec![3.2, 0.3], vec![0.3, 1.1]]).unwrap();
        let c1a = Matrix::from_rows(&[vec![1.0, 0.2], vec![0.2, 3.0]]).unwrap();
        let c1b = Matrix::from_rows(&[vec![1.1, 0.1], vec![0.1, 3.3]]).unwrap();

        let covs = vec![c0a, c0b, c1a, c1b];
        let labels = [0, 0, 1, 1];
        let mdm = RiemannianMdmClassifier::fit(&covs, &labels).unwrap();
        assert!((mdm.score_accuracy(&covs, &labels).unwrap() - 1.0).abs() < 1e-12);

        let query = Matrix::from_rows(&[vec![1.05, 0.15], vec![0.15, 3.1]]).unwrap();
        assert_eq!(mdm.predict(&query).unwrap(), 1);
    }
}
