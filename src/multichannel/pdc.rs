//! Multivariate Autoregressive (MVAR) modeling and frequency-domain Partial Directed Coherence (PDC)
//! for directed multi-channel EEG/physiological functional connectivity (Baccalá & Sameshima 2001).

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::linalg::{solve_linear, Matrix};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::Complex64;

/// Fitted `K`-channel Multivariate Autoregressive `MVAR(p)` model.
#[derive(Debug, Clone, PartialEq)]
pub struct MvarModel {
    /// Number of channels `K`.
    pub num_channels: usize,
    /// Model order `p`.
    pub order: usize,
    /// Lag coefficient matrices `A_1 ..= A_p`, each `K x K` where `x[t] = sum_m A_m x[t-m] + e[t]`.
    pub coeffs: Vec<Matrix>,
}

/// Frequency-resolved Partial Directed Coherence (PDC) tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct PdcResult {
    /// Frequency grid in Hz (`0..=Nyquist`).
    pub freqs_hz: Vec<f64>,
    /// Number of channels `K`.
    pub num_channels: usize,
    /// PDC magnitude `|PDC_{i <- j}(f)|` in `[0, 1]`, indexed as `pdc[f_idx][target_i][source_j]`.
    pub pdc: Vec<Vec<Vec<f64>>>,
}

impl PdcResult {
    /// Returns the directed PDC spectrum from `source_j` to `target_i` across all `freqs_hz`.
    pub fn directed_spectrum(&self, source_j: usize, target_i: usize) -> Result<Vec<f64>> {
        if source_j >= self.num_channels || target_i >= self.num_channels {
            return Err(BiosignalError::InvalidParameter {
                name: "channel_index",
                reason: "channel index out of bounds",
            });
        }
        Ok(self.pdc.iter().map(|mat| mat[target_i][source_j]).collect())
    }
}

/// Fits a `K`-channel `MVAR(p)` model by block ordinary least squares (with slight ridge
/// regularization `1e-10` on the normal equations for numerical stability).
pub fn fit_mvar(channels: &[Vec<f64>], order: usize) -> Result<MvarModel> {
    if channels.len() < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "channels",
            reason: "MVAR requires at least 2 channels",
        });
    }
    if order == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "order",
            reason: "MVAR order must be >= 1",
        });
    }
    let k = channels.len();
    let n = channels[0].len();
    for ch in channels {
        if ch.len() != n {
            return Err(BiosignalError::LengthMismatch {
                expected: n,
                actual: ch.len(),
            });
        }
        validate_finite(ch)?;
    }

    let dim = k * order;
    let min_samples = dim + order + 2;
    if n < min_samples {
        return Err(BiosignalError::InsufficientSamples {
            required: min_samples,
            actual: n,
        });
    }

    // Center each channel (remove mean)
    let mut centered = Vec::with_capacity(k);
    for ch in channels {
        let mean = ch.iter().copied().sum::<f64>() / n as f64;
        centered.push(ch.iter().map(|&v| v - mean).collect::<Vec<f64>>());
    }

    // Accumulate normal equations G = X^T X (dim x dim) and RHS R_i = X^T y_i for each target i
    let mut gram = Matrix::zeros(dim, dim)?;
    let mut rhs = vec![vec![0.0; dim]; k];
    let mut phi = vec![0.0; dim];

    for t in order..n {
        for lag in 0..order {
            let src_t = t - 1 - lag;
            let base = lag * k;
            for ch in 0..k {
                phi[base + ch] = centered[ch][src_t];
            }
        }
        for (r, &pr) in phi.iter().enumerate().take(dim) {
            for (c, &pc) in phi.iter().enumerate().take(dim).skip(r) {
                let val = gram.get(r, c) + pr * pc;
                gram.set(r, c, val);
                if c != r {
                    gram.set(c, r, val);
                }
            }
            for target in 0..k {
                rhs[target][r] += pr * centered[target][t];
            }
        }
    }

    // Slight ridge diagonal for numerical stability
    for i in 0..dim {
        gram.set(i, i, gram.get(i, i) + 1e-10);
    }

    let mut coeffs = Vec::with_capacity(order);
    for _ in 0..order {
        coeffs.push(Matrix::zeros(k, k)?);
    }

    for (target, rhs_target) in rhs.iter().enumerate() {
        let beta = solve_linear(&gram, rhs_target)?;
        for lag in 0..order {
            for src in 0..k {
                coeffs[lag].set(target, src, beta[lag * k + src]);
            }
        }
    }

    Ok(MvarModel {
        num_channels: k,
        order,
        coeffs,
    })
}

/// Computes Partial Directed Coherence (`|PDC_{i <- j}(f)|`) across `n_freqs` linearly spaced
/// frequencies in `[0, sample_rate / 2]`.
pub fn compute_pdc(
    channels: &[Vec<f64>],
    sample_rate: f64,
    order: usize,
    n_freqs: usize,
) -> Result<PdcResult> {
    validate_sample_rate(sample_rate)?;
    if n_freqs < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "n_freqs",
            reason: "n_freqs must be >= 2",
        });
    }

    let model = fit_mvar(channels, order)?;
    let k = model.num_channels;
    let nyquist = 0.5 * sample_rate;
    let mut freqs_hz = Vec::with_capacity(n_freqs);
    let mut pdc = Vec::with_capacity(n_freqs);

    for f_idx in 0..n_freqs {
        let f = nyquist * (f_idx as f64) / ((n_freqs - 1) as f64);
        freqs_hz.push(f);

        // Compute A_bar(f) = I - sum_{m=1..p} A_m * exp(-j * 2*pi * f * m / fs)
        let mut a_bar = vec![vec![Complex64::new(0.0, 0.0); k]; k];
        for (i, row) in a_bar.iter_mut().enumerate() {
            row[i] = Complex64::new(1.0, 0.0);
        }

        for (lag_idx, a_m) in model.coeffs.iter().enumerate() {
            let m = (lag_idx + 1) as f64;
            let angle = -TAU * f * m / sample_rate;
            let e = Complex64::new(angle.cos(), angle.sin());
            for (i, row) in a_bar.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    let coeff = a_m.get(i, j);
                    *cell = Complex64::new(cell.re - coeff * e.re, cell.im - coeff * e.im);
                }
            }
        }

        // Column norms ||a_bar(:, j)||_2
        let mut col_norms = vec![0.0; k];
        for j in 0..k {
            let mut sq = 0.0;
            for row in &a_bar {
                sq += row[j].norm_sqr();
            }
            col_norms[j] = sq.sqrt().max(1e-15);
        }

        let mut mat = vec![vec![0.0; k]; k];
        for i in 0..k {
            for j in 0..k {
                mat[i][j] = a_bar[i][j].norm() / col_norms[j];
            }
        }
        pdc.push(mat);
    }

    Ok(PdcResult {
        freqs_hz,
        num_channels: k,
        pdc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;

    #[test]
    fn pdc_identifies_unidirectional_driver_from_ch0_to_ch1() {
        // Synthetic 2-channel VAR(2): ch0 drives ch1 with lag 1, ch1 does NOT drive ch0
        let n = 1500;
        let mut rng = DeterministicRng::new(123);
        let mut x0 = vec![0.0; n];
        let mut x1 = vec![0.0; n];
        for t in 2..n {
            x0[t] = 0.6 * x0[t - 1] - 0.3 * x0[t - 2] + rng.next_gaussian();
            x1[t] = 0.5 * x1[t - 1] + 0.75 * x0[t - 1] + 0.5 * rng.next_gaussian();
        }

        let res = compute_pdc(&[x0, x1], 100.0, 2, 65).unwrap();
        let pdc_0_to_1 = res.directed_spectrum(0, 1).unwrap();
        let pdc_1_to_0 = res.directed_spectrum(1, 0).unwrap();

        let mean_0_to_1 = pdc_0_to_1.iter().sum::<f64>() / pdc_0_to_1.len() as f64;
        let mean_1_to_0 = pdc_1_to_0.iter().sum::<f64>() / pdc_1_to_0.len() as f64;

        assert!(
            mean_0_to_1 > 0.35,
            "expected strong ch0 -> ch1 PDC, got {mean_0_to_1}"
        );
        assert!(
            mean_1_to_0 < 0.08,
            "expected near-zero ch1 -> ch0 PDC, got {mean_1_to_0}"
        );
    }

    #[test]
    fn rejects_single_channel_and_zero_order() {
        assert!(fit_mvar(&[vec![0.0; 50]], 2).is_err());
        assert!(fit_mvar(&[vec![0.0; 50], vec![0.0; 50]], 0).is_err());
    }
}
