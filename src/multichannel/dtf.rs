//! Directed Transfer Function (DTF) for frequency-resolved multi-channel causal connectivity
//! (Kamiński & Blinowska 1991).
//!
//! Complements Partial Directed Coherence (`multichannel::pdc`) by inverting the MVAR spectral
//! matrix `H(f) = A(f)^{-1}` and normalizing rows: `|DTF_{i <- j}(f)| = |H_{ij}(f)| / ||H_i(f)||_2`,
//! capturing both direct and cascade (indirect) causal influences from channel `j` to channel `i`.

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::multichannel::pdc::fit_mvar;
use crate::signal::validate_sample_rate;
use crate::spectral::Complex64;

/// Frequency-resolved Directed Transfer Function (DTF) tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct DtfResult {
    /// Frequency grid in Hz (`0..=Nyquist`).
    pub freqs_hz: Vec<f64>,
    /// Number of channels `K`.
    pub num_channels: usize,
    /// DTF magnitude `|DTF_{i <- j}(f)|` in `[0, 1]`, indexed as `dtf[f_idx][target_i][source_j]`.
    pub dtf: Vec<Vec<Vec<f64>>>,
}

impl DtfResult {
    /// Returns the directed DTF spectrum from `source_j` to `target_i` across all `freqs_hz`.
    pub fn directed_spectrum(&self, source_j: usize, target_i: usize) -> Result<Vec<f64>> {
        if source_j >= self.num_channels || target_i >= self.num_channels {
            return Err(BiosignalError::InvalidParameter {
                name: "channel_index",
                reason: "channel index out of bounds",
            });
        }
        Ok(self.dtf.iter().map(|mat| mat[target_i][source_j]).collect())
    }
}

fn c_div(a: Complex64, b: Complex64) -> Complex64 {
    let denom = b.norm_sqr();
    Complex64::new(
        (a.re * b.re + a.im * b.im) / denom,
        (a.im * b.re - a.re * b.im) / denom,
    )
}

/// Inverts a small `K x K` complex matrix via Gauss-Jordan elimination with partial pivoting.
fn invert_complex_matrix(mat: &[Vec<Complex64>]) -> Result<Vec<Vec<Complex64>>> {
    let n = mat.len();
    let mut a = mat.to_vec();
    let mut inv = vec![vec![Complex64::new(0.0, 0.0); n]; n];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = Complex64::new(1.0, 0.0);
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_norm = a[col][col].norm();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let v = row[col].norm();
            if v > max_norm {
                max_norm = v;
                pivot_row = r;
            }
        }
        if max_norm < 1e-14 {
            return Err(BiosignalError::InvalidParameter {
                name: "mvar_matrix",
                reason: "MVAR spectral matrix A(f) is singular",
            });
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            inv.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for c in 0..n {
            a[col][c] = c_div(a[col][c], pivot);
            inv[col][c] = c_div(inv[col][c], pivot);
        }

        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            for c in 0..n {
                a[r][c] = a[r][c] - factor * a[col][c];
                inv[r][c] = inv[r][c] - factor * inv[col][c];
            }
        }
    }

    Ok(inv)
}

/// Computes the Directed Transfer Function (`|DTF_{i <- j}(f)|`) across `n_freqs` linearly spaced
/// frequencies in `[0, sample_rate / 2]` from a fitted `K`-channel `MVAR(order)` model.
pub fn compute_dtf(
    channels: &[Vec<f64>],
    sample_rate: f64,
    order: usize,
    n_freqs: usize,
) -> Result<DtfResult> {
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
    let mut dtf = Vec::with_capacity(n_freqs);

    for f_idx in 0..n_freqs {
        let f = nyquist * (f_idx as f64) / ((n_freqs - 1) as f64);
        freqs_hz.push(f);

        // Build A(f) = I - sum_{m=1..p} A_m * exp(-j * 2*pi * f * m / fs)
        let mut a_f = vec![vec![Complex64::new(0.0, 0.0); k]; k];
        for (i, row) in a_f.iter_mut().enumerate() {
            row[i] = Complex64::new(1.0, 0.0);
        }

        for (lag_idx, a_m) in model.coeffs.iter().enumerate() {
            let m = (lag_idx + 1) as f64;
            let angle = -TAU * f * m / sample_rate;
            let e = Complex64::new(angle.cos(), angle.sin());
            for (i, row) in a_f.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    let coeff = a_m.get(i, j);
                    *cell = Complex64::new(cell.re - coeff * e.re, cell.im - coeff * e.im);
                }
            }
        }

        // H(f) = A(f)^{-1}
        let h_f = invert_complex_matrix(&a_f)?;

        // Normalize each target row i: |DTF_{i <- j}(f)| = |H_{ij}(f)| / sqrt(sum_m |H_{im}(f)|^2)
        let mut mat = vec![vec![0.0; k]; k];
        for i in 0..k {
            let row_norm = h_f[i]
                .iter()
                .map(|c| c.norm_sqr())
                .sum::<f64>()
                .sqrt()
                .max(1e-15);
            for j in 0..k {
                mat[i][j] = h_f[i][j].norm() / row_norm;
            }
        }
        dtf.push(mat);
    }

    Ok(DtfResult {
        freqs_hz,
        num_channels: k,
        dtf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;

    #[test]
    fn dtf_captures_both_direct_and_cascade_causal_flow_in_chain() {
        // 3-channel cascade: ch0 -> ch1 -> ch2 (no reverse links)
        // Unlike PDC (which isolates direct ch0->ch1 and ch1->ch2), DTF also captures
        // the indirect cascade flow ch0 -> ch2 while reverse flows remain near zero.
        let n = 2000;
        let mut rng = DeterministicRng::new(55);
        let mut c0 = vec![0.0; n];
        let mut c1 = vec![0.0; n];
        let mut c2 = vec![0.0; n];
        for t in 2..n {
            c0[t] = 0.5 * c0[t - 1] - 0.2 * c0[t - 2] + rng.next_gaussian();
            c1[t] = 0.4 * c1[t - 1] + 0.75 * c0[t - 1] + 0.35 * rng.next_gaussian();
            c2[t] = 0.4 * c2[t - 1] + 0.75 * c1[t - 1] + 0.35 * rng.next_gaussian();
        }

        let res = compute_dtf(&[c0, c1, c2], 128.0, 2, 65).unwrap();
        let mean_spec = |src: usize, dst: usize| -> f64 {
            let s = res.directed_spectrum(src, dst).unwrap();
            s.iter().sum::<f64>() / s.len() as f64
        };

        assert!(mean_spec(0, 1) > 0.45);
        assert!(mean_spec(1, 2) > 0.40);
        // Cascade flow ch0 -> ch2 should be clearly detectable by DTF
        assert!(mean_spec(0, 2) > 0.25, "expected cascade ch0->ch2 > 0.25, got {}", mean_spec(0, 2));
        // Reverse flow ch2 -> ch0 should be near zero
        assert!(mean_spec(2, 0) < 0.08, "expected reverse ch2->ch0 < 0.08, got {}", mean_spec(2, 0));
    }
}
