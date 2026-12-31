//! Empirical Mode Decomposition (EMD) via cubic-spline envelope sifting (Huang et al., 1998).

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Configuration for Empirical Mode Decomposition sifting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmdConfig {
    /// Maximum number of Intrinsic Mode Functions (IMFs) to extract (default `8`).
    pub max_imfs: usize,
    /// Maximum sifting iterations per IMF (default `100`).
    pub max_sift_iters: usize,
    /// Cauchy-type sifting stopping criterion `SD = sum((h_prev - h)^2) / sum(h_prev^2)` (default `0.05`).
    pub sift_sd_threshold: f64,
}

impl Default for EmdConfig {
    fn default() -> Self {
        Self {
            max_imfs: 8,
            max_sift_iters: 100,
            sift_sd_threshold: 0.05,
        }
    }
}

/// Output of Empirical Mode Decomposition: ordered IMFs (highest to lowest frequency) plus residual trend.
#[derive(Debug, Clone, PartialEq)]
pub struct EmdResult {
    /// Extracted Intrinsic Mode Functions from highest-frequency (`imfs[0]`) to lowest.
    pub imfs: Vec<Vec<f64>>,
    /// Monotonic or low-oscillation residual trend such that `sum(imfs) + residual == input`.
    pub residual: Vec<f64>,
}

impl EmdResult {
    /// Reconstructs the signal by summing all IMFs and the residual.
    pub fn reconstruct(&self) -> Vec<f64> {
        let mut out = self.residual.clone();
        for imf in &self.imfs {
            for (dst, &v) in out.iter_mut().zip(imf.iter()) {
                *dst += v;
            }
        }
        out
    }
}

fn find_extrema(x: &[f64]) -> (Vec<usize>, Vec<usize>) {
    let mut maxima = Vec::new();
    let mut minima = Vec::new();
    if x.len() < 3 {
        return (maxima, minima);
    }
    for i in 1..(x.len() - 1) {
        if x[i] > x[i - 1] && x[i] >= x[i + 1] {
            maxima.push(i);
        } else if x[i] < x[i - 1] && x[i] <= x[i + 1] {
            minima.push(i);
        }
    }
    (maxima, minima)
}

/// Natural cubic spline interpolation evaluated at integer grid points `0..n`.
fn eval_natural_cubic_spline(xs: &[f64], ys: &[f64], n: usize) -> Vec<f64> {
    let k = xs.len();
    if k == 0 {
        return vec![0.0; n];
    }
    if k == 1 {
        return vec![ys[0]; n];
    }
    if k == 2 {
        let dx = (xs[1] - xs[0]).max(1e-12);
        let slope = (ys[1] - ys[0]) / dx;
        return (0..n).map(|t| ys[0] + slope * (t as f64 - xs[0])).collect();
    }

    let m = k - 1;
    let mut h = vec![0.0; m];
    for i in 0..m {
        h[i] = (xs[i + 1] - xs[i]).max(1e-12);
    }

    // Solve tridiagonal system for second derivatives c[0..k] with natural boundary c[0] = c[k-1] = 0
    let mut alpha = vec![0.0; k];
    for i in 1..m {
        alpha[i] = 3.0 * ((ys[i + 1] - ys[i]) / h[i] - (ys[i] - ys[i - 1]) / h[i - 1]);
    }

    let mut l = vec![1.0; k];
    let mut mu = vec![0.0; k];
    let mut z = vec![0.0; k];
    for i in 1..m {
        l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
        if l[i].abs() < 1e-15 {
            l[i] = 1e-15;
        }
        mu[i] = h[i] / l[i];
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }

    let mut c = vec![0.0; k];
    let mut b = vec![0.0; m];
    let mut d = vec![0.0; m];
    for j in (0..m).rev() {
        c[j] = z[j] - mu[j] * c[j + 1];
        b[j] = (ys[j + 1] - ys[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
        d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
    }

    let mut out = vec![0.0; n];
    let mut seg = 0usize;
    for (t, slot) in out.iter_mut().enumerate() {
        let tf = t as f64;
        while seg + 1 < m && tf > xs[seg + 1] {
            seg += 1;
        }
        let dx = tf - xs[seg];
        *slot = ys[seg] + b[seg] * dx + c[seg] * dx * dx + d[seg] * dx * dx * dx;
    }
    out
}

fn build_envelope(x: &[f64], extrema: &[usize], is_upper: bool) -> Vec<f64> {
    let n = x.len();
    let mut xs = Vec::with_capacity(extrema.len() + 2);
    let mut ys = Vec::with_capacity(extrema.len() + 2);

    // Clamp endpoints smoothly so boundary values stay inside the envelope
    let left_y = if is_upper {
        x[0].max(x[extrema[0]])
    } else {
        x[0].min(x[extrema[0]])
    };
    xs.push(0.0);
    ys.push(left_y);

    for &idx in extrema {
        if idx > 0 && idx + 1 < n {
            xs.push(idx as f64);
            ys.push(x[idx]);
        }
    }

    let last_ext = *extrema.last().unwrap();
    let right_y = if is_upper {
        x[n - 1].max(x[last_ext])
    } else {
        x[n - 1].min(x[last_ext])
    };
    xs.push((n - 1) as f64);
    ys.push(right_y);

    eval_natural_cubic_spline(&xs, &ys, n)
}

/// Decomposes a non-stationary signal into Intrinsic Mode Functions (IMFs) and a residual trend.
pub fn empirical_mode_decomposition(samples: &[f64], config: &EmdConfig) -> Result<EmdResult> {
    if samples.len() < 8 {
        return Err(BiosignalError::InsufficientSamples {
            required: 8,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;
    if config.max_imfs == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "max_imfs",
            reason: "must be >= 1",
        });
    }
    if config.max_sift_iters == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "max_sift_iters",
            reason: "must be >= 1",
        });
    }
    if !config.sift_sd_threshold.is_finite() || config.sift_sd_threshold <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sift_sd_threshold",
            reason: "must be finite and > 0",
        });
    }

    let mut residual = samples.to_vec();
    let mut imfs = Vec::new();

    for _ in 0..config.max_imfs {
        let (maxima, minima) = find_extrema(&residual);
        if maxima.len() < 2 || minima.len() < 2 {
            break;
        }

        let mut h = residual.clone();
        for _ in 0..config.max_sift_iters {
            let (h_max, h_min) = find_extrema(&h);
            if h_max.len() < 2 || h_min.len() < 2 {
                break;
            }
            let upper = build_envelope(&h, &h_max, true);
            let lower = build_envelope(&h, &h_min, false);

            let mut next_h = Vec::with_capacity(h.len());
            let mut diff_sq = 0.0;
            let mut prev_sq = 0.0;
            for i in 0..h.len() {
                let m = 0.5 * (upper[i] + lower[i]);
                let nh = h[i] - m;
                diff_sq += m * m;
                prev_sq += h[i] * h[i];
                next_h.push(nh);
            }
            h = next_h;
            if prev_sq <= 1e-18 || (diff_sq / prev_sq) < config.sift_sd_threshold {
                break;
            }
        }

        for (r, &v) in residual.iter_mut().zip(h.iter()) {
            *r -= v;
        }
        imfs.push(h);
    }

    Ok(EmdResult { imfs, residual })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn emd_separates_fast_and_slow_components_with_exact_reconstruction() {
        let fs = 200.0;
        let n = 400; // 2.0 s
        let fast: Vec<f64> = (0..n).map(|i| (TAU * 15.0 * i as f64 / fs).sin()).collect();
        let slow: Vec<f64> = (0..n).map(|i| 0.8 * (TAU * 2.0 * i as f64 / fs).sin()).collect();
        let trend: Vec<f64> = (0..n).map(|i| 0.5 * (i as f64 / n as f64)).collect();
        let mixed: Vec<f64> = (0..n).map(|i| fast[i] + slow[i] + trend[i]).collect();

        let res = empirical_mode_decomposition(&mixed, &EmdConfig::default()).unwrap();
        assert!(res.imfs.len() >= 2, "expected >= 2 IMFs, got {}", res.imfs.len());

        // Exact additive reconstruction property: sum(imfs) + residual == mixed
        let rec = res.reconstruct();
        let max_err = mixed
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-12, "exact reconstruction failed: {max_err}");

        // IMF 0 should correlate strongly with the high-frequency 15 Hz component
        let inner = &res.imfs[0][40..360];
        let f_inner = &fast[40..360];
        let dot: f64 = inner.iter().zip(f_inner.iter()).map(|(a, b)| a * b).sum();
        let na = inner.iter().map(|a| a * a).sum::<f64>().sqrt();
        let nb = f_inner.iter().map(|b| b * b).sum::<f64>().sqrt();
        let corr = (dot / (na * nb)).abs();
        assert!(corr > 0.90, "expected IMF 0 to match 15 Hz component, corr={corr}");
    }

    #[test]
    fn rejects_invalid_emd_inputs() {
        assert!(empirical_mode_decomposition(&[1.0; 4], &EmdConfig::default()).is_err());
        assert!(empirical_mode_decomposition(
            &[1.0; 32],
            &EmdConfig {
                max_imfs: 0,
                ..EmdConfig::default()
            }
        )
        .is_err());
    }
}
