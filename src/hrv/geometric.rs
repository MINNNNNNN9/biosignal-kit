//! Geometric HRV metrics: HRV Triangular Index (HTI) and TINN (Task Force, 1996).

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Standard Task Force (1996) RR histogram bin width: `1 / 128 s = 7.8125 ms`.
pub const STANDARD_BIN_WIDTH_MS: f64 = 1000.0 / 128.0;

/// Geometric HRV indices derived from the discrete RR interval density histogram.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometricHrv {
    /// HRV Triangular Index: total number of NN intervals divided by modal bin height.
    pub triangular_index: f64,
    /// Triangular Interpolation of NN interval histogram (baseline width `M - N` in ms).
    pub tinn_ms: f64,
    /// Modal RR bin center (ms).
    pub mode_ms: f64,
}

/// Computes geometric HRV indices using the specified histogram bin width (default `7.8125 ms`).
pub fn compute_geometric_hrv(rr_ms: &[f64], bin_width_ms: f64) -> Result<GeometricHrv> {
    if rr_ms.len() < 10 {
        return Err(BiosignalError::InsufficientSamples {
            required: 10,
            actual: rr_ms.len(),
        });
    }
    validate_finite(rr_ms)?;
    if rr_ms.iter().any(|&x| x <= 0.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "rr_ms",
            reason: "all RR/NN intervals must be strictly positive (ms)",
        });
    }
    if !bin_width_ms.is_finite() || bin_width_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "bin_width_ms",
            reason: "must be finite and > 0.0",
        });
    }

    let min_rr = rr_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_rr = rr_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = max_rr - min_rr;

    let n_bins = ((span / bin_width_ms).floor() as usize) + 1;
    let mut counts = vec![0usize; n_bins];
    for &x in rr_ms {
        let idx = (((x - min_rr) / bin_width_ms).floor() as usize).min(n_bins - 1);
        counts[idx] += 1;
    }

    let (mode_idx, &max_count) = counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, c)| c)
        .unwrap();

    let triangular_index = rr_ms.len() as f64 / max_count as f64;
    let mode_ms = min_rr + (mode_idx as f64 + 0.5) * bin_width_ms;

    if n_bins < 3 {
        return Ok(GeometricHrv {
            triangular_index,
            tinn_ms: span,
            mode_ms,
        });
    }

    // Fit least-squares triangle with apex at (mode_idx, max_count) and base [n_idx, m_idx]
    // searching integer bin indices n_idx in 0..=mode_idx and m_idx in mode_idx..n_bins.
    let y_max = max_count as f64;
    let mut best_sse = f64::INFINITY;
    let mut best_width_bins = 0usize;

    for n_idx in 0..=mode_idx {
        for m_idx in mode_idx..n_bins {
            if m_idx == n_idx {
                continue;
            }
            let mut sse = 0.0;
            for (k, &c) in counts.iter().enumerate() {
                let tri = if k < n_idx || k > m_idx {
                    0.0
                } else if k == mode_idx {
                    y_max
                } else if k < mode_idx {
                    y_max * ((k - n_idx) as f64 / (mode_idx - n_idx) as f64)
                } else {
                    y_max * ((m_idx - k) as f64 / (m_idx - mode_idx) as f64)
                };
                let err = c as f64 - tri;
                sse += err * err;
            }
            if sse < best_sse {
                best_sse = sse;
                best_width_bins = m_idx - n_idx;
            }
        }
    }

    let tinn_ms = best_width_bins as f64 * bin_width_ms;

    Ok(GeometricHrv {
        triangular_index,
        tinn_ms,
        mode_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::gaussian_noise;

    #[test]
    fn higher_variability_rr_yields_larger_hti_and_tinn() {
        let low_var: Vec<f64> = gaussian_noise(8.0, 2.0, 100.0, 11)
            .unwrap()
            .samples()
            .iter()
            .map(|&x| 850.0 + x)
            .collect();
        let high_var: Vec<f64> = gaussian_noise(45.0, 2.0, 100.0, 11)
            .unwrap()
            .samples()
            .iter()
            .map(|&x| 850.0 + x)
            .collect();

        let g_low = compute_geometric_hrv(&low_var, STANDARD_BIN_WIDTH_MS).unwrap();
        let g_high = compute_geometric_hrv(&high_var, STANDARD_BIN_WIDTH_MS).unwrap();

        assert!(g_high.triangular_index > g_low.triangular_index * 2.0);
        assert!(g_high.tinn_ms > g_low.tinn_ms * 2.0);
        assert!((g_low.mode_ms - 850.0).abs() < 25.0);
    }

    #[test]
    fn constant_rr_yields_unit_triangular_index_and_zero_tinn() {
        let flat = vec![800.0; 20];
        let g = compute_geometric_hrv(&flat, STANDARD_BIN_WIDTH_MS).unwrap();
        assert!((g.triangular_index - 1.0).abs() < 1e-12);
        assert!((g.tinn_ms - 0.0).abs() < 1e-12);
    }
}
