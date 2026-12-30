//! Detrended Fluctuation Analysis (DFA) for fractal scaling exponents (`alpha1`, `alpha2`).

use crate::error::{BiosignalError, Result};
use crate::normalize::remove_mean;
use crate::signal::validate_finite;

/// DFA scaling exponents for short-term (`alpha1`: 4–16 beats) and long-term (`alpha2`: 16–64 beats) correlations.
#[derive(Debug, Clone, PartialEq)]
pub struct DfaHrv {
    /// Short-range fractal scaling exponent (`n = 4..=16`).
    pub alpha1: f64,
    /// Long-range fractal scaling exponent (`n = 16..=64`), present when enough beats exist.
    pub alpha2: Option<f64>,
}

/// Computes linear least-squares detrended residual sum of squares for a segment `seg`.
fn linear_detrend_sse(seg: &[f64]) -> f64 {
    let n = seg.len() as f64;
    let mean_x = 0.5 * (n - 1.0);
    let mean_y = seg.iter().sum::<f64>() / n;

    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &y) in seg.iter().enumerate() {
        let dx = i as f64 - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }
    let slope = if den > 1e-15 { num / den } else { 0.0 };
    let intercept = mean_y - slope * mean_x;

    let mut sse = 0.0;
    for (i, &y) in seg.iter().enumerate() {
        let fit = intercept + slope * (i as f64);
        let r = y - fit;
        sse += r * r;
    }
    sse
}

/// Fits the ordinary least-squares slope of `y` against `x`.
fn ols_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        num += dx * (y - my);
        den += dx * dx;
    }
    if den > 1e-15 {
        num / den
    } else {
        0.0
    }
}

/// Computes the DFA scaling exponent `alpha` across the given box sizes `scales`.
///
/// Each scale must be `>= 4` and `<= samples.len() / 2`, with at least 2 distinct valid scales.
pub fn dfa_alpha(samples: &[f64], scales: &[usize]) -> Result<f64> {
    if samples.len() < 8 {
        return Err(BiosignalError::InsufficientSamples {
            required: 8,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let valid_scales: Vec<usize> = scales
        .iter()
        .copied()
        .filter(|&s| s >= 4 && s <= samples.len() / 2)
        .collect();
    if valid_scales.len() < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "scales",
            reason: "at least 2 scales within [4, samples.len() / 2] are required",
        });
    }

    let centered = remove_mean(samples)?;
    let mut profile = Vec::with_capacity(centered.len());
    let mut acc = 0.0;
    for &x in &centered {
        acc += x;
        profile.push(acc);
    }

    let n_total = profile.len();
    let mut log_scales = Vec::with_capacity(valid_scales.len());
    let mut log_flucts = Vec::with_capacity(valid_scales.len());

    for &box_size in &valid_scales {
        let n_boxes = n_total / box_size;
        let mut total_sse = 0.0;
        let mut count = 0usize;

        // Forward non-overlapping boxes
        for b in 0..n_boxes {
            let start = b * box_size;
            total_sse += linear_detrend_sse(&profile[start..start + box_size]);
            count += box_size;
        }
        // Backward non-overlapping boxes to include trailing samples symmetrically
        for b in 0..n_boxes {
            let end = n_total - b * box_size;
            let start = end - box_size;
            total_sse += linear_detrend_sse(&profile[start..end]);
            count += box_size;
        }

        let f_n = (total_sse / count as f64).sqrt();
        if f_n > 1e-15 {
            log_scales.push((box_size as f64).ln());
            log_flucts.push(f_n.ln());
        }
    }

    if log_scales.len() < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "samples",
            reason: "fluctuation function vanished across scales (signal may be constant)",
        });
    }

    Ok(ols_slope(&log_scales, &log_flucts))
}

/// Computes HRV DFA `alpha1` (`4..=16`) and optional `alpha2` (`16..=64`) exponents.
pub fn compute_dfa_hrv(rr_ms: &[f64]) -> Result<DfaHrv> {
    if rr_ms.len() < 32 {
        return Err(BiosignalError::InsufficientSamples {
            required: 32,
            actual: rr_ms.len(),
        });
    }
    let short_scales: Vec<usize> = (4..=16).collect();
    let alpha1 = dfa_alpha(rr_ms, &short_scales)?;

    let alpha2 = if rr_ms.len() >= 128 {
        let long_scales: Vec<usize> = (16..=64).step_by(4).collect();
        Some(dfa_alpha(rr_ms, &long_scales)?)
    } else {
        None
    };

    Ok(DfaHrv { alpha1, alpha2 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::gaussian_noise;

    #[test]
    fn dfa_distinguishes_white_noise_from_brownian_walk() {
        let noise = gaussian_noise(1.0, 4.0, 256.0, 101).unwrap();
        let scales: Vec<usize> = (4..=32).step_by(2).collect();

        // White noise theoretical alpha ~ 0.5
        let alpha_white = dfa_alpha(noise.samples(), &scales).unwrap();
        assert!(
            (alpha_white - 0.5).abs() < 0.12,
            "expected white noise alpha ~0.5, got {alpha_white}"
        );

        // Brownian motion (cumulative sum of white noise) theoretical alpha ~ 1.5
        let mut walk = Vec::with_capacity(noise.len());
        let mut sum = 0.0;
        for &x in noise.samples() {
            sum += x;
            walk.push(sum);
        }
        let alpha_brown = dfa_alpha(&walk, &scales).unwrap();
        assert!(
            (alpha_brown - 1.5).abs() < 0.15,
            "expected Brownian walk alpha ~1.5, got {alpha_brown}"
        );
    }

    #[test]
    fn compute_dfa_hrv_computes_both_alpha1_and_alpha2_for_long_series() {
        let noise = gaussian_noise(20.0, 2.0, 100.0, 55).unwrap();
        let rr: Vec<f64> = noise.samples().iter().map(|&x| 850.0 + x).collect();
        let dfa = compute_dfa_hrv(&rr).unwrap();
        assert!(dfa.alpha1.is_finite());
        assert!(dfa.alpha2.is_some());
    }
}
