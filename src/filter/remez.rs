//! Parks-McClellan (Remez exchange) optimal equiripple Type-I linear-phase FIR filter design.

use std::f64::consts::{PI, TAU};

use crate::error::{BiosignalError, Result};
use crate::filter::FirFilter;
use crate::signal::validate_sample_rate;

/// Frequency band specification for Parks-McClellan / Remez equiripple FIR design.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RemezBand {
    /// Lower band edge in Hz (`0.0 <= low_hz < high_hz <= sample_rate / 2`).
    pub low_hz: f64,
    /// Upper band edge in Hz.
    pub high_hz: f64,
    /// Desired amplitude response in this band (e.g., `1.0` for passband, `0.0` for stopband).
    pub desired: f64,
    /// Positive relative error weight in this band.
    pub weight: f64,
}

fn validate_remez_inputs(
    num_taps: usize,
    sample_rate: f64,
    bands: &[RemezBand],
) -> Result<()> {
    if num_taps < 3 || num_taps % 2 == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "num_taps",
            reason: "Type-I Remez FIR requires an odd number of taps >= 3",
        });
    }
    validate_sample_rate(sample_rate)?;
    if bands.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "bands",
            reason: "at least one frequency band is required",
        });
    }
    let nyquist = sample_rate * 0.5;
    let mut prev_high = -1.0_f64;
    for b in bands {
        if !b.low_hz.is_finite()
            || !b.high_hz.is_finite()
            || !b.desired.is_finite()
            || !b.weight.is_finite()
        {
            return Err(BiosignalError::InvalidParameter {
                name: "bands",
                reason: "band parameters must be finite",
            });
        }
        if b.low_hz < 0.0 || b.high_hz > nyquist + 1e-12 || b.low_hz >= b.high_hz {
            return Err(BiosignalError::InvalidParameter {
                name: "bands",
                reason: "each band must satisfy 0.0 <= low_hz < high_hz <= Nyquist",
            });
        }
        if b.low_hz <= prev_high {
            return Err(BiosignalError::InvalidParameter {
                name: "bands",
                reason: "bands must be strictly ordered and separated by transition regions",
            });
        }
        if b.weight <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "weight",
                reason: "band weight must be strictly positive",
            });
        }
        prev_high = b.high_hz;
    }
    Ok(())
}

/// Evaluates the Lagrange interpolant in barycentric form at `x` given nodes `xk`, weights `bk`, and values `yk`.
fn barycentric_eval(x: f64, xk: &[f64], bk: &[f64], yk: &[f64]) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for ((&xi, &bi), &yi) in xk.iter().zip(bk.iter()).zip(yk.iter()) {
        let diff = x - xi;
        if diff.abs() < 1e-14 {
            return yi;
        }
        let w = bi / diff;
        num += w * yi;
        den += w;
    }
    num / den
}

/// Computes normalized barycentric weights `b_k = prod_{j != k} 1 / (x_k - x_j)` for nodes `xk`.
fn barycentric_weights(xk: &[f64]) -> Vec<f64> {
    let m = xk.len();
    let mut bk = vec![1.0; m];
    // Use log-scale normalization to prevent overflow/underflow for larger filter orders.
    let mut log_mag = vec![0.0; m];
    let mut sign = vec![1.0; m];
    for k in 0..m {
        let mut lm = 0.0;
        let mut s = 1.0;
        for j in 0..m {
            if j != k {
                let d = xk[k] - xk[j];
                if d < 0.0 {
                    s = -s;
                }
                lm -= d.abs().max(1e-300).ln();
            }
        }
        log_mag[k] = lm;
        sign[k] = s;
    }
    let max_lm = log_mag
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    for k in 0..m {
        bk[k] = sign[k] * (log_mag[k] - max_lm).exp();
    }
    bk
}

/// Designs an optimal equiripple Type-I linear-phase [`FirFilter`] using the Parks-McClellan
/// (Remez exchange) algorithm.
pub fn design_remez_fir(
    num_taps: usize,
    sample_rate: f64,
    bands: &[RemezBand],
) -> Result<FirFilter> {
    validate_remez_inputs(num_taps, sample_rate, bands)?;

    let half_order = (num_taps - 1) / 2; // M
    let r = half_order + 1; // number of cosine basis terms
    let n_ext = r + 1; // number of extremal frequencies (alternation theorem)

    // Build dense normalized frequency grid f in [0, 0.5] across all bands.
    let total_bw: f64 = bands
        .iter()
        .map(|b| (b.high_hz - b.low_hz) / sample_rate)
        .sum();
    let target_grid = (16 * r).max(128);

    let mut grid_f = Vec::with_capacity(target_grid + bands.len() * 2);
    let mut grid_d = Vec::with_capacity(target_grid + bands.len() * 2);
    let mut grid_w = Vec::with_capacity(target_grid + bands.len() * 2);

    for b in bands {
        let f_lo = (b.low_hz / sample_rate).clamp(0.0, 0.5);
        let f_hi = (b.high_hz / sample_rate).clamp(0.0, 0.5);
        let bw = f_hi - f_lo;
        let pts = ((bw / total_bw) * target_grid as f64).round().max(8.0) as usize;
        for i in 0..=pts {
            let f = f_lo + bw * (i as f64 / pts as f64);
            grid_f.push(f);
            grid_d.push(b.desired);
            grid_w.push(b.weight);
        }
    }

    let n_grid = grid_f.len();
    if n_grid < n_ext {
        return Err(BiosignalError::InvalidParameter {
            name: "num_taps",
            reason: "frequency grid has fewer points than required extremal frequencies",
        });
    }
    let grid_x: Vec<f64> = grid_f.iter().map(|&f| (TAU * f).cos()).collect();

    // Initialize extremal indices uniformly across the grid.
    let mut ext_idx: Vec<usize> = (0..n_ext)
        .map(|k| (k * (n_grid - 1)) / (n_ext - 1))
        .collect();

    let mut xk_interp = vec![0.0; r];
    let mut bk_interp = vec![0.0; r];
    let mut yk_interp = vec![0.0; r];

    for _iter in 0..64 {
        let x_ext: Vec<f64> = ext_idx.iter().map(|&idx| grid_x[idx]).collect();
        let b_ext = barycentric_weights(&x_ext);

        let mut num = 0.0;
        let mut den = 0.0;
        for (k, (&idx, &bk)) in ext_idx.iter().zip(b_ext.iter()).enumerate() {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            num += bk * grid_d[idx];
            den += sign * bk / grid_w[idx];
        }
        let delta = if den.abs() > 1e-30 { num / den } else { 0.0 };

        // Construct degree-(r-1) cosine polynomial interpolant on the first r extremal points.
        for k in 0..r {
            let idx = ext_idx[k];
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            xk_interp[k] = grid_x[idx];
            yk_interp[k] = grid_d[idx] - sign * delta / grid_w[idx];
        }
        bk_interp = barycentric_weights(&xk_interp);

        // Compute weighted error E(f) = W(f) * (D(f) - P(cos(2*pi*f))) on the dense grid.
        let mut err = vec![0.0; n_grid];
        let mut max_abs_err = 0.0_f64;
        for i in 0..n_grid {
            let p_val = barycentric_eval(grid_x[i], &xk_interp, &bk_interp, &yk_interp);
            let e = grid_w[i] * (grid_d[i] - p_val);
            err[i] = e;
            if e.abs() > max_abs_err {
                max_abs_err = e.abs();
            }
        }

        // Collect all local extrema of E(f) on the grid.
        let mut candidates: Vec<usize> = Vec::new();
        for i in 0..n_grid {
            let is_max = (i == 0 || err[i] >= err[i - 1]) && (i + 1 == n_grid || err[i] >= err[i + 1]);
            let is_min = (i == 0 || err[i] <= err[i - 1]) && (i + 1 == n_grid || err[i] <= err[i + 1]);
            if (is_max && err[i] > 0.0) || (is_min && err[i] < 0.0) {
                candidates.push(i);
            }
        }

        // Merge consecutive candidates with the same sign, keeping the larger magnitude.
        let mut alt: Vec<usize> = Vec::with_capacity(candidates.len());
        for idx in candidates {
            if let Some(&last) = alt.last() {
                if err[last].signum() == err[idx].signum() {
                    if err[idx].abs() > err[last].abs() {
                        *alt.last_mut().unwrap() = idx;
                    }
                    continue;
                }
            }
            alt.push(idx);
        }

        // Trim superfluous extrema down to n_ext while preserving alternation.
        while alt.len() > n_ext {
            let first_abs = err[alt[0]].abs();
            let last_abs = err[*alt.last().unwrap()].abs();
            if alt.len() == n_ext + 1 {
                if first_abs < last_abs {
                    alt.remove(0);
                } else {
                    alt.pop();
                }
            } else {
                // Find smallest interior pair or endpoint.
                let mut min_i = 0usize;
                let mut min_v = first_abs.min(last_abs);
                for i in 1..(alt.len() - 1) {
                    let v = err[alt[i]].abs();
                    if v < min_v {
                        min_v = v;
                        min_i = i;
                    }
                }
                if min_i == 0 {
                    if first_abs <= last_abs {
                        alt.remove(0);
                    } else {
                        alt.pop();
                    }
                } else {
                    alt.remove(min_i);
                    // Re-merge adjacent same-sign extrema if created.
                    let mut merged: Vec<usize> = Vec::with_capacity(alt.len());
                    for idx in alt {
                        if let Some(&last) = merged.last() {
                            if err[last].signum() == err[idx].signum() {
                                if err[idx].abs() > err[last].abs() {
                                    *merged.last_mut().unwrap() = idx;
                                }
                                continue;
                            }
                        }
                        merged.push(idx);
                    }
                    alt = merged;
                }
            }
        }

        if alt.len() != n_ext {
            break;
        }

        let converged = alt == ext_idx
            || (max_abs_err > 1e-12 && (max_abs_err - delta.abs()).abs() / max_abs_err < 1e-6);
        ext_idx = alt;
        if converged {
            break;
        }
    }

    // Recover symmetric Type-I FIR taps via Type-I DCT of P(cos(pi * k / M)) for k = 0..=M.
    let m = half_order;
    let mut p_samples = Vec::with_capacity(m + 1);
    for k in 0..=m {
        let x = (PI * k as f64 / m as f64).cos();
        p_samples.push(barycentric_eval(x, &xk_interp, &bk_interp, &yk_interp));
    }

    // a[j] = (2/M) * [0.5*P(0) + sum_{k=1}^{M-1} P(k)*cos(pi*j*k/M) + 0.5*P(M)*(-1)^j]
    // where P(w) = a[0]/2 + sum_{j=1}^{M} a[j] * cos(j*w), except a[M] also gets factor 0.5.
    let mut taps = vec![0.0; num_taps];
    for j in 0..=m {
        let mut sum = 0.5 * p_samples[0];
        for (k, &pk) in p_samples.iter().enumerate().take(m).skip(1) {
            sum += pk * (PI * (j * k) as f64 / m as f64).cos();
        }
        let end_sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        sum += 0.5 * p_samples[m] * end_sign;
        let coeff = (2.0 / m as f64) * sum;

        if j == 0 {
            taps[m] = 0.5 * coeff;
        } else {
            let h_val = if j == m { 0.25 * coeff } else { 0.5 * coeff };
            taps[m - j] = h_val;
            taps[m + j] = h_val;
        }
    }

    FirFilter::from_taps(taps)
}

/// Convenience helper: designs an equiripple Type-I low-pass [`FirFilter`].
pub fn remez_lowpass(
    num_taps: usize,
    passband_hz: f64,
    stopband_hz: f64,
    sample_rate: f64,
    pass_weight: f64,
    stop_weight: f64,
) -> Result<FirFilter> {
    let nyquist = sample_rate * 0.5;
    let bands = [
        RemezBand {
            low_hz: 0.0,
            high_hz: passband_hz,
            desired: 1.0,
            weight: pass_weight,
        },
        RemezBand {
            low_hz: stopband_hz,
            high_hz: nyquist,
            desired: 0.0,
            weight: stop_weight,
        },
    ];
    design_remez_fir(num_taps, sample_rate, &bands)
}

/// Convenience helper: designs an equiripple Type-I high-pass [`FirFilter`].
pub fn remez_highpass(
    num_taps: usize,
    stopband_hz: f64,
    passband_hz: f64,
    sample_rate: f64,
    stop_weight: f64,
    pass_weight: f64,
) -> Result<FirFilter> {
    let nyquist = sample_rate * 0.5;
    let bands = [
        RemezBand {
            low_hz: 0.0,
            high_hz: stopband_hz,
            desired: 0.0,
            weight: stop_weight,
        },
        RemezBand {
            low_hz: passband_hz,
            high_hz: nyquist,
            desired: 1.0,
            weight: pass_weight,
        },
    ];
    design_remez_fir(num_taps, sample_rate, &bands)
}

/// Convenience helper: designs an equiripple Type-I band-pass [`FirFilter`].
#[allow(clippy::too_many_arguments)]
pub fn remez_bandpass(
    num_taps: usize,
    stop1_hz: f64,
    pass1_hz: f64,
    pass2_hz: f64,
    stop2_hz: f64,
    sample_rate: f64,
    stop_weight: f64,
    pass_weight: f64,
) -> Result<FirFilter> {
    let nyquist = sample_rate * 0.5;
    let bands = [
        RemezBand {
            low_hz: 0.0,
            high_hz: stop1_hz,
            desired: 0.0,
            weight: stop_weight,
        },
        RemezBand {
            low_hz: pass1_hz,
            high_hz: pass2_hz,
            desired: 1.0,
            weight: pass_weight,
        },
        RemezBand {
            low_hz: stop2_hz,
            high_hz: nyquist,
            desired: 0.0,
            weight: stop_weight,
        },
    ];
    design_remez_fir(num_taps, sample_rate, &bands)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mag_response(taps: &[f64], freq_hz: f64, fs: f64) -> f64 {
        let mut re = 0.0;
        let mut im = 0.0;
        let w = TAU * freq_hz / fs;
        for (n, &h) in taps.iter().enumerate() {
            let angle = w * n as f64;
            re += h * angle.cos();
            im -= h * angle.sin();
        }
        (re * re + im * im).sqrt()
    }

    #[test]
    fn remez_lowpass_achieves_symmetric_taps_and_strong_stopband_attenuation() {
        let fs = 250.0;
        let fir = remez_lowpass(51, 25.0, 40.0, fs, 1.0, 2.0).unwrap();
        let taps = fir.taps();
        assert_eq!(taps.len(), 51);

        // Exact Type-I symmetry
        for i in 0..25 {
            assert!((taps[i] - taps[50 - i]).abs() < 1e-12);
        }

        // Passband ripple check across [0, 25] Hz
        let mut max_pass_err = 0.0_f64;
        for k in 0..=50 {
            let f = 25.0 * k as f64 / 50.0;
            let err = (mag_response(taps, f, fs) - 1.0).abs();
            max_pass_err = max_pass_err.max(err);
        }
        assert!(
            max_pass_err < 0.03,
            "expected tight passband ripple < 0.03, got {max_pass_err}"
        );

        // Stopband attenuation check across [40, 125] Hz
        let mut max_stop = 0.0_f64;
        for k in 0..=100 {
            let f = 40.0 + 85.0 * k as f64 / 100.0;
            max_stop = max_stop.max(mag_response(taps, f, fs));
        }
        assert!(
            max_stop < 0.015,
            "expected strong stopband attenuation (< 0.015), got {max_stop}"
        );
    }

    #[test]
    fn remez_bandpass_and_highpass_meet_band_specs() {
        let fs = 200.0;
        let bp = remez_bandpass(61, 10.0, 20.0, 45.0, 55.0, fs, 1.0, 1.0).unwrap();
        assert!((mag_response(bp.taps(), 32.5, fs) - 1.0).abs() < 0.03);
        assert!(mag_response(bp.taps(), 5.0, fs) < 0.03);
        assert!(mag_response(bp.taps(), 75.0, fs) < 0.03);

        let hp = remez_highpass(41, 20.0, 35.0, fs, 1.0, 1.0).unwrap();
        assert!(mag_response(hp.taps(), 10.0, fs) < 0.03);
        assert!((mag_response(hp.taps(), 70.0, fs) - 1.0).abs() < 0.03);
    }

    #[test]
    fn rejects_invalid_remez_specs() {
        assert!(remez_lowpass(50, 20.0, 30.0, 200.0, 1.0, 1.0).is_err());
        assert!(remez_lowpass(51, 35.0, 30.0, 200.0, 1.0, 1.0).is_err());
        assert!(remez_lowpass(51, 20.0, 30.0, 200.0, 0.0, 1.0).is_err());
    }
}
