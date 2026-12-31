//! Signal resampling primitives: linear and cubic Catmull-Rom interpolation.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate, Signal};

fn target_len(src_len: usize, src_rate: f64, dst_rate: f64) -> Result<usize> {
    validate_sample_rate(src_rate)?;
    validate_sample_rate(dst_rate)?;
    if src_len < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: src_len,
        });
    }
    let len = ((src_len as f64) * (dst_rate / src_rate)).round() as usize;
    if len < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "dst_rate",
            reason: "target sampling rate produces fewer than 2 samples",
        });
    }
    Ok(len)
}

/// Resamples a uniformly sampled slice from `src_rate` to `dst_rate` using linear interpolation.
pub fn resample_linear(samples: &[f64], src_rate: f64, dst_rate: f64) -> Result<Signal> {
    validate_finite(samples)?;
    let n_out = target_len(samples.len(), src_rate, dst_rate)?;
    let n_in = samples.len();
    let ratio = src_rate / dst_rate;

    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let pos = (i as f64 * ratio).min((n_in - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(n_in - 1);
        let frac = pos - lo as f64;
        out.push(samples[lo] * (1.0 - frac) + samples[hi] * frac);
    }

    Signal::new(out, dst_rate)
}

/// Resamples a uniformly sampled slice from `src_rate` to `dst_rate` using cubic Catmull-Rom interpolation.
pub fn resample_cubic(samples: &[f64], src_rate: f64, dst_rate: f64) -> Result<Signal> {
    validate_finite(samples)?;
    let n_out = target_len(samples.len(), src_rate, dst_rate)?;
    let n_in = samples.len();
    let ratio = src_rate / dst_rate;

    let mut out = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let pos = (i as f64 * ratio).min((n_in - 1) as f64);
        let i1 = pos.floor() as usize;
        let t = pos - i1 as f64;

        let p0 = samples[i1.saturating_sub(1)];
        let p1 = samples[i1];
        let p2 = samples[(i1 + 1).min(n_in - 1)];
        let p3 = samples[(i1 + 2).min(n_in - 1)];

        let t2 = t * t;
        let t3 = t2 * t;
        let val = 0.5
            * ((2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
        out.push(val);
    }

    Signal::new(out, dst_rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    use crate::synth::sine_wave;

    #[test]
    fn cubic_resampling_preserves_smooth_sine_more_accurately_than_linear() {
        let src = sine_wave(3.0, 1.0, 0.0, 2.0, 50.0).unwrap();
        let lin = resample_linear(src.samples(), 50.0, 200.0).unwrap();
        let cub = resample_cubic(src.samples(), 50.0, 200.0).unwrap();
        assert_eq!(lin.len(), 400);
        assert_eq!(cub.len(), 400);

        // Compare interior samples against exact ground-truth sin(2*pi*3*t)
        let mut err_lin = 0.0;
        let mut err_cub = 0.0;
        for i in 20..380 {
            let t = i as f64 / 200.0;
            let truth = (TAU * 3.0 * t).sin();
            err_lin += (lin.samples()[i] - truth).abs();
            err_cub += (cub.samples()[i] - truth).abs();
        }
        assert!(
            err_cub < err_lin * 0.25,
            "expected cubic error ({err_cub}) << linear error ({err_lin})"
        );
    }

    #[test]
    fn rejects_invalid_rates_or_short_signal() {
        assert!(resample_linear(&[1.0], 100.0, 200.0).is_err());
        assert!(resample_cubic(&[1.0, 2.0, 3.0], 0.0, 100.0).is_err());
    }
}
