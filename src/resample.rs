//! Signal resampling primitives: linear, cubic Catmull-Rom, and anti-aliasing polyphase
//! multirate decimation, interpolation, and rational resampling.

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate, Signal};
use crate::window::{generate_window, WindowType};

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

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

fn sinc_norm(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Designs a Blackman-windowed low-pass prototype FIR with normalized cutoff `fc` in `(0, 0.5)`.
fn design_polyphase_prototype(num_taps: usize, fc_norm: f64, dc_gain: f64) -> Result<Vec<f64>> {
    let win = generate_window(WindowType::Blackman, num_taps)?;
    let center = (num_taps - 1) as f64 * 0.5;
    let mut taps: Vec<f64> = (0..num_taps)
        .map(|n| {
            let m = n as f64 - center;
            2.0 * fc_norm * sinc_norm(2.0 * fc_norm * m) * win[n]
        })
        .collect();
    let sum: f64 = taps.iter().sum();
    if sum.abs() > 1e-15 {
        let scale = dc_gain / sum;
        for h in &mut taps {
            *h *= scale;
        }
    }
    Ok(taps)
}

/// Decimates `samples` by an integer factor `down` using an anti-aliasing polyphase FIR filter
/// with zero-phase (group-delay compensated) alignment and edge clamping.
///
/// The prototype low-pass filter has cutoff at `0.45 / down` of the input sample rate
/// (90% of the new Nyquist frequency) and uses `taps_per_phase * down + 1` taps.
pub fn polyphase_decimate(
    samples: &[f64],
    sample_rate: f64,
    down: usize,
    taps_per_phase: usize,
) -> Result<Signal> {
    validate_sample_rate(sample_rate)?;
    validate_finite(samples)?;
    if down == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "down",
            reason: "decimation factor must be >= 1",
        });
    }
    if taps_per_phase < 4 {
        return Err(BiosignalError::InvalidParameter {
            name: "taps_per_phase",
            reason: "taps_per_phase must be >= 4 for effective anti-aliasing",
        });
    }
    if samples.len() < down * 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: down * 2,
            actual: samples.len(),
        });
    }
    if down == 1 {
        return Signal::new(samples.to_vec(), sample_rate);
    }

    let num_taps = (taps_per_phase * down) | 1;
    let fc_norm = 0.45 / down as f64;
    let proto = design_polyphase_prototype(num_taps, fc_norm, 1.0)?;

    // Decompose prototype into `down` polyphase branches: branch[p][k] = proto[k * down + p].
    let mut branches: Vec<Vec<f64>> = (0..down).map(|_| Vec::new()).collect();
    for (idx, &h) in proto.iter().enumerate() {
        branches[idx % down].push(h);
    }

    let half = (num_taps / 2) as isize;
    let last = (samples.len() - 1) as isize;
    let n_out = samples.len().div_ceil(down);
    let mut out = Vec::with_capacity(n_out);

    for m in 0..n_out {
        let center_in = (m * down) as isize + half;
        let mut acc = 0.0;
        for (p, branch) in branches.iter().enumerate() {
            for (k, &h) in branch.iter().enumerate() {
                let in_idx = (center_in - (k * down + p) as isize).clamp(0, last) as usize;
                acc += h * samples[in_idx];
            }
        }
        out.push(acc);
    }

    Signal::new(out, sample_rate / down as f64)
}

/// Interpolates `samples` by an integer factor `up` using an anti-imaging polyphase FIR filter
/// with group-delay compensation and edge clamping.
pub fn polyphase_interpolate(
    samples: &[f64],
    sample_rate: f64,
    up: usize,
    taps_per_phase: usize,
) -> Result<Signal> {
    validate_sample_rate(sample_rate)?;
    validate_finite(samples)?;
    if up == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "up",
            reason: "interpolation factor must be >= 1",
        });
    }
    if taps_per_phase < 4 {
        return Err(BiosignalError::InvalidParameter {
            name: "taps_per_phase",
            reason: "taps_per_phase must be >= 4 for effective anti-imaging",
        });
    }
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }
    if up == 1 {
        return Signal::new(samples.to_vec(), sample_rate);
    }

    let num_taps = (taps_per_phase * up) | 1;
    let fc_norm = 0.45 / up as f64;
    // Gain = up so each polyphase branch sums to ~1.0 (compensating 1/up zero-stuffing energy).
    let proto = design_polyphase_prototype(num_taps, fc_norm, up as f64)?;

    let half = (num_taps / 2) as isize;
    let n_in = samples.len();
    let last_in = (n_in - 1) as isize;
    let n_out = n_in * up;
    let mut out = Vec::with_capacity(n_out);

    for m in 0..n_out {
        // Output sample m corresponds to upsampled index `u = m + half`.
        // Non-zero upsampled inputs lie at `k * up`, so filter tap index is `tap = u - k * up`.
        let u = m as isize + half;
        let p = u.rem_euclid(up as isize) as usize;
        let mut acc = 0.0;
        let mut tap = p;
        while tap < num_taps {
            let k = (u - tap as isize) / up as isize;
            let clamped_k = k.clamp(0, last_in) as usize;
            acc += proto[tap] * samples[clamped_k];
            tap += up;
        }
        out.push(acc);
    }

    Signal::new(out, sample_rate * up as f64)
}

/// Performs rational polyphase resampling by exact ratio `up / down` with joint anti-aliasing
/// and anti-imaging FIR filtering.
///
/// The ratio `up / down` is automatically reduced by its greatest common divisor.
/// For example, converting MIT-BIH ECG from `360 Hz` to `250 Hz` uses `up = 25, down = 36`.
pub fn polyphase_resample(
    samples: &[f64],
    sample_rate: f64,
    up: usize,
    down: usize,
    taps_per_phase: usize,
) -> Result<Signal> {
    validate_sample_rate(sample_rate)?;
    validate_finite(samples)?;
    if up == 0 || down == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "up/down",
            reason: "both up and down factors must be >= 1",
        });
    }
    if taps_per_phase < 4 {
        return Err(BiosignalError::InvalidParameter {
            name: "taps_per_phase",
            reason: "taps_per_phase must be >= 4",
        });
    }
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }

    let g = gcd(up, down);
    let l = up / g;
    let m_down = down / g;
    if l == 1 && m_down == 1 {
        return Signal::new(samples.to_vec(), sample_rate);
    }
    if l == 1 {
        return polyphase_decimate(samples, sample_rate, m_down, taps_per_phase);
    }
    if m_down == 1 {
        return polyphase_interpolate(samples, sample_rate, l, taps_per_phase);
    }

    let max_rate = l.max(m_down);
    let num_taps = (taps_per_phase * max_rate) | 1;
    let fc_norm = 0.45 / max_rate as f64;
    let proto = design_polyphase_prototype(num_taps, fc_norm, l as f64)?;

    let half = (num_taps / 2) as isize;
    let n_in = samples.len();
    let last_in = (n_in - 1) as isize;
    let n_out = (n_in * l).div_ceil(m_down);
    if n_out < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: (2 * m_down).div_ceil(l),
            actual: n_in,
        });
    }

    let mut out = Vec::with_capacity(n_out);
    for out_idx in 0..n_out {
        let u = (out_idx * m_down) as isize + half;
        let p = u.rem_euclid(l as isize) as usize;
        let mut acc = 0.0;
        let mut tap = p;
        while tap < num_taps {
            let k = (u - tap as isize) / l as isize;
            let clamped_k = k.clamp(0, last_in) as usize;
            acc += proto[tap] * samples[clamped_k];
            tap += l;
        }
        out.push(acc);
    }

    let dst_rate = sample_rate * (l as f64) / (m_down as f64);
    Signal::new(out, dst_rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    use crate::stats::rms;
    use crate::synth::sine_wave;

    #[test]
    fn cubic_resampling_preserves_smooth_sine_more_accurately_than_linear() {
        let src = sine_wave(3.0, 1.0, 0.0, 2.0, 50.0).unwrap();
        let lin = resample_linear(src.samples(), 50.0, 200.0).unwrap();
        let cub = resample_cubic(src.samples(), 50.0, 200.0).unwrap();
        assert_eq!(lin.len(), 400);
        assert_eq!(cub.len(), 400);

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
    fn polyphase_decimate_suppresses_aliasing_and_preserves_inband_signal() {
        let fs = 400.0;
        let n = 1600;
        // 10 Hz in-band + 90 Hz out-of-band (above new 50 Hz Nyquist after decimation by 4)
        let mixed: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (TAU * 10.0 * t).sin() + 0.8 * (TAU * 90.0 * t).sin()
            })
            .collect();

        let dec = polyphase_decimate(&mixed, fs, 4, 16).unwrap();
        assert!((dec.sample_rate() - 100.0).abs() < 1e-12);
        assert_eq!(dec.len(), 400);

        let err: Vec<f64> = (40..360)
            .map(|i| {
                let t = i as f64 / 100.0;
                dec.samples()[i] - (TAU * 10.0 * t).sin()
            })
            .collect();
        let err_rms = rms(&err).unwrap();
        assert!(
            err_rms < 0.02,
            "expected anti-aliased decimation error < 0.02, got {err_rms}"
        );
    }

    #[test]
    fn polyphase_interpolate_and_rational_resample_preserve_waveform() {
        let src = sine_wave(5.0, 1.0, 0.0, 2.0, 100.0).unwrap();
        let up = polyphase_interpolate(src.samples(), 100.0, 3, 12).unwrap();
        assert!((up.sample_rate() - 300.0).abs() < 1e-12);
        assert_eq!(up.len(), 600);
        let up_err: Vec<f64> = (60..540)
            .map(|i| {
                let t = i as f64 / 300.0;
                up.samples()[i] - (TAU * 5.0 * t).sin()
            })
            .collect();
        assert!(rms(&up_err).unwrap() < 0.02);

        // Rational resampling: 360 Hz (MIT-BIH) -> 250 Hz (ratio 25/36)
        let ecg_band = sine_wave(12.0, 1.0, 0.0, 2.0, 360.0).unwrap();
        let res = polyphase_resample(ecg_band.samples(), 360.0, 250, 360, 12).unwrap();
        assert!((res.sample_rate() - 250.0).abs() < 1e-9);
        assert_eq!(res.len(), 500);
        let res_err: Vec<f64> = (50..450)
            .map(|i| {
                let t = i as f64 / 250.0;
                res.samples()[i] - (TAU * 12.0 * t).sin()
            })
            .collect();
        assert!(rms(&res_err).unwrap() < 0.02);
    }

    #[test]
    fn rejects_invalid_rates_or_short_signal() {
        assert!(resample_linear(&[1.0], 100.0, 200.0).is_err());
        assert!(resample_cubic(&[1.0, 2.0, 3.0], 0.0, 100.0).is_err());
        assert!(polyphase_decimate(&[1.0; 10], 100.0, 0, 8).is_err());
        assert!(polyphase_interpolate(&[1.0; 10], 100.0, 2, 2).is_err());
        assert!(polyphase_resample(&[1.0; 10], 100.0, 0, 2, 8).is_err());
    }
}
