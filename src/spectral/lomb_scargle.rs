//! Lomb-Scargle periodogram for unevenly sampled physiological time series (e.g., RR intervals).

use std::f64::consts::TAU;

use crate::error::{BiosignalError, Result};
use crate::normalize::remove_mean;
use crate::signal::validate_finite;
use crate::spectral::PsdEstimate;

/// Computes the Lomb-Scargle Power Spectral Density estimate (`unit^2 / Hz`) on unevenly sampled
/// `(times_sec, values)` evaluated at `freqs_hz`.
///
/// The time-shift `tau` ensures phase invariance under arbitrary translations of `times_sec`.
/// Scaling follows `PSD(f) = (T / N) * P_unnormalized(f)` so integrating PSD over frequency
/// approximates signal variance.
pub fn lomb_scargle(
    times_sec: &[f64],
    values: &[f64],
    freqs_hz: &[f64],
) -> Result<PsdEstimate> {
    if times_sec.len() != values.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: times_sec.len(),
            actual: values.len(),
        });
    }
    if times_sec.len() < 3 {
        return Err(BiosignalError::InsufficientSamples {
            required: 3,
            actual: times_sec.len(),
        });
    }
    if freqs_hz.is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "freqs_hz",
            reason: "frequency grid must contain at least one frequency",
        });
    }
    validate_finite(times_sec)?;
    validate_finite(values)?;
    validate_finite(freqs_hz)?;
    if freqs_hz.iter().any(|&f| f <= 0.0) {
        return Err(BiosignalError::InvalidParameter {
            name: "freqs_hz",
            reason: "all Lomb-Scargle query frequencies must be strictly positive",
        });
    }

    let centered = remove_mean(values)?;
    let t_min = times_sec.iter().copied().fold(f64::INFINITY, f64::min);
    let t_max = times_sec.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = t_max - t_min;
    if span <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "times_sec",
            reason: "timestamps must span a strictly positive duration",
        });
    }

    let n = centered.len() as f64;
    let psd_scale = span / n;
    let mut psd = Vec::with_capacity(freqs_hz.len());

    for &f in freqs_hz {
        let w = TAU * f;

        // Compute phase-invariance time offset tau: tan(2*w*tau) = sum(sin(2*w*t)) / sum(cos(2*w*t))
        let mut sin_2wt = 0.0;
        let mut cos_2wt = 0.0;
        for &t in times_sec {
            let angle = 2.0 * w * t;
            sin_2wt += angle.sin();
            cos_2wt += angle.cos();
        }
        let tau = sin_2wt.atan2(cos_2wt) / (2.0 * w);

        let mut xc = 0.0;
        let mut xs = 0.0;
        let mut cc = 0.0;
        let mut ss = 0.0;
        for (&t, &y) in times_sec.iter().zip(centered.iter()) {
            let wt = w * (t - tau);
            let c = wt.cos();
            let s = wt.sin();
            xc += y * c;
            xs += y * s;
            cc += c * c;
            ss += s * s;
        }

        let term_c = if cc > 1e-15 { (xc * xc) / cc } else { 0.0 };
        let term_s = if ss > 1e-15 { (xs * xs) / ss } else { 0.0 };
        // Unnormalized Lomb-Scargle power = 0.5 * (xc^2/cc + xs^2/ss), scaled to density (unit^2/Hz)
        let p_ls = 0.5 * (term_c + term_s);
        psd.push((2.0 / n) * p_ls * psd_scale);
    }

    Ok(PsdEstimate {
        freqs_hz: freqs_hz.to_vec(),
        psd,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lomb_scargle_detects_rsa_modulation_on_unevenly_sampled_rr_series() {
        // Simulate 120 seconds of RR intervals modulated at 0.25 Hz (HF respiratory sinus arrhythmia).
        let mut times = Vec::new();
        let mut rr_ms = Vec::new();
        let mut t = 0.0;
        while t < 120.0 {
            let rr = 850.0 + 45.0 * (TAU * 0.25 * t).sin();
            times.push(t);
            rr_ms.push(rr);
            t += rr / 1000.0;
        }

        let freqs: Vec<f64> = (1..=100).map(|i| i as f64 * 0.005).collect(); // 0.005..=0.500 Hz
        let est = lomb_scargle(&times, &rr_ms, &freqs).unwrap();

        let (peak_idx, _) = est
            .psd
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        let peak_f = est.freqs_hz[peak_idx];
        assert!(
            (peak_f - 0.25).abs() <= 0.01,
            "expected peak near 0.25 Hz, got {peak_f} Hz"
        );
    }

    #[test]
    fn rejects_invalid_inputs() {
        assert!(lomb_scargle(&[0.0, 1.0], &[1.0, 2.0], &[0.1]).is_err());
        assert!(lomb_scargle(&[0.0, 1.0, 2.0], &[1.0, 2.0, 3.0], &[0.0]).is_err());
        assert!(lomb_scargle(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0], &[0.1]).is_err());
    }
}
