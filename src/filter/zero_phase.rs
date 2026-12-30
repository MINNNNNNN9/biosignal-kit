//! Zero-phase forward-backward IIR filtering (`filtfilt`) with odd-symmetric edge reflection.

use crate::error::{BiosignalError, Result};
use crate::filter::Biquad;
use crate::signal::validate_finite;

/// Applies a [`Biquad`] filter forward and backward to achieve zero phase distortion.
///
/// Uses odd-symmetric reflection padding (`2 * x[0] - x[k]`) at both ends to minimize
/// edge transients, matching the boundary strategy used in standard scientific DSP suites.
pub fn filtfilt(samples: &[f64], filter: &Biquad) -> Result<Vec<f64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;

    let n = samples.len();
    if n < 4 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: n,
        });
    }

    let pad = 18.min(n - 1);
    let mut padded = Vec::with_capacity(n + 2 * pad);

    // Left odd-symmetric reflection: 2*x[0] - x[pad], ..., 2*x[0] - x[1]
    let x0 = samples[0];
    for k in (1..=pad).rev() {
        padded.push(2.0 * x0 - samples[k]);
    }
    padded.extend_from_slice(samples);
    // Right odd-symmetric reflection: 2*x[n-1] - x[n-2], ..., 2*x[n-1] - x[n-1-pad]
    let xn = samples[n - 1];
    for k in 1..=pad {
        padded.push(2.0 * xn - samples[n - 1 - k]);
    }

    let mut fwd = filter.clone();
    let forward = fwd.filter_slice(&padded)?;

    let mut reversed: Vec<f64> = forward.into_iter().rev().collect();
    let mut bwd = filter.clone();
    let backward = bwd.filter_slice(&reversed)?;

    reversed.clear();
    let unreversed: Vec<f64> = backward.into_iter().rev().collect();
    Ok(unreversed[pad..pad + n].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_1_SQRT_2;

    #[test]
    fn filtfilt_preserves_zero_phase_peak_location() {
        let mut impulse = vec![0.0; 201];
        impulse[100] = 1.0;

        let lp = Biquad::lowpass(250.0, 20.0, FRAC_1_SQRT_2).unwrap();
        let out = filtfilt(&impulse, &lp).unwrap();

        let (peak_idx, _) = out
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        assert_eq!(peak_idx, 100, "zero-phase filter must not shift peak index");

        // Symmetry check around center impulse
        for offset in 1..=20 {
            let diff = (out[100 - offset] - out[100 + offset]).abs();
            assert!(diff < 1e-10, "expected symmetric impulse response, diff={diff}");
        }
    }

    #[test]
    fn filtfilt_rejects_short_signals() {
        let lp = Biquad::lowpass(250.0, 20.0, FRAC_1_SQRT_2).unwrap();
        assert!(filtfilt(&[1.0, 2.0, 3.0], &lp).is_err());
    }
}
