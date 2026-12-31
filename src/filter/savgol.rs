//! Savitzky-Golay cubic polynomial smoothing filter (5-, 7-, and 9-point windows).
//!
//! Preserves peak height and waveform morphology far better than boxcar moving averages,
//! making it well-suited for ECG PQRST and PPG pulse-wave denoising.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Supported Savitzky-Golay cubic smoothing window lengths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SavGolWindow {
    /// 5-point quadratic/cubic kernel (`[-3, 12, 17, 12, -3] / 35`).
    Points5,
    /// 7-point quadratic/cubic kernel (`[-2, 3, 6, 7, 6, 3, -2] / 21`).
    Points7,
    /// 9-point quadratic/cubic kernel (`[-21, 14, 39, 54, 59, 54, 39, 14, -21] / 231`).
    Points9,
}

impl SavGolWindow {
    fn kernel(self) -> (&'static [f64], f64) {
        match self {
            Self::Points5 => (&[-3.0, 12.0, 17.0, 12.0, -3.0], 35.0),
            Self::Points7 => (&[-2.0, 3.0, 6.0, 7.0, 6.0, 3.0, -2.0], 21.0),
            Self::Points9 => (
                &[-21.0, 14.0, 39.0, 54.0, 59.0, 54.0, 39.0, 14.0, -21.0],
                231.0,
            ),
        }
    }

    /// Returns the window width in samples.
    pub fn len(self) -> usize {
        self.kernel().0.len()
    }

    /// Always returns `false` since all supported windows have non-zero width.
    pub fn is_empty(self) -> bool {
        false
    }
}

/// Applies a zero-phase Savitzky-Golay cubic smoothing filter to `samples`.
///
/// Edge samples are handled via clamped boundary reflection so the output length
/// matches `samples.len()`.
pub fn savgol_smooth(samples: &[f64], window: SavGolWindow) -> Result<Vec<f64>> {
    let (weights, norm) = window.kernel();
    let w = weights.len();
    if samples.len() < w {
        return Err(BiosignalError::InsufficientSamples {
            required: w,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let half = w / 2;
    let n = samples.len();
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let mut acc = 0.0;
        for (k, &coeff) in weights.iter().enumerate() {
            let idx = (i + k).saturating_sub(half).min(n - 1);
            acc += coeff * samples[idx];
        }
        out.push(acc / norm);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn savgol_preserves_cubic_polynomials_exactly_in_interior() {
        let poly: Vec<f64> = (0..30)
            .map(|i| {
                let x = i as f64 * 0.2;
                0.5 * x * x * x - 1.2 * x * x + 2.0 * x + 3.0
            })
            .collect();

        for win in [SavGolWindow::Points5, SavGolWindow::Points7, SavGolWindow::Points9] {
            let smoothed = savgol_smooth(&poly, win).unwrap();
            let half = win.len() / 2;
            for i in half..(poly.len() - half) {
                assert!(
                    (smoothed[i] - poly[i]).abs() < 1e-10,
                    "SavGol {:?} distorted cubic at idx {i}: {} vs {}",
                    win,
                    smoothed[i],
                    poly[i]
                );
            }
        }
    }

    #[test]
    fn savgol_rejects_short_signals() {
        assert!(savgol_smooth(&[1.0, 2.0, 3.0, 4.0], SavGolWindow::Points5).is_err());
    }
}
