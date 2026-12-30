//! EEG cross-channel functional connectivity: Magnitude-Squared Coherence and Phase Locking Value (PLV).

use crate::error::{BiosignalError, Result};
use crate::filter::fir::FirFilter;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::fft::{fft_real, Complex64};
use crate::spectral::hilbert::instantaneous_phase;
use crate::window::{generate_window, WindowType};

/// One-sided magnitude-squared coherence spectrum between two channels.
#[derive(Debug, Clone, PartialEq)]
pub struct CoherenceSpectrum {
    /// Frequency bins in Hz (`0..=Nyquist`).
    pub frequencies_hz: Vec<f64>,
    /// Magnitude-squared coherence `C_xy(f) in [0, 1]` at each frequency bin.
    pub coherence: Vec<f64>,
}

/// Computes the Welch-averaged magnitude-squared coherence `|P_xy(f)|^2 / (P_xx(f) * P_yy(f))`.
///
/// Requires at least two segments (`x.len() > segment_len`) for meaningful coherence estimates
/// (a single segment trivially yields coherence `1.0` at every non-zero bin).
pub fn magnitude_squared_coherence(
    x: &[f64],
    y: &[f64],
    sample_rate: f64,
    segment_len: usize,
    overlap: usize,
    window: WindowType,
) -> Result<CoherenceSpectrum> {
    if x.is_empty() || y.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if x.len() != y.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    validate_sample_rate(sample_rate)?;
    validate_finite(x)?;
    validate_finite(y)?;

    if segment_len < 4 {
        return Err(BiosignalError::InvalidParameter {
            name: "segment_len",
            reason: "segment_len must be >= 4",
        });
    }
    if overlap >= segment_len {
        return Err(BiosignalError::InvalidParameter {
            name: "overlap",
            reason: "overlap must be strictly less than segment_len",
        });
    }
    if x.len() < segment_len {
        return Err(BiosignalError::InsufficientSamples {
            required: segment_len,
            actual: x.len(),
        });
    }

    let step = segment_len - overlap;
    let win = generate_window(window, segment_len)?;
    let n_fft = segment_len.next_power_of_two();
    let n_bins = n_fft / 2 + 1;

    let mut pxx = vec![0.0_f64; n_bins];
    let mut pyy = vec![0.0_f64; n_bins];
    let mut pxy = vec![Complex64::default(); n_bins];
    let mut seg_x = vec![0.0_f64; segment_len];
    let mut seg_y = vec![0.0_f64; segment_len];

    let mut start = 0usize;
    while start + segment_len <= x.len() {
        let mean_x = x[start..start + segment_len].iter().sum::<f64>() / segment_len as f64;
        let mean_y = y[start..start + segment_len].iter().sum::<f64>() / segment_len as f64;

        for i in 0..segment_len {
            seg_x[i] = (x[start + i] - mean_x) * win[i];
            seg_y[i] = (y[start + i] - mean_y) * win[i];
        }

        let fx = fft_real(&seg_x)?;
        let fy = fft_real(&seg_y)?;

        for k in 0..n_bins {
            pxx[k] += fx[k].norm_sqr();
            pyy[k] += fy[k].norm_sqr();
            pxy[k] = pxy[k] + (fx[k] * fy[k].conj());
        }

        start += step;
    }

    let df = sample_rate / n_fft as f64;
    let frequencies_hz: Vec<f64> = (0..n_bins).map(|k| k as f64 * df).collect();
    let coherence: Vec<f64> = (0..n_bins)
        .map(|k| {
            let denom = pxx[k] * pyy[k];
            if denom > 1e-30 {
                (pxy[k].norm_sqr() / denom).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();

    Ok(CoherenceSpectrum {
        frequencies_hz,
        coherence,
    })
}

/// Computes the mean coherence across all frequency bins within `[low_hz, high_hz]`.
pub fn band_coherence(spectrum: &CoherenceSpectrum, low_hz: f64, high_hz: f64) -> Result<f64> {
    if spectrum.frequencies_hz.len() != spectrum.coherence.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: spectrum.frequencies_hz.len(),
            actual: spectrum.coherence.len(),
        });
    }
    if !low_hz.is_finite() || !high_hz.is_finite() || low_hz < 0.0 || low_hz >= high_hz {
        return Err(BiosignalError::InvalidParameter {
            name: "low_hz",
            reason: "frequency band must satisfy 0 <= low_hz < high_hz",
        });
    }

    let mut sum = 0.0;
    let mut count = 0usize;
    for (&f, &c) in spectrum.frequencies_hz.iter().zip(spectrum.coherence.iter()) {
        if f >= low_hz && f <= high_hz {
            sum += c;
            count += 1;
        }
    }

    if count == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "high_hz",
            reason: "no frequency bins fall within the requested band",
        });
    }
    Ok(sum / count as f64)
}

/// Computes the Phase Locking Value (PLV) in `[0, 1]` between two equal-length signals.
///
/// `PLV = |(1 / N) * sum_n exp(j * (phi_x[n] - phi_y[n]))|` where instantaneous phases
/// are extracted via the Hilbert analytic signal.
pub fn phase_locking_value(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.is_empty() || y.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if x.len() != y.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    validate_finite(x)?;
    validate_finite(y)?;

    let phi_x = instantaneous_phase(x)?;
    let phi_y = instantaneous_phase(y)?;

    let mut sum_cos = 0.0;
    let mut sum_sin = 0.0;
    for (&px, &py) in phi_x.iter().zip(phi_y.iter()) {
        let diff = px - py;
        sum_cos += diff.cos();
        sum_sin += diff.sin();
    }

    let n = phi_x.len() as f64;
    Ok((sum_cos.hypot(sum_sin) / n).clamp(0.0, 1.0))
}

/// Computes band-limited Phase Locking Value (PLV) after linear-phase FIR bandpass filtering.
pub fn band_phase_locking_value(
    x: &[f64],
    y: &[f64],
    low_hz: f64,
    high_hz: f64,
    sample_rate: f64,
    fir_taps: usize,
) -> Result<f64> {
    if x.is_empty() || y.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if x.len() != y.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    let bp = FirFilter::bandpass(fir_taps, low_hz, high_hz, sample_rate, WindowType::Hamming)?;
    let xf = bp.filter_centered(x)?;
    let yf = bp.filter_centered(y)?;

    let margin = (fir_taps / 2).min(xf.len() / 4);
    let end = xf.len() - margin;
    phase_locking_value(&xf[margin..end], &yf[margin..end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn phase_locked_alpha_oscillations_yield_high_coherence_and_plv() {
        let fs = 256.0;
        let n = 2048;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);

        // Shared 10 Hz alpha with constant pi/4 phase offset + small deterministic independent perturbation
        for i in 0..n {
            let t = i as f64 / fs;
            let n1 = 0.05 * (TAU * 37.0 * t).sin();
            let n2 = 0.05 * (TAU * 53.0 * t).cos();
            x.push((TAU * 10.0 * t).sin() + n1);
            y.push((TAU * 10.0 * t + 0.785).sin() + n2);
        }

        let coh = magnitude_squared_coherence(&x, &y, fs, 256, 128, WindowType::Hann).unwrap();
        let alpha_coh = band_coherence(&coh, 9.0, 11.0).unwrap();
        assert!(alpha_coh > 0.95, "expected high alpha coherence, got {alpha_coh}");

        let alpha_plv = band_phase_locking_value(&x, &y, 8.0, 12.0, fs, 65).unwrap();
        assert!(alpha_plv > 0.95, "expected high alpha PLV, got {alpha_plv}");
    }

    #[test]
    fn frequency_mismatched_oscillations_yield_low_plv() {
        let fs = 256.0;
        let n = 1024;
        let x: Vec<f64> = (0..n)
            .map(|i| (TAU * 9.0 * i as f64 / fs).sin())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (TAU * 15.0 * i as f64 / fs).sin())
            .collect();

        let plv = phase_locking_value(&x, &y).unwrap();
        assert!(plv < 0.15, "expected low PLV for mismatched frequencies, got {plv}");
    }

    #[test]
    fn rejects_invalid_connectivity_parameters() {
        let a = vec![0.0; 32];
        let b = vec![0.0; 16];
        assert!(phase_locking_value(&a, &b).is_err());
        assert!(magnitude_squared_coherence(&a, &a, 100.0, 16, 16, WindowType::Hann).is_err());
        assert!(magnitude_squared_coherence(&a, &a, 100.0, 64, 0, WindowType::Hann).is_err());
    }
}
