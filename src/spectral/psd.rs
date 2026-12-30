//! One-sided Periodogram and Welch Power Spectral Density (PSD) estimators.

use crate::error::{BiosignalError, Result};
use crate::normalize::remove_mean;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::fft::fft_real;
use crate::window::{generate_window, window_power, WindowType};

/// One-sided Power Spectral Density estimate `(freqs_hz, psd)`.
#[derive(Debug, Clone, PartialEq)]
pub struct PsdEstimate {
    /// Frequency bin centers in Hz (`0..=Nyquist`).
    pub freqs_hz: Vec<f64>,
    /// One-sided power spectral density (`unit^2 / Hz`).
    pub psd: Vec<f64>,
}

/// Computes the one-sided windowed periodogram PSD (`unit^2 / Hz`) with DC removal.
pub fn periodogram(samples: &[f64], sample_rate: f64, window: WindowType) -> Result<PsdEstimate> {
    validate_sample_rate(sample_rate)?;
    if samples.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let centered = remove_mean(samples)?;
    let win = generate_window(window, centered.len())?;
    let win_energy = window_power(&win);
    let windowed: Vec<f64> = centered.iter().zip(win.iter()).map(|(&x, &w)| x * w).collect();

    let spectrum = fft_real(&windowed)?;
    let n_fft = spectrum.len();
    let n_bins = n_fft / 2 + 1;
    let scale = 1.0 / (sample_rate * win_energy);

    let mut freqs_hz = Vec::with_capacity(n_bins);
    let mut psd = Vec::with_capacity(n_bins);
    for (k, bin) in spectrum.iter().take(n_bins).enumerate() {
        freqs_hz.push(k as f64 * sample_rate / n_fft as f64);
        let mut p = bin.norm_sqr() * scale;
        // Double interior bins (exclude DC and Nyquist) for one-sided energy conservation.
        if k > 0 && k < n_fft / 2 {
            p *= 2.0;
        }
        psd.push(p);
    }

    Ok(PsdEstimate { freqs_hz, psd })
}

/// Computes Welch's averaged modified periodogram PSD (`unit^2 / Hz`).
///
/// Uses overlapping windowed segments of length `segment_len` with `overlap` samples
/// (`0 <= overlap < segment_len`), detrending each segment's mean before windowing.
pub fn welch_psd(
    samples: &[f64],
    sample_rate: f64,
    segment_len: usize,
    overlap: usize,
    window: WindowType,
) -> Result<PsdEstimate> {
    validate_sample_rate(sample_rate)?;
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    if segment_len < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "segment_len",
            reason: "must be >= 2",
        });
    }
    if overlap >= segment_len {
        return Err(BiosignalError::InvalidParameter {
            name: "overlap",
            reason: "must be strictly less than segment_len",
        });
    }
    if samples.len() < segment_len {
        return Err(BiosignalError::InsufficientSamples {
            required: segment_len,
            actual: samples.len(),
        });
    }

    let step = segment_len - overlap;
    let mut avg_psd: Option<Vec<f64>> = None;
    let mut freqs_hz: Vec<f64> = Vec::new();
    let mut count = 0usize;

    let mut start = 0;
    while start + segment_len <= samples.len() {
        let seg = &samples[start..start + segment_len];
        let est = periodogram(seg, sample_rate, window)?;
        match &mut avg_psd {
            None => {
                freqs_hz = est.freqs_hz;
                avg_psd = Some(est.psd);
            }
            Some(acc) => {
                for (a, &p) in acc.iter_mut().zip(est.psd.iter()) {
                    *a += p;
                }
            }
        }
        count += 1;
        start += step;
    }

    let mut psd = avg_psd.unwrap_or_default();
    let inv_count = 1.0 / count as f64;
    for p in psd.iter_mut() {
        *p *= inv_count;
    }

    Ok(PsdEstimate { freqs_hz, psd })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn welch_psd_locates_dominant_frequency_and_conserves_tone_power() {
        // 10 Hz sine with amplitude 2.0 -> theoretical variance = A^2 / 2 = 2.0
        let fs = 256.0;
        let sig = sine_wave(10.0, 2.0, 0.0, 8.0, fs).unwrap();
        let est = welch_psd(sig.samples(), fs, 256, 128, WindowType::Hann).unwrap();

        let (peak_idx, _) = est
            .psd
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        assert!((est.freqs_hz[peak_idx] - 10.0).abs() < 1e-9);

        // Integrate PSD via rectangle rule: df = 1.0 Hz -> total power ~ 2.0
        let df = est.freqs_hz[1] - est.freqs_hz[0];
        let total_power: f64 = est.psd.iter().sum::<f64>() * df;
        assert!(
            (total_power - 2.0).abs() < 0.1,
            "expected integrated power ~2.0, got {total_power}"
        );
    }

    #[test]
    fn welch_rejects_invalid_overlap_and_short_signal() {
        assert!(welch_psd(&[1.0, 2.0, 3.0], 100.0, 4, 2, WindowType::Hann).is_err());
        assert!(welch_psd(&[1.0; 16], 100.0, 8, 8, WindowType::Hann).is_err());
    }
}
