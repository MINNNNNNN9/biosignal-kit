//! Short-Time Fourier Transform (STFT) spectrogram, complex STFT, and overlap-add ISTFT.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::fft::{fft_real, ifft_radix2, Complex64};
use crate::window::{generate_window, window_power, WindowType};

/// Configuration parameters for STFT computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StftConfig {
    /// FFT window length in samples (must be a power of two >= 4).
    pub window_len: usize,
    /// Step size between consecutive frames in samples (`1..=window_len`).
    pub hop_len: usize,
    /// Taper window applied to each frame before the FFT.
    pub window: WindowType,
}

impl Default for StftConfig {
    fn default() -> Self {
        Self {
            window_len: 256,
            hop_len: 128,
            window: WindowType::Hann,
        }
    }
}

/// Time-frequency one-sided power spectrogram produced by [`stft_spectrogram`].
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrogram {
    /// Frame center timestamps in seconds (`times_sec.len() == power.len()`).
    pub times_sec: Vec<f64>,
    /// One-sided frequency axis in Hz (`freqs_hz.len() == window_len / 2 + 1`).
    pub freqs_hz: Vec<f64>,
    /// Frame-major one-sided power spectral density `power[frame][freq_bin]` in `units^2 / Hz`.
    pub power: Vec<Vec<f64>>,
}

impl Spectrogram {
    /// Returns the dominant frequency (Hz) in the given frame index.
    pub fn peak_freq_at(&self, frame_idx: usize) -> Option<f64> {
        let frame = self.power.get(frame_idx)?;
        let (best_idx, _) = frame
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))?;
        self.freqs_hz.get(best_idx).copied()
    }

    /// Converts the linear power matrix into decibels (`10 * log10(max(p, 10^(floor_db/10)))`).
    pub fn power_db(&self, floor_db: f64) -> Vec<Vec<f64>> {
        let floor_lin = 10.0_f64.powf(floor_db / 10.0);
        self.power
            .iter()
            .map(|frame| {
                frame
                    .iter()
                    .map(|&p| 10.0 * p.max(floor_lin).log10())
                    .collect()
            })
            .collect()
    }
}

/// Computes a one-sided Short-Time Fourier Transform (STFT) power spectrogram.
pub fn stft_spectrogram(
    samples: &[f64],
    sample_rate: f64,
    config: &StftConfig,
) -> Result<Spectrogram> {
    validate_sample_rate(sample_rate)?;
    if config.window_len < 4 || !config.window_len.is_power_of_two() {
        return Err(BiosignalError::InvalidParameter {
            name: "window_len",
            reason: "must be a power of two >= 4",
        });
    }
    if config.hop_len == 0 || config.hop_len > config.window_len {
        return Err(BiosignalError::InvalidParameter {
            name: "hop_len",
            reason: "must be in 1..=window_len",
        });
    }
    if samples.len() < config.window_len {
        return Err(BiosignalError::InsufficientSamples {
            required: config.window_len,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let win = generate_window(config.window, config.window_len)?;
    let win_energy = window_power(&win);
    let n_bins = config.window_len / 2 + 1;
    let scale = 1.0 / (sample_rate * win_energy);

    let freqs_hz: Vec<f64> = (0..n_bins)
        .map(|k| k as f64 * sample_rate / config.window_len as f64)
        .collect();

    let n_frames = (samples.len() - config.window_len) / config.hop_len + 1;
    let mut times_sec = Vec::with_capacity(n_frames);
    let mut power = Vec::with_capacity(n_frames);
    let mut frame_buf = vec![0.0; config.window_len];

    for frame_idx in 0..n_frames {
        let start = frame_idx * config.hop_len;
        let center_sample = start as f64 + config.window_len as f64 * 0.5;
        times_sec.push(center_sample / sample_rate);

        for i in 0..config.window_len {
            frame_buf[i] = samples[start + i] * win[i];
        }

        let spectrum = fft_real(&frame_buf)?;
        let mut frame_psd = Vec::with_capacity(n_bins);
        for (k, bin) in spectrum.iter().take(n_bins).enumerate() {
            let mut p = bin.norm_sqr() * scale;
            if k > 0 && k < n_bins - 1 {
                p *= 2.0;
            }
            frame_psd.push(p);
        }
        power.push(frame_psd);
    }

    Ok(Spectrogram {
        times_sec,
        freqs_hz,
        power,
    })
}

/// Complex one-sided Short-Time Fourier Transform representation supporting [`istft`] reconstruction.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexStft {
    /// Frame center timestamps in seconds.
    pub times_sec: Vec<f64>,
    /// One-sided frequency bins in Hz (`window_len / 2 + 1`).
    pub freqs_hz: Vec<f64>,
    /// Complex one-sided spectrum per frame (`frames[frame_idx][freq_bin]`).
    pub frames: Vec<Vec<Complex64>>,
    /// Original signal length in samples.
    pub signal_len: usize,
    /// Sampling rate in Hz.
    pub sample_rate: f64,
    /// Configuration used to compute this STFT.
    pub config: StftConfig,
}

/// Computes the complex one-sided Short-Time Fourier Transform (STFT) with zero-padded
/// boundary framing for weighted overlap-add [`istft`] reconstruction.
pub fn stft_complex(
    samples: &[f64],
    sample_rate: f64,
    config: &StftConfig,
) -> Result<ComplexStft> {
    validate_sample_rate(sample_rate)?;
    if config.window_len < 4 || !config.window_len.is_power_of_two() {
        return Err(BiosignalError::InvalidParameter {
            name: "window_len",
            reason: "must be a power of two >= 4",
        });
    }
    if config.hop_len == 0 || config.hop_len > config.window_len {
        return Err(BiosignalError::InvalidParameter {
            name: "hop_len",
            reason: "must be in 1..=window_len",
        });
    }
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;

    let win = generate_window(config.window, config.window_len)?;
    let n_bins = config.window_len / 2 + 1;
    let freqs_hz: Vec<f64> = (0..n_bins)
        .map(|k| k as f64 * sample_rate / config.window_len as f64)
        .collect();

    let pad = config.window_len / 2;
    let padded_len = samples.len() + 2 * pad;
    let mut padded = vec![0.0; padded_len];
    padded[pad..pad + samples.len()].copy_from_slice(samples);

    let n_frames = if padded_len <= config.window_len {
        1
    } else {
        (padded_len - config.window_len).div_ceil(config.hop_len) + 1
    };
    let total_needed = (n_frames - 1) * config.hop_len + config.window_len;
    if padded.len() < total_needed {
        padded.resize(total_needed, 0.0);
    }

    let mut times_sec = Vec::with_capacity(n_frames);
    let mut frames = Vec::with_capacity(n_frames);
    let mut frame_buf = vec![0.0; config.window_len];

    for frame_idx in 0..n_frames {
        let start = frame_idx * config.hop_len;
        times_sec.push(start as f64 / sample_rate);
        for i in 0..config.window_len {
            frame_buf[i] = padded[start + i] * win[i];
        }
        let spec = fft_real(&frame_buf)?;
        frames.push(spec[..n_bins].to_vec());
    }

    Ok(ComplexStft {
        times_sec,
        freqs_hz,
        frames,
        signal_len: samples.len(),
        sample_rate,
        config: *config,
    })
}

/// Reconstructs a real time-domain signal from a [`ComplexStft`] via weighted overlap-add (WOLA).
pub fn istft(stft: &ComplexStft) -> Result<Vec<f64>> {
    let wlen = stft.config.window_len;
    let hop = stft.config.hop_len;
    if stft.frames.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let n_bins = wlen / 2 + 1;
    let win = generate_window(stft.config.window, wlen)?;
    let pad = wlen / 2;
    let out_len = (stft.frames.len() - 1) * hop + wlen;
    let mut acc = vec![0.0; out_len];
    let mut win_norm = vec![0.0; out_len];
    let mut full_spec = vec![Complex64::new(0.0, 0.0); wlen];

    for (frame_idx, frame) in stft.frames.iter().enumerate() {
        if frame.len() != n_bins {
            return Err(BiosignalError::LengthMismatch {
                expected: n_bins,
                actual: frame.len(),
            });
        }
        full_spec[..n_bins].copy_from_slice(frame);
        for k in 1..(wlen / 2) {
            full_spec[wlen - k] = frame[k].conj();
        }
        let time_frame = ifft_radix2(&full_spec)?;
        let start = frame_idx * hop;
        for (i, &w) in win.iter().enumerate() {
            acc[start + i] += time_frame[i].re * w;
            win_norm[start + i] += w * w;
        }
    }

    let end = (pad + stft.signal_len).min(out_len);
    let mut reconstructed = Vec::with_capacity(stft.signal_len);
    for i in pad..end {
        let denom = win_norm[i];
        if denom > 1e-12 {
            reconstructed.push(acc[i] / denom);
        } else {
            reconstructed.push(0.0);
        }
    }
    Ok(reconstructed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn tracks_frequency_step_change_in_time() {
        let fs = 256.0;
        let n = 512; // 2.0 s total: first 1.0 s at 10 Hz, second 1.0 s at 40 Hz
        let mut sig = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / fs;
            let f = if t < 1.0 { 10.0 } else { 40.0 };
            sig.push((TAU * f * t).sin());
        }

        let cfg = StftConfig {
            window_len: 128,
            hop_len: 64,
            window: WindowType::Hann,
        };
        let spec = stft_spectrogram(&sig, fs, &cfg).unwrap();
        assert_eq!(spec.freqs_hz.len(), 65);
        assert_eq!(spec.times_sec.len(), spec.power.len());
        assert!(spec.times_sec.len() >= 5);

        let f_early = spec.peak_freq_at(0).unwrap();
        let f_late = spec.peak_freq_at(spec.power.len() - 1).unwrap();
        assert!((f_early - 10.0).abs() <= 2.0, "expected ~10 Hz, got {f_early}");
        assert!((f_late - 40.0).abs() <= 2.0, "expected ~40 Hz, got {f_late}");

        let db = spec.power_db(-100.0);
        assert_eq!(db.len(), spec.power.len());
        assert!(db[0].iter().all(|v| v.is_finite() && *v >= -100.0 - 1e-9));
    }

    #[test]
    fn validates_stft_parameters() {
        let sig = vec![0.0; 128];
        assert!(stft_spectrogram(
            &sig,
            100.0,
            &StftConfig {
                window_len: 100,
                hop_len: 50,
                window: WindowType::Hann,
            }
        )
        .is_err());
        assert!(stft_spectrogram(
            &sig,
            100.0,
            &StftConfig {
                window_len: 64,
                hop_len: 0,
                window: WindowType::Hann,
            }
        )
        .is_err());
        assert!(stft_spectrogram(
            &sig[..32],
            100.0,
            &StftConfig {
                window_len: 64,
                hop_len: 32,
                window: WindowType::Hann,
            }
        )
        .is_err());
    }

    #[test]
    fn complex_stft_and_istft_reconstruct_signal_accurately() {
        let fs = 256.0;
        let n = 512;
        let sig: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (TAU * 12.0 * t).sin() + 0.5 * (TAU * 37.0 * t).cos()
            })
            .collect();

        let cfg = StftConfig {
            window_len: 128,
            hop_len: 32,
            window: WindowType::Hann,
        };
        let stft = stft_complex(&sig, fs, &cfg).unwrap();
        let rec = istft(&stft).unwrap();
        assert_eq!(rec.len(), sig.len());

        let max_err = sig
            .iter()
            .zip(rec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-10,
            "expected near-exact ISTFT reconstruction, max_err={max_err}"
        );
    }
}
