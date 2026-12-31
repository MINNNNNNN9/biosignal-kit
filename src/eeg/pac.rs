//! Cross-frequency Phase-Amplitude Coupling (PAC): Tort Modulation Index (MI) and Mean Vector Length (MVL).

use std::f64::consts::{PI, TAU};

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::hilbert::{instantaneous_envelope, instantaneous_phase};

/// Configuration for cross-frequency Phase-Amplitude Coupling (PAC) estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PacConfig {
    /// Low-frequency phase-providing band `(low_hz, high_hz)` (e.g., `(4.0, 8.0)` theta).
    pub phase_band_hz: (f64, f64),
    /// High-frequency amplitude-modulated band `(low_hz, high_hz)` (e.g., `(30.0, 60.0)` gamma).
    pub amp_band_hz: (f64, f64),
    /// Number of uniform phase bins across `[-pi, pi]` for Tort's Modulation Index (default `18`).
    pub n_phase_bins: usize,
}

impl Default for PacConfig {
    fn default() -> Self {
        Self {
            phase_band_hz: (4.0, 8.0),
            amp_band_hz: (30.0, 60.0),
            n_phase_bins: 18,
        }
    }
}

/// Result of cross-frequency Phase-Amplitude Coupling analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct PacResult {
    /// Tort et al. (2010) Modulation Index (`D_KL(P || U) / ln(n_phase_bins)`) in `[0.0, 1.0]`.
    pub modulation_index: f64,
    /// Normalized Canolty Mean Vector Length `|sum(A * exp(j * phi))| / sum(A)` in `[0.0, 1.0]`.
    pub mean_vector_length: f64,
    /// Preferred low-frequency phase angle (in radians `[-pi, pi]`) where high-frequency amplitude peaks.
    pub preferred_phase_rad: f64,
    /// Normalized mean high-frequency amplitude distribution across the `n_phase_bins` phase bins.
    pub phase_bin_amplitudes: Vec<f64>,
}

fn validate_band(band: (f64, f64), nyquist: f64, name: &'static str) -> Result<()> {
    if !(band.0.is_finite()
        && band.1.is_finite()
        && band.0 > 0.0
        && band.0 < band.1
        && band.1 < nyquist)
    {
        return Err(BiosignalError::InvalidParameter {
            name,
            reason: "frequency band must satisfy 0 < low_hz < high_hz < Nyquist",
        });
    }
    Ok(())
}

/// Computes Phase-Amplitude Coupling (MI and MVL) between `phase_band_hz` and `amp_band_hz`.
pub fn compute_pac(samples: &[f64], sample_rate: f64, config: PacConfig) -> Result<PacResult> {
    validate_sample_rate(sample_rate)?;
    if samples.len() < 32 {
        return Err(BiosignalError::InsufficientSamples {
            required: 32,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let nyquist = sample_rate * 0.5;
    validate_band(config.phase_band_hz, nyquist, "phase_band_hz")?;
    validate_band(config.amp_band_hz, nyquist, "amp_band_hz")?;
    if config.phase_band_hz.1 > config.amp_band_hz.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "amp_band_hz",
            reason: "amplitude band should lie above the phase band",
        });
    }
    if config.n_phase_bins < 4 {
        return Err(BiosignalError::InvalidParameter {
            name: "n_phase_bins",
            reason: "n_phase_bins must be >= 4",
        });
    }

    let bp_phase = SosCascade::butterworth_bandpass(
        sample_rate,
        config.phase_band_hz.0,
        config.phase_band_hz.1,
        2,
    )?;
    let bp_amp = SosCascade::butterworth_bandpass(
        sample_rate,
        config.amp_band_hz.0,
        config.amp_band_hz.1,
        2,
    )?;

    let low_sig = bp_phase.filtfilt(samples)?;
    let high_sig = bp_amp.filtfilt(samples)?;

    let phase = instantaneous_phase(&low_sig)?;
    let amp = instantaneous_envelope(&high_sig)?;

    // Trim 5% edges to avoid filter/Hilbert boundary transients
    let margin = (samples.len() / 20).min(samples.len() / 4);
    let end = samples.len() - margin;
    let phi_slice = &phase[margin..end];
    let amp_slice = &amp[margin..end];

    let n_bins = config.n_phase_bins;
    let mut bin_sum = vec![0.0_f64; n_bins];
    let mut bin_count = vec![0usize; n_bins];

    let mut vec_re = 0.0_f64;
    let mut vec_im = 0.0_f64;
    let mut total_amp = 0.0_f64;

    for (&p, &a) in phi_slice.iter().zip(amp_slice.iter()) {
        vec_re += a * p.cos();
        vec_im += a * p.sin();
        total_amp += a;

        // Map p in [-pi, pi] to [0, n_bins)
        let norm = ((p + PI) / TAU).clamp(0.0, 1.0 - 1e-12);
        let idx = (norm * n_bins as f64) as usize;
        bin_sum[idx] += a;
        bin_count[idx] += 1;
    }

    let mean_vector_length = if total_amp > 1e-15 {
        (vec_re.hypot(vec_im) / total_amp).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let preferred_phase_rad = vec_im.atan2(vec_re);

    let mean_bins: Vec<f64> = bin_sum
        .iter()
        .zip(bin_count.iter())
        .map(|(&s, &c)| if c > 0 { s / c as f64 } else { 0.0 })
        .collect();
    let sum_means: f64 = mean_bins.iter().sum();

    let phase_bin_amplitudes: Vec<f64> = if sum_means > 1e-15 {
        mean_bins.iter().map(|&m| m / sum_means).collect()
    } else {
        vec![1.0 / n_bins as f64; n_bins]
    };

    // Tort Modulation Index: (ln(N) - H(P)) / ln(N)
    let mut entropy = 0.0_f64;
    for &p in &phase_bin_amplitudes {
        if p > 1e-15 {
            entropy -= p * p.ln();
        }
    }
    let max_entropy = (n_bins as f64).ln();
    let modulation_index = ((max_entropy - entropy) / max_entropy).clamp(0.0, 1.0);

    Ok(PacResult {
        modulation_index,
        mean_vector_length,
        preferred_phase_rad,
        phase_bin_amplitudes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupled_theta_gamma_yields_significantly_higher_mi_and_mvl_than_uncoupled() {
        let fs = 256.0;
        let n = 2048; // 8 seconds
        let cfg = PacConfig {
            phase_band_hz: (4.0, 8.0),
            amp_band_hz: (35.0, 55.0),
            n_phase_bins: 18,
        };

        // Coupled: 45 Hz gamma amplitude peaks at theta phase = 0 (cos(theta) = +1)
        let coupled: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                let theta = (TAU * 6.0 * t).cos();
                let gamma_env = 0.6 * (1.0 + theta);
                theta + gamma_env * (TAU * 45.0 * t).cos()
            })
            .collect();

        // Uncoupled: constant-amplitude 45 Hz gamma + independent 6 Hz theta
        let uncoupled: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (TAU * 6.0 * t).cos() + 0.6 * (TAU * 45.0 * t).cos()
            })
            .collect();

        let res_coupled = compute_pac(&coupled, fs, cfg).unwrap();
        let res_uncoupled = compute_pac(&uncoupled, fs, cfg).unwrap();

        assert!(
            res_coupled.mean_vector_length > 0.35,
            "expected high MVL for coupled signal, got {}",
            res_coupled.mean_vector_length
        );
        assert!(
            res_coupled.modulation_index > res_uncoupled.modulation_index * 5.0,
            "expected MI_coupled ({}) >> MI_uncoupled ({})",
            res_coupled.modulation_index,
            res_uncoupled.modulation_index
        );
        assert!(res_coupled.preferred_phase_rad.abs() < 0.35);
    }

    #[test]
    fn rejects_overlapping_bands_or_too_few_bins() {
        let x = vec![0.0; 128];
        assert!(compute_pac(
            &x,
            200.0,
            PacConfig {
                phase_band_hz: (4.0, 20.0),
                amp_band_hz: (15.0, 40.0),
                n_phase_bins: 18,
            }
        )
        .is_err());
        assert!(compute_pac(
            &x,
            200.0,
            PacConfig {
                n_phase_bins: 2,
                ..PacConfig::default()
            }
        )
        .is_err());
    }
}
