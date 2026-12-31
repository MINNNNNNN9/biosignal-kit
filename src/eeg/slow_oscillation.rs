//! NREM Slow Oscillation (0.5–1.25 Hz) detection and Slow Oscillation–Spindle (SO–Spindle)
//! phase-locking coupling (Massimini et al. 2004; Mölle et al. 2011; Staresina et al. 2015).

use crate::eeg::spindle::SleepSpindle;
use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::spectral::hilbert::instantaneous_phase;

/// Configuration for NREM Slow Oscillation (SO) detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlowOscillationConfig {
    /// Lower bandpass cutoff in Hz (default `0.5`).
    pub low_hz: f64,
    /// Upper bandpass cutoff in Hz (default `1.25`).
    pub high_hz: f64,
    /// Minimum duration between consecutive positive-to-negative zero-crossings in seconds (`0.8`).
    pub min_duration_secs: f64,
    /// Maximum duration between consecutive positive-to-negative zero-crossings in seconds (`2.0`).
    pub max_duration_secs: f64,
    /// Minimum negative half-wave trough amplitude magnitude (positive value in µV; default `40.0`).
    pub min_neg_amplitude: f64,
    /// Minimum negative-to-positive peak-to-peak amplitude (in µV; default `75.0`).
    pub min_peak_to_peak: f64,
}

impl Default for SlowOscillationConfig {
    fn default() -> Self {
        Self {
            low_hz: 0.5,
            high_hz: 1.25,
            min_duration_secs: 0.8,
            max_duration_secs: 2.0,
            min_neg_amplitude: 40.0,
            min_peak_to_peak: 75.0,
        }
    }
}

/// A detected NREM Slow Oscillation cycle bounded by consecutive positive-to-negative zero crossings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlowOscillation {
    /// Start sample index (positive-to-negative zero crossing).
    pub start_idx: usize,
    /// Sample index of the negative down-state trough.
    pub trough_idx: usize,
    /// Sample index of the positive up-state peak.
    pub peak_idx: usize,
    /// End sample index (next positive-to-negative zero crossing).
    pub end_idx: usize,
    /// Cycle duration in seconds.
    pub duration_secs: f64,
    /// Peak-to-peak amplitude (`peak_val - trough_val`).
    pub peak_to_peak: f64,
}

/// Summary of Slow Oscillation–Spindle (SO–Spindle) phase-locking coupling.
#[derive(Debug, Clone, PartialEq)]
pub struct SoSpindleCoupling {
    /// Instantaneous SO phase (radians in `[-pi, pi]`) at the midpoint of each coupled spindle.
    /// (`0` rad ≈ positive up-state peak; `±pi` rad ≈ negative down-state trough).
    pub spindle_phases_rad: Vec<f64>,
    /// Mean preferred SO coupling phase in radians (`[-pi, pi]`).
    pub preferred_phase_rad: f64,
    /// Mean preferred SO coupling phase in degrees (`[-180, 180]`).
    pub preferred_phase_deg: f64,
    /// Phase-locking strength (Mean Vector Length, `MVL` in `[0.0, 1.0]`).
    pub mean_vector_length: f64,
    /// Number of spindles included in the coupling estimate.
    pub coupled_spindle_count: usize,
}

/// Detects NREM Slow Oscillations (0.5–1.25 Hz) in a single-channel EEG recording.
pub fn detect_slow_oscillations(
    samples: &[f64],
    sample_rate: f64,
    config: SlowOscillationConfig,
) -> Result<Vec<SlowOscillation>> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 20.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "slow oscillation detection requires sample_rate >= 20.0 Hz",
        });
    }
    if samples.len() < 32 {
        return Err(BiosignalError::InsufficientSamples {
            required: 32,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let bp = SosCascade::butterworth_bandpass(sample_rate, config.low_hz, config.high_hz, 2)?;
    let so_sig = bp.filtfilt(samples)?;

    // Locate positive-to-negative zero crossings: so_sig[i] >= 0 and so_sig[i + 1] < 0
    let mut neg_crossings = Vec::new();
    for i in 0..(so_sig.len() - 1) {
        if so_sig[i] >= 0.0 && so_sig[i + 1] < 0.0 {
            neg_crossings.push(i);
        }
    }

    let mut events = Vec::new();
    for pair in neg_crossings.windows(2) {
        let start = pair[0];
        let end = pair[1];
        let dur = (end - start) as f64 / sample_rate;
        if dur < config.min_duration_secs || dur > config.max_duration_secs {
            continue;
        }

        let mut trough_idx = start;
        let mut trough_val = f64::INFINITY;
        let mut peak_idx = start;
        let mut peak_val = f64::NEG_INFINITY;

        for (i, &v) in so_sig.iter().enumerate().take(end + 1).skip(start) {
            if v < trough_val {
                trough_val = v;
                trough_idx = i;
            }
            if v > peak_val {
                peak_val = v;
                peak_idx = i;
            }
        }

        let p2p = peak_val - trough_val;
        if trough_val <= -config.min_neg_amplitude && p2p >= config.min_peak_to_peak {
            events.push(SlowOscillation {
                start_idx: start,
                trough_idx,
                peak_idx,
                end_idx: end,
                duration_secs: dur,
                peak_to_peak: p2p,
            });
        }
    }

    Ok(events)
}

/// Computes Slow Oscillation–Spindle phase-locking strength (`MVL`) and preferred SO phase
/// by extracting the Hilbert instantaneous phase of the 0.5–1.25 Hz SO band at the center
/// of each detected [`SleepSpindle`].
pub fn compute_so_spindle_coupling(
    eeg: &[f64],
    sample_rate: f64,
    spindles: &[SleepSpindle],
    config: SlowOscillationConfig,
) -> Result<SoSpindleCoupling> {
    validate_sample_rate(sample_rate)?;
    if eeg.len() < 32 {
        return Err(BiosignalError::InsufficientSamples {
            required: 32,
            actual: eeg.len(),
        });
    }
    validate_finite(eeg)?;
    if spindles.is_empty() {
        return Err(BiosignalError::InsufficientSamples {
            required: 1,
            actual: 0,
        });
    }

    let bp = SosCascade::butterworth_bandpass(sample_rate, config.low_hz, config.high_hz, 2)?;
    let so_sig = bp.filtfilt(eeg)?;
    let phases = instantaneous_phase(&so_sig)?;

    let mut spindle_phases_rad = Vec::with_capacity(spindles.len());
    let mut sum_cos = 0.0;
    let mut sum_sin = 0.0;

    for sp in spindles {
        let mid = (sp.start_idx + sp.end_idx) / 2;
        if mid >= phases.len() {
            return Err(BiosignalError::InvalidParameter {
                name: "spindles",
                reason: "spindle index exceeds EEG length",
            });
        }
        let phi = phases[mid];
        spindle_phases_rad.push(phi);
        sum_cos += phi.cos();
        sum_sin += phi.sin();
    }

    let n = spindle_phases_rad.len() as f64;
    let mean_cos = sum_cos / n;
    let mean_sin = sum_sin / n;
    let mean_vector_length = (mean_cos * mean_cos + mean_sin * mean_sin).sqrt();
    let preferred_phase_rad = mean_sin.atan2(mean_cos);

    Ok(SoSpindleCoupling {
        coupled_spindle_count: spindle_phases_rad.len(),
        spindle_phases_rad,
        preferred_phase_rad,
        preferred_phase_deg: preferred_phase_rad.to_degrees(),
        mean_vector_length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn detects_slow_oscillations_and_phase_locked_upstate_spindles() {
        // 0.8 Hz slow oscillation (period = 1.25 s, amplitude = 60 uV -> p2p = 120 uV)
        // cos(2*pi*0.8*t) has up-state peaks (phase 0 rad) at t = 1.25, 2.50, 3.75, ...
        let fs = 100.0;
        let duration = 20.0;
        let n = (fs * duration) as usize;
        let mut eeg = vec![0.0; n];
        for (i, sample) in eeg.iter_mut().enumerate() {
            let t = i as f64 / fs;
            *sample = 60.0 * (TAU * 0.8 * t).cos();
        }

        let so_events = detect_slow_oscillations(&eeg, fs, SlowOscillationConfig::default()).unwrap();
        assert!(
            so_events.len() >= 10,
            "expected >= 10 slow oscillations, got {}",
            so_events.len()
        );

        // Place synthetic spindles tightly locked to SO up-state peaks (peak_idx)
        let spindles: Vec<SleepSpindle> = so_events
            .iter()
            .skip(1)
            .take(8)
            .map(|so| SleepSpindle {
                start_idx: so.peak_idx.saturating_sub(25),
                end_idx: (so.peak_idx + 25).min(n - 1),
                duration_secs: 0.5,
                peak_rms: 15.0,
            })
            .collect();

        let coupling =
            compute_so_spindle_coupling(&eeg, fs, &spindles, SlowOscillationConfig::default())
                .unwrap();
        assert!(
            coupling.mean_vector_length > 0.90,
            "expected strong MVL > 0.90, got {}",
            coupling.mean_vector_length
        );
        assert!(
            coupling.preferred_phase_deg.abs() < 25.0,
            "expected preferred phase near 0 deg (up-state), got {} deg",
            coupling.preferred_phase_deg
        );
    }
}
