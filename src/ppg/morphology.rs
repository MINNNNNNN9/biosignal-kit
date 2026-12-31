//! Acceleration Photoplethysmogram (APG / second derivative of PPG) morphology:
//! `a, b, c, d, e` wave localization, `b/a` and `d/a` ratios, and Takazawa aging index.

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::ppg::analyze_ppg;
use crate::signal::{validate_finite, validate_sample_rate};

/// Per-beat Acceleration Photoplethysmogram (`a, b, c, d, e`) wave landmarks and ratios.
#[derive(Debug, Clone, PartialEq)]
pub struct ApgWaves {
    /// Pulse onset (foot) sample index.
    pub onset_index: usize,
    /// Primary systolic peak sample index.
    pub systolic_peak_index: usize,
    /// `a`-wave (early systolic positive peak) sample index.
    pub a_index: usize,
    /// `a`-wave amplitude in APG units.
    pub a_amp: f64,
    /// `b`-wave (early systolic negative trough) sample index.
    pub b_index: usize,
    /// `b`-wave amplitude in APG units.
    pub b_amp: f64,
    /// `c`-wave (late systolic reincreasing peak) sample index.
    pub c_index: usize,
    /// `c`-wave amplitude in APG units.
    pub c_amp: f64,
    /// `d`-wave (late systolic redecreasing trough) sample index.
    pub d_index: usize,
    /// `d`-wave amplitude in APG units.
    pub d_amp: f64,
    /// `e`-wave (diastolic positive peak / dicrotic notch marker) sample index.
    pub e_index: usize,
    /// `e`-wave amplitude in APG units.
    pub e_amp: f64,
    /// Arterial stiffness index `b / a` (typically negative; increases toward 0 with stiffness).
    pub b_over_a: f64,
    /// Late systolic wave reflection ratio `d / a`.
    pub d_over_a: f64,
    /// Takazawa vascular aging index `(b - c - d - e) / a`.
    pub aging_index: f64,
}

/// Summary of APG morphology across all analyzable beats in a PPG recording.
#[derive(Debug, Clone, PartialEq)]
pub struct ApgSummary {
    /// Filtered second derivative (APG) waveform matching the input length.
    pub apg_signal: Vec<f64>,
    /// Per-beat `a, b, c, d, e` wave landmarks and vascular indices.
    pub beats: Vec<ApgWaves>,
    /// Mean `b / a` ratio across detected beats.
    pub mean_b_over_a: Option<f64>,
    /// Mean `d / a` ratio across detected beats.
    pub mean_d_over_a: Option<f64>,
    /// Mean Takazawa aging index `(b - c - d - e) / a` across detected beats.
    pub mean_aging_index: Option<f64>,
}

/// Computes the band-limited second derivative (Acceleration Photoplethysmogram, APG)
/// of a PPG signal using zero-phase Butterworth filtering and central finite differences.
pub fn compute_apg(samples: &[f64], sample_rate: f64) -> Result<Vec<f64>> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 25.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "APG computation requires sample_rate >= 25.0 Hz",
        });
    }
    if samples.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let high_cut = 12.0_f64.min(sample_rate * 0.4);
    let bp = SosCascade::butterworth_bandpass(sample_rate, 0.5, high_cut, 2)?;
    let smooth_ppg = bp.filtfilt(samples)?;

    let n = smooth_ppg.len();
    let fs2 = sample_rate * sample_rate;
    let mut d2 = vec![0.0; n];
    for i in 1..(n - 1) {
        d2[i] = (smooth_ppg[i + 1] - 2.0 * smooth_ppg[i] + smooth_ppg[i - 1]) * fs2;
    }
    d2[0] = d2[1];
    d2[n - 1] = d2[n - 2];

    let lp_cut = 15.0_f64.min(sample_rate * 0.42);
    let lp = SosCascade::butterworth_lowpass(sample_rate, lp_cut, 2)?;
    lp.filtfilt(&d2)
}

fn argmax_range(data: &[f64], start: usize, end: usize) -> usize {
    let mut best_idx = start;
    let mut best_val = data[start];
    for (idx, &val) in data.iter().enumerate().take(end + 1).skip(start + 1) {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

fn argmin_range(data: &[f64], start: usize, end: usize) -> usize {
    let mut best_idx = start;
    let mut best_val = data[start];
    for (idx, &val) in data.iter().enumerate().take(end + 1).skip(start + 1) {
        if val < best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

fn first_local_max(data: &[f64], start: usize, end: usize) -> Option<usize> {
    if end <= start + 1 {
        return None;
    }
    for i in (start + 1)..end {
        if data[i] >= data[i - 1] && data[i] > data[i + 1] {
            return Some(i);
        }
    }
    None
}

fn first_local_min(data: &[f64], start: usize, end: usize) -> Option<usize> {
    if end <= start + 1 {
        return None;
    }
    for i in (start + 1)..end {
        if data[i] <= data[i - 1] && data[i] < data[i + 1] {
            return Some(i);
        }
    }
    None
}

/// Analyzes beat-by-beat Acceleration Photoplethysmogram (`a, b, c, d, e`) landmarks
/// and computes arterial stiffness (`b/a`), wave reflection (`d/a`), and Takazawa aging index.
pub fn analyze_ppg_apg(samples: &[f64], sample_rate: f64) -> Result<ApgSummary> {
    let ppg = analyze_ppg(samples, sample_rate)?;
    let apg_signal = compute_apg(samples, sample_rate)?;
    let n = apg_signal.len();

    let default_beat_len = if let Some(bpm) = ppg.mean_pulse_rate_bpm {
        ((60.0 / bpm) * sample_rate).round() as usize
    } else {
        (0.8 * sample_rate).round() as usize
    };

    let mut beats = Vec::new();
    let num_peaks = ppg.systolic_peaks.len().min(ppg.pulse_onsets.len());
    for k in 0..num_peaks {
        let onset = ppg.pulse_onsets[k];
        let sys_pk = ppg.systolic_peaks[k];
        if sys_pk <= onset + 1 || sys_pk >= n - 4 {
            continue;
        }
        let next_bound = if k + 1 < num_peaks {
            ppg.pulse_onsets[k + 1]
        } else {
            (onset + default_beat_len).min(n - 1)
        };
        // Limit diastolic search to 75% of beat cycle after systolic peak.
        let beat_end = next_bound.min(n - 1);
        if beat_end <= sys_pk + 3 {
            continue;
        }

        // 1. `a`-wave: maximum positive acceleration during systolic upstroke.
        let a_index = argmax_range(&apg_signal, onset, sys_pk);
        let a_amp = apg_signal[a_index];
        if a_amp <= 1e-12 {
            continue;
        }

        // 2. `b`-wave: minimum deceleration shortly after `a` (around systolic peak).
        let b_search_end = (sys_pk + ((0.14 * sample_rate).round() as usize).max(2)).min(beat_end - 2);
        if b_search_end <= a_index {
            continue;
        }
        let b_index = argmin_range(&apg_signal, a_index + 1, b_search_end);
        let b_amp = apg_signal[b_index];

        // 3. `c, d, e` waves sequentially after `b` up to `beat_end`.
        let rem_len = beat_end.saturating_sub(b_index);
        if rem_len < 3 {
            continue;
        }
        let third = (rem_len / 3).max(1);

        let c_index = first_local_max(&apg_signal, b_index, beat_end.saturating_sub(2))
            .unwrap_or_else(|| argmax_range(&apg_signal, b_index + 1, (b_index + third).min(beat_end - 2)));
        let c_amp = apg_signal[c_index];

        let d_end = beat_end.saturating_sub(1);
        if d_end <= c_index {
            continue;
        }
        let d_index = first_local_min(&apg_signal, c_index, d_end)
            .unwrap_or_else(|| argmin_range(&apg_signal, c_index + 1, (c_index + third).min(d_end)));
        let d_amp = apg_signal[d_index];

        if beat_end <= d_index {
            continue;
        }
        let e_index = first_local_max(&apg_signal, d_index, beat_end)
            .unwrap_or_else(|| argmax_range(&apg_signal, d_index + 1, beat_end));
        let e_amp = apg_signal[e_index];

        let b_over_a = b_amp / a_amp;
        let d_over_a = d_amp / a_amp;
        let aging_index = (b_amp - c_amp - d_amp - e_amp) / a_amp;

        beats.push(ApgWaves {
            onset_index: onset,
            systolic_peak_index: sys_pk,
            a_index,
            a_amp,
            b_index,
            b_amp,
            c_index,
            c_amp,
            d_index,
            d_amp,
            e_index,
            e_amp,
            b_over_a,
            d_over_a,
            aging_index,
        });
    }

    if beats.is_empty() {
        return Ok(ApgSummary {
            apg_signal,
            beats,
            mean_b_over_a: None,
            mean_d_over_a: None,
            mean_aging_index: None,
        });
    }

    let m = beats.len() as f64;
    let mean_b_over_a = Some(beats.iter().map(|b| b.b_over_a).sum::<f64>() / m);
    let mean_d_over_a = Some(beats.iter().map(|b| b.d_over_a).sum::<f64>() / m);
    let mean_aging_index = Some(beats.iter().map(|b| b.aging_index).sum::<f64>() / m);

    Ok(ApgSummary {
        apg_signal,
        beats,
        mean_b_over_a,
        mean_d_over_a,
        mean_aging_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ppg::{generate_ppg, PpgConfig};

    #[test]
    fn extracts_ordered_abcde_landmarks_and_negative_b_over_a() {
        let ppg = generate_ppg(&PpgConfig {
            pulse_rate_bpm: 68.0,
            duration_secs: 10.0,
            sample_rate: 125.0,
            dicrotic_ratio: 0.42,
            noise_std: 0.005,
            seed: 42,
        })
        .unwrap();

        let summary = analyze_ppg_apg(ppg.signal.samples(), ppg.signal.sample_rate()).unwrap();
        assert_eq!(summary.apg_signal.len(), ppg.signal.samples().len());
        assert!(summary.beats.len() >= 8, "expected >= 8 APG beats, got {}", summary.beats.len());

        for b in &summary.beats {
            assert!(b.a_index < b.b_index);
            assert!(b.b_index < b.c_index);
            assert!(b.c_index < b.d_index);
            assert!(b.d_index < b.e_index);
            assert!(b.a_amp > 0.0);
            assert!(b.b_over_a < 0.0, "expected negative b/a, got {}", b.b_over_a);
            assert!(b.aging_index.is_finite());
        }
        assert!(summary.mean_b_over_a.unwrap() < 0.0);
        assert!(summary.mean_aging_index.unwrap().is_finite());
    }

    #[test]
    fn rejects_invalid_sample_rate() {
        assert!(compute_apg(&[0.0; 50], 10.0).is_err());
    }
}
