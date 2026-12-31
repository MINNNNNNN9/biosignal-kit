//! ECG beat fiducial delineation: P-wave, QRS complex (Q-onset/S-offset), T-wave, and PR/QRS/QT intervals.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Delineated fiducial landmarks and clinical intervals for a single cardiac beat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeatFiducials {
    /// P-wave onset sample index.
    pub p_onset: usize,
    /// P-wave peak sample index.
    pub p_peak: usize,
    /// P-wave offset sample index.
    pub p_offset: usize,
    /// QRS onset (Q-wave start) sample index.
    pub q_onset: usize,
    /// R-peak sample index.
    pub r_peak: usize,
    /// QRS offset (S-wave end / J-point proxy) sample index.
    pub s_offset: usize,
    /// T-wave onset sample index.
    pub t_onset: usize,
    /// T-wave peak sample index.
    pub t_peak: usize,
    /// T-wave offset sample index.
    pub t_offset: usize,
    /// PR interval in milliseconds (`(q_onset - p_onset) * 1000 / sample_rate`).
    pub pr_interval_ms: f64,
    /// QRS complex duration in milliseconds (`(s_offset - q_onset) * 1000 / sample_rate`).
    pub qrs_duration_ms: f64,
    /// QT interval in milliseconds (`(t_offset - q_onset) * 1000 / sample_rate`).
    pub qt_interval_ms: f64,
}

/// Aggregate ECG fiducial delineation summary across all measurable beats.
#[derive(Debug, Clone, PartialEq)]
pub struct DelineationSummary {
    /// Per-beat fiducial measurements.
    pub beats: Vec<BeatFiducials>,
    /// Mean PR interval in milliseconds.
    pub mean_pr_ms: f64,
    /// Mean QRS duration in milliseconds.
    pub mean_qrs_ms: f64,
    /// Mean QT interval in milliseconds.
    pub mean_qt_ms: f64,
}

fn ms_to_samples(ms: f64, sample_rate: f64) -> usize {
    (ms * 1e-3 * sample_rate).round().max(0.0) as usize
}

fn median_slice(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn find_wave_peak_and_bounds(
    samples: &[f64],
    baseline: f64,
    search_start: usize,
    search_end: usize,
    min_bound: usize,
    max_bound: usize,
    thresh_frac: f64,
) -> (usize, usize, usize) {
    let mut peak_idx = search_start;
    let mut peak_dev = 0.0_f64;
    for (offset, &val) in samples[search_start..=search_end].iter().enumerate() {
        let dev = (val - baseline).abs();
        if dev > peak_dev {
            peak_dev = dev;
            peak_idx = search_start + offset;
        }
    }

    let thresh = thresh_frac * peak_dev;
    let mut onset = peak_idx;
    while onset > min_bound && (samples[onset] - baseline).abs() > thresh {
        onset -= 1;
    }

    let mut offset = peak_idx;
    while offset < max_bound && (samples[offset] - baseline).abs() > thresh {
        offset += 1;
    }

    (onset, peak_idx, offset)
}

/// Delineates P, QRS, and T waves around detected R-peaks and computes PR, QRS, and QT intervals.
pub fn delineate_ecg_beats(
    samples: &[f64],
    r_peaks: &[usize],
    sample_rate: f64,
) -> Result<DelineationSummary> {
    if samples.is_empty() || r_peaks.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_sample_rate(sample_rate)?;
    if sample_rate < 100.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "ECG fiducial delineation requires sample_rate >= 100.0 Hz",
        });
    }
    validate_finite(samples)?;

    let pre_margin = ms_to_samples(300.0, sample_rate);
    let post_margin = ms_to_samples(450.0, sample_rate);
    let ms_to_sec = 1000.0 / sample_rate;

    let mut beats = Vec::new();

    for &r_idx in r_peaks {
        if r_idx < pre_margin || r_idx + post_margin >= samples.len() {
            continue;
        }

        // TP-segment baseline estimate [R - 300ms, R - 240ms]
        let tp_start = r_idx - pre_margin;
        let tp_end = r_idx - ms_to_samples(240.0, sample_rate);
        let baseline = median_slice(&samples[tp_start..=tp_end]);

        // P-wave: search peak in [R - 220ms, R - 80ms]
        let p_search_start = r_idx - ms_to_samples(220.0, sample_rate);
        let p_search_end = r_idx - ms_to_samples(80.0, sample_rate);
        let p_min_bound = r_idx - ms_to_samples(260.0, sample_rate);
        let p_max_bound = r_idx - ms_to_samples(50.0, sample_rate);
        let (p_onset, p_peak, p_offset) = find_wave_peak_and_bounds(
            samples,
            baseline,
            p_search_start,
            p_search_end,
            p_min_bound,
            p_max_bound,
            0.15,
        );

        // Q-wave onset: find minimum in [R - 60ms, R - 8ms], walk back toward baseline
        let q_start = r_idx - ms_to_samples(60.0, sample_rate);
        let q_end = r_idx - ms_to_samples(8.0, sample_rate);
        let mut q_idx = q_start;
        let mut q_val = samples[q_start];
        for (off, &v) in samples[q_start..=q_end].iter().enumerate() {
            if v < q_val {
                q_val = v;
                q_idx = q_start + off;
            }
        }
        let q_thresh = 0.15 * (q_val - baseline).abs().max(0.05 * (samples[r_idx] - baseline).abs());
        let q_bound = r_idx - ms_to_samples(80.0, sample_rate);
        let mut q_onset = q_idx;
        while q_onset > q_bound && (samples[q_onset] - baseline).abs() > q_thresh {
            q_onset -= 1;
        }

        // S-wave offset: find minimum in [R + 8ms, R + 60ms], walk forward toward baseline
        let s_start = r_idx + ms_to_samples(8.0, sample_rate);
        let s_end = r_idx + ms_to_samples(60.0, sample_rate);
        let mut s_idx = s_start;
        let mut s_val = samples[s_start];
        for (off, &v) in samples[s_start..=s_end].iter().enumerate() {
            if v < s_val {
                s_val = v;
                s_idx = s_start + off;
            }
        }
        let s_thresh = 0.15 * (s_val - baseline).abs().max(0.05 * (samples[r_idx] - baseline).abs());
        let s_bound = r_idx + ms_to_samples(85.0, sample_rate);
        let mut s_offset = s_idx;
        while s_offset < s_bound && (samples[s_offset] - baseline).abs() > s_thresh {
            s_offset += 1;
        }

        // T-wave: search peak in [R + 120ms, R + 360ms], bounds within [s_offset, R + 450ms]
        let t_search_start = (r_idx + ms_to_samples(120.0, sample_rate)).max(s_offset + 1);
        let t_search_end = r_idx + ms_to_samples(360.0, sample_rate);
        let t_max_bound = r_idx + post_margin;
        let (t_onset, t_peak, t_offset) = find_wave_peak_and_bounds(
            samples,
            baseline,
            t_search_start,
            t_search_end,
            s_offset,
            t_max_bound,
            0.10,
        );

        let pr_interval_ms = q_onset.saturating_sub(p_onset) as f64 * ms_to_sec;
        let qrs_duration_ms = s_offset.saturating_sub(q_onset) as f64 * ms_to_sec;
        let qt_interval_ms = t_offset.saturating_sub(q_onset) as f64 * ms_to_sec;

        beats.push(BeatFiducials {
            p_onset,
            p_peak,
            p_offset,
            q_onset,
            r_peak: r_idx,
            s_offset,
            t_onset,
            t_peak,
            t_offset,
            pr_interval_ms,
            qrs_duration_ms,
            qt_interval_ms,
        });
    }

    if beats.is_empty() {
        return Err(BiosignalError::InsufficientSamples {
            required: pre_margin + post_margin + 1,
            actual: samples.len(),
        });
    }

    let n = beats.len() as f64;
    let mean_pr_ms = beats.iter().map(|b| b.pr_interval_ms).sum::<f64>() / n;
    let mean_qrs_ms = beats.iter().map(|b| b.qrs_duration_ms).sum::<f64>() / n;
    let mean_qt_ms = beats.iter().map(|b| b.qt_interval_ms).sum::<f64>() / n;

    Ok(DelineationSummary {
        beats,
        mean_pr_ms,
        mean_qrs_ms,
        mean_qt_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    #[test]
    fn delineates_pqrst_fiducials_and_physiological_intervals_on_synthetic_ecg() {
        let synth = generate_ecg(&EcgConfig {
            heart_rate_bpm: 65.0,
            duration_secs: 10.0,
            sample_rate: 250.0,
            noise_std: 0.005,
            baseline_wander_amp: 0.0,
            powerline_interference: None,
            seed: 7,
        })
        .unwrap();

        let summary =
            delineate_ecg_beats(synth.signal.samples(), &synth.r_peaks, 250.0).unwrap();
        assert!(summary.beats.len() >= 8);

        // Verify strict temporal ordering P -> Q -> R -> S -> T on every beat
        for b in &summary.beats {
            assert!(b.p_onset <= b.p_peak && b.p_peak <= b.p_offset);
            assert!(b.p_offset <= b.q_onset);
            assert!(b.q_onset < b.r_peak && b.r_peak < b.s_offset);
            assert!(b.s_offset <= b.t_onset && b.t_onset <= b.t_peak && b.t_peak <= b.t_offset);
        }

        // Standard physiological ranges
        assert!(
            (100.0..=240.0).contains(&summary.mean_pr_ms),
            "unexpected PR: {} ms",
            summary.mean_pr_ms
        );
        assert!(
            (50.0..=150.0).contains(&summary.mean_qrs_ms),
            "unexpected QRS: {} ms",
            summary.mean_qrs_ms
        );
        assert!(
            (280.0..=480.0).contains(&summary.mean_qt_ms),
            "unexpected QT: {} ms",
            summary.mean_qt_ms
        );
    }

    #[test]
    fn rejects_low_sample_rate_and_empty_inputs() {
        assert!(delineate_ecg_beats(&[], &[100], 250.0).is_err());
        assert!(delineate_ecg_beats(&[0.0; 500], &[], 250.0).is_err());
        assert!(delineate_ecg_beats(&[0.0; 500], &[200], 50.0).is_err());
    }
}
