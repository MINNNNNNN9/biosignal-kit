//! ECG beat morphology: PR-segment isoelectric baseline and J+60ms ST-segment deviation estimation.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Configuration for beat-by-beat isoelectric baseline and ST-segment measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StConfig {
    /// Start of PR isoelectric reference window in milliseconds before the R-peak (default `100.0`).
    pub pr_window_start_ms: f64,
    /// End of PR isoelectric reference window in milliseconds before the R-peak (default `60.0`).
    pub pr_window_end_ms: f64,
    /// Maximum search horizon after the R-peak for J-point localization in ms (default `80.0`).
    pub j_search_end_ms: f64,
    /// Offset after the J-point at which ST amplitude is measured in ms (default `60.0`, i.e. J+60ms).
    pub st_offset_ms: f64,
    /// Half-width in ms of the local averaging window around `J + st_offset_ms` (default `5.0`).
    pub st_half_window_ms: f64,
}

impl Default for StConfig {
    fn default() -> Self {
        Self {
            pr_window_start_ms: 100.0,
            pr_window_end_ms: 60.0,
            j_search_end_ms: 80.0,
            st_offset_ms: 60.0,
            st_half_window_ms: 5.0,
        }
    }
}

/// Per-beat isoelectric baseline, J-point, and ST-segment deviation measurement.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeatStMeasurement {
    /// Sample index of the beat's R-peak.
    pub r_peak_idx: usize,
    /// Estimated PR-segment isoelectric baseline amplitude.
    pub isoelectric_level: f64,
    /// Estimated J-point sample index (QRS offset).
    pub j_point_idx: usize,
    /// Sample index corresponding to `J + st_offset_ms`.
    pub st_sample_idx: usize,
    /// ST-segment deviation relative to [`Self::isoelectric_level`] (`> 0` elevation, `< 0` depression).
    pub st_deviation: f64,
}

/// Aggregate ST-segment morphology summary across all measurable beats.
#[derive(Debug, Clone, PartialEq)]
pub struct StSummary {
    /// Individual beat measurements.
    pub beats: Vec<BeatStMeasurement>,
    /// Median ST-segment deviation across beats (robust to single-beat artifact).
    pub median_st_deviation: f64,
    /// Arithmetic mean ST-segment deviation across beats.
    pub mean_st_deviation: f64,
    /// Median PR-segment isoelectric baseline across beats.
    pub median_isoelectric: f64,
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

fn ms_to_samples(ms: f64, sample_rate: f64) -> usize {
    ((ms * 1e-3 * sample_rate).round() as isize).max(0) as usize
}

/// Estimates the PR-segment isoelectric baseline (median amplitude) before a single R-peak.
pub fn estimate_isoelectric_baseline(
    samples: &[f64],
    r_peak: usize,
    sample_rate: f64,
    pr_start_ms: f64,
    pr_end_ms: f64,
) -> Result<f64> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_sample_rate(sample_rate)?;
    validate_finite(samples)?;

    if !pr_start_ms.is_finite() || !pr_end_ms.is_finite() || pr_end_ms < 0.0 || pr_start_ms <= pr_end_ms {
        return Err(BiosignalError::InvalidParameter {
            name: "pr_window_start_ms",
            reason: "PR window must satisfy pr_start_ms > pr_end_ms >= 0",
        });
    }
    if r_peak >= samples.len() {
        return Err(BiosignalError::InvalidParameter {
            name: "r_peak",
            reason: "R-peak index is out of bounds",
        });
    }

    let start_off = ms_to_samples(pr_start_ms, sample_rate);
    let end_off = ms_to_samples(pr_end_ms, sample_rate);
    if r_peak < start_off || start_off <= end_off {
        return Err(BiosignalError::InsufficientSamples {
            required: start_off + 1,
            actual: r_peak + 1,
        });
    }

    let seg = &samples[(r_peak - start_off)..=(r_peak - end_off)];
    Ok(median_slice(seg))
}

/// Locates the J-point after an R-peak by finding the S-wave nadir and detecting where the ascending slope flattens.
fn locate_j_point(samples: &[f64], r_peak: usize, sample_rate: f64, j_search_end_ms: f64) -> usize {
    let s_start = (r_peak + ms_to_samples(10.0, sample_rate)).min(samples.len() - 1);
    let s_end = (r_peak + ms_to_samples(55.0, sample_rate)).min(samples.len() - 1);
    let j_end = (r_peak + ms_to_samples(j_search_end_ms, sample_rate)).min(samples.len() - 1);

    if s_start >= s_end || s_end >= j_end {
        return (r_peak + ms_to_samples(40.0, sample_rate)).min(samples.len() - 1);
    }

    // Find S-wave minimum in [R+10ms, R+55ms]
    let mut s_idx = s_start;
    let mut s_val = samples[s_start];
    for (offset, &val) in samples[s_start..=s_end].iter().enumerate() {
        if val < s_val {
            s_val = val;
            s_idx = s_start + offset;
        }
    }

    // Measure peak ascending slope after S-wave
    let mut max_slope = 0.0_f64;
    for i in s_idx..j_end {
        let slope = (samples[i + 1] - samples[i]).abs();
        if slope > max_slope {
            max_slope = slope;
        }
    }

    if max_slope < 1e-9 {
        return (r_peak + ms_to_samples(40.0, sample_rate)).min(j_end);
    }

    // J-point: first sample after peak-slope point where slope drops below 15% of max_slope
    let flat_thresh = 0.15 * max_slope;
    let mut passed_steep = false;
    for i in s_idx..j_end {
        let slope = (samples[i + 1] - samples[i]).abs();
        if slope >= 0.5 * max_slope {
            passed_steep = true;
        } else if passed_steep && slope <= flat_thresh {
            return i;
        }
    }

    (s_idx + ms_to_samples(20.0, sample_rate)).min(j_end)
}

/// Measures PR-segment isoelectric baseline and J+60ms ST-segment deviation across detected R-peaks.
pub fn measure_st_segments(
    samples: &[f64],
    r_peaks: &[usize],
    sample_rate: f64,
    config: StConfig,
) -> Result<StSummary> {
    if samples.is_empty() || r_peaks.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_sample_rate(sample_rate)?;
    validate_finite(samples)?;

    if !config.pr_window_start_ms.is_finite()
        || !config.pr_window_end_ms.is_finite()
        || config.pr_window_end_ms < 0.0
        || config.pr_window_start_ms <= config.pr_window_end_ms
    {
        return Err(BiosignalError::InvalidParameter {
            name: "pr_window_start_ms",
            reason: "must satisfy pr_window_start_ms > pr_window_end_ms >= 0",
        });
    }
    if !config.j_search_end_ms.is_finite() || config.j_search_end_ms <= 20.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "j_search_end_ms",
            reason: "must be finite and > 20.0 ms",
        });
    }
    if !config.st_offset_ms.is_finite() || config.st_offset_ms < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "st_offset_ms",
            reason: "must be finite and >= 0.0 ms",
        });
    }
    if !config.st_half_window_ms.is_finite() || config.st_half_window_ms < 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "st_half_window_ms",
            reason: "must be finite and >= 0.0 ms",
        });
    }

    let pr_start_off = ms_to_samples(config.pr_window_start_ms, sample_rate);
    let pr_end_off = ms_to_samples(config.pr_window_end_ms, sample_rate);
    let st_off = ms_to_samples(config.st_offset_ms, sample_rate);
    let half_win = ms_to_samples(config.st_half_window_ms, sample_rate);

    let mut beats = Vec::new();

    for &r_idx in r_peaks {
        if r_idx >= samples.len() || r_idx < pr_start_off || pr_start_off <= pr_end_off {
            continue;
        }
        let j_idx = locate_j_point(samples, r_idx, sample_rate, config.j_search_end_ms);
        let st_idx = j_idx + st_off;
        if st_idx + half_win >= samples.len() {
            continue;
        }

        let iso = median_slice(&samples[(r_idx - pr_start_off)..=(r_idx - pr_end_off)]);
        let win_start = st_idx.saturating_sub(half_win);
        let win_end = st_idx + half_win;
        let st_slice = &samples[win_start..=win_end];
        let st_level = st_slice.iter().sum::<f64>() / st_slice.len() as f64;

        beats.push(BeatStMeasurement {
            r_peak_idx: r_idx,
            isoelectric_level: iso,
            j_point_idx: j_idx,
            st_sample_idx: st_idx,
            st_deviation: st_level - iso,
        });
    }

    if beats.is_empty() {
        return Err(BiosignalError::InsufficientSamples {
            required: pr_start_off + st_off + half_win + 1,
            actual: samples.len(),
        });
    }

    let devs: Vec<f64> = beats.iter().map(|b| b.st_deviation).collect();
    let isos: Vec<f64> = beats.iter().map(|b| b.isoelectric_level).collect();
    let mean_st_deviation = devs.iter().sum::<f64>() / devs.len() as f64;

    Ok(StSummary {
        beats,
        median_st_deviation: median_slice(&devs),
        mean_st_deviation,
        median_isoelectric: median_slice(&isos),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_beat_stream(fs: f64, baseline: f64, st_shift: f64) -> (Vec<f64>, Vec<usize>) {
        // 5 seconds at 250 Hz, 4 beats centered at 1.0, 2.0, 3.0, 4.0 s
        let n = (5.0 * fs) as usize;
        let mut x = vec![baseline; n];
        let mut r_peaks = Vec::new();

        for sec in 1..=4 {
            let r = (sec as f64 * fs) as usize;
            r_peaks.push(r);

            for (i, sample) in x.iter_mut().enumerate() {
                let dt_ms = (i as f64 - r as f64) * 1000.0 / fs;
                // Sharp R-peak
                let r_wave = 1.2 * (-0.5 * (dt_ms / 10.0).powi(2)).exp();
                // S-wave around +25 ms
                let s_wave = -0.35 * (-0.5 * ((dt_ms - 25.0) / 8.0).powi(2)).exp();
                // Smooth ST plateau from +45 ms to +140 ms
                let st_plateau = if (45.0..=140.0).contains(&dt_ms) {
                    st_shift
                } else {
                    0.0
                };
                *sample += r_wave + s_wave + st_plateau;
            }
        }

        (x, r_peaks)
    }

    #[test]
    fn detects_st_elevation_and_depression_relative_to_isoelectric_baseline() {
        let fs = 250.0;

        // +0.25 mV ST elevation on a +0.15 mV DC offset
        let (elev_sig, r_peaks) = synthetic_beat_stream(fs, 0.15, 0.25);
        let elev = measure_st_segments(&elev_sig, &r_peaks, fs, StConfig::default()).unwrap();
        assert_eq!(elev.beats.len(), 4);
        assert!((elev.median_isoelectric - 0.15).abs() < 1e-2);
        assert!(
            (elev.median_st_deviation - 0.25).abs() < 0.03,
            "got {}",
            elev.median_st_deviation
        );

        // -0.20 mV ST depression
        let (depr_sig, r_peaks2) = synthetic_beat_stream(fs, -0.05, -0.20);
        let depr = measure_st_segments(&depr_sig, &r_peaks2, fs, StConfig::default()).unwrap();
        assert!((depr.median_isoelectric - (-0.05)).abs() < 1e-2);
        assert!(
            (depr.median_st_deviation - (-0.20)).abs() < 0.03,
            "got {}",
            depr.median_st_deviation
        );
    }

    #[test]
    fn rejects_invalid_morphology_inputs() {
        assert!(measure_st_segments(&[], &[10], 250.0, StConfig::default()).is_err());
        assert!(measure_st_segments(&[0.0; 100], &[], 250.0, StConfig::default()).is_err());
        assert!(estimate_isoelectric_baseline(&[0.0; 100], 50, 250.0, 40.0, 60.0).is_err());
    }
}
