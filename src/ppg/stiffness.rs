//! Digital Volume Pulse (DVP) arterial stiffness indices derived from PPG pulse waveforms:
//! Stiffness Index (SI), Reflection Index (RI), Augmentation Index (AIx), and Inflection Point Area (IPA).

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Per-beat arterial stiffness metrics extracted from a single PPG pulse cycle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeatStiffness {
    /// Sample index of the primary systolic peak.
    pub systolic_peak_idx: usize,
    /// Sample index of the dicrotic notch (minimum between systolic and diastolic peaks).
    pub dicrotic_notch_idx: usize,
    /// Sample index of the secondary (reflected) diastolic peak.
    pub diastolic_peak_idx: usize,
    /// Peak-to-peak time `delta_t_sec` between systolic and diastolic peaks (seconds).
    pub delta_t_sec: f64,
    /// Stiffness Index `SI = subject_height_m / delta_t_sec` in m/s (Millasseau et al. 2002).
    pub stiffness_index_m_s: f64,
    /// Reflection Index `RI = (h_diastolic / h_systolic) * 100` in percent.
    pub reflection_index_pct: f64,
    /// Augmentation Index `AIx = ((h_diastolic - h_systolic) / h_systolic) * 100` in percent.
    pub augmentation_index_pct: f64,
    /// Inflection Point Area ratio `IPA = area_diastolic / area_systolic`.
    pub inflection_point_area: f64,
}

/// Recording-level summary of PPG arterial stiffness metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct ArterialStiffnessSummary {
    /// Individual beat measurements.
    pub beats: Vec<BeatStiffness>,
    /// Mean Stiffness Index (m/s).
    pub mean_stiffness_index_m_s: f64,
    /// Mean Reflection Index (%).
    pub mean_reflection_index_pct: f64,
    /// Mean Augmentation Index (%).
    pub mean_augmentation_index_pct: f64,
    /// Mean Inflection Point Area ratio.
    pub mean_ipa: f64,
}

/// Extracts Digital Volume Pulse (DVP) arterial stiffness indices (`SI`, `RI`, `AIx`, `IPA`)
/// across consecutive pulse cycles delimited by `pulse_onsets` (diastolic feet) and `systolic_peaks`.
///
/// `subject_height_m` must be in meters (e.g., `1.72`).
pub fn analyze_arterial_stiffness(
    ppg: &[f64],
    sample_rate: f64,
    pulse_onsets: &[usize],
    systolic_peaks: &[usize],
    subject_height_m: f64,
) -> Result<ArterialStiffnessSummary> {
    validate_sample_rate(sample_rate)?;
    if ppg.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(ppg)?;
    if !subject_height_m.is_finite() || subject_height_m <= 0.3 || subject_height_m > 3.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "subject_height_m",
            reason: "subject height must be finite and within (0.3, 3.0] meters",
        });
    }
    if pulse_onsets.len() < 2 || systolic_peaks.is_empty() {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: pulse_onsets.len(),
        });
    }

    let min_notch_delay = ((0.060 * sample_rate).round() as usize).max(1);
    let mut beats = Vec::new();

    for w in pulse_onsets.windows(2) {
        let onset = w[0];
        let next_onset = w[1];
        if onset >= ppg.len() || next_onset >= ppg.len() || next_onset <= onset + 4 {
            continue;
        }

        // Find the systolic peak belonging to this beat cycle
        let Some(&sys_idx) = systolic_peaks
            .iter()
            .find(|&&p| p > onset && p < next_onset)
        else {
            continue;
        };

        let search_start = sys_idx + min_notch_delay;
        let search_end = next_onset.saturating_sub(2);
        if search_start + 2 >= search_end {
            continue;
        }

        // Locate local diastolic peak (first prominent local maximum after systolic peak)
        let mut dias_idx: Option<usize> = None;
        for i in (search_start + 1)..search_end {
            if ppg[i] >= ppg[i - 1] && ppg[i] > ppg[i + 1] {
                dias_idx = Some(i);
                break;
            }
        }
        let Some(dias_idx) = dias_idx else {
            continue;
        };

        // Locate dicrotic notch as minimum between systolic peak and diastolic peak
        let mut notch_idx = sys_idx + 1;
        let mut notch_val = f64::INFINITY;
        for (i, &v) in ppg.iter().enumerate().take(dias_idx).skip(sys_idx + 1) {
            if v < notch_val {
                notch_val = v;
                notch_idx = i;
            }
        }

        let base = ppg[onset].min(ppg[next_onset]);
        let h_sys = ppg[sys_idx] - base;
        let h_dias = ppg[dias_idx] - base;
        if h_sys <= 1e-12 || h_dias <= 0.0 {
            continue;
        }

        let delta_t_sec = (dias_idx - sys_idx) as f64 / sample_rate;
        if delta_t_sec <= 0.0 {
            continue;
        }

        let stiffness_index_m_s = subject_height_m / delta_t_sec;
        let reflection_index_pct = (h_dias / h_sys) * 100.0;
        let augmentation_index_pct = ((h_dias - h_sys) / h_sys) * 100.0;

        let area_sys: f64 = ppg[onset..=notch_idx]
            .iter()
            .map(|&v| (v - base).max(0.0))
            .sum();
        let area_dias: f64 = ppg[notch_idx..=next_onset]
            .iter()
            .map(|&v| (v - base).max(0.0))
            .sum();
        let inflection_point_area = if area_sys > 1e-12 {
            area_dias / area_sys
        } else {
            0.0
        };

        beats.push(BeatStiffness {
            systolic_peak_idx: sys_idx,
            dicrotic_notch_idx: notch_idx,
            diastolic_peak_idx: dias_idx,
            delta_t_sec,
            stiffness_index_m_s,
            reflection_index_pct,
            augmentation_index_pct,
            inflection_point_area,
        });
    }

    if beats.is_empty() {
        return Err(BiosignalError::InsufficientSamples {
            required: 1,
            actual: 0,
        });
    }

    let inv = 1.0 / beats.len() as f64;
    let mean_stiffness_index_m_s = beats.iter().map(|b| b.stiffness_index_m_s).sum::<f64>() * inv;
    let mean_reflection_index_pct = beats.iter().map(|b| b.reflection_index_pct).sum::<f64>() * inv;
    let mean_augmentation_index_pct =
        beats.iter().map(|b| b.augmentation_index_pct).sum::<f64>() * inv;
    let mean_ipa = beats.iter().map(|b| b.inflection_point_area).sum::<f64>() * inv;

    Ok(ArterialStiffnessSummary {
        beats,
        mean_stiffness_index_m_s,
        mean_reflection_index_pct,
        mean_augmentation_index_pct,
        mean_ipa,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ppg::analyze_ppg;
    use crate::synth::ppg::{generate_ppg, PpgConfig};

    #[test]
    fn extracts_stiffness_and_reflection_indices_from_synthetic_ppg() {
        let ppg = generate_ppg(&PpgConfig {
            pulse_rate_bpm: 65.0,
            duration_secs: 10.0,
            sample_rate: 100.0,
            dicrotic_ratio: 0.45,
            noise_std: 0.0,
            seed: 12,
        })
        .unwrap();

        let feat = analyze_ppg(ppg.signal.samples(), 100.0).unwrap();
        let summary = analyze_arterial_stiffness(
            ppg.signal.samples(),
            100.0,
            &feat.pulse_onsets,
            &feat.systolic_peaks,
            1.75,
        )
        .unwrap();

        assert!(summary.beats.len() >= 6);
        assert!(
            summary.mean_stiffness_index_m_s > 3.0 && summary.mean_stiffness_index_m_s < 18.0,
            "unexpected SI: {}",
            summary.mean_stiffness_index_m_s
        );
        assert!(
            summary.mean_reflection_index_pct > 25.0 && summary.mean_reflection_index_pct < 75.0,
            "unexpected RI: {}",
            summary.mean_reflection_index_pct
        );
        assert!(summary.mean_ipa > 0.0);
    }

    #[test]
    fn rejects_invalid_height_and_empty_onsets() {
        assert!(analyze_arterial_stiffness(&[0.0; 100], 100.0, &[0, 50], &[15], 0.1).is_err());
        assert!(analyze_arterial_stiffness(&[0.0; 100], 100.0, &[0], &[15], 1.75).is_err());
    }
}
