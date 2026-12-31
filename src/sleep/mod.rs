//! Sleep architecture, AASM hypnogram summary metrics (SE, WASO, SOL, REM/NREM ratios),
//! and rule-based single-channel EEG epoch sleep staging.

pub mod staging;

pub use staging::{
    stage_eeg_epoch, stage_eeg_recording, EpochStagingFeatures, SleepStagingConfig, StagedEpoch,
};

use crate::error::{BiosignalError, Result};

/// Standard AASM 30-second (or arbitrary epoch-length) polysomnography sleep stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SleepStage {
    /// Stage W (Wakefulness).
    Wake,
    /// Stage N1 (light non-REM sleep).
    N1,
    /// Stage N2 (intermediate non-REM sleep with spindles/K-complexes).
    N2,
    /// Stage N3 (slow-wave / deep non-REM sleep).
    N3,
    /// Stage R (Rapid Eye Movement sleep).
    Rem,
    /// Unscored or artifact epoch.
    Unknown,
}

impl SleepStage {
    /// Returns `true` for any scored sleep stage (`N1`, `N2`, `N3`, or `Rem`).
    #[inline]
    pub const fn is_sleep(self) -> bool {
        matches!(self, Self::N1 | Self::N2 | Self::N3 | Self::Rem)
    }

    /// Returns `true` for non-REM sleep stages (`N1`, `N2`, or `N3`).
    #[inline]
    pub const fn is_nrem(self) -> bool {
        matches!(self, Self::N1 | Self::N2 | Self::N3)
    }
}

/// Comprehensive overnight sleep architecture metrics derived from a hypnogram.
#[derive(Debug, Clone, PartialEq)]
pub struct HypnogramMetrics {
    /// Total Time in Bed (TIB) in minutes.
    pub time_in_bed_min: f64,
    /// Total Sleep Time (TST = N1 + N2 + N3 + REM) in minutes.
    pub total_sleep_time_min: f64,
    /// Sleep Efficiency (`SE = 100 * TST / TIB`) in percent `[0, 100]`.
    pub sleep_efficiency_pct: f64,
    /// Sleep Onset Latency (SOL) in minutes from lights-out (epoch 0) to first sleep epoch.
    pub sleep_onset_latency_min: Option<f64>,
    /// REM Latency in minutes from sleep onset to first REM epoch.
    pub rem_latency_min: Option<f64>,
    /// Wake After Sleep Onset (WASO) in minutes (wake epochs between first and last sleep epoch).
    pub waso_min: f64,
    /// Total Wake time in minutes.
    pub wake_min: f64,
    /// Stage N1 duration in minutes.
    pub n1_min: f64,
    /// Stage N2 duration in minutes.
    pub n2_min: f64,
    /// Stage N3 (slow-wave sleep) duration in minutes.
    pub n3_min: f64,
    /// Total NREM (`N1 + N2 + N3`) duration in minutes.
    pub nrem_min: f64,
    /// Stage REM duration in minutes.
    pub rem_min: f64,
    /// REM percentage of Total Sleep Time (`0.0` if `TST == 0`).
    pub rem_pct: f64,
    /// NREM percentage of Total Sleep Time (`0.0` if `TST == 0`).
    pub nrem_pct: f64,
    /// Slow-wave sleep (N3) percentage of Total Sleep Time (`0.0` if `TST == 0`).
    pub n3_pct: f64,
    /// Ratio of REM duration to NREM duration (`None` if `NREM == 0`).
    pub rem_to_nrem_ratio: Option<f64>,
    /// Number of epoch-to-epoch stage transitions.
    pub stage_transitions: usize,
}

/// Computes AASM hypnogram metrics from an ordered sequence of sleep stages.
///
/// Typical polysomnography uses `epoch_duration_sec = 30.0`.
pub fn analyze_hypnogram(
    stages: &[SleepStage],
    epoch_duration_sec: f64,
) -> Result<HypnogramMetrics> {
    if stages.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if !epoch_duration_sec.is_finite() || epoch_duration_sec <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "epoch_duration_sec",
            reason: "epoch duration must be finite and > 0.0",
        });
    }

    let epoch_min = epoch_duration_sec / 60.0;
    let time_in_bed_min = stages.len() as f64 * epoch_min;

    let mut wake_epochs = 0usize;
    let mut n1_epochs = 0usize;
    let mut n2_epochs = 0usize;
    let mut n3_epochs = 0usize;
    let mut rem_epochs = 0usize;

    let mut first_sleep_idx: Option<usize> = None;
    let mut last_sleep_idx: Option<usize> = None;
    let mut first_rem_idx: Option<usize> = None;

    for (idx, &stage) in stages.iter().enumerate() {
        match stage {
            SleepStage::Wake => wake_epochs += 1,
            SleepStage::N1 => n1_epochs += 1,
            SleepStage::N2 => n2_epochs += 1,
            SleepStage::N3 => n3_epochs += 1,
            SleepStage::Rem => {
                rem_epochs += 1;
                if first_rem_idx.is_none() {
                    first_rem_idx = Some(idx);
                }
            }
            SleepStage::Unknown => {}
        }

        if stage.is_sleep() {
            if first_sleep_idx.is_none() {
                first_sleep_idx = Some(idx);
            }
            last_sleep_idx = Some(idx);
        }
    }

    let sleep_onset_latency_min = first_sleep_idx.map(|i| i as f64 * epoch_min);
    let rem_latency_min = match (first_sleep_idx, first_rem_idx) {
        (Some(onset), Some(rem)) if rem >= onset => Some((rem - onset) as f64 * epoch_min),
        _ => None,
    };

    let waso_epochs = match (first_sleep_idx, last_sleep_idx) {
        (Some(first), Some(last)) if last > first => stages[first..=last]
            .iter()
            .filter(|&&s| s == SleepStage::Wake)
            .count(),
        _ => 0,
    };

    let stage_transitions = stages.windows(2).filter(|w| w[0] != w[1]).count();

    let wake_min = wake_epochs as f64 * epoch_min;
    let n1_min = n1_epochs as f64 * epoch_min;
    let n2_min = n2_epochs as f64 * epoch_min;
    let n3_min = n3_epochs as f64 * epoch_min;
    let nrem_min = n1_min + n2_min + n3_min;
    let rem_min = rem_epochs as f64 * epoch_min;
    let total_sleep_time_min = nrem_min + rem_min;
    let sleep_efficiency_pct = (total_sleep_time_min / time_in_bed_min) * 100.0;
    let waso_min = waso_epochs as f64 * epoch_min;

    let (rem_pct, nrem_pct, n3_pct) = if total_sleep_time_min > 0.0 {
        (
            (rem_min / total_sleep_time_min) * 100.0,
            (nrem_min / total_sleep_time_min) * 100.0,
            (n3_min / total_sleep_time_min) * 100.0,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    let rem_to_nrem_ratio = if nrem_min > 0.0 {
        Some(rem_min / nrem_min)
    } else {
        None
    };

    Ok(HypnogramMetrics {
        time_in_bed_min,
        total_sleep_time_min,
        sleep_efficiency_pct,
        sleep_onset_latency_min,
        rem_latency_min,
        waso_min,
        wake_min,
        n1_min,
        n2_min,
        n3_min,
        nrem_min,
        rem_min,
        rem_pct,
        nrem_pct,
        n3_pct,
        rem_to_nrem_ratio,
        stage_transitions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_exact_se_waso_sol_and_rem_nrem_ratios() {
        // 20 epochs of 30s = 10.0 min TIB:
        // [0..2]: 2 Wake (SOL = 1.0 min)
        // [2..4]: 2 N1 (1.0 min)
        // [4..10]: 6 N2 (3.0 min)
        // [10..12]: 2 Wake (WASO = 1.0 min)
        // [12..16]: 4 N3 (2.0 min)
        // [16..19]: 3 REM (1.5 min, REM latency = (16 - 2) * 0.5 = 7.0 min)
        // [19]: 1 Wake (final awakening, excluded from WASO)
        let mut hyp = Vec::new();
        hyp.extend([SleepStage::Wake; 2]);
        hyp.extend([SleepStage::N1; 2]);
        hyp.extend([SleepStage::N2; 6]);
        hyp.extend([SleepStage::Wake; 2]);
        hyp.extend([SleepStage::N3; 4]);
        hyp.extend([SleepStage::Rem; 3]);
        hyp.push(SleepStage::Wake);

        let m = analyze_hypnogram(&hyp, 30.0).unwrap();
        assert!((m.time_in_bed_min - 10.0).abs() < 1e-12);
        assert!((m.total_sleep_time_min - 7.5).abs() < 1e-12);
        assert!((m.sleep_efficiency_pct - 75.0).abs() < 1e-12);
        assert_eq!(m.sleep_onset_latency_min, Some(1.0));
        assert_eq!(m.rem_latency_min, Some(7.0));
        assert!((m.waso_min - 1.0).abs() < 1e-12);
        assert!((m.nrem_min - 6.0).abs() < 1e-12);
        assert!((m.rem_min - 1.5).abs() < 1e-12);
        assert!((m.rem_pct - 20.0).abs() < 1e-12);
        assert!((m.nrem_pct - 80.0).abs() < 1e-12);
        assert!((m.rem_to_nrem_ratio.unwrap() - 0.25).abs() < 1e-12);
        assert_eq!(m.stage_transitions, 6);
    }

    #[test]
    fn handles_all_wake_hypnogram_gracefully() {
        let hyp = [SleepStage::Wake; 10];
        let m = analyze_hypnogram(&hyp, 30.0).unwrap();
        assert_eq!(m.total_sleep_time_min, 0.0);
        assert_eq!(m.sleep_efficiency_pct, 0.0);
        assert_eq!(m.sleep_onset_latency_min, None);
        assert_eq!(m.rem_latency_min, None);
        assert_eq!(m.waso_min, 0.0);
        assert_eq!(m.rem_to_nrem_ratio, None);
    }

    #[test]
    fn rejects_empty_hypnogram_and_invalid_epoch_duration() {
        assert_eq!(
            analyze_hypnogram(&[], 30.0),
            Err(BiosignalError::EmptySignal)
        );
        assert!(analyze_hypnogram(&[SleepStage::N2], 0.0).is_err());
        assert!(analyze_hypnogram(&[SleepStage::N2], -30.0).is_err());
    }
}
