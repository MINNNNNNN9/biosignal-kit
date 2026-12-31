//! RR-interval cardiac rhythm screening: bradycardia, tachycardia, sinus pauses,
//! and atrial fibrillation (AF) irregularity indices (normalized RMSSD, Shannon entropy, TPR).

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// High-level cardiac rhythm screening categories derived from RR intervals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhythmClass {
    /// Regular rhythm within standard resting heart rate limits.
    NormalSinus,
    /// Mean heart rate below `bradycardia_bpm`.
    SinusBradycardia,
    /// Mean heart rate above `tachycardia_bpm`.
    SinusTachycardia,
    /// Marked beat-to-beat irregularity consistent with suspected atrial fibrillation.
    IrregularAfSuspected,
    /// One or more RR intervals exceed `pause_threshold_ms`.
    PauseDetected,
}

/// Threshold configuration for RR-interval rhythm screening.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArrhythmiaConfig {
    /// Heart rate threshold (BPM) below which bradycardia is flagged (default `60.0`).
    pub bradycardia_bpm: f64,
    /// Heart rate threshold (BPM) above which tachycardia is flagged (default `100.0`).
    pub tachycardia_bpm: f64,
    /// Single RR interval duration (ms) above which a pause is flagged (default `2000.0`).
    pub pause_threshold_ms: f64,
    /// Normalized RMSSD (`RMSSD / mean_rr`) threshold for AF screening (default `0.10`).
    pub af_rmssd_ratio_threshold: f64,
    /// Shannon entropy (normalized `[0, 1]`) threshold for AF screening (default `0.55`).
    pub af_shannon_entropy_threshold: f64,
}

impl Default for ArrhythmiaConfig {
    fn default() -> Self {
        Self {
            bradycardia_bpm: 60.0,
            tachycardia_bpm: 100.0,
            pause_threshold_ms: 2000.0,
            af_rmssd_ratio_threshold: 0.10,
            af_shannon_entropy_threshold: 0.55,
        }
    }
}

/// Quantitative RR-interval rhythm screening report.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrhythmiaScreening {
    /// Mean heart rate in beats per minute.
    pub mean_hr_bpm: f64,
    /// Minimum instantaneous heart rate (`60_000 / max_rr_ms`).
    pub min_hr_bpm: f64,
    /// Maximum instantaneous heart rate (`60_000 / min_rr_ms`).
    pub max_hr_bpm: f64,
    /// Longest RR interval in milliseconds.
    pub max_rr_ms: f64,
    /// Coefficient of variation (`SDNN / mean_rr`).
    pub rr_cv: f64,
    /// Normalized RMSSD (`RMSSD / mean_rr`).
    pub rmssd_ratio: f64,
    /// Normalized 16-bin histogram Shannon entropy in `[0.0, 1.0]`.
    pub shannon_entropy: f64,
    /// Turning Point Ratio (fraction of interior beats that are local extrema).
    pub turning_point_ratio: f64,
    /// Composite AF irregularity score in `[0.0, 1.0]`.
    pub af_irregularity_score: f64,
    /// Primary rhythm classification.
    pub primary_class: RhythmClass,
    /// All triggered screening flags (empty or `[NormalSinus]` when normal).
    pub flags: Vec<RhythmClass>,
}

fn validate_config(config: &ArrhythmiaConfig) -> Result<()> {
    if !config.bradycardia_bpm.is_finite()
        || !config.tachycardia_bpm.is_finite()
        || config.bradycardia_bpm <= 0.0
        || config.tachycardia_bpm <= config.bradycardia_bpm
    {
        return Err(BiosignalError::InvalidParameter {
            name: "bradycardia_bpm/tachycardia_bpm",
            reason: "must satisfy 0 < bradycardia_bpm < tachycardia_bpm",
        });
    }
    if !config.pause_threshold_ms.is_finite() || config.pause_threshold_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "pause_threshold_ms",
            reason: "must be finite and > 0",
        });
    }
    if !config.af_rmssd_ratio_threshold.is_finite() || config.af_rmssd_ratio_threshold <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "af_rmssd_ratio_threshold",
            reason: "must be finite and > 0",
        });
    }
    if !config.af_shannon_entropy_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.af_shannon_entropy_threshold)
    {
        return Err(BiosignalError::InvalidParameter {
            name: "af_shannon_entropy_threshold",
            reason: "must be in [0.0, 1.0]",
        });
    }
    Ok(())
}

/// Screens an RR-interval series (in milliseconds) for rate abnormalities, pauses,
/// and beat-to-beat irregularity associated with atrial fibrillation.
pub fn screen_rr_rhythm(
    rr_ms: &[f64],
    config: &ArrhythmiaConfig,
) -> Result<ArrhythmiaScreening> {
    if rr_ms.len() < 5 {
        return Err(BiosignalError::InsufficientSamples {
            required: 5,
            actual: rr_ms.len(),
        });
    }
    validate_finite(rr_ms)?;
    validate_config(config)?;

    for &rr in rr_ms {
        if rr <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "rr_ms",
                reason: "all RR intervals must be strictly positive",
            });
        }
    }

    let n = rr_ms.len() as f64;
    let mean_rr = rr_ms.iter().sum::<f64>() / n;
    let min_rr = rr_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_rr = rr_ms.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let mean_hr_bpm = 60_000.0 / mean_rr;
    let min_hr_bpm = 60_000.0 / max_rr;
    let max_hr_bpm = 60_000.0 / min_rr;

    let var = rr_ms
        .iter()
        .map(|&r| {
            let d = r - mean_rr;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    let sdnn = var.sqrt();
    let rr_cv = sdnn / mean_rr;

    let diff_sq_sum: f64 = rr_ms.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    let rmssd = (diff_sq_sum / (rr_ms.len() - 1) as f64).sqrt();
    let rmssd_ratio = rmssd / mean_rr;

    // Normalized 16-bin histogram Shannon entropy
    const BINS: usize = 16;
    let range = max_rr - min_rr;
    let shannon_entropy = if range <= 1e-9 {
        0.0
    } else {
        let mut counts = [0usize; BINS];
        for &r in rr_ms {
            let idx = (((r - min_rr) / range) * (BINS as f64)).floor() as usize;
            counts[idx.min(BINS - 1)] += 1;
        }
        let h: f64 = counts
            .iter()
            .filter(|&&c| c > 0)
            .map(|&c| {
                let p = c as f64 / n;
                -p * p.ln()
            })
            .sum();
        (h / (BINS as f64).ln()).clamp(0.0, 1.0)
    };

    // Turning Point Ratio (TPR)
    let mut turning_points = 0usize;
    for w in rr_ms.windows(3) {
        if (w[1] > w[0] && w[1] > w[2]) || (w[1] < w[0] && w[1] < w[2]) {
            turning_points += 1;
        }
    }
    let turning_point_ratio = turning_points as f64 / (rr_ms.len() - 2) as f64;

    let rmssd_score = (rmssd_ratio / (config.af_rmssd_ratio_threshold * 1.5)).clamp(0.0, 1.0);
    let cv_score = (rr_cv / 0.15).clamp(0.0, 1.0);
    let af_irregularity_score =
        (0.50 * rmssd_score + 0.30 * shannon_entropy + 0.20 * cv_score).clamp(0.0, 1.0);

    let mut flags = Vec::new();
    let is_af = rmssd_ratio >= config.af_rmssd_ratio_threshold
        && shannon_entropy >= config.af_shannon_entropy_threshold;

    if max_rr >= config.pause_threshold_ms {
        flags.push(RhythmClass::PauseDetected);
    }
    if is_af {
        flags.push(RhythmClass::IrregularAfSuspected);
    }
    if mean_hr_bpm < config.bradycardia_bpm {
        flags.push(RhythmClass::SinusBradycardia);
    } else if mean_hr_bpm > config.tachycardia_bpm {
        flags.push(RhythmClass::SinusTachycardia);
    }

    let primary_class = if flags.is_empty() {
        flags.push(RhythmClass::NormalSinus);
        RhythmClass::NormalSinus
    } else if is_af {
        RhythmClass::IrregularAfSuspected
    } else {
        flags[0]
    };

    Ok(ArrhythmiaScreening {
        mean_hr_bpm,
        min_hr_bpm,
        max_hr_bpm,
        max_rr_ms: max_rr,
        rr_cv,
        rmssd_ratio,
        shannon_entropy,
        turning_point_ratio,
        af_irregularity_score,
        primary_class,
        flags,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;

    #[test]
    fn classifies_normal_sinus_bradycardia_tachycardia_and_pause() {
        let normal = vec![850.0, 860.0, 845.0, 855.0, 850.0, 848.0, 852.0, 850.0];
        let s_norm = screen_rr_rhythm(&normal, &ArrhythmiaConfig::default()).unwrap();
        assert_eq!(s_norm.primary_class, RhythmClass::NormalSinus);
        assert!(s_norm.af_irregularity_score < 0.4);

        let brady = vec![1250.0; 10];
        let s_brady = screen_rr_rhythm(&brady, &ArrhythmiaConfig::default()).unwrap();
        assert_eq!(s_brady.primary_class, RhythmClass::SinusBradycardia);
        assert!((s_brady.mean_hr_bpm - 48.0).abs() < 1e-6);

        let tachy = vec![500.0; 10];
        let s_tachy = screen_rr_rhythm(&tachy, &ArrhythmiaConfig::default()).unwrap();
        assert_eq!(s_tachy.primary_class, RhythmClass::SinusTachycardia);
        assert!((s_tachy.mean_hr_bpm - 120.0).abs() < 1e-6);

        let pause = vec![800.0, 810.0, 2300.0, 805.0, 795.0, 800.0];
        let s_pause = screen_rr_rhythm(&pause, &ArrhythmiaConfig::default()).unwrap();
        assert!(s_pause.flags.contains(&RhythmClass::PauseDetected));
    }

    #[test]
    fn detects_irregular_af_like_rr_series() {
        let mut rng = DeterministicRng::new(2026);
        let af_rr: Vec<f64> = (0..60)
            .map(|_| (720.0 + 180.0 * rng.next_gaussian()).clamp(380.0, 1250.0))
            .collect();
        let res = screen_rr_rhythm(&af_rr, &ArrhythmiaConfig::default()).unwrap();
        assert_eq!(res.primary_class, RhythmClass::IrregularAfSuspected);
        assert!(res.rmssd_ratio > 0.15);
        assert!(res.shannon_entropy > 0.65);
        assert!(res.af_irregularity_score > 0.70);
    }

    #[test]
    fn rejects_invalid_rr_inputs() {
        assert!(screen_rr_rhythm(&[800.0; 3], &ArrhythmiaConfig::default()).is_err());
        assert!(screen_rr_rhythm(&[800.0, -10.0, 800.0, 800.0, 800.0], &ArrhythmiaConfig::default()).is_err());
    }
}
