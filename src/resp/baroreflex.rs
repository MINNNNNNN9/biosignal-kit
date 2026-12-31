//! Spontaneous Baroreflex Sensitivity (BRS) via the sequence method (Bertinieri et al. 1985).
//!
//! Identifies sequences of `>= min_beats` consecutive heartbeats in which systolic blood pressure
//! (SBP, mmHg) and RR interval (ms, optionally lagged by 0 or 1 beat) simultaneously increase
//! (up-sequences) or simultaneously decrease (down-sequences), and computes the OLS regression
//! slope (`ms / mmHg`) for each qualifying sequence.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Direction of a concordant baroreflex sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrsDirection {
    /// Progressive SBP rise paired with progressive RR lengthening (`+SBP / +RR`).
    Up,
    /// Progressive SBP fall paired with progressive RR shortening (`-SBP / -RR`).
    Down,
}

/// Configuration for spontaneous Baroreflex Sensitivity (BRS) sequence detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrsConfig {
    /// Minimum number of consecutive beats in a sequence (standard: `3`).
    pub min_beats: usize,
    /// Minimum beat-to-beat SBP change in mmHg (standard: `1.0` mmHg).
    pub min_sbp_delta_mmhg: f64,
    /// Minimum beat-to-beat RR change in ms (standard: `4.0`–`5.0` ms).
    pub min_rr_delta_ms: f64,
    /// Minimum Pearson correlation `r` required to accept a sequence (standard: `0.85`).
    pub min_correlation: f64,
    /// Beat lag between SBP and RR (`0` = same beat, `1` = next beat).
    pub beat_lag: usize,
}

impl Default for BrsConfig {
    fn default() -> Self {
        Self {
            min_beats: 3,
            min_sbp_delta_mmhg: 1.0,
            min_rr_delta_ms: 4.0,
            min_correlation: 0.85,
            beat_lag: 0,
        }
    }
}

/// A single qualifying spontaneous baroreflex sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrsSequence {
    /// Starting beat index in the SBP series.
    pub start_beat: usize,
    /// Number of consecutive beats in this sequence.
    pub length: usize,
    /// Up-sequence (`+SBP / +RR`) or down-sequence (`-SBP / -RR`).
    pub direction: BrsDirection,
    /// Linear regression slope `dRR / dSBP` in `ms / mmHg`.
    pub slope_ms_per_mmhg: f64,
    /// Pearson correlation coefficient `r` between SBP and RR within the sequence.
    pub correlation: f64,
}

/// Recording-level summary of spontaneous Baroreflex Sensitivity (BRS).
#[derive(Debug, Clone, PartialEq)]
pub struct BrsSummary {
    /// All qualifying up and down baroreflex sequences.
    pub sequences: Vec<BrsSequence>,
    /// Mean BRS slope across all sequences (`ms / mmHg`), or `None` if no sequences found.
    pub mean_brs_ms_per_mmhg: Option<f64>,
    /// Mean BRS slope across up-sequences (`+SBP / +RR`).
    pub mean_up_brs: Option<f64>,
    /// Mean BRS slope across down-sequences (`-SBP / -RR`).
    pub mean_down_brs: Option<f64>,
    /// Number of up-sequences detected.
    pub up_count: usize,
    /// Number of down-sequences detected.
    pub down_count: usize,
}

fn ols_slope_and_r(x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    let n = x.len() as f64;
    let mx = x.iter().copied().sum::<f64>() / n;
    let my = y.iter().copied().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx <= 1e-15 || syy <= 1e-15 {
        return None;
    }
    let slope = sxy / sxx;
    let r = sxy / (sxx * syy).sqrt();
    Some((slope, r))
}

/// Computes spontaneous Baroreflex Sensitivity (BRS) using the sequence method on paired
/// beat-to-beat systolic blood pressure (`sbp_mmhg`) and RR interval (`rr_ms`) series.
pub fn compute_baroreflex_sequence(
    sbp_mmhg: &[f64],
    rr_ms: &[f64],
    config: BrsConfig,
) -> Result<BrsSummary> {
    if sbp_mmhg.is_empty() || rr_ms.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if sbp_mmhg.len() != rr_ms.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: sbp_mmhg.len(),
            actual: rr_ms.len(),
        });
    }
    validate_finite(sbp_mmhg)?;
    validate_finite(rr_ms)?;

    if config.min_beats < 3 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_beats",
            reason: "must be >= 3",
        });
    }
    if !config.min_sbp_delta_mmhg.is_finite() || config.min_sbp_delta_mmhg <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_sbp_delta_mmhg",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.min_rr_delta_ms.is_finite() || config.min_rr_delta_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_rr_delta_ms",
            reason: "must be finite and > 0.0",
        });
    }
    if !config.min_correlation.is_finite()
        || config.min_correlation <= 0.0
        || config.min_correlation > 1.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "min_correlation",
            reason: "must be finite and in (0.0, 1.0]",
        });
    }

    let n = sbp_mmhg.len();
    if n < config.beat_lag + config.min_beats {
        return Err(BiosignalError::InsufficientSamples {
            required: config.beat_lag + config.min_beats,
            actual: n,
        });
    }

    let usable = n - config.beat_lag;
    let sbp = &sbp_mmhg[..usable];
    let rr = &rr_ms[config.beat_lag..];

    let mut sequences = Vec::new();
    let mut i = 0usize;
    while i + 1 < usable {
        let ds = sbp[i + 1] - sbp[i];
        let dr = rr[i + 1] - rr[i];

        let dir = if ds >= config.min_sbp_delta_mmhg && dr >= config.min_rr_delta_ms {
            Some(BrsDirection::Up)
        } else if ds <= -config.min_sbp_delta_mmhg && dr <= -config.min_rr_delta_ms {
            Some(BrsDirection::Down)
        } else {
            None
        };

        let Some(direction) = dir else {
            i += 1;
            continue;
        };

        let mut end = i + 1;
        while end + 1 < usable {
            let next_ds = sbp[end + 1] - sbp[end];
            let next_dr = rr[end + 1] - rr[end];
            let continues = match direction {
                BrsDirection::Up => {
                    next_ds >= config.min_sbp_delta_mmhg && next_dr >= config.min_rr_delta_ms
                }
                BrsDirection::Down => {
                    next_ds <= -config.min_sbp_delta_mmhg && next_dr <= -config.min_rr_delta_ms
                }
            };
            if continues {
                end += 1;
            } else {
                break;
            }
        }

        let len = end - i + 1;
        if len >= config.min_beats {
            if let Some((slope, r)) = ols_slope_and_r(&sbp[i..=end], &rr[i..=end]) {
                if r >= config.min_correlation && slope > 0.0 {
                    sequences.push(BrsSequence {
                        start_beat: i,
                        length: len,
                        direction,
                        slope_ms_per_mmhg: slope,
                        correlation: r,
                    });
                }
            }
        }
        i = end;
    }

    let up_slopes: Vec<f64> = sequences
        .iter()
        .filter(|s| s.direction == BrsDirection::Up)
        .map(|s| s.slope_ms_per_mmhg)
        .collect();
    let down_slopes: Vec<f64> = sequences
        .iter()
        .filter(|s| s.direction == BrsDirection::Down)
        .map(|s| s.slope_ms_per_mmhg)
        .collect();

    let mean_brs_ms_per_mmhg = (!sequences.is_empty()).then(|| {
        sequences.iter().map(|s| s.slope_ms_per_mmhg).sum::<f64>() / sequences.len() as f64
    });
    let mean_up_brs = (!up_slopes.is_empty())
        .then(|| up_slopes.iter().copied().sum::<f64>() / up_slopes.len() as f64);
    let mean_down_brs = (!down_slopes.is_empty())
        .then(|| down_slopes.iter().copied().sum::<f64>() / down_slopes.len() as f64);

    Ok(BrsSummary {
        up_count: up_slopes.len(),
        down_count: down_slopes.len(),
        sequences,
        mean_brs_ms_per_mmhg,
        mean_up_brs,
        mean_down_brs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_exact_brs_slope_from_up_and_down_sequences() {
        // True baroreflex gain = 12.0 ms/mmHg across one 4-beat up-ramp and one 4-beat down-ramp
        let sbp = [
            120.0, 122.0, 125.0, 128.0, // up (+2, +3, +3)
            127.5, // flat break
            127.5, 125.0, 122.0, 119.0, // down (-2.5, -3, -3)
        ];
        let rr: Vec<f64> = sbp.iter().map(|&p| 800.0 + 12.0 * (p - 120.0)).collect();

        let summary = compute_baroreflex_sequence(&sbp, &rr, BrsConfig::default()).unwrap();
        assert_eq!(summary.up_count, 1);
        assert_eq!(summary.down_count, 1);
        assert!((summary.mean_brs_ms_per_mmhg.unwrap() - 12.0).abs() < 1e-9);
        assert!((summary.mean_up_brs.unwrap() - 12.0).abs() < 1e-9);
        assert!((summary.mean_down_brs.unwrap() - 12.0).abs() < 1e-9);
    }

    #[test]
    fn rejects_invalid_brs_config() {
        assert!(compute_baroreflex_sequence(
            &[120.0; 10],
            &[800.0; 10],
            BrsConfig {
                min_beats: 2,
                ..BrsConfig::default()
            }
        )
        .is_err());
    }
}
