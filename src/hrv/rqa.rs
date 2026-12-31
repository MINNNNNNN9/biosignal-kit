//! Recurrence Quantification Analysis (RQA) for nonlinear HRV and physiological time-series dynamics.
//!
//! Constructs a Takens delay-coordinate embedding, builds the binary recurrence matrix
//! (excluding the main identity diagonal), and extracts canonical RQA complexity measures
//! (Webber & Zbilut 1994; Marwan et al. 2007).

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;
use crate::stats::std_dev;

/// Phase-space distance metric for recurrence thresholding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceNorm {
    /// Euclidean ($L_2$) norm.
    Euclidean,
    /// Chebyshev / maximum ($L_\infty$) norm.
    Chebyshev,
}

/// Strategy for selecting the recurrence threshold $\varepsilon$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RecurrenceThreshold {
    /// Fixed absolute distance radius $\varepsilon > 0$.
    Absolute(f64),
    /// Fraction `k > 0` of the input series standard deviation (`k * SD`).
    StdFraction(f64),
}

/// Configuration for Recurrence Quantification Analysis (RQA).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RqaConfig {
    /// Embedding dimension `m >= 1` (commonly `3`–`10` for RR series).
    pub embedding_dim: usize,
    /// Embedding lag `tau >= 1` in samples/beats.
    pub delay: usize,
    /// Recurrence distance threshold strategy.
    pub threshold: RecurrenceThreshold,
    /// Minimum diagonal/vertical line length `l_min >= 2` (default `2`).
    pub min_line_length: usize,
    /// Distance norm in embedded phase space.
    pub norm: DistanceNorm,
}

impl Default for RqaConfig {
    fn default() -> Self {
        Self {
            embedding_dim: 3,
            delay: 1,
            threshold: RecurrenceThreshold::StdFraction(0.5),
            min_line_length: 2,
            norm: DistanceNorm::Euclidean,
        }
    }
}

/// Canonical Recurrence Quantification Analysis (RQA) metrics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RqaMetrics {
    /// Effective recurrence threshold $\varepsilon$ used.
    pub threshold_used: f64,
    /// Number of embedded phase-space state vectors `N_emb`.
    pub embedded_points: usize,
    /// Recurrence Rate (REC): fraction of off-diagonal pairs with distance $\le \varepsilon$.
    pub recurrence_rate: f64,
    /// Determinism (DET): fraction of recurrent points forming diagonal lines of length $\ge l_{\min}$.
    pub determinism: f64,
    /// Mean diagonal line length $L_{\text{mean}}$ (for lines $\ge l_{\min}$; `0.0` if none).
    pub mean_diagonal_length: f64,
    /// Longest diagonal line length $L_{\max}$ (excluding the main diagonal).
    pub max_diagonal_length: usize,
    /// Shannon entropy (nats) of the diagonal line length distribution (`ENTR`).
    pub diagonal_entropy: f64,
    /// Laminarity (LAM): fraction of recurrent points forming vertical lines of length $\ge l_{\min}$.
    pub laminarity: f64,
    /// Trapping Time (TT): mean vertical line length (for lines $\ge l_{\min}$; `0.0` if none).
    pub trapping_time: f64,
}

fn state_distance(
    series: &[f64],
    i: usize,
    j: usize,
    m: usize,
    tau: usize,
    norm: DistanceNorm,
) -> f64 {
    match norm {
        DistanceNorm::Euclidean => {
            let mut sum_sq = 0.0;
            for k in 0..m {
                let d = series[i + k * tau] - series[j + k * tau];
                sum_sq += d * d;
            }
            sum_sq.sqrt()
        }
        DistanceNorm::Chebyshev => {
            let mut max_d = 0.0_f64;
            for k in 0..m {
                let d = (series[i + k * tau] - series[j + k * tau]).abs();
                if d > max_d {
                    max_d = d;
                }
            }
            max_d
        }
    }
}

/// Computes Recurrence Quantification Analysis (RQA) metrics on a 1D time series
/// (such as NN/RR intervals in milliseconds).
pub fn compute_rqa(series: &[f64], config: RqaConfig) -> Result<RqaMetrics> {
    if series.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(series)?;

    if config.embedding_dim == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "embedding_dim",
            reason: "must be >= 1",
        });
    }
    if config.delay == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "delay",
            reason: "must be >= 1",
        });
    }
    if config.min_line_length < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "min_line_length",
            reason: "must be >= 2",
        });
    }

    let span = (config.embedding_dim - 1) * config.delay;
    if series.len() <= span + 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: span + 3,
            actual: series.len(),
        });
    }
    let n_emb = series.len() - span;

    let eps = match config.threshold {
        RecurrenceThreshold::Absolute(r) => {
            if !r.is_finite() || r <= 0.0 {
                return Err(BiosignalError::InvalidParameter {
                    name: "threshold",
                    reason: "absolute recurrence threshold must be finite and > 0.0",
                });
            }
            r
        }
        RecurrenceThreshold::StdFraction(frac) => {
            if !frac.is_finite() || frac <= 0.0 {
                return Err(BiosignalError::InvalidParameter {
                    name: "threshold",
                    reason: "standard-deviation fraction must be finite and > 0.0",
                });
            }
            let sd = std_dev(series)?;
            if sd <= 0.0 {
                1e-12
            } else {
                frac * sd
            }
        }
    };

    // Build flat n_emb x n_emb binary recurrence matrix (excluding main diagonal i == j).
    let mut rec = vec![false; n_emb * n_emb];
    let mut rec_count = 0usize;
    for i in 0..n_emb {
        for j in (i + 1)..n_emb {
            if state_distance(series, i, j, config.embedding_dim, config.delay, config.norm) <= eps
            {
                rec[i * n_emb + j] = true;
                rec[j * n_emb + i] = true;
                rec_count += 2;
            }
        }
    }

    let total_off_diag = n_emb * (n_emb - 1);
    let recurrence_rate = rec_count as f64 / total_off_diag as f64;

    // Diagonal lines (upper triangle only; lower triangle is symmetric).
    let mut diag_hist: Vec<usize> = vec![0; n_emb + 1];
    let mut max_diagonal_length = 0usize;
    for offset in 1..n_emb {
        let mut run = 0usize;
        for i in 0..(n_emb - offset) {
            if rec[i * n_emb + (i + offset)] {
                run += 1;
            } else if run > 0 {
                if run >= config.min_line_length {
                    diag_hist[run] += 2; // count both upper and lower symmetric diagonals
                    if run > max_diagonal_length {
                        max_diagonal_length = run;
                    }
                }
                run = 0;
            }
        }
        if run >= config.min_line_length {
            diag_hist[run] += 2;
            if run > max_diagonal_length {
                max_diagonal_length = run;
            }
        }
    }

    let mut diag_points = 0usize;
    let mut diag_lines = 0usize;
    for (len, &cnt) in diag_hist.iter().enumerate().skip(config.min_line_length) {
        if cnt > 0 {
            diag_points += len * cnt;
            diag_lines += cnt;
        }
    }

    let determinism = if rec_count > 0 {
        diag_points as f64 / rec_count as f64
    } else {
        0.0
    };
    let mean_diagonal_length = if diag_lines > 0 {
        diag_points as f64 / diag_lines as f64
    } else {
        0.0
    };
    let mut diagonal_entropy = 0.0;
    if diag_lines > 0 {
        let total_f = diag_lines as f64;
        for &cnt in diag_hist.iter().skip(config.min_line_length) {
            if cnt > 0 {
                let p = cnt as f64 / total_f;
                diagonal_entropy -= p * p.ln();
            }
        }
    }

    // Vertical lines across all columns (excluding main diagonal which is false).
    let mut vert_points = 0usize;
    let mut vert_lines = 0usize;
    for col in 0..n_emb {
        let mut run = 0usize;
        for row in 0..n_emb {
            if rec[row * n_emb + col] {
                run += 1;
            } else if run > 0 {
                if run >= config.min_line_length {
                    vert_points += run;
                    vert_lines += 1;
                }
                run = 0;
            }
        }
        if run >= config.min_line_length {
            vert_points += run;
            vert_lines += 1;
        }
    }

    let laminarity = if rec_count > 0 {
        vert_points as f64 / rec_count as f64
    } else {
        0.0
    };
    let trapping_time = if vert_lines > 0 {
        vert_points as f64 / vert_lines as f64
    } else {
        0.0
    };

    Ok(RqaMetrics {
        threshold_used: eps,
        embedded_points: n_emb,
        recurrence_rate,
        determinism,
        mean_diagonal_length,
        max_diagonal_length,
        diagonal_entropy,
        laminarity,
        trapping_time,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;
    use std::f64::consts::TAU;

    #[test]
    fn periodic_series_has_much_higher_determinism_than_white_noise() {
        let n = 120;
        let periodic: Vec<f64> = (0..n)
            .map(|i| 850.0 + 40.0 * (TAU * i as f64 / 12.0).sin())
            .collect();

        let mut rng = DeterministicRng::new(42);
        let noise: Vec<f64> = (0..n).map(|_| 850.0 + 40.0 * rng.next_gaussian()).collect();

        let cfg = RqaConfig::default();
        let rqa_per = compute_rqa(&periodic, cfg).unwrap();
        let rqa_noi = compute_rqa(&noise, cfg).unwrap();

        assert!(
            rqa_per.determinism > 0.90,
            "expected periodic DET > 0.90, got {}",
            rqa_per.determinism
        );
        assert!(
            rqa_per.determinism > rqa_noi.determinism + 0.30,
            "expected periodic DET ({}) >> noise DET ({})",
            rqa_per.determinism,
            rqa_noi.determinism
        );
        assert!(rqa_per.max_diagonal_length > rqa_noi.max_diagonal_length);
    }

    #[test]
    fn rejects_invalid_embedding_and_threshold() {
        let data = vec![800.0; 20];
        assert!(compute_rqa(
            &data,
            RqaConfig {
                embedding_dim: 0,
                ..RqaConfig::default()
            }
        )
        .is_err());
        assert!(compute_rqa(
            &data,
            RqaConfig {
                threshold: RecurrenceThreshold::Absolute(-1.0),
                ..RqaConfig::default()
            }
        )
        .is_err());
    }
}
