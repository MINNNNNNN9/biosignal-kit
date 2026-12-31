//! Respiratory Sinus Arrhythmia (RSA) cardiorespiratory coupling analysis:
//! Grossman peak-to-valley breath-cycle RR/HR excursion and Porges-Bohrer
//! respiratory-band log-variance (`ln(ms^2)`).

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::resp::analyze_respiration;
use crate::signal::{validate_finite, validate_sample_rate};

/// Per-breath peak-to-valley Respiratory Sinus Arrhythmia measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct RsaBreath {
    /// Breath cycle start time in seconds.
    pub start_sec: f64,
    /// Breath cycle end time in seconds.
    pub end_sec: f64,
    /// Shortest RR interval within the breath cycle (ms, typically during inspiration).
    pub min_rr_ms: f64,
    /// Longest RR interval within the breath cycle (ms, typically during expiration).
    pub max_rr_ms: f64,
    /// Peak-to-valley RR amplitude (`max_rr_ms - min_rr_ms`, ms).
    pub rsa_rr_ms: f64,
    /// Inspiration-to-expiration heart rate excursion (`60000/min_rr - 60000/max_rr`, BPM).
    pub rsa_hr_bpm: f64,
}

/// Summary of Respiratory Sinus Arrhythmia across a synchronized ECG/respiration recording.
#[derive(Debug, Clone, PartialEq)]
pub struct RsaSummary {
    /// Per-breath peak-to-valley measurements.
    pub breaths: Vec<RsaBreath>,
    /// Mean peak-to-valley RR excursion across valid breaths in milliseconds.
    pub mean_rsa_rr_ms: Option<f64>,
    /// Mean peak-to-valley heart rate excursion across valid breaths in BPM.
    pub mean_rsa_hr_bpm: Option<f64>,
    /// Porges-Bohrer RSA metric: natural log of respiratory-band (`0.12..=0.40 Hz`) RR variance (`ln(ms^2)`).
    pub porges_bohrer_ln_ms2: Option<f64>,
}

/// Computes Respiratory Sinus Arrhythmia (RSA) from monotonically increasing R-peak
/// timestamps (seconds) and a simultaneously recorded respiration waveform.
pub fn compute_rsa(
    r_peak_times_sec: &[f64],
    resp_samples: &[f64],
    resp_sample_rate: f64,
) -> Result<RsaSummary> {
    validate_sample_rate(resp_sample_rate)?;
    if r_peak_times_sec.len() < 4 {
        return Err(BiosignalError::InsufficientSamples {
            required: 4,
            actual: r_peak_times_sec.len(),
        });
    }
    validate_finite(r_peak_times_sec)?;
    for w in r_peak_times_sec.windows(2) {
        if w[1] <= w[0] {
            return Err(BiosignalError::InvalidParameter {
                name: "r_peak_times_sec",
                reason: "R-peak timestamps must be strictly increasing",
            });
        }
    }

    let resp_feat = analyze_respiration(resp_samples, resp_sample_rate)?;

    // Build beat-to-beat RR intervals (ms) anchored at interval midpoints.
    let mut beat_times = Vec::with_capacity(r_peak_times_sec.len() - 1);
    let mut rr_ms = Vec::with_capacity(r_peak_times_sec.len() - 1);
    for w in r_peak_times_sec.windows(2) {
        beat_times.push(0.5 * (w[0] + w[1]));
        rr_ms.push((w[1] - w[0]) * 1000.0);
    }

    // 1. Grossman Peak-to-Valley RSA over consecutive breath cycles (trough-to-trough).
    let cycle_bounds: Vec<f64> = if resp_feat.troughs.len() >= 2 {
        resp_feat
            .troughs
            .iter()
            .map(|&idx| idx as f64 / resp_sample_rate)
            .collect()
    } else {
        resp_feat
            .peaks
            .iter()
            .map(|&idx| idx as f64 / resp_sample_rate)
            .collect()
    };

    let mut breaths = Vec::new();
    for pair in cycle_bounds.windows(2) {
        let t_start = pair[0];
        let t_end = pair[1];
        let mut min_rr = f64::INFINITY;
        let mut max_rr = f64::NEG_INFINITY;
        let mut count = 0usize;

        for (&bt, &rr) in beat_times.iter().zip(rr_ms.iter()) {
            if bt >= t_start && bt <= t_end {
                if rr < min_rr {
                    min_rr = rr;
                }
                if rr > max_rr {
                    max_rr = rr;
                }
                count += 1;
            }
        }

        if count >= 2 && min_rr > 0.0 && max_rr >= min_rr {
            let rsa_rr_ms = max_rr - min_rr;
            let rsa_hr_bpm = (60_000.0 / min_rr) - (60_000.0 / max_rr);
            breaths.push(RsaBreath {
                start_sec: t_start,
                end_sec: t_end,
                min_rr_ms: min_rr,
                max_rr_ms: max_rr,
                rsa_rr_ms,
                rsa_hr_bpm,
            });
        }
    }

    let (mean_rsa_rr_ms, mean_rsa_hr_bpm) = if !breaths.is_empty() {
        let m = breaths.len() as f64;
        (
            Some(breaths.iter().map(|b| b.rsa_rr_ms).sum::<f64>() / m),
            Some(breaths.iter().map(|b| b.rsa_hr_bpm).sum::<f64>() / m),
        )
    } else {
        (None, None)
    };

    // 2. Porges-Bohrer respiratory-band (0.12..=0.40 Hz) log-variance on 4 Hz uniform RR grid.
    let t0 = beat_times[0];
    let t1 = *beat_times.last().unwrap();
    let grid_fs = 4.0;
    let porges_bohrer_ln_ms2 = if t1 - t0 >= 8.0 {
        let n_grid = ((t1 - t0) * grid_fs).floor() as usize + 1;
        let mut uniform_rr = Vec::with_capacity(n_grid);
        let mut seg = 0usize;
        for i in 0..n_grid {
            let tg = t0 + i as f64 / grid_fs;
            while seg + 1 < beat_times.len() && beat_times[seg + 1] < tg {
                seg += 1;
            }
            if seg + 1 >= beat_times.len() {
                uniform_rr.push(*rr_ms.last().unwrap());
            } else {
                let dt = beat_times[seg + 1] - beat_times[seg];
                let alpha = if dt > 1e-12 {
                    ((tg - beat_times[seg]) / dt).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                uniform_rr.push(rr_ms[seg] + alpha * (rr_ms[seg + 1] - rr_ms[seg]));
            }
        }

        let u_mean = uniform_rr.iter().sum::<f64>() / uniform_rr.len() as f64;
        for v in &mut uniform_rr {
            *v -= u_mean;
        }
        let bp = SosCascade::butterworth_bandpass(grid_fs, 0.12, 0.40, 2)?;
        let resp_rr = bp.filtfilt(&uniform_rr)?;
        let mean = resp_rr.iter().sum::<f64>() / resp_rr.len() as f64;
        let var = resp_rr.iter().map(|&x| (x - mean).powi(2)).sum::<f64>()
            / (resp_rr.len() - 1) as f64;
        Some(var.max(1e-12).ln())
    } else {
        None
    };

    Ok(RsaSummary {
        breaths,
        mean_rsa_rr_ms,
        mean_rsa_hr_bpm,
        porges_bohrer_ln_ms2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn rsa_detects_strong_vagal_respiratory_modulation_vs_flat_rr() {
        // 0.25 Hz respiration (15 BrPM) for 40 s at 20 Hz
        let resp_fs = 20.0;
        let resp: Vec<f64> = (0..800)
            .map(|i| (2.0 * PI * 0.25 * (i as f64 / resp_fs)).sin())
            .collect();

        // Strong RSA: RR oscillates 850 ± 80 ms at 0.25 Hz
        let mut t = 0.0;
        let mut r_peaks_rsa = vec![t];
        while t < 39.0 {
            let rr_sec = 0.850 - 0.080 * (2.0 * PI * 0.25 * t).sin();
            t += rr_sec;
            r_peaks_rsa.push(t);
        }

        // Flat RR: constant 850 ms (no RSA)
        let r_peaks_flat: Vec<f64> = (0..46).map(|k| k as f64 * 0.850).collect();

        let rsa_strong = compute_rsa(&r_peaks_rsa, &resp, resp_fs).unwrap();
        let rsa_flat = compute_rsa(&r_peaks_flat, &resp, resp_fs).unwrap();

        assert!(rsa_strong.breaths.len() >= 6);
        // Peak-to-valley amplitude should be close to 2 * 80 = 160 ms
        let pv_ms = rsa_strong.mean_rsa_rr_ms.unwrap();
        assert!(pv_ms > 100.0 && pv_ms < 180.0, "expected ~140-160 ms RSA, got {pv_ms}");
        assert!(rsa_strong.mean_rsa_hr_bpm.unwrap() > 8.0);
        assert!(rsa_flat.mean_rsa_rr_ms.unwrap() < 1e-6);

        // Porges-Bohrer log-variance much higher for strong RSA than flat RR
        assert!(
            rsa_strong.porges_bohrer_ln_ms2.unwrap() > rsa_flat.porges_bohrer_ln_ms2.unwrap() + 5.0
        );
    }

    #[test]
    fn rejects_non_monotonic_r_peaks() {
        let resp = vec![0.0; 100];
        assert!(compute_rsa(&[0.0, 1.0, 0.9, 2.0], &resp, 20.0).is_err());
    }
}
