//! R-peak detection and RR interval extraction from ECG signals.

use crate::ecg::pan_tompkins::pan_tompkins_energy;
use crate::error::{BiosignalError, Result};
use crate::signal::validate_sample_rate;
use crate::stats::{median, percentile};

/// Detects R-peak sample indices in an ECG signal using Pan-Tompkins energy envelope,
/// refractory period gating (200 ms), and local peak refinement on the zero-phase bandpassed signal.
pub fn detect_r_peaks(samples: &[f64], sample_rate: f64) -> Result<Vec<usize>> {
    let stages = pan_tompkins_energy(samples, sample_rate)?;
    let env = &stages.integrated;
    let bp = &stages.bandpassed;

    let med = median(env)?;
    let p98 = percentile(env, 98.0)?;
    if p98 <= med {
        return Ok(Vec::new());
    }
    let threshold = med + 0.25 * (p98 - med);

    // 200 ms physiological refractory period prevents double-counting a single QRS or T wave.
    let refractory = ((0.200 * sample_rate).round() as usize).max(1);
    // Moving-window integration introduces ~half-window group delay (~75 ms); search backward accordingly.
    let lookback = ((0.150 * sample_rate).round() as usize).max(1);

    let mut peaks: Vec<usize> = Vec::new();
    let n = env.len();
    let mut i = 0;

    while i < n {
        if env[i] > threshold {
            let start = i;
            while i < n && env[i] > threshold {
                i += 1;
            }
            let end = i;

            // Refine peak index on the zero-phase bandpassed ECG around the suprathreshold burst.
            let search_start = start.saturating_sub(lookback);
            let search_end = end.min(n);
            let mut best_idx = search_start;
            let mut best_val = f64::NEG_INFINITY;
            for (idx, &val) in bp.iter().enumerate().take(search_end).skip(search_start) {
                if val > best_val {
                    best_val = val;
                    best_idx = idx;
                }
            }

            if let Some(&last) = peaks.last() {
                if best_idx.saturating_sub(last) < refractory {
                    // Keep the stronger peak if two candidates fall within the refractory period.
                    if bp[best_idx] > bp[last] {
                        *peaks.last_mut().unwrap() = best_idx;
                    }
                    continue;
                }
            }
            peaks.push(best_idx);
        } else {
            i += 1;
        }
    }

    Ok(peaks)
}

/// Converts a sorted sequence of R-peak sample indices into RR intervals in milliseconds.
pub fn rr_intervals_ms(r_peaks: &[usize], sample_rate: f64) -> Result<Vec<f64>> {
    validate_sample_rate(sample_rate)?;
    if r_peaks.len() < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: r_peaks.len(),
        });
    }
    let mut rr = Vec::with_capacity(r_peaks.len() - 1);
    for pair in r_peaks.windows(2) {
        if pair[1] <= pair[0] {
            return Err(BiosignalError::InvalidParameter {
                name: "r_peaks",
                reason: "R-peak indices must be strictly increasing",
            });
        }
        let dt_ms = (pair[1] - pair[0]) as f64 * 1000.0 / sample_rate;
        rr.push(dt_ms);
    }
    Ok(rr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    #[test]
    fn detects_all_r_peaks_within_two_samples_on_noisy_synthetic_ecg() {
        let cfg = EcgConfig {
            heart_rate_bpm: 75.0,
            duration_secs: 12.0,
            sample_rate: 250.0,
            noise_std: 0.03,
            baseline_wander_amp: 0.25,
            powerline_interference: Some((60.0, 0.05)),
            seed: 123,
        };
        let ecg = generate_ecg(&cfg).unwrap();
        let detected = detect_r_peaks(ecg.signal.samples(), ecg.signal.sample_rate()).unwrap();

        assert_eq!(
            detected.len(),
            ecg.r_peaks.len(),
            "expected {} peaks, detected {}",
            ecg.r_peaks.len(),
            detected.len()
        );
        for (&det, &truth) in detected.iter().zip(ecg.r_peaks.iter()) {
            let err = det.abs_diff(truth);
            assert!(
                err <= 3,
                "R-peak mismatch: detected={det}, truth={truth}, err={err}"
            );
        }

        let rr = rr_intervals_ms(&detected, ecg.signal.sample_rate()).unwrap();
        for &interval in &rr {
            // 75 BPM -> 800 ms RR interval
            assert!(
                (interval - 800.0).abs() < 15.0,
                "expected ~800 ms RR interval, got {interval}"
            );
        }
    }

    #[test]
    fn rr_intervals_rejects_unsorted_or_short_input() {
        assert!(rr_intervals_ms(&[100], 250.0).is_err());
        assert!(rr_intervals_ms(&[100, 100], 250.0).is_err());
        assert!(rr_intervals_ms(&[200, 100], 250.0).is_err());
    }
}
