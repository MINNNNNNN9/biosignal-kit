//! Photoplethysmogram (PPG) Signal Quality Index (SQI): skewness, kurtosis,
//! perfusion index, beat-template correlation, and composite quality score.

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::ppg::analyze_ppg;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::mean;

const TEMPLATE_LEN: usize = 64;

/// Signal quality metrics for a PPG recording segment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PpgSqi {
    /// Skewness of the band-passed AC PPG waveform (`S_SQI`).
    pub skewness: f64,
    /// Excess kurtosis of the band-passed AC PPG waveform (`K_SQI`).
    pub kurtosis: f64,
    /// Perfusion index in percent: `(AC_peak_to_peak / |DC_mean|) * 100`.
    pub perfusion_index_pct: f64,
    /// Mean Pearson correlation between individual pulse beats and the ensemble template (`-1.0..=1.0`).
    pub template_correlation: f64,
    /// Number of complete beat cycles evaluated in template matching.
    pub beat_count: usize,
    /// Composite signal quality score in `[0.0, 1.0]` (`1.0` = clean, `0.0` = unusable).
    pub overall_quality: f64,
}

fn resample_linear(segment: &[f64], target_len: usize) -> Vec<f64> {
    let mut out = vec![0.0; target_len];
    if segment.is_empty() || target_len == 0 {
        return out;
    }
    if segment.len() == 1 {
        out.fill(segment[0]);
        return out;
    }
    let max_src = (segment.len() - 1) as f64;
    let denom = (target_len - 1).max(1) as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        let pos = (i as f64 / denom) * max_src;
        let lo = (pos.floor() as usize).min(segment.len() - 1);
        let hi = (lo + 1).min(segment.len() - 1);
        let frac = pos - lo as f64;
        *slot = segment[lo] * (1.0 - frac) + segment[hi] * frac;
    }
    out
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    let denom = (da * db).sqrt();
    if denom <= 1e-15 {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

/// Computes PPG signal quality metrics (`S_SQI`, `K_SQI`, perfusion index, template correlation,
/// and composite quality score).
pub fn compute_ppg_sqi(samples: &[f64], sample_rate: f64) -> Result<PpgSqi> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 25.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "PPG SQI requires sample_rate >= 25.0 Hz",
        });
    }
    if samples.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let dc_mean = mean(samples)?;

    let high_cut = 8.0_f64.min(sample_rate * 0.4);
    let bp = SosCascade::butterworth_bandpass(sample_rate, 0.5, high_cut, 2)?;
    let ac = bp.filtfilt(samples)?;

    let n = ac.len() as f64;
    let ac_mean = ac.iter().sum::<f64>() / n;
    let mut m2 = 0.0;
    let mut m3 = 0.0;
    let mut m4 = 0.0;
    let mut ac_min = f64::INFINITY;
    let mut ac_max = f64::NEG_INFINITY;
    for &x in &ac {
        if x < ac_min {
            ac_min = x;
        }
        if x > ac_max {
            ac_max = x;
        }
        let d = x - ac_mean;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m2 /= n;
    m3 /= n;
    m4 /= n;

    if m2 <= 1e-18 {
        return Ok(PpgSqi {
            skewness: 0.0,
            kurtosis: 0.0,
            perfusion_index_pct: 0.0,
            template_correlation: 0.0,
            beat_count: 0,
            overall_quality: 0.0,
        });
    }

    let std = m2.sqrt();
    let skewness = m3 / (std * std * std);
    let kurtosis = m4 / (m2 * m2) - 3.0;

    let ac_pp = ac_max - ac_min;
    let perfusion_index_pct = if dc_mean.abs() > 1e-9 {
        (ac_pp / dc_mean.abs()) * 100.0
    } else {
        0.0
    };

    let features = analyze_ppg(samples, sample_rate)?;
    let anchors = if features.pulse_onsets.len() >= 2 {
        &features.pulse_onsets
    } else {
        &features.systolic_peaks
    };

    let mut resampled_beats: Vec<Vec<f64>> = Vec::new();
    for pair in anchors.windows(2) {
        if pair[1] > pair[0] + 3 && pair[1] <= ac.len() {
            resampled_beats.push(resample_linear(&ac[pair[0]..pair[1]], TEMPLATE_LEN));
        }
    }

    let beat_count = resampled_beats.len();
    let template_correlation = if beat_count >= 2 {
        let mut template = vec![0.0; TEMPLATE_LEN];
        for beat in &resampled_beats {
            for (t, &v) in template.iter_mut().zip(beat.iter()) {
                *t += v;
            }
        }
        let inv = 1.0 / beat_count as f64;
        for t in &mut template {
            *t *= inv;
        }
        let corr_sum: f64 = resampled_beats
            .iter()
            .map(|b| pearson_corr(b, &template))
            .sum();
        (corr_sum * inv).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let corr_score = template_correlation.clamp(0.0, 1.0);
    let skew_score = ((skewness + 0.5) / 1.5).clamp(0.0, 1.0);
    let beat_score = if beat_count >= 2 {
        1.0
    } else if beat_count == 1 {
        0.5
    } else {
        0.0
    };

    let overall_quality = if beat_count == 0 {
        0.0
    } else {
        (0.65 * corr_score + 0.25 * skew_score + 0.10 * beat_score).clamp(0.0, 1.0)
    };

    Ok(PpgSqi {
        skewness,
        kurtosis,
        perfusion_index_pct,
        template_correlation,
        beat_count,
        overall_quality,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ppg::{generate_ppg, PpgConfig};
    use crate::synth::DeterministicRng;

    #[test]
    fn clean_ppg_scores_high_quality_and_positive_perfusion_index() {
        let ppg = generate_ppg(&PpgConfig {
            pulse_rate_bpm: 70.0,
            duration_secs: 12.0,
            sample_rate: 100.0,
            dicrotic_ratio: 0.35,
            noise_std: 0.01,
            seed: 42,
        })
        .unwrap();

        // Add realistic DC baseline so perfusion index is well-defined.
        let with_dc: Vec<f64> = ppg.signal.samples().iter().map(|&x| x + 100.0).collect();
        let sqi = compute_ppg_sqi(&with_dc, 100.0).unwrap();

        assert!(sqi.beat_count >= 8);
        assert!(
            sqi.template_correlation > 0.90,
            "expected high template correlation, got {}",
            sqi.template_correlation
        );
        assert!(
            sqi.perfusion_index_pct > 0.5,
            "expected positive perfusion index, got {}",
            sqi.perfusion_index_pct
        );
        assert!(
            sqi.overall_quality > 0.75,
            "expected high overall quality, got {}",
            sqi.overall_quality
        );
    }

    #[test]
    fn noise_scores_significantly_lower_than_clean_ppg() {
        let mut rng = DeterministicRng::new(123);
        let noise: Vec<f64> = (0..1200).map(|_| rng.next_gaussian()).collect();
        let sqi = compute_ppg_sqi(&noise, 100.0).unwrap();
        assert!(
            sqi.overall_quality < 0.60,
            "expected noisy signal quality < 0.60, got {}",
            sqi.overall_quality
        );
    }

    #[test]
    fn flatline_returns_zero_quality_without_nan() {
        let flat = vec![50.0; 500];
        let sqi = compute_ppg_sqi(&flat, 100.0).unwrap();
        assert_eq!(sqi.overall_quality, 0.0);
        assert_eq!(sqi.beat_count, 0);
        assert!(sqi.skewness.is_finite());
        assert!(sqi.kurtosis.is_finite());
    }
}
