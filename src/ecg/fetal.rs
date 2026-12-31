//! Non-invasive fetal / maternal ECG separation pipeline using maternal template subtraction
//! (with per-beat least-squares amplitude tracking) and multi-lead selection.

use crate::ecg::rpeak::{detect_r_peaks, rr_intervals_ms};
use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::percentile;

/// Configuration for fetal / maternal ECG separation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FetalEcgConfig {
    /// Window length before each maternal R-peak in milliseconds (default: `250.0`).
    pub pre_r_ms: f64,
    /// Window length after each maternal R-peak in milliseconds (default: `450.0`).
    pub post_r_ms: f64,
    /// Minimum physiological fetal RR interval / refractory period in milliseconds (default: `280.0`).
    pub min_fetal_rr_ms: f64,
    /// Whether to apply least-squares per-beat template amplitude scaling (default: `true`).
    pub scale_template: bool,
}

impl Default for FetalEcgConfig {
    fn default() -> Self {
        Self {
            pre_r_ms: 250.0,
            post_r_ms: 450.0,
            min_fetal_rr_ms: 280.0,
            scale_template: true,
        }
    }
}

/// Output of the fetal / maternal ECG separation pipeline.
#[derive(Debug, Clone, PartialEq)]
pub struct FetalEcgResult {
    /// Reconstructed maternal ECG component.
    pub maternal_ecg: Vec<f64>,
    /// Residual fetal ECG component after maternal cancellation.
    pub fetal_ecg: Vec<f64>,
    /// Detected maternal R-peak sample indices.
    pub maternal_r_peaks: Vec<usize>,
    /// Detected fetal R-peak sample indices.
    pub fetal_r_peaks: Vec<usize>,
    /// Mean maternal heart rate in BPM (`None` if fewer than 2 maternal peaks).
    pub maternal_hr_bpm: Option<f64>,
    /// Mean fetal heart rate in BPM (`None` if fewer than 2 fetal peaks).
    pub fetal_hr_bpm: Option<f64>,
}

fn validate_fetal_config(config: &FetalEcgConfig) -> Result<()> {
    if !config.pre_r_ms.is_finite() || config.pre_r_ms <= 20.0 || config.pre_r_ms > 600.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "pre_r_ms",
            reason: "must be finite and within (20.0, 600.0] ms",
        });
    }
    if !config.post_r_ms.is_finite() || config.post_r_ms <= 40.0 || config.post_r_ms > 800.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "post_r_ms",
            reason: "must be finite and within (40.0, 800.0] ms",
        });
    }
    if !config.min_fetal_rr_ms.is_finite()
        || config.min_fetal_rr_ms < 180.0
        || config.min_fetal_rr_ms > 600.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "min_fetal_rr_ms",
            reason: "must be finite and within [180.0, 600.0] ms",
        });
    }
    Ok(())
}

fn hr_from_peaks(peaks: &[usize], sample_rate: f64) -> Option<f64> {
    if peaks.len() < 2 {
        return None;
    }
    let rrs = rr_intervals_ms(peaks, sample_rate).ok()?;
    if rrs.is_empty() {
        return None;
    }
    let med_rr = crate::stats::median(&rrs).ok()?;
    if med_rr > 0.0 {
        Some(60_000.0 / med_rr)
    } else {
        None
    }
}

fn detect_fetal_r_peaks(fetal_ecg: &[f64], sample_rate: f64, min_rr_ms: f64) -> Result<Vec<usize>> {
    let high_cut = 45.0_f64.min(sample_rate * 0.45);
    let low_cut = 10.0_f64.min(high_cut * 0.5);
    let bp = SosCascade::butterworth_bandpass(sample_rate, low_cut, high_cut, 2)?;
    let qrs_band = bp.filtfilt(fetal_ecg)?;

    // Short moving-average squared energy (~50 ms window for narrow fetal QRS)
    let win = ((0.050 * sample_rate).round() as usize).max(3);
    let sq: Vec<f64> = qrs_band.iter().map(|&v| v * v).collect();
    let mut energy = vec![0.0; sq.len()];
    let mut acc = 0.0;
    for i in 0..sq.len() {
        acc += sq[i];
        if i >= win {
            acc -= sq[i - win];
        }
        let denom = (i + 1).min(win) as f64;
        energy[i] = acc / denom;
    }

    let p50 = percentile(&energy, 50.0)?;
    let p98 = percentile(&energy, 98.0)?;
    if p98 <= p50 + 1e-15 {
        return Ok(Vec::new());
    }
    let thresh = p50 + 0.22 * (p98 - p50);
    let refractory = ((min_rr_ms * 1e-3 * sample_rate).round() as usize).max(1);
    let refine_half = ((0.030 * sample_rate).round() as usize).max(1);

    let mut raw_peaks: Vec<usize> = Vec::new();
    for i in 1..(energy.len() - 1) {
        if energy[i] > thresh && energy[i] >= energy[i - 1] && energy[i] > energy[i + 1] {
            if let Some(&last) = raw_peaks.last() {
                if i - last < refractory {
                    if energy[i] > energy[last] {
                        *raw_peaks.last_mut().unwrap() = i;
                    }
                    continue;
                }
            }
            raw_peaks.push(i);
        }
    }

    // Refine each energy peak to the maximum absolute deflection in the fetal ECG.
    let mut refined = Vec::with_capacity(raw_peaks.len());
    for pk in raw_peaks {
        let start = pk.saturating_sub(refine_half);
        let end = (pk + refine_half).min(fetal_ecg.len() - 1);
        let mut best_idx = pk;
        let mut best_abs = 0.0_f64;
        for (idx, &v) in fetal_ecg.iter().enumerate().take(end + 1).skip(start) {
            if v.abs() > best_abs {
                best_abs = v.abs();
                best_idx = idx;
            }
        }
        if let Some(&prev) = refined.last() {
            if best_idx.saturating_sub(prev) < refractory {
                if fetal_ecg[best_idx].abs() > fetal_ecg[prev].abs() {
                    *refined.last_mut().unwrap() = best_idx;
                }
                continue;
            }
        }
        refined.push(best_idx);
    }

    Ok(refined)
}

/// Separates maternal and fetal ECG from a single abdominal ECG lead using robust median
/// maternal template subtraction with optional per-beat least-squares amplitude scaling.
pub fn separate_fetal_ecg_single_channel(
    abdominal_ecg: &[f64],
    sample_rate: f64,
    config: &FetalEcgConfig,
) -> Result<FetalEcgResult> {
    validate_sample_rate(sample_rate)?;
    validate_fetal_config(config)?;
    if sample_rate < 125.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "fetal ECG separation requires sample_rate >= 125.0 Hz",
        });
    }
    let min_samples = (sample_rate * 3.0).round() as usize;
    if abdominal_ecg.len() < min_samples {
        return Err(BiosignalError::InsufficientSamples {
            required: min_samples,
            actual: abdominal_ecg.len(),
        });
    }
    validate_finite(abdominal_ecg)?;

    // Bandpass clean abdominal ECG (1.0 .. min(100.0, 0.45 * fs) Hz)
    let high_cut = 100.0_f64.min(sample_rate * 0.45);
    let bp = SosCascade::butterworth_bandpass(sample_rate, 1.0, high_cut, 2)?;
    let filtered = bp.filtfilt(abdominal_ecg)?;

    // 1. Detect maternal R-peaks (maternal QRS dominates abdominal ECG energy)
    let maternal_r_peaks = detect_r_peaks(&filtered, sample_rate)?;
    if maternal_r_peaks.len() < 3 {
        return Err(BiosignalError::InsufficientSamples {
            required: 3,
            actual: maternal_r_peaks.len(),
        });
    }

    let pre = ((config.pre_r_ms * 1e-3 * sample_rate).round() as usize).max(1);
    let post = ((config.post_r_ms * 1e-3 * sample_rate).round() as usize).max(1);
    let win_len = pre + post + 1;

    // 2. Collect interior maternal beats to form a robust median maternal PQRST template
    let mut beats: Vec<&[f64]> = Vec::new();
    for &r in &maternal_r_peaks {
        if r >= pre && r + post < filtered.len() {
            beats.push(&filtered[r - pre..=r + post]);
        }
    }
    if beats.is_empty() {
        return Err(BiosignalError::InsufficientSamples {
            required: win_len,
            actual: filtered.len(),
        });
    }

    let mut template = vec![0.0; win_len];
    let mut col_buf = Vec::with_capacity(beats.len());
    for i in 0..win_len {
        col_buf.clear();
        for b in &beats {
            col_buf.push(b[i]);
        }
        col_buf.sort_by(|a, b| a.total_cmp(b));
        let mid = col_buf.len() / 2;
        template[i] = if col_buf.len() % 2 == 1 {
            col_buf[mid]
        } else {
            0.5 * (col_buf[mid - 1] + col_buf[mid])
        };
    }

    // Apply short cosine taper on the outer 5% edges of the template to avoid step discontinuities.
    let taper = (win_len / 20).max(1);
    for i in 0..taper {
        let w = 0.5 * (1.0 - (std::f64::consts::PI * (i as f64 + 0.5) / taper as f64).cos());
        template[i] *= w;
        template[win_len - 1 - i] *= w;
    }

    let tpl_energy: f64 = template.iter().map(|&v| v * v).sum();

    // 3. Reconstruct maternal ECG and subtract from abdominal ECG
    let mut maternal_ecg = vec![0.0; filtered.len()];
    for &r in &maternal_r_peaks {
        let start_in = r.saturating_sub(pre);
        let start_tpl = pre - (r - start_in);
        let end_in = (r + post).min(filtered.len() - 1);
        let span = end_in - start_in + 1;

        let alpha = if config.scale_template && tpl_energy > 1e-12 {
            let mut dot = 0.0;
            let mut sub_energy = 0.0;
            for k in 0..span {
                let tv = template[start_tpl + k];
                dot += filtered[start_in + k] * tv;
                sub_energy += tv * tv;
            }
            if sub_energy > 1e-12 {
                (dot / sub_energy).clamp(0.5, 1.5)
            } else {
                1.0
            }
        } else {
            1.0
        };

        for k in 0..span {
            maternal_ecg[start_in + k] += alpha * template[start_tpl + k];
        }
    }

    let fetal_ecg: Vec<f64> = filtered
        .iter()
        .zip(maternal_ecg.iter())
        .map(|(&a, &m)| a - m)
        .collect();

    // 4. Detect fetal R-peaks on the maternal-cancelled residual
    let fetal_r_peaks = detect_fetal_r_peaks(&fetal_ecg, sample_rate, config.min_fetal_rr_ms)?;

    let maternal_hr_bpm = hr_from_peaks(&maternal_r_peaks, sample_rate);
    let fetal_hr_bpm = hr_from_peaks(&fetal_r_peaks, sample_rate);

    Ok(FetalEcgResult {
        maternal_ecg,
        fetal_ecg,
        maternal_r_peaks,
        fetal_r_peaks,
        maternal_hr_bpm,
        fetal_hr_bpm,
    })
}

/// Computes a fetal QRS quality score combining peak-to-background amplitude SNR,
/// fetal RR regularity, and physiological fetal heart-rate plausibility (`100..=200 BPM`).
fn fetal_qrs_score(res: &FetalEcgResult, sample_rate: f64) -> f64 {
    if res.fetal_r_peaks.len() < 4 {
        return 0.0;
    }
    match res.fetal_hr_bpm {
        Some(h) if (100.0..=200.0).contains(&h) => {}
        _ => return 0.0,
    }
    let rrs = match rr_intervals_ms(&res.fetal_r_peaks, sample_rate) {
        Ok(v) if v.len() >= 3 => v,
        _ => return 0.0,
    };
    let mean_rr = rrs.iter().sum::<f64>() / rrs.len() as f64;
    if mean_rr <= 1e-9 {
        return 0.0;
    }
    let var_rr = rrs.iter().map(|&r| (r - mean_rr).powi(2)).sum::<f64>() / rrs.len() as f64;
    let cv_rr = var_rr.sqrt() / mean_rr;

    let peak_amp = res
        .fetal_r_peaks
        .iter()
        .map(|&idx| res.fetal_ecg[idx].abs())
        .sum::<f64>()
        / res.fetal_r_peaks.len() as f64;
    let bg_rms = (res.fetal_ecg.iter().map(|&v| v * v).sum::<f64>() / res.fetal_ecg.len() as f64)
        .sqrt()
        .max(1e-12);

    (peak_amp / bg_rms) / (1.0 + 4.0 * cv_rr)
}

/// Separates maternal and fetal ECG from multiple synchronized abdominal leads by running
/// maternal template subtraction per lead and selecting the residual with the strongest
/// fetal QRS quality score (SNR and rhythm regularity).
pub fn separate_fetal_ecg_multichannel(
    abdominal_leads: &[Vec<f64>],
    sample_rate: f64,
    config: &FetalEcgConfig,
) -> Result<FetalEcgResult> {
    if abdominal_leads.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let expected_len = abdominal_leads[0].len();
    for lead in abdominal_leads {
        if lead.len() != expected_len {
            return Err(BiosignalError::LengthMismatch {
                expected: expected_len,
                actual: lead.len(),
            });
        }
    }

    let mut best: Option<(f64, FetalEcgResult)> = None;
    for lead in abdominal_leads {
        if let Ok(res) = separate_fetal_ecg_single_channel(lead, sample_rate, config) {
            let score = fetal_qrs_score(&res, sample_rate);
            if best.as_ref().is_none_or(|(best_s, _)| score > *best_s) {
                best = Some((score, res));
            }
        }
    }

    best.map(|(_, res)| res).ok_or(BiosignalError::InvalidParameter {
        name: "abdominal_leads",
        reason: "no abdominal lead yielded valid maternal/fetal ECG separation",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    #[test]
    fn separates_maternal_and_fetal_ecg_heart_rates_on_synthetic_abdominal_mixture() {
        let fs = 250.0;
        let duration = 12.0;

        let maternal = generate_ecg(&EcgConfig {
            heart_rate_bpm: 70.0,
            duration_secs: duration,
            sample_rate: fs,
            noise_std: 0.005,
            baseline_wander_amp: 0.05,
            powerline_interference: None,
            seed: 11,
        })
        .unwrap();

        let fetal = generate_ecg(&EcgConfig {
            heart_rate_bpm: 145.0,
            duration_secs: duration,
            sample_rate: fs,
            noise_std: 0.002,
            baseline_wander_amp: 0.0,
            powerline_interference: None,
            seed: 29,
        })
        .unwrap();

        // Abdominal mixture: strong maternal (1.0x) + weaker fetal (0.28x)
        let abdominal: Vec<f64> = maternal
            .signal
            .samples()
            .iter()
            .zip(fetal.signal.samples().iter())
            .map(|(&m, &f)| m + 0.28 * f)
            .collect();

        let res =
            separate_fetal_ecg_single_channel(&abdominal, fs, &FetalEcgConfig::default()).unwrap();
        let m_hr = res.maternal_hr_bpm.unwrap();
        let f_hr = res.fetal_hr_bpm.unwrap();

        assert!(
            (m_hr - 70.0).abs() < 3.0,
            "expected maternal HR ~70 BPM, got {m_hr}"
        );
        assert!(
            (f_hr - 145.0).abs() < 8.0,
            "expected fetal HR ~145 BPM, got {f_hr}"
        );
    }

    #[test]
    fn multichannel_selects_higher_fetal_snr_lead() {
        let fs = 250.0;
        let duration = 10.0;
        let maternal = generate_ecg(&EcgConfig {
            heart_rate_bpm: 72.0,
            duration_secs: duration,
            sample_rate: fs,
            noise_std: 0.01,
            baseline_wander_amp: 0.02,
            powerline_interference: None,
            seed: 3,
        })
        .unwrap();
        let fetal = generate_ecg(&EcgConfig {
            heart_rate_bpm: 140.0,
            duration_secs: duration,
            sample_rate: fs,
            noise_std: 0.001,
            baseline_wander_amp: 0.0,
            powerline_interference: None,
            seed: 5,
        })
        .unwrap();

        // Lead 0: very weak fetal component; Lead 1: clear fetal component
        let lead0: Vec<f64> = maternal
            .signal
            .samples()
            .iter()
            .zip(fetal.signal.samples().iter())
            .map(|(&m, &f)| m + 0.02 * f)
            .collect();
        let lead1: Vec<f64> = maternal
            .signal
            .samples()
            .iter()
            .zip(fetal.signal.samples().iter())
            .map(|(&m, &f)| m + 0.30 * f)
            .collect();

        let res = separate_fetal_ecg_multichannel(&[lead0, lead1], fs, &FetalEcgConfig::default())
            .unwrap();
        let f_hr = res.fetal_hr_bpm.unwrap();
        assert!(
            (f_hr - 140.0).abs() < 8.0,
            "expected selected lead fetal HR ~140 BPM, got {f_hr}"
        );
    }

    #[test]
    fn rejects_invalid_fetal_ecg_inputs() {
        assert!(separate_fetal_ecg_single_channel(&[0.0; 100], 250.0, &FetalEcgConfig::default()).is_err());
        assert!(separate_fetal_ecg_single_channel(&[0.0; 1000], 50.0, &FetalEcgConfig::default()).is_err());
        assert!(separate_fetal_ecg_multichannel(&[], 250.0, &FetalEcgConfig::default()).is_err());
    }
}
