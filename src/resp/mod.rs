//! Respiratory signal analysis: breath segmentation, respiratory rate (BrPM), I:E ratio,
//! and apnea/hypopnea event detection.

pub mod apnea;
pub mod baroreflex;
pub mod rsa;

pub use apnea::{
    detect_apnea_hypopnea, ApneaConfig, ApneaEvent, ApneaEventKind, ApneaSummary,
};
pub use baroreflex::{
    compute_baroreflex_sequence, BrsConfig, BrsDirection, BrsSequence, BrsSummary,
};
pub use rsa::{compute_rsa, RsaBreath, RsaSummary};

use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::std_dev;

/// Summary metrics extracted from a respiratory effort / airflow waveform.
#[derive(Debug, Clone, PartialEq)]
pub struct RespirationFeatures {
    /// Sample indices of end-inhalation peaks.
    pub peaks: Vec<usize>,
    /// Sample indices of end-exhalation troughs preceding each inhalation peak.
    pub troughs: Vec<usize>,
    /// Mean respiratory rate in breaths per minute (BrPM).
    pub mean_rate_brpm: Option<f64>,
    /// Mean inhalation phase duration (trough-to-peak, seconds).
    pub mean_inhalation_secs: Option<f64>,
    /// Mean exhalation phase duration (peak-to-next-trough, seconds).
    pub mean_exhalation_secs: Option<f64>,
    /// Mean inspiration-to-expiration (`I:E`) duration ratio.
    pub ie_ratio: Option<f64>,
}

/// Analyzes a respiratory waveform (e.g., RIP belt, thermistor, nasal pressure) sampled at
/// `sample_rate >= 4.0 Hz`.
pub fn analyze_respiration(samples: &[f64], sample_rate: f64) -> Result<RespirationFeatures> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 4.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "respiration analysis requires sample_rate >= 4.0 Hz",
        });
    }
    if samples.len() < 16 {
        return Err(BiosignalError::InsufficientSamples {
            required: 16,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    let high_cut = 1.0_f64.min(sample_rate * 0.4);
    let bp = SosCascade::butterworth_bandpass(sample_rate, 0.05, high_cut, 2)?;
    let filtered = bp.filtfilt(samples)?;

    let sd = std_dev(&filtered)?;
    if sd <= 1e-12 {
        return Ok(RespirationFeatures {
            peaks: Vec::new(),
            troughs: Vec::new(),
            mean_rate_brpm: None,
            mean_inhalation_secs: None,
            mean_exhalation_secs: None,
            ie_ratio: None,
        });
    }

    let threshold = 0.25 * sd;
    let refractory = ((1.2 * sample_rate).round() as usize).max(1);

    let mut peaks: Vec<usize> = Vec::new();
    for i in 1..(filtered.len() - 1) {
        if filtered[i] > threshold
            && filtered[i] >= filtered[i - 1]
            && filtered[i] > filtered[i + 1]
        {
            if let Some(&last) = peaks.last() {
                if i - last < refractory {
                    if filtered[i] > filtered[last] {
                        *peaks.last_mut().unwrap() = i;
                    }
                    continue;
                }
            }
            peaks.push(i);
        }
    }

    // Locate the local minimum (end-exhalation trough) between consecutive peaks.
    let mut troughs = Vec::new();
    for pair in peaks.windows(2) {
        let mut min_idx = pair[0];
        let mut min_val = f64::INFINITY;
        for (idx, &val) in filtered.iter().enumerate().take(pair[1] + 1).skip(pair[0]) {
            if val < min_val {
                min_val = val;
                min_idx = idx;
            }
        }
        troughs.push(min_idx);
    }

    let mean_rate_brpm = if peaks.len() >= 2 {
        let periods: Vec<f64> = peaks
            .windows(2)
            .map(|w| (w[1] - w[0]) as f64 / sample_rate)
            .collect();
        let mean_period = periods.iter().sum::<f64>() / periods.len() as f64;
        Some(60.0 / mean_period)
    } else {
        None
    };

    // For each trough[k] between peaks[k] and peaks[k+1]:
    // exhalation = trough[k] - peaks[k], inhalation = peaks[k+1] - trough[k]
    let mut exh_durs = Vec::new();
    let mut inh_durs = Vec::new();
    for (k, &tr) in troughs.iter().enumerate() {
        exh_durs.push((tr - peaks[k]) as f64 / sample_rate);
        inh_durs.push((peaks[k + 1] - tr) as f64 / sample_rate);
    }

    let mean_inhalation_secs = if !inh_durs.is_empty() {
        Some(inh_durs.iter().sum::<f64>() / inh_durs.len() as f64)
    } else {
        None
    };
    let mean_exhalation_secs = if !exh_durs.is_empty() {
        Some(exh_durs.iter().sum::<f64>() / exh_durs.len() as f64)
    } else {
        None
    };
    let ie_ratio = match (mean_inhalation_secs, mean_exhalation_secs) {
        (Some(i), Some(e)) if e > 1e-12 => Some(i / e),
        _ => None,
    };

    Ok(RespirationFeatures {
        peaks,
        troughs,
        mean_rate_brpm,
        mean_inhalation_secs,
        mean_exhalation_secs,
        ie_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn recovers_15_brpm_and_symmetric_ie_ratio_from_sinusoidal_breathing() {
        // 0.25 Hz = 15 breaths per minute
        let sig = sine_wave(0.25, 1.0, 0.0, 40.0, 20.0).unwrap();
        let feat = analyze_respiration(sig.samples(), sig.sample_rate()).unwrap();

        let rate = feat.mean_rate_brpm.unwrap();
        assert!((rate - 15.0).abs() < 0.5, "expected ~15 BrPM, got {rate}");
        let ie = feat.ie_ratio.unwrap();
        assert!((ie - 1.0).abs() < 0.1, "expected symmetric I:E ~1.0, got {ie}");
    }
}
