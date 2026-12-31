//! Multi-lead ECG QT dispersion (`QTd`), rate-corrected QT dispersion (`QTcd`),
//! and JT dispersion (`JTd`) analysis.

use crate::ecg::delineation::delineate_ecg_beats;
use crate::ecg::qtc::{correct_qt, QtcFormula};
use crate::ecg::rpeak::{detect_r_peaks, rr_intervals_ms};
use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};
use crate::stats::{mean, rms, std_dev};

/// Per-lead QT, QTc, QRS, and JT interval summary.
#[derive(Debug, Clone, PartialEq)]
pub struct LeadQtSummary {
    /// Lead label (e.g., `"I"`, `"II"`, `"V2"`, `"V5"`).
    pub lead_name: String,
    /// Number of delineated beats averaged for this lead.
    pub num_beats: usize,
    /// Mean QT interval in milliseconds.
    pub mean_qt_ms: f64,
    /// Rate-corrected QT interval (`QTc`) in milliseconds using the selected formula.
    pub mean_qtc_ms: f64,
    /// Mean QRS duration in milliseconds.
    pub mean_qrs_ms: f64,
    /// Mean JT interval (`QT - QRS`) in milliseconds.
    pub mean_jt_ms: f64,
}

/// Multi-lead QT dispersion analysis summary.
#[derive(Debug, Clone, PartialEq)]
pub struct QtDispersionResult {
    /// QTc correction formula applied across leads.
    pub formula: QtcFormula,
    /// Mean RR interval across the recording in milliseconds.
    pub mean_rr_ms: f64,
    /// Per-lead interval measurements.
    pub per_lead: Vec<LeadQtSummary>,
    /// Minimum mean QT across all leads in milliseconds.
    pub qt_min_ms: f64,
    /// Maximum mean QT across all leads in milliseconds.
    pub qt_max_ms: f64,
    /// QT dispersion (`QT_max - QT_min`) in milliseconds.
    pub qt_dispersion_ms: f64,
    /// Minimum QTc across all leads in milliseconds.
    pub qtc_min_ms: f64,
    /// Maximum QTc across all leads in milliseconds.
    pub qtc_max_ms: f64,
    /// Rate-corrected QT dispersion (`QTc_max - QTc_min`) in milliseconds.
    pub qtc_dispersion_ms: f64,
    /// JT dispersion (`JT_max - JT_min`) in milliseconds.
    pub jt_dispersion_ms: f64,
    /// Standard deviation of mean QT across leads in milliseconds.
    pub qt_std_ms: f64,
    /// Relative QT dispersion (`100 * qt_std_ms / mean(QT)`) in percent.
    pub relative_qt_dispersion_pct: f64,
    /// Name of the lead with the shortest mean QT interval.
    pub min_qt_lead: String,
    /// Name of the lead with the longest mean QT interval.
    pub max_qt_lead: String,
}

/// Computes multi-lead QT dispersion (`QTd`), corrected QT dispersion (`QTcd`), and JT dispersion
/// (`JTd`) across two or more synchronized ECG leads.
///
/// If `r_peaks` is `None`, R-peaks are automatically detected on the lead with the largest
/// RMS amplitude.
pub fn compute_qt_dispersion(
    leads: &[(&str, &[f64])],
    sample_rate: f64,
    r_peaks: Option<&[usize]>,
    formula: QtcFormula,
) -> Result<QtDispersionResult> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 100.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "multi-lead QT dispersion requires sample_rate >= 100.0 Hz",
        });
    }
    if leads.len() < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "leads",
            reason: "QT dispersion requires at least 2 synchronized ECG leads",
        });
    }
    let expected_len = leads[0].1.len();
    if expected_len == 0 {
        return Err(BiosignalError::EmptySignal);
    }
    for &(_, samples) in leads {
        if samples.len() != expected_len {
            return Err(BiosignalError::LengthMismatch {
                expected: expected_len,
                actual: samples.len(),
            });
        }
        validate_finite(samples)?;
    }

    // Obtain shared R-peak locations across synchronized leads.
    let owned_peaks: Vec<usize>;
    let peaks: &[usize] = if let Some(p) = r_peaks {
        if p.len() < 2 {
            return Err(BiosignalError::InsufficientSamples {
                required: 2,
                actual: p.len(),
            });
        }
        p
    } else {
        let mut best_lead = leads[0].1;
        let mut best_rms = -1.0_f64;
        for &(_, samples) in leads {
            let r = rms(samples)?;
            if r > best_rms {
                best_rms = r;
                best_lead = samples;
            }
        }
        owned_peaks = detect_r_peaks(best_lead, sample_rate)?;
        if owned_peaks.len() < 2 {
            return Err(BiosignalError::InsufficientSamples {
                required: 2,
                actual: owned_peaks.len(),
            });
        }
        &owned_peaks
    };

    let rrs = rr_intervals_ms(peaks, sample_rate)?;
    let mean_rr_ms = mean(&rrs)?;

    let mut per_lead = Vec::with_capacity(leads.len());
    for &(name, samples) in leads {
        let delin = delineate_ecg_beats(samples, peaks, sample_rate)?;
        let mean_qt_ms = delin.mean_qt_ms;
        let mean_qrs_ms = delin.mean_qrs_ms;
        let mean_jt_ms = (mean_qt_ms - mean_qrs_ms).max(0.0);
        let mean_qtc_ms = correct_qt(mean_qt_ms, mean_rr_ms, formula)?;

        per_lead.push(LeadQtSummary {
            lead_name: name.to_string(),
            num_beats: delin.beats.len(),
            mean_qt_ms,
            mean_qtc_ms,
            mean_qrs_ms,
            mean_jt_ms,
        });
    }

    let mut qt_min_ms = f64::INFINITY;
    let mut qt_max_ms = f64::NEG_INFINITY;
    let mut qtc_min_ms = f64::INFINITY;
    let mut qtc_max_ms = f64::NEG_INFINITY;
    let mut jt_min_ms = f64::INFINITY;
    let mut jt_max_ms = f64::NEG_INFINITY;
    let mut min_qt_lead = String::new();
    let mut max_qt_lead = String::new();

    for l in &per_lead {
        if l.mean_qt_ms < qt_min_ms {
            qt_min_ms = l.mean_qt_ms;
            min_qt_lead = l.lead_name.clone();
        }
        if l.mean_qt_ms > qt_max_ms {
            qt_max_ms = l.mean_qt_ms;
            max_qt_lead = l.lead_name.clone();
        }
        qtc_min_ms = qtc_min_ms.min(l.mean_qtc_ms);
        qtc_max_ms = qtc_max_ms.max(l.mean_qtc_ms);
        jt_min_ms = jt_min_ms.min(l.mean_jt_ms);
        jt_max_ms = jt_max_ms.max(l.mean_jt_ms);
    }

    let qt_vals: Vec<f64> = per_lead.iter().map(|l| l.mean_qt_ms).collect();
    let qt_mean = mean(&qt_vals)?;
    let qt_std_ms = std_dev(&qt_vals)?;
    let relative_qt_dispersion_pct = if qt_mean > 1e-12 {
        100.0 * qt_std_ms / qt_mean
    } else {
        0.0
    };

    Ok(QtDispersionResult {
        formula,
        mean_rr_ms,
        per_lead,
        qt_min_ms,
        qt_max_ms,
        qt_dispersion_ms: qt_max_ms - qt_min_ms,
        qtc_min_ms,
        qtc_max_ms,
        qtc_dispersion_ms: qtc_max_ms - qtc_min_ms,
        jt_dispersion_ms: jt_max_ms - jt_min_ms,
        qt_std_ms,
        relative_qt_dispersion_pct,
        min_qt_lead,
        max_qt_lead,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    /// Builds a clean synthetic ECG lead with a controllable T-wave center delay after R-peak.
    fn synthetic_lead_with_t_delay(
        r_peaks: &[usize],
        n_samples: usize,
        fs: f64,
        t_delay_ms: f64,
    ) -> Vec<f64> {
        let mut x = vec![0.0; n_samples];
        for &r in r_peaks {
            for (i, dst) in x.iter_mut().enumerate() {
                let dt_ms = (i as f64 - r as f64) * 1000.0 / fs;
                if dt_ms.abs() > 480.0 {
                    continue;
                }
                // P wave at -160 ms, Q at -25 ms, R at 0 ms, S at +25 ms, T at +t_delay_ms
                let p = 0.15 * (-0.5 * ((dt_ms + 160.0) / 18.0).powi(2)).exp();
                let q = -0.15 * (-0.5 * ((dt_ms + 25.0) / 6.0).powi(2)).exp();
                let r_w = 1.20 * (-0.5 * (dt_ms / 8.0).powi(2)).exp();
                let s = -0.25 * (-0.5 * ((dt_ms - 25.0) / 7.0).powi(2)).exp();
                let t = 0.35 * (-0.5 * ((dt_ms - t_delay_ms) / 28.0).powi(2)).exp();
                *dst += p + q + r_w + s + t;
            }
        }
        x
    }

    #[test]
    fn detects_inter_lead_qt_dispersion_across_leads() {
        let fs = 250.0;
        let n = 2500; // 10 s
        // 60 BPM -> R-peaks every 250 samples
        let r_peaks: Vec<usize> = (1..9).map(|k| k * 250).collect();

        let lead_i = synthetic_lead_with_t_delay(&r_peaks, n, fs, 220.0);
        let lead_ii = synthetic_lead_with_t_delay(&r_peaks, n, fs, 250.0);
        let lead_v5 = synthetic_lead_with_t_delay(&r_peaks, n, fs, 290.0);

        let res = compute_qt_dispersion(
            &[("I", &lead_i), ("II", &lead_ii), ("V5", &lead_v5)],
            fs,
            Some(&r_peaks),
            QtcFormula::Bazett,
        )
        .unwrap();

        assert_eq!(res.min_qt_lead, "I");
        assert_eq!(res.max_qt_lead, "V5");
        // Expected QTd ~ 290 - 220 = 70 ms
        assert!(
            (res.qt_dispersion_ms - 70.0).abs() < 15.0,
            "expected QTd ~70 ms, got {} ms",
            res.qt_dispersion_ms
        );
        // At 60 BPM (RR = 1000 ms), Bazett QTc == QT
        assert!((res.qtc_dispersion_ms - res.qt_dispersion_ms).abs() < 1.0);
        assert!(res.jt_dispersion_ms > 50.0);
        assert!(res.qt_std_ms > 20.0);
    }

    #[test]
    fn identical_leads_yield_zero_qt_dispersion() {
        let synth = generate_ecg(&EcgConfig {
            heart_rate_bpm: 68.0,
            duration_secs: 10.0,
            sample_rate: 250.0,
            noise_std: 0.0,
            baseline_wander_amp: 0.0,
            powerline_interference: None,
            seed: 42,
        })
        .unwrap();
        let s = synth.signal.samples();
        let res = compute_qt_dispersion(&[("II", s), ("V2", s)], 250.0, None, QtcFormula::Fridericia)
            .unwrap();
        assert!(res.qt_dispersion_ms.abs() < 1e-9);
        assert!(res.qtc_dispersion_ms.abs() < 1e-9);
    }

    #[test]
    fn rejects_single_lead_and_mismatched_lengths() {
        assert!(compute_qt_dispersion(&[("I", &[0.0; 500])], 250.0, None, QtcFormula::Bazett).is_err());
        assert!(compute_qt_dispersion(
            &[("I", &[0.0; 500]), ("II", &[0.0; 400])],
            250.0,
            None,
            QtcFormula::Bazett
        )
        .is_err());
    }
}
