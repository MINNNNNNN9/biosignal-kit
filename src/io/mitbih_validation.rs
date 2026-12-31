//! Automated MIT-BIH Arrhythmia Database QRS/R-peak validation harness following the
//! ANSI/AAMI EC57 beat-matching protocol (`±150 ms` default tolerance, sensitivity,
//! positive predictivity, F1, DER, and gross/average dataset aggregates).

use crate::ecg::rpeak::detect_r_peaks;
use crate::error::{BiosignalError, Result};
use crate::io::wfdb::{parse_wfdb_header, parse_wfdb_signals};
use crate::io::wfdb_atr::{parse_wfdb_annotations, WfdbAnnotation};
use crate::signal::validate_sample_rate;

/// Per-record AAMI EC57 QRS / beat detection validation metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct BeatValidationMetrics {
    /// Record identifier (e.g., `"100"`).
    pub record_name: String,
    /// Number of reference beat annotations evaluated.
    pub total_reference_beats: usize,
    /// Number of detected beats evaluated.
    pub total_detected_beats: usize,
    /// Correctly matched beats (`TP`).
    pub true_positives: usize,
    /// Spurious detections with no matching reference beat (`FP`).
    pub false_positives: usize,
    /// Missed reference beats (`FN`).
    pub false_negatives: usize,
    /// Sensitivity `Se = TP / (TP + FN)` in `[0.0, 1.0]`.
    pub sensitivity: f64,
    /// Positive predictivity `+P = TP / (TP + FP)` in `[0.0, 1.0]`.
    pub positive_predictivity: f64,
    /// Harmonic F1 score `2*TP / (2*TP + FP + FN)` in `[0.0, 1.0]`.
    pub f1_score: f64,
    /// Detection error rate `DER = (FP + FN) / (TP + FN)`.
    pub detection_error_rate: f64,
    /// Mean absolute timing error across true-positive matches in milliseconds.
    pub mean_abs_error_ms: f64,
    /// Root-mean-square timing error across true-positive matches in milliseconds.
    pub rmse_ms: f64,
}

/// Multi-record MIT-BIH dataset validation summary (gross and average AAMI EC57 aggregates).
#[derive(Debug, Clone, PartialEq)]
pub struct MitBihValidationReport {
    /// Per-record validation metrics.
    pub records: Vec<BeatValidationMetrics>,
    /// Gross true positives summed across all records.
    pub gross_tp: usize,
    /// Gross false positives summed across all records.
    pub gross_fp: usize,
    /// Gross false negatives summed across all records.
    pub gross_fn: usize,
    /// Gross sensitivity across all beats in the dataset.
    pub gross_sensitivity: f64,
    /// Gross positive predictivity across all detections in the dataset.
    pub gross_positive_predictivity: f64,
    /// Gross F1 score across the dataset.
    pub gross_f1_score: f64,
    /// Gross detection error rate across the dataset.
    pub gross_der: f64,
    /// Unweighted mean sensitivity across records.
    pub average_sensitivity: f64,
    /// Unweighted mean positive predictivity across records.
    pub average_positive_predictivity: f64,
}

/// Evaluates detected beat sample indices against reference WFDB annotations using
/// greedy nearest-neighbor 1-to-1 matching within `tolerance_ms` (AAMI EC57 default: `150.0` ms).
pub fn evaluate_r_peak_detection(
    record_name: &str,
    reference_annotations: &[WfdbAnnotation],
    detected_peaks: &[usize],
    sample_rate: f64,
    tolerance_ms: f64,
) -> Result<BeatValidationMetrics> {
    validate_sample_rate(sample_rate)?;
    if !tolerance_ms.is_finite() || tolerance_ms <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "tolerance_ms",
            reason: "matching tolerance must be finite and > 0.0 ms",
        });
    }

    let mut ref_beats: Vec<usize> = reference_annotations
        .iter()
        .filter(|a| a.code.is_beat())
        .map(|a| a.sample)
        .collect();
    ref_beats.sort_unstable();

    let mut det_beats: Vec<usize> = detected_peaks.to_vec();
    det_beats.sort_unstable();

    let tol_samples = (tolerance_ms * 1e-3 * sample_rate).round() as usize;

    // Two-pointer nearest-match within tolerance window
    let mut i = 0usize;
    let mut j = 0usize;
    let mut tp = 0usize;
    let mut sum_abs_ms = 0.0_f64;
    let mut sum_sq_ms = 0.0_f64;
    let ms_per_sample = 1000.0 / sample_rate;

    while i < ref_beats.len() && j < det_beats.len() {
        let r = ref_beats[i];
        let d = det_beats[j];
        let diff = r.abs_diff(d);
        if diff <= tol_samples {
            // Check if the next detected peak is strictly closer to r, or next ref is closer to d
            if j + 1 < det_beats.len() && r.abs_diff(det_beats[j + 1]) < diff {
                j += 1;
                continue;
            }
            if i + 1 < ref_beats.len() && ref_beats[i + 1].abs_diff(d) < diff {
                i += 1;
                continue;
            }
            tp += 1;
            let err_ms = diff as f64 * ms_per_sample;
            sum_abs_ms += err_ms;
            sum_sq_ms += err_ms * err_ms;
            i += 1;
            j += 1;
        } else if d < r {
            j += 1;
        } else {
            i += 1;
        }
    }

    let total_ref = ref_beats.len();
    let total_det = det_beats.len();
    let fn_count = total_ref.saturating_sub(tp);
    let fp_count = total_det.saturating_sub(tp);

    let sensitivity = if total_ref > 0 {
        tp as f64 / total_ref as f64
    } else {
        1.0
    };
    let positive_predictivity = if total_det > 0 {
        tp as f64 / total_det as f64
    } else if total_ref == 0 {
        1.0
    } else {
        0.0
    };
    let denom_f1 = 2 * tp + fp_count + fn_count;
    let f1_score = if denom_f1 > 0 {
        (2 * tp) as f64 / denom_f1 as f64
    } else {
        1.0
    };
    let detection_error_rate = if total_ref > 0 {
        (fp_count + fn_count) as f64 / total_ref as f64
    } else {
        0.0
    };
    let mean_abs_error_ms = if tp > 0 { sum_abs_ms / tp as f64 } else { 0.0 };
    let rmse_ms = if tp > 0 {
        (sum_sq_ms / tp as f64).sqrt()
    } else {
        0.0
    };

    Ok(BeatValidationMetrics {
        record_name: record_name.to_string(),
        total_reference_beats: total_ref,
        total_detected_beats: total_det,
        true_positives: tp,
        false_positives: fp_count,
        false_negatives: fn_count,
        sensitivity,
        positive_predictivity,
        f1_score,
        detection_error_rate,
        mean_abs_error_ms,
        rmse_ms,
    })
}

/// End-to-end validation of a single WFDB record (`.hea` header text, `.dat` signal bytes,
/// `.atr` annotation bytes) on the chosen `channel_idx` using [`detect_r_peaks`].
pub fn validate_wfdb_record(
    hea_text: &str,
    dat_bytes: &[u8],
    atr_bytes: &[u8],
    channel_idx: usize,
    tolerance_ms: f64,
) -> Result<BeatValidationMetrics> {
    let header = parse_wfdb_header(hea_text)?;
    let record = parse_wfdb_signals(&header, dat_bytes)?;
    if channel_idx >= record.channels.len() {
        return Err(BiosignalError::InvalidParameter {
            name: "channel_idx",
            reason: "channel_idx exceeds number of channels in WFDB record",
        });
    }
    let annotations = parse_wfdb_annotations(atr_bytes)?;
    let detected = detect_r_peaks(&record.channels[channel_idx], record.header.sample_rate)?;
    evaluate_r_peak_detection(
        &record.header.record_name,
        &annotations,
        &detected,
        record.header.sample_rate,
        tolerance_ms,
    )
}

/// Aggregates per-record [`BeatValidationMetrics`] into a full AAMI EC57 gross + average
/// [`MitBihValidationReport`].
pub fn aggregate_mitbih_validation(
    records: Vec<BeatValidationMetrics>,
) -> Result<MitBihValidationReport> {
    if records.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }

    let gross_tp: usize = records.iter().map(|r| r.true_positives).sum();
    let gross_fp: usize = records.iter().map(|r| r.false_positives).sum();
    let gross_fn: usize = records.iter().map(|r| r.false_negatives).sum();

    let total_ref = gross_tp + gross_fn;
    let total_det = gross_tp + gross_fp;
    let gross_sensitivity = if total_ref > 0 {
        gross_tp as f64 / total_ref as f64
    } else {
        1.0
    };
    let gross_positive_predictivity = if total_det > 0 {
        gross_tp as f64 / total_det as f64
    } else {
        0.0
    };
    let denom_f1 = 2 * gross_tp + gross_fp + gross_fn;
    let gross_f1_score = if denom_f1 > 0 {
        (2 * gross_tp) as f64 / denom_f1 as f64
    } else {
        1.0
    };
    let gross_der = if total_ref > 0 {
        (gross_fp + gross_fn) as f64 / total_ref as f64
    } else {
        0.0
    };

    let n = records.len() as f64;
    let average_sensitivity = records.iter().map(|r| r.sensitivity).sum::<f64>() / n;
    let average_positive_predictivity =
        records.iter().map(|r| r.positive_predictivity).sum::<f64>() / n;

    Ok(MitBihValidationReport {
        records,
        gross_tp,
        gross_fp,
        gross_fn,
        gross_sensitivity,
        gross_positive_predictivity,
        gross_f1_score,
        gross_der,
        average_sensitivity,
        average_positive_predictivity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::wfdb::{
        write_wfdb_header, write_wfdb_signals, WfdbFormat, WfdbHeader, WfdbSignalSpec,
    };
    use crate::io::wfdb_atr::{write_wfdb_annotations, WfdbAnnotationCode};
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    #[test]
    fn validates_synthetic_mit_bih_360hz_wfdb_record_end_to_end() {
        let fs = 360.0;
        let synth = generate_ecg(&EcgConfig {
            heart_rate_bpm: 72.0,
            duration_secs: 15.0,
            sample_rate: fs,
            noise_std: 0.015,
            baseline_wander_amp: 0.08,
            powerline_interference: Some((60.0, 0.02)),
            seed: 100,
        })
        .unwrap();

        let n_samples = synth.signal.len();
        let header = WfdbHeader {
            record_name: "100_synth".to_string(),
            num_signals: 1,
            sample_rate: fs,
            num_samples: n_samples,
            signals: vec![WfdbSignalSpec {
                file_name: "100_synth.dat".to_string(),
                format: WfdbFormat::Format212,
                adc_gain: 200.0,
                baseline: 1024,
                units: "mV".to_string(),
                adc_resolution_bits: 11,
                adc_zero: 1024,
                initial_value: 1024,
                checksum: 0,
                block_size: 0,
                description: "MLII".to_string(),
            }],
            comments: vec!["Synthetic MIT-BIH validation record".to_string()],
        };

        let hea = write_wfdb_header(&header).unwrap();
        let dat = write_wfdb_signals(&header, &[synth.signal.samples().to_vec()]).unwrap();

        let mut anns = vec![WfdbAnnotation {
            sample: 0,
            code: WfdbAnnotationCode::RhythmChange,
            subtyp: 0,
            chan: 0,
            num: 0,
            aux: Some("(N".to_string()),
        }];
        for &r in &synth.r_peaks {
            anns.push(WfdbAnnotation::new(r, WfdbAnnotationCode::Normal));
        }
        let atr = write_wfdb_annotations(&anns).unwrap();

        let metrics = validate_wfdb_record(&hea, &dat, &atr, 0, 150.0).unwrap();
        assert!(
            metrics.sensitivity >= 0.95,
            "expected sensitivity >= 0.95, got {}",
            metrics.sensitivity
        );
        assert!(
            metrics.positive_predictivity >= 0.95,
            "expected +P >= 0.95, got {}",
            metrics.positive_predictivity
        );
        assert!(
            metrics.mean_abs_error_ms < 25.0,
            "expected mean abs timing error < 25 ms, got {} ms",
            metrics.mean_abs_error_ms
        );

        let report = aggregate_mitbih_validation(vec![metrics]).unwrap();
        assert!(report.gross_f1_score >= 0.95);
        assert!(report.gross_der <= 0.10);
    }

    #[test]
    fn evaluates_tp_fp_fn_and_ignores_non_beat_annotations() {
        let anns = vec![
            WfdbAnnotation::new(10, WfdbAnnotationCode::RhythmChange),
            WfdbAnnotation::new(360, WfdbAnnotationCode::Normal),
            WfdbAnnotation::new(720, WfdbAnnotationCode::Pvc),
            WfdbAnnotation::new(1080, WfdbAnnotationCode::Normal),
        ];
        // Match beat 1 (offset 3), match beat 2 (offset 5), miss beat 3, add 1 FP at 1500
        let det = vec![363, 715, 1500];
        let m = evaluate_r_peak_detection("test", &anns, &det, 360.0, 150.0).unwrap();
        assert_eq!(m.total_reference_beats, 3);
        assert_eq!(m.true_positives, 2);
        assert_eq!(m.false_positives, 1);
        assert_eq!(m.false_negatives, 1);
        assert!((m.sensitivity - 2.0 / 3.0).abs() < 1e-12);
        assert!((m.positive_predictivity - 2.0 / 3.0).abs() < 1e-12);
    }
}
