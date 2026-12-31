//! End-to-end integration tests for Elliptic IIR, Parks-McClellan Remez FIR,
//! polyphase multirate resampling, fetal/maternal ECG separation, multi-lead QT dispersion,
//! SpO2 ODI3/ODI4, PhysioNet WFDB `.atr` I/O, and automated MIT-BIH validation.

use std::f64::consts::TAU;

use biosignal_kit::ecg::{
    compute_qt_dispersion, separate_fetal_ecg_single_channel, FetalEcgConfig, QtcFormula,
};
use biosignal_kit::filter::{remez_lowpass, EllipticCascade};
use biosignal_kit::io::{
    aggregate_mitbih_validation, parse_wfdb_annotations, validate_wfdb_record,
    write_wfdb_annotations, write_wfdb_header, write_wfdb_signals, WfdbAnnotation,
    WfdbAnnotationCode, WfdbFormat, WfdbHeader, WfdbSignalSpec,
};
use biosignal_kit::ppg::{compute_spo2_odi, OdiConfig, OdiSeverity};
use biosignal_kit::resample::{polyphase_decimate, polyphase_interpolate, polyphase_resample};
use biosignal_kit::stats::rms;
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::sine_wave;

#[test]
fn elliptic_remez_and_polyphase_multirate_pipeline() {
    let fs = 400.0;
    let in_band = sine_wave(12.0, 1.0, 0.0, 4.0, fs).unwrap();
    let out_band = sine_wave(80.0, 1.0, 0.0, 4.0, fs).unwrap();
    let mixed: Vec<f64> = in_band
        .samples()
        .iter()
        .zip(out_band.samples().iter())
        .map(|(a, b)| a + b)
        .collect();

    // 1. Elliptic 6th-order low-pass filter
    let ellip = EllipticCascade::lowpass(fs, 25.0, 6, 0.5, 45.0).unwrap();
    let y_ellip = ellip.filtfilt(&mixed).unwrap();
    let err_ellip: Vec<f64> = y_ellip[300..1300]
        .iter()
        .zip(in_band.samples()[300..1300].iter())
        .map(|(a, b)| a - b)
        .collect();
    assert!(rms(&err_ellip).unwrap() < 0.05);

    // 2. Remez equiripple FIR low-pass filter
    let remez = remez_lowpass(51, 20.0, 45.0, fs, 1.0, 2.0).unwrap();
    let y_remez = remez.filter_centered(&mixed).unwrap();
    let err_remez: Vec<f64> = y_remez[300..1300]
        .iter()
        .zip(in_band.samples()[300..1300].iter())
        .map(|(a, b)| a - b)
        .collect();
    assert!(rms(&err_remez).unwrap() < 0.03);

    // 3. Anti-aliasing polyphase decimate 400 -> 100 Hz, then interpolate 100 -> 200 Hz, then rational 200 -> 250 Hz
    let dec = polyphase_decimate(&mixed, fs, 4, 16).unwrap();
    assert!((dec.sample_rate() - 100.0).abs() < 1e-12);
    let interp = polyphase_interpolate(dec.samples(), dec.sample_rate(), 2, 12).unwrap();
    assert!((interp.sample_rate() - 200.0).abs() < 1e-12);
    let rat = polyphase_resample(interp.samples(), interp.sample_rate(), 5, 4, 12).unwrap();
    assert!((rat.sample_rate() - 250.0).abs() < 1e-9);

    let err_rat: Vec<f64> = (100..900)
        .map(|i| {
            let t = i as f64 / 250.0;
            rat.samples()[i] - (TAU * 12.0 * t).sin()
        })
        .collect();
    assert!(rms(&err_rat).unwrap() < 0.05);
}

#[test]
fn fetal_ecg_qt_dispersion_and_spo2_odi_multimodal_pipeline() {
    let fs = 250.0;
    let maternal = generate_ecg(&EcgConfig {
        heart_rate_bpm: 72.0,
        duration_secs: 12.0,
        sample_rate: fs,
        noise_std: 0.005,
        baseline_wander_amp: 0.04,
        powerline_interference: None,
        seed: 71,
    })
    .unwrap();
    let fetal = generate_ecg(&EcgConfig {
        heart_rate_bpm: 148.0,
        duration_secs: 12.0,
        sample_rate: fs,
        noise_std: 0.002,
        baseline_wander_amp: 0.0,
        powerline_interference: None,
        seed: 73,
    })
    .unwrap();
    let abdominal: Vec<f64> = maternal
        .signal
        .samples()
        .iter()
        .zip(fetal.signal.samples().iter())
        .map(|(&m, &f)| m + 0.30 * f)
        .collect();

    let sep = separate_fetal_ecg_single_channel(&abdominal, fs, &FetalEcgConfig::default()).unwrap();
    assert!((sep.maternal_hr_bpm.unwrap() - 72.0).abs() < 3.0);
    assert!((sep.fetal_hr_bpm.unwrap() - 148.0).abs() < 8.0);

    // Multi-lead QT dispersion on maternal ECG leads
    let s = maternal.signal.samples();
    let qtd = compute_qt_dispersion(
        &[("I", s), ("II", s), ("V5", s)],
        fs,
        Some(&maternal.r_peaks),
        QtcFormula::Bazett,
    )
    .unwrap();
    assert_eq!(qtd.per_lead.len(), 3);
    assert!(qtd.qt_dispersion_ms.abs() < 1e-9);

    // SpO2 ODI3/ODI4 over 30 minutes (1800 s) with 10 events of 5% drop -> ODI3 = ODI4 = 20/hr (Moderate)
    let mut spo2 = vec![97.0; 1800];
    for k in 0..10 {
        let start = 100 + k * 160;
        for v in &mut spo2[start..start + 20] {
            *v = 92.0;
        }
    }
    let odi = compute_spo2_odi(&spo2, 1.0, &OdiConfig::default()).unwrap();
    assert_eq!(odi.events_3pct.len(), 10);
    assert_eq!(odi.events_4pct.len(), 10);
    assert!((odi.odi3 - 20.0).abs() < 1e-9);
    assert_eq!(odi.severity_odi3, OdiSeverity::Moderate);
}

#[test]
fn wfdb_atr_and_multi_record_mitbih_validation_pipeline() {
    let fs = 360.0;
    let mut metrics_all = Vec::new();

    for (rec_id, bpm, seed) in [("100", 72.0, 100u64), ("101", 64.0, 101u64)] {
        let synth = generate_ecg(&EcgConfig {
            heart_rate_bpm: bpm,
            duration_secs: 15.0,
            sample_rate: fs,
            noise_std: 0.015,
            baseline_wander_amp: 0.06,
            powerline_interference: None,
            seed,
        })
        .unwrap();

        let header = WfdbHeader {
            record_name: rec_id.to_string(),
            num_signals: 1,
            sample_rate: fs,
            num_samples: synth.signal.len(),
            signals: vec![WfdbSignalSpec {
                file_name: format!("{rec_id}.dat"),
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
            comments: vec![],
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
        let parsed = parse_wfdb_annotations(&atr).unwrap();
        assert_eq!(parsed, anns);

        let m = validate_wfdb_record(&hea, &dat, &atr, 0, 150.0).unwrap();
        assert!(m.sensitivity >= 0.95);
        assert!(m.positive_predictivity >= 0.95);
        metrics_all.push(m);
    }

    let report = aggregate_mitbih_validation(metrics_all).unwrap();
    assert_eq!(report.records.len(), 2);
    assert!(report.gross_sensitivity >= 0.95);
    assert!(report.gross_positive_predictivity >= 0.95);
    assert!(report.gross_f1_score >= 0.95);
}
