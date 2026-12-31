//! End-to-end integration tests for real-time multichannel streaming & online BCI,
//! HL7 aECG XML, EDF+C multi-rate export/import, and C-ABI FFI bindings.

use std::f64::consts::TAU;

use biosignal_kit::eeg::{LdaClassifier, RiemannianMdmClassifier};
use biosignal_kit::ffi::{
    biosignal_butterworth_lowpass_filtfilt, biosignal_detect_r_peaks, biosignal_hrv_time_metrics,
    biosignal_streaming_rpeak_create, biosignal_streaming_rpeak_free,
    biosignal_streaming_rpeak_push, c_header_string, BiosignalStatus,
};
use biosignal_kit::io::{
    parse_edf_plus, parse_hl7_aecg, write_edf_plus, write_hl7_aecg, EdfAnnotation, EdfWriteMeta,
    Hl7AecgDocument, Hl7Annotation, Hl7Lead,
};
use biosignal_kit::streaming::{
    regularized_covariance, MultiChannelRingBuffer, StreamingBciBackend, StreamingBciPipeline,
    StreamingSpatialFilter,
};
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::sine_wave;

#[test]
fn online_multichannel_car_and_bci_lda_and_mdm_pipelines() {
    let fs = 128.0;
    let win = 64;

    // 1. Streaming CAR + Log-Var LDA pipeline
    let feats = vec![
        vec![-0.2, -1.8],
        vec![-0.3, -1.6],
        vec![-1.8, -0.2],
        vec![-1.7, -0.3],
    ];
    let lda = LdaClassifier::fit(&feats, &[false, false, true, true], 0.1).unwrap();
    let sf = StreamingSpatialFilter::car(2).unwrap();
    let mut lda_pipe = StreamingBciPipeline::new(
        2,
        fs,
        None,
        Some(sf),
        win,
        32,
        StreamingBciBackend::LogVarLda(lda),
    )
    .unwrap();

    // Feed frames with high variance difference
    let mut rb = MultiChannelRingBuffer::new(2, win).unwrap();
    let mut emitted = 0usize;
    for i in 0..128 {
        let t = i as f64 / fs;
        let frame = [0.2 * (TAU * 10.0 * t).sin(), 2.0 * (TAU * 10.0 * t).sin()];
        rb.push_frame(&frame).unwrap();
        if lda_pipe.push_frame(&frame).unwrap().is_some() {
            emitted += 1;
        }
    }
    assert!(rb.is_full());
    assert!(emitted >= 2);

    // 2. Streaming Riemannian MDM pipeline
    let make_trial = |a0: f64, a1: f64| -> Vec<Vec<f64>> {
        let ch0 = (0..win)
            .map(|i| a0 * (TAU * 10.0 * i as f64 / fs).sin() + 0.1 * (TAU * 20.0 * i as f64 / fs).cos())
            .collect();
        let ch1 = (0..win)
            .map(|i| a1 * (TAU * 10.0 * i as f64 / fs).cos() + 0.1 * (TAU * 16.0 * i as f64 / fs).sin())
            .collect();
        vec![ch0, ch1]
    };
    let covs = vec![
        regularized_covariance(&make_trial(3.0, 0.4), 0.05).unwrap(),
        regularized_covariance(&make_trial(2.7, 0.5), 0.05).unwrap(),
        regularized_covariance(&make_trial(0.4, 3.0), 0.05).unwrap(),
        regularized_covariance(&make_trial(0.5, 2.8), 0.05).unwrap(),
    ];
    let mdm = RiemannianMdmClassifier::fit(&covs, &[0, 0, 1, 1]).unwrap();
    let mut mdm_pipe = StreamingBciPipeline::new(
        2,
        fs,
        Some((6.0, 30.0)),
        None,
        win,
        32,
        StreamingBciBackend::RiemannianMdm {
            classifier: mdm,
            cov_shrinkage: 0.05,
        },
    )
    .unwrap();

    let mut last_pred = None;
    for i in 0..160 {
        let t = i as f64 / fs;
        let frame = [
            3.0 * (TAU * 10.0 * t).sin() + 0.1 * (TAU * 20.0 * t).cos(),
            0.4 * (TAU * 10.0 * t).cos() + 0.1 * (TAU * 16.0 * t).sin(),
        ];
        if let Some(p) = mdm_pipe.push_frame(&frame).unwrap() {
            last_pred = Some(p);
        }
    }
    assert_eq!(last_pred.unwrap().predicted_class, 0);
}

#[test]
fn hl7_aecg_and_edf_plus_multirate_clinical_interop() {
    // 1. HL7 aECG XML round-trip
    let doc = Hl7AecgDocument {
        document_id: "2.16.840.1.113883.3.999".to_string(),
        subject_id: "PAT-2026".to_string(),
        effective_time_low: "20261231110000".to_string(),
        effective_time_high: "20261231110005".to_string(),
        sample_rate_hz: 250.0,
        leads: vec![
            Hl7Lead {
                code: "MDC_ECG_LEAD_II".to_string(),
                origin_uv: 0.0,
                scale_uv: 2.5,
                samples_uv: vec![0.0, 50.0, 300.0, -75.0, 20.0],
            },
            Hl7Lead {
                code: "MDC_ECG_LEAD_V5".to_string(),
                origin_uv: 0.0,
                scale_uv: 2.5,
                samples_uv: vec![0.0, 35.0, 210.0, -40.0, 15.0],
            },
        ],
        annotations: vec![Hl7Annotation {
            code: "MDC_ECG_TIME_PD_QT".to_string(),
            value: 398.0,
            unit: "ms".to_string(),
        }],
    };
    let xml = write_hl7_aecg(&doc).unwrap();
    let parsed_doc = parse_hl7_aecg(&xml).unwrap();
    assert_eq!(parsed_doc, doc);

    // 2. EDF+C multi-rate export + embedded annotations round-trip
    let ecg = sine_wave(1.2, 1.0, 0.0, 3.0, 250.0)
        .unwrap()
        .with_label("ECG II")
        .with_unit("mV");
    let resp = sine_wave(0.25, 1.5, 0.0, 3.0, 25.0)
        .unwrap()
        .with_label("RESP")
        .with_unit("au");
    let anns = vec![EdfAnnotation {
        onset_secs: 1.25,
        duration_secs: Some(0.5),
        description: "PVC".to_string(),
    }];
    let edf_bytes = write_edf_plus(&EdfWriteMeta::default(), &[&ecg, &resp], &anns, 1.0).unwrap();
    let parsed_edf = parse_edf_plus(&edf_bytes).unwrap();
    assert_eq!(parsed_edf.header.reserved, "EDF+C");
    assert_eq!(parsed_edf.signals.len(), 2);
    assert_eq!(parsed_edf.annotations, anns);
}

#[test]
fn c_abi_ffi_end_to_end_ecg_pipeline() {
    let synth = generate_ecg(&EcgConfig {
        heart_rate_bpm: 66.0,
        duration_secs: 10.0,
        sample_rate: 250.0,
        noise_std: 0.01,
        baseline_wander_amp: 0.03,
        powerline_interference: None,
        seed: 88,
    })
    .unwrap();
    let raw = synth.signal.samples();
    let mut lp = vec![0.0; raw.len()];

    unsafe {
        assert_eq!(
            biosignal_butterworth_lowpass_filtfilt(raw.as_ptr(), raw.len(), 250.0, 40.0, 4, lp.as_mut_ptr()),
            BiosignalStatus::Ok
        );
        let mut peaks = vec![0usize; 64];
        let mut count = 0usize;
        assert_eq!(
            biosignal_detect_r_peaks(lp.as_ptr(), lp.len(), 250.0, peaks.as_mut_ptr(), peaks.len(), &mut count),
            BiosignalStatus::Ok
        );
        assert!(count >= 9);

        let rrs: Vec<f64> = peaks[..count]
            .windows(2)
            .map(|w| (w[1] - w[0]) as f64 * 1000.0 / 250.0)
            .collect();
        let (mut sdnn, mut rmssd, mut pnn50, mut hr) = (0.0, 0.0, 0.0, 0.0);
        assert_eq!(
            biosignal_hrv_time_metrics(rrs.as_ptr(), rrs.len(), &mut sdnn, &mut rmssd, &mut pnn50, &mut hr),
            BiosignalStatus::Ok
        );
        assert!((hr - 66.0).abs() < 3.0);

        let handle = biosignal_streaming_rpeak_create(250.0);
        assert!(!handle.is_null());
        let mut detected = 0usize;
        for &x in &lp {
            let mut is_pk = 0u8;
            let mut idx = 0usize;
            assert_eq!(
                biosignal_streaming_rpeak_push(handle, x, &mut is_pk, &mut idx),
                BiosignalStatus::Ok
            );
            if is_pk != 0 {
                detected += 1;
            }
        }
        biosignal_streaming_rpeak_free(handle);
        assert!(detected >= 8);
    }

    assert!(c_header_string().contains("BIOSIGNAL_KIT_H"));
}
