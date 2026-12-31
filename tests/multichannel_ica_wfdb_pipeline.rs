use std::f64::consts::TAU;

use biosignal_kit::ecg::{delineate_ecg_beats, detect_r_peaks};
use biosignal_kit::eeg::{compute_pac, detect_k_complexes, KComplexConfig, PacConfig};
use biosignal_kit::io::wfdb::{
    parse_wfdb_header, parse_wfdb_signals, write_wfdb_header, write_wfdb_signals, WfdbFormat,
    WfdbHeader, WfdbSignalSpec,
};
use biosignal_kit::linalg::Matrix;
use biosignal_kit::multichannel::{compute_pca, fast_ica, FastIcaConfig, MultiChannelSignal};
use biosignal_kit::ppg::compute_ppg_sqi;
use biosignal_kit::resp::{detect_apnea_hypopnea, ApneaConfig, ApneaEventKind};
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::ppg::{generate_ppg, PpgConfig};

fn abs_pearson(a: &[f64], b: &[f64]) -> f64 {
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
    (num / (da * db).sqrt()).abs()
}

#[test]
fn pca_and_fast_ica_separate_mixed_multichannel_sources() {
    let fs = 200.0;
    let n = 1000;
    let s1: Vec<f64> = (0..n).map(|i| (TAU * 3.0 * i as f64 / fs).sin()).collect();
    let s2: Vec<f64> = (0..n)
        .map(|i| {
            let phase = (i as f64 / fs * 7.0) % 1.0;
            if phase < 0.5 { 1.0 } else { -1.0 }
        })
        .collect();

    // Linearly mix two independent sources into 2 observed channels.
    let ch0: Vec<f64> = s1.iter().zip(&s2).map(|(a, b)| 0.8 * a + 0.6 * b).collect();
    let ch1: Vec<f64> = s1.iter().zip(&s2).map(|(a, b)| -0.4 * a + 0.9 * b).collect();

    let mc = MultiChannelSignal::from_rows(vec!["Ch1".into(), "Ch2".into()], vec![ch0, ch1], fs)
        .unwrap();

    let pca = compute_pca(&mc, None).unwrap();
    let var_sum: f64 = pca.explained_variance_ratio.iter().sum();
    assert!((var_sum - 1.0).abs() < 1e-6);

    let ica = fast_ica(&mc, FastIcaConfig::default()).unwrap();
    let ic0 = ica.sources.channel(0).unwrap().samples();
    let ic1 = ica.sources.channel(1).unwrap().samples();

    let match_direct = abs_pearson(ic0, &s1).min(abs_pearson(ic1, &s2));
    let match_swapped = abs_pearson(ic0, &s2).min(abs_pearson(ic1, &s1));
    assert!(
        match_direct.max(match_swapped) > 0.90,
        "expected FastICA source recovery > 0.90, got direct={match_direct}, swapped={match_swapped}"
    );

    // Verify matrix linear solver consistency on the unmixing / mixing matrices.
    let ident = ica.unmixing_matrix.matmul(&ica.mixing_matrix).unwrap();
    let eye = Matrix::identity(2).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            assert!((ident.get(r, c) - eye.get(r, c)).abs() < 1e-3);
        }
    }
}

#[test]
fn wfdb_round_trip_feeds_ecg_rpeak_and_pqrst_delineation() {
    let synth = generate_ecg(&EcgConfig {
        heart_rate_bpm: 68.0,
        duration_secs: 10.0,
        sample_rate: 250.0,
        noise_std: 0.004,
        baseline_wander_amp: 0.0,
        powerline_interference: None,
        seed: 19,
    })
    .unwrap();

    let samples = synth.signal.samples().to_vec();
    let header = WfdbHeader {
        record_name: "ecg_test".into(),
        num_signals: 1,
        sample_rate: 250.0,
        num_samples: samples.len(),
        signals: vec![WfdbSignalSpec {
            file_name: "ecg_test.dat".into(),
            format: WfdbFormat::Format212,
            adc_gain: 400.0,
            baseline: 0,
            units: "mV".into(),
            adc_resolution_bits: 12,
            adc_zero: 0,
            initial_value: 0,
            checksum: 0,
            block_size: 0,
            description: "MLII".into(),
        }],
        comments: vec!["Synthetic ECG WFDB pipeline test".into()],
    };

    let hea_text = write_wfdb_header(&header).unwrap();
    let parsed_hdr = parse_wfdb_header(&hea_text).unwrap();
    let dat_bytes = write_wfdb_signals(&parsed_hdr, &[samples]).unwrap();
    let rec = parse_wfdb_signals(&parsed_hdr, &dat_bytes).unwrap();

    let r_peaks = detect_r_peaks(&rec.channels[0], rec.header.sample_rate).unwrap();
    assert!(r_peaks.len() >= 9);

    let delin = delineate_ecg_beats(&rec.channels[0], &r_peaks, rec.header.sample_rate).unwrap();
    assert!(delin.beats.len() >= 8);
    assert!((100.0..=240.0).contains(&delin.mean_pr_ms));
    assert!((50.0..=150.0).contains(&delin.mean_qrs_ms));
    assert!((280.0..=480.0).contains(&delin.mean_qt_ms));
}

#[test]
fn polysomnography_sleep_events_pac_apnea_and_ppg_sqi_pipeline() {
    // 1. EEG K-complex detection
    let fs_eeg = 200.0;
    let n_eeg = (fs_eeg * 10.0) as usize;
    let mut eeg = vec![0.0; n_eeg];
    for (i, slot) in eeg.iter_mut().enumerate() {
        let t = i as f64 / fs_eeg;
        let kc_neg = -95.0 * (-0.5 * ((t - 4.0) / 0.08).powi(2)).exp();
        let kc_pos = 70.0 * (-0.5 * ((t - 4.35) / 0.12).powi(2)).exp();
        *slot = kc_neg + kc_pos + 3.0 * (TAU * 10.0 * t).sin();
    }
    let kcs = detect_k_complexes(&eeg, fs_eeg, KComplexConfig::default()).unwrap();
    assert_eq!(kcs.len(), 1);

    // 2. EEG theta-gamma Phase-Amplitude Coupling (PAC)
    let mut pac_sig = vec![0.0; n_eeg];
    for (i, slot) in pac_sig.iter_mut().enumerate() {
        let t = i as f64 / fs_eeg;
        let theta_phase = TAU * 6.0 * t;
        let env = 0.5 * (1.0 + theta_phase.cos());
        *slot = theta_phase.cos() + (0.2 + 0.8 * env) * (TAU * 45.0 * t).sin();
    }
    let pac = compute_pac(&pac_sig, fs_eeg, PacConfig::default()).unwrap();
    assert!(pac.modulation_index > 0.02);

    // 3. Respiratory apnea detection
    let fs_resp = 20.0;
    let n_resp = (fs_resp * 120.0) as usize;
    let resp: Vec<f64> = (0..n_resp)
        .map(|i| {
            let t = i as f64 / fs_resp;
            let amp = if (45.0..60.0).contains(&t) { 0.02 } else { 1.0 };
            amp * (TAU * 0.25 * t).sin()
        })
        .collect();
    let apnea = detect_apnea_hypopnea(&resp, fs_resp, &ApneaConfig::default()).unwrap();
    assert_eq!(apnea.apnea_count, 1);
    assert_eq!(apnea.events[0].kind, ApneaEventKind::Apnea);

    // 4. PPG Signal Quality Index
    let ppg = generate_ppg(&PpgConfig {
        pulse_rate_bpm: 66.0,
        duration_secs: 10.0,
        sample_rate: 100.0,
        dicrotic_ratio: 0.35,
        noise_std: 0.01,
        seed: 11,
    })
    .unwrap();
    let ppg_dc: Vec<f64> = ppg.signal.samples().iter().map(|&x| x + 100.0).collect();
    let sqi = compute_ppg_sqi(&ppg_dc, 100.0).unwrap();
    assert!(sqi.overall_quality > 0.75);
}
