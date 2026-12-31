//! Sprint 4 multimodal integration tests: EEG sleep-staging feature extraction,
//! EDA/EMG/respiration analysis, cubic resampling, and ECG signal quality screening.

use std::f64::consts::TAU;

use biosignal_kit::ecg::compute_ecg_sqi;
use biosignal_kit::eda::analyze_eda;
use biosignal_kit::eeg::{
    compute_eeg_bandpowers, compute_hjorth, detect_sleep_spindles, sef95, spectral_entropy,
    SpindleConfig,
};
use biosignal_kit::emg::analyze_emg;
use biosignal_kit::resample::resample_cubic;
use biosignal_kit::resp::analyze_respiration;
use biosignal_kit::spectral::welch_psd;
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::sine_wave;
use biosignal_kit::window::WindowType;

#[test]
fn multimodal_psg_epoch_extracts_sleep_eeg_respiration_and_ecg_sqi() {
    let fs = 200.0;
    let n = (30.0 * fs) as usize;

    // 30 s simulated N2 sleep EEG epoch with 1.5 Hz delta background + 13.5 Hz spindle at t=14 s
    let eeg: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            let bg = 20.0 * (TAU * 1.5 * t).sin();
            let spindle = 28.0 * (-0.5 * ((t - 14.0) / 0.38).powi(2)).exp() * (TAU * 13.5 * t).sin();
            bg + spindle
        })
        .collect();

    let bands = compute_eeg_bandpowers(&eeg, fs).unwrap();
    let hjorth = compute_hjorth(&eeg).unwrap();
    let psd = welch_psd(&eeg, fs, 400, 200, WindowType::Hann).unwrap();
    let h_spec = spectral_entropy(&psd.psd).unwrap();
    let edge95 = sef95(&psd.freqs_hz, &psd.psd).unwrap();
    let spindles = detect_sleep_spindles(&eeg, fs, &SpindleConfig::default()).unwrap();

    assert!(bands.rel_delta > 0.5);
    assert!(hjorth.activity > 0.0 && hjorth.mobility > 0.0);
    assert!(h_spec > 0.0 && h_spec < 0.8);
    assert!(edge95 < 25.0);
    assert_eq!(spindles.len(), 1);

    // Resample 10 Hz respiration signal up to 20 Hz and verify 12 BrPM (0.2 Hz) recovery
    let resp_10hz = sine_wave(0.20, 1.0, 0.0, 30.0, 10.0).unwrap();
    let resp_20hz = resample_cubic(resp_10hz.samples(), 10.0, 20.0).unwrap();
    let resp_feat = analyze_respiration(resp_20hz.samples(), 20.0).unwrap();
    assert!((resp_feat.mean_rate_brpm.unwrap() - 12.0).abs() < 0.6);

    // Verify clean ECG passes clinical SQI gates
    let ecg = generate_ecg(&EcgConfig {
        heart_rate_bpm: 64.0,
        duration_secs: 10.0,
        sample_rate: 250.0,
        noise_std: 0.015,
        ..Default::default()
    })
    .unwrap();
    let sqi = compute_ecg_sqi(ecg.signal.samples(), 250.0).unwrap();
    assert!(sqi.k_sqi > 5.0 && sqi.bas_sqi > 0.9);
}

#[test]
fn eda_and_emg_multimodal_stress_metrics_work_together() {
    let eda_fs = 10.0;
    let eda: Vec<f64> = (0..400)
        .map(|i| {
            let t = i as f64 / eda_fs;
            3.0 + 0.5 * (-0.5 * ((t - 18.0) / 1.5).powi(2)).exp()
        })
        .collect();
    let eda_res = analyze_eda(&eda, eda_fs, 0.1, 2.0).unwrap();
    assert_eq!(eda_res.scr_peaks.len(), 1);

    let emg = sine_wave(95.0, 1.5, 0.0, 2.0, 1000.0).unwrap();
    let emg_res = analyze_emg(emg.samples(), 1000.0).unwrap();
    assert!((emg_res.median_frequency_hz - 95.0).abs() < 5.0);
}
