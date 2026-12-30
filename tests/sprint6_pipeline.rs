//! End-to-end integration tests for Sprint 6 biomedical signal processing pipelines.

use std::f64::consts::TAU;

use biosignal_kit::ecg::{measure_st_segments, StConfig};
use biosignal_kit::eeg::{
    band_coherence, band_phase_locking_value, magnitude_squared_coherence,
};
use biosignal_kit::features::{
    higuchi_fractal_dimension, line_length, mean_tkeo, zero_crossing_rate,
};
use biosignal_kit::filter::FirFilter;
use biosignal_kit::imu::{
    classify_activity, detect_steps, enmo, vector_magnitude, ActivityIntensity, ActivityThresholds,
    StepConfig,
};
use biosignal_kit::multichannel::MultiChannelSignal;
use biosignal_kit::sleep::{analyze_hypnogram, SleepStage};
use biosignal_kit::spectral::{estimate_lag, hilbert_analysis};
use biosignal_kit::window::WindowType;

#[test]
fn multichannel_eeg_car_fir_connectivity_hilbert_and_features_pipeline() {
    let fs = 256.0;
    let n = 2048; // 8 seconds

    let mut fp1 = Vec::with_capacity(n);
    let mut fp2 = Vec::with_capacity(n);
    let mut c3 = Vec::with_capacity(n);
    let mut c4 = Vec::with_capacity(n);

    for i in 0..n {
        let t = i as f64 / fs;
        // Common-mode 60 Hz artifact present equally across all electrodes
        let common_60hz = 2.0 * (TAU * 60.0 * t).sin();
        // Phase-locked 10 Hz alpha on Fp1/Fp2 (opposite polarity on C3/C4 so CAR preserves it cleanly)
        let alpha_1 = (TAU * 10.0 * t).sin();
        let alpha_2 = (TAU * 10.0 * t + 0.4).sin();
        let beta_c3 = 0.5 * (TAU * 22.0 * t).sin();
        let beta_c4 = 0.5 * (TAU * 27.0 * t).cos();

        fp1.push(common_60hz + alpha_1);
        fp2.push(common_60hz + alpha_2);
        c3.push(common_60hz - alpha_1 + beta_c3);
        c4.push(common_60hz - alpha_2 + beta_c4);
    }

    let rec = MultiChannelSignal::from_rows(
        vec!["Fp1".into(), "Fp2".into(), "C3".into(), "C4".into()],
        vec![fp1, fp2, c3, c4],
        fs,
    )
    .unwrap();

    // 1. Common Average Reference strips the common-mode 60 Hz interference
    let car = rec.common_average_reference().unwrap();
    let frontal = car.select_labels(&["Fp1", "Fp2"]).unwrap();
    let s1 = frontal.channel_by_label("Fp1").unwrap().samples();
    let s2 = frontal.channel_by_label("Fp2").unwrap().samples();

    // 2. Linear-phase FIR bandpass isolates 8-12 Hz alpha band
    let alpha_fir = FirFilter::bandpass(81, 8.0, 12.0, fs, WindowType::Hamming).unwrap();
    let a1 = alpha_fir.filter_centered(s1).unwrap();
    let a2 = alpha_fir.filter_centered(s2).unwrap();

    // 3. Cross-channel coherence and PLV confirm strong alpha synchronization
    let coh = magnitude_squared_coherence(&a1, &a2, fs, 256, 128, WindowType::Hann).unwrap();
    let alpha_coh = band_coherence(&coh, 9.0, 11.0).unwrap();
    assert!(alpha_coh > 0.90, "expected alpha coherence > 0.90, got {alpha_coh}");

    let plv = band_phase_locking_value(s1, s2, 8.0, 12.0, fs, 81).unwrap();
    assert!(plv > 0.90, "expected alpha PLV > 0.90, got {plv}");

    // 4. Hilbert analysis recovers ~10 Hz instantaneous frequency on interior samples
    let hilb = hilbert_analysis(&a1, fs).unwrap();
    let interior_freq: f64 = hilb.instantaneous_freq_hz[200..(n - 200)]
        .iter()
        .sum::<f64>()
        / (n - 400) as f64;
    assert!(
        (interior_freq - 10.0).abs() < 0.25,
        "expected ~10 Hz instantaneous frequency, got {interior_freq}"
    );

    // 5. Nonlinear/morphological features are finite and within physical bounds
    let zcr = zero_crossing_rate(&a1[200..(n - 200)]).unwrap();
    let ll = line_length(&a1[200..(n - 200)]).unwrap();
    let tkeo_val = mean_tkeo(&a1[200..(n - 200)]).unwrap();
    let hfd = higuchi_fractal_dimension(&a1[200..(n - 200)], 10).unwrap();

    assert!(zcr > 0.05 && zcr < 0.12);
    assert!(ll > 10.0);
    assert!(tkeo_val > 0.0);
    assert!((0.95..=1.25).contains(&hfd));
}

#[test]
fn multimodal_lag_imu_sleep_and_ecg_st_pipeline() {
    // 1. Cross-correlation lag estimation (e.g., ECG-to-PPG pulse transit delay = 15 samples @ 100 Hz)
    let fs_lag = 100.0;
    let mut proximal = vec![0.0; 300];
    for (i, sample) in proximal.iter_mut().enumerate().take(150).skip(70) {
        let u = (i as f64 - 110.0) / 7.0;
        *sample = (-0.5 * u * u).exp();
    }
    let mut distal = vec![0.0; 300];
    distal[15..300].copy_from_slice(&proximal[..285]);
    let lag = estimate_lag(&proximal, &distal, fs_lag, Some(40)).unwrap();
    assert_eq!(lag.lag_samples, 15);
    assert!((lag.lag_seconds - 0.15).abs() < 1e-12);

    // 2. Triaxial IMU walking analysis
    let fs_imu = 50.0;
    let n_imu = 500;
    let x: Vec<f64> = (0..n_imu)
        .map(|i| 0.1 * (TAU * 2.0 * i as f64 / fs_imu).cos())
        .collect();
    let y = vec![0.0; n_imu];
    let z: Vec<f64> = (0..n_imu)
        .map(|i| 1.0 + 0.45 * (TAU * 2.0 * i as f64 / fs_imu).sin())
        .collect();

    let vm = vector_magnitude(&x, &y, &z).unwrap();
    assert_eq!(vm.len(), n_imu);
    let e = enmo(&x, &y, &z).unwrap();
    let mean_e = e.iter().sum::<f64>() / e.len() as f64;
    assert_eq!(
        classify_activity(mean_e, ActivityThresholds::default()).unwrap(),
        ActivityIntensity::Moderate
    );
    let steps = detect_steps(&x, &y, &z, fs_imu, StepConfig::default()).unwrap();
    assert!((19..=21).contains(&steps.step_count));

    // 3. Sleep hypnogram architecture metrics
    let mut hyp = Vec::new();
    hyp.extend([SleepStage::Wake; 4]); // 2 min SOL
    hyp.extend([SleepStage::N1; 4]);
    hyp.extend([SleepStage::N2; 20]);
    hyp.extend([SleepStage::Wake; 2]); // 1 min WASO
    hyp.extend([SleepStage::N3; 12]);
    hyp.extend([SleepStage::Rem; 8]);
    let sleep = analyze_hypnogram(&hyp, 30.0).unwrap();
    assert!((sleep.time_in_bed_min - 25.0).abs() < 1e-12);
    assert!((sleep.total_sleep_time_min - 22.0).abs() < 1e-12);
    assert!((sleep.sleep_efficiency_pct - 88.0).abs() < 1e-12);
    assert_eq!(sleep.sleep_onset_latency_min, Some(2.0));
    assert!((sleep.waso_min - 1.0).abs() < 1e-12);

    // 4. ECG ST-segment morphology estimation (+0.20 mV ST elevation)
    let fs_ecg = 250.0;
    let n_ecg = 1250;
    let mut ecg = vec![0.10; n_ecg];
    let r_peaks = vec![250, 500, 750, 1000];
    for &r in &r_peaks {
        for (i, sample) in ecg.iter_mut().enumerate() {
            let dt_ms = (i as f64 - r as f64) * 1000.0 / fs_ecg;
            let r_w = 1.1 * (-0.5 * (dt_ms / 10.0).powi(2)).exp();
            let s_w = -0.3 * (-0.5 * ((dt_ms - 25.0) / 8.0).powi(2)).exp();
            let st = if (45.0..=140.0).contains(&dt_ms) {
                0.20
            } else {
                0.0
            };
            *sample += r_w + s_w + st;
        }
    }
    let st_summary = measure_st_segments(&ecg, &r_peaks, fs_ecg, StConfig::default()).unwrap();
    assert_eq!(st_summary.beats.len(), 4);
    assert!((st_summary.median_st_deviation - 0.20).abs() < 0.03);
}
