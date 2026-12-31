//! End-to-end integration tests for Sprint 10 modules:
//! ECG-Derived Respiration (EDR), T-Wave Alternans (TWA), Frontal Alpha Asymmetry (FAA),
//! HRV Recurrence Quantification Analysis (RQA), 6-DOF Madgwick IMU orientation,
//! and real-time streaming R-peak -> HRV tracking.

use std::f64::consts::TAU;

use biosignal_kit::ecg::{
    compute_twa_mma, detect_r_peaks, extract_edr, EdrConfig, EdrMethod, TwaConfig,
};
use biosignal_kit::eeg::compute_frontal_alpha_asymmetry;
use biosignal_kit::hrv::{compute_rqa, RqaConfig};
use biosignal_kit::imu::{estimate_orientation_6dof, MadgwickFilter};
use biosignal_kit::streaming::{
    StreamingHrvConfig, StreamingHrvTracker, StreamingRPeakConfig, StreamingRPeakDetector,
};
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::{sine_wave, DeterministicRng};

#[test]
fn end_to_end_ecg_to_edr_and_twa_pipeline() {
    let fs: f64 = 250.0;
    let duration_sec: f64 = 40.0;
    let n = (fs * duration_sec).round() as usize;
    let rr_samples = (fs * 60.0 / 72.0).round() as usize;
    let resp_hz = 0.25; // 15 breaths/min

    let mut ecg = vec![0.0; n];
    let sigma_r = 0.012 * fs;
    let sigma_t = 0.045 * fs;
    let t_offset = (0.240 * fs).round() as isize;

    let mut r = rr_samples;
    let mut beat_idx = 0usize;
    while r + ((0.45 * fs) as usize) < n {
        let t_r = r as f64 / fs;
        let r_amp = 1.1 * (1.0 + 0.25 * (TAU * resp_hz * t_r).sin());
        let t_amp = if beat_idx % 2 == 0 { 0.34 } else { 0.26 }; // 0.08 mV alternans

        let lo = r.saturating_sub((0.06 * fs) as usize);
        let hi = (r + (0.40 * fs) as usize).min(n - 1);
        for (i, sample) in ecg.iter_mut().enumerate().take(hi + 1).skip(lo) {
            let dr = i as f64 - r as f64;
            let dt = i as f64 - (r as isize + t_offset) as f64;
            *sample += r_amp * (-0.5 * (dr / sigma_r).powi(2)).exp()
                + t_amp * (-0.5 * (dt / sigma_t).powi(2)).exp();
        }
        r += rr_samples;
        beat_idx += 1;
    }

    let detected_r = detect_r_peaks(&ecg, fs).unwrap();
    assert!(detected_r.len() >= 40);

    // 1. EDR via R-peak amplitude and QRS area
    let edr_amp = extract_edr(&ecg, fs, &detected_r, EdrConfig::default()).unwrap();
    let bpm_amp = edr_amp.respiration_rate_bpm.unwrap();
    assert!((bpm_amp - 15.0).abs() < 1.5, "got {bpm_amp:.2} bpm");

    let edr_area = extract_edr(
        &ecg,
        fs,
        &detected_r,
        EdrConfig {
            method: EdrMethod::QrsArea,
            ..EdrConfig::default()
        },
    )
    .unwrap();
    let bpm_area = edr_area.respiration_rate_bpm.unwrap();
    assert!((bpm_area - 15.0).abs() < 1.5, "got {bpm_area:.2} bpm");

    // 2. TWA via Modified Moving Average
    let twa = compute_twa_mma(&ecg, fs, &detected_r, TwaConfig::default()).unwrap();
    assert!(
        (twa.twa_peak_amplitude - 0.08).abs() < 0.015,
        "expected TWA ~0.08, got {}",
        twa.twa_peak_amplitude
    );
    assert!((twa.peak_latency_ms - 240.0).abs() < 15.0);
}

#[test]
fn end_to_end_eeg_asymmetry_and_hrv_rqa_pipeline() {
    let fs = 256.0;
    // Right frontal channel has stronger 10 Hz alpha -> positive FAA
    let f3 = sine_wave(10.0, 1.0, 0.0, 10.0, fs).unwrap();
    let f4 = sine_wave(10.0, 1.8, 0.3, 10.0, fs).unwrap();
    let faa = compute_frontal_alpha_asymmetry(f3.samples(), f4.samples(), fs).unwrap();
    assert!(faa.log_asymmetry > 1.0);
    assert!(faa.normalized_asymmetry > 0.4);

    // Compare structured respiratory-modulated RR vs noisy RR using RQA
    let rr_rsa: Vec<f64> = (0..100)
        .map(|i| 820.0 + 45.0 * (TAU * i as f64 / 10.0).sin())
        .collect();
    let mut rng = DeterministicRng::new(7);
    let rr_noisy: Vec<f64> = (0..100)
        .map(|_| 820.0 + 45.0 * rng.next_gaussian())
        .collect();

    let rqa_rsa = compute_rqa(&rr_rsa, RqaConfig::default()).unwrap();
    let rqa_noisy = compute_rqa(&rr_noisy, RqaConfig::default()).unwrap();
    assert!(rqa_rsa.determinism > rqa_noisy.determinism + 0.25);
    assert!(rqa_rsa.laminarity >= 0.0 && rqa_rsa.laminarity <= 1.0);
}

#[test]
fn end_to_end_madgwick_imu_and_streaming_hrv_pipeline() {
    // 6-DOF IMU pitched +20 deg with zero gyro -> orientation converges & linear acc ~ 0
    let pitch_true = 20.0_f64.to_radians();
    let ax = -pitch_true.sin();
    let az = pitch_true.cos();
    let n = 400;
    let zeros = vec![0.0; n];
    let ax_v = vec![ax; n];
    let az_v = vec![az; n];

    let quats =
        estimate_orientation_6dof(&zeros, &zeros, &zeros, &ax_v, &zeros, &az_v, 100.0, 0.2)
            .unwrap();
    let final_euler = quats.last().unwrap().to_euler_zyx();
    assert!((final_euler.pitch - pitch_true).abs() < 0.04);

    let mut madgwick = MadgwickFilter::new(0.2).unwrap();
    for _ in 0..n {
        madgwick.update_imu(0.0, 0.0, 0.0, ax, 0.0, az, 0.01).unwrap();
    }
    let lin = madgwick.linear_acceleration(ax, 0.0, az);
    assert!((lin[0] * lin[0] + lin[1] * lin[1] + lin[2] * lin[2]).sqrt() < 0.04);

    // Streaming R-peak detector piped directly into StreamingHrvTracker
    let ecg_synth = generate_ecg(&EcgConfig {
        heart_rate_bpm: 70.0,
        duration_secs: 20.0,
        sample_rate: 250.0,
        ..EcgConfig::default()
    })
    .unwrap();
    let mut r_det = StreamingRPeakDetector::new(250.0, StreamingRPeakConfig::default()).unwrap();
    let mut hrv_tracker = StreamingHrvTracker::new(StreamingHrvConfig {
        window_beats: 15,
        ..StreamingHrvConfig::default()
    })
    .unwrap();

    let mut latest_snap = None;
    for &sample in ecg_synth.signal.samples() {
        if let Some(ev) = r_det.push_sample(sample).unwrap() {
            if let Some(snap) = hrv_tracker
                .push_r_peak_sample(ev.sample_index, 250.0)
                .unwrap()
            {
                latest_snap = Some(snap);
            }
        }
    }

    let snap = latest_snap.expect("expected streaming HRV snapshot");
    assert!(snap.beat_count >= 10);
    assert!(
        (snap.mean_hr_bpm - 70.0).abs() < 3.0,
        "expected ~70 bpm, got {:.2} bpm",
        snap.mean_hr_bpm
    );
}
