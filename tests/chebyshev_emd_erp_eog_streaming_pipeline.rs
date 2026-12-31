//! End-to-end integration pipelines covering Chebyshev Type I filtering, EMD,
//! Burg AR PSD, EOG artifact regression, ERP extraction, single-channel sleep
//! staging, streaming R-peak detection, Heart Rate Turbulence, and APG morphology.

use std::f64::consts::PI;

use biosignal_kit::ecg::{compute_heart_rate_turbulence, HrtConfig};
use biosignal_kit::eeg::{compute_erp, extract_erp_component, ErpConfig, ErpPolarity};
use biosignal_kit::eog::{detect_blinks, detect_saccades, regress_out_eog, EogConfig};
use biosignal_kit::filter::ChebyshevCascade;
use biosignal_kit::ppg::analyze_ppg_apg;
use biosignal_kit::sleep::{
    analyze_hypnogram, stage_eeg_recording, SleepStage, SleepStagingConfig,
};
use biosignal_kit::spectral::{ar_psd, burg_ar, empirical_mode_decomposition, EmdConfig};
use biosignal_kit::streaming::{StreamingRPeakConfig, StreamingRPeakDetector};
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::ppg::{generate_ppg, PpgConfig};

#[test]
fn chebyshev_emd_and_burg_ar_spectral_pipeline() {
    let fs = 200.0;
    let n = 400;
    let raw: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            // 1.5 Hz slow oscillation + 12 Hz alpha + 60 Hz high-frequency interference
            1.2 * (2.0 * PI * 1.5 * t).sin()
                + 1.0 * (2.0 * PI * 12.0 * t).sin()
                + 0.9 * (2.0 * PI * 60.0 * t).sin()
        })
        .collect();

    // 1. Chebyshev Type I low-pass suppresses 60 Hz interference while keeping 1.5 & 12 Hz.
    let lp = ChebyshevCascade::lowpass(fs, 25.0, 4, 0.5).unwrap();
    let cleaned = lp.filtfilt(&raw).unwrap();

    // 2. EMD separates higher-frequency mode from slower trend/oscillation with exact reconstruction.
    let emd = empirical_mode_decomposition(&cleaned, &EmdConfig::default()).unwrap();
    assert!(!emd.imfs.is_empty());
    let reconstructed = emd.reconstruct();
    let max_err = cleaned
        .iter()
        .zip(reconstructed.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-9, "EMD reconstruction error too large: {max_err}");

    // 3. Burg AR(12) PSD cleanly locates the 12 Hz spectral peak.
    let model = burg_ar(&cleaned, 12).unwrap();
    let est = ar_psd(&model, fs, 401).unwrap();
    let mut best_f = 0.0;
    let mut best_p = -1.0;
    for (&f, &p) in est.freqs_hz.iter().zip(est.psd.iter()) {
        if (8.0..=16.0).contains(&f) && p > best_p {
            best_p = p;
            best_f = f;
        }
    }
    assert!(
        (best_f - 12.0).abs() < 0.75,
        "expected Burg AR peak near 12 Hz, got {best_f} Hz"
    );
}

#[test]
fn eog_regression_erp_extraction_and_sleep_staging_pipeline() {
    let fs = 200.0;
    let n = 200 * 16;
    let mut veog = vec![0.0; n];
    let mut heog = vec![0.0; n];
    let mut clean_eeg = vec![0.0; n];

    // Add 8 stimulus-locked P300 responses (+15 uV at +0.30 s) and 3 blinks + 1 saccade.
    let triggers: Vec<usize> = (0..8).map(|k| 300 + k * 340).collect();
    for &trig in &triggers {
        for rel in -40isize..=160isize {
            let idx = (trig as isize + rel) as usize;
            let t = rel as f64 / fs;
            clean_eeg[idx] += 15.0 * (-0.5 * ((t - 0.30) / 0.04).powi(2)).exp();
        }
    }
    for &t0 in &[2.5_f64, 7.5, 12.5] {
        for (i, v) in veog.iter_mut().enumerate() {
            let t = i as f64 / fs;
            *v += 140.0 * (-0.5 * ((t - t0) / 0.06).powi(2)).exp();
        }
    }
    for (i, h) in heog.iter_mut().enumerate() {
        let t = i as f64 / fs;
        *h += 100.0 / (1.0 + (-(t - 10.0) / 0.015).exp());
    }

    let contaminated: Vec<f64> = (0..n)
        .map(|i| clean_eeg[i] + 0.4 * veog[i] - 0.25 * heog[i])
        .collect();

    let eog_cfg = EogConfig::default();
    assert_eq!(detect_blinks(&veog, fs, &eog_cfg).unwrap().len(), 3);
    assert_eq!(detect_saccades(&heog, fs, &eog_cfg).unwrap().len(), 1);

    let reg = regress_out_eog(&contaminated, &[&veog, &heog]).unwrap();
    let erp = compute_erp(&reg.cleaned_eeg, fs, &triggers, &ErpConfig::default()).unwrap();
    let p300 = extract_erp_component(&erp, 0.20, 0.45, ErpPolarity::Positive).unwrap();
    assert!((p300.peak_latency_sec - 0.30).abs() <= 0.02);
    assert!(p300.peak_amplitude > 12.0);

    // Stage a 3-epoch (90 s) EEG recording: Wake -> N2 -> N3, then compute hypnogram metrics.
    let s_fs = 100.0;
    let epoch_n = 3000;
    let mut sleep_eeg = Vec::with_capacity(epoch_n * 3);
    for i in 0..epoch_n {
        let t = i as f64 / s_fs;
        sleep_eeg.push(24.0 * (2.0 * PI * 10.0 * t).sin() + 10.0 * (2.0 * PI * 20.0 * t).sin());
    }
    for i in 0..epoch_n {
        let t = i as f64 / s_fs;
        let spindle =
            22.0 * (2.0 * PI * 13.5 * t).sin() * (-0.5 * ((t - 15.0) / 0.35).powi(2)).exp();
        sleep_eeg.push(10.0 * (2.0 * PI * 5.5 * t).sin() + spindle);
    }
    for i in 0..epoch_n {
        let t = i as f64 / s_fs;
        sleep_eeg.push(55.0 * (2.0 * PI * 1.5 * t).sin());
    }

    let staged = stage_eeg_recording(&sleep_eeg, s_fs, &SleepStagingConfig::default()).unwrap();
    let stages: Vec<SleepStage> = staged.iter().map(|e| e.stage).collect();
    assert_eq!(stages, vec![SleepStage::Wake, SleepStage::N2, SleepStage::N3]);
    let hyp = analyze_hypnogram(&stages, 30.0).unwrap();
    assert!((hyp.total_sleep_time_min - 1.0).abs() < 1e-12);
    assert_eq!(hyp.sleep_onset_latency_min, Some(0.5));
}

#[test]
fn streaming_rpeak_hrt_and_ppg_apg_cardiovascular_pipeline() {
    // 1. Streaming R-peak detection on synthetic 72 BPM ECG.
    let ecg = generate_ecg(&EcgConfig {
        heart_rate_bpm: 72.0,
        duration_secs: 14.0,
        sample_rate: 250.0,
        noise_std: 0.015,
        baseline_wander_amp: 0.04,
        seed: 77,
        ..EcgConfig::default()
    })
    .unwrap();
    let mut det =
        StreamingRPeakDetector::new(ecg.signal.sample_rate(), StreamingRPeakConfig::default())
            .unwrap();
    let events = det.process_chunk(ecg.signal.samples()).unwrap();
    let mut rr_ms: Vec<f64> = events.iter().filter_map(|e| e.rr_ms).collect();
    assert!(rr_ms.len() >= 12);

    // 2. Inject a synthetic PVC + healthy turbulence response into the RR series and measure HRT.
    let baseline = rr_ms.iter().sum::<f64>() / rr_ms.len() as f64;
    rr_ms.push(baseline * 0.72);
    rr_ms.push(baseline * 1.28);
    for k in 0..16 {
        rr_ms.push(baseline * 0.92 + (k as f64) * 10.0);
    }
    let hrt = compute_heart_rate_turbulence(&rr_ms, &HrtConfig::default()).unwrap();
    assert_eq!(hrt.events.len(), 1);
    assert_eq!(hrt.hrt_category, Some(0));

    // 3. APG morphology on synthetic PPG.
    let ppg = generate_ppg(&PpgConfig {
        pulse_rate_bpm: 72.0,
        duration_secs: 10.0,
        sample_rate: 125.0,
        dicrotic_ratio: 0.40,
        noise_std: 0.005,
        seed: 77,
    })
    .unwrap();
    let apg = analyze_ppg_apg(ppg.signal.samples(), ppg.signal.sample_rate()).unwrap();
    assert!(apg.beats.len() >= 8);
    assert!(apg.mean_b_over_a.unwrap() < 0.0);
}
