//! End-to-end integration tests for Sprint 12 modules:
//! EEG Artifact Subspace Reconstruction (ASR), Riemannian BCI covariance/tangent-space features,
//! Baroreflex Sensitivity (BRS) sequence method, Bispectrum/Bicoherence QPC detection,
//! and sEMG MVC normalization & agonist-antagonist Co-Contraction Index (CCI).

use std::f64::consts::TAU;

use biosignal_kit::eeg::{
    log_euclidean_distance, log_euclidean_mean, tangent_space_project, AsrConfig, AsrModel,
};
use biosignal_kit::emg::{
    calibrate_mvc, compute_co_contraction_index, emg_rms_envelope, normalize_percent_mvc,
};
use biosignal_kit::linalg::Matrix;
use biosignal_kit::resp::{compute_baroreflex_sequence, BrsConfig};
use biosignal_kit::spectral::compute_bispectrum;
use biosignal_kit::stats::rms;
use biosignal_kit::synth::{sine_wave, DeterministicRng};
use biosignal_kit::window::WindowType;

#[test]
fn end_to_end_eeg_asr_and_riemannian_bci_pipeline() {
    let fs = 128.0;
    let n = 512;
    let mut clean = vec![vec![0.0; n]; 4];
    for t in 0..n {
        let sec = t as f64 / fs;
        let alpha = (TAU * 10.0 * sec).sin();
        let beta = 0.6 * (TAU * 20.0 * sec + 0.4).cos();
        clean[0][t] = 1.0 * alpha + 0.3 * beta;
        clean[1][t] = 0.7 * alpha - 0.6 * beta;
        clean[2][t] = -0.5 * alpha + 0.9 * beta;
        clean[3][t] = 0.4 * alpha + 0.7 * beta;
    }

    let asr = AsrModel::fit(
        &clean,
        AsrConfig {
            cutoff_sd: 4.0,
            window_len: 64,
            step_len: 32,
        },
    )
    .unwrap();

    let mut corrupted = clean.clone();
    for (t, sample) in corrupted[1].iter_mut().enumerate().take(240).skip(180) {
        *sample += 20.0 * (TAU * 3.0 * t as f64 / fs).sin();
    }
    let cleaned = asr.clean(&corrupted).unwrap();
    assert!(rms(&cleaned[1][180..240]).unwrap() < rms(&corrupted[1][180..240]).unwrap() * 0.25);

    // Build regularized SPD covariances for clean vs cleaned vs corrupted epochs
    let reg_cov = |data: &[Vec<f64>]| -> Matrix {
        let m = Matrix::from_rows(data).unwrap();
        let mut c = m.covariance_rows().unwrap();
        for i in 0..c.rows() {
            c.set(i, i, c.get(i, i) + 0.05);
        }
        c
    };

    let cov_clean = reg_cov(&clean);
    let cov_cleaned = reg_cov(&cleaned);
    let cov_corrupted = reg_cov(&corrupted);

    let d_cleaned = log_euclidean_distance(&cov_clean, &cov_cleaned).unwrap();
    let d_corrupted = log_euclidean_distance(&cov_clean, &cov_corrupted).unwrap();
    assert!(d_cleaned < d_corrupted * 0.5);

    let mean_cov = log_euclidean_mean(&[cov_clean.clone(), cov_cleaned.clone()]).unwrap();
    let ts_vec = tangent_space_project(&cov_cleaned, &mean_cov).unwrap();
    assert_eq!(ts_vec.len(), 10); // 4 * 5 / 2 = 10 tangent features
}

#[test]
fn end_to_end_brs_bispectrum_and_emg_cci_pipeline() {
    // 1. Spontaneous Baroreflex Sensitivity (10 ms/mmHg gain)
    let sbp = [
        118.0, 120.0, 123.0, 126.0, 125.0, 123.0, 120.0, 117.0, 118.0,
    ];
    let rr: Vec<f64> = sbp.iter().map(|&p| 820.0 + 10.0 * (p - 118.0)).collect();
    let brs = compute_baroreflex_sequence(&sbp, &rr, BrsConfig::default()).unwrap();
    assert_eq!(brs.up_count, 1);
    assert_eq!(brs.down_count, 1);
    assert!((brs.mean_brs_ms_per_mmhg.unwrap() - 10.0).abs() < 1e-6);

    // 2. Bispectrum / Bicoherence detecting QPC at (12 Hz, 8 Hz -> 20 Hz)
    let fs = 128.0;
    let seg_len = 64;
    let mut rng = DeterministicRng::new(99);
    let mut qpc = Vec::with_capacity(seg_len * 32);
    for _ in 0..32 {
        let p1 = TAU * rng.next_f64_open();
        let p2 = TAU * rng.next_f64_open();
        for i in 0..seg_len {
            let t = i as f64 / fs;
            qpc.push(
                (TAU * 8.0 * t + p1).cos()
                    + (TAU * 12.0 * t + p2).cos()
                    + (TAU * 20.0 * t + p1 + p2).cos(),
            );
        }
    }
    let bisp = compute_bispectrum(&qpc, fs, seg_len, 0, WindowType::Hann).unwrap();
    let (f1, f2, b2) = bisp.peak_bicoherence().unwrap();
    assert!((f1 - 12.0).abs() < 1e-6);
    assert!((f2 - 8.0).abs() < 1e-6);
    assert!(b2 > 0.85);

    // 3. sEMG MVC calibration -> %MVC normalization -> Co-Contraction Index
    let emg_fs = 1000.0;
    let mvc_trial = sine_wave(90.0, 2.0, 0.0, 1.5, emg_fs).unwrap();
    let cal = calibrate_mvc(mvc_trial.samples(), emg_fs, 250.0).unwrap();

    let agonist = sine_wave(90.0, 1.0, 0.0, 1.0, emg_fs).unwrap(); // 50% MVC
    let antagonist = sine_wave(90.0, 0.5, 0.0, 1.0, emg_fs).unwrap(); // 25% MVC
    let env_ag = normalize_percent_mvc(&emg_rms_envelope(agonist.samples(), 100).unwrap(), cal.mvc_rms).unwrap();
    let env_an = normalize_percent_mvc(&emg_rms_envelope(antagonist.samples(), 100).unwrap(), cal.mvc_rms).unwrap();

    let cci = compute_co_contraction_index(&env_ag[200..800], &env_an[200..800]).unwrap();
    // (25/50) * (25 + 50) = 37.5; overlap = 2*25 / 75 * 100 = 66.67%
    assert!((cci.mean_cci - 37.5).abs() < 3.0, "got {}", cci.mean_cci);
    assert!((cci.overlap_ratio_pct - 66.67).abs() < 3.0, "got {}", cci.overlap_ratio_pct);
}
