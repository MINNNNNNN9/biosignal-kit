//! End-to-end integration tests for Sprint 13 modules:
//! Directed Transfer Function (DTF), NREM Slow Oscillation & SO-Spindle phase coupling,
//! and Motor Imagery BCI pipelines (CSP -> LDA and SPD Covariance -> Riemannian MDM).

use std::f64::consts::TAU;

use biosignal_kit::eeg::{
    compute_so_spindle_coupling, detect_sleep_spindles, detect_slow_oscillations, LdaClassifier,
    RiemannianMdmClassifier, SlowOscillationConfig, SpindleConfig,
};
use biosignal_kit::linalg::Matrix;
use biosignal_kit::multichannel::{compute_dtf, compute_pdc, fit_csp};
use biosignal_kit::synth::DeterministicRng;

#[test]
fn end_to_end_dtf_vs_pdc_distinguishes_direct_and_cascade_connectivity() {
    // 3-channel chain ch0 -> ch1 -> ch2
    let n = 2000;
    let mut rng = DeterministicRng::new(88);
    let mut c0 = vec![0.0; n];
    let mut c1 = vec![0.0; n];
    let mut c2 = vec![0.0; n];
    for t in 2..n {
        c0[t] = 0.5 * c0[t - 1] - 0.25 * c0[t - 2] + rng.next_gaussian();
        c1[t] = 0.4 * c1[t - 1] + 0.75 * c0[t - 1] + 0.35 * rng.next_gaussian();
        c2[t] = 0.4 * c2[t - 1] + 0.75 * c1[t - 1] + 0.35 * rng.next_gaussian();
    }

    let pdc = compute_pdc(&[c0.clone(), c1.clone(), c2.clone()], 128.0, 2, 65).unwrap();
    let dtf = compute_dtf(&[c0, c1, c2], 128.0, 2, 65).unwrap();

    let avg = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    // PDC isolates direct links only: ch0 -> ch2 is near zero
    assert!(avg(pdc.directed_spectrum(0, 2).unwrap()) < 0.08);
    // DTF captures cascade flow ch0 -> ch1 -> ch2
    assert!(avg(dtf.directed_spectrum(0, 2).unwrap()) > 0.25);
    assert!(avg(dtf.directed_spectrum(2, 0).unwrap()) < 0.08);
}

#[test]
fn end_to_end_nrem_slow_oscillation_and_spindle_coupling_pipeline() {
    let fs = 200.0;
    let duration = 25.0;
    let n = (fs * duration) as usize;
    let so_freq = 0.8; // period = 1.25 s, up-state peaks at k * 1.25 s
    let mut eeg = vec![0.0; n];

    for (i, sample) in eeg.iter_mut().enumerate() {
        let t = i as f64 / fs;
        let mut v = 55.0 * (TAU * so_freq * t).cos();
        // Inject 13.5 Hz sleep spindles nested on selected SO up-state peaks
        for &center in &[3.75, 7.50, 11.25, 15.00, 18.75] {
            let env = (-0.5 * ((t - center) / 0.28).powi(2)).exp();
            v += 24.0 * env * (TAU * 13.5 * t).sin();
        }
        *sample = v;
    }

    let so_events = detect_slow_oscillations(&eeg, fs, SlowOscillationConfig::default()).unwrap();
    assert!(so_events.len() >= 12);

    let spindles = detect_sleep_spindles(&eeg, fs, &SpindleConfig::default()).unwrap();
    assert!(spindles.len() >= 4);

    let coupling =
        compute_so_spindle_coupling(&eeg, fs, &spindles, SlowOscillationConfig::default()).unwrap();
    assert!(
        coupling.mean_vector_length > 0.85,
        "expected tight SO-spindle locking, got MVL={}",
        coupling.mean_vector_length
    );
    assert!(
        coupling.preferred_phase_deg.abs() < 35.0,
        "expected up-state coupling near 0 deg, got {} deg",
        coupling.preferred_phase_deg
    );
}

#[test]
fn end_to_end_motor_imagery_bci_csp_lda_and_riemannian_mdm_pipelines() {
    let mut rng = DeterministicRng::new(2026);
    let make_trial = |class1: bool, rng: &mut DeterministicRng| -> Vec<Vec<f64>> {
        let n = 128;
        let mut ch0 = Vec::with_capacity(n);
        let mut ch1 = Vec::with_capacity(n);
        let mut ch2 = Vec::with_capacity(n);
        for _ in 0..n {
            let s_left = rng.next_gaussian() * if class1 { 0.4 } else { 2.2 };
            let s_right = rng.next_gaussian() * if class1 { 2.2 } else { 0.4 };
            let common = rng.next_gaussian() * 0.6;
            ch0.push(0.8 * s_left + 0.2 * s_right + common);
            ch1.push(0.2 * s_left + 0.8 * s_right + common);
            ch2.push(0.4 * s_left - 0.4 * s_right + common);
        }
        vec![ch0, ch1, ch2]
    };

    let mut class0_trials = Vec::new();
    let mut class1_trials = Vec::new();
    for _ in 0..8 {
        class0_trials.push(Matrix::from_rows(&make_trial(false, &mut rng)).unwrap());
        class1_trials.push(Matrix::from_rows(&make_trial(true, &mut rng)).unwrap());
    }

    // 1. CSP + Regularized LDA pipeline
    let csp = fit_csp(&class0_trials, &class1_trials, 1).unwrap();
    let mut lda_feats = Vec::new();
    let mut lda_labels = Vec::new();
    for t in &class0_trials {
        lda_feats.push(csp.log_variance_features(t).unwrap());
        lda_labels.push(false);
    }
    for t in &class1_trials {
        lda_feats.push(csp.log_variance_features(t).unwrap());
        lda_labels.push(true);
    }
    let lda = LdaClassifier::fit(&lda_feats, &lda_labels, 0.1).unwrap();
    assert!(lda.score_accuracy(&lda_feats, &lda_labels).unwrap() >= 0.93);

    // 2. SPD Covariance + Riemannian MDM pipeline
    let mut covs = Vec::new();
    let mut mdm_labels = Vec::new();
    let to_spd = |trial: &Matrix| -> Matrix {
        let mut c = trial.covariance_rows().unwrap();
        for i in 0..c.rows() {
            c.set(i, i, c.get(i, i) + 0.05);
        }
        c
    };
    for t in &class0_trials {
        covs.push(to_spd(t));
        mdm_labels.push(0);
    }
    for t in &class1_trials {
        covs.push(to_spd(t));
        mdm_labels.push(1);
    }
    let mdm = RiemannianMdmClassifier::fit(&covs, &mdm_labels).unwrap();
    assert!(mdm.score_accuracy(&covs, &mdm_labels).unwrap() >= 0.93);
}
