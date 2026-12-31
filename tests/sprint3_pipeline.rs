//! Integration tests for Sprint 3 modules: ectopic RR cleaning -> full HRV suite
//! (time + frequency + Poincaré + geometric + DFA + SampEn) and PPG Hampel + SavGol + peak analysis.

use std::f64::consts::TAU;

use biosignal_kit::ecg::{clean_rr_intervals, RrCleanConfig};
use biosignal_kit::filter::{hampel_filter, savgol_smooth, SavGolWindow};
use biosignal_kit::hrv::{
    compute_dfa_hrv, compute_frequency_domain_hrv, compute_geometric_hrv, compute_poincare_hrv,
    compute_time_domain_hrv, sample_entropy, STANDARD_BIN_WIDTH_MS,
};
use biosignal_kit::ppg::analyze_ppg;
use biosignal_kit::stats::std_dev;
use biosignal_kit::synth::ppg::{generate_ppg, PpgConfig};

#[test]
fn ectopic_cleaning_restores_accurate_time_and_nonlinear_hrv() {
    let mut rr = Vec::new();
    let mut t = 0.0;
    while t < 160.0 {
        let val = 850.0 + 35.0 * (TAU * 0.25 * t).sin();
        rr.push(val);
        t += val / 1000.0;
    }

    // Inject two ectopic/artifact intervals
    rr[25] = 450.0;
    rr[70] = 1750.0;

    let cleaned = clean_rr_intervals(&rr, &RrCleanConfig::default()).unwrap();
    assert_eq!(cleaned.artifact_indices.len(), 2);

    let td = compute_time_domain_hrv(&cleaned.nn_ms).unwrap();
    let fd = compute_frequency_domain_hrv(&cleaned.nn_ms).unwrap();
    let pc = compute_poincare_hrv(&cleaned.nn_ms).unwrap();
    let geo = compute_geometric_hrv(&cleaned.nn_ms, STANDARD_BIN_WIDTH_MS).unwrap();
    let dfa = compute_dfa_hrv(&cleaned.nn_ms).unwrap();
    let r_tol = 0.2 * std_dev(&cleaned.nn_ms).unwrap();
    let se = sample_entropy(&cleaned.nn_ms, 2, r_tol).unwrap().unwrap();

    assert!((td.mean_nn_ms - 850.0).abs() < 10.0);
    assert!(fd.hf_nu > 70.0);
    assert!(pc.sd1_ms > 0.0 && pc.sd2_ms > 0.0);
    assert!(geo.triangular_index > 1.0);
    assert!(dfa.alpha1.is_finite());
    assert!(se.is_finite());
}

#[test]
fn hampel_and_savgol_recover_clean_ppg_pulse_rate_under_motion_spikes() {
    let ppg = generate_ppg(&PpgConfig {
        pulse_rate_bpm: 66.0,
        duration_secs: 12.0,
        sample_rate: 100.0,
        dicrotic_ratio: 0.35,
        noise_std: 0.02,
        seed: 314,
    })
    .unwrap();

    let mut corrupted = ppg.signal.samples().to_vec();
    corrupted[150] = 15.0;
    corrupted[520] = -12.0;

    let despiked = hampel_filter(&corrupted, 3, 3.0).unwrap();
    assert!(despiked.outlier_indices.contains(&150));
    assert!(despiked.outlier_indices.contains(&520));

    let smoothed = savgol_smooth(&despiked.cleaned, SavGolWindow::Points7).unwrap();
    let feat = analyze_ppg(&smoothed, 100.0).unwrap();
    assert!((feat.mean_pulse_rate_bpm.unwrap() - 66.0).abs() < 1.0);
}
