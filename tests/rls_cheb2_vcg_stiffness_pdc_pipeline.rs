//! End-to-end integration tests for Sprint 11 modules:
//! RLS adaptive filtering, Chebyshev Type II SOS cascades, Dower VCG & QRS electrical axis,
//! PPG DVP arterial stiffness (SI/RI/AIx/IPA), and MVAR Partial Directed Coherence (PDC).

use std::f64::consts::TAU;

use biosignal_kit::ecg::{
    dower_transform, estimate_qrs_axis_from_i_ii, spatial_vector_angle_deg, QrsAxisClass,
};
use biosignal_kit::filter::{cancel_artifact_rls, Chebyshev2Cascade};
use biosignal_kit::multichannel::compute_pdc;
use biosignal_kit::ppg::{analyze_arterial_stiffness, analyze_ppg};
use biosignal_kit::stats::rms;
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::ppg::{generate_ppg, PpgConfig};
use biosignal_kit::synth::{sine_wave, DeterministicRng};

#[test]
fn end_to_end_rls_and_chebyshev2_denoising_pipeline() {
    let fs = 250.0;
    let ecg = generate_ecg(&EcgConfig {
        heart_rate_bpm: 72.0,
        duration_secs: 6.0,
        sample_rate: fs,
        ..EcgConfig::default()
    })
    .unwrap();
    let n = ecg.signal.len();

    // Inject 60 Hz powerline artifact (with phase shift) + 0.2 Hz baseline drift
    let ref_60 = sine_wave(60.0, 1.0, 0.0, 6.0, fs).unwrap();
    let mut contaminated = Vec::with_capacity(n);
    for (i, &clean) in ecg.signal.samples().iter().enumerate() {
        let t = i as f64 / fs;
        contaminated.push(clean + 0.8 * (TAU * 60.0 * t + 0.5).sin() + 0.4 * (TAU * 0.2 * t).sin());
    }

    // 1. RLS cancels 60 Hz correlated interference
    let rls = cancel_artifact_rls(&contaminated, ref_60.samples(), 4, 0.99, 0.1).unwrap();
    // 2. Chebyshev Type II high-pass suppresses 0.2 Hz baseline drift with flat passband
    let hp = Chebyshev2Cascade::highpass(fs, 0.4, 4, 35.0).unwrap();
    let cleaned = hp.filtfilt(&rls.cleaned).unwrap();

    // Compare interior residual against clean ECG
    let err: Vec<f64> = cleaned[300..1200]
        .iter()
        .zip(ecg.signal.samples()[300..1200].iter())
        .map(|(&c, &truth)| c - truth)
        .collect();
    let before_err: Vec<f64> = contaminated[300..1200]
        .iter()
        .zip(ecg.signal.samples()[300..1200].iter())
        .map(|(&c, &truth)| c - truth)
        .collect();

    assert!(rms(&err).unwrap() < rms(&before_err).unwrap() * 0.25);
}

#[test]
fn end_to_end_vcg_qrs_axis_and_ppg_stiffness_pipeline() {
    // 1. Dower VCG & QRS axis on synthetic 8-lead QRS projection (+60 deg frontal axis)
    let lead_ii = generate_ecg(&EcgConfig {
        heart_rate_bpm: 60.0,
        duration_secs: 4.0,
        sample_rate: 250.0,
        ..EcgConfig::default()
    })
    .unwrap();
    let lead_i: Vec<f64> = lead_ii.signal.samples().iter().map(|&v| 0.5 * v).collect();
    let zeros = vec![0.0; lead_i.len()];

    let vcg = dower_transform([
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        &lead_i,
        lead_ii.signal.samples(),
    ])
    .unwrap();
    assert_eq!(vcg.magnitude.len(), lead_i.len());

    // Measure axis across first QRS window around first R-peak
    let r0 = lead_ii.r_peaks[0];
    let axis = estimate_qrs_axis_from_i_ii(&lead_i[r0 - 10..=r0 + 10], &lead_ii.signal.samples()[r0 - 10..=r0 + 10]).unwrap();
    assert!((axis.axis_deg - 60.0).abs() < 1e-6);
    assert_eq!(axis.classification, QrsAxisClass::Normal);

    let angle = spatial_vector_angle_deg([vcg.x[r0], vcg.y[r0], vcg.z[r0]], [0.0, 1.0, 0.0]).unwrap();
    assert!(angle < 20.0);

    // 2. PPG arterial stiffness pipeline
    let ppg = generate_ppg(&PpgConfig {
        pulse_rate_bpm: 66.0,
        duration_secs: 10.0,
        sample_rate: 100.0,
        dicrotic_ratio: 0.45,
        noise_std: 0.0,
        seed: 21,
    })
    .unwrap();
    let feat = analyze_ppg(ppg.signal.samples(), 100.0).unwrap();
    let stiff = analyze_arterial_stiffness(
        ppg.signal.samples(),
        100.0,
        &feat.pulse_onsets,
        &feat.systolic_peaks,
        1.72,
    )
    .unwrap();
    assert!(stiff.beats.len() >= 6);
    assert!(stiff.mean_stiffness_index_m_s > 3.0);
    assert!(stiff.mean_reflection_index_pct > 25.0);
}

#[test]
fn end_to_end_mvar_pdc_detects_three_channel_causal_chain() {
    // 3-channel chain: ch0 -> ch1 -> ch2 (no direct ch0 -> ch2, no reverse links)
    let n = 2000;
    let mut rng = DeterministicRng::new(77);
    let mut c0 = vec![0.0; n];
    let mut c1 = vec![0.0; n];
    let mut c2 = vec![0.0; n];
    for t in 2..n {
        c0[t] = 0.5 * c0[t - 1] - 0.25 * c0[t - 2] + rng.next_gaussian();
        c1[t] = 0.4 * c1[t - 1] + 0.7 * c0[t - 1] + 0.4 * rng.next_gaussian();
        c2[t] = 0.4 * c2[t - 1] + 0.7 * c1[t - 1] + 0.4 * rng.next_gaussian();
    }

    let pdc = compute_pdc(&[c0, c1, c2], 128.0, 2, 65).unwrap();
    let mean_spec = |src: usize, dst: usize| -> f64 {
        let s = pdc.directed_spectrum(src, dst).unwrap();
        s.iter().sum::<f64>() / s.len() as f64
    };

    assert!(mean_spec(0, 1) > 0.35);
    assert!(mean_spec(1, 2) > 0.35);
    // Direct ch0 -> ch2 and reverse ch2 -> ch0 should be near zero
    assert!(mean_spec(0, 2) < 0.08);
    assert!(mean_spec(2, 0) < 0.08);
}
