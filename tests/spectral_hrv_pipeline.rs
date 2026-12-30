//! Integration test verifying Welch PSD + bandpower on multi-tone physiological signals
//! and Lomb-Scargle frequency-domain HRV on combined LF + HF autonomic modulation.

use std::f64::consts::TAU;

use biosignal_kit::hrv::compute_frequency_domain_hrv;
use biosignal_kit::spectral::{bandpower, welch_psd};
use biosignal_kit::window::WindowType;

#[test]
fn welch_psd_and_bandpower_separate_eeg_alpha_and_beta_bands() {
    let fs = 256.0;
    let n = 256 * 16; // 16 seconds
    // Strong 10 Hz alpha wave (amp 2.0 -> power 2.0) + weaker 22 Hz beta wave (amp 1.0 -> power 0.5)
    let samples: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            2.0 * (TAU * 10.0 * t).sin() + 1.0 * (TAU * 22.0 * t).sin()
        })
        .collect();

    let psd = welch_psd(&samples, fs, 512, 256, WindowType::Hann).unwrap();
    let alpha = bandpower(&psd.freqs_hz, &psd.psd, 8.0, 13.0).unwrap();
    let beta = bandpower(&psd.freqs_hz, &psd.psd, 13.0, 30.0).unwrap();
    let theta = bandpower(&psd.freqs_hz, &psd.psd, 4.0, 8.0).unwrap();

    assert!((alpha - 2.0).abs() < 0.15, "expected alpha ~2.0, got {alpha}");
    assert!((beta - 0.5).abs() < 0.10, "expected beta ~0.5, got {beta}");
    assert!(theta < 0.05, "expected minimal theta leakage, got {theta}");
}

#[test]
fn frequency_domain_hrv_resolves_dual_lf_hf_autonomic_peaks() {
    let mut rr = Vec::new();
    let mut t = 0.0;
    while t < 240.0 {
        let interval = 860.0 + 30.0 * (TAU * 0.10 * t).sin() + 30.0 * (TAU * 0.26 * t).sin();
        rr.push(interval);
        t += interval / 1000.0;
    }

    let hrv = compute_frequency_domain_hrv(&rr).unwrap();
    assert!((hrv.lf_peak_hz.unwrap() - 0.10).abs() < 0.01);
    assert!((hrv.hf_peak_hz.unwrap() - 0.26).abs() < 0.01);
    let ratio = hrv.lf_hf_ratio.unwrap();
    assert!(
        (0.7..=1.4).contains(&ratio),
        "equal-amplitude LF & HF modulation should produce LF/HF near 1.0, got {ratio}"
    );
}
