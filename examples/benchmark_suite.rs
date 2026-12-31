//! Reproducible zero-dependency throughput benchmark suite for `biosignal-kit`.
//!
//! Run with:
//! ```bash
//! cargo run --release --example benchmark_suite
//! ```

use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use biosignal_kit::ecg::{detect_r_peaks, rr_intervals_ms};
use biosignal_kit::filter::SosCascade;
use biosignal_kit::hrv::{compute_rqa, compute_time_domain_hrv, RqaConfig};
use biosignal_kit::multichannel::{fast_ica, FastIcaConfig, MultiChannelSignal};
use biosignal_kit::spectral::{fft_real, welch_psd};
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::{sine_wave, DeterministicRng};
use biosignal_kit::window::WindowType;

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) {
    // Warm-up
    f();
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let avg_us = elapsed.as_secs_f64() * 1e6 / iters as f64;
    println!("{name:<42} | {iters:>5} iters | {avg_us:>10.2} us/iter");
}

fn main() {
    println!("biosignal-kit Pure-Rust Benchmark Suite");
    println!("{:-<72}", "");

    // 1. 4096-point Radix-2 Real FFT
    let sig_4096 = sine_wave(10.0, 1.0, 0.0, 16.0, 256.0).unwrap();
    bench("FFT radix-2 (N=4096)", 200, || {
        black_box(fft_real(sig_4096.samples()).unwrap());
    });

    // 2. Welch PSD (10 s @ 256 Hz, seg=256, 50% overlap)
    let sig_welch = sine_wave(10.0, 1.0, 0.0, 10.0, 256.0).unwrap();
    bench("Welch PSD (N=2560, seg=256)", 100, || {
        black_box(welch_psd(sig_welch.samples(), 256.0, 256, 128, WindowType::Hann).unwrap());
    });

    // 3. Zero-phase 4th-order Butterworth Bandpass (10 s @ 250 Hz)
    let ecg = generate_ecg(&EcgConfig {
        heart_rate_bpm: 72.0,
        duration_secs: 60.0,
        sample_rate: 250.0,
        noise_std: 0.02,
        ..EcgConfig::default()
    })
    .unwrap();
    let bp = SosCascade::butterworth_bandpass(250.0, 0.5, 40.0, 2).unwrap();
    bench("Butterworth SOS filtfilt (60s @ 250Hz)", 50, || {
        black_box(bp.filtfilt(ecg.signal.samples()).unwrap());
    });

    // 4. Pan-Tompkins R-peak detection + Time-Domain HRV (60 s @ 250 Hz)
    bench("ECG R-peak + Time HRV (60s @ 250Hz)", 50, || {
        let peaks = detect_r_peaks(ecg.signal.samples(), 250.0).unwrap();
        let rr = rr_intervals_ms(&peaks, 250.0).unwrap();
        black_box(compute_time_domain_hrv(&rr).unwrap());
    });

    // 5. HRV Recurrence Quantification Analysis (120 beats)
    let rr_series: Vec<f64> = (0..120)
        .map(|i| 830.0 + 35.0 * (TAU * i as f64 / 12.0).sin())
        .collect();
    bench("HRV RQA (N=120 beats, m=3)", 100, || {
        black_box(compute_rqa(&rr_series, RqaConfig::default()).unwrap());
    });

    // 6. FastICA (4 channels x 512 samples)
    let mut rng = DeterministicRng::new(7);
    let mut mixed = vec![vec![0.0; 512]; 4];
    for t in 0..512 {
        let s0 = (TAU * 0.05 * t as f64).sin();
        let s1 = if (t / 16) % 2 == 0 { 1.0 } else { -1.0 };
        let s2 = rng.next_gaussian();
        let s3 = (TAU * 0.12 * t as f64).cos();
        mixed[0][t] = 0.8 * s0 + 0.4 * s1 + 0.2 * s2 + 0.1 * s3;
        mixed[1][t] = 0.3 * s0 - 0.7 * s1 + 0.5 * s2 + 0.2 * s3;
        mixed[2][t] = -0.5 * s0 + 0.3 * s1 + 0.6 * s2 - 0.4 * s3;
        mixed[3][t] = 0.2 * s0 + 0.5 * s1 - 0.3 * s2 + 0.8 * s3;
    }
    let mc = MultiChannelSignal::from_rows(
        vec!["C1".into(), "C2".into(), "C3".into(), "C4".into()],
        mixed,
        128.0,
    )
    .unwrap();
    bench("FastICA (4 ch x 512 samples)", 20, || {
        black_box(fast_ica(&mc, FastIcaConfig::default()).unwrap());
    });
}
