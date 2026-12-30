//! End-to-end Sprint 5 integration tests: wavelet denoising, STFT spectrogram,
//! adaptive powerline cancellation, EDF/CSV I/O, streaming stats, QTc, and PPG hemodynamics.

use std::f64::consts::TAU;

use biosignal_kit::ecg::{compute_qtc_all, detect_r_peaks, rr_intervals_ms};
use biosignal_kit::filter::cancel_powerline_nlms;
use biosignal_kit::io::{parse_csv, parse_edf, write_edf, write_signals_csv, EdfWriteMeta};
use biosignal_kit::ppg::{compute_ptt_ms, estimate_spo2_ratio, pulse_wave_velocity_m_s};
use biosignal_kit::spectral::{stft_spectrogram, StftConfig};
use biosignal_kit::streaming::{RingBuffer, RunningStats, SlidingWindowStats};
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};
use biosignal_kit::synth::gaussian_noise;
use biosignal_kit::wavelet::{visushrink_denoise, ThresholdMode, Wavelet};
use biosignal_kit::window::WindowType;
use biosignal_kit::Signal;

#[test]
fn adaptive_notch_plus_wavelet_denoise_recovers_ecg_rpeaks_and_qtc() {
    let fs = 250.0;
    let ecg = generate_ecg(&EcgConfig {
        heart_rate_bpm: 75.0,
        duration_secs: 10.0,
        sample_rate: fs,
        noise_std: 0.0,
        seed: 55,
        ..Default::default()
    })
    .unwrap();

    let noise = gaussian_noise(0.05, 10.0, fs, 77).unwrap();
    let contaminated: Vec<f64> = ecg
        .signal
        .samples()
        .iter()
        .zip(noise.samples().iter())
        .enumerate()
        .map(|(i, (&s, &n))| {
            let t = i as f64 / fs;
            let hum = 0.4 * (TAU * 60.0 * t + 0.3).sin();
            s + hum + n
        })
        .collect();

    // 1) Remove 60 Hz powerline hum via adaptive quadrature NLMS
    let notch_cleaned = cancel_powerline_nlms(&contaminated, fs, 60.0, 0.05).unwrap();
    // 2) Denoise residual broadband Gaussian noise via db4 VisuShrink
    let denoised = visushrink_denoise(&notch_cleaned, Wavelet::Db4, 3, ThresholdMode::Soft).unwrap();
    // 3) Detect R-peaks on steady-state portion (skip first 1 s of NLMS convergence)
    let peaks = detect_r_peaks(&denoised[250..], fs).unwrap();
    let rrs = rr_intervals_ms(&peaks, fs).unwrap();
    let mean_rr = rrs.iter().sum::<f64>() / rrs.len() as f64;
    let est_bpm = 60_000.0 / mean_rr;
    assert!(
        (est_bpm - 75.0).abs() < 2.0,
        "expected ~75 BPM after NLMS+wavelet pipeline, got {est_bpm:.2}"
    );

    // 4) Compute clinical QTc metrics for a 380 ms QT interval at detected RR
    let qtc = compute_qtc_all(380.0, mean_rr).unwrap();
    assert!(qtc.bazett_ms > 400.0 && qtc.bazett_ms < 450.0);
    assert!(qtc.fridericia_ms > 395.0 && qtc.fridericia_ms < 435.0);
}

#[test]
fn edf_csv_stft_streaming_and_hemodynamics_end_to_end() {
    let fs = 128.0;
    let duration = 4.0;
    let n = (fs * duration) as usize;

    // Synthesize a 4-second EEG channel: first 2s alpha (10 Hz), last 2s spindle (14 Hz)
    let eeg_samples: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            let f = if t < 2.0 { 10.0 } else { 14.0 };
            50.0 * (TAU * f * t).sin()
        })
        .collect();
    let eeg_sig = Signal::new(eeg_samples, fs)
        .unwrap()
        .with_label("EEG_C3")
        .with_unit("uV");

    // 1) Roundtrip through EDF binary format
    let edf_bytes = write_edf(&EdfWriteMeta::default(), &[&eeg_sig], 1.0).unwrap();
    let edf_loaded = parse_edf(&edf_bytes).unwrap();
    assert_eq!(edf_loaded.signals.len(), 1);
    assert_eq!(edf_loaded.signals[0].label(), Some("EEG_C3"));

    // 2) Roundtrip through CSV text format
    let csv_text = write_signals_csv(&[&edf_loaded.signals[0]], true).unwrap();
    let csv_table = parse_csv(&csv_text, true).unwrap();
    let recovered = csv_table.to_signal(1, fs).unwrap();

    // 3) Track time-varying frequency with STFT spectrogram
    let spec = stft_spectrogram(
        recovered.samples(),
        fs,
        &StftConfig {
            window_len: 128,
            hop_len: 64,
            window: WindowType::Hann,
        },
    )
    .unwrap();
    assert!((spec.peak_freq_at(0).unwrap() - 10.0).abs() <= 1.0);
    assert!((spec.peak_freq_at(spec.power.len() - 1).unwrap() - 14.0).abs() <= 1.0);

    // 4) Stream samples into RingBuffer + RunningStats + SlidingWindowStats
    let mut ring = RingBuffer::new(32).unwrap();
    let mut running = RunningStats::new();
    let mut sliding = SlidingWindowStats::new(32).unwrap();
    for &x in recovered.samples() {
        ring.push(x);
        running.push(x).unwrap();
        sliding.push(x).unwrap();
    }
    assert!(ring.is_full());
    assert_eq!(running.count(), n as u64);
    assert!(running.mean().unwrap().abs() < 0.5);
    assert!(sliding.rms().unwrap() > 25.0);

    // 5) Synchronized ECG-to-PPG PTT/PWV + dual-wavelength SpO2
    let ptt = compute_ptt_ms(&[100, 350, 600], &[145, 395, 645], 250.0, 50.0, 400.0).unwrap();
    let mean_ptt = ptt.mean_ptt_ms.unwrap();
    assert!((mean_ptt - 180.0).abs() < 1e-9);
    let pwv = pulse_wave_velocity_m_s(0.9, mean_ptt).unwrap();
    assert!((pwv - 5.0).abs() < 1e-9);

    let red: Vec<f64> = (0..500)
        .map(|i| 1000.0 + 12.0 * (TAU * 1.2 * i as f64 / 100.0).sin())
        .collect();
    let ir: Vec<f64> = (0..500)
        .map(|i| 1000.0 + 24.0 * (TAU * 1.2 * i as f64 / 100.0).sin())
        .collect();
    let spo2 = estimate_spo2_ratio(&red, &ir).unwrap();
    assert!((spo2.spo2_percent - 97.5).abs() < 1e-9);
}
