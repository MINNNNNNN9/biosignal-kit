use std::f64::consts::TAU;

use biosignal_kit::ecg::{screen_rr_rhythm, ArrhythmiaConfig, RhythmClass};
use biosignal_kit::eeg::{fit_eeg_microstates, MicrostateConfig};
use biosignal_kit::emg::{detect_emg_onsets, EmgOnsetConfig};
use biosignal_kit::filter::Kalman1D;
use biosignal_kit::hrv::multiscale_sample_entropy;
use biosignal_kit::io::edf_plus::{parse_edf_plus_tals, write_edf_plus_tals, EdfAnnotation};
use biosignal_kit::multichannel::MultiChannelSignal;
use biosignal_kit::spectral::{
    istft, log_spaced_freqs, morlet_cwt, stft_complex, wavelet_denoise, StftConfig, WaveletFamily,
};
use biosignal_kit::synth::DeterministicRng;
use biosignal_kit::window::WindowType;

#[test]
fn timefreq_stft_wavelet_denoising_and_morlet_cwt_pipeline() {
    let fs = 256.0;
    let n = 512;
    let clean: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            if t < 1.0 {
                (TAU * 8.0 * t).sin()
            } else {
                (TAU * 28.0 * t).sin()
            }
        })
        .collect();

    let mut rng = DeterministicRng::new(101);
    let noisy: Vec<f64> = clean
        .iter()
        .map(|&x| x + 0.25 * rng.next_gaussian())
        .collect();

    // 1. Wavelet denoising with Daubechies db4
    let denoised = wavelet_denoise(&noisy, WaveletFamily::Db4, 3, 1.0).unwrap();

    // 2. Complex STFT -> ISTFT round-trip on denoised signal
    let cfg = StftConfig {
        window_len: 128,
        hop_len: 32,
        window: WindowType::Hann,
    };
    let stft = stft_complex(&denoised, fs, &cfg).unwrap();
    let rec = istft(&stft).unwrap();
    assert_eq!(rec.len(), n);
    let max_rec_err = denoised
        .iter()
        .zip(rec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_rec_err < 1e-10);

    // 3. Morlet CWT tracks the 8 Hz -> 28 Hz transition
    let freqs = log_spaced_freqs(4.0, 50.0, 20).unwrap();
    let cwt = morlet_cwt(&rec, fs, &freqs, 6.0).unwrap();
    assert!((cwt.peak_freq_at(128).unwrap() - 8.0).abs() < 2.0);
    assert!((cwt.peak_freq_at(384).unwrap() - 28.0).abs() < 4.0);
}

#[test]
fn cardiac_arrhythmia_mse_and_kalman_hr_smoothing_pipeline() {
    let mut rng = DeterministicRng::new(404);
    let af_rr: Vec<f64> = (0..120)
        .map(|_| (740.0 + 170.0 * rng.next_gaussian()).clamp(380.0, 1250.0))
        .collect();

    let screening = screen_rr_rhythm(&af_rr, &ArrhythmiaConfig::default()).unwrap();
    assert_eq!(screening.primary_class, RhythmClass::IrregularAfSuspected);

    let mse = multiscale_sample_entropy(&af_rr, 2, 0.2, 4).unwrap();
    assert_eq!(mse.scales, vec![1, 2, 3, 4]);
    assert!(mse.complexity_index > 1.0);

    // Smooth instantaneous heart rate with 1D Kalman filter
    let inst_hr: Vec<f64> = af_rr.iter().map(|&rr| 60_000.0 / rr).collect();
    let mut kf = Kalman1D::new(inst_hr[0], 25.0, 0.5, 40.0).unwrap();
    let smoothed = kf.filter_slice(&inst_hr).unwrap();
    assert_eq!(smoothed.len(), inst_hr.len());

    let raw_var: f64 = inst_hr
        .windows(2)
        .map(|w| (w[1] - w[0]).powi(2))
        .sum::<f64>();
    let smooth_var: f64 = smoothed
        .windows(2)
        .map(|w| (w[1] - w[0]).powi(2))
        .sum::<f64>();
    assert!(smooth_var < raw_var * 0.2);
}

#[test]
fn eeg_microstates_emg_onsets_and_edf_plus_tal_export_pipeline() {
    // 1. Multi-channel EEG microstate clustering
    let fs_eeg = 100.0;
    let n_eeg = 300;
    let map_a = [1.0, 1.0, -1.0, -1.0];
    let map_b = [1.0, -1.0, 1.0, -1.0];
    let mut rows = vec![vec![0.0; n_eeg]; 4];
    for t in 0..n_eeg {
        let amp = (TAU * 10.0 * t as f64 / fs_eeg).sin();
        let active = if (t / 50) % 2 == 0 { &map_a } else { &map_b };
        for (row, &w) in rows.iter_mut().zip(active.iter()) {
            row[t] = amp * w;
        }
    }
    let mc = MultiChannelSignal::from_rows(
        vec!["Fp1".into(), "Fp2".into(), "O1".into(), "O2".into()],
        rows,
        fs_eeg,
    )
    .unwrap();
    let ms = fit_eeg_microstates(
        &mc,
        &MicrostateConfig {
            n_states: 2,
            max_iters: 50,
            min_peak_distance: 2,
            seed: 5,
        },
    )
    .unwrap();
    assert!(ms.gev > 0.98);

    // 2. sEMG burst detection -> serialize as EDF+ TAL annotations and parse back
    let fs_emg = 1000.0;
    let mut rng = DeterministicRng::new(71);
    let emg: Vec<f64> = (0..3000)
        .map(|i| {
            let t = i as f64 / fs_emg;
            let noise = 0.04 * rng.next_gaussian();
            let burst = if (1.0..1.6).contains(&t) {
                0.9 * (TAU * 85.0 * t).sin() + 0.4 * rng.next_gaussian()
            } else {
                0.0
            };
            noise + burst
        })
        .collect();

    let bursts = detect_emg_onsets(&emg, fs_emg, &EmgOnsetConfig::default()).unwrap();
    assert_eq!(bursts.len(), 1);

    let annotations: Vec<EdfAnnotation> = bursts
        .iter()
        .map(|b| EdfAnnotation {
            onset_secs: b.onset_secs,
            duration_secs: Some(b.duration_secs),
            description: "EMG Activation".into(),
        })
        .collect();

    let tal_bytes = write_edf_plus_tals(Some(0.0), &annotations, Some(128)).unwrap();
    let parsed = parse_edf_plus_tals(&tal_bytes).unwrap();
    assert_eq!(parsed.record_onset_secs, Some(0.0));
    assert_eq!(parsed.annotations.len(), 1);
    assert_eq!(parsed.annotations[0].description, "EMG Activation");
    assert!((parsed.annotations[0].onset_secs - 1.0).abs() < 0.08);
}
