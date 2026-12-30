//! End-to-end integration test: synthetic noisy ECG -> 60 Hz zero-phase notch
//! -> Pan-Tompkins R-peak detection -> RR intervals -> time-domain HRV metrics.

use biosignal_kit::ecg::{detect_r_peaks, rr_intervals_ms};
use biosignal_kit::filter::{filtfilt, Biquad};
use biosignal_kit::hrv::compute_time_domain_hrv;
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};

#[test]
fn full_ecg_to_hrv_pipeline_recovers_heart_rate_under_powerline_and_drift() {
    let fs = 250.0;
    let ecg = generate_ecg(&EcgConfig {
        heart_rate_bpm: 68.0,
        duration_secs: 20.0,
        sample_rate: fs,
        noise_std: 0.025,
        baseline_wander_amp: 0.35,
        powerline_interference: Some((60.0, 0.15)),
        seed: 2026,
    })
    .unwrap();

    // Step 1: Zero-phase 60 Hz powerline notch filter (Taiwan / North America mains).
    let notch = Biquad::notch(fs, 60.0, 30.0).unwrap();
    let cleaned = filtfilt(ecg.signal.samples(), &notch).unwrap();

    // Step 2: Detect R-peaks and extract RR intervals.
    let peaks = detect_r_peaks(&cleaned, fs).unwrap();
    assert_eq!(peaks.len(), ecg.r_peaks.len());

    let rr_ms = rr_intervals_ms(&peaks, fs).unwrap();

    // Step 3: Compute time-domain HRV metrics.
    let hrv = compute_time_domain_hrv(&rr_ms).unwrap();
    assert!(
        (hrv.mean_hr_bpm - 68.0).abs() < 0.5,
        "expected ~68 BPM, got {}",
        hrv.mean_hr_bpm
    );
    // Constant-rate synthetic ECG should exhibit low jitter (< 10 ms SDNN).
    assert!(hrv.sdnn_ms < 10.0, "unexpected SDNN jitter: {}", hrv.sdnn_ms);
    assert!(hrv.rmssd_ms < 12.0, "unexpected RMSSD jitter: {}", hrv.rmssd_ms);
}
