//! End-to-end clinical ECG -> Filtering -> R-Peak -> HRV -> EDR -> EDF round-trip example.
//!
//! Run with:
//! ```bash
//! cargo run --example ecg_hrv_pipeline
//! ```

use biosignal_kit::ecg::{detect_r_peaks, extract_edr, rr_intervals_ms, EdrConfig};
use biosignal_kit::filter::SosCascade;
use biosignal_kit::hrv::{compute_poincare_hrv, compute_time_domain_hrv};
use biosignal_kit::io::{parse_edf, write_edf, EdfWriteMeta};
use biosignal_kit::synth::ecg::{generate_ecg, EcgConfig};

fn main() -> biosignal_kit::Result<()> {
    let fs = 250.0;
    let synth = generate_ecg(&EcgConfig {
        heart_rate_bpm: 68.0,
        duration_secs: 30.0,
        sample_rate: fs,
        noise_std: 0.015,
        baseline_wander_amp: 0.15,
        ..EcgConfig::default()
    })?;

    // 1. Zero-phase 0.5-40 Hz Butterworth bandpass
    let bp = SosCascade::butterworth_bandpass(fs, 0.5, 40.0, 2)?;
    let filtered = bp.filtfilt(synth.signal.samples())?;

    // 2. R-peak detection & HRV metrics
    let r_peaks = detect_r_peaks(&filtered, fs)?;
    let rr_ms = rr_intervals_ms(&r_peaks, fs)?;
    let td = compute_time_domain_hrv(&rr_ms)?;
    let pc = compute_poincare_hrv(&rr_ms)?;
    let edr = extract_edr(&filtered, fs, &r_peaks, EdrConfig::default())?;

    println!("Detected R-peaks : {}", r_peaks.len());
    println!("Mean HR          : {:.1} BPM", td.mean_hr_bpm);
    println!("SDNN / RMSSD     : {:.2} ms / {:.2} ms", td.sdnn_ms, td.rmssd_ms);
    println!("Poincare SD1/SD2 : {:.2} ms / {:.2} ms", pc.sd1_ms, pc.sd2_ms);
    if let Some(resp_bpm) = edr.respiration_rate_bpm {
        println!("EDR Resp Rate    : {:.1} BrPM", resp_bpm);
    }

    // 3. Zero-dependency EDF binary round-trip
    let clean_sig = biosignal_kit::Signal::new(filtered, fs)?
        .with_label("ECG Lead II")
        .with_unit("mV");
    let edf_bytes = write_edf(&EdfWriteMeta::default(), &[&clean_sig], 1.0)?;
    let parsed = parse_edf(&edf_bytes)?;
    println!(
        "EDF round-trip   : {} bytes, {} channel(s), {} samples",
        edf_bytes.len(),
        parsed.signals.len(),
        parsed.signals[0].len()
    );

    Ok(())
}
