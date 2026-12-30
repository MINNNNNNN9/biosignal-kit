//! Pan-Tompkins QRS enhancement pipeline: zero-phase bandpass, 5-point derivative,
//! squaring, and moving-window integration (MWI).

use std::f64::consts::FRAC_1_SQRT_2;

use crate::error::{BiosignalError, Result};
use crate::filter::{filtfilt, moving_average, Biquad};
use crate::signal::{validate_finite, validate_sample_rate};

/// Intermediate signals produced by the Pan-Tompkins enhancement pipeline.
#[derive(Debug, Clone)]
pub struct PanTompkinsStages {
    /// Zero-phase band-pass filtered ECG (5–15 Hz).
    pub bandpassed: Vec<f64>,
    /// Five-point derivative emphasizing steep QRS slopes.
    pub derivative: Vec<f64>,
    /// Point-wise squared derivative (non-linear high-frequency emphasis).
    pub squared: Vec<f64>,
    /// Moving-window integrated QRS energy envelope (~150 ms window).
    pub integrated: Vec<f64>,
}

/// Applies the classic 5-point Pan-Tompkins derivative filter:
/// `y[n] = (1 / 8) * (-x[n-2] - 2*x[n-1] + 2*x[n+1] + x[n+2])`.
pub fn derivative_5pt(samples: &[f64]) -> Result<Vec<f64>> {
    if samples.len() < 5 {
        return Err(BiosignalError::InsufficientSamples {
            required: 5,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;
    let n = samples.len();
    let mut out = vec![0.0; n];
    for i in 2..(n - 2) {
        out[i] = 0.125 * (-samples[i - 2] - 2.0 * samples[i - 1] + 2.0 * samples[i + 1] + samples[i + 2]);
    }
    Ok(out)
}

/// Runs the Pan-Tompkins preprocessing stages to produce a QRS energy envelope.
///
/// Requires `sample_rate >= 50.0` Hz so the 5–15 Hz QRS passband lies well below Nyquist.
pub fn pan_tompkins_energy(samples: &[f64], sample_rate: f64) -> Result<PanTompkinsStages> {
    validate_sample_rate(sample_rate)?;
    if sample_rate < 50.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "sample_rate",
            reason: "Pan-Tompkins requires sample_rate >= 50.0 Hz",
        });
    }
    if samples.len() < 10 {
        return Err(BiosignalError::InsufficientSamples {
            required: 10,
            actual: samples.len(),
        });
    }
    validate_finite(samples)?;

    // Zero-phase 5 Hz high-pass followed by 15 Hz low-pass isolates QRS complexes.
    let hp = Biquad::highpass(sample_rate, 5.0, FRAC_1_SQRT_2)?;
    let lp = Biquad::lowpass(sample_rate, 15.0, FRAC_1_SQRT_2)?;
    let highpassed = filtfilt(samples, &hp)?;
    let bandpassed = filtfilt(&highpassed, &lp)?;

    let derivative = derivative_5pt(&bandpassed)?;
    let squared: Vec<f64> = derivative.iter().map(|&d| d * d).collect();

    // 150 ms integration window matches typical QRS complex width.
    let win = ((0.150 * sample_rate).round() as usize).max(1);
    let integrated = moving_average(&squared, win)?;

    Ok(PanTompkinsStages {
        bandpassed,
        derivative,
        squared,
        integrated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    #[test]
    fn derivative_5pt_of_linear_ramp_is_constant() {
        let ramp: Vec<f64> = (0..20).map(|i| 2.0 * i as f64).collect();
        let d = derivative_5pt(&ramp).unwrap();
        for &val in &d[2..18] {
            // (-2*(i-2) - 4*(i-1) + 4*(i+1) + 2*(i+2)) / 8 = (4+4+4+4)/8 = 2.0
            assert!((val - 2.0).abs() < 1e-12, "expected 2.0, got {val}");
        }
    }

    #[test]
    fn pan_tompkins_energy_peaks_around_synthetic_qrs_complexes() {
        let ecg = generate_ecg(&EcgConfig {
            heart_rate_bpm: 72.0,
            duration_secs: 6.0,
            sample_rate: 250.0,
            baseline_wander_amp: 0.3,
            noise_std: 0.02,
            ..Default::default()
        })
        .unwrap();

        let stages = pan_tompkins_energy(ecg.signal.samples(), ecg.signal.sample_rate()).unwrap();
        assert_eq!(stages.integrated.len(), ecg.signal.len());
        assert!(stages.integrated.iter().all(|&x| x >= 0.0));

        // Maximum integrated energy should significantly exceed median background energy.
        let max_e = stages
            .integrated
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let median_e = crate::stats::median(&stages.integrated).unwrap();
        assert!(
            max_e > median_e * 20.0,
            "expected strong QRS SNR: max={max_e}, median={median_e}"
        );
    }
}
