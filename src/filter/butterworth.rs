//! Cascaded second-order sections (SOS) Butterworth filters (even orders 2, 4, 6, 8)
//! with causal and zero-phase (`sosfiltfilt`) execution.

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::filter::{filtfilt, Biquad};
use crate::signal::validate_sample_rate;

/// A cascade of second-order [`Biquad`] sections for stable high-order IIR filtering.
#[derive(Debug, Clone)]
pub struct SosCascade {
    sections: Vec<Biquad>,
}

fn butterworth_qs(order: usize) -> Result<Vec<f64>> {
    if order == 0 || order % 2 != 0 || order > 8 {
        return Err(BiosignalError::InvalidParameter {
            name: "order",
            reason: "Butterworth SOS order must be an even integer in {2, 4, 6, 8}",
        });
    }
    let m = order / 2;
    let qs = (0..m)
        .map(|k| {
            let theta = ((2 * k + 1) as f64) * PI / (2.0 * order as f64);
            1.0 / (2.0 * theta.cos())
        })
        .collect();
    Ok(qs)
}

impl SosCascade {
    /// Designs an even-order (`2, 4, 6, 8`) Butterworth low-pass filter cascade.
    pub fn butterworth_lowpass(sample_rate: f64, cutoff_hz: f64, order: usize) -> Result<Self> {
        let qs = butterworth_qs(order)?;
        let mut sections = Vec::with_capacity(qs.len());
        for q in qs {
            sections.push(Biquad::lowpass(sample_rate, cutoff_hz, q)?);
        }
        Ok(Self { sections })
    }

    /// Designs an even-order (`2, 4, 6, 8`) Butterworth high-pass filter cascade.
    pub fn butterworth_highpass(sample_rate: f64, cutoff_hz: f64, order: usize) -> Result<Self> {
        let qs = butterworth_qs(order)?;
        let mut sections = Vec::with_capacity(qs.len());
        for q in qs {
            sections.push(Biquad::highpass(sample_rate, cutoff_hz, q)?);
        }
        Ok(Self { sections })
    }

    /// Designs a Butterworth band-pass cascade by combining high-pass (`low_hz`) and low-pass (`high_hz`).
    pub fn butterworth_bandpass(
        sample_rate: f64,
        low_hz: f64,
        high_hz: f64,
        order_per_edge: usize,
    ) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
            return Err(BiosignalError::InvalidParameter {
                name: "band",
                reason: "must satisfy 0.0 < low_hz < high_hz < Nyquist",
            });
        }
        let hp = Self::butterworth_highpass(sample_rate, low_hz, order_per_edge)?;
        let lp = Self::butterworth_lowpass(sample_rate, high_hz, order_per_edge)?;
        let mut sections = hp.sections;
        sections.extend(lp.sections);
        Ok(Self { sections })
    }

    /// Returns the number of cascaded biquad sections.
    pub fn num_sections(&self) -> usize {
        self.sections.len()
    }

    /// Filters a slice causally through all cascaded biquad sections.
    pub fn filter_slice(&mut self, samples: &[f64]) -> Result<Vec<f64>> {
        let mut buf = samples.to_vec();
        for section in &mut self.sections {
            buf = section.filter_slice(&buf)?;
        }
        Ok(buf)
    }

    /// Applies zero-phase forward-backward filtering (`sosfiltfilt`) across every section.
    pub fn filtfilt(&self, samples: &[f64]) -> Result<Vec<f64>> {
        let mut buf = samples.to_vec();
        for section in &self.sections {
            buf = filtfilt(&buf, section)?;
        }
        Ok(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::rms;
    use crate::synth::sine_wave;

    #[test]
    fn fourth_order_butterworth_has_sharper_stopband_attenuation_than_second_order() {
        let fs = 500.0;
        let stopband = sine_wave(40.0, 1.0, 0.0, 4.0, fs).unwrap();

        let lp2 = SosCascade::butterworth_lowpass(fs, 15.0, 2).unwrap();
        let lp4 = SosCascade::butterworth_lowpass(fs, 15.0, 4).unwrap();
        assert_eq!(lp2.num_sections(), 1);
        assert_eq!(lp4.num_sections(), 2);

        let out2 = lp2.filtfilt(stopband.samples()).unwrap();
        let out4 = lp4.filtfilt(stopband.samples()).unwrap();

        let r2 = rms(&out2[500..1500]).unwrap();
        let r4 = rms(&out4[500..1500]).unwrap();
        assert!(r4 < r2 * 0.25, "expected 4th-order ({r4}) << 2nd-order ({r2})");
    }

    #[test]
    fn bandpass_isolates_eeg_alpha_and_rejects_drift_and_muscle_noise() {
        let fs = 256.0;
        let drift = sine_wave(0.5, 1.0, 0.0, 8.0, fs).unwrap();
        let alpha = sine_wave(10.0, 1.0, 0.0, 8.0, fs).unwrap();
        let emg = sine_wave(60.0, 1.0, 0.0, 8.0, fs).unwrap();

        let bp = SosCascade::butterworth_bandpass(fs, 4.0, 20.0, 4).unwrap();
        assert_eq!(bp.num_sections(), 4);

        let out_drift = bp.filtfilt(drift.samples()).unwrap();
        let out_alpha = bp.filtfilt(alpha.samples()).unwrap();
        let out_emg = bp.filtfilt(emg.samples()).unwrap();

        assert!(rms(&out_alpha[500..1500]).unwrap() > 0.68);
        assert!(rms(&out_drift[500..1500]).unwrap() < 0.01);
        assert!(rms(&out_emg[500..1500]).unwrap() < 0.01);
    }

    #[test]
    fn rejects_odd_or_unsupported_orders() {
        assert!(SosCascade::butterworth_lowpass(250.0, 20.0, 3).is_err());
        assert!(SosCascade::butterworth_lowpass(250.0, 20.0, 10).is_err());
        assert!(SosCascade::butterworth_bandpass(250.0, 30.0, 10.0, 2).is_err());
    }
}
