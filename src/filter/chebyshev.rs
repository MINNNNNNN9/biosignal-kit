//! Chebyshev Type I IIR second-order section (SOS) cascades (even orders 2, 4, 6, 8)
//! with configurable passband ripple and sharper stopband roll-off than Butterworth.

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::filter::{filtfilt, Biquad};
use crate::signal::validate_sample_rate;

/// A cascaded second-order section Chebyshev Type I IIR filter.
#[derive(Debug, Clone)]
pub struct ChebyshevCascade {
    sections: Vec<Biquad>,
}

fn validate_chebyshev_params(
    sample_rate: f64,
    cutoff_hz: f64,
    order: usize,
    ripple_db: f64,
) -> Result<()> {
    validate_sample_rate(sample_rate)?;
    if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= sample_rate * 0.5 {
        return Err(BiosignalError::InvalidParameter {
            name: "cutoff_hz",
            reason: "must be strictly between 0 and Nyquist frequency (sample_rate / 2)",
        });
    }
    if order == 0 || !order.is_multiple_of(2) || order > 8 {
        return Err(BiosignalError::InvalidParameter {
            name: "order",
            reason: "Chebyshev Type I SOS order must be an even integer in {2, 4, 6, 8}",
        });
    }
    if !ripple_db.is_finite() || ripple_db <= 0.0 || ripple_db > 20.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "ripple_db",
            reason: "passband ripple_db must be in (0.0, 20.0]",
        });
    }
    Ok(())
}

fn chebyshev_analog_poles(order: usize, ripple_db: f64) -> (f64, Vec<(f64, f64)>) {
    let eps = (10.0_f64.powf(ripple_db / 10.0) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / order as f64;
    let sinh_mu = mu.sinh();
    let cosh_mu = mu.cosh();
    let m = order / 2;
    let poles = (0..m)
        .map(|k| {
            let theta = ((2 * k + 1) as f64) * PI / (2.0 * order as f64);
            let sigma = -sinh_mu * theta.sin();
            let omega = cosh_mu * theta.cos();
            (sigma, omega)
        })
        .collect();
    (eps, poles)
}

impl ChebyshevCascade {
    /// Designs an even-order (`2, 4, 6, 8`) Chebyshev Type I low-pass SOS cascade.
    pub fn lowpass(
        sample_rate: f64,
        cutoff_hz: f64,
        order: usize,
        ripple_db: f64,
    ) -> Result<Self> {
        validate_chebyshev_params(sample_rate, cutoff_hz, order, ripple_db)?;
        let (eps, poles) = chebyshev_analog_poles(order, ripple_db);
        let k_warp = (PI * cutoff_hz / sample_rate).tan();
        let k2 = k_warp * k_warp;
        let dc_gain = 1.0 / (1.0 + eps * eps).sqrt();

        let mut sections = Vec::with_capacity(poles.len());
        for (idx, (sigma, omega)) in poles.into_iter().enumerate() {
            let p2 = sigma * sigma + omega * omega;
            let gain = if idx == 0 { dc_gain } else { 1.0 };
            let b0 = gain * p2 * k2;
            let b1 = 2.0 * b0;
            let b2 = b0;
            let a0 = 1.0 - 2.0 * sigma * k_warp + p2 * k2;
            let a1 = 2.0 * (p2 * k2 - 1.0);
            let a2 = 1.0 + 2.0 * sigma * k_warp + p2 * k2;
            sections.push(Biquad::from_coefficients(b0, b1, b2, a0, a1, a2)?);
        }

        Ok(Self { sections })
    }

    /// Designs an even-order (`2, 4, 6, 8`) Chebyshev Type I high-pass SOS cascade.
    pub fn highpass(
        sample_rate: f64,
        cutoff_hz: f64,
        order: usize,
        ripple_db: f64,
    ) -> Result<Self> {
        validate_chebyshev_params(sample_rate, cutoff_hz, order, ripple_db)?;
        let (eps, poles) = chebyshev_analog_poles(order, ripple_db);
        let k_warp = (PI * cutoff_hz / sample_rate).tan();
        let k2 = k_warp * k_warp;
        let nyquist_gain = 1.0 / (1.0 + eps * eps).sqrt();

        let mut sections = Vec::with_capacity(poles.len());
        for (idx, (sigma, omega)) in poles.into_iter().enumerate() {
            let p2 = sigma * sigma + omega * omega;
            let gain = if idx == 0 { nyquist_gain * p2 } else { p2 };
            let b0 = gain;
            let b1 = -2.0 * gain;
            let b2 = gain;
            let a0 = k2 - 2.0 * sigma * k_warp + p2;
            let a1 = 2.0 * (k2 - p2);
            let a2 = k2 + 2.0 * sigma * k_warp + p2;
            sections.push(Biquad::from_coefficients(b0, b1, b2, a0, a1, a2)?);
        }

        Ok(Self { sections })
    }

    /// Designs a Chebyshev Type I band-pass cascade combining high-pass (`low_hz`) and low-pass (`high_hz`).
    pub fn bandpass(
        sample_rate: f64,
        low_hz: f64,
        high_hz: f64,
        order_per_edge: usize,
        ripple_db: f64,
    ) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
            return Err(BiosignalError::InvalidParameter {
                name: "band",
                reason: "must satisfy 0.0 < low_hz < high_hz < Nyquist",
            });
        }
        let hp = Self::highpass(sample_rate, low_hz, order_per_edge, ripple_db)?;
        let lp = Self::lowpass(sample_rate, high_hz, order_per_edge, ripple_db)?;
        let mut sections = hp.sections;
        sections.extend(lp.sections);
        Ok(Self { sections })
    }

    /// Returns the number of cascaded biquad sections.
    pub fn num_sections(&self) -> usize {
        self.sections.len()
    }

    /// Filters a slice causally through all cascaded sections.
    pub fn filter_slice(&mut self, samples: &[f64]) -> Result<Vec<f64>> {
        let mut buf = samples.to_vec();
        for section in &mut self.sections {
            buf = section.filter_slice(&buf)?;
        }
        Ok(buf)
    }

    /// Applies zero-phase forward-backward filtering (`sosfiltfilt`) across all sections.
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
    use crate::filter::SosCascade;
    use crate::stats::rms;
    use crate::synth::sine_wave;

    #[test]
    fn chebyshev_lowpass_has_sharper_stopband_rolloff_than_same_order_butterworth() {
        let fs = 500.0;
        let passband = sine_wave(5.0, 1.0, 0.0, 4.0, fs).unwrap();
        let stopband = sine_wave(25.0, 1.0, 0.0, 4.0, fs).unwrap();

        let cheb = ChebyshevCascade::lowpass(fs, 15.0, 4, 1.0).unwrap();
        let butt = SosCascade::butterworth_lowpass(fs, 15.0, 4).unwrap();

        let cheb_pass = cheb.filtfilt(passband.samples()).unwrap();
        let cheb_stop = cheb.filtfilt(stopband.samples()).unwrap();
        let butt_stop = butt.filtfilt(stopband.samples()).unwrap();

        // Passband preserved (unit sine RMS ~ 0.707)
        assert!(rms(&cheb_pass[500..1500]).unwrap() > 0.60);
        // Stopband sharper than Butterworth of same order
        let r_cheb = rms(&cheb_stop[500..1500]).unwrap();
        let r_butt = rms(&butt_stop[500..1500]).unwrap();
        assert!(
            r_cheb < r_butt * 0.5,
            "expected Chebyshev stopband ({r_cheb}) << Butterworth ({r_butt})"
        );
    }

    #[test]
    fn chebyshev_bandpass_isolates_target_band() {
        let fs = 256.0;
        let drift = sine_wave(0.5, 1.0, 0.0, 6.0, fs).unwrap();
        let alpha = sine_wave(10.0, 1.0, 0.0, 6.0, fs).unwrap();
        let emg = sine_wave(50.0, 1.0, 0.0, 6.0, fs).unwrap();

        let bp = ChebyshevCascade::bandpass(fs, 5.0, 20.0, 4, 0.5).unwrap();
        assert_eq!(bp.num_sections(), 4);

        assert!(rms(&bp.filtfilt(alpha.samples()).unwrap()[400..1100]).unwrap() > 0.62);
        assert!(rms(&bp.filtfilt(drift.samples()).unwrap()[400..1100]).unwrap() < 0.01);
        assert!(rms(&bp.filtfilt(emg.samples()).unwrap()[400..1100]).unwrap() < 0.01);
    }

    #[test]
    fn rejects_invalid_chebyshev_parameters() {
        assert!(ChebyshevCascade::lowpass(250.0, 20.0, 3, 1.0).is_err());
        assert!(ChebyshevCascade::lowpass(250.0, 20.0, 4, 0.0).is_err());
        assert!(ChebyshevCascade::highpass(250.0, 130.0, 4, 1.0).is_err());
    }
}
