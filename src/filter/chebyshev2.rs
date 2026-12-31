//! Chebyshev Type II (Inverse Chebyshev) IIR second-order section (SOS) cascades
//! (even orders 2, 4, 6, 8) with maximally flat passband and equiripple stopband attenuation.

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::filter::{filtfilt, Biquad};
use crate::signal::validate_sample_rate;

/// A cascaded second-order section Chebyshev Type II (Inverse Chebyshev) IIR filter.
#[derive(Debug, Clone)]
pub struct Chebyshev2Cascade {
    sections: Vec<Biquad>,
}

fn validate_chebyshev2_params(
    sample_rate: f64,
    stopband_hz: f64,
    order: usize,
    stopband_atten_db: f64,
) -> Result<()> {
    validate_sample_rate(sample_rate)?;
    if !stopband_hz.is_finite() || stopband_hz <= 0.0 || stopband_hz >= sample_rate * 0.5 {
        return Err(BiosignalError::InvalidParameter {
            name: "stopband_hz",
            reason: "must be strictly between 0 and Nyquist frequency (sample_rate / 2)",
        });
    }
    if order == 0 || !order.is_multiple_of(2) || order > 8 {
        return Err(BiosignalError::InvalidParameter {
            name: "order",
            reason: "Chebyshev Type II SOS order must be an even integer in {2, 4, 6, 8}",
        });
    }
    if !stopband_atten_db.is_finite() || stopband_atten_db <= 0.0 || stopband_atten_db > 120.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "stopband_atten_db",
            reason: "stopband_atten_db must be in (0.0, 120.0]",
        });
    }
    Ok(())
}

/// Returns `(pole_sigma, pole_omega, zero_omega)` for each SOS section of an even-order
/// normalized Chebyshev Type II low-pass prototype (stopband edge at `Omega = 1`).
fn chebyshev2_analog_sections(order: usize, stopband_atten_db: f64) -> Vec<(f64, f64, f64)> {
    let eps = 1.0 / (10.0_f64.powf(stopband_atten_db / 10.0) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / order as f64;
    let sinh_mu = mu.sinh();
    let cosh_mu = mu.cosh();
    let m = order / 2;

    (0..m)
        .map(|k| {
            let theta = ((2 * k + 1) as f64) * PI / (2.0 * order as f64);
            let s1 = -sinh_mu * theta.sin();
            let w1 = cosh_mu * theta.cos();
            let mag2 = s1 * s1 + w1 * w1;
            // Reciprocal of Type I pole
            let sigma = s1 / mag2;
            let omega = -w1 / mag2;
            // Imaginary-axis transmission zero at +/- j / cos(theta)
            let wz = 1.0 / theta.cos();
            (sigma, omega, wz)
        })
        .collect()
}

impl Chebyshev2Cascade {
    /// Designs an even-order (`2, 4, 6, 8`) Chebyshev Type II low-pass SOS cascade with
    /// stopband edge `stopband_hz` and minimum stopband attenuation `stopband_atten_db`.
    pub fn lowpass(
        sample_rate: f64,
        stopband_hz: f64,
        order: usize,
        stopband_atten_db: f64,
    ) -> Result<Self> {
        validate_chebyshev2_params(sample_rate, stopband_hz, order, stopband_atten_db)?;
        let specs = chebyshev2_analog_sections(order, stopband_atten_db);
        let k = (PI * stopband_hz / sample_rate).tan();
        let k2 = k * k;

        let mut sections = Vec::with_capacity(specs.len());
        for (sigma, omega, wz) in specs {
            let p2 = sigma * sigma + omega * omega;
            let wz2 = wz * wz;
            let g = p2 / wz2; // ensures exact unit DC gain

            let b0 = g * (1.0 + wz2 * k2);
            let b1 = g * 2.0 * (wz2 * k2 - 1.0);
            let b2 = b0;

            let a0 = 1.0 - 2.0 * sigma * k + p2 * k2;
            let a1 = 2.0 * (p2 * k2 - 1.0);
            let a2 = 1.0 + 2.0 * sigma * k + p2 * k2;

            sections.push(Biquad::from_coefficients(b0, b1, b2, a0, a1, a2)?);
        }

        Ok(Self { sections })
    }

    /// Designs an even-order (`2, 4, 6, 8`) Chebyshev Type II high-pass SOS cascade with
    /// stopband edge `stopband_hz` and minimum stopband attenuation `stopband_atten_db`.
    pub fn highpass(
        sample_rate: f64,
        stopband_hz: f64,
        order: usize,
        stopband_atten_db: f64,
    ) -> Result<Self> {
        validate_chebyshev2_params(sample_rate, stopband_hz, order, stopband_atten_db)?;
        let specs = chebyshev2_analog_sections(order, stopband_atten_db);
        let k = (PI * stopband_hz / sample_rate).tan();
        let k2 = k * k;

        let mut sections = Vec::with_capacity(specs.len());
        for (sigma, omega, wz) in specs {
            let p2 = sigma * sigma + omega * omega;
            let wz2 = wz * wz;
            let g = p2 / wz2; // ensures exact unit Nyquist gain

            let b0 = g * (k2 + wz2);
            let b1 = g * 2.0 * (k2 - wz2);
            let b2 = b0;

            let a0 = k2 - 2.0 * sigma * k + p2;
            let a1 = 2.0 * (k2 - p2);
            let a2 = k2 + 2.0 * sigma * k + p2;

            sections.push(Biquad::from_coefficients(b0, b1, b2, a0, a1, a2)?);
        }

        Ok(Self { sections })
    }

    /// Designs a Chebyshev Type II band-pass cascade combining high-pass (`low_stop_hz`)
    /// and low-pass (`high_stop_hz`) stopband edges.
    pub fn bandpass(
        sample_rate: f64,
        low_stop_hz: f64,
        high_stop_hz: f64,
        order_per_edge: usize,
        stopband_atten_db: f64,
    ) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if !low_stop_hz.is_finite()
            || !high_stop_hz.is_finite()
            || low_stop_hz <= 0.0
            || low_stop_hz >= high_stop_hz
        {
            return Err(BiosignalError::InvalidParameter {
                name: "band",
                reason: "must satisfy 0.0 < low_stop_hz < high_stop_hz < Nyquist",
            });
        }
        let hp = Self::highpass(sample_rate, low_stop_hz, order_per_edge, stopband_atten_db)?;
        let lp = Self::lowpass(sample_rate, high_stop_hz, order_per_edge, stopband_atten_db)?;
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
    use crate::stats::rms;
    use crate::synth::sine_wave;

    #[test]
    fn chebyshev2_lowpass_preserves_flat_passband_and_attenuates_stopband() {
        let fs = 500.0;
        let pass = sine_wave(4.0, 1.0, 0.0, 4.0, fs).unwrap();
        let stop = sine_wave(40.0, 1.0, 0.0, 4.0, fs).unwrap();

        let lp = Chebyshev2Cascade::lowpass(fs, 30.0, 4, 40.0).unwrap();
        assert_eq!(lp.num_sections(), 2);

        let y_pass = lp.filtfilt(pass.samples()).unwrap();
        let y_stop = lp.filtfilt(stop.samples()).unwrap();

        let r_pass = rms(&y_pass[400..1600]).unwrap();
        let r_stop = rms(&y_stop[400..1600]).unwrap();
        assert!(
            (r_pass - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.02,
            "expected flat passband RMS ~0.707, got {r_pass}"
        );
        // 40 dB single-pass -> 80 dB zero-phase stopband attenuation
        assert!(r_stop < 0.005, "expected strong stopband attenuation, got {r_stop}");
    }

    #[test]
    fn chebyshev2_bandpass_isolates_passband_and_rejects_out_of_band() {
        let fs = 256.0;
        let low = sine_wave(0.5, 1.0, 0.0, 6.0, fs).unwrap();
        let mid = sine_wave(10.0, 1.0, 0.0, 6.0, fs).unwrap();
        let high = sine_wave(60.0, 1.0, 0.0, 6.0, fs).unwrap();

        let bp = Chebyshev2Cascade::bandpass(fs, 2.0, 35.0, 4, 40.0).unwrap();
        assert!(rms(&bp.filtfilt(mid.samples()).unwrap()[400..1100]).unwrap() > 0.68);
        assert!(rms(&bp.filtfilt(low.samples()).unwrap()[400..1100]).unwrap() < 0.01);
        assert!(rms(&bp.filtfilt(high.samples()).unwrap()[400..1100]).unwrap() < 0.01);
    }

    #[test]
    fn rejects_invalid_chebyshev2_params() {
        assert!(Chebyshev2Cascade::lowpass(250.0, 20.0, 3, 40.0).is_err());
        assert!(Chebyshev2Cascade::lowpass(250.0, 20.0, 4, 0.0).is_err());
        assert!(Chebyshev2Cascade::highpass(250.0, 130.0, 4, 40.0).is_err());
    }
}
