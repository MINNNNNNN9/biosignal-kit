//! Bessel-Thomson maximally flat group-delay IIR filters implemented as
//! cascaded second-order sections (SOS) with `-3 dB` cutoff normalization.
//!
//! Bessel filters minimize phase distortion and ringing on transient physiological
//! waveforms (ECG QRS complexes, ERP components, action potentials).

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::filter::Biquad;
use crate::signal::{validate_finite, validate_sample_rate};

/// Normalized `-3 dB` analog conjugate pole pairs `(-a, b)` for even-order Bessel-Thomson prototypes.
fn normalized_bessel_poles(order: usize) -> Result<Vec<(f64, f64)>> {
    match order {
        2 => {
            // B_2(s) = s^2 + 3s + 3; -3 dB frequency w_3db = sqrt((-3 + sqrt(45)) / 2)
            let w_3db = 1.361_654_128_716_130_6_f64;
            let a = 1.5 / w_3db;
            let b = (3.0_f64.sqrt() * 0.5) / w_3db;
            Ok(vec![(a, b)])
        }
        4 => {
            // B_4(s) = s^4 + 10 s^3 + 45 s^2 + 105 s + 105; -3 dB frequency w_3db
            let w_3db = 2.113_917_674_904_223_f64;
            Ok(vec![
                (2.896_210_602_820_f64 / w_3db, 0.867_234_128_934_f64 / w_3db),
                (2.103_789_397_180_f64 / w_3db, 2.657_418_041_857_f64 / w_3db),
            ])
        }
        _ => Err(BiosignalError::InvalidParameter {
            name: "order",
            reason: "Bessel SOS cascade supports even orders 2 or 4",
        }),
    }
}

/// Cascaded second-order sections implementing a Bessel-Thomson maximally flat delay IIR filter.
#[derive(Debug, Clone)]
pub struct BesselCascade {
    sections: Vec<Biquad>,
}

impl BesselCascade {
    /// Designs an even-order (`2` or `4`) Bessel-Thomson low-pass filter with `-3 dB` cutoff at `cutoff_hz`.
    pub fn lowpass(sample_rate: f64, cutoff_hz: f64, order: usize) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= 0.5 * sample_rate {
            return Err(BiosignalError::InvalidParameter {
                name: "cutoff_hz",
                reason: "must be finite and strictly between 0 and Nyquist",
            });
        }
        let poles = normalized_bessel_poles(order)?;
        let k = (PI * cutoff_hz / sample_rate).tan();
        let k2 = k * k;

        let mut sections = Vec::with_capacity(poles.len());
        for (a, b) in poles {
            let p_sq = a * a + b * b;
            let k2_p = k2 * p_sq;
            let two_a_k = 2.0 * a * k;

            let b0 = k2_p;
            let b1 = 2.0 * k2_p;
            let b2 = k2_p;
            let a0 = 1.0 + two_a_k + k2_p;
            let a1 = 2.0 * (k2_p - 1.0);
            let a2 = 1.0 - two_a_k + k2_p;

            sections.push(Biquad::from_coefficients(b0, b1, b2, a0, a1, a2)?);
        }

        Ok(Self { sections })
    }

    /// Designs an even-order (`2` or `4`) Bessel-Thomson high-pass filter with `-3 dB` cutoff at `cutoff_hz`.
    pub fn highpass(sample_rate: f64, cutoff_hz: f64, order: usize) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= 0.5 * sample_rate {
            return Err(BiosignalError::InvalidParameter {
                name: "cutoff_hz",
                reason: "must be finite and strictly between 0 and Nyquist",
            });
        }
        let poles = normalized_bessel_poles(order)?;
        let k = (PI * cutoff_hz / sample_rate).tan();
        let k2 = k * k;

        let mut sections = Vec::with_capacity(poles.len());
        for (a, b) in poles {
            let p_sq = a * a + b * b;
            let two_a_k = 2.0 * a * k;

            let b0 = p_sq;
            let b1 = -2.0 * p_sq;
            let b2 = p_sq;
            let a0 = p_sq + two_a_k + k2;
            let a1 = 2.0 * (k2 - p_sq);
            let a2 = p_sq - two_a_k + k2;

            sections.push(Biquad::from_coefficients(b0, b1, b2, a0, a1, a2)?);
        }

        Ok(Self { sections })
    }

    /// Returns the underlying cascaded biquad sections.
    pub fn sections(&self) -> &[Biquad] {
        &self.sections
    }

    /// Resets internal delay states of all biquad sections to zero.
    pub fn reset(&mut self) {
        for sec in &mut self.sections {
            sec.reset();
        }
    }

    /// Filters a single sample causally through all cascaded sections.
    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let mut y = x;
        for sec in &mut self.sections {
            y = sec.process_sample(y);
        }
        y
    }

    /// Filters a slice causally through the cascade.
    pub fn process(&mut self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(samples)?;
        Ok(samples.iter().map(|&x| self.process_sample(x)).collect())
    }

    /// Applies zero-phase forward-backward filtering (`filtfilt`) with odd-reflection edge padding.
    pub fn filtfilt(&self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.len() < 4 {
            return Err(BiosignalError::InsufficientSamples {
                required: 4,
                actual: samples.len(),
            });
        }
        validate_finite(samples)?;

        let n = samples.len();
        let pad = (3 * (2 * self.sections.len() + 1)).min(n - 1);

        let mut padded = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            padded.push(2.0 * samples[0] - samples[i]);
        }
        padded.extend_from_slice(samples);
        for i in 1..=pad {
            padded.push(2.0 * samples[n - 1] - samples[n - 1 - i]);
        }

        let mut fwd = self.clone();
        fwd.reset();
        let y_fwd = fwd.process(&padded)?;

        let mut rev_in: Vec<f64> = y_fwd.into_iter().rev().collect();
        let mut bwd = self.clone();
        bwd.reset();
        let y_bwd = bwd.process(&rev_in)?;
        rev_in.clear();

        let out: Vec<f64> = y_bwd.into_iter().rev().skip(pad).take(n).collect();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::ChebyshevCascade;

    #[test]
    fn bessel_lowpass_has_minimal_step_overshoot_compared_to_chebyshev() {
        let fs = 200.0;
        let mut step = vec![0.0; 100];
        step.extend(vec![1.0; 200]);

        let mut bessel = BesselCascade::lowpass(fs, 20.0, 4).unwrap();
        let y_bessel = bessel.process(&step).unwrap();

        let mut cheby = ChebyshevCascade::lowpass(fs, 20.0, 4, 1.0).unwrap();
        let y_cheby = cheby.filter_slice(&step).unwrap();

        let bessel_peak = y_bessel.iter().copied().fold(0.0_f64, f64::max);
        let cheby_peak = y_cheby.iter().copied().fold(0.0_f64, f64::max);

        // Digital 4th-order Bessel step overshoot is ~2%, whereas 1 dB Chebyshev overshoots > 15%.
        assert!(bessel_peak < 1.03, "Bessel overshoot too large: {bessel_peak}");
        assert!(
            bessel_peak < cheby_peak - 0.05,
            "expected Bessel ({bessel_peak}) << Chebyshev ({cheby_peak})"
        );
        // Steady-state unity DC gain
        assert!((y_bessel[299] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn bessel_highpass_removes_drift_and_preserves_passband_tone() {
        let fs = 200.0;
        let n = 600;
        let x: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                3.0 * (2.0 * PI * 0.3 * t).sin() + 1.0 * (2.0 * PI * 15.0 * t).sin()
            })
            .collect();

        let hp = BesselCascade::highpass(fs, 3.0, 4).unwrap();
        let y = hp.filtfilt(&x).unwrap();

        let mid = &y[150..450];
        let rms = (mid.iter().map(|&v| v * v).sum::<f64>() / mid.len() as f64).sqrt();
        // Pure 15 Hz sine of amplitude 1.0 has RMS ~ 0.707
        assert!((rms - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.08, "unexpected rms {rms}");
    }

    #[test]
    fn rejects_invalid_order_or_cutoff() {
        assert!(BesselCascade::lowpass(200.0, 20.0, 3).is_err());
        assert!(BesselCascade::highpass(200.0, 100.0, 2).is_err());
    }
}
