//! Elliptic (Cauer) IIR second-order section (SOS) cascades (even orders 2, 4, 6, 8)
//! with equiripple passband and equiripple stopband for the steepest possible transition roll-off.

use std::f64::consts::PI;

use crate::error::{BiosignalError, Result};
use crate::filter::{filtfilt, Biquad};
use crate::signal::validate_sample_rate;

/// A cascaded second-order section Elliptic (Cauer) IIR filter.
#[derive(Debug, Clone)]
pub struct EllipticCascade {
    sections: Vec<Biquad>,
}

fn validate_elliptic_params(
    sample_rate: f64,
    cutoff_hz: f64,
    order: usize,
    passband_ripple_db: f64,
    stopband_atten_db: f64,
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
            reason: "Elliptic SOS order must be an even integer in {2, 4, 6, 8}",
        });
    }
    if !passband_ripple_db.is_finite() || passband_ripple_db <= 0.0 || passband_ripple_db > 20.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "passband_ripple_db",
            reason: "passband_ripple_db must be in (0.0, 20.0]",
        });
    }
    if !stopband_atten_db.is_finite()
        || stopband_atten_db <= passband_ripple_db
        || stopband_atten_db > 120.0
    {
        return Err(BiosignalError::InvalidParameter {
            name: "stopband_atten_db",
            reason: "stopband_atten_db must be strictly greater than passband_ripple_db and <= 120.0",
        });
    }
    Ok(())
}

/// Complete elliptic integral of the first kind `K(k)` via the Arithmetic-Geometric Mean (AGM).
fn complete_elliptic_k(k: f64) -> f64 {
    let mut a = 1.0;
    let mut b = (1.0 - k * k).max(0.0).sqrt();
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        if (an - bn).abs() <= 1e-15 * an {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    PI / (2.0 * a)
}

/// Carlson's symmetric elliptic integral `R_F(x, y, z)`.
fn carlson_rf(mut x: f64, mut y: f64, mut z: f64) -> f64 {
    for _ in 0..32 {
        let sx = x.sqrt();
        let sy = y.sqrt();
        let sz = z.sqrt();
        let lam = sx * sy + sy * sz + sz * sx;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
        z = 0.25 * (z + lam);
        let ave = (x + y + z) / 3.0;
        let dx = (ave - x) / ave;
        let dy = (ave - y) / ave;
        let dz = (ave - z) / ave;
        if dx.abs().max(dy.abs()).max(dz.abs()) < 1e-12 {
            let e2 = dx * dy - dz * dz;
            let e3 = dx * dy * dz;
            return (1.0 - e2 / 10.0 + e3 / 14.0 + e2 * e2 / 24.0 - 3.0 * e2 * e3 / 44.0)
                / ave.sqrt();
        }
    }
    let ave = (x + y + z) / 3.0;
    1.0 / ave.sqrt()
}

/// Incomplete elliptic integral of the first kind `F(phi, k)` where `sin_phi = sin(phi)`.
fn incomplete_elliptic_f_sin(sin_phi: f64, k: f64) -> f64 {
    let s2 = sin_phi * sin_phi;
    let c2 = (1.0 - s2).max(0.0);
    let d2 = (1.0 - k * k * s2).max(0.0);
    sin_phi * carlson_rf(c2, d2, 1.0)
}

/// Jacobi elliptic functions `(sn(u, k), cn(u, k), dn(u, k))` via AGM descending Landen sequence.
fn jacobi_sn_cn_dn(u: f64, k: f64) -> (f64, f64, f64) {
    if k <= 1e-15 {
        return (u.sin(), u.cos(), 1.0);
    }
    if (1.0 - k).abs() <= 1e-15 {
        let ch = u.cosh();
        return (u.tanh(), 1.0 / ch, 1.0 / ch);
    }
    let mut a = [0.0; 32];
    let mut c = [0.0; 32];
    a[0] = 1.0;
    let mut b = (1.0 - k * k).max(0.0).sqrt();
    c[0] = k;
    let mut n = 0usize;
    while n + 1 < 32 && c[n].abs() > 1e-15 {
        let an = 0.5 * (a[n] + b);
        let bn = (a[n] * b).sqrt();
        let cn = 0.5 * (a[n] - b);
        n += 1;
        a[n] = an;
        b = bn;
        c[n] = cn;
    }
    let mut phi = ((1u64 << n) as f64) * a[n] * u;
    for i in (1..=n).rev() {
        let ratio = (c[i] / a[i] * phi.sin()).clamp(-1.0, 1.0);
        phi = 0.5 * (phi + ratio.asin());
    }
    let sn = phi.sin();
    let cn = phi.cos();
    let dn = (1.0 - k * k * sn * sn).max(0.0).sqrt();
    (sn, cn, dn)
}

/// Computes elliptic modulus `k` from nome `q` via Jacobi theta functions `k = (theta_2 / theta_3)^2`.
fn modulus_from_nome(q: f64) -> f64 {
    let mut sum2 = 0.0;
    let mut sum3 = 0.0;
    for m in 0..32 {
        let term2 = q.powi(m * (m + 1));
        sum2 += term2;
        if term2 < 1e-16 * sum2.abs().max(1.0) {
            break;
        }
    }
    for m in 1..32 {
        let term3 = q.powi(m * m);
        sum3 += term3;
        if term3 < 1e-16 {
            break;
        }
    }
    let theta2 = 2.0 * q.powf(0.25) * sum2;
    let theta3 = 1.0 + 2.0 * sum3;
    let ratio = theta2 / theta3;
    (ratio * ratio).clamp(1e-15, 1.0 - 1e-15)
}

/// Returns `(pole_sigma, pole_omega, zero_omega)` for each SOS section of an even-order
/// normalized Elliptic low-pass prototype (passband edge at `Omega = 1`), along with
/// the exact passband-edge/DC gain scaling factor `1 / sqrt(1 + eps_p^2)`.
fn elliptic_analog_sections(
    order: usize,
    passband_ripple_db: f64,
    stopband_atten_db: f64,
) -> (Vec<(f64, f64, f64)>, f64) {
    let eps_p = (10.0_f64.powf(passband_ripple_db / 10.0) - 1.0).sqrt();
    let eps_s = (10.0_f64.powf(stopband_atten_db / 10.0) - 1.0).sqrt();
    let k1 = (eps_p / eps_s).clamp(1e-15, 1.0 - 1e-15);
    let k1_prime = (1.0 - k1 * k1).max(0.0).sqrt();

    // Degree equation: q = q1^(1/N)
    let big_k1 = complete_elliptic_k(k1);
    let big_k1_prime = complete_elliptic_k(k1_prime);
    let q1 = (-PI * big_k1_prime / big_k1).exp();
    let q = q1.powf(1.0 / order as f64);

    let k = modulus_from_nome(q);
    let k_prime = (1.0 - k * k).max(0.0).sqrt();
    let big_k = complete_elliptic_k(k);
    let big_k_prime = complete_elliptic_k(k_prime);

    // Solve sn(j * y, k1) = j / eps_p -> sn(y, k1') = 1 / sqrt(1 + eps_p^2)
    let sin_phi = 1.0 / (1.0 + eps_p * eps_p).sqrt();
    let y = incomplete_elliptic_f_sin(sin_phi, k1_prime);
    let b = y * (big_k_prime / big_k1_prime);

    let (sb, cb, db) = jacobi_sn_cn_dn(b, k_prime);
    let m = order / 2;
    let mut specs = Vec::with_capacity(m);

    for i in 0..m {
        let u_i = (2 * i + 1) as f64 / order as f64;
        let a = u_i * big_k;
        let (sa, ca, da) = jacobi_sn_cn_dn(a, k);

        // Imaginary-axis transmission zero at +/- j / (k * cd(a, k))
        let cd_a = ca / da;
        let wz = 1.0 / (k * cd_a);

        // Pole p_i = j * cd(a - j*b, k)
        let num_re = ca * cb;
        let num_im = sa * da * sb * db;
        let den_re = da * cb * db;
        let den_im = k * k * sa * ca * sb;
        let den_mag2 = den_re * den_re + den_im * den_im;

        let cd_re = (num_re * den_re + num_im * den_im) / den_mag2;
        let cd_im = (num_im * den_re - num_re * den_im) / den_mag2;

        // p_i = j * (cd_re + j * cd_im) = -cd_im + j * cd_re
        let sigma = -cd_im;
        let omega = cd_re;
        specs.push((sigma, omega, wz));
    }

    let dc_gain = 1.0 / (1.0 + eps_p * eps_p).sqrt();
    (specs, dc_gain)
}

impl EllipticCascade {
    /// Designs an even-order (`2, 4, 6, 8`) Elliptic (Cauer) low-pass SOS cascade with
    /// passband edge `passband_hz`, passband ripple `passband_ripple_db`, and minimum
    /// stopband attenuation `stopband_atten_db`.
    pub fn lowpass(
        sample_rate: f64,
        passband_hz: f64,
        order: usize,
        passband_ripple_db: f64,
        stopband_atten_db: f64,
    ) -> Result<Self> {
        validate_elliptic_params(
            sample_rate,
            passband_hz,
            order,
            passband_ripple_db,
            stopband_atten_db,
        )?;
        let (specs, dc_gain) =
            elliptic_analog_sections(order, passband_ripple_db, stopband_atten_db);
        let k = (PI * passband_hz / sample_rate).tan();
        let k2 = k * k;

        let mut sections = Vec::with_capacity(specs.len());
        for (idx, (sigma, omega, wz)) in specs.into_iter().enumerate() {
            let p2 = sigma * sigma + omega * omega;
            let wz2 = wz * wz;
            let scale = if idx == 0 { dc_gain } else { 1.0 };
            let g = scale * (p2 / wz2);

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

    /// Designs an even-order (`2, 4, 6, 8`) Elliptic (Cauer) high-pass SOS cascade with
    /// passband edge `passband_hz`, passband ripple `passband_ripple_db`, and minimum
    /// stopband attenuation `stopband_atten_db`.
    pub fn highpass(
        sample_rate: f64,
        passband_hz: f64,
        order: usize,
        passband_ripple_db: f64,
        stopband_atten_db: f64,
    ) -> Result<Self> {
        validate_elliptic_params(
            sample_rate,
            passband_hz,
            order,
            passband_ripple_db,
            stopband_atten_db,
        )?;
        let (specs, nyquist_gain) =
            elliptic_analog_sections(order, passband_ripple_db, stopband_atten_db);
        let k = (PI * passband_hz / sample_rate).tan();
        let k2 = k * k;

        let mut sections = Vec::with_capacity(specs.len());
        for (idx, (sigma, omega, wz)) in specs.into_iter().enumerate() {
            let p2 = sigma * sigma + omega * omega;
            let wz2 = wz * wz;
            let scale = if idx == 0 { nyquist_gain } else { 1.0 };
            let g = scale * (p2 / wz2);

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

    /// Designs an Elliptic band-pass cascade combining high-pass (`low_hz`) and low-pass (`high_hz`)
    /// passband edges.
    pub fn bandpass(
        sample_rate: f64,
        low_hz: f64,
        high_hz: f64,
        order_per_edge: usize,
        passband_ripple_db: f64,
        stopband_atten_db: f64,
    ) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if !low_hz.is_finite() || !high_hz.is_finite() || low_hz <= 0.0 || low_hz >= high_hz {
            return Err(BiosignalError::InvalidParameter {
                name: "band",
                reason: "must satisfy 0.0 < low_hz < high_hz < Nyquist",
            });
        }
        let hp = Self::highpass(
            sample_rate,
            low_hz,
            order_per_edge,
            passband_ripple_db,
            stopband_atten_db,
        )?;
        let lp = Self::lowpass(
            sample_rate,
            high_hz,
            order_per_edge,
            passband_ripple_db,
            stopband_atten_db,
        )?;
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
    fn elliptic_lowpass_has_sharper_rolloff_than_butterworth_of_same_order() {
        let fs = 500.0;
        let pass = sine_wave(10.0, 1.0, 0.0, 4.0, fs).unwrap();
        let trans = sine_wave(32.0, 1.0, 0.0, 4.0, fs).unwrap();
        let stop = sine_wave(60.0, 1.0, 0.0, 4.0, fs).unwrap();

        let ellip = EllipticCascade::lowpass(fs, 20.0, 4, 0.5, 40.0).unwrap();
        let butter = SosCascade::butterworth_lowpass(fs, 20.0, 4).unwrap();
        assert_eq!(ellip.num_sections(), 2);

        let r_pass = rms(&ellip.filtfilt(pass.samples()).unwrap()[400..1600]).unwrap();
        let r_trans_ellip = rms(&ellip.filtfilt(trans.samples()).unwrap()[400..1600]).unwrap();
        let r_trans_butter = rms(&butter.filtfilt(trans.samples()).unwrap()[400..1600]).unwrap();
        let r_stop = rms(&ellip.filtfilt(stop.samples()).unwrap()[400..1600]).unwrap();

        // Passband RMS should remain close to 1/sqrt(2) (~0.707) within 0.5 dB ripple
        assert!(
            r_pass > 0.62 && r_pass < 0.72,
            "unexpected elliptic passband RMS: {r_pass}"
        );
        // Transition attenuation at 32 Hz must beat 4th-order Butterworth substantially
        assert!(
            r_trans_ellip < r_trans_butter * 0.25,
            "expected elliptic ({r_trans_ellip}) << butterworth ({r_trans_butter})"
        );
        // Stopband attenuation (40 dB single-pass -> 80 dB zero-phase)
        assert!(r_stop < 0.005, "expected strong stopband attenuation, got {r_stop}");
    }

    #[test]
    fn elliptic_bandpass_isolates_passband_and_rejects_out_of_band() {
        let fs = 256.0;
        let low = sine_wave(1.0, 1.0, 0.0, 6.0, fs).unwrap();
        let mid = sine_wave(12.0, 1.0, 0.0, 6.0, fs).unwrap();
        let high = sine_wave(50.0, 1.0, 0.0, 6.0, fs).unwrap();

        let bp = EllipticCascade::bandpass(fs, 5.0, 25.0, 4, 0.5, 40.0).unwrap();
        let r_mid = rms(&bp.filtfilt(mid.samples()).unwrap()[400..1100]).unwrap();
        let r_low = rms(&bp.filtfilt(low.samples()).unwrap()[400..1100]).unwrap();
        let r_high = rms(&bp.filtfilt(high.samples()).unwrap()[400..1100]).unwrap();

        assert!(r_mid > 0.60, "expected strong passband, got {r_mid}");
        assert!(r_low < 0.01, "expected low-band rejection, got {r_low}");
        assert!(r_high < 0.01, "expected high-band rejection, got {r_high}");
    }

    #[test]
    fn rejects_invalid_elliptic_parameters() {
        assert!(EllipticCascade::lowpass(250.0, 20.0, 3, 0.5, 40.0).is_err());
        assert!(EllipticCascade::lowpass(250.0, 20.0, 4, 0.0, 40.0).is_err());
        assert!(EllipticCascade::lowpass(250.0, 20.0, 4, 10.0, 5.0).is_err());
        assert!(EllipticCascade::highpass(250.0, 125.0, 4, 0.5, 40.0).is_err());
    }
}
