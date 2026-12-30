//! Zero-dependency `Complex64` arithmetic and iterative Cooley-Tukey radix-2 FFT / IFFT.

use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Minimal 64-bit floating-point complex number for spectral transforms.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// Constructs a new complex number `re + i * im`.
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Returns the squared magnitude (`re^2 + im^2`).
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Returns the Euclidean magnitude (`sqrt(re^2 + im^2)`).
    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    /// Returns the complex conjugate (`re - i * im`).
    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

impl Add for Complex64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

/// Core in-place iterative Cooley-Tukey radix-2 FFT (`inverse = false` for forward, `true` for inverse).
fn fft_in_place(buf: &mut [Complex64], inverse: bool) -> Result<()> {
    let n = buf.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(BiosignalError::InvalidParameter {
            name: "len",
            reason: "radix-2 FFT length must be a non-zero power of two",
        });
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    // Butterfly stages
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let half = len >> 1;
        let angle_step = sign * TAU / (len as f64);
        let w_step = Complex64::new(angle_step.cos(), angle_step.sin());

        for start in (0..n).step_by(len) {
            let mut w = Complex64::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let t = w * buf[start + k + half];
                buf[start + k] = u + t;
                buf[start + k + half] = u - t;
                w = w * w_step;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }

    Ok(())
}

/// Computes the forward radix-2 FFT of a power-of-two complex slice.
pub fn fft_radix2(input: &[Complex64]) -> Result<Vec<Complex64>> {
    let mut buf = input.to_vec();
    fft_in_place(&mut buf, false)?;
    Ok(buf)
}

/// Computes the inverse radix-2 FFT of a power-of-two complex slice.
pub fn ifft_radix2(input: &[Complex64]) -> Result<Vec<Complex64>> {
    let mut buf = input.to_vec();
    fft_in_place(&mut buf, true)?;
    Ok(buf)
}

/// Computes the forward radix-2 FFT of a real-valued slice, zero-padding up to the next power of two.
pub fn fft_real(samples: &[f64]) -> Result<Vec<Complex64>> {
    if samples.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    validate_finite(samples)?;
    let n = samples.len().next_power_of_two();
    let mut buf = vec![Complex64::default(); n];
    for (dst, &x) in buf.iter_mut().zip(samples.iter()) {
        dst.re = x;
    }
    fft_in_place(&mut buf, false)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn fft_ifft_round_trip_and_parseval_theorem_hold() {
        let sig = sine_wave(12.0, 1.5, 0.3, 1.0, 128.0).unwrap();
        let spectrum = fft_real(sig.samples()).unwrap();
        assert_eq!(spectrum.len(), 128);

        // Parseval: sum(|x|^2) == sum(|X|^2) / N
        let time_energy: f64 = sig.samples().iter().map(|&x| x * x).sum();
        let freq_energy: f64 = spectrum.iter().map(|c| c.norm_sqr()).sum::<f64>() / 128.0;
        assert!((time_energy - freq_energy).abs() < 1e-9);

        let recovered = ifft_radix2(&spectrum).unwrap();
        for (orig, rec) in sig.samples().iter().zip(recovered.iter()) {
            assert!((orig - rec.re).abs() < 1e-11);
            assert!(rec.im.abs() < 1e-11);
        }
    }

    #[test]
    fn fft_identifies_exact_frequency_bin_of_pure_tone() {
        // 16 Hz tone sampled at 256 Hz over 1.0 s -> bin 16
        let sig = sine_wave(16.0, 2.0, 0.0, 1.0, 256.0).unwrap();
        let spectrum = fft_real(sig.samples()).unwrap();

        let (peak_bin, _) = spectrum[..128]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.norm_sqr().total_cmp(&b.norm_sqr()))
            .unwrap();
        assert_eq!(peak_bin, 16);
    }

    #[test]
    fn rejects_non_power_of_two_for_raw_radix2() {
        let input = vec![Complex64::new(1.0, 0.0); 10];
        assert!(fft_radix2(&input).is_err());
        assert!(ifft_radix2(&input).is_err());
    }
}
