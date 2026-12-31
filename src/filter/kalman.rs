//! 1D scalar and multi-state linear Kalman filters for real-time biomedical state estimation.

use crate::error::{BiosignalError, Result};
use crate::linalg::{solve_linear, Matrix};
use crate::signal::validate_finite;

/// Scalar (1D) random-walk Kalman filter for smoothing noisy physiological trends
/// (e.g., tonic EDA, heart-rate tracking, SpO2, or baseline drift).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kalman1D {
    state: f64,
    variance: f64,
    process_noise: f64,
    measurement_noise: f64,
}

impl Kalman1D {
    /// Creates a new 1D Kalman filter with initial state, initial variance, process noise `Q`,
    /// and measurement noise `R`.
    pub fn new(
        initial_state: f64,
        initial_variance: f64,
        process_noise: f64,
        measurement_noise: f64,
    ) -> Result<Self> {
        if !initial_state.is_finite() {
            return Err(BiosignalError::InvalidParameter {
                name: "initial_state",
                reason: "must be finite",
            });
        }
        if !initial_variance.is_finite() || initial_variance < 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "initial_variance",
                reason: "must be finite and >= 0",
            });
        }
        if !process_noise.is_finite() || process_noise < 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "process_noise",
                reason: "must be finite and >= 0",
            });
        }
        if !measurement_noise.is_finite() || measurement_noise <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "measurement_noise",
                reason: "must be finite and > 0",
            });
        }
        Ok(Self {
            state: initial_state,
            variance: initial_variance,
            process_noise,
            measurement_noise,
        })
    }

    /// Returns the current state estimate.
    #[inline]
    pub fn state(&self) -> f64 {
        self.state
    }

    /// Returns the current error covariance (variance).
    #[inline]
    pub fn variance(&self) -> f64 {
        self.variance
    }

    /// Performs one predict-and-update step given a new scalar measurement.
    pub fn update(&mut self, measurement: f64) -> Result<f64> {
        if !measurement.is_finite() {
            return Err(BiosignalError::NonFiniteSample { index: 0 });
        }
        let pred_var = self.variance + self.process_noise;
        let gain = pred_var / (pred_var + self.measurement_noise);
        self.state += gain * (measurement - self.state);
        self.variance = (1.0 - gain) * pred_var;
        Ok(self.state)
    }

    /// Sequentially filters a slice of scalar measurements, returning the filtered trace.
    pub fn filter_slice(&mut self, samples: &[f64]) -> Result<Vec<f64>> {
        if samples.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(samples)?;
        let mut out = Vec::with_capacity(samples.len());
        for &z in samples {
            out.push(self.update(z)?);
        }
        Ok(out)
    }
}

fn mat_add(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(BiosignalError::LengthMismatch {
            expected: a.rows() * a.cols(),
            actual: b.rows() * b.cols(),
        });
    }
    let data: Vec<f64> = a
        .as_slice()
        .iter()
        .zip(b.as_slice().iter())
        .map(|(&x, &y)| x + y)
        .collect();
    Matrix::from_flat(a.rows(), a.cols(), data)
}

fn mat_sub(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(BiosignalError::LengthMismatch {
            expected: a.rows() * a.cols(),
            actual: b.rows() * b.cols(),
        });
    }
    let data: Vec<f64> = a
        .as_slice()
        .iter()
        .zip(b.as_slice().iter())
        .map(|(&x, &y)| x - y)
        .collect();
    Matrix::from_flat(a.rows(), a.cols(), data)
}

/// Multi-state linear discrete-time Kalman filter using Joseph-form covariance updates.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearKalmanFilter {
    state: Vec<f64>,
    covariance: Matrix,
    transition: Matrix,
    observation: Matrix,
    process_noise: Matrix,
    measurement_noise: Matrix,
}

impl LinearKalmanFilter {
    /// Builds a validated multi-state linear Kalman filter.
    ///
    /// Dimensions:
    /// - `initial_state`: length `n`
    /// - `initial_covariance`, `transition` (`F`), `process_noise` (`Q`): `n x n`
    /// - `observation` (`H`): `m x n`
    /// - `measurement_noise` (`R`): `m x m`
    pub fn new(
        initial_state: Vec<f64>,
        initial_covariance: Matrix,
        transition: Matrix,
        observation: Matrix,
        process_noise: Matrix,
        measurement_noise: Matrix,
    ) -> Result<Self> {
        let n = initial_state.len();
        if n == 0 {
            return Err(BiosignalError::EmptySignal);
        }
        validate_finite(&initial_state)?;

        let m = observation.rows();
        if initial_covariance.rows() != n || initial_covariance.cols() != n {
            return Err(BiosignalError::InvalidParameter {
                name: "initial_covariance",
                reason: "must be n x n matching state dimension",
            });
        }
        if transition.rows() != n || transition.cols() != n {
            return Err(BiosignalError::InvalidParameter {
                name: "transition",
                reason: "must be n x n matching state dimension",
            });
        }
        if observation.cols() != n {
            return Err(BiosignalError::InvalidParameter {
                name: "observation",
                reason: "columns must match state dimension n",
            });
        }
        if process_noise.rows() != n || process_noise.cols() != n {
            return Err(BiosignalError::InvalidParameter {
                name: "process_noise",
                reason: "must be n x n matching state dimension",
            });
        }
        if measurement_noise.rows() != m || measurement_noise.cols() != m {
            return Err(BiosignalError::InvalidParameter {
                name: "measurement_noise",
                reason: "must be m x m matching observation dimension",
            });
        }

        Ok(Self {
            state: initial_state,
            covariance: initial_covariance,
            transition,
            observation,
            process_noise,
            measurement_noise,
        })
    }

    /// Returns the current state vector estimate.
    #[inline]
    pub fn state(&self) -> &[f64] {
        &self.state
    }

    /// Returns the current state covariance matrix `P`.
    #[inline]
    pub fn covariance(&self) -> &Matrix {
        &self.covariance
    }

    /// Propagates the state and covariance one time step forward (`x = F x`, `P = F P F^T + Q`).
    pub fn predict(&mut self) -> Result<&[f64]> {
        self.state = self.transition.mul_vec(&self.state)?;
        let fp = self.transition.matmul(&self.covariance)?;
        let fpf_t = fp.matmul(&self.transition.transpose())?;
        self.covariance = mat_add(&fpf_t, &self.process_noise)?;
        Ok(&self.state)
    }

    /// Incorporates an observation vector `z` (length `m`) using the Joseph-form covariance update.
    pub fn update(&mut self, measurement: &[f64]) -> Result<&[f64]> {
        let m = self.observation.rows();
        let n = self.state.len();
        if measurement.len() != m {
            return Err(BiosignalError::LengthMismatch {
                expected: m,
                actual: measurement.len(),
            });
        }
        validate_finite(measurement)?;

        let hx = self.observation.mul_vec(&self.state)?;
        let innovation: Vec<f64> = measurement
            .iter()
            .zip(hx.iter())
            .map(|(&z, &pred)| z - pred)
            .collect();

        let ht = self.observation.transpose();
        let p_ht = self.covariance.matmul(&ht)?; // n x m
        let h_p_ht = self.observation.matmul(&p_ht)?; // m x m
        let s = mat_add(&h_p_ht, &self.measurement_noise)?; // m x m

        // Compute Kalman gain K = P H^T S^{-1} by solving S * col_j(K^T) = col_j(H P)
        let hp = self.observation.matmul(&self.covariance)?; // m x n
        let mut k = Matrix::zeros(n, m)?;
        for col in 0..n {
            let rhs: Vec<f64> = (0..m).map(|r| hp.get(r, col)).collect();
            let sol = solve_linear(&s, &rhs)?;
            for (r, &val) in sol.iter().enumerate() {
                k.set(col, r, val);
            }
        }

        let ky = k.mul_vec(&innovation)?;
        for (x_i, &dx) in self.state.iter_mut().zip(ky.iter()) {
            *x_i += dx;
        }

        // Joseph-form covariance update: P = (I - K H) P (I - K H)^T + K R K^T
        let eye = Matrix::identity(n)?;
        let kh = k.matmul(&self.observation)?;
        let i_kh = mat_sub(&eye, &kh)?;
        let term1 = i_kh.matmul(&self.covariance)?.matmul(&i_kh.transpose())?;
        let term2 = k.matmul(&self.measurement_noise)?.matmul(&k.transpose())?;
        self.covariance = mat_add(&term1, &term2)?;

        Ok(&self.state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;

    #[test]
    fn kalman_1d_reduces_noise_on_constant_physiological_level() {
        let truth = 72.0;
        let mut rng = DeterministicRng::new(99);
        let noisy: Vec<f64> = (0..200)
            .map(|_| truth + 4.0 * rng.next_gaussian())
            .collect();

        let mut kf = Kalman1D::new(noisy[0], 10.0, 0.02, 16.0).unwrap();
        let filtered = kf.filter_slice(&noisy).unwrap();

        let rmse_noisy = (noisy.iter().map(|&x| (x - truth).powi(2)).sum::<f64>()
            / noisy.len() as f64)
            .sqrt();
        let rmse_filt = (filtered[40..]
            .iter()
            .map(|&x| (x - truth).powi(2))
            .sum::<f64>()
            / (filtered.len() - 40) as f64)
            .sqrt();

        assert!(
            rmse_filt < rmse_noisy * 0.35,
            "expected Kalman1D to cut RMSE: noisy={rmse_noisy:.3}, filt={rmse_filt:.3}"
        );
    }

    #[test]
    fn linear_kalman_constant_velocity_tracks_noisy_ramp_and_velocity() {
        let dt = 0.1;
        let true_vel = 2.5;
        let f = Matrix::from_rows(&[vec![1.0, dt], vec![0.0, 1.0]]).unwrap();
        let h = Matrix::from_rows(&[vec![1.0, 0.0]]).unwrap();
        let q = Matrix::from_rows(&[vec![1e-4, 0.0], vec![0.0, 1e-4]]).unwrap();
        let r = Matrix::from_rows(&[vec![0.25]]).unwrap();
        let p0 = Matrix::identity(2).unwrap();

        let mut kf = LinearKalmanFilter::new(vec![0.0, 0.0], p0, f, h, q, r).unwrap();
        let mut rng = DeterministicRng::new(17);

        for step in 1..=150 {
            let t = step as f64 * dt;
            let z = true_vel * t + 0.5 * rng.next_gaussian();
            kf.predict().unwrap();
            kf.update(&[z]).unwrap();
        }

        let final_pos = kf.state()[0];
        let final_vel = kf.state()[1];
        let expected_pos = true_vel * 150.0 * dt;
        assert!(
            (final_pos - expected_pos).abs() < 0.5,
            "expected pos ~{expected_pos}, got {final_pos}"
        );
        assert!(
            (final_vel - true_vel).abs() < 0.15,
            "expected vel ~{true_vel}, got {final_vel}"
        );
    }

    #[test]
    fn rejects_invalid_kalman_parameters() {
        assert!(Kalman1D::new(0.0, 1.0, 0.1, 0.0).is_err());
        assert!(Kalman1D::new(0.0, -1.0, 0.1, 1.0).is_err());
        let id2 = Matrix::identity(2).unwrap();
        let id3 = Matrix::identity(3).unwrap();
        assert!(
            LinearKalmanFilter::new(vec![0.0, 0.0], id3, id2.clone(), id2.clone(), id2.clone(), id2)
                .is_err()
        );
    }
}
