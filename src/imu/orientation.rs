//! 6-DOF IMU orientation estimation using Madgwick's gradient-descent AHRS filter.
//!
//! Fuses triaxial gyroscope (rad/s) and accelerometer (g) measurements into unit
//! quaternions, Euler angles (roll/pitch/yaw), and gravity-compensated linear acceleration.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Unit quaternion representing 3D orientation (`w + xi + yj + zk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quaternion {
    /// Scalar component.
    pub w: f64,
    /// X vector component.
    pub x: f64,
    /// Y vector component.
    pub y: f64,
    /// Z vector component.
    pub z: f64,
}

/// Intrinsic ZYX (aerospace) Euler angles in radians.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EulerAngles {
    /// Rotation about the X axis (radians, `[-pi, pi]`).
    pub roll: f64,
    /// Rotation about the Y axis (radians, `[-pi/2, pi/2]`).
    pub pitch: f64,
    /// Rotation about the Z axis (radians, `[-pi, pi]`).
    pub yaw: f64,
}

impl Quaternion {
    /// Returns the identity quaternion `(1, 0, 0, 0)`.
    pub const fn identity() -> Self {
        Self {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    /// Returns a unit-norm copy of this quaternion (or identity if norm is zero).
    pub fn normalized(self) -> Self {
        let norm = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if norm > 0.0 && norm.is_finite() {
            Self {
                w: self.w / norm,
                x: self.x / norm,
                y: self.y / norm,
                z: self.z / norm,
            }
        } else {
            Self::identity()
        }
    }

    /// Converts this orientation quaternion into ZYX Euler angles (roll, pitch, yaw) in radians.
    pub fn to_euler_zyx(self) -> EulerAngles {
        let q = self.normalized();
        let sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z);
        let cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
        let roll = sinr_cosp.atan2(cosr_cosp);

        let sinp = (2.0 * (q.w * q.y - q.z * q.x)).clamp(-1.0, 1.0);
        let pitch = sinp.asin();

        let siny_cosp = 2.0 * (q.w * q.z + q.x * q.y);
        let cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
        let yaw = siny_cosp.atan2(cosy_cosp);

        EulerAngles { roll, pitch, yaw }
    }

    /// Returns the predicted unit gravity vector `[gx, gy, gz]` expressed in the sensor body frame.
    pub fn gravity_body(self) -> [f64; 3] {
        let q = self.normalized();
        [
            2.0 * (q.x * q.z - q.w * q.y),
            2.0 * (q.w * q.x + q.y * q.z),
            q.w * q.w - q.x * q.x - q.y * q.y + q.z * q.z,
        ]
    }
}

/// 6-DOF Madgwick Attitude and Heading Reference System (AHRS) filter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MadgwickFilter {
    beta: f64,
    q: Quaternion,
}

impl MadgwickFilter {
    /// Creates a new Madgwick filter with gradient-descent gain `beta > 0` (typically `0.03`–`0.1`).
    pub fn new(beta: f64) -> Result<Self> {
        if !beta.is_finite() || beta < 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "beta",
                reason: "Madgwick gain beta must be finite and >= 0.0",
            });
        }
        Ok(Self {
            beta,
            q: Quaternion::identity(),
        })
    }

    /// Returns the current estimated orientation quaternion.
    pub fn quaternion(&self) -> Quaternion {
        self.q
    }

    /// Resets the orientation estimate to the identity quaternion.
    pub fn reset(&mut self) {
        self.q = Quaternion::identity();
    }

    /// Subtracts the estimated gravity vector (in `g`) from raw body-frame accelerometer readings.
    pub fn linear_acceleration(&self, ax: f64, ay: f64, az: f64) -> [f64; 3] {
        let g = self.q.gravity_body();
        [ax - g[0], ay - g[1], az - g[2]]
    }

    /// Updates the orientation estimate with one 6-DOF IMU sample:
    /// gyroscope `(gx, gy, gz)` in rad/s, accelerometer `(ax, ay, az)` in `g`, and step `dt` in seconds.
    #[allow(clippy::too_many_arguments)]
    pub fn update_imu(
        &mut self,
        gx: f64,
        gy: f64,
        gz: f64,
        ax: f64,
        ay: f64,
        az: f64,
        dt: f64,
    ) -> Result<Quaternion> {
        if ![gx, gy, gz, ax, ay, az, dt].iter().all(|v| v.is_finite()) {
            return Err(BiosignalError::NonFiniteSample { index: 0 });
        }
        if dt <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "dt",
                reason: "time step dt must be > 0.0",
            });
        }

        let Quaternion {
            w: q0,
            x: q1,
            y: q2,
            z: q3,
        } = self.q;

        // Rate of change of quaternion from gyroscope
        let mut q_dot0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz);
        let mut q_dot1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy);
        let mut q_dot2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx);
        let mut q_dot3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx);

        // Compute gradient-descent corrective step if accelerometer norm is non-zero
        let a_norm = (ax * ax + ay * ay + az * az).sqrt();
        if a_norm > 1e-12 && self.beta > 0.0 {
            let ax = ax / a_norm;
            let ay = ay / a_norm;
            let az = az / a_norm;

            let _2q0 = 2.0 * q0;
            let _2q1 = 2.0 * q1;
            let _2q2 = 2.0 * q2;
            let _2q3 = 2.0 * q3;
            let _4q0 = 4.0 * q0;
            let _4q1 = 4.0 * q1;
            let _4q2 = 4.0 * q2;
            let _8q1 = 8.0 * q1;
            let _8q2 = 8.0 * q2;
            let q0q0 = q0 * q0;
            let q1q1 = q1 * q1;
            let q2q2 = q2 * q2;
            let q3q3 = q3 * q3;

            let s0 = _4q0 * q2q2 + _2q2 * ax + _4q0 * q1q1 - _2q1 * ay;
            let s1 = _4q1 * q3q3 - _2q3 * ax + 4.0 * q0q0 * q1 - _2q0 * ay - _4q1
                + _8q1 * q1q1
                + _8q1 * q2q2
                + _4q1 * az;
            let s2 = 4.0 * q0q0 * q2 + _2q0 * ax + _4q2 * q3q3 - _2q3 * ay - _4q2
                + _8q2 * q1q1
                + _8q2 * q2q2
                + _4q2 * az;
            let s3 = 4.0 * q1q1 * q3 - _2q1 * ax + 4.0 * q2q2 * q3 - _2q2 * ay;

            let s_norm = (s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3).sqrt();
            if s_norm > 1e-12 {
                let inv = self.beta / s_norm;
                q_dot0 -= s0 * inv;
                q_dot1 -= s1 * inv;
                q_dot2 -= s2 * inv;
                q_dot3 -= s3 * inv;
            }
        }

        self.q = Quaternion {
            w: q0 + q_dot0 * dt,
            x: q1 + q_dot1 * dt,
            y: q2 + q_dot2 * dt,
            z: q3 + q_dot3 * dt,
        }
        .normalized();

        Ok(self.q)
    }
}

/// Runs the 6-DOF Madgwick filter over synchronized gyroscope (rad/s) and accelerometer (`g`) arrays.
#[allow(clippy::too_many_arguments)]
pub fn estimate_orientation_6dof(
    gx: &[f64],
    gy: &[f64],
    gz: &[f64],
    ax: &[f64],
    ay: &[f64],
    az: &[f64],
    sample_rate: f64,
    beta: f64,
) -> Result<Vec<Quaternion>> {
    validate_sample_rate(sample_rate)?;
    let n = gx.len();
    if n == 0 {
        return Err(BiosignalError::EmptySignal);
    }
    for slice in [gy, gz, ax, ay, az] {
        if slice.len() != n {
            return Err(BiosignalError::LengthMismatch {
                expected: n,
                actual: slice.len(),
            });
        }
    }
    for slice in [gx, gy, gz, ax, ay, az] {
        validate_finite(slice)?;
    }

    let mut filter = MadgwickFilter::new(beta)?;
    let dt = 1.0 / sample_rate;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(filter.update_imu(gx[i], gy[i], gz[i], ax[i], ay[i], az[i], dt)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converges_to_static_roll_tilt_and_cancels_gravity() {
        // Static sensor rolled +30 deg about X: gravity in body frame is [0, sin(30), cos(30)]
        let roll_true = 30.0_f64.to_radians();
        let ay = roll_true.sin();
        let az = roll_true.cos();

        let n = 400; // 4 s at 100 Hz
        let zeros = vec![0.0; n];
        let ay_vec = vec![ay; n];
        let az_vec = vec![az; n];

        let quats =
            estimate_orientation_6dof(&zeros, &zeros, &zeros, &zeros, &ay_vec, &az_vec, 100.0, 0.2)
                .unwrap();
        let last = *quats.last().unwrap();
        let euler = last.to_euler_zyx();

        assert!(
            (euler.roll - roll_true).abs() < 0.03,
            "expected roll ~{roll_true:.3} rad, got {:.3} rad",
            euler.roll
        );
        assert!(euler.pitch.abs() < 0.03);

        // Gravity body estimate should closely cancel static acceleration
        let mut filter = MadgwickFilter::new(0.2).unwrap();
        for _ in 0..n {
            filter.update_imu(0.0, 0.0, 0.0, 0.0, ay, az, 0.01).unwrap();
        }
        let lin = filter.linear_acceleration(0.0, ay, az);
        let mag = (lin[0] * lin[0] + lin[1] * lin[1] + lin[2] * lin[2]).sqrt();
        assert!(mag < 0.03, "expected residual linear acc < 0.03g, got {mag}");
    }

    #[test]
    fn integrates_pure_yaw_rotation_from_gyroscope() {
        // Rotate 90 deg about Z over 1 second at 100 Hz
        let fs = 100.0;
        let n = 100;
        let omega_z = std::f64::consts::FRAC_PI_2;
        let zeros = vec![0.0; n];
        let gz = vec![omega_z; n];
        let az = vec![1.0; n];

        let quats =
            estimate_orientation_6dof(&zeros, &zeros, &gz, &zeros, &zeros, &az, fs, 0.05).unwrap();
        let euler = quats.last().unwrap().to_euler_zyx();
        assert!(
            (euler.yaw - std::f64::consts::FRAC_PI_2).abs() < 0.05,
            "expected yaw ~pi/2, got {}",
            euler.yaw
        );
    }

    #[test]
    fn rejects_negative_beta_and_mismatched_lengths() {
        assert!(MadgwickFilter::new(-0.1).is_err());
        assert!(estimate_orientation_6dof(&[0.0], &[0.0, 0.0], &[0.0], &[0.0], &[0.0], &[1.0], 100.0, 0.1).is_err());
    }
}
