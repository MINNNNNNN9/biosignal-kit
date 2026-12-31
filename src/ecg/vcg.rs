//! Vectorcardiography (VCG) via the Dower transform and frontal-plane QRS electrical axis estimation.

use crate::error::{BiosignalError, Result};
use crate::signal::validate_finite;

/// Standard Dower (1980) 3x8 transformation matrix mapping `[V1, V2, V3, V4, V5, V6, I, II]`
/// into Frank orthogonal vectorcardiographic leads `(X, Y, Z)`.
const DOWER_MATRIX: [[f64; 8]; 3] = [
    // X (right-to-left)
    [-0.172, -0.074, 0.122, 0.231, 0.239, 0.194, 0.156, -0.010],
    // Y (superior-to-inferior)
    [0.057, -0.019, -0.106, -0.022, 0.041, 0.048, -0.227, 0.887],
    // Z (anterior-to-posterior)
    [-0.229, -0.310, -0.246, -0.063, 0.055, 0.108, 0.022, 0.102],
];

/// Orthogonal Frank-lead Vectorcardiogram (VCG) derived from 8 independent ECG leads.
#[derive(Debug, Clone, PartialEq)]
pub struct VcgSignal {
    /// X lead (right-to-left axis).
    pub x: Vec<f64>,
    /// Y lead (superior-to-inferior axis).
    pub y: Vec<f64>,
    /// Z lead (anterior-to-posterior axis).
    pub z: Vec<f64>,
    /// Spatial vector magnitude `sqrt(x^2 + y^2 + z^2)` at each sample.
    pub magnitude: Vec<f64>,
}

/// Clinical classification of the frontal-plane mean QRS electrical axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QrsAxisClass {
    /// Normal axis: `-30°` to `+90°`.
    Normal,
    /// Left axis deviation: `-90°` to `< -30°`.
    LeftAxisDeviation,
    /// Right axis deviation: `> +90°` to `+180°`.
    RightAxisDeviation,
    /// Extreme (northwest) axis deviation: `-180°` to `< -90°`.
    ExtremeAxisDeviation,
}

/// Frontal-plane QRS electrical axis estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QrsAxisEstimate {
    /// Mean QRS electrical axis in degrees in `[-180.0, 180.0]`.
    pub axis_deg: f64,
    /// Net QRS area/amplitude along Lead I (horizontal 0° axis).
    pub net_lead_i: f64,
    /// Net QRS area/amplitude along Lead aVF (vertical +90° axis).
    pub net_lead_avf: f64,
    /// Clinical classification of the QRS axis.
    pub classification: QrsAxisClass,
}

/// Applies the Dower (1980) linear transform to the 8 independent standard 12-lead ECG channels
/// `[V1, V2, V3, V4, V5, V6, I, II]` to synthesize Frank orthogonal `(X, Y, Z)` VCG leads.
pub fn dower_transform(leads_v1_to_v6_i_ii: [&[f64]; 8]) -> Result<VcgSignal> {
    let n = leads_v1_to_v6_i_ii[0].len();
    if n == 0 {
        return Err(BiosignalError::EmptySignal);
    }
    for lead in leads_v1_to_v6_i_ii {
        if lead.len() != n {
            return Err(BiosignalError::LengthMismatch {
                expected: n,
                actual: lead.len(),
            });
        }
        validate_finite(lead)?;
    }

    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut z = Vec::with_capacity(n);
    let mut magnitude = Vec::with_capacity(n);

    for t in 0..n {
        let mut vx = 0.0;
        let mut vy = 0.0;
        let mut vz = 0.0;
        for (k, lead) in leads_v1_to_v6_i_ii.iter().enumerate() {
            let v = lead[t];
            vx += DOWER_MATRIX[0][k] * v;
            vy += DOWER_MATRIX[1][k] * v;
            vz += DOWER_MATRIX[2][k] * v;
        }
        x.push(vx);
        y.push(vy);
        z.push(vz);
        magnitude.push((vx * vx + vy * vy + vz * vz).sqrt());
    }

    Ok(VcgSignal { x, y, z, magnitude })
}

/// Computes the 3D spatial angle (in degrees, `[0.0, 180.0]`) between two 3D cardiac vectors
/// (e.g., mean QRS vector and mean T-wave vector for the spatial QRS-T angle).
pub fn spatial_vector_angle_deg(v1: [f64; 3], v2: [f64; 3]) -> Result<f64> {
    if !v1.iter().chain(v2.iter()).all(|v| v.is_finite()) {
        return Err(BiosignalError::NonFiniteSample { index: 0 });
    }
    let n1 = (v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]).sqrt();
    let n2 = (v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]).sqrt();
    if n1 <= 1e-15 || n2 <= 1e-15 {
        return Err(BiosignalError::InvalidParameter {
            name: "vectors",
            reason: "spatial vectors must have non-zero magnitude",
        });
    }
    let cos_theta = ((v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2)).clamp(-1.0, 1.0);
    Ok(cos_theta.acos().to_degrees())
}

/// Estimates the frontal-plane mean QRS electrical axis in degrees from Lead I and Lead II
/// (deriving orthogonal Lead aVF via Einthoven's law: `aVF = (2 * II - I) / sqrt(3)`).
///
/// The inputs should span one or more baseline-corrected QRS complexes (e.g., a QRS window).
pub fn estimate_qrs_axis_from_i_ii(lead_i: &[f64], lead_ii: &[f64]) -> Result<QrsAxisEstimate> {
    if lead_i.is_empty() || lead_ii.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if lead_i.len() != lead_ii.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: lead_i.len(),
            actual: lead_ii.len(),
        });
    }
    validate_finite(lead_i)?;
    validate_finite(lead_ii)?;

    let net_i: f64 = lead_i.iter().copied().sum();
    let net_ii: f64 = lead_ii.iter().copied().sum();
    let net_avf = (2.0 * net_ii - net_i) / 3.0_f64.sqrt();

    if net_i.abs() < 1e-15 && net_avf.abs() < 1e-15 {
        return Err(BiosignalError::InvalidParameter {
            name: "leads",
            reason: "net QRS vector is zero; electrical axis is indeterminate",
        });
    }

    let axis_deg = net_avf.atan2(net_i).to_degrees();
    let classification = if (-30.0..=90.0).contains(&axis_deg) {
        QrsAxisClass::Normal
    } else if (-90.0..-30.0).contains(&axis_deg) {
        QrsAxisClass::LeftAxisDeviation
    } else if axis_deg > 90.0 {
        QrsAxisClass::RightAxisDeviation
    } else {
        QrsAxisClass::ExtremeAxisDeviation
    };

    Ok(QrsAxisEstimate {
        axis_deg,
        net_lead_i: net_i,
        net_lead_avf: net_avf,
        classification,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dower_transform_maps_unit_lead_ii_to_expected_frank_vector() {
        let zeros = vec![0.0; 4];
        let ones = vec![1.0; 4];
        let vcg = dower_transform([
            &zeros, &zeros, &zeros, &zeros, &zeros, &zeros, &zeros, &ones,
        ])
        .unwrap();
        assert!((vcg.x[0] - (-0.010)).abs() < 1e-12);
        assert!((vcg.y[0] - 0.887).abs() < 1e-12);
        assert!((vcg.z[0] - 0.102).abs() < 1e-12);
        let expected_mag = (0.010_f64.powi(2) + 0.887_f64.powi(2) + 0.102_f64.powi(2)).sqrt();
        assert!((vcg.magnitude[0] - expected_mag).abs() < 1e-12);
    }

    #[test]
    fn qrs_axis_recovers_normal_left_and_right_deviations() {
        // Pure +60 deg axis: I = cos(60) = 0.5, II = cos(0) = 1.0 -> aVF = (2 - 0.5)/sqrt(3) = sqrt(3)/2
        let norm = estimate_qrs_axis_from_i_ii(&[0.5, 0.5], &[1.0, 1.0]).unwrap();
        assert!((norm.axis_deg - 60.0).abs() < 1e-9);
        assert_eq!(norm.classification, QrsAxisClass::Normal);

        // -60 deg Left Axis Deviation: I = 0.5, aVF = -sqrt(3)/2 -> II = (I + sqrt(3)*aVF)/2 = -0.5
        let lad = estimate_qrs_axis_from_i_ii(&[0.5], &[-0.5]).unwrap();
        assert!((lad.axis_deg - (-60.0)).abs() < 1e-9);
        assert_eq!(lad.classification, QrsAxisClass::LeftAxisDeviation);

        // +120 deg Right Axis Deviation: I = -0.5, aVF = sqrt(3)/2 -> II = (-0.5 + 1.5)/2 = 0.5
        let rad = estimate_qrs_axis_from_i_ii(&[-0.5], &[0.5]).unwrap();
        assert!((rad.axis_deg - 120.0).abs() < 1e-9);
        assert_eq!(rad.classification, QrsAxisClass::RightAxisDeviation);
    }

    #[test]
    fn spatial_vector_angle_is_exact() {
        let angle = spatial_vector_angle_deg([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).unwrap();
        assert!((angle - 90.0).abs() < 1e-12);
    }
}
