//! Surface Laplacian (Hjorth) local spatial filtering for multi-channel EEG.
//!
//! Suppresses diffuse volume-conducted common activity and sharpens focal cortical
//! sources by subtracting an unweighted or inverse-distance weighted neighborhood mean.

use crate::error::{BiosignalError, Result};
use crate::multichannel::MultiChannelSignal;
use crate::signal::Signal;

/// Applies an unweighted Hjorth Surface Laplacian to each channel using explicit neighbor indices.
///
/// For channel `i` with neighbors `N(i)`:
/// `y_i[t] = x_i[t] - (1 / |N(i)|) * sum_{j in N(i)} x_j[t]`.
pub fn surface_laplacian(
    recording: &MultiChannelSignal,
    neighbors: &[Vec<usize>],
) -> Result<MultiChannelSignal> {
    let c = recording.num_channels();
    if neighbors.len() != c {
        return Err(BiosignalError::LengthMismatch {
            expected: c,
            actual: neighbors.len(),
        });
    }
    let weighted: Vec<Vec<(usize, f64)>> = neighbors
        .iter()
        .map(|nb| nb.iter().map(|&idx| (idx, 1.0)).collect())
        .collect();
    surface_laplacian_weighted(recording, &weighted)
}

/// Applies a weighted Hjorth Surface Laplacian to each channel using `(neighbor_index, weight)` pairs.
///
/// Positive weights for each channel are normalized to sum to `1.0` before subtraction.
pub fn surface_laplacian_weighted(
    recording: &MultiChannelSignal,
    neighbors: &[Vec<(usize, f64)>],
) -> Result<MultiChannelSignal> {
    let c = recording.num_channels();
    let n = recording.num_samples();
    let fs = recording.sample_rate();

    if neighbors.len() != c {
        return Err(BiosignalError::LengthMismatch {
            expected: c,
            actual: neighbors.len(),
        });
    }

    let mut out_channels = Vec::with_capacity(c);
    for (i, nb_list) in neighbors.iter().enumerate() {
        if nb_list.is_empty() {
            return Err(BiosignalError::InvalidParameter {
                name: "neighbors",
                reason: "every channel must specify at least one neighbor",
            });
        }
        let mut weight_sum = 0.0;
        for &(j, w) in nb_list {
            if j >= c || j == i {
                return Err(BiosignalError::InvalidParameter {
                    name: "neighbors",
                    reason: "neighbor index must be in bounds and distinct from channel index",
                });
            }
            if !w.is_finite() || w <= 0.0 {
                return Err(BiosignalError::InvalidParameter {
                    name: "weights",
                    reason: "neighbor weights must be finite and strictly positive",
                });
            }
            weight_sum += w;
        }

        let src = recording.channels()[i].samples();
        let mut out = vec![0.0; n];
        for t in 0..n {
            let mut nb_avg = 0.0;
            for &(j, w) in nb_list {
                nb_avg += (w / weight_sum) * recording.channels()[j].samples()[t];
            }
            out[t] = src[t] - nb_avg;
        }

        let mut sig = Signal::new(out, fs)?;
        if let Some(lbl) = recording.channels()[i].label() {
            sig = sig.with_label(lbl);
        }
        if let Some(unit) = recording.channels()[i].unit() {
            sig = sig.with_unit(unit);
        }
        out_channels.push(sig);
    }

    MultiChannelSignal::new(out_channels)
}

/// Applies an inverse-distance weighted Hjorth Surface Laplacian using 3D electrode
/// coordinates `(x, y, z)` and the `k_neighbors` nearest electrodes for each channel.
pub fn surface_laplacian_from_coords(
    recording: &MultiChannelSignal,
    coords: &[(f64, f64, f64)],
    k_neighbors: usize,
) -> Result<MultiChannelSignal> {
    let c = recording.num_channels();
    if coords.len() != c {
        return Err(BiosignalError::LengthMismatch {
            expected: c,
            actual: coords.len(),
        });
    }
    if k_neighbors == 0 || k_neighbors >= c {
        return Err(BiosignalError::InvalidParameter {
            name: "k_neighbors",
            reason: "must satisfy 1 <= k_neighbors < num_channels",
        });
    }
    for &(x, y, z) in coords {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(BiosignalError::InvalidParameter {
                name: "coords",
                reason: "all electrode coordinates must be finite",
            });
        }
    }

    let mut weighted = Vec::with_capacity(c);
    for (i, &(xi, yi, zi)) in coords.iter().enumerate() {
        let mut dists: Vec<(usize, f64)> = coords
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(j, &(xj, yj, zj))| {
                let d = ((xi - xj).powi(2) + (yi - yj).powi(2) + (zi - zj).powi(2)).sqrt();
                (j, d)
            })
            .collect();
        dists.sort_by(|a, b| a.1.total_cmp(&b.1));

        let mut nb = Vec::with_capacity(k_neighbors);
        for &(j, d) in dists.iter().take(k_neighbors) {
            if d <= 1e-12 {
                return Err(BiosignalError::InvalidParameter {
                    name: "coords",
                    reason: "duplicate electrode coordinates detected",
                });
            }
            nb.push((j, 1.0 / d));
        }
        weighted.push(nb);
    }

    surface_laplacian_weighted(recording, &weighted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_laplacian_cancels_common_field_and_preserves_focal_source() {
        // 5-electrode cross montage: Cz at origin surrounded by Fz, Pz, C3, C4 at distance 1.
        let common = [10.0, -4.0, 7.0, 3.0];
        let focal_cz = [2.0, 5.0, -3.0, 1.0];

        let cz: Vec<f64> = common.iter().zip(focal_cz.iter()).map(|(c, f)| c + f).collect();
        let surround = common.to_vec();

        let rec = MultiChannelSignal::from_rows(
            vec!["Cz".into(), "Fz".into(), "Pz".into(), "C3".into(), "C4".into()],
            vec![cz, surround.clone(), surround.clone(), surround.clone(), surround],
            250.0,
        )
        .unwrap();

        let coords = [
            (0.0, 0.0, 1.0),  // Cz
            (0.0, 1.0, 0.0),  // Fz
            (0.0, -1.0, 0.0), // Pz
            (-1.0, 0.0, 0.0), // C3
            (1.0, 0.0, 0.0),  // C4
        ];
        let lap = surface_laplacian_from_coords(&rec, &coords, 4).unwrap();
        let cz_lap = lap.channel_by_label("Cz").unwrap().samples();
        for (a, b) in cz_lap.iter().zip(focal_cz.iter()) {
            assert!((a - b).abs() < 1e-12, "expected exact focal recovery: {a} vs {b}");
        }
    }

    #[test]
    fn rejects_invalid_neighbors_and_k() {
        let rec = MultiChannelSignal::from_rows(
            vec!["A".into(), "B".into()],
            vec![vec![1.0, 2.0], vec![3.0, 4.0]],
            100.0,
        )
        .unwrap();
        assert!(surface_laplacian(&rec, &[vec![0], vec![0]]).is_err());
        assert!(surface_laplacian_from_coords(&rec, &[(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)], 2).is_err());
    }
}
