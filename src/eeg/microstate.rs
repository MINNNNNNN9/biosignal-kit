//! Multi-channel EEG Global Field Power (GFP) and polarity-invariant microstate clustering.

use crate::error::{BiosignalError, Result};
use crate::multichannel::MultiChannelSignal;
use crate::synth::DeterministicRng;

/// Configuration for EEG microstate extraction and clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicrostateConfig {
    /// Number of microstate topography templates to extract (typically `4` for canonical A–D).
    pub n_states: usize,
    /// Maximum modified k-means iterations.
    pub max_iters: usize,
    /// Minimum sample spacing between GFP local maxima used for clustering.
    pub min_peak_distance: usize,
    /// Deterministic PRNG seed for template initialization.
    pub seed: u64,
}

impl Default for MicrostateConfig {
    fn default() -> Self {
        Self {
            n_states: 4,
            max_iters: 100,
            min_peak_distance: 1,
            seed: 42,
        }
    }
}

/// Fitted EEG microstate templates, back-fitted state sequence, and temporal dynamics.
#[derive(Debug, Clone, PartialEq)]
pub struct MicrostateModel {
    /// Unit-norm zero-mean spatial topography templates (`templates[state][channel]`).
    pub templates: Vec<Vec<f64>>,
    /// Back-fitted microstate index (`0..n_states`) at every sample.
    pub labels: Vec<usize>,
    /// Global Field Power trace at every sample.
    pub gfp: Vec<f64>,
    /// Global Explained Variance (`GEV`) in `[0.0, 1.0]`.
    pub gev: f64,
    /// Fraction of recording time covered by each state (`sum == 1.0`).
    pub coverage: Vec<f64>,
    /// Mean contiguous dwell duration (ms) for each state.
    pub mean_duration_ms: Vec<f64>,
    /// Mean occurrence rate (segments per second) for each state.
    pub occurrence_hz: Vec<f64>,
}

/// Computes the Global Field Power (instantaneous spatial standard deviation across channels)
/// at every time sample of a synchronized multi-channel EEG recording.
pub fn global_field_power(recording: &MultiChannelSignal) -> Result<Vec<f64>> {
    let c = recording.num_channels();
    if c < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "num_channels",
            reason: "Global Field Power requires at least 2 channels",
        });
    }
    let n = recording.num_samples();
    let inv_c = 1.0 / c as f64;
    let mut gfp = vec![0.0; n];

    for (t, slot) in gfp.iter_mut().enumerate() {
        let mut mean = 0.0;
        for ch in recording.channels() {
            mean += ch.samples()[t];
        }
        mean *= inv_c;

        let mut var = 0.0;
        for ch in recording.channels() {
            let d = ch.samples()[t] - mean;
            var += d * d;
        }
        *slot = (var * inv_c).sqrt();
    }

    Ok(gfp)
}

/// Finds local maxima of a Global Field Power trace separated by at least `min_distance` samples.
pub fn gfp_peaks(gfp: &[f64], min_distance: usize) -> Vec<usize> {
    if gfp.len() < 3 {
        return Vec::new();
    }
    let dist = min_distance.max(1);
    let mut peaks: Vec<usize> = Vec::new();

    for i in 1..(gfp.len() - 1) {
        if gfp[i] >= gfp[i - 1] && gfp[i] > gfp[i + 1] {
            if let Some(&last) = peaks.last() {
                if i - last < dist {
                    if gfp[i] > gfp[last] {
                        *peaks.last_mut().unwrap() = i;
                    }
                    continue;
                }
            }
            peaks.push(i);
        }
    }
    peaks
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn normalize_zero_mean(v: &mut [f64]) -> bool {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    for x in v.iter_mut() {
        *x -= mean;
    }
    let norm = dot(v, v).sqrt();
    if norm <= 1e-15 {
        return false;
    }
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

/// Extracts EEG microstate topographies via polarity-invariant modified k-means clustering
/// on GFP peaks and back-fits the full recording to compute GEV and temporal metrics.
pub fn fit_eeg_microstates(
    recording: &MultiChannelSignal,
    config: &MicrostateConfig,
) -> Result<MicrostateModel> {
    let c = recording.num_channels();
    let n = recording.num_samples();
    if c < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "num_channels",
            reason: "microstate analysis requires at least 2 channels",
        });
    }
    if config.n_states == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "n_states",
            reason: "n_states must be >= 1",
        });
    }
    if config.max_iters == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "max_iters",
            reason: "max_iters must be >= 1",
        });
    }
    if n < config.n_states {
        return Err(BiosignalError::InsufficientSamples {
            required: config.n_states,
            actual: n,
        });
    }

    let gfp = global_field_power(recording)?;
    let mut peak_indices = gfp_peaks(&gfp, config.min_peak_distance);
    if peak_indices.len() < config.n_states {
        peak_indices = (0..n).collect();
    }

    // Build unit-norm zero-mean topography vectors at every sample
    let mut all_maps: Vec<Vec<f64>> = Vec::with_capacity(n);
    for t in 0..n {
        let mut topo = Vec::with_capacity(c);
        for ch in recording.channels() {
            topo.push(ch.samples()[t]);
        }
        normalize_zero_mean(&mut topo);
        all_maps.push(topo);
    }

    let peak_maps: Vec<&Vec<f64>> = peak_indices
        .iter()
        .map(|&idx| &all_maps[idx])
        .filter(|v| dot(v, v) > 0.5)
        .collect();

    if peak_maps.len() < config.n_states {
        return Err(BiosignalError::InsufficientSamples {
            required: config.n_states,
            actual: peak_maps.len(),
        });
    }

    // Polarity-invariant farthest-point initialization (seeded first center)
    let mut rng = DeterministicRng::new(config.seed);
    let first_idx = (rng.next_u64() as usize) % peak_maps.len();
    let mut templates: Vec<Vec<f64>> = Vec::with_capacity(config.n_states);
    templates.push(peak_maps[first_idx].clone());

    while templates.len() < config.n_states {
        let mut best_idx = 0usize;
        let mut best_dist = -1.0_f64;
        for (i, map) in peak_maps.iter().enumerate() {
            let max_sim = templates
                .iter()
                .map(|tpl| dot(map, tpl).abs())
                .fold(0.0_f64, f64::max);
            let dist = 1.0 - max_sim;
            if dist > best_dist {
                best_dist = dist;
                best_idx = i;
            }
        }
        templates.push(peak_maps[best_idx].clone());
    }

    let mut peak_labels = vec![0usize; peak_maps.len()];
    for _ in 0..config.max_iters {
        let mut changed = false;
        for (i, map) in peak_maps.iter().enumerate() {
            let mut best_k = 0usize;
            let mut best_sim = -1.0_f64;
            for (k, tpl) in templates.iter().enumerate() {
                let sim = dot(map, tpl).abs();
                if sim > best_sim {
                    best_sim = sim;
                    best_k = k;
                }
            }
            if peak_labels[i] != best_k {
                peak_labels[i] = best_k;
                changed = true;
            }
        }

        // Polarity-aligned centroid update
        for (k, tpl) in templates.iter_mut().enumerate() {
            let mut acc = vec![0.0; c];
            let mut count = 0usize;
            for (i, map) in peak_maps.iter().enumerate() {
                if peak_labels[i] == k {
                    let sign = if dot(map, tpl) >= 0.0 { 1.0 } else { -1.0 };
                    for (a, &m) in acc.iter_mut().zip(map.iter()) {
                        *a += sign * m;
                    }
                    count += 1;
                }
            }
            if count > 0 && normalize_zero_mean(&mut acc) {
                *tpl = acc;
            }
        }

        if !changed {
            break;
        }
    }

    // Back-fit every sample and compute GEV
    let mut labels = Vec::with_capacity(n);
    let mut gev_num = 0.0;
    let mut gev_den = 0.0;
    for t in 0..n {
        let map = &all_maps[t];
        let mut best_k = 0usize;
        let mut best_sim = -1.0_f64;
        for (k, tpl) in templates.iter().enumerate() {
            let sim = dot(map, tpl).abs();
            if sim > best_sim {
                best_sim = sim;
                best_k = k;
            }
        }
        labels.push(best_k);
        let g2 = gfp[t] * gfp[t];
        gev_num += g2 * best_sim * best_sim;
        gev_den += g2;
    }

    let gev = if gev_den > 1e-15 {
        (gev_num / gev_den).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Temporal statistics: coverage, mean dwell duration (ms), occurrence rate (Hz)
    let k_states = config.n_states;
    let mut sample_counts = vec![0usize; k_states];
    let mut segment_counts = vec![0usize; k_states];

    for (t, &lbl) in labels.iter().enumerate() {
        sample_counts[lbl] += 1;
        if t == 0 || labels[t - 1] != lbl {
            segment_counts[lbl] += 1;
        }
    }

    let duration_secs = n as f64 / recording.sample_rate();
    let coverage: Vec<f64> = sample_counts
        .iter()
        .map(|&cnt| cnt as f64 / n as f64)
        .collect();
    let mean_duration_ms: Vec<f64> = sample_counts
        .iter()
        .zip(segment_counts.iter())
        .map(|(&s_cnt, &seg_cnt)| {
            if seg_cnt > 0 {
                (s_cnt as f64 / seg_cnt as f64) * 1000.0 / recording.sample_rate()
            } else {
                0.0
            }
        })
        .collect();
    let occurrence_hz: Vec<f64> = segment_counts
        .iter()
        .map(|&seg_cnt| seg_cnt as f64 / duration_secs)
        .collect();

    Ok(MicrostateModel {
        templates,
        labels,
        gfp,
        gev,
        coverage,
        mean_duration_ms,
        occurrence_hz,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn recovers_two_distinct_microstate_topographies_with_high_gev() {
        let fs = 100.0;
        let n = 400; // 4.0 s alternating between 2 orthogonal 4-channel maps
        let map_a = [1.0, 1.0, -1.0, -1.0];
        let map_b = [1.0, -1.0, 1.0, -1.0];

        let mut rows = vec![vec![0.0; n]; 4];
        for t in 0..n {
            // Oscillatory amplitude modulation with polarity flips (tests polarity invariance!)
            let amp = (TAU * 10.0 * t as f64 / fs).sin();
            let active = if (t / 50) % 2 == 0 { &map_a } else { &map_b };
            for (row, &w) in rows.iter_mut().zip(active.iter()) {
                row[t] = amp * w;
            }
        }

        let rec = MultiChannelSignal::from_rows(
            vec!["Fp1".into(), "Fp2".into(), "O1".into(), "O2".into()],
            rows,
            fs,
        )
        .unwrap();

        let cfg = MicrostateConfig {
            n_states: 2,
            max_iters: 50,
            min_peak_distance: 2,
            seed: 7,
        };
        let model = fit_eeg_microstates(&rec, &cfg).unwrap();

        assert_eq!(model.templates.len(), 2);
        assert!(
            model.gev > 0.98,
            "expected near-perfect GEV for 2 clean alternating maps, got {}",
            model.gev
        );
        let cov_sum: f64 = model.coverage.iter().sum();
        assert!((cov_sum - 1.0).abs() < 1e-12);
        assert!(
            (model.coverage[0] - 0.5).abs() < 0.05 && (model.coverage[1] - 0.5).abs() < 0.05,
            "expected balanced ~50/50 coverage, got {:?}",
            model.coverage
        );
    }

    #[test]
    fn rejects_single_channel_or_zero_states() {
        let rec = MultiChannelSignal::from_rows(vec!["Cz".into()], vec![vec![1.0; 20]], 100.0)
            .unwrap();
        assert!(global_field_power(&rec).is_err());
        assert!(fit_eeg_microstates(&rec, &MicrostateConfig::default()).is_err());
    }
}
