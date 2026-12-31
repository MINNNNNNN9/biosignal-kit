//! Real-time multichannel streaming primitives: synchronized multichannel ring buffers,
//! online frame-by-frame spatial filtering (CAR / Laplacian / linear CSP projection),
//! and a sliding-window online BCI classification pipeline (LDA / Riemannian MDM).

use crate::eeg::bci::{LdaClassifier, RiemannianMdmClassifier};
use crate::error::{BiosignalError, Result};
use crate::filter::SosCascade;
use crate::linalg::Matrix;
use crate::multichannel::csp::CspModel;
use crate::signal::{validate_finite, validate_sample_rate};
use crate::streaming::RingBuffer;

/// Computes a Ledoit-style shrinkage-regularized SPD sample covariance matrix from multichannel rows `[C][T]`.
pub fn regularized_covariance(rows: &[Vec<f64>], shrinkage: f64) -> Result<Matrix> {
    if rows.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if !shrinkage.is_finite() || !(0.0..1.0).contains(&shrinkage) {
        return Err(BiosignalError::InvalidParameter {
            name: "shrinkage",
            reason: "shrinkage must be finite and in [0.0, 1.0)",
        });
    }
    let c = rows.len();
    let t = rows[0].len();
    if t < 2 {
        return Err(BiosignalError::InsufficientSamples {
            required: 2,
            actual: t,
        });
    }
    let mut means = Vec::with_capacity(c);
    for ch in rows {
        if ch.len() != t {
            return Err(BiosignalError::LengthMismatch {
                expected: t,
                actual: ch.len(),
            });
        }
        validate_finite(ch)?;
        means.push(ch.iter().sum::<f64>() / t as f64);
    }
    let mut cov = Matrix::zeros(c, c)?;
    let denom = (t - 1) as f64;
    for i in 0..c {
        for j in i..c {
            let mut acc = 0.0;
            for k in 0..t {
                acc += (rows[i][k] - means[i]) * (rows[j][k] - means[j]);
            }
            let val = acc / denom;
            cov.set(i, j, val);
            if i != j {
                cov.set(j, i, val);
            }
        }
    }
    let avg_var: f64 = (0..c).map(|i| cov.get(i, i)).sum::<f64>() / c as f64;
    let floor = (avg_var * 1e-6).max(1e-9);
    for i in 0..c {
        for j in 0..c {
            let mut v = (1.0 - shrinkage) * cov.get(i, j);
            if i == j {
                v += shrinkage * avg_var + floor;
            }
            cov.set(i, j, v);
        }
    }
    Ok(cov)
}

/// Fixed-capacity synchronized circular buffer for multichannel real-time signals.
#[derive(Debug, Clone)]
pub struct MultiChannelRingBuffer {
    channels: Vec<RingBuffer<f64>>,
    capacity: usize,
}

impl MultiChannelRingBuffer {
    /// Creates a multichannel ring buffer with `num_channels >= 1` and `capacity >= 1` samples per channel.
    pub fn new(num_channels: usize, capacity: usize) -> Result<Self> {
        if num_channels == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "num_channels",
                reason: "must be >= 1",
            });
        }
        let mut channels = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            channels.push(RingBuffer::new(capacity)?);
        }
        Ok(Self { channels, capacity })
    }

    /// Returns the number of channels.
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    /// Returns the maximum sample capacity per channel.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the current number of buffered samples per channel.
    pub fn len(&self) -> usize {
        self.channels.first().map_or(0, RingBuffer::len)
    }

    /// Returns `true` if no frames are currently stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns `true` if the buffer has reached full capacity.
    pub fn is_full(&self) -> bool {
        self.len() == self.capacity
    }

    /// Clears all buffered frames across all channels.
    pub fn clear(&mut self) {
        for ch in &mut self.channels {
            ch.clear();
        }
    }

    /// Pushes a single synchronized multichannel sample frame of length `num_channels`.
    pub fn push_frame(&mut self, frame: &[f64]) -> Result<()> {
        if frame.len() != self.channels.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: self.channels.len(),
                actual: frame.len(),
            });
        }
        validate_finite(frame)?;
        for (ch, &val) in self.channels.iter_mut().zip(frame.iter()) {
            ch.push(val);
        }
        Ok(())
    }

    /// Pushes a sequence of synchronized frames.
    pub fn push_frames(&mut self, frames: &[Vec<f64>]) -> Result<()> {
        for frame in frames {
            self.push_frame(frame)?;
        }
        Ok(())
    }

    /// Returns a chronological `Vec<f64>` snapshot of channel `ch_idx`.
    pub fn channel_snapshot(&self, ch_idx: usize) -> Result<Vec<f64>> {
        let ch = self
            .channels
            .get(ch_idx)
            .ok_or(BiosignalError::InvalidParameter {
                name: "ch_idx",
                reason: "channel index out of bounds",
            })?;
        Ok(ch.to_vec())
    }

    /// Returns all channels as chronological row vectors `[num_channels][len]`.
    pub fn snapshot_rows(&self) -> Vec<Vec<f64>> {
        self.channels.iter().map(RingBuffer::to_vec).collect()
    }
}

/// Online sample-by-sample spatial filter operating on multichannel frames.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamingSpatialFilter {
    /// Common Average Reference (CAR): subtracts the instantaneous mean across all channels.
    CommonAverageReference {
        /// Number of input/output channels.
        num_channels: usize,
    },
    /// General linear spatial projection `y = W * x` where `weights` has shape `[n_out][n_in]`
    /// (supports Surface Laplacian stencils, CSP filters, PCA/ICA unmixing matrices).
    LinearMatrix {
        /// Projection matrix rows (`[n_out][n_in]`).
        weights: Vec<Vec<f64>>,
        /// Expected input channel count.
        num_inputs: usize,
    },
}

impl StreamingSpatialFilter {
    /// Creates an online Common Average Reference (CAR) filter for `num_channels >= 2`.
    pub fn car(num_channels: usize) -> Result<Self> {
        if num_channels < 2 {
            return Err(BiosignalError::InvalidParameter {
                name: "num_channels",
                reason: "CAR spatial filter requires at least 2 channels",
            });
        }
        Ok(Self::CommonAverageReference { num_channels })
    }

    /// Creates an online linear spatial filter from projection matrix `weights` (`[n_out][n_in]`).
    pub fn from_matrix(weights: Vec<Vec<f64>>) -> Result<Self> {
        if weights.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        let num_inputs = weights[0].len();
        if num_inputs == 0 {
            return Err(BiosignalError::EmptySignal);
        }
        for row in &weights {
            if row.len() != num_inputs {
                return Err(BiosignalError::LengthMismatch {
                    expected: num_inputs,
                    actual: row.len(),
                });
            }
            validate_finite(row)?;
        }
        Ok(Self::LinearMatrix {
            weights,
            num_inputs,
        })
    }

    /// Creates an online unweighted Surface Laplacian filter from per-channel neighbor index lists.
    pub fn laplacian_from_neighbors(num_channels: usize, neighbors: &[Vec<usize>]) -> Result<Self> {
        if num_channels == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "num_channels",
                reason: "must be >= 1",
            });
        }
        if neighbors.len() != num_channels {
            return Err(BiosignalError::LengthMismatch {
                expected: num_channels,
                actual: neighbors.len(),
            });
        }
        let mut weights = vec![vec![0.0; num_channels]; num_channels];
        for (ch, nbrs) in neighbors.iter().enumerate() {
            weights[ch][ch] = 1.0;
            if !nbrs.is_empty() {
                let w = -1.0 / nbrs.len() as f64;
                for &nb in nbrs {
                    if nb >= num_channels {
                        return Err(BiosignalError::InvalidParameter {
                            name: "neighbors",
                            reason: "neighbor channel index out of bounds",
                        });
                    }
                    weights[ch][nb] += w;
                }
            }
        }
        Self::from_matrix(weights)
    }

    /// Creates an online CSP spatial projection filter from a fitted [`CspModel`].
    pub fn from_csp(model: &CspModel) -> Result<Self> {
        let n_out = model.filters.rows();
        let n_in = model.filters.cols();
        let mut weights = Vec::with_capacity(n_out);
        for r in 0..n_out {
            let mut row = Vec::with_capacity(n_in);
            for c in 0..n_in {
                row.push(model.filters.get(r, c));
            }
            weights.push(row);
        }
        Self::from_matrix(weights)
    }

    /// Expected input channel count.
    pub fn num_inputs(&self) -> usize {
        match self {
            Self::CommonAverageReference { num_channels } => *num_channels,
            Self::LinearMatrix { num_inputs, .. } => *num_inputs,
        }
    }

    /// Output channel/component count.
    pub fn num_outputs(&self) -> usize {
        match self {
            Self::CommonAverageReference { num_channels } => *num_channels,
            Self::LinearMatrix { weights, .. } => weights.len(),
        }
    }

    /// Filters a single multichannel sample frame online.
    pub fn process_frame(&self, frame: &[f64]) -> Result<Vec<f64>> {
        let expected = self.num_inputs();
        if frame.len() != expected {
            return Err(BiosignalError::LengthMismatch {
                expected,
                actual: frame.len(),
            });
        }
        validate_finite(frame)?;

        match self {
            Self::CommonAverageReference { num_channels } => {
                let mean = frame.iter().sum::<f64>() / *num_channels as f64;
                Ok(frame.iter().map(|&x| x - mean).collect())
            }
            Self::LinearMatrix { weights, .. } => {
                let mut out = Vec::with_capacity(weights.len());
                for row in weights {
                    let dot: f64 = row.iter().zip(frame.iter()).map(|(&w, &x)| w * x).sum();
                    out.push(dot);
                }
                Ok(out)
            }
        }
    }
}

/// Online classifier backend for [`StreamingBciPipeline`].
#[derive(Debug, Clone)]
pub enum StreamingBciBackend {
    /// Binary LDA applied to per-component log-normalized variance features (e.g., after CSP).
    LogVarLda(LdaClassifier),
    /// Multi-class Riemannian Minimum Distance to Mean (MDM) on regularized SPD window covariance.
    RiemannianMdm {
        /// Fitted Riemannian MDM classifier.
        classifier: RiemannianMdmClassifier,
        /// Trace shrinkage regularization in `[0.0, 1.0)` for online SPD covariance estimation.
        cov_shrinkage: f64,
    },
}

/// Prediction emitted by [`StreamingBciPipeline`] whenever a full window hop completes.
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingBciPrediction {
    /// Total frames ingested up to this prediction.
    pub sample_index: usize,
    /// Predicted integer class label (`0` / `1` for binary LDA; class ID for Riemannian MDM).
    pub predicted_class: usize,
    /// Primary decision score (signed margin for LDA, negative minimum Riemannian distance for MDM).
    pub score: f64,
}

/// End-to-end real-time BCI sliding-window classification pipeline combining optional
/// causal Butterworth bandpass filtering, online spatial filtering, ring buffering,
/// and online LDA or Riemannian MDM classification.
#[derive(Debug, Clone)]
pub struct StreamingBciPipeline {
    bandpass_filters: Option<Vec<SosCascade>>,
    spatial_filter: Option<StreamingSpatialFilter>,
    buffer: MultiChannelRingBuffer,
    hop_samples: usize,
    frames_seen: usize,
    frames_since_emit: usize,
    backend: StreamingBciBackend,
}

impl StreamingBciPipeline {
    /// Builds a new real-time BCI pipeline.
    ///
    /// - `num_channels`: number of raw input channels
    /// - `sample_rate`: sampling rate in Hz
    /// - `bandpass_hz`: optional `(low_hz, high_hz)` causal 4th-order Butterworth bandpass applied per channel
    /// - `spatial_filter`: optional online spatial filter (CAR, Laplacian, or CSP projection)
    /// - `window_samples`: sliding classification window length in samples (`>= 8`)
    /// - `hop_samples`: stride between consecutive predictions (`>= 1`)
    /// - `backend`: fitted [`StreamingBciBackend`] (`LogVarLda` or `RiemannianMdm`)
    pub fn new(
        num_channels: usize,
        sample_rate: f64,
        bandpass_hz: Option<(f64, f64)>,
        spatial_filter: Option<StreamingSpatialFilter>,
        window_samples: usize,
        hop_samples: usize,
        backend: StreamingBciBackend,
    ) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if num_channels == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "num_channels",
                reason: "must be >= 1",
            });
        }
        if window_samples < 8 {
            return Err(BiosignalError::InvalidParameter {
                name: "window_samples",
                reason: "window_samples must be >= 8",
            });
        }
        if hop_samples == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "hop_samples",
                reason: "hop_samples must be >= 1",
            });
        }
        if let Some(ref sf) = spatial_filter {
            if sf.num_inputs() != num_channels {
                return Err(BiosignalError::LengthMismatch {
                    expected: sf.num_inputs(),
                    actual: num_channels,
                });
            }
        }
        let buf_channels = spatial_filter
            .as_ref()
            .map_or(num_channels, StreamingSpatialFilter::num_outputs);

        let bandpass_filters = if let Some((lo, hi)) = bandpass_hz {
            let mut filters = Vec::with_capacity(num_channels);
            for _ in 0..num_channels {
                filters.push(SosCascade::butterworth_bandpass(sample_rate, lo, hi, 2)?);
            }
            Some(filters)
        } else {
            None
        };

        Ok(Self {
            bandpass_filters,
            spatial_filter,
            buffer: MultiChannelRingBuffer::new(buf_channels, window_samples)?,
            hop_samples,
            frames_seen: 0,
            frames_since_emit: 0,
            backend,
        })
    }

    /// Pushes one synchronized raw multichannel frame and returns a [`StreamingBciPrediction`]
    /// whenever the sliding window is full and a hop completes.
    pub fn push_frame(&mut self, frame: &[f64]) -> Result<Option<StreamingBciPrediction>> {
        validate_finite(frame)?;

        // 1. Optional causal per-channel bandpass filtering
        let filtered: Vec<f64> = if let Some(ref mut filters) = self.bandpass_filters {
            if frame.len() != filters.len() {
                return Err(BiosignalError::LengthMismatch {
                    expected: filters.len(),
                    actual: frame.len(),
                });
            }
            let mut out = Vec::with_capacity(frame.len());
            for (flt, &x) in filters.iter_mut().zip(frame.iter()) {
                let y = flt.filter_slice(&[x])?;
                out.push(y[0]);
            }
            out
        } else {
            frame.to_vec()
        };

        // 2. Optional online spatial filtering
        let spatial = if let Some(ref sf) = self.spatial_filter {
            sf.process_frame(&filtered)?
        } else {
            filtered
        };

        // 3. Push into sliding window ring buffer
        self.buffer.push_frame(&spatial)?;
        self.frames_seen += 1;

        if !self.buffer.is_full() {
            return Ok(None);
        }

        self.frames_since_emit += 1;
        if self.frames_since_emit < self.hop_samples {
            return Ok(None);
        }
        self.frames_since_emit = 0;

        let rows = self.buffer.snapshot_rows();
        let pred = match &self.backend {
            StreamingBciBackend::LogVarLda(lda) => {
                // Compute log-normalized variance feature vector across components
                let mut vars = Vec::with_capacity(rows.len());
                for ch in &rows {
                    let n = ch.len() as f64;
                    let mean = ch.iter().sum::<f64>() / n;
                    let v = ch.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n;
                    vars.push(v.max(1e-12));
                }
                let total: f64 = vars.iter().sum::<f64>().max(1e-12);
                let feats: Vec<f64> = vars.iter().map(|&v| (v / total).ln()).collect();
                let score = lda.decision_function(&feats)?;
                StreamingBciPrediction {
                    sample_index: self.frames_seen,
                    predicted_class: usize::from(score >= 0.0),
                    score,
                }
            }
            StreamingBciBackend::RiemannianMdm {
                classifier,
                cov_shrinkage,
            } => {
                let cov = regularized_covariance(&rows, *cov_shrinkage)?;
                let dists = classifier.predict_distances(&cov)?;
                let (best_cls, best_dist) = dists
                    .into_iter()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                StreamingBciPrediction {
                    sample_index: self.frames_seen,
                    predicted_class: best_cls,
                    score: -best_dist,
                }
            }
        };

        Ok(Some(pred))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn multichannel_ring_buffer_and_spatial_filters_work_online() {
        let mut rb = MultiChannelRingBuffer::new(3, 4).unwrap();
        let car = StreamingSpatialFilter::car(3).unwrap();
        let lap = StreamingSpatialFilter::laplacian_from_neighbors(
            3,
            &[vec![1, 2], vec![0, 2], vec![0, 1]],
        )
        .unwrap();

        for t in 0..6 {
            let common = 10.0 + t as f64;
            let raw = [common + 1.0, common - 1.0, common];
            let y_car = car.process_frame(&raw).unwrap();
            assert!((y_car[0] - 1.0).abs() < 1e-12);
            assert!((y_car[1] + 1.0).abs() < 1e-12);
            assert!(y_car[2].abs() < 1e-12);

            let y_lap = lap.process_frame(&raw).unwrap();
            // For ch 0: (common+1) - 0.5*((common-1) + common) = 1.5
            assert!((y_lap[0] - 1.5).abs() < 1e-12);

            rb.push_frame(&y_car).unwrap();
        }
        assert!(rb.is_full());
        assert_eq!(rb.len(), 4);
        assert_eq!(rb.channel_snapshot(0).unwrap(), vec![1.0; 4]);
    }

    #[test]
    fn streaming_bci_riemannian_mdm_classifies_online_motor_imagery_stream() {
        let fs = 128.0;
        let win = 64;
        // Class 0: strong 10 Hz mu rhythm on ch 0, weak on ch 1
        // Class 1: weak 10 Hz mu rhythm on ch 0, strong on ch 1
        let make_trial = |c0_amp: f64, c1_amp: f64| -> Vec<Vec<f64>> {
            let mut ch0 = Vec::with_capacity(win);
            let mut ch1 = Vec::with_capacity(win);
            for i in 0..win {
                let t = i as f64 / fs;
                ch0.push(c0_amp * (TAU * 10.0 * t).sin() + 0.1 * (TAU * 22.0 * t).cos());
                ch1.push(c1_amp * (TAU * 10.0 * t).cos() + 0.1 * (TAU * 18.0 * t).sin());
            }
            vec![ch0, ch1]
        };

        let cov0a = regularized_covariance(&make_trial(3.0, 0.5), 0.05).unwrap();
        let cov0b = regularized_covariance(&make_trial(2.8, 0.6), 0.05).unwrap();
        let cov1a = regularized_covariance(&make_trial(0.5, 3.0), 0.05).unwrap();
        let cov1b = regularized_covariance(&make_trial(0.6, 2.8), 0.05).unwrap();

        let mdm = RiemannianMdmClassifier::fit(&[cov0a, cov0b, cov1a, cov1b], &[0, 0, 1, 1]).unwrap();
        let mut pipe = StreamingBciPipeline::new(
            2,
            fs,
            Some((6.0, 30.0)),
            None,
            win,
            32,
            StreamingBciBackend::RiemannianMdm {
                classifier: mdm,
                cov_shrinkage: 0.05,
            },
        )
        .unwrap();

        // Stream 128 frames of Class 1
        let mut preds = Vec::new();
        for i in 0..160 {
            let t = i as f64 / fs;
            let frame = [
                0.5 * (TAU * 10.0 * t).sin() + 0.05 * (TAU * 22.0 * t).cos(),
                3.0 * (TAU * 10.0 * t).cos() + 0.05 * (TAU * 18.0 * t).sin(),
            ];
            if let Some(p) = pipe.push_frame(&frame).unwrap() {
                preds.push(p);
            }
        }

        assert!(preds.len() >= 2);
        assert_eq!(preds.last().unwrap().predicted_class, 1);
    }
}
