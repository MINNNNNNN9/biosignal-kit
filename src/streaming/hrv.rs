//! Real-time sliding-window HRV tracker backed by a fixed-capacity ring buffer.

use crate::error::{BiosignalError, Result};
use crate::streaming::RingBuffer;

/// Configuration for [`StreamingHrvTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingHrvConfig {
    /// Number of most recent valid RR intervals retained in the sliding window (`>= 2`).
    pub window_beats: usize,
    /// Minimum physiologically plausible RR interval in milliseconds (default `300.0` ms = 200 bpm).
    pub min_rr_ms: f64,
    /// Maximum physiologically plausible RR interval in milliseconds (default `2000.0` ms = 30 bpm).
    pub max_rr_ms: f64,
}

impl Default for StreamingHrvConfig {
    fn default() -> Self {
        Self {
            window_beats: 60,
            min_rr_ms: 300.0,
            max_rr_ms: 2000.0,
        }
    }
}

/// Real-time HRV metrics computed over the current sliding window of valid RR intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingHrvSnapshot {
    /// Number of valid RR intervals currently in the sliding window.
    pub beat_count: usize,
    /// Mean RR interval in milliseconds.
    pub mean_rr_ms: f64,
    /// Mean heart rate in beats per minute (`60_000 / mean_rr_ms`).
    pub mean_hr_bpm: f64,
    /// Standard deviation of NN intervals (SDNN, unbiased `ddof = 1`) in ms.
    pub sdnn_ms: f64,
    /// Root mean square of successive RR differences (RMSSD) in ms.
    pub rmssd_ms: f64,
    /// Percentage (`0.0..=100.0`) of successive RR differences strictly exceeding 50 ms.
    pub pnn50: f64,
    /// Poincaré short-term variability (`SD1`) in ms.
    pub sd1_ms: f64,
    /// Poincaré long-term variability (`SD2`) in ms.
    pub sd2_ms: f64,
}

/// Online sliding-window HRV tracker accepting RR intervals (ms) or R-peak sample indices.
#[derive(Debug, Clone)]
pub struct StreamingHrvTracker {
    config: StreamingHrvConfig,
    rr_window: RingBuffer<f64>,
    last_r_peak_sample: Option<usize>,
    rejected_count: usize,
}

impl StreamingHrvTracker {
    /// Creates a new streaming HRV tracker with the given configuration.
    pub fn new(config: StreamingHrvConfig) -> Result<Self> {
        if config.window_beats < 2 {
            return Err(BiosignalError::InvalidParameter {
                name: "window_beats",
                reason: "must be >= 2",
            });
        }
        if !config.min_rr_ms.is_finite()
            || !config.max_rr_ms.is_finite()
            || config.min_rr_ms <= 0.0
            || config.min_rr_ms >= config.max_rr_ms
        {
            return Err(BiosignalError::InvalidParameter {
                name: "rr_bounds",
                reason: "must satisfy 0.0 < min_rr_ms < max_rr_ms",
            });
        }
        Ok(Self {
            config,
            rr_window: RingBuffer::new(config.window_beats)?,
            last_r_peak_sample: None,
            rejected_count: 0,
        })
    }

    /// Resets the internal RR buffer, last R-peak state, and rejection counter.
    pub fn reset(&mut self) {
        self.rr_window.clear();
        self.last_r_peak_sample = None;
        self.rejected_count = 0;
    }

    /// Number of RR intervals rejected for falling outside `[min_rr_ms, max_rr_ms]`.
    pub fn rejected_count(&self) -> usize {
        self.rejected_count
    }

    /// Pushes a single RR interval in milliseconds.
    ///
    /// Out-of-range intervals are counted as rejected and do not enter the sliding window.
    /// Returns the updated [`StreamingHrvSnapshot`] when at least 2 valid intervals are buffered.
    pub fn push_rr_ms(&mut self, rr_ms: f64) -> Result<Option<StreamingHrvSnapshot>> {
        if !rr_ms.is_finite() {
            return Err(BiosignalError::NonFiniteSample {
                index: self.rr_window.len(),
            });
        }
        if rr_ms < self.config.min_rr_ms || rr_ms > self.config.max_rr_ms {
            self.rejected_count += 1;
            return Ok(self.snapshot());
        }
        self.rr_window.push(rr_ms);
        Ok(self.snapshot())
    }

    /// Feeds a newly detected R-peak sample index (e.g., from [`crate::streaming::StreamingRPeakDetector`])
    /// and updates the RR window using `sample_rate`.
    pub fn push_r_peak_sample(
        &mut self,
        sample_index: usize,
        sample_rate: f64,
    ) -> Result<Option<StreamingHrvSnapshot>> {
        if !sample_rate.is_finite() || sample_rate <= 0.0 {
            return Err(BiosignalError::InvalidSampleRate(sample_rate));
        }
        if let Some(prev) = self.last_r_peak_sample {
            if sample_index <= prev {
                return Err(BiosignalError::InvalidParameter {
                    name: "sample_index",
                    reason: "R-peak sample indices must be strictly increasing",
                });
            }
            let rr_ms = (sample_index - prev) as f64 / sample_rate * 1000.0;
            self.last_r_peak_sample = Some(sample_index);
            return self.push_rr_ms(rr_ms);
        }
        self.last_r_peak_sample = Some(sample_index);
        Ok(self.snapshot())
    }

    /// Computes the current HRV snapshot over the buffered RR window (`None` if fewer than 2 beats).
    pub fn snapshot(&self) -> Option<StreamingHrvSnapshot> {
        let n = self.rr_window.len();
        if n < 2 {
            return None;
        }
        let rr = self.rr_window.to_vec();
        let mean_rr_ms = rr.iter().copied().sum::<f64>() / n as f64;
        let mean_hr_bpm = 60_000.0 / mean_rr_ms;

        let var_rr = rr.iter().map(|&x| (x - mean_rr_ms).powi(2)).sum::<f64>() / (n - 1) as f64;
        let sdnn_ms = var_rr.sqrt();

        let diffs: Vec<f64> = rr.windows(2).map(|w| w[1] - w[0]).collect();
        let n_d = diffs.len() as f64;
        let rmssd_ms = (diffs.iter().map(|&d| d * d).sum::<f64>() / n_d).sqrt();
        let nn50 = diffs.iter().filter(|&&d| d.abs() > 50.0).count();
        let pnn50 = (nn50 as f64 / n_d) * 100.0;

        // Standard Poincaré SD1/SD2 from SDSD and SDNN
        let mean_d = diffs.iter().copied().sum::<f64>() / n_d;
        let var_d = if diffs.len() >= 2 {
            diffs.iter().map(|&d| (d - mean_d).powi(2)).sum::<f64>() / (diffs.len() - 1) as f64
        } else {
            0.0
        };
        let sd1_ms = (0.5 * var_d).sqrt();
        let sd2_sq = (2.0 * var_rr - 0.5 * var_d).max(0.0);
        let sd2_ms = sd2_sq.sqrt();

        Some(StreamingHrvSnapshot {
            beat_count: n,
            mean_rr_ms,
            mean_hr_bpm,
            sdnn_ms,
            rmssd_ms,
            pnn50,
            sd1_ms,
            sd2_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_sliding_window_hrv_and_rejects_non_physiological_rr() {
        let mut tracker = StreamingHrvTracker::new(StreamingHrvConfig {
            window_beats: 5,
            min_rr_ms: 300.0,
            max_rr_ms: 2000.0,
        })
        .unwrap();

        assert!(tracker.push_rr_ms(800.0).unwrap().is_none());
        let snap1 = tracker.push_rr_ms(860.0).unwrap().unwrap();
        assert_eq!(snap1.beat_count, 2);
        assert!((snap1.mean_rr_ms - 830.0).abs() < 1e-9);
        assert!((snap1.rmssd_ms - 60.0).abs() < 1e-9);
        assert!((snap1.pnn50 - 100.0).abs() < 1e-9);

        // Outlier should be rejected without polluting window
        let snap_after_outlier = tracker.push_rr_ms(120.0).unwrap().unwrap();
        assert_eq!(tracker.rejected_count(), 1);
        assert_eq!(snap_after_outlier.beat_count, 2);

        // Fill window with constant 1000 ms beats -> old beats evicted
        for _ in 0..5 {
            tracker.push_rr_ms(1000.0).unwrap();
        }
        let steady = tracker.snapshot().unwrap();
        assert_eq!(steady.beat_count, 5);
        assert!((steady.mean_hr_bpm - 60.0).abs() < 1e-9);
        assert!(steady.sdnn_ms < 1e-12);
        assert!(steady.rmssd_ms < 1e-12);
    }

    #[test]
    fn accepts_r_peak_sample_stream() {
        let mut tracker = StreamingHrvTracker::new(StreamingHrvConfig::default()).unwrap();
        let fs = 250.0;
        // 75 bpm = 800 ms = 200 samples per beat
        assert!(tracker.push_r_peak_sample(200, fs).unwrap().is_none());
        assert!(tracker.push_r_peak_sample(400, fs).unwrap().is_none());
        let snap = tracker.push_r_peak_sample(600, fs).unwrap().unwrap();
        assert!((snap.mean_hr_bpm - 75.0).abs() < 1e-9);
    }
}
