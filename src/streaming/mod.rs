//! Real-time streaming primitives: fixed-capacity ring buffer, online Welford statistics,
//! sliding-window statistics, sample-by-sample ECG R-peak detection, and real-time HRV tracking.

pub mod hrv;
pub mod multichannel;
pub mod rpeak;

pub use hrv::{StreamingHrvConfig, StreamingHrvSnapshot, StreamingHrvTracker};
pub use multichannel::{
    regularized_covariance, MultiChannelRingBuffer, StreamingBciBackend, StreamingBciPipeline,
    StreamingBciPrediction, StreamingSpatialFilter,
};
pub use rpeak::{RPeakEvent, StreamingRPeakConfig, StreamingRPeakDetector};

use crate::error::{BiosignalError, Result};

/// Fixed-capacity circular buffer that overwrites the oldest element when full.
#[derive(Debug, Clone, PartialEq)]
pub struct RingBuffer<T> {
    data: Vec<T>,
    capacity: usize,
    head: usize,
}

impl<T> RingBuffer<T> {
    /// Creates an empty ring buffer with the specified positive `capacity`.
    pub fn new(capacity: usize) -> Result<Self> {
        if capacity == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "capacity",
                reason: "ring buffer capacity must be >= 1",
            });
        }
        Ok(Self {
            data: Vec::with_capacity(capacity),
            capacity,
            head: 0,
        })
    }

    /// Appends a value, returning the evicted oldest value if the buffer was already full.
    pub fn push(&mut self, value: T) -> Option<T> {
        if self.data.len() < self.capacity {
            self.data.push(value);
            None
        } else {
            let evicted = std::mem::replace(&mut self.data[self.head], value);
            self.head = (self.head + 1) % self.capacity;
            Some(evicted)
        }
    }

    /// Returns the current number of stored elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns the maximum capacity of the buffer.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns `true` if no elements are stored.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns `true` if the buffer has reached full capacity.
    pub fn is_full(&self) -> bool {
        self.data.len() == self.capacity
    }

    /// Removes all elements from the buffer without changing its capacity.
    pub fn clear(&mut self) {
        self.data.clear();
        self.head = 0;
    }

    /// Returns a reference to the element at logical chronological `index` (`0` = oldest).
    pub fn get(&self, index: usize) -> Option<&T> {
        if index >= self.data.len() {
            return None;
        }
        let physical = if self.data.len() < self.capacity {
            index
        } else {
            (self.head + index) % self.capacity
        };
        Some(&self.data[physical])
    }

    /// Returns a reference to the oldest element in the buffer.
    pub fn oldest(&self) -> Option<&T> {
        self.get(0)
    }

    /// Returns a reference to the most recently pushed element.
    pub fn latest(&self) -> Option<&T> {
        if self.data.is_empty() {
            None
        } else {
            self.get(self.data.len() - 1)
        }
    }

    /// Iterates over stored elements in chronological order (oldest to newest).
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        (0..self.data.len()).filter_map(move |i| self.get(i))
    }
}

impl<T: Clone> RingBuffer<T> {
    /// Copies the buffer contents into a newly allocated chronological `Vec<T>`.
    pub fn to_vec(&self) -> Vec<T> {
        self.iter().cloned().collect()
    }
}

/// Online single-pass Welford running statistics (mean, variance, std dev, min, max).
#[derive(Debug, Clone, PartialEq)]
pub struct RunningStats {
    count: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl Default for RunningStats {
    fn default() -> Self {
        Self::new()
    }
}

impl RunningStats {
    /// Creates an empty running statistics accumulator.
    pub fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Incorporates a single finite sample into the running statistics.
    pub fn push(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(BiosignalError::NonFiniteSample {
                index: self.count as usize,
            });
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        Ok(())
    }

    /// Merges another [`RunningStats`] accumulator into `self` using Chan's parallel formula.
    pub fn merge(&mut self, other: &Self) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other.clone();
            return;
        }
        let n_a = self.count as f64;
        let n_b = other.count as f64;
        let total = n_a + n_b;
        let delta = other.mean - self.mean;

        self.mean += delta * (n_b / total);
        self.m2 += other.m2 + delta * delta * (n_a * n_b / total);
        self.count += other.count;
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    /// Resets the accumulator to empty state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Number of samples observed.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Running arithmetic mean (`None` if no samples observed).
    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then_some(self.mean)
    }

    /// Unbiased sample variance (`ddof = 1`, `None` if fewer than 2 samples).
    pub fn variance(&self) -> Option<f64> {
        (self.count >= 2).then_some(self.m2 / (self.count - 1) as f64)
    }

    /// Population variance (`ddof = 0`, `None` if empty).
    pub fn population_variance(&self) -> Option<f64> {
        (self.count >= 1).then_some(self.m2 / self.count as f64)
    }

    /// Unbiased sample standard deviation (`ddof = 1`, `None` if fewer than 2 samples).
    pub fn std_dev(&self) -> Option<f64> {
        self.variance().map(f64::sqrt)
    }

    /// Minimum observed value (`None` if empty).
    pub fn min(&self) -> Option<f64> {
        (self.count > 0).then_some(self.min)
    }

    /// Maximum observed value (`None` if empty).
    pub fn max(&self) -> Option<f64> {
        (self.count > 0).then_some(self.max)
    }
}

/// Fixed-window streaming statistics over the most recent `N` finite samples.
#[derive(Debug, Clone)]
pub struct SlidingWindowStats {
    ring: RingBuffer<f64>,
}

impl SlidingWindowStats {
    /// Creates a sliding-window statistics tracker with the given window length.
    pub fn new(window_len: usize) -> Result<Self> {
        Ok(Self {
            ring: RingBuffer::new(window_len)?,
        })
    }

    /// Pushes a new finite sample into the sliding window.
    pub fn push(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(BiosignalError::NonFiniteSample {
                index: self.ring.len(),
            });
        }
        self.ring.push(value);
        Ok(())
    }

    /// Number of samples currently in the window.
    pub fn len(&self) -> usize {
        self.ring.len()
    }

    /// Returns `true` if the window is empty.
    pub fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Returns `true` if the window has reached its configured length.
    pub fn is_full(&self) -> bool {
        self.ring.is_full()
    }

    /// Mean of samples currently in the window.
    pub fn mean(&self) -> Option<f64> {
        if self.ring.is_empty() {
            return None;
        }
        let sum: f64 = self.ring.iter().copied().sum();
        Some(sum / self.ring.len() as f64)
    }

    /// Root-mean-square (RMS) of samples currently in the window.
    pub fn rms(&self) -> Option<f64> {
        if self.ring.is_empty() {
            return None;
        }
        let sq: f64 = self.ring.iter().map(|&x| x * x).sum();
        Some((sq / self.ring.len() as f64).sqrt())
    }

    /// Sample standard deviation (`ddof = 1`) of samples currently in the window.
    pub fn std_dev(&self) -> Option<f64> {
        if self.ring.len() < 2 {
            return None;
        }
        let m = self.mean()?;
        let ss: f64 = self.ring.iter().map(|&x| (x - m).powi(2)).sum();
        Some((ss / (self.ring.len() - 1) as f64).sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::{mean, std_dev};

    #[test]
    fn ring_buffer_evicts_oldest_in_fifo_order() {
        let mut rb = RingBuffer::new(3).unwrap();
        assert!(rb.is_empty());
        assert_eq!(rb.push(10), None);
        assert_eq!(rb.push(20), None);
        assert_eq!(rb.push(30), None);
        assert!(rb.is_full());
        assert_eq!(rb.push(40), Some(10));
        assert_eq!(rb.push(50), Some(20));

        assert_eq!(rb.to_vec(), vec![30, 40, 50]);
        assert_eq!(rb.oldest(), Some(&30));
        assert_eq!(rb.latest(), Some(&50));
        assert_eq!(rb.get(1), Some(&40));
        assert_eq!(rb.get(3), None);
    }

    #[test]
    fn running_stats_matches_batch_and_parallel_merge() {
        let data = [1.5, -2.0, 4.25, 0.75, 3.0, -0.5, 2.25, 1.0];
        let mut full = RunningStats::new();
        for &x in &data {
            full.push(x).unwrap();
        }
        assert_eq!(full.count(), 8);
        assert!((full.mean().unwrap() - mean(&data).unwrap()).abs() < 1e-12);
        assert!((full.std_dev().unwrap() - std_dev(&data).unwrap()).abs() < 1e-12);
        assert_eq!(full.min(), Some(-2.0));
        assert_eq!(full.max(), Some(4.25));

        let mut left = RunningStats::new();
        for &x in &data[..3] {
            left.push(x).unwrap();
        }
        let mut right = RunningStats::new();
        for &x in &data[3..] {
            right.push(x).unwrap();
        }
        left.merge(&right);
        assert!((left.mean().unwrap() - full.mean().unwrap()).abs() < 1e-12);
        assert!((left.variance().unwrap() - full.variance().unwrap()).abs() < 1e-12);
        assert_eq!(left.min(), full.min());
        assert_eq!(left.max(), full.max());
    }

    #[test]
    fn sliding_window_stats_tracks_latest_window() {
        let mut sw = SlidingWindowStats::new(4).unwrap();
        for x in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
            sw.push(x).unwrap();
        }
        assert!(sw.is_full());
        // Window holds [3.0, 4.0, 5.0, 6.0]
        assert!((sw.mean().unwrap() - 4.5).abs() < 1e-12);
        let expected_rms = ((9.0_f64 + 16.0 + 25.0 + 36.0) / 4.0).sqrt();
        assert!((sw.rms().unwrap() - expected_rms).abs() < 1e-12);
        assert!(sw.push(f64::NAN).is_err());
        assert!(RingBuffer::<f64>::new(0).is_err());
    }
}
