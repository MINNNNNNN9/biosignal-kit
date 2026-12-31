//! Real-time sample-by-sample streaming ECG R-peak detector based on causal
//! Pan-Tompkins band-pass filtering, moving-window integration, and adaptive thresholding.

use crate::error::{BiosignalError, Result};
use crate::filter::Biquad;
use crate::signal::validate_sample_rate;
use crate::streaming::SlidingWindowStats;

/// Configuration for [`StreamingRPeakDetector`].
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingRPeakConfig {
    /// Lower band-pass cutoff in Hz (default `5.0`).
    pub low_cut_hz: f64,
    /// Upper band-pass cutoff in Hz (default `15.0`).
    pub high_cut_hz: f64,
    /// Moving-window integration duration in seconds (default `0.150`).
    pub integration_window_sec: f64,
    /// Physiological refractory period in seconds (default `0.220`).
    pub refractory_sec: f64,
    /// Adaptive threshold mixing ratio in `(0, 1)` (`npki + ratio * (spki - npki)`, default `0.25`).
    pub threshold_ratio: f64,
}

impl Default for StreamingRPeakConfig {
    fn default() -> Self {
        Self {
            low_cut_hz: 5.0,
            high_cut_hz: 15.0,
            integration_window_sec: 0.150,
            refractory_sec: 0.220,
            threshold_ratio: 0.25,
        }
    }
}

/// Event emitted when the streaming detector confirms a QRS complex / R-peak.
#[derive(Debug, Clone, PartialEq)]
pub struct RPeakEvent {
    /// Global 0-based sample index of the detected moving-window peak.
    pub sample_index: usize,
    /// Moving-window integrated energy at the peak.
    pub mwi_value: f64,
    /// Inter-beat RR interval in milliseconds since the previous detected peak (`None` on first beat).
    pub rr_ms: Option<f64>,
    /// Instantaneous heart rate in BPM (`60_000 / rr_ms`, `None` on first beat).
    pub instantaneous_bpm: Option<f64>,
}

/// Causal, sample-by-sample streaming ECG R-peak detector with adaptive signal/noise thresholds.
#[derive(Debug, Clone)]
pub struct StreamingRPeakDetector {
    sample_rate: f64,
    config: StreamingRPeakConfig,
    hp: Biquad,
    lp: Biquad,
    prev_bp: [f64; 4],
    mwi: SlidingWindowStats,
    prev_mwi_2: f64,
    prev_mwi_1: f64,
    spki: f64,
    npki: f64,
    warmup_max: f64,
    warmup_sum: f64,
    initialized_peak: bool,
    refractory_samples: usize,
    warmup_samples: usize,
    sample_count: usize,
    last_peak_index: Option<usize>,
    last_bpm: Option<f64>,
}

impl StreamingRPeakDetector {
    /// Creates a new streaming R-peak detector for the given `sample_rate` (Hz) and `config`.
    pub fn new(sample_rate: f64, config: StreamingRPeakConfig) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if sample_rate < 50.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "sample_rate",
                reason: "streaming R-peak detection requires sample_rate >= 50.0 Hz",
            });
        }
        if !config.low_cut_hz.is_finite()
            || !config.high_cut_hz.is_finite()
            || config.low_cut_hz <= 0.0
            || config.high_cut_hz <= config.low_cut_hz
            || config.high_cut_hz >= 0.5 * sample_rate
        {
            return Err(BiosignalError::InvalidParameter {
                name: "bandpass",
                reason: "require 0 < low_cut_hz < high_cut_hz < Nyquist",
            });
        }
        if !config.integration_window_sec.is_finite() || config.integration_window_sec <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "integration_window_sec",
                reason: "must be finite and > 0.0",
            });
        }
        if !config.refractory_sec.is_finite() || config.refractory_sec <= 0.0 {
            return Err(BiosignalError::InvalidParameter {
                name: "refractory_sec",
                reason: "must be finite and > 0.0",
            });
        }
        if !config.threshold_ratio.is_finite()
            || config.threshold_ratio <= 0.0
            || config.threshold_ratio >= 1.0
        {
            return Err(BiosignalError::InvalidParameter {
                name: "threshold_ratio",
                reason: "must be in (0.0, 1.0)",
            });
        }

        let q = std::f64::consts::FRAC_1_SQRT_2;
        let hp = Biquad::highpass(sample_rate, config.low_cut_hz, q)?;
        let lp = Biquad::lowpass(sample_rate, config.high_cut_hz, q)?;
        let win_len = ((config.integration_window_sec * sample_rate).round() as usize).max(2);
        let refractory_samples = ((config.refractory_sec * sample_rate).round() as usize).max(1);
        // 1.0-second learning window to calibrate initial signal/noise energy thresholds.
        let warmup_samples = ((1.0 * sample_rate).round() as usize).max(win_len);

        Ok(Self {
            sample_rate,
            config,
            hp,
            lp,
            prev_bp: [0.0; 4],
            mwi: SlidingWindowStats::new(win_len)?,
            prev_mwi_2: 0.0,
            prev_mwi_1: 0.0,
            spki: 0.0,
            npki: 0.0,
            warmup_max: 0.0,
            warmup_sum: 0.0,
            initialized_peak: false,
            refractory_samples,
            warmup_samples,
            sample_count: 0,
            last_peak_index: None,
            last_bpm: None,
        })
    }

    /// Resets filter states, adaptive thresholds, and sample counters.
    pub fn reset(&mut self) {
        self.hp.reset();
        self.lp.reset();
        self.prev_bp = [0.0; 4];
        let win_len = ((self.config.integration_window_sec * self.sample_rate).round() as usize).max(2);
        self.mwi = SlidingWindowStats::new(win_len).expect("valid window length");
        self.prev_mwi_2 = 0.0;
        self.prev_mwi_1 = 0.0;
        self.spki = 0.0;
        self.npki = 0.0;
        self.warmup_max = 0.0;
        self.warmup_sum = 0.0;
        self.initialized_peak = false;
        self.sample_count = 0;
        self.last_peak_index = None;
        self.last_bpm = None;
    }

    /// Returns the total number of samples processed so far.
    pub fn total_samples(&self) -> usize {
        self.sample_count
    }

    /// Returns the most recent instantaneous heart rate estimate in BPM.
    pub fn last_bpm(&self) -> Option<f64> {
        self.last_bpm
    }

    /// Processes a single incoming ECG sample and emits an [`RPeakEvent`] when a QRS peak is confirmed.
    pub fn push_sample(&mut self, sample: f64) -> Result<Option<RPeakEvent>> {
        if !sample.is_finite() {
            return Err(BiosignalError::NonFiniteSample {
                index: self.sample_count,
            });
        }

        // 1. Causal band-pass filter (5..15 Hz).
        let bp = self.lp.process_sample(self.hp.process_sample(sample));

        // 2. Causal 5-point derivative approximation: (-x[n-4] - 2x[n-3] + 2x[n-1] + x[n]) / 8
        let deriv =
            (bp + 2.0 * self.prev_bp[0] - 2.0 * self.prev_bp[2] - self.prev_bp[3]) * 0.125;
        self.prev_bp[3] = self.prev_bp[2];
        self.prev_bp[2] = self.prev_bp[1];
        self.prev_bp[1] = self.prev_bp[0];
        self.prev_bp[0] = bp;

        // 3. Squaring and moving-window integration.
        let sq = deriv * deriv;
        self.mwi.push(sq)?;
        let curr_mwi = self.mwi.mean().unwrap_or(0.0);

        let idx = self.sample_count;
        self.sample_count += 1;

        let mut event = None;

        if !self.initialized_peak {
            if curr_mwi > self.warmup_max {
                self.warmup_max = curr_mwi;
            }
            self.warmup_sum += curr_mwi;
            if idx + 1 >= self.warmup_samples {
                self.spki = self.warmup_max;
                self.npki = (self.warmup_sum / self.warmup_samples as f64) * 0.5;
                self.initialized_peak = true;
            }
        } else if self.prev_mwi_1 > 0.0
            && self.prev_mwi_1 >= self.prev_mwi_2
            && self.prev_mwi_1 > curr_mwi
        {
            let peak_val = self.prev_mwi_1;
            let peak_idx = idx - 1;
            let outside_refractory = self
                .last_peak_index
                .is_none_or(|last| peak_idx.saturating_sub(last) >= self.refractory_samples);
            let threshold = self.npki + self.config.threshold_ratio * (self.spki - self.npki);

            if peak_val >= threshold && outside_refractory {
                self.spki = 0.125 * peak_val + 0.875 * self.spki;
                let rr_ms = self
                    .last_peak_index
                    .map(|last| (peak_idx - last) as f64 * 1000.0 / self.sample_rate);
                let instantaneous_bpm = rr_ms.map(|rr| 60_000.0 / rr);
                self.last_peak_index = Some(peak_idx);
                if instantaneous_bpm.is_some() {
                    self.last_bpm = instantaneous_bpm;
                }
                event = Some(RPeakEvent {
                    sample_index: peak_idx,
                    mwi_value: peak_val,
                    rr_ms,
                    instantaneous_bpm,
                });
            } else {
                self.npki = 0.125 * peak_val + 0.875 * self.npki;
            }
        }

        self.prev_mwi_2 = self.prev_mwi_1;
        self.prev_mwi_1 = curr_mwi;

        Ok(event)
    }

    /// Convenience helper to feed a slice of samples and collect all emitted [`RPeakEvent`]s.
    pub fn process_chunk(&mut self, samples: &[f64]) -> Result<Vec<RPeakEvent>> {
        let mut events = Vec::new();
        for &s in samples {
            if let Some(ev) = self.push_sample(s)? {
                events.push(ev);
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    #[test]
    fn tracks_synthetic_ecg_heart_rate_sample_by_sample() {
        let ecg = generate_ecg(&EcgConfig {
            heart_rate_bpm: 75.0,
            duration_secs: 12.0,
            sample_rate: 250.0,
            noise_std: 0.02,
            baseline_wander_amp: 0.05,
            seed: 2026,
            ..EcgConfig::default()
        })
        .unwrap();

        let mut det =
            StreamingRPeakDetector::new(ecg.signal.sample_rate(), StreamingRPeakConfig::default())
                .unwrap();
        let events = det.process_chunk(ecg.signal.samples()).unwrap();

        assert!(
            events.len() >= 12 && events.len() <= 17,
            "expected ~14-15 beats in 12s at 75 BPM, got {}",
            events.len()
        );
        let bpms: Vec<f64> = events.iter().filter_map(|e| e.instantaneous_bpm).collect();
        let mean_bpm = bpms.iter().sum::<f64>() / bpms.len() as f64;
        assert!(
            (mean_bpm - 75.0).abs() < 3.0,
            "expected mean BPM ~75, got {mean_bpm}"
        );
        assert!(det.last_bpm().is_some());
    }

    #[test]
    fn rejects_low_sample_rate_and_nan_input() {
        assert!(StreamingRPeakDetector::new(20.0, StreamingRPeakConfig::default()).is_err());
        let mut det =
            StreamingRPeakDetector::new(250.0, StreamingRPeakConfig::default()).unwrap();
        assert!(det.push_sample(f64::NAN).is_err());
    }
}
