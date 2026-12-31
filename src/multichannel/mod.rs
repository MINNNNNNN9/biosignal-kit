//! Synchronized multi-channel biomedical recording container, channel selection, re-referencing (CAR / reference / bipolar), and PCA/ICA decomposition.

pub mod csp;
pub mod dtf;
pub mod granger;
pub mod ica;
pub mod laplacian;
pub mod pca;
pub mod pdc;

pub use csp::{fit_csp, CspModel};
pub use dtf::{compute_dtf, DtfResult};
pub use granger::{granger_causality, GrangerResult};
pub use ica::{fast_ica, FastIcaConfig, FastIcaModel};
pub use laplacian::{
    surface_laplacian, surface_laplacian_from_coords, surface_laplacian_weighted,
};
pub use pca::{compute_pca, PcaModel};
pub use pdc::{compute_pdc, fit_mvar, MvarModel, PdcResult};

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_sample_rate, Signal};

/// A synchronized multi-channel recording where every channel shares the same sampling rate and sample count.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiChannelSignal {
    channels: Vec<Signal>,
    sample_rate: f64,
    num_samples: usize,
}

impl MultiChannelSignal {
    /// Builds a validated [`MultiChannelSignal`] from synchronized [`Signal`] channels.
    pub fn new(channels: Vec<Signal>) -> Result<Self> {
        if channels.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }

        let sample_rate = channels[0].sample_rate();
        let num_samples = channels[0].len();
        if num_samples == 0 {
            return Err(BiosignalError::EmptySignal);
        }

        for ch in channels.iter().skip(1) {
            if (ch.sample_rate() - sample_rate).abs() > 1e-9 {
                return Err(BiosignalError::InvalidParameter {
                    name: "sample_rate",
                    reason: "all channels in MultiChannelSignal must share the same sample rate",
                });
            }
            if ch.len() != num_samples {
                return Err(BiosignalError::LengthMismatch {
                    expected: num_samples,
                    actual: ch.len(),
                });
            }
        }

        Ok(Self {
            channels,
            sample_rate,
            num_samples,
        })
    }

    /// Convenience constructor from channel labels, raw sample rows, and a shared sampling rate (Hz).
    pub fn from_rows(
        labels: Vec<String>,
        rows: Vec<Vec<f64>>,
        sample_rate: f64,
    ) -> Result<Self> {
        validate_sample_rate(sample_rate)?;
        if labels.is_empty() || rows.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        if labels.len() != rows.len() {
            return Err(BiosignalError::LengthMismatch {
                expected: labels.len(),
                actual: rows.len(),
            });
        }

        let mut channels = Vec::with_capacity(rows.len());
        for (label, data) in labels.into_iter().zip(rows) {
            channels.push(Signal::new(data, sample_rate)?.with_label(label));
        }
        Self::new(channels)
    }

    /// Returns the number of channels.
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    /// Returns the synchronized sample count per channel.
    pub fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Returns the shared sampling rate in Hz.
    pub fn sample_rate(&self) -> f64 {
        self.sample_rate
    }

    /// Returns total recording duration in seconds.
    pub fn duration_secs(&self) -> f64 {
        self.num_samples as f64 / self.sample_rate
    }

    /// Returns all channels as a slice.
    pub fn channels(&self) -> &[Signal] {
        &self.channels
    }

    /// Returns a channel by zero-based index.
    pub fn channel(&self, index: usize) -> Option<&Signal> {
        self.channels.get(index)
    }

    /// Finds the first channel matching `label`.
    pub fn channel_by_label(&self, label: &str) -> Option<&Signal> {
        self.channels.iter().find(|ch| ch.label() == Some(label))
    }

    /// Returns the optional labels of all channels in order.
    pub fn labels(&self) -> Vec<Option<&str>> {
        self.channels.iter().map(Signal::label).collect()
    }

    /// Selects a subset of channels by index, preserving the requested order.
    pub fn select_indices(&self, indices: &[usize]) -> Result<Self> {
        if indices.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        let mut selected = Vec::with_capacity(indices.len());
        for &idx in indices {
            let ch = self.channels.get(idx).ok_or(BiosignalError::InvalidParameter {
                name: "indices",
                reason: "channel index out of bounds",
            })?;
            selected.push(ch.clone());
        }
        Self::new(selected)
    }

    /// Selects a subset of channels by exact label, preserving the requested order.
    pub fn select_labels(&self, labels: &[&str]) -> Result<Self> {
        if labels.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        let mut selected = Vec::with_capacity(labels.len());
        for &name in labels {
            let ch = self
                .channel_by_label(name)
                .ok_or(BiosignalError::InvalidParameter {
                    name: "labels",
                    reason: "requested channel label not found",
                })?;
            selected.push(ch.clone());
        }
        Self::new(selected)
    }

    /// Applies Common Average Reference (CAR) re-referencing across all channels.
    ///
    /// At each sample index `t`, subtracts the instantaneous mean across all channels
    /// so that the cross-channel sum at every sample is zero.
    pub fn common_average_reference(&self) -> Result<Self> {
        let c = self.channels.len() as f64;
        let mut mean_trace = vec![0.0; self.num_samples];

        for ch in &self.channels {
            for (acc, &val) in mean_trace.iter_mut().zip(ch.samples().iter()) {
                *acc += val;
            }
        }
        for acc in &mut mean_trace {
            *acc /= c;
        }

        let mut out = Vec::with_capacity(self.channels.len());
        for ch in &self.channels {
            let samples: Vec<f64> = ch
                .samples()
                .iter()
                .zip(mean_trace.iter())
                .map(|(&x, &m)| x - m)
                .collect();
            let mut sig = Signal::new(samples, self.sample_rate)?;
            if let Some(lbl) = ch.label() {
                sig = sig.with_label(lbl);
            }
            if let Some(unit) = ch.unit() {
                sig = sig.with_unit(unit);
            }
            out.push(sig);
        }

        Self::new(out)
    }

    /// Re-references every channel against a single named reference channel (`ch - ref`).
    pub fn rereference_to_channel(&self, ref_label: &str) -> Result<Self> {
        let ref_ch = self
            .channel_by_label(ref_label)
            .ok_or(BiosignalError::InvalidParameter {
                name: "ref_label",
                reason: "reference channel label not found",
            })?;

        let mut out = Vec::with_capacity(self.channels.len());
        for ch in &self.channels {
            let samples: Vec<f64> = ch
                .samples()
                .iter()
                .zip(ref_ch.samples().iter())
                .map(|(&x, &r)| x - r)
                .collect();
            let mut sig = Signal::new(samples, self.sample_rate)?;
            if let Some(lbl) = ch.label() {
                sig = sig.with_label(lbl);
            }
            if let Some(unit) = ch.unit() {
                sig = sig.with_unit(unit);
            }
            out.push(sig);
        }

        Self::new(out)
    }

    /// Computes a bipolar derivation (`anode - cathode`) with the specified output label.
    pub fn bipolar_derivation(
        &self,
        anode_label: &str,
        cathode_label: &str,
        out_label: impl Into<String>,
    ) -> Result<Signal> {
        let anode = self
            .channel_by_label(anode_label)
            .ok_or(BiosignalError::InvalidParameter {
                name: "anode_label",
                reason: "anode channel label not found",
            })?;
        let cathode = self
            .channel_by_label(cathode_label)
            .ok_or(BiosignalError::InvalidParameter {
                name: "cathode_label",
                reason: "cathode channel label not found",
            })?;

        let diff: Vec<f64> = anode
            .samples()
            .iter()
            .zip(cathode.samples().iter())
            .map(|(&a, &c)| a - c)
            .collect();

        let mut sig = Signal::new(diff, self.sample_rate)?.with_label(out_label);
        if let Some(unit) = anode.unit() {
            sig = sig.with_unit(unit);
        }
        Ok(sig)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_removes_common_mode_interference_and_sums_to_zero() {
        let common = [10.0, -5.0, 8.0, 2.0];
        let ch1: Vec<f64> = common.iter().zip([1.0, 2.0, -1.0, 0.5]).map(|(c, s)| c + s).collect();
        let ch2: Vec<f64> = common.iter().zip([-1.0, 0.0, 2.0, -0.5]).map(|(c, s)| c + s).collect();
        let ch3: Vec<f64> = common.iter().zip([0.0, -2.0, -1.0, 0.0]).map(|(c, s)| c + s).collect();

        let rec = MultiChannelSignal::from_rows(
            vec!["Fp1".into(), "Fp2".into(), "Cz".into()],
            vec![ch1, ch2, ch3],
            256.0,
        )
        .unwrap();

        let car = rec.common_average_reference().unwrap();
        assert_eq!(car.num_channels(), 3);
        assert_eq!(car.num_samples(), 4);

        // Sum across channels at each time step must be 0
        for t in 0..4 {
            let sum: f64 = car.channels().iter().map(|ch| ch.samples()[t]).sum();
            assert!(sum.abs() < 1e-12);
        }
        // True zero-mean signals are recovered exactly
        assert!((car.channel_by_label("Fp1").unwrap().samples()[0] - 1.0).abs() < 1e-12);
        assert!((car.channel_by_label("Fp2").unwrap().samples()[2] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn channel_selection_and_bipolar_derivation_work() {
        let rec = MultiChannelSignal::from_rows(
            vec!["F3".into(), "C3".into(), "O1".into()],
            vec![
                vec![5.0, 6.0, 7.0],
                vec![2.0, 3.0, 4.0],
                vec![1.0, 1.0, 1.0],
            ],
            128.0,
        )
        .unwrap();

        let sub = rec.select_labels(&["O1", "F3"]).unwrap();
        assert_eq!(sub.labels(), vec![Some("O1"), Some("F3")]);

        let bip = rec.bipolar_derivation("F3", "C3", "F3-C3").unwrap();
        assert_eq!(bip.label(), Some("F3-C3"));
        assert_eq!(bip.samples(), &[3.0, 3.0, 3.0]);

        let reref = rec.rereference_to_channel("O1").unwrap();
        assert_eq!(reref.channel_by_label("O1").unwrap().samples(), &[0.0, 0.0, 0.0]);
        assert_eq!(reref.channel_by_label("F3").unwrap().samples(), &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn rejects_mismatched_lengths_or_sample_rates() {
        let s1 = Signal::new(vec![1.0, 2.0], 100.0).unwrap();
        let s2 = Signal::new(vec![1.0], 100.0).unwrap();
        let s3 = Signal::new(vec![1.0, 2.0], 200.0).unwrap();

        assert!(MultiChannelSignal::new(vec![s1.clone(), s2]).is_err());
        assert!(MultiChannelSignal::new(vec![s1, s3]).is_err());
    }
}
