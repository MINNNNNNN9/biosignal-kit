//! Electroencephalogram (EEG) and sleep-staging analysis primitives.

pub mod bands;

pub use bands::{compute_eeg_bandpowers, EegBandpowers};
