//! Electroencephalogram (EEG) and sleep-staging analysis primitives.

pub mod bands;
pub mod hjorth;

pub use bands::{compute_eeg_bandpowers, EegBandpowers};
pub use hjorth::{compute_hjorth, HjorthParameters};
