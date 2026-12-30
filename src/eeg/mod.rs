//! Electroencephalogram (EEG) and sleep-staging analysis primitives.

pub mod bands;
pub mod hjorth;
pub mod spectral_features;

pub use bands::{compute_eeg_bandpowers, EegBandpowers};
pub use hjorth::{compute_hjorth, HjorthParameters};
pub use spectral_features::{
    median_frequency, sef95, spectral_edge_frequency, spectral_entropy,
};
