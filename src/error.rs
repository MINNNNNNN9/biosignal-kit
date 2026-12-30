//! Error types for biomedical signal processing operations.

use std::fmt;

/// Unified error type returned by fallible operations in `biosignal-kit`.
#[derive(Debug, Clone, PartialEq)]
pub enum BiosignalError {
    /// Input signal or slice is empty when at least one sample is required.
    EmptySignal,
    /// Input signal does not contain enough samples for the requested operation.
    InsufficientSamples {
        /// Minimum number of samples required.
        required: usize,
        /// Actual number of samples provided.
        actual: usize,
    },
    /// Sampling rate must be finite and strictly positive.
    InvalidSampleRate(f64),
    /// A parameter value is outside its valid domain.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Human-readable reason for invalidity.
        reason: &'static str,
    },
    /// Signal contains non-finite (`NaN` or `±inf`) samples where finite values are required.
    NonFiniteSample {
        /// Index of the first non-finite sample.
        index: usize,
    },
    /// Two signals or slices expected to match in length differed.
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
}

impl fmt::Display for BiosignalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySignal => write!(f, "input signal is empty"),
            Self::InsufficientSamples { required, actual } => {
                write!(
                    f,
                    "insufficient samples: required at least {required}, got {actual}"
                )
            }
            Self::InvalidSampleRate(fs) => {
                write!(f, "invalid sampling rate: {fs} Hz (must be finite and > 0)")
            }
            Self::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            Self::NonFiniteSample { index } => {
                write!(f, "non-finite sample encountered at index {index}")
            }
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
        }
    }
}

impl std::error::Error for BiosignalError {}

/// Convenience result alias for `biosignal-kit`.
pub type Result<T> = std::result::Result<T, BiosignalError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_display_messages_are_descriptive() {
        assert_eq!(BiosignalError::EmptySignal.to_string(), "input signal is empty");
        assert_eq!(
            BiosignalError::InsufficientSamples {
                required: 4,
                actual: 2
            }
            .to_string(),
            "insufficient samples: required at least 4, got 2"
        );
        assert_eq!(
            BiosignalError::InvalidSampleRate(-100.0).to_string(),
            "invalid sampling rate: -100 Hz (must be finite and > 0)"
        );
        assert_eq!(
            BiosignalError::InvalidParameter {
                name: "cutoff_hz",
                reason: "must be below Nyquist frequency"
            }
            .to_string(),
            "invalid parameter `cutoff_hz`: must be below Nyquist frequency"
        );
        assert_eq!(
            BiosignalError::NonFiniteSample { index: 7 }.to_string(),
            "non-finite sample encountered at index 7"
        );
        assert_eq!(
            BiosignalError::LengthMismatch {
                expected: 10,
                actual: 8
            }
            .to_string(),
            "length mismatch: expected 10, got 8"
        );
    }

    #[test]
    fn error_implements_std_error() {
        let err: Box<dyn std::error::Error> = Box::new(BiosignalError::EmptySignal);
        assert!(err.source().is_none());
    }
}
