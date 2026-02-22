//! Custom error types for USMP using `thiserror`.

use thiserror::Error;

/// Unified error type for all USMP operations.
#[derive(Error, Debug)]
pub enum UsmpError {
    #[error("Dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("Invalid input: {0}")]
    InvalidInput(String),

    #[error("Encoder error: {0}")]
    EncoderError(String),

    #[error("Decoder error: {0}")]
    DecoderError(String),

    #[error("Serialization error: {0}")]
    SerializationError(String),

    #[error("Checksum verification failed")]
    ChecksumMismatch,

    #[error("Unsupported translation route: {from} -> {to}")]
    UnsupportedRoute { from: String, to: String },

    #[error("Plugin not found: {0}")]
    PluginNotFound(String),

    #[error("Calibration error: {0}")]
    CalibrationError(String),
}

pub type UsmpResult<T> = Result<T, UsmpError>;
