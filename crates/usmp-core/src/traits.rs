//! OOP Traits — Encoder, Decoder, and Plugin interfaces.
//!
//! These define the polymorphic contracts that all sensory wrappers must
//! implement. Uses trait objects (`dyn Encoder`) for runtime polymorphism.

use crate::error::UsmpResult;
use crate::types::{Modality, PhysicalMetadata, SemanticMetadata, ULSVector};

/// Trait for encoding raw sensor data into a ULS embedding.
///
/// Every modality encoder must implement this trait. The `encode` method
/// takes raw sensor data as a feature slice and produces a ULS vector
/// plus accompanying metadata.
///
/// # OOP Pattern
/// This is the abstract base class equivalent. Concrete implementations
/// (VisionEncoder, AudioEncoder) provide the modality-specific logic.
pub trait Encoder: Send + Sync {
    /// Human-readable name of the input modality.
    fn modality(&self) -> Modality;

    /// Encode raw feature data into a ULS vector.
    ///
    /// # Arguments
    /// * `features` — Raw sensor feature vector.
    /// * `stream_id` — Stream identifier for temporal coherence.
    ///
    /// # Returns
    /// Tuple of (ULSVector, SemanticMetadata, PhysicalMetadata).
    fn encode(
        &mut self,
        features: &[f64],
        stream_id: &str,
    ) -> UsmpResult<(ULSVector, SemanticMetadata, PhysicalMetadata)>;

    /// Reset internal state (e.g. temporal buffers).
    fn reset(&mut self) {}
}

/// Trait for decoding a ULS vector into device-specific output.
///
/// Every modality decoder must implement this trait. The `decode` method
/// takes a ULS vector and produces a serializable output structure.
///
/// # OOP Pattern
/// Abstract base class for output renderers. Concrete implementations
/// (HapticDecoder, VisualDecoder) map ULS coordinates to physical parameters.
pub trait Decoder: Send + Sync {
    /// Human-readable name of the output modality.
    fn modality(&self) -> Modality;

    /// Decode a ULS vector into a modality-specific output.
    ///
    /// # Arguments
    /// * `vector` — The ULS embedding to decode.
    ///
    /// # Returns
    /// Serializable output (callers downcast via `Any`).
    fn decode_haptic(&self, vector: &ULSVector) -> UsmpResult<crate::types::HapticSignalPacket> {
        let _ = vector;
        Err(crate::error::UsmpError::DecoderError(
            "Haptic decoding not supported by this decoder".into(),
        ))
    }

    fn decode_visual(&self, vector: &ULSVector) -> UsmpResult<crate::types::VisualFieldPacket> {
        let _ = vector;
        Err(crate::error::UsmpError::DecoderError(
            "Visual decoding not supported by this decoder".into(),
        ))
    }
}

/// Base trait for dynamically-loaded sensory plugins.
///
/// Plugins can be either encoders or decoders and are discovered
/// at runtime via the plugin registry.
pub trait SensoryPlugin: Send + Sync {
    /// Unique name of the plugin.
    fn name(&self) -> &str;

    /// Plugin version string.
    fn version(&self) -> &str {
        "0.1.0"
    }

    /// Target modality.
    fn modality(&self) -> Modality;
}
