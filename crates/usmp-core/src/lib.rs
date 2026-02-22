//! USMP Core — Types, traits, and the Unified Latent Space engine.
//!
//! This is the foundation crate for the Universal Sensory Mapping Protocol.
//! It defines the core data structures (ULSVector, USMPPacket), OOP traits
//! (Encoder, Decoder), and the ULS projection engine.

pub mod error;
pub mod packet;
pub mod traits;
pub mod types;
pub mod uls;
pub mod calibration;
pub mod validation;
pub mod streaming;
pub mod learning;

// Re-exports for convenience.
pub use error::UsmpError;
pub use types::{ULSVector, SemanticMetadata, PhysicalMetadata, Modality, ULS_DIM};
pub use traits::{Encoder, Decoder, SensoryPlugin};
pub use uls::UnifiedLatentSpace;
pub use packet::USMPPacket;
pub use learning::{FeedbackCollector, MappingOptimizer};
