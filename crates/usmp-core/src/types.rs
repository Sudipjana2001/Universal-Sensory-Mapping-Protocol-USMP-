//! Core data types for USMP.
//!
//! Defines the fundamental structures using `nalgebra` for SIMD-friendly
//! linear algebra and `serde` for zero-copy serialization.

use nalgebra::SVector;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

/// Number of dimensions in the Unified Latent Space.
pub const ULS_DIM: usize = 11;

/// Human-readable names for each ULS dimension.
pub const ULS_DIMENSION_NAMES: [&str; ULS_DIM] = [
    "frequency_spectrum",
    "intensity_energy",
    "temporal_dynamics",
    "spatial_x",
    "spatial_y",
    "spatial_z",
    "texture_granularity",
    "structural_density",
    "entropy_complexity",
    "emotional_resonance",
    "cognitive_salience",
];

// ─── Modality Enum ───────────────────────────────────────────

/// Supported sensory modalities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Vision,
    Auditory,
    Haptic,
    Lidar,
    Imu,
    Radar,
    Environmental,
    Eeg,
    Bci,
    Unknown,
}

impl fmt::Display for Modality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vision => write!(f, "vision"),
            Self::Auditory => write!(f, "auditory"),
            Self::Haptic => write!(f, "haptic"),
            Self::Lidar => write!(f, "lidar"),
            Self::Imu => write!(f, "imu"),
            Self::Radar => write!(f, "radar"),
            Self::Environmental => write!(f, "environmental"),
            Self::Eeg => write!(f, "eeg"),
            Self::Bci => write!(f, "bci"),
            Self::Unknown => write!(f, "unknown"),
        }
    }
}

// ─── ULS Vector ──────────────────────────────────────────────

/// A point in the 11-dimensional Unified Latent Space.
///
/// Uses `nalgebra::SVector` for stack-allocated, SIMD-friendly storage.
/// Includes probabilistic uncertainty (covariance, confidence) and timestamp.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ULSVector {
    /// Mean embedding coordinates in ℝ^11.
    pub coordinates: SVector<f64, ULS_DIM>,
    /// Diagonal covariance (per-dimension uncertainty).
    pub covariance: SVector<f64, ULS_DIM>,
    /// Per-dimension confidence ∈ [0, 1].
    pub confidence: SVector<f64, ULS_DIM>,
    /// Projection timestamp (monotonic nanoseconds).
    pub timestamp: f64,
}

impl ULSVector {
    /// Create a new ULS vector with given coordinates and default uncertainty.
    pub fn new(coordinates: SVector<f64, ULS_DIM>) -> Self {
        Self {
            coordinates,
            covariance: SVector::from_element(0.1),
            confidence: SVector::from_element(0.8),
            timestamp: Self::now(),
        }
    }

    /// Create a zero vector (safe default).
    pub fn zero() -> Self {
        Self {
            coordinates: SVector::zeros(),
            covariance: SVector::from_element(1.0),
            confidence: SVector::from_element(0.0),
            timestamp: Self::now(),
        }
    }

    /// Create from a slice, padding/truncating to ULS_DIM.
    pub fn from_slice(data: &[f64]) -> Self {
        let mut coords = SVector::<f64, ULS_DIM>::zeros();
        let n = data.len().min(ULS_DIM);
        for i in 0..n {
            let v = data[i];
            coords[i] = if v.is_finite() { v } else { 0.0 };
        }
        Self::new(coords)
    }

    /// Euclidean distance to another ULS vector.
    pub fn distance_to(&self, other: &ULSVector) -> f64 {
        (self.coordinates - other.coordinates).norm()
    }

    /// Confidence-weighted distance.
    pub fn weighted_distance_to(&self, other: &ULSVector) -> f64 {
        let diff = self.coordinates - other.coordinates;
        let weights = (self.confidence + other.confidence) * 0.5;
        let mut sum = 0.0;
        for i in 0..ULS_DIM {
            sum += weights[i] * diff[i] * diff[i];
        }
        sum.sqrt()
    }

    /// Squared L2 norm of coordinates.
    pub fn norm(&self) -> f64 {
        self.coordinates.norm()
    }

    /// Clamp all coordinates to [min, max].
    pub fn clamp(&mut self, min: f64, max: f64) {
        for i in 0..ULS_DIM {
            self.coordinates[i] = self.coordinates[i].clamp(min, max);
        }
    }

    /// Sanitize: replace NaN/Inf with 0.0.
    pub fn sanitize(&mut self) {
        for i in 0..ULS_DIM {
            if !self.coordinates[i].is_finite() {
                self.coordinates[i] = 0.0;
            }
            if !self.covariance[i].is_finite() {
                self.covariance[i] = 0.1;
            }
            if !self.confidence[i].is_finite() {
                self.confidence[i] = 0.0;
            }
        }
    }

    fn now() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }
}

impl Default for ULSVector {
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Display for ULSVector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ULSVector(norm={:.4}, conf_avg={:.2})",
            self.norm(),
            self.confidence.mean())
    }
}

// ─── Semantic Metadata ───────────────────────────────────────

/// Emotional, structural, and perceptual metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticMetadata {
    /// Valence, Arousal, Dominance (VAD model) ∈ [-1, 1].
    pub emotional_resonance: [f64; 3],
    /// Structural density index ∈ [0, 1].
    pub structural_density: f64,
    /// Perceptual salience ∈ [0, 1].
    pub perceptual_salience: f64,
    /// Normalized Shannon entropy ∈ [0, 1].
    pub entropy: f64,
}

impl Default for SemanticMetadata {
    fn default() -> Self {
        Self {
            emotional_resonance: [0.0, 0.0, 0.0],
            structural_density: 0.5,
            perceptual_salience: 0.5,
            entropy: 0.5,
        }
    }
}

// ─── Physical Metadata ───────────────────────────────────────

/// Sensor calibration and physical context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhysicalMetadata {
    pub sensor_type: String,
    pub sampling_rate_hz: f64,
    pub precision_bits: u32,
    pub noise_floor_db: f64,
    pub spatial_reference_frame: String,
    pub calibration_timestamp: f64,
}

impl Default for PhysicalMetadata {
    fn default() -> Self {
        Self {
            sensor_type: "unknown".to_string(),
            sampling_rate_hz: 0.0,
            precision_bits: 8,
            noise_floor_db: -40.0,
            spatial_reference_frame: "local".to_string(),
            calibration_timestamp: 0.0,
        }
    }
}

// ─── Output Packets ──────────────────────────────────────────

/// Output packet for haptic actuators.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HapticSignalPacket {
    pub frequency_hz: Vec<f64>,
    pub amplitude: Vec<f64>,
    pub pressure_vectors: Vec<[f64; 3]>,
    pub actuator_topology: Vec<f64>,
    pub spatial_vibration_field: Vec<f64>,
    pub duration_ms: f64,
}

impl Default for HapticSignalPacket {
    fn default() -> Self {
        Self {
            frequency_hz: vec![0.0; 16],
            amplitude: vec![0.0; 16],
            pressure_vectors: vec![[0.0; 3]; 16],
            actuator_topology: vec![0.0; 16], // 4x4 flat
            spatial_vibration_field: vec![0.0; 64], // 8x8 flat
            duration_ms: 20.0,
        }
    }
}

/// Output packet for visual displays.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualFieldPacket {
    pub luminance_field: Vec<f64>,
    pub color_rgb: [f64; 3],
    pub particle_velocity: Vec<[f64; 2]>,
    pub animation_speed: f64,
    pub opacity: f64,
}

impl Default for VisualFieldPacket {
    fn default() -> Self {
        Self {
            luminance_field: vec![0.0; 256], // 16x16 flat
            color_rgb: [0.0, 0.0, 0.0],
            particle_velocity: vec![[0.0; 2]; 256], // 16x16 flat
            animation_speed: 0.0,
            opacity: 0.0,
        }
    }
}
