"""
USMP Core Data Models

All data structures used throughout the USMP protocol. Every model includes
full validation, safe defaults, and serialization support. Crash-safe by design:
all constructors validate inputs and clamp values to physical bounds.
"""

from __future__ import annotations

import uuid
import time
import json
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
#  Enums
# ─────────────────────────────────────────────────────────────

class Modality(str, Enum):
    """Supported sensory modalities."""
    VISION = "vision"
    AUDITORY = "auditory"
    HAPTIC = "haptic"
    LIDAR = "lidar"
    IMU = "imu"
    RADAR = "radar"
    ENVIRONMENTAL = "environmental"
    EEG = "eeg"
    BCI = "bci"
    UNKNOWN = "unknown"


class CompressionCodec(str, Enum):
    NONE = "none"
    ZLIB = "zlib"
    LZ4 = "lz4"
    ZSTD = "zstd"


class EncryptionAlgorithm(str, Enum):
    NONE = "none"
    AES_256_GCM = "aes-256-gcm"
    CHACHA20_POLY1305 = "chacha20-poly1305"


# ─────────────────────────────────────────────────────────────
#  ULS Vector
# ─────────────────────────────────────────────────────────────

# Canonical ULS dimension names
ULS_DIMENSIONS = [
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
]

ULS_DIM = len(ULS_DIMENSIONS)  # 11 dimensions


@dataclass
class ULSVector:
    """
    A point in the Unified Latent Space.

    Attributes:
        coordinates: Mean embedding vector in ℝ^d (d = ULS_DIM).
        covariance:  Diagonal covariance for probabilistic embedding.
        confidence:  Per-dimension confidence in [0, 1].
        timestamp:   Time of projection (monotonic clock).
    """
    coordinates: np.ndarray
    covariance: Optional[np.ndarray] = None
    confidence: Optional[np.ndarray] = None
    timestamp: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        # --- Crash-safe validation ---
        try:
            self.coordinates = np.asarray(self.coordinates, dtype=np.float64)
        except (ValueError, TypeError):
            logger.warning("ULSVector: invalid coordinates, zeroing.")
            self.coordinates = np.zeros(ULS_DIM, dtype=np.float64)

        if self.coordinates.ndim != 1 or self.coordinates.shape[0] != ULS_DIM:
            logger.warning(
                "ULSVector: expected %d dims, got shape %s — padding/truncating.",
                ULS_DIM, self.coordinates.shape,
            )
            padded = np.zeros(ULS_DIM, dtype=np.float64)
            n = min(len(self.coordinates.ravel()), ULS_DIM)
            padded[:n] = self.coordinates.ravel()[:n]
            self.coordinates = padded

        # Replace NaN / Inf with zeros
        mask = ~np.isfinite(self.coordinates)
        if mask.any():
            logger.warning("ULSVector: %d NaN/Inf values replaced with 0.", mask.sum())
            self.coordinates[mask] = 0.0

        # Covariance defaults to identity (max uncertainty)
        if self.covariance is None:
            self.covariance = np.ones(ULS_DIM, dtype=np.float64)
        else:
            self.covariance = np.asarray(self.covariance, dtype=np.float64)
            self.covariance = np.clip(self.covariance, 1e-12, 1e6)

        # Confidence defaults to 0.5 (unknown)
        if self.confidence is None:
            self.confidence = np.full(ULS_DIM, 0.5, dtype=np.float64)
        else:
            self.confidence = np.asarray(self.confidence, dtype=np.float64)
            self.confidence = np.clip(self.confidence, 0.0, 1.0)

    @property
    def dim(self) -> int:
        return ULS_DIM

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coordinates": self.coordinates.tolist(),
            "covariance": self.covariance.tolist(),
            "confidence": self.confidence.tolist(),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ULSVector":
        try:
            return cls(
                coordinates=np.array(data["coordinates"]),
                covariance=np.array(data.get("covariance", [])) if data.get("covariance") else None,
                confidence=np.array(data.get("confidence", [])) if data.get("confidence") else None,
                timestamp=data.get("timestamp", time.monotonic()),
            )
        except Exception as e:
            logger.error("ULSVector.from_dict failed: %s — returning zero vector.", e)
            return cls(coordinates=np.zeros(ULS_DIM))

    def distance_to(self, other: "ULSVector") -> float:
        """Euclidean distance in ULS (confidence-weighted)."""
        try:
            weights = (self.confidence + other.confidence) / 2.0
            diff = self.coordinates - other.coordinates
            return float(np.sqrt(np.sum(weights * diff ** 2)))
        except Exception as e:
            logger.error("ULSVector.distance_to failed: %s", e)
            return float("inf")


# ─────────────────────────────────────────────────────────────
#  Haptic Signal Packet
# ─────────────────────────────────────────────────────────────

@dataclass
class HapticSignalPacket:
    """
    Output signal for haptic rendering devices.

    All arrays are clamped to physically safe ranges in __post_init__.
    """
    frequency_hz: np.ndarray          # Per-actuator frequency (Hz)
    amplitude: np.ndarray             # Per-actuator amplitude [0, 1]
    pressure_vectors: np.ndarray      # 3D force vectors per actuator
    actuator_topology: np.ndarray     # 2D spatial map of actuators
    spatial_vibration_field: np.ndarray  # 2D vibration intensity grid
    duration_ms: float = 20.0         # Signal duration
    timestamp: float = field(default_factory=time.monotonic)
    uls_source: Optional[ULSVector] = None

    def __post_init__(self) -> None:
        try:
            self.frequency_hz = np.clip(np.asarray(self.frequency_hz, dtype=np.float64), 0.0, 1000.0)
            self.amplitude = np.clip(np.asarray(self.amplitude, dtype=np.float64), 0.0, 1.0)
            self.pressure_vectors = np.asarray(self.pressure_vectors, dtype=np.float64)
            self.actuator_topology = np.asarray(self.actuator_topology, dtype=np.float64)
            self.spatial_vibration_field = np.clip(
                np.asarray(self.spatial_vibration_field, dtype=np.float64), 0.0, 1.0
            )
        except Exception as e:
            logger.error("HapticSignalPacket validation failed: %s — using safe defaults.", e)
            self._set_safe_defaults()

        # Replace any NaN/Inf
        for attr in ("frequency_hz", "amplitude", "pressure_vectors",
                      "actuator_topology", "spatial_vibration_field"):
            arr = getattr(self, attr)
            mask = ~np.isfinite(arr)
            if mask.any():
                arr[mask] = 0.0

    def _set_safe_defaults(self) -> None:
        self.frequency_hz = np.zeros(8, dtype=np.float64)
        self.amplitude = np.zeros(8, dtype=np.float64)
        self.pressure_vectors = np.zeros((8, 3), dtype=np.float64)
        self.actuator_topology = np.zeros((4, 4), dtype=np.float64)
        self.spatial_vibration_field = np.zeros((8, 8), dtype=np.float64)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frequency_hz": self.frequency_hz.tolist(),
            "amplitude": self.amplitude.tolist(),
            "pressure_vectors": self.pressure_vectors.tolist(),
            "actuator_topology": self.actuator_topology.tolist(),
            "spatial_vibration_field": self.spatial_vibration_field.tolist(),
            "duration_ms": self.duration_ms,
            "timestamp": self.timestamp,
            "uls_source": self.uls_source.to_dict() if self.uls_source else None,
        }


# ─────────────────────────────────────────────────────────────
#  Visual Field Packet
# ─────────────────────────────────────────────────────────────

@dataclass
class VisualFieldPacket:
    """
    Output signal for visual rendering devices (AR/VR, displays, spatial light).
    """
    luminance_field: np.ndarray        # 2D luminance map [0, 1]
    color_rgb: np.ndarray              # Primary color as (R, G, B) [0, 1]
    particle_velocity: np.ndarray      # 2D vector field for particle motion
    animation_speed: float = 1.0       # Temporal animation multiplier
    opacity: float = 1.0
    timestamp: float = field(default_factory=time.monotonic)
    uls_source: Optional[ULSVector] = None

    def __post_init__(self) -> None:
        try:
            self.luminance_field = np.clip(
                np.asarray(self.luminance_field, dtype=np.float64), 0.0, 1.0
            )
            self.color_rgb = np.clip(
                np.asarray(self.color_rgb, dtype=np.float64), 0.0, 1.0
            )
            self.particle_velocity = np.asarray(self.particle_velocity, dtype=np.float64)
            self.animation_speed = max(0.0, min(float(self.animation_speed), 100.0))
            self.opacity = max(0.0, min(float(self.opacity), 1.0))
        except Exception as e:
            logger.error("VisualFieldPacket validation failed: %s — using safe defaults.", e)
            self._set_safe_defaults()

        # NaN/Inf guard
        for attr in ("luminance_field", "color_rgb", "particle_velocity"):
            arr = getattr(self, attr)
            mask = ~np.isfinite(arr)
            if mask.any():
                arr[mask] = 0.0

    def _set_safe_defaults(self) -> None:
        self.luminance_field = np.zeros((16, 16), dtype=np.float64)
        self.color_rgb = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.particle_velocity = np.zeros((16, 16, 2), dtype=np.float64)
        self.animation_speed = 1.0
        self.opacity = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "luminance_field": self.luminance_field.tolist(),
            "color_rgb": self.color_rgb.tolist(),
            "particle_velocity": self.particle_velocity.tolist(),
            "animation_speed": self.animation_speed,
            "opacity": self.opacity,
            "timestamp": self.timestamp,
            "uls_source": self.uls_source.to_dict() if self.uls_source else None,
        }


# ─────────────────────────────────────────────────────────────
#  Semantic / Physical Metadata
# ─────────────────────────────────────────────────────────────

@dataclass
class SemanticMetadata:
    """Emotional, structural, and perceptual metadata for a sensory signal."""
    emotional_resonance_vector: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)  # valence, arousal, dominance
    )
    structural_density_index: float = 0.5
    perceptual_salience_score: float = 0.5
    entropy: float = 0.5
    contextual_embedding: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.emotional_resonance_vector = np.clip(
            np.asarray(self.emotional_resonance_vector, dtype=np.float64), -1.0, 1.0
        )
        self.structural_density_index = max(0.0, min(float(self.structural_density_index), 1.0))
        self.perceptual_salience_score = max(0.0, min(float(self.perceptual_salience_score), 1.0))
        self.entropy = max(0.0, min(float(self.entropy), 1.0))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "emotional_resonance_vector": self.emotional_resonance_vector.tolist(),
            "structural_density_index": self.structural_density_index,
            "perceptual_salience_score": self.perceptual_salience_score,
            "entropy": self.entropy,
            "contextual_embedding": (
                self.contextual_embedding.tolist() if self.contextual_embedding is not None else None
            ),
        }


@dataclass
class PhysicalMetadata:
    """Sensor calibration and physical context."""
    sensor_type: str = "unknown"
    sampling_rate_hz: float = 0.0
    precision_bits: int = 16
    noise_floor_db: float = -60.0
    spatial_reference_frame: str = "world"
    calibration_timestamp: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sensor_type": self.sensor_type,
            "sampling_rate_hz": self.sampling_rate_hz,
            "precision_bits": self.precision_bits,
            "noise_floor_db": self.noise_floor_db,
            "spatial_reference_frame": self.spatial_reference_frame,
            "calibration_timestamp": self.calibration_timestamp,
        }
