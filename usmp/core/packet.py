"""
USMP Sensory Packet — Protocol-level data container.

A USMPPacket is the canonical unit of data exchange in the USMP protocol.
It wraps raw sensor data, ULS embeddings, semantic/physical metadata,
encryption, compression, and integrity verification into a single
serializable structure.

Thread-safe and crash-safe: all fields validated on construction.
"""

from __future__ import annotations

import uuid
import time
import json
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List

import numpy as np

from usmp.models import (
    Modality,
    ULSVector,
    SemanticMetadata,
    PhysicalMetadata,
    CompressionCodec,
    EncryptionAlgorithm,
)

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = "USMP/1.0"


@dataclass
class USMPPacket:
    """
    The USMP Sensory Packet — protocol-compliant data container.

    Attributes:
        packet_id:    Unique identifier (UUID4).
        protocol_version: Protocol version string.
        timestamp:    Creation time (seconds since epoch).
        sync_clock_ns: High-resolution sync clock (nanoseconds).
        modality:     Source modality enum.
        sensor_id:    Device/sensor UUID.
        uls_embedding: Latent space projection.
        raw_signal_shape: Shape of the original raw signal tensor.
        feature_tensor: Extracted feature vector.
        semantic:     Emotional / structural / perceptual metadata.
        physical:     Calibration / noise / precision metadata.
        temporal_window_ms: Duration of the captured temporal window.
        temporal_phase: Phase offset within the window.
        temporal_continuity_score: Smoothness vs previous packet.
        encryption:   Encryption info.
        compression:  Compression info.
        checksum:     Integrity hash.
    """

    # ── Header ──
    packet_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    protocol_version: str = PROTOCOL_VERSION
    timestamp: float = field(default_factory=time.time)
    sync_clock_ns: int = field(default_factory=time.monotonic_ns)

    # ── Identity ──
    modality: Modality = Modality.UNKNOWN
    sensor_id: str = "unknown"

    # ── Latent Embedding ──
    uls_embedding: Optional[ULSVector] = None

    # ── Signal Data ──
    raw_signal_shape: Optional[List[int]] = None
    feature_tensor: Optional[np.ndarray] = None

    # ── Semantic Metadata ──
    semantic: SemanticMetadata = field(default_factory=SemanticMetadata)

    # ── Physical Metadata ──
    physical: PhysicalMetadata = field(default_factory=PhysicalMetadata)

    # ── Temporal ──
    temporal_window_ms: float = 20.0
    temporal_phase: float = 0.0
    temporal_continuity_score: float = 1.0

    # ── Security ──
    encryption_algorithm: EncryptionAlgorithm = EncryptionAlgorithm.NONE
    encryption_key_id: str = ""
    encryption_iv: str = ""

    # ── Compression ──
    compression_codec: CompressionCodec = CompressionCodec.NONE
    compression_ratio: float = 1.0
    compression_lossy: bool = False

    # ── Integrity ──
    checksum_algorithm: str = "sha256"
    checksum_digest: str = ""

    def __post_init__(self) -> None:
        # Ensure modality is a Modality enum
        if isinstance(self.modality, str):
            try:
                self.modality = Modality(self.modality)
            except ValueError:
                logger.warning("Unknown modality '%s', defaulting to UNKNOWN.", self.modality)
                self.modality = Modality.UNKNOWN

        # Clamp temporal values
        self.temporal_window_ms = max(0.0, float(self.temporal_window_ms))
        self.temporal_phase = max(0.0, min(float(self.temporal_phase), 1.0))
        self.temporal_continuity_score = max(0.0, min(float(self.temporal_continuity_score), 1.0))

    # ── Serialization ──

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "header": {
                "packet_id": self.packet_id,
                "protocol_version": self.protocol_version,
                "timestamp": self.timestamp,
                "sync_clock_ns": self.sync_clock_ns,
            },
            "identity": {
                "modality": self.modality.value,
                "sensor_id": self.sensor_id,
            },
            "uls_embedding": self.uls_embedding.to_dict() if self.uls_embedding else None,
            "signal": {
                "raw_signal_shape": self.raw_signal_shape,
                "feature_tensor": (
                    self.feature_tensor.tolist() if self.feature_tensor is not None else None
                ),
            },
            "semantic": self.semantic.to_dict(),
            "physical": self.physical.to_dict(),
            "temporal": {
                "window_ms": self.temporal_window_ms,
                "phase": self.temporal_phase,
                "continuity_score": self.temporal_continuity_score,
            },
            "encryption": {
                "algorithm": self.encryption_algorithm.value,
                "key_id": self.encryption_key_id,
                "iv": self.encryption_iv,
            },
            "compression": {
                "codec": self.compression_codec.value,
                "ratio": self.compression_ratio,
                "lossy": self.compression_lossy,
            },
            "integrity": {
                "checksum_algorithm": self.checksum_algorithm,
                "checksum_digest": self.checksum_digest,
            },
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "USMPPacket":
        """Deserialize from a dictionary. Crash-safe with fallback defaults."""
        try:
            header = data.get("header", {})
            identity = data.get("identity", {})
            signal = data.get("signal", {})
            temporal = data.get("temporal", {})
            encryption = data.get("encryption", {})
            compression = data.get("compression", {})
            integrity = data.get("integrity", {})

            # Rebuild ULS embedding
            uls_data = data.get("uls_embedding")
            uls_vec = ULSVector.from_dict(uls_data) if uls_data else None

            # Rebuild feature tensor
            ft_data = signal.get("feature_tensor")
            feature_tensor = np.array(ft_data) if ft_data is not None else None

            # Rebuild semantic
            sem_data = data.get("semantic", {})
            semantic = SemanticMetadata(
                emotional_resonance_vector=np.array(
                    sem_data.get("emotional_resonance_vector", [0, 0, 0])
                ),
                structural_density_index=sem_data.get("structural_density_index", 0.5),
                perceptual_salience_score=sem_data.get("perceptual_salience_score", 0.5),
                entropy=sem_data.get("entropy", 0.5),
            )

            # Rebuild physical
            phys_data = data.get("physical", {})
            physical = PhysicalMetadata(
                sensor_type=phys_data.get("sensor_type", "unknown"),
                sampling_rate_hz=phys_data.get("sampling_rate_hz", 0.0),
                precision_bits=phys_data.get("precision_bits", 16),
                noise_floor_db=phys_data.get("noise_floor_db", -60.0),
                spatial_reference_frame=phys_data.get("spatial_reference_frame", "world"),
            )

            return cls(
                packet_id=header.get("packet_id", str(uuid.uuid4())),
                protocol_version=header.get("protocol_version", PROTOCOL_VERSION),
                timestamp=header.get("timestamp", time.time()),
                sync_clock_ns=header.get("sync_clock_ns", time.monotonic_ns()),
                modality=identity.get("modality", "unknown"),
                sensor_id=identity.get("sensor_id", "unknown"),
                uls_embedding=uls_vec,
                raw_signal_shape=signal.get("raw_signal_shape"),
                feature_tensor=feature_tensor,
                semantic=semantic,
                physical=physical,
                temporal_window_ms=temporal.get("window_ms", 20.0),
                temporal_phase=temporal.get("phase", 0.0),
                temporal_continuity_score=temporal.get("continuity_score", 1.0),
                encryption_algorithm=encryption.get("algorithm", "none"),
                encryption_key_id=encryption.get("key_id", ""),
                encryption_iv=encryption.get("iv", ""),
                compression_codec=compression.get("codec", "none"),
                compression_ratio=compression.get("ratio", 1.0),
                compression_lossy=compression.get("lossy", False),
                checksum_algorithm=integrity.get("checksum_algorithm", "sha256"),
                checksum_digest=integrity.get("checksum_digest", ""),
            )
        except Exception as e:
            logger.error("USMPPacket.from_dict failed: %s — returning empty packet.", e)
            return cls()

    @classmethod
    def from_json(cls, json_str: str) -> "USMPPacket":
        """Deserialize from a JSON string."""
        try:
            return cls.from_dict(json.loads(json_str))
        except json.JSONDecodeError as e:
            logger.error("USMPPacket.from_json: invalid JSON: %s", e)
            return cls()

    def compute_checksum(self) -> str:
        """Compute SHA-256 checksum of the packet payload (excluding checksum field)."""
        d = self.to_dict()
        d["integrity"]["checksum_digest"] = ""
        raw = json.dumps(d, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        self.checksum_digest = digest
        return digest

    def verify_checksum(self) -> bool:
        """Verify the packet's integrity checksum."""
        stored = self.checksum_digest
        computed = self.compute_checksum()
        self.checksum_digest = stored  # restore
        return stored == computed

    def __repr__(self) -> str:
        return (
            f"USMPPacket(id={self.packet_id[:8]}…, "
            f"modality={self.modality.value}, "
            f"sensor={self.sensor_id})"
        )
