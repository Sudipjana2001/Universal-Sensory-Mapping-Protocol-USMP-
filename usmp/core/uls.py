"""
Unified Latent Space (ULS) — The Heart of USMP

The ULS is a shared, continuous, high-dimensional perceptual manifold where all
sensory modalities are embedded into a normalized vector space. Every sensory
signal — regardless of origin — is projected into the same coordinate system,
enabling direct cross-modal comparison and translation.

Mathematical basis:
    U ⊆ ℝ^d   with Riemannian metric g
    E_m : S_m → U   (encoder for modality m)
    D_m : U → S_m   (decoder for modality m)

Design principles:
    - Metric-preserving: perceptually similar signals → nearby points.
    - Probabilistic: each input maps to (μ, Σ) — mean + uncertainty.
    - Temporally coherent: successive frames produce smooth trajectories.
    - Crash-safe: all operations guard against NaN, Inf, dimension mismatches.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple, Dict, Any

import numpy as np
from scipy.spatial.distance import cdist

from usmp.models import ULSVector, ULS_DIM, ULS_DIMENSIONS

logger = logging.getLogger(__name__)


class UnifiedLatentSpace:
    """
    The Unified Latent Space engine.

    Manages projections into and out of the shared perceptual manifold.
    Supports probabilistic embeddings, temporal smoothing, and
    confidence-weighted distance metrics.
    """

    def __init__(
        self,
        dim: int = ULS_DIM,
        smoothing_alpha: float = 0.3,
        seed: Optional[int] = None,
    ) -> None:
        """
        Args:
            dim: Dimensionality of the latent space (default: 11).
            smoothing_alpha: Exponential moving average weight for temporal
                             coherence. 0 = no smoothing, 1 = no history.
            seed: RNG seed for reproducibility.
        """
        self.dim = dim
        self.smoothing_alpha = max(0.0, min(float(smoothing_alpha), 1.0))
        self._rng = np.random.default_rng(seed)

        # Per-dimension normalization stats (online Welford)
        self._count = 0
        self._mean = np.zeros(dim, dtype=np.float64)
        self._m2 = np.ones(dim, dtype=np.float64)  # variance accumulator

        # Temporal history per stream (stream_id → last ULSVector)
        self._history: Dict[str, ULSVector] = {}

        # Canonical reference anchors for cross-modal alignment
        self._anchors: Dict[str, ULSVector] = {}

        logger.info("ULS initialized: dim=%d, smoothing=%.2f", dim, smoothing_alpha)

    # ─────────────────────── Projection ───────────────────────

    def project(
        self,
        features: np.ndarray,
        uncertainty: Optional[np.ndarray] = None,
        confidence: Optional[np.ndarray] = None,
        stream_id: Optional[str] = None,
    ) -> ULSVector:
        """
        Project a feature vector into the Unified Latent Space.

        Args:
            features:    Raw feature vector (will be padded/truncated to dim).
            uncertainty: Per-dimension uncertainty (σ²). Defaults to 1.0.
            confidence:  Per-dimension confidence [0,1]. Defaults to 0.5.
            stream_id:   Optional stream identifier for temporal smoothing.

        Returns:
            ULSVector with coordinates, covariance, confidence, timestamp.
        """
        try:
            features = np.asarray(features, dtype=np.float64).ravel()
        except Exception as e:
            logger.error("ULS.project: cannot convert features: %s", e)
            return ULSVector(np.zeros(self.dim))

        # Pad or truncate to dim
        if len(features) != self.dim:
            padded = np.zeros(self.dim, dtype=np.float64)
            n = min(len(features), self.dim)
            padded[:n] = features[:n]
            features = padded

        # NaN / Inf guard
        mask = ~np.isfinite(features)
        if mask.any():
            features[mask] = 0.0

        # Normalize using online statistics
        normalized = self._normalize(features)

        # Temporal smoothing
        if stream_id and stream_id in self._history:
            prev = self._history[stream_id].coordinates
            alpha = self.smoothing_alpha
            normalized = alpha * normalized + (1 - alpha) * prev

        # Update online stats
        self._update_stats(features)

        vec = ULSVector(
            coordinates=normalized,
            covariance=uncertainty,
            confidence=confidence,
        )

        # Store in history
        if stream_id:
            self._history[stream_id] = vec

        return vec

    # ──────────────────── Distance Metrics ────────────────────

    def distance(self, a: ULSVector, b: ULSVector) -> float:
        """
        Confidence-weighted Euclidean distance between two ULS points.
        """
        return a.distance_to(b)

    def mahalanobis_distance(self, a: ULSVector, b: ULSVector) -> float:
        """
        Mahalanobis distance accounting for probabilistic uncertainty.
        d = √( Σ_i (a_i - b_i)² / (σ²_a_i + σ²_b_i) )
        """
        try:
            diff = a.coordinates - b.coordinates
            combined_var = a.covariance + b.covariance
            combined_var = np.maximum(combined_var, 1e-12)  # prevent div-by-zero
            return float(np.sqrt(np.sum(diff ** 2 / combined_var)))
        except Exception as e:
            logger.error("Mahalanobis distance failed: %s", e)
            return float("inf")

    # ──────────────── Canonical Anchors ───────────────────────

    def register_anchor(self, name: str, vector: ULSVector) -> None:
        """
        Register a canonical anchor point (e.g., 'deep_red', '40hz_bass').
        Used for cross-modal alignment validation.
        """
        self._anchors[name] = vector
        logger.debug("Anchor registered: '%s'", name)

    def get_anchor(self, name: str) -> Optional[ULSVector]:
        return self._anchors.get(name)

    def get_nearest_anchor(self, vector: ULSVector) -> Tuple[str, float]:
        """Find the nearest canonical anchor to a given ULS point."""
        if not self._anchors:
            return ("none", float("inf"))
        best_name, best_dist = "none", float("inf")
        for name, anchor in self._anchors.items():
            d = self.distance(vector, anchor)
            if d < best_dist:
                best_name, best_dist = name, d
        return best_name, best_dist

    # ──────────────── Batch Operations ────────────────────────

    def pairwise_distances(self, vectors: list[ULSVector]) -> np.ndarray:
        """Return pairwise distance matrix for a list of ULS vectors."""
        coords = np.array([v.coordinates for v in vectors])
        return cdist(coords, coords, metric="euclidean")

    # ──────────────── Internals ───────────────────────────────

    def _normalize(self, features: np.ndarray) -> np.ndarray:
        """Z-score normalization using online statistics."""
        if self._count < 2:
            return features  # Not enough data for meaningful normalization
        std = np.sqrt(self._m2 / max(self._count, 1))
        std = np.maximum(std, 1e-12)
        return (features - self._mean) / std

    def _update_stats(self, features: np.ndarray) -> None:
        """Welford's online algorithm for mean and variance."""
        self._count += 1
        delta = features - self._mean
        self._mean += delta / self._count
        delta2 = features - self._mean
        self._m2 += delta * delta2

    def reset(self) -> None:
        """Reset all internal state."""
        self._count = 0
        self._mean = np.zeros(self.dim, dtype=np.float64)
        self._m2 = np.ones(self.dim, dtype=np.float64)
        self._history.clear()
        self._anchors.clear()
        logger.info("ULS state reset.")

    @property
    def dimension_names(self) -> list[str]:
        return list(ULS_DIMENSIONS)

    def __repr__(self) -> str:
        return (
            f"UnifiedLatentSpace(dim={self.dim}, "
            f"samples={self._count}, "
            f"anchors={len(self._anchors)}, "
            f"streams={len(self._history)})"
        )
