"""
Vision Encoder — Cross-Modal Sensory Wrapper for visual inputs.

Converts RGB frames + depth maps into USMP-compliant ULS embeddings.
Extracts perceptual features: dominant color, intensity, spatial structure,
motion proxy, texture granularity, and entropy.

Crash-safe: all operations handle malformed inputs gracefully.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import uniform_filter, sobel
from scipy.stats import entropy as scipy_entropy

from usmp.models import (
    ULSVector,
    ULS_DIM,
    SemanticMetadata,
    PhysicalMetadata,
    Modality,
)
from usmp.core.uls import UnifiedLatentSpace

logger = logging.getLogger(__name__)


class VisionEncoder:
    """
    Encodes RGB + Depth frames into ULS vectors.

    Feature extraction pipeline:
        1. Dominant hue → frequency_spectrum
        2. Mean luminance → intensity_energy
        3. Temporal difference → temporal_dynamics
        4. Depth centroid → spatial_x, spatial_y, spatial_z
        5. Edge density → texture_granularity
        6. Depth variance → structural_density
        7. Shannon entropy → entropy_complexity
        8. Color warmth → emotional_resonance
        9. Contrast ratio → cognitive_salience
    """

    def __init__(self, uls: Optional[UnifiedLatentSpace] = None) -> None:
        self.uls = uls or UnifiedLatentSpace()
        self._prev_frame: Optional[np.ndarray] = None

    def encode(
        self,
        frame: np.ndarray,
        depth: Optional[np.ndarray] = None,
        stream_id: str = "vision_default",
    ) -> Tuple[ULSVector, SemanticMetadata, PhysicalMetadata]:
        """
        Encode a single frame + depth map into ULS.

        Args:
            frame: RGB image (H, W, 3) uint8 or float [0,1].
            depth: Depth map (H, W) float. Optional.
            stream_id: Stream identifier for temporal coherence.

        Returns:
            Tuple of (ULSVector, SemanticMetadata, PhysicalMetadata).
        """
        t0 = time.monotonic()

        try:
            frame = self._validate_frame(frame)
            depth = self._validate_depth(depth, frame.shape[:2])
        except Exception as e:
            logger.error("VisionEncoder: input validation failed: %s", e)
            return self._safe_fallback()

        try:
            features = self._extract_features(frame, depth)
            confidence = self._estimate_confidence(frame, depth)
        except Exception as e:
            logger.error("VisionEncoder: feature extraction failed: %s", e)
            return self._safe_fallback()

        # Project into ULS
        uls_vec = self.uls.project(
            features=features,
            confidence=confidence,
            stream_id=stream_id,
        )

        # Build metadata
        semantic = self._build_semantic(features)
        physical = PhysicalMetadata(
            sensor_type="camera_rgb_depth",
            sampling_rate_hz=30.0,
            precision_bits=8,
            noise_floor_db=-40.0,
            spatial_reference_frame="camera",
            calibration_timestamp=time.time(),
        )

        # Update temporal state
        self._prev_frame = frame.copy()

        elapsed = (time.monotonic() - t0) * 1000
        logger.debug("VisionEncoder: encoded in %.2f ms", elapsed)

        return uls_vec, semantic, physical

    def _build_semantic(self, features: np.ndarray) -> SemanticMetadata:
        """Build semantic metadata from extracted features."""
        try:
            return SemanticMetadata(
                emotional_resonance_vector=np.array([
                    float(features[9]),       # warmth → valence
                    float(features[1]),       # intensity → arousal
                    float(features[10] * 0.5),  # salience → dominance
                ]),
                structural_density_index=float(np.clip(features[7], 0, 1)),
                perceptual_salience_score=float(np.clip(features[10], 0, 1)),
                entropy=float(np.clip(features[8], 0, 1)),
            )
        except Exception:
            return SemanticMetadata()

    # ──────────────── Feature Extraction ──────────────────────

    def _extract_features(self, frame: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Extract 11-dimensional feature vector from frame + depth."""
        features = np.zeros(ULS_DIM, dtype=np.float64)

        # Convert to float [0, 1]
        if frame.dtype == np.uint8:
            frame_f = frame.astype(np.float64) / 255.0
        else:
            frame_f = np.clip(frame.astype(np.float64), 0.0, 1.0)

        gray = np.mean(frame_f, axis=2)

        # 1. Frequency spectrum ← dominant hue
        features[0] = self._dominant_hue(frame_f)

        # 2. Intensity ← mean luminance
        features[1] = float(np.mean(gray))

        # 3. Temporal dynamics ← frame difference
        features[2] = self._temporal_diff(gray)

        # 4-6. Spatial position ← depth centroid (x, y, z)
        cx, cy, cz = self._depth_centroid(depth)
        features[3] = cx
        features[4] = cy
        features[5] = cz

        # 7. Texture granularity ← edge density
        features[6] = self._edge_density(gray)

        # 8. Structural density ← depth variance
        features[7] = float(np.std(depth)) if depth is not None else 0.5

        # 9. Entropy ← Shannon entropy of grayscale histogram
        features[8] = self._shannon_entropy(gray)

        # 10. Emotional resonance ← color warmth (red/warm bias)
        features[9] = self._color_warmth(frame_f)

        # 11. Cognitive salience ← contrast ratio
        features[10] = self._contrast_ratio(gray)

        return features

    def _dominant_hue(self, frame_f: np.ndarray) -> float:
        """Extract dominant hue as a normalized [0, 1] value."""
        try:
            r, g, b = frame_f[:, :, 0], frame_f[:, :, 1], frame_f[:, :, 2]
            mean_r, mean_g, mean_b = np.mean(r), np.mean(g), np.mean(b)
            # Simple hue approximation via atan2
            hue = np.arctan2(
                np.sqrt(3) * (mean_g - mean_b),
                2 * mean_r - mean_g - mean_b,
            )
            return float((hue + np.pi) / (2 * np.pi))  # normalize to [0, 1]
        except Exception:
            return 0.5

    def _temporal_diff(self, gray: np.ndarray) -> float:
        """Mean absolute frame difference (motion proxy)."""
        if self._prev_frame is None:
            return 0.0
        try:
            prev_gray = np.mean(self._prev_frame.astype(np.float64) / 255.0, axis=2)
            if prev_gray.shape != gray.shape:
                return 0.0
            return float(np.mean(np.abs(gray - prev_gray)))
        except Exception:
            return 0.0

    def _depth_centroid(self, depth: np.ndarray) -> Tuple[float, float, float]:
        """Compute depth-weighted centroid (normalized to [0, 1])."""
        try:
            h, w = depth.shape
            total = np.sum(depth) + 1e-12
            y_coords, x_coords = np.mgrid[0:h, 0:w]
            cx = float(np.sum(x_coords * depth) / total / max(w, 1))
            cy = float(np.sum(y_coords * depth) / total / max(h, 1))
            cz = float(np.mean(depth))
            return (
                np.clip(cx, 0, 1),
                np.clip(cy, 0, 1),
                np.clip(cz, 0, 1),
            )
        except Exception:
            return (0.5, 0.5, 0.5)

    def _edge_density(self, gray: np.ndarray) -> float:
        """Fraction of edge pixels (Sobel)."""
        try:
            sx = sobel(gray, axis=0)
            sy = sobel(gray, axis=1)
            magnitude = np.sqrt(sx ** 2 + sy ** 2)
            threshold = np.mean(magnitude) + np.std(magnitude)
            return float(np.mean(magnitude > threshold))
        except Exception:
            return 0.0

    def _shannon_entropy(self, gray: np.ndarray) -> float:
        """Normalized Shannon entropy of the intensity histogram."""
        try:
            hist, _ = np.histogram(gray, bins=64, range=(0, 1))
            hist = hist / (hist.sum() + 1e-12)
            ent = scipy_entropy(hist + 1e-12, base=2)
            return float(np.clip(ent / 6.0, 0, 1))  # normalize (log2(64) = 6)
        except Exception:
            return 0.5

    def _color_warmth(self, frame_f: np.ndarray) -> float:
        """Color warmth: ratio of red+yellow to blue+green."""
        try:
            r, g, b = np.mean(frame_f[:, :, 0]), np.mean(frame_f[:, :, 1]), np.mean(frame_f[:, :, 2])
            warm = r + 0.5 * g
            cool = b + 0.5 * g
            ratio = warm / (cool + 1e-12)
            return float(np.clip(ratio / 3.0, 0, 1))  # normalize
        except Exception:
            return 0.5

    def _contrast_ratio(self, gray: np.ndarray) -> float:
        """Michelson contrast."""
        try:
            lo, hi = float(np.percentile(gray, 5)), float(np.percentile(gray, 95))
            return float((hi - lo) / (hi + lo + 1e-12))
        except Exception:
            return 0.5

    # ──────────────── Confidence & Validation ─────────────────

    def _estimate_confidence(
        self, frame: np.ndarray, depth: np.ndarray
    ) -> np.ndarray:
        """Heuristic confidence per ULS dimension."""
        conf = np.full(ULS_DIM, 0.8, dtype=np.float64)

        # Depth-dependent dimensions get lower confidence if depth is flat
        depth_var = float(np.std(depth))
        if depth_var < 0.01:
            conf[3:6] = 0.3  # spatial dims
            conf[7] = 0.3    # structural density

        # Temporal dim less confident if no previous frame
        if self._prev_frame is None:
            conf[2] = 0.1

        return conf

    def _validate_frame(self, frame: np.ndarray) -> np.ndarray:
        """Ensure frame is a valid (H, W, 3) array."""
        frame = np.asarray(frame)
        if frame.ndim == 2:
            frame = np.stack([frame, frame, frame], axis=2)
        if frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError(f"Expected (H, W, 3), got {frame.shape}")
        frame = frame[:, :, :3]  # drop alpha if present
        return frame

    def _validate_depth(
        self, depth: Optional[np.ndarray], shape_hw: Tuple[int, int]
    ) -> np.ndarray:
        """Ensure depth matches frame spatial dims. Generate flat depth if None."""
        if depth is None:
            return np.full(shape_hw, 0.5, dtype=np.float64)
        depth = np.asarray(depth, dtype=np.float64)
        if depth.shape != shape_hw:
            logger.warning(
                "Depth shape %s != frame shape %s, resizing.", depth.shape, shape_hw
            )
            # Simple nearest-neighbor resize
            from scipy.ndimage import zoom
            factors = (shape_hw[0] / max(depth.shape[0], 1),
                       shape_hw[1] / max(depth.shape[1], 1))
            depth = zoom(depth, factors, order=0)
        # Normalize to [0, 1]
        dmin, dmax = float(np.min(depth)), float(np.max(depth))
        if dmax - dmin > 1e-12:
            depth = (depth - dmin) / (dmax - dmin)
        else:
            depth = np.full(shape_hw, 0.5, dtype=np.float64)
        return depth

    def _safe_fallback(self) -> Tuple[ULSVector, SemanticMetadata, PhysicalMetadata]:
        """Return safe zero-valued outputs on failure."""
        return (
            ULSVector(np.zeros(ULS_DIM)),
            SemanticMetadata(),
            PhysicalMetadata(sensor_type="camera_rgb_depth"),
        )
