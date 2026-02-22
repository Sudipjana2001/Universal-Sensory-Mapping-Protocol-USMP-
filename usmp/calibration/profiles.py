"""
Calibration Profiles — Per-user / per-device perceptual sensitivity data.

Stores sensitivity curves, perception thresholds, and preference weights
that modify how ULS projections behave for individual users. Enables
accessibility adaptations (color-blindness, hearing range, haptic thresholds).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from pathlib import Path

import numpy as np

from usmp.models import ULS_DIM, ULS_DIMENSIONS

logger = logging.getLogger(__name__)


@dataclass
class CalibrationProfile:
    """
    Per-user perceptual calibration profile.

    Attributes:
        profile_id:         Unique identifier.
        name:               Human-readable name.
        dimension_weights:  Per-ULS-dimension scaling weights [0, 2].
                            1.0 = default, 0.0 = insensitive, 2.0 = hypersensitive.
        thresholds:         Per-dimension minimum perceptible value.
        preferences:        Free-form preference dictionary.
        accessibility:      Accessibility presets applied.
    """
    profile_id: str = "default"
    name: str = "Default Profile"
    dimension_weights: np.ndarray = field(
        default_factory=lambda: np.ones(ULS_DIM, dtype=np.float64)
    )
    thresholds: np.ndarray = field(
        default_factory=lambda: np.zeros(ULS_DIM, dtype=np.float64)
    )
    preferences: Dict[str, Any] = field(default_factory=dict)
    accessibility: Dict[str, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dimension_weights = np.clip(
            np.asarray(self.dimension_weights, dtype=np.float64), 0.0, 2.0
        )
        if len(self.dimension_weights) != ULS_DIM:
            w = np.ones(ULS_DIM, dtype=np.float64)
            n = min(len(self.dimension_weights), ULS_DIM)
            w[:n] = self.dimension_weights[:n]
            self.dimension_weights = w

        self.thresholds = np.clip(
            np.asarray(self.thresholds, dtype=np.float64), 0.0, 1.0
        )
        if len(self.thresholds) != ULS_DIM:
            t = np.zeros(ULS_DIM, dtype=np.float64)
            n = min(len(self.thresholds), ULS_DIM)
            t[:n] = self.thresholds[:n]
            self.thresholds = t

    def apply_to_vector(self, coordinates: np.ndarray) -> np.ndarray:
        """Apply calibration weights and thresholds to a ULS coordinate vector."""
        try:
            c = np.asarray(coordinates, dtype=np.float64)
            # Apply threshold (zero out sub-threshold signals)
            mask = np.abs(c) < self.thresholds
            c[mask] = 0.0
            # Apply weights
            return c * self.dimension_weights
        except Exception as e:
            logger.error("CalibrationProfile.apply_to_vector failed: %s", e)
            return coordinates

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "name": self.name,
            "dimension_weights": self.dimension_weights.tolist(),
            "thresholds": self.thresholds.tolist(),
            "preferences": self.preferences,
            "accessibility": self.accessibility,
            "dimensions": list(ULS_DIMENSIONS),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CalibrationProfile":
        try:
            return cls(
                profile_id=data.get("profile_id", "default"),
                name=data.get("name", "Default Profile"),
                dimension_weights=np.array(data.get("dimension_weights", np.ones(ULS_DIM))),
                thresholds=np.array(data.get("thresholds", np.zeros(ULS_DIM))),
                preferences=data.get("preferences", {}),
                accessibility=data.get("accessibility", {}),
            )
        except Exception as e:
            logger.error("CalibrationProfile.from_dict failed: %s", e)
            return cls()

    def save(self, path: str | Path) -> None:
        """Save profile to JSON file."""
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                json.dump(self.to_dict(), f, indent=2)
            logger.info("Profile saved: %s", path)
        except Exception as e:
            logger.error("Failed to save profile: %s", e)

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationProfile":
        """Load profile from JSON file."""
        try:
            with open(path, "r") as f:
                return cls.from_dict(json.load(f))
        except Exception as e:
            logger.error("Failed to load profile from %s: %s", path, e)
            return cls()


# ─── Accessibility Presets ────────────────────────────────────

def low_vision_profile() -> CalibrationProfile:
    """Profile for users with low vision: boost auditory + haptic, reduce visual reliance."""
    weights = np.ones(ULS_DIM, dtype=np.float64)
    weights[0] = 0.3   # reduce frequency (color) dependence
    weights[1] = 0.5   # reduce intensity
    weights[9] = 1.5   # boost emotional resonance
    return CalibrationProfile(
        profile_id="low_vision",
        name="Low Vision Accessibility",
        dimension_weights=weights,
        accessibility={"low_vision": True},
    )


def hearing_impaired_profile() -> CalibrationProfile:
    """Profile for hearing-impaired users: boost visual + haptic channels."""
    weights = np.ones(ULS_DIM, dtype=np.float64)
    weights[3:6] = 1.5  # boost spatial
    weights[6] = 1.5    # boost texture (tactile feedback)
    thresholds = np.zeros(ULS_DIM, dtype=np.float64)
    thresholds[0] = 0.2  # raise frequency threshold
    return CalibrationProfile(
        profile_id="hearing_impaired",
        name="Hearing Impaired Accessibility",
        dimension_weights=weights,
        thresholds=thresholds,
        accessibility={"hearing_impaired": True},
    )


def reduced_mobility_profile() -> CalibrationProfile:
    """Profile for reduced mobility: minimize haptic intensity."""
    weights = np.ones(ULS_DIM, dtype=np.float64)
    weights[1] = 0.3   # reduce intensity
    weights[7] = 0.3   # reduce structural density (pressure)
    return CalibrationProfile(
        profile_id="reduced_mobility",
        name="Reduced Mobility Accessibility",
        dimension_weights=weights,
        accessibility={"reduced_mobility": True},
    )
