"""
Sensory Calibrator — Applies per-user calibration to the translation pipeline.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from usmp.models import ULSVector, ULS_DIM
from usmp.calibration.profiles import CalibrationProfile

logger = logging.getLogger(__name__)


class SensoryCalibrator:
    """
    Applies a CalibrationProfile to ULS vectors.

    Usage:
        calibrator = SensoryCalibrator(profile)
        calibrated_vec = calibrator.calibrate(raw_uls_vector)
    """

    def __init__(self, profile: Optional[CalibrationProfile] = None) -> None:
        self.profile = profile or CalibrationProfile()

    def set_profile(self, profile: CalibrationProfile) -> None:
        """Switch to a new calibration profile."""
        self.profile = profile
        logger.info("Calibrator switched to profile: '%s'", profile.name)

    def calibrate(self, uls_vector: ULSVector) -> ULSVector:
        """
        Apply calibration to a ULS vector.

        Returns:
            New ULSVector with calibrated coordinates.
        """
        try:
            calibrated_coords = self.profile.apply_to_vector(
                uls_vector.coordinates.copy()
            )
            return ULSVector(
                coordinates=calibrated_coords,
                covariance=uls_vector.covariance,
                confidence=uls_vector.confidence,
                timestamp=uls_vector.timestamp,
            )
        except Exception as e:
            logger.error("Calibration failed: %s — returning original vector.", e)
            return uls_vector

    def __repr__(self) -> str:
        return f"SensoryCalibrator(profile='{self.profile.name}')"
