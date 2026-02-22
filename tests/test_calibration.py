"""
Tests for calibration profiles and calibrator.
"""

import json
import tempfile
import numpy as np
import pytest
from pathlib import Path

from usmp.models import ULSVector, ULS_DIM
from usmp.calibration.profiles import (
    CalibrationProfile,
    low_vision_profile,
    hearing_impaired_profile,
    reduced_mobility_profile,
)
from usmp.calibration.calibrator import SensoryCalibrator


class TestCalibrationProfile:
    def test_default_weights(self):
        profile = CalibrationProfile()
        assert len(profile.dimension_weights) == ULS_DIM
        np.testing.assert_array_equal(profile.dimension_weights, np.ones(ULS_DIM))

    def test_weights_clamping(self):
        profile = CalibrationProfile(dimension_weights=np.full(ULS_DIM, 10.0))
        assert np.all(profile.dimension_weights <= 2.0)

    def test_apply_to_vector(self):
        weights = np.ones(ULS_DIM)
        weights[0] = 0.5
        profile = CalibrationProfile(dimension_weights=weights)
        coords = np.ones(ULS_DIM)
        result = profile.apply_to_vector(coords)
        assert result[0] == pytest.approx(0.5)
        assert result[1] == pytest.approx(1.0)

    def test_threshold_zeroing(self):
        thresholds = np.zeros(ULS_DIM)
        thresholds[0] = 0.5
        profile = CalibrationProfile(thresholds=thresholds)
        coords = np.full(ULS_DIM, 0.3)
        result = profile.apply_to_vector(coords)
        assert result[0] == 0.0  # Below threshold

    def test_save_load(self):
        profile = CalibrationProfile(profile_id="test", name="Test Profile")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            path = f.name
        profile.save(path)
        loaded = CalibrationProfile.load(path)
        assert loaded.profile_id == "test"
        assert loaded.name == "Test Profile"
        Path(path).unlink()

    def test_dict_round_trip(self):
        profile = CalibrationProfile(profile_id="rt_test")
        d = profile.to_dict()
        restored = CalibrationProfile.from_dict(d)
        assert restored.profile_id == "rt_test"


class TestAccessibilityPresets:
    def test_low_vision(self):
        p = low_vision_profile()
        assert p.dimension_weights[0] < 1.0  # Reduced color dependence
        assert p.accessibility.get("low_vision") is True

    def test_hearing_impaired(self):
        p = hearing_impaired_profile()
        assert p.dimension_weights[3] > 1.0  # Boosted spatial
        assert p.accessibility.get("hearing_impaired") is True

    def test_reduced_mobility(self):
        p = reduced_mobility_profile()
        assert p.dimension_weights[1] < 1.0  # Reduced intensity
        assert p.accessibility.get("reduced_mobility") is True


class TestSensoryCalibrator:
    def test_calibrate_modifies_coords(self):
        weights = np.ones(ULS_DIM)
        weights[0] = 0.0
        profile = CalibrationProfile(dimension_weights=weights)
        calibrator = SensoryCalibrator(profile)
        vec = ULSVector(np.ones(ULS_DIM))
        result = calibrator.calibrate(vec)
        assert result.coordinates[0] == pytest.approx(0.0)
        assert result.coordinates[1] == pytest.approx(1.0)

    def test_switch_profile(self):
        calibrator = SensoryCalibrator()
        calibrator.set_profile(low_vision_profile())
        assert "Low Vision" in calibrator.profile.name
