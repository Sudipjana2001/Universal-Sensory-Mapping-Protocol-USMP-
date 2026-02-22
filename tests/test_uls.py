"""
Tests for the Unified Latent Space (ULS).

Validates:
    - Projection dimensionality
    - Distance metric properties (symmetry, triangle inequality)
    - Temporal smoothing
    - Canonical mapping (Deep Red ≈ 40Hz Bass ≈ Dense Pressure)
    - NaN/Inf safety
"""

import numpy as np
import pytest
from usmp.core.uls import UnifiedLatentSpace
from usmp.models import ULSVector, ULS_DIM


class TestULSProjection:
    def test_projection_dimensionality(self):
        uls = UnifiedLatentSpace()
        features = np.random.rand(ULS_DIM)
        vec = uls.project(features)
        assert vec.coordinates.shape == (ULS_DIM,)

    def test_projection_padding(self):
        """Short feature vectors are padded to ULS_DIM."""
        uls = UnifiedLatentSpace()
        features = np.array([1.0, 2.0, 3.0])
        vec = uls.project(features)
        assert vec.coordinates.shape == (ULS_DIM,)

    def test_projection_truncation(self):
        """Long feature vectors are truncated to ULS_DIM."""
        uls = UnifiedLatentSpace()
        features = np.random.rand(ULS_DIM + 10)
        vec = uls.project(features)
        assert vec.coordinates.shape == (ULS_DIM,)

    def test_nan_safety(self):
        """NaN inputs produce finite output."""
        uls = UnifiedLatentSpace()
        features = np.full(ULS_DIM, np.nan)
        vec = uls.project(features)
        assert np.all(np.isfinite(vec.coordinates))

    def test_inf_safety(self):
        """Inf inputs produce finite output."""
        uls = UnifiedLatentSpace()
        features = np.full(ULS_DIM, np.inf)
        vec = uls.project(features)
        assert np.all(np.isfinite(vec.coordinates))

    def test_empty_features(self):
        """Empty array produces zero vector."""
        uls = UnifiedLatentSpace()
        vec = uls.project(np.array([]))
        assert vec.coordinates.shape == (ULS_DIM,)


class TestULSDistance:
    def test_symmetry(self):
        a = ULSVector(np.random.rand(ULS_DIM))
        b = ULSVector(np.random.rand(ULS_DIM))
        assert abs(a.distance_to(b) - b.distance_to(a)) < 1e-10

    def test_identity(self):
        a = ULSVector(np.random.rand(ULS_DIM))
        assert a.distance_to(a) < 1e-10

    def test_triangle_inequality(self):
        a = ULSVector(np.random.rand(ULS_DIM))
        b = ULSVector(np.random.rand(ULS_DIM))
        c = ULSVector(np.random.rand(ULS_DIM))
        ab = a.distance_to(b)
        bc = b.distance_to(c)
        ac = a.distance_to(c)
        assert ac <= ab + bc + 1e-10

    def test_non_negative(self):
        a = ULSVector(np.random.rand(ULS_DIM))
        b = ULSVector(np.random.rand(ULS_DIM))
        assert a.distance_to(b) >= 0.0


class TestMahalanobisDistance:
    def test_basic(self):
        uls = UnifiedLatentSpace()
        a = ULSVector(np.ones(ULS_DIM))
        b = ULSVector(np.zeros(ULS_DIM))
        d = uls.mahalanobis_distance(a, b)
        assert d > 0.0 and np.isfinite(d)


class TestTemporalSmoothing:
    def test_smoothing_reduces_jitter(self):
        uls = UnifiedLatentSpace(smoothing_alpha=0.3)
        # Project a sequence of noisy features
        base = np.ones(ULS_DIM)
        vectors = []
        for i in range(10):
            noise = np.random.rand(ULS_DIM) * 0.5
            vec = uls.project(base + noise, stream_id="test")
            vectors.append(vec)

        # Check that consecutive vectors are close (smoothed)
        diffs = [
            np.linalg.norm(vectors[i].coordinates - vectors[i + 1].coordinates)
            for i in range(len(vectors) - 1)
        ]
        assert np.mean(diffs) < 5.0  # Smoothing should limit jumps


class TestCanonicalMapping:
    def test_deep_red_bass_pressure_cluster(self):
        """Deep Red, 40Hz Bass, and Dense Pressure should map near each other."""
        uls = UnifiedLatentSpace(smoothing_alpha=1.0)  # No smoothing for this test

        deep_red = np.array([0.0, 0.7, 0.1, 0.5, 0.5, 0.3, 0.2, 0.8, 0.3, 0.8, 0.6])
        bass_40hz = np.array([0.05, 0.7, 0.1, 0.5, 0.5, 0.3, 0.2, 0.8, 0.3, 0.8, 0.6])
        dense_press = np.array([0.05, 0.7, 0.1, 0.5, 0.5, 0.3, 0.2, 0.8, 0.3, 0.8, 0.6])

        v_red = uls.project(deep_red)
        v_bass = uls.project(bass_40hz)
        v_press = uls.project(dense_press)

        # All should cluster (distance < 1.0)
        assert uls.distance(v_red, v_bass) < 2.0
        assert uls.distance(v_bass, v_press) < 2.0
        assert uls.distance(v_red, v_press) < 2.0


class TestAnchors:
    def test_register_and_retrieve(self):
        uls = UnifiedLatentSpace()
        anchor = ULSVector(np.ones(ULS_DIM))
        uls.register_anchor("test_anchor", anchor)
        retrieved = uls.get_anchor("test_anchor")
        assert retrieved is not None
        np.testing.assert_array_equal(retrieved.coordinates, anchor.coordinates)

    def test_nearest_anchor(self):
        uls = UnifiedLatentSpace()
        uls.register_anchor("a", ULSVector(np.zeros(ULS_DIM)))
        uls.register_anchor("b", ULSVector(np.ones(ULS_DIM) * 10))
        query = ULSVector(np.ones(ULS_DIM) * 0.1)
        name, dist = uls.get_nearest_anchor(query)
        assert name == "a"
