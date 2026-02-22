"""
Tests for perceptual validation metrics and canonical tests.
"""

import numpy as np
import pytest
from usmp.models import ULSVector, ULS_DIM
from usmp.validation.metrics import (
    cross_modal_consistency_score,
    perceptual_fidelity_index,
    temporal_coherence_score,
    weber_fraction_compliance,
)
from usmp.validation.canonical_tests import run_canonical_tests


class TestCMCS:
    def test_identical_groups(self):
        vecs = [ULSVector(np.ones(ULS_DIM)) for _ in range(5)]
        score = cross_modal_consistency_score(vecs, vecs)
        assert score > 0.5

    def test_distant_groups(self):
        a = [ULSVector(np.zeros(ULS_DIM)) for _ in range(5)]
        b = [ULSVector(np.ones(ULS_DIM) * 100) for _ in range(5)]
        score = cross_modal_consistency_score(a, b)
        assert score < 0.5

    def test_empty_groups(self):
        assert cross_modal_consistency_score([], []) == 0.0


class TestPFI:
    def test_perfect_fidelity(self):
        v = ULSVector(np.random.rand(ULS_DIM))
        assert perceptual_fidelity_index(v, v) == pytest.approx(1.0)

    def test_low_fidelity(self):
        a = ULSVector(np.zeros(ULS_DIM))
        b = ULSVector(np.ones(ULS_DIM) * 10)
        assert perceptual_fidelity_index(a, b) < 0.01


class TestTCS:
    def test_smooth_sequence(self):
        coords = np.linspace(0, 1, 20)
        sequence = [
            ULSVector(np.full(ULS_DIM, v)) for v in coords
        ]
        score = temporal_coherence_score(sequence)
        assert score > 0.5

    def test_single_vector(self):
        assert temporal_coherence_score([ULSVector(np.zeros(ULS_DIM))]) == 1.0

    def test_empty_sequence(self):
        assert temporal_coherence_score([]) == 1.0


class TestWeberFraction:
    def test_perfect_compliance(self):
        """Linear mapping should have decent Weber compliance."""
        stimuli = [ULSVector(np.full(ULS_DIM, i * 0.1)) for i in range(1, 11)]
        responses = [ULSVector(np.full(ULS_DIM, i * 0.2)) for i in range(1, 11)]
        score = weber_fraction_compliance(stimuli, responses, dimension=1)
        assert score > 0.3

    def test_too_few_samples(self):
        assert weber_fraction_compliance([], [], dimension=0) == 0.0


class TestCanonicalTests:
    def test_run_canonical_tests(self):
        results = run_canonical_tests()
        assert len(results) > 0
        for name, metrics in results.items():
            assert "cmcs" in metrics
            assert "max_distance" in metrics
            assert "passed" in metrics
