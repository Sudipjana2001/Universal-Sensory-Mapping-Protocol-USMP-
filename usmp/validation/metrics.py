"""
Perceptual Validation Metrics — Psychophysics-grounded quality measures.

Provides quantitative metrics to evaluate whether cross-modal translations
are perceptually meaningful, not just numerically correct.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from usmp.models import ULSVector, ULS_DIM

logger = logging.getLogger(__name__)


def cross_modal_consistency_score(
    group_a: List[ULSVector],
    group_b: List[ULSVector],
) -> float:
    """
    Cross-Modal Consistency Score (CMCS).

    Measures how well two groups of ULS vectors (from different modalities
    but representing the same percept) cluster together.

    Returns:
        Score in [0, 1]. Higher = better cross-modal alignment.
    """
    if not group_a or not group_b:
        return 0.0

    try:
        coords_a = np.array([v.coordinates for v in group_a])
        coords_b = np.array([v.coordinates for v in group_b])

        centroid_a = np.mean(coords_a, axis=0)
        centroid_b = np.mean(coords_b, axis=0)

        inter_dist = float(np.linalg.norm(centroid_a - centroid_b))
        intra_a = float(np.mean([np.linalg.norm(c - centroid_a) for c in coords_a]))
        intra_b = float(np.mean([np.linalg.norm(c - centroid_b) for c in coords_b]))
        intra_avg = (intra_a + intra_b) / 2.0 + 1e-12

        # Consistency = 1 / (1 + inter/intra) — higher when inter << intra
        score = 1.0 / (1.0 + inter_dist / intra_avg)
        return float(np.clip(score, 0, 1))

    except Exception as e:
        logger.error("CMCS computation failed: %s", e)
        return 0.0


def perceptual_fidelity_index(
    original: ULSVector,
    reconstructed: ULSVector,
) -> float:
    """
    Perceptual Fidelity Index (PFI).

    Measures information preservation through an encode → decode → re-encode
    cycle. Compares original ULS vector to reconstructed ULS vector.

    Returns:
        Score in [0, 1]. Higher = better fidelity.
    """
    try:
        diff = original.coordinates - reconstructed.coordinates
        mse = float(np.mean(diff ** 2))
        # Convert MSE to [0, 1] fidelity score
        return float(np.exp(-mse))
    except Exception as e:
        logger.error("PFI computation failed: %s", e)
        return 0.0


def temporal_coherence_score(
    sequence: List[ULSVector],
) -> float:
    """
    Temporal Coherence Score (TCS).

    Evaluates the smoothness of successive ULS translations.
    Penalizes sudden jumps that would be perceptually jarring.

    Returns:
        Score in [0, 1]. Higher = smoother transitions.
    """
    if len(sequence) < 2:
        return 1.0

    try:
        coords = np.array([v.coordinates for v in sequence])
        diffs = np.diff(coords, axis=0)
        velocities = np.linalg.norm(diffs, axis=1)

        # Smoothness = 1 - normalized std of velocity
        if velocities.max() < 1e-12:
            return 1.0

        velocity_std = float(np.std(velocities))
        velocity_mean = float(np.mean(velocities)) + 1e-12
        cv = velocity_std / velocity_mean  # coefficient of variation

        return float(np.clip(1.0 / (1.0 + cv), 0, 1))

    except Exception as e:
        logger.error("TCS computation failed: %s", e)
        return 0.0


def weber_fraction_compliance(
    stimuli: List[ULSVector],
    responses: List[ULSVector],
    dimension: int = 1,  # default: intensity
) -> float:
    """
    Weber Fraction Compliance.

    Checks if the mapping respects Weber's law: the just-noticeable
    difference (JND) should be proportional to stimulus magnitude.

    ΔR / R = k (Weber's constant)

    Returns:
        Score in [0, 1]. Higher = better Weber compliance.
    """
    if len(stimuli) != len(responses) or len(stimuli) < 3:
        return 0.0

    try:
        dim = min(dimension, ULS_DIM - 1)
        s_vals = np.array([v.coordinates[dim] for v in stimuli])
        r_vals = np.array([v.coordinates[dim] for v in responses])

        # Sort by stimulus intensity
        order = np.argsort(s_vals)
        s_sorted = s_vals[order]
        r_sorted = r_vals[order]

        # Compute Weber fractions: ΔR / R
        fractions = []
        for i in range(1, len(s_sorted)):
            delta_r = abs(r_sorted[i] - r_sorted[i - 1])
            r_base = abs(r_sorted[i - 1]) + 1e-12
            fractions.append(delta_r / r_base)

        fractions = np.array(fractions)
        if len(fractions) == 0:
            return 0.0

        # Weber compliance = 1 - normalized variance of fractions
        # (perfectly constant fractions = perfect compliance)
        cv = float(np.std(fractions)) / (float(np.mean(fractions)) + 1e-12)
        return float(np.clip(1.0 / (1.0 + cv), 0, 1))

    except Exception as e:
        logger.error("Weber fraction compliance failed: %s", e)
        return 0.0
