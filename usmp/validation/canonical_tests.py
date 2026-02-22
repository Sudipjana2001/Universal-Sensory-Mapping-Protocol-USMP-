"""
Canonical Mapping Tests — Automated validation of cross-modal alignment.

Verifies that perceptually equivalent stimuli across modalities map to
the same region of the Unified Latent Space.

Canonical example:
    Deep Red (Visual) ≈ 40Hz Bass (Auditory) ≈ Dense Pressure (Haptic)
    → must cluster in ULS.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np

from usmp.models import ULSVector, ULS_DIM
from usmp.core.uls import UnifiedLatentSpace
from usmp.validation.metrics import cross_modal_consistency_score

logger = logging.getLogger(__name__)


# ─── Canonical Percept Definitions ─────────────────────────

# Each canonical percept is defined as a hand-crafted feature vector
# representing the "ideal" position in the 11-D ULS.
CANONICAL_PERCEPTS: Dict[str, Dict[str, np.ndarray]] = {
    "deep_red_bass_pressure": {
        "vision": np.array([
            0.0,   # frequency: red hue (low end)
            0.7,   # intensity: moderate-high
            0.1,   # temporal: slow/steady
            0.5, 0.5, 0.3,  # spatial: centered, near
            0.2,   # texture: smooth
            0.8,   # structural density: dense
            0.3,   # entropy: low
            0.8,   # emotional resonance: warm
            0.6,   # cognitive salience: moderate
        ], dtype=np.float64),
        "audio": np.array([
            0.05,  # frequency: 40Hz bass (low)
            0.7,   # intensity: moderate-high
            0.1,   # temporal: steady
            0.5, 0.5, 0.3,
            0.2,   # texture: smooth
            0.8,   # structural density: dense
            0.3,   # entropy: low
            0.8,   # emotional resonance: deep
            0.6,
        ], dtype=np.float64),
        "haptic": np.array([
            0.05,  # frequency: low vibration
            0.7,   # intensity: firm
            0.1,   # temporal: constant
            0.5, 0.5, 0.3,
            0.2,   # texture: smooth
            0.8,   # structural density: dense pressure
            0.3,   # entropy: low
            0.8,   # emotional resonance: heavy
            0.6,
        ], dtype=np.float64),
    },
    "bright_white_high_pitch_tingle": {
        "vision": np.array([
            0.5, 0.95, 0.8,
            0.5, 0.5, 0.5,
            0.8, 0.2, 0.7,
            0.3, 0.9,
        ], dtype=np.float64),
        "audio": np.array([
            0.9, 0.8, 0.8,
            0.5, 0.5, 0.5,
            0.8, 0.2, 0.7,
            0.3, 0.9,
        ], dtype=np.float64),
        "haptic": np.array([
            0.9, 0.5, 0.8,
            0.5, 0.5, 0.5,
            0.8, 0.2, 0.7,
            0.3, 0.9,
        ], dtype=np.float64),
    },
}


def run_canonical_tests(
    uls: UnifiedLatentSpace | None = None,
) -> Dict[str, Dict[str, float]]:
    """
    Run all canonical mapping alignment tests.

    Returns:
        Dictionary of {percept_name: {metric: value}}.
    """
    if uls is None:
        uls = UnifiedLatentSpace()

    results: Dict[str, Dict[str, float]] = {}

    for percept_name, modality_features in CANONICAL_PERCEPTS.items():
        logger.info("Testing canonical percept: '%s'", percept_name)

        # Project each modality's features into ULS
        vectors: Dict[str, ULSVector] = {}
        for modality, features in modality_features.items():
            vec = uls.project(features, stream_id=f"canonical_{percept_name}_{modality}")
            vectors[modality] = vec

        # Compute pairwise distances
        modalities = list(vectors.keys())
        distances = {}
        for i in range(len(modalities)):
            for j in range(i + 1, len(modalities)):
                mi, mj = modalities[i], modalities[j]
                d = uls.distance(vectors[mi], vectors[mj])
                distances[f"{mi}_vs_{mj}"] = d

        # Compute CMCS across all modality pairs
        all_vecs = list(vectors.values())
        cmcs = cross_modal_consistency_score(
            all_vecs[:len(all_vecs)//2 + 1],
            all_vecs[len(all_vecs)//2:],
        )

        results[percept_name] = {
            **distances,
            "cmcs": cmcs,
            "max_distance": max(distances.values()) if distances else 0.0,
            "passed": max(distances.values()) < 2.0 if distances else True,
        }

        status = "✓ PASS" if results[percept_name]["passed"] else "✗ FAIL"
        logger.info("  %s — max_dist=%.4f, cmcs=%.4f", status,
                     results[percept_name]["max_distance"], cmcs)

    return results
