"""
Adaptive Learning — On-device feedback collection and mapping optimization.

Collects user quality ratings for translations and uses gradient-free
optimization (Nelder-Mead / CMA-ES style) to tune ULS mapping weights.

All processing is on-device — no data leaves the system.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from usmp.models import ULS_DIM

logger = logging.getLogger(__name__)


@dataclass
class FeedbackEntry:
    """A single user feedback record."""
    mapping_weights: np.ndarray
    quality_score: float    # User rating [0, 1]
    input_modality: str
    output_modality: str
    timestamp: float = field(default_factory=time.time)


class FeedbackCollector:
    """
    Collects and stores user feedback for translation quality.
    """

    def __init__(self, max_entries: int = 10000) -> None:
        self._entries: List[FeedbackEntry] = []
        self._max_entries = max_entries

    def add(
        self,
        mapping_weights: np.ndarray,
        quality_score: float,
        input_modality: str = "unknown",
        output_modality: str = "unknown",
    ) -> None:
        """Record a user feedback entry."""
        quality_score = max(0.0, min(float(quality_score), 1.0))
        entry = FeedbackEntry(
            mapping_weights=np.asarray(mapping_weights, dtype=np.float64).copy(),
            quality_score=quality_score,
            input_modality=input_modality,
            output_modality=output_modality,
        )
        self._entries.append(entry)
        if len(self._entries) > self._max_entries:
            self._entries = self._entries[-self._max_entries:]
        logger.debug("Feedback recorded: score=%.2f", quality_score)

    @property
    def entries(self) -> List[FeedbackEntry]:
        return self._entries

    @property
    def count(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def average_quality(self) -> float:
        if not self._entries:
            return 0.0
        return float(np.mean([e.quality_score for e in self._entries]))


class MappingOptimizer:
    """
    Optimizes ULS mapping weights using collected feedback.

    Uses gradient-free optimization (Nelder-Mead) to find weight vectors
    that maximize user quality ratings. All computation is on-device.
    """

    def __init__(self, dim: int = ULS_DIM) -> None:
        self.dim = dim
        self.current_weights = np.ones(dim, dtype=np.float64)
        self._optimization_history: List[Tuple[float, np.ndarray]] = []

    def optimize(
        self,
        collector: FeedbackCollector,
        max_iterations: int = 100,
    ) -> np.ndarray:
        """
        Optimize mapping weights based on collected feedback.

        Returns:
            Optimized weight vector.
        """
        if collector.count < 3:
            logger.warning("Not enough feedback entries (%d) for optimization.", collector.count)
            return self.current_weights

        try:
            entries = collector.entries

            # Build dataset: weights → quality score
            X = np.array([e.mapping_weights for e in entries])
            y = np.array([e.quality_score for e in entries])

            # Objective: minimize negative quality (= maximize quality)
            def objective(w: np.ndarray) -> float:
                # Predict quality as weighted similarity to known good configs
                w = np.clip(w, 0.01, 5.0)
                similarities = np.array([
                    np.exp(-np.sum((w - xi) ** 2)) for xi in X
                ])
                pred_quality = float(np.dot(similarities, y) / (np.sum(similarities) + 1e-12))
                return -pred_quality  # minimize negative quality

            result = minimize(
                objective,
                x0=self.current_weights,
                method="Nelder-Mead",
                options={"maxiter": max_iterations, "xatol": 0.01, "fatol": 0.001},
            )

            if result.success:
                self.current_weights = np.clip(result.x, 0.01, 5.0)
                quality = -result.fun
                self._optimization_history.append((quality, self.current_weights.copy()))
                logger.info(
                    "Optimization converged: quality=%.4f, iterations=%d",
                    quality, result.nit,
                )
            else:
                logger.warning("Optimization did not converge: %s", result.message)

        except Exception as e:
            logger.error("Optimization failed: %s — keeping current weights.", e)

        return self.current_weights

    @property
    def history(self) -> List[Tuple[float, np.ndarray]]:
        return self._optimization_history

    def __repr__(self) -> str:
        return f"MappingOptimizer(dim={self.dim}, history={len(self._optimization_history)})"
