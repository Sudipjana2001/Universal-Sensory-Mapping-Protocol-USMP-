"""
Visualization Dashboard — Real-time ULS state visualization.

Provides matplotlib-based plots for debugging, demos, and research:
    - ULS embedding scatter (PCA 2D projection)
    - Per-dimension heatmap
    - Latency sparkline
    - Confidence gauge
"""

from __future__ import annotations

import logging
from typing import List, Optional, Dict

import numpy as np

logger = logging.getLogger(__name__)

# Lazy import matplotlib to avoid crashes on headless systems
_MPL_AVAILABLE = False
try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend (safe for servers)
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    _MPL_AVAILABLE = True
except ImportError:
    logger.warning("matplotlib not available — visualization disabled.")


from usmp.models import ULSVector, ULS_DIMENSIONS, ULS_DIM


def plot_uls_scatter(
    vectors: List[ULSVector],
    labels: Optional[List[str]] = None,
    title: str = "ULS Embedding Space (PCA 2D)",
    save_path: Optional[str] = None,
) -> Optional[Figure]:
    """
    Plot ULS vectors as a 2D scatter (PCA projection).

    Args:
        vectors: List of ULS vectors to plot.
        labels: Optional labels for each vector.
        title: Plot title.
        save_path: If set, save the figure to this path.

    Returns:
        matplotlib Figure, or None if matplotlib is unavailable.
    """
    if not _MPL_AVAILABLE:
        logger.warning("Cannot plot: matplotlib not available.")
        return None

    if not vectors:
        logger.warning("No vectors to plot.")
        return None

    try:
        coords = np.array([v.coordinates for v in vectors])

        # PCA 2D projection
        mean = np.mean(coords, axis=0)
        centered = coords - mean
        cov = np.cov(centered.T) if coords.shape[0] > 1 else np.eye(ULS_DIM)
        # Guard against singular covariance
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            top2 = eigenvectors[:, -2:]
            projected = centered @ top2
        except np.linalg.LinAlgError:
            projected = centered[:, :2]

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        scatter = ax.scatter(projected[:, 0], projected[:, 1], c=range(len(vectors)),
                             cmap="viridis", s=60, edgecolors="black", linewidths=0.5)

        if labels:
            for i, label in enumerate(labels[:len(vectors)]):
                ax.annotate(label, (projected[i, 0], projected[i, 1]),
                            fontsize=8, ha="center", va="bottom")

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(True, alpha=0.3)
        plt.colorbar(scatter, label="Index")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info("ULS scatter saved to: %s", save_path)

        return fig

    except Exception as e:
        logger.error("plot_uls_scatter failed: %s", e)
        return None


def plot_dimension_heatmap(
    vectors: List[ULSVector],
    labels: Optional[List[str]] = None,
    title: str = "ULS Dimension Heatmap",
    save_path: Optional[str] = None,
) -> Optional[Figure]:
    """
    Plot a heatmap of ULS dimensions across multiple vectors.
    """
    if not _MPL_AVAILABLE or not vectors:
        return None

    try:
        coords = np.array([v.coordinates for v in vectors])

        fig, ax = plt.subplots(1, 1, figsize=(12, max(3, len(vectors) * 0.4)))
        im = ax.imshow(coords, aspect="auto", cmap="RdYlBu_r", vmin=-2, vmax=2)

        ax.set_yticks(range(len(vectors)))
        ax.set_yticklabels(labels or [f"Vec {i}" for i in range(len(vectors))], fontsize=9)
        ax.set_xticks(range(ULS_DIM))
        ax.set_xticklabels([d[:8] for d in ULS_DIMENSIONS], rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=14, fontweight="bold")
        plt.colorbar(im, label="Value")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    except Exception as e:
        logger.error("plot_dimension_heatmap failed: %s", e)
        return None


def plot_latency_sparkline(
    latencies_ms: List[float],
    title: str = "Translation Latency",
    save_path: Optional[str] = None,
) -> Optional[Figure]:
    """
    Plot a latency time series with p50/p99 reference lines.
    """
    if not _MPL_AVAILABLE or not latencies_ms:
        return None

    try:
        arr = np.array(latencies_ms)
        fig, ax = plt.subplots(1, 1, figsize=(10, 3))
        ax.plot(arr, color="#2196F3", linewidth=1, alpha=0.8)
        ax.axhline(np.median(arr), color="#4CAF50", linestyle="--", linewidth=1, label=f"p50: {np.median(arr):.1f}ms")
        ax.axhline(np.percentile(arr, 99), color="#FF5722", linestyle="--", linewidth=1, label=f"p99: {np.percentile(arr, 99):.1f}ms")
        ax.axhline(20.0, color="#F44336", linestyle=":", linewidth=1.5, label="Target: 20ms")
        ax.set_ylabel("Latency (ms)")
        ax.set_xlabel("Translation #")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    except Exception as e:
        logger.error("plot_latency_sparkline failed: %s", e)
        return None
