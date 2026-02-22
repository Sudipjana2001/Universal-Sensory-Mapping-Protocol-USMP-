"""
Visual Decoder — Translates ULS vectors into visual output signals.

Maps perceptual dimensions to visual rendering parameters:
    - frequency → color hue
    - intensity → luminance
    - spatial → particle velocity field
    - entropy → animation complexity

Crash-safe: all outputs clamped to [0, 1] ranges or safe defaults.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import numpy as np

from usmp.models import ULSVector, VisualFieldPacket, ULS_DIM

logger = logging.getLogger(__name__)

VISUAL_GRID = (16, 16)


class VisualDecoder:
    """
    Decodes ULS vectors into VisualFieldPacket.

    Maps ULS dimensions to visual output:
        dim[0] frequency_spectrum  → primary hue (HSV → RGB)
        dim[1] intensity_energy    → luminance field brightness
        dim[2] temporal_dynamics   → animation speed
        dim[3:6] spatial           → particle velocity direction
        dim[6] texture             → luminance pattern modulation
        dim[7] structural_density  → opacity / fill density
        dim[8] entropy             → particle turbulence
        dim[9] emotional_resonance → color saturation warmth
        dim[10] cognitive_salience → spotlight focus
    """

    def __init__(
        self,
        grid_size: Tuple[int, int] = VISUAL_GRID,
        seed: Optional[int] = None,
    ) -> None:
        self.grid_size = grid_size
        self._rng = np.random.default_rng(seed)

    def decode(self, uls_vector: ULSVector) -> VisualFieldPacket:
        """
        Decode a ULS vector into a visual field signal.

        Args:
            uls_vector: Point in the Unified Latent Space.

        Returns:
            VisualFieldPacket with luminance, color, particle velocity, etc.
        """
        t0 = time.monotonic()

        try:
            c = uls_vector.coordinates

            # ─── 1. Primary color from hue + warmth ───
            hue = abs(float(c[0]))  # [0, 1] → hue
            saturation = 0.5 + 0.5 * abs(float(c[9]))  # emotional resonance → sat
            value = np.clip(abs(float(c[1])), 0.1, 1.0)  # intensity → brightness
            r, g, b = self._hsv_to_rgb(hue, saturation, value)
            color_rgb = np.array([r, g, b], dtype=np.float64)

            # ─── 2. Luminance field ───
            h, w = self.grid_size
            luminance = np.zeros((h, w), dtype=np.float64)
            texture = abs(float(c[6]))
            salience = abs(float(c[10]))
            base_lum = abs(float(c[1]))

            for i in range(h):
                for j in range(w):
                    ni = i / max(h - 1, 1)
                    nj = j / max(w - 1, 1)
                    # Base luminance + texture pattern
                    pattern = np.sin(texture * 8 * ni) * np.cos(texture * 8 * nj)
                    # Spotlight from salience
                    dist = np.sqrt((ni - 0.5) ** 2 + (nj - 0.5) ** 2)
                    spotlight = np.exp(-salience * 5 * dist)
                    luminance[i, j] = base_lum * 0.5 + abs(pattern) * 0.3 + spotlight * 0.2

            luminance = np.clip(luminance, 0, 1)

            # ─── 3. Particle velocity field ───
            velocity = np.zeros((h, w, 2), dtype=np.float64)
            spatial = np.array([float(c[3]), float(c[4])], dtype=np.float64)
            entropy = abs(float(c[8]))

            for i in range(h):
                for j in range(w):
                    ni = i / max(h - 1, 1) - 0.5
                    nj = j / max(w - 1, 1) - 0.5
                    # Base flow from spatial dims
                    vx = spatial[0] * nj + entropy * self._rng.uniform(-0.1, 0.1)
                    vy = spatial[1] * ni + entropy * self._rng.uniform(-0.1, 0.1)
                    velocity[i, j, 0] = vx
                    velocity[i, j, 1] = vy

            # ─── 4. Animation speed from temporal dynamics ───
            animation_speed = 0.5 + abs(float(c[2])) * 2.0
            animation_speed = np.clip(animation_speed, 0.1, 10.0)

            # ─── 5. Opacity from structural density ───
            opacity = 0.3 + 0.7 * abs(float(c[7]))
            opacity = np.clip(opacity, 0, 1)

            packet = VisualFieldPacket(
                luminance_field=luminance,
                color_rgb=color_rgb,
                particle_velocity=velocity,
                animation_speed=float(animation_speed),
                opacity=float(opacity),
                uls_source=uls_vector,
            )

        except Exception as e:
            logger.error("VisualDecoder.decode failed: %s — using safe defaults.", e)
            packet = VisualFieldPacket(
                luminance_field=np.zeros(self.grid_size),
                color_rgb=np.array([0.0, 0.0, 0.0]),
                particle_velocity=np.zeros((*self.grid_size, 2)),
                animation_speed=1.0,
                opacity=1.0,
                uls_source=uls_vector,
            )

        elapsed = (time.monotonic() - t0) * 1000
        logger.debug("VisualDecoder: decoded in %.2f ms", elapsed)
        return packet

    @staticmethod
    def _hsv_to_rgb(h: float, s: float, v: float) -> Tuple[float, float, float]:
        """Convert HSV [0,1] to RGB [0,1]. Crash-safe."""
        try:
            h = abs(h) % 1.0
            s = np.clip(s, 0, 1)
            v = np.clip(v, 0, 1)
            if s == 0:
                return (v, v, v)
            i = int(h * 6.0)
            f = h * 6.0 - i
            p = v * (1.0 - s)
            q = v * (1.0 - s * f)
            t = v * (1.0 - s * (1.0 - f))
            i %= 6
            if i == 0: return (v, t, p)
            elif i == 1: return (q, v, p)
            elif i == 2: return (p, v, t)
            elif i == 3: return (p, q, v)
            elif i == 4: return (t, p, v)
            else: return (v, p, q)
        except Exception:
            return (0.0, 0.0, 0.0)
