"""
Haptic Decoder — Translates ULS vectors into haptic signals.

Maps perceptual dimensions to physical actuator parameters:
    - frequency_spectrum → actuator vibration frequency
    - intensity → amplitude
    - spatial → pressure vector distribution
    - texture → spatial vibration pattern
    - entropy → randomness / jitter

Crash-safe: all outputs clamped to physically safe ranges.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import numpy as np

from usmp.models import ULSVector, HapticSignalPacket, ULS_DIM

logger = logging.getLogger(__name__)


# Physical safety limits
MAX_FREQUENCY_HZ = 500.0
MAX_AMPLITUDE = 1.0
MAX_PRESSURE_N = 10.0
ACTUATOR_GRID = (4, 4)   # 4×4 actuator layout
VIBRATION_GRID = (8, 8)   # 8×8 spatial resolution


class HapticDecoder:
    """
    Decodes ULS vectors into HapticSignalPacket.

    Maps ULS dimensions to haptic output:
        dim[0] frequency_spectrum  → base vibration frequency
        dim[1] intensity_energy    → amplitude scaling
        dim[2] temporal_dynamics   → frequency modulation depth
        dim[3:6] spatial           → pressure vector field
        dim[6] texture             → spatial vibration pattern
        dim[7] structural_density  → pressure magnitude
        dim[8] entropy             → randomness / jitter
        dim[9] emotional_resonance → warmth overlay (low-freq buzz)
        dim[10] cognitive_salience → peak actuator focus
    """

    def __init__(
        self,
        actuator_grid: Tuple[int, int] = ACTUATOR_GRID,
        vibration_grid: Tuple[int, int] = VIBRATION_GRID,
        seed: Optional[int] = None,
    ) -> None:
        self.actuator_grid = actuator_grid
        self.vibration_grid = vibration_grid
        self.n_actuators = actuator_grid[0] * actuator_grid[1]
        self._rng = np.random.default_rng(seed)

    def decode(self, uls_vector: ULSVector) -> HapticSignalPacket:
        """
        Decode a ULS vector into a haptic signal.

        Args:
            uls_vector: Point in the Unified Latent Space.

        Returns:
            HapticSignalPacket with all fields populated and clamped.
        """
        t0 = time.monotonic()

        try:
            c = uls_vector.coordinates
            conf = uls_vector.confidence

            # 1. Base frequency (20–500 Hz range)
            base_freq = 20.0 + abs(float(c[0])) * (MAX_FREQUENCY_HZ - 20.0)
            # Modulate by temporal dynamics
            mod_depth = abs(float(c[2])) * 0.3
            freq_per_actuator = np.full(self.n_actuators, base_freq) * (
                1.0 + mod_depth * np.sin(np.linspace(0, 2 * np.pi, self.n_actuators))
            )
            freq_per_actuator = np.clip(freq_per_actuator, 0.0, MAX_FREQUENCY_HZ)

            # 2. Amplitude from intensity (scaled by confidence)
            base_amplitude = np.clip(abs(float(c[1])), 0, MAX_AMPLITUDE)
            salience_focus = abs(float(c[10]))
            amp_per_actuator = np.full(self.n_actuators, base_amplitude)
            # Focus amplitude on center actuators if high salience
            center = self.n_actuators // 2
            for i in range(self.n_actuators):
                dist_from_center = abs(i - center) / max(self.n_actuators, 1)
                amp_per_actuator[i] *= (1.0 - salience_focus * dist_from_center * 0.5)
            amp_per_actuator = np.clip(amp_per_actuator, 0, MAX_AMPLITUDE)

            # 3. Pressure vectors from spatial dims (3D force per actuator)
            spatial = np.array([float(c[3]), float(c[4]), float(c[5])])
            pressure_base = spatial * MAX_PRESSURE_N * abs(float(c[7]))  # scale by density
            pressure_vectors = np.tile(pressure_base, (self.n_actuators, 1))
            # Add per-actuator variation
            variation = self._rng.uniform(-0.1, 0.1, pressure_vectors.shape)
            pressure_vectors += variation * abs(float(c[8]))  # entropy = jitter
            pressure_vectors = np.clip(pressure_vectors, -MAX_PRESSURE_N, MAX_PRESSURE_N)

            # 4. Actuator topology (2D intensity map)
            topo = np.zeros(self.actuator_grid, dtype=np.float64)
            for i in range(self.actuator_grid[0]):
                for j in range(self.actuator_grid[1]):
                    ni = i / max(self.actuator_grid[0] - 1, 1)
                    nj = j / max(self.actuator_grid[1] - 1, 1)
                    # Spatial gradient
                    topo[i, j] = (
                        abs(float(c[3])) * (1 - ni)
                        + abs(float(c[4])) * (1 - nj)
                        + abs(float(c[1])) * 0.5
                    )
            topo = np.clip(topo / (topo.max() + 1e-12), 0, 1)

            # 5. Spatial vibration field (higher resolution)
            vib = np.zeros(self.vibration_grid, dtype=np.float64)
            texture = abs(float(c[6]))
            entropy = abs(float(c[8]))
            for i in range(self.vibration_grid[0]):
                for j in range(self.vibration_grid[1]):
                    ni = i / max(self.vibration_grid[0] - 1, 1)
                    nj = j / max(self.vibration_grid[1] - 1, 1)
                    # Texture creates periodic patterns; entropy adds noise
                    pattern = np.sin(texture * 10 * ni) * np.cos(texture * 10 * nj)
                    noise = self._rng.uniform(-entropy * 0.3, entropy * 0.3)
                    vib[i, j] = abs(pattern) * base_amplitude + noise
            vib = np.clip(vib, 0, 1)

            # 6. Emotional warmth overlay: add low-freq buzz
            warmth = abs(float(c[9]))
            if warmth > 0.5:
                freq_per_actuator += warmth * 15.0  # add gentle 15Hz component
                freq_per_actuator = np.clip(freq_per_actuator, 0, MAX_FREQUENCY_HZ)

            packet = HapticSignalPacket(
                frequency_hz=freq_per_actuator,
                amplitude=amp_per_actuator,
                pressure_vectors=pressure_vectors,
                actuator_topology=topo,
                spatial_vibration_field=vib,
                duration_ms=20.0,
                uls_source=uls_vector,
            )

        except Exception as e:
            logger.error("HapticDecoder.decode failed: %s — returning safe defaults.", e)
            packet = HapticSignalPacket(
                frequency_hz=np.zeros(self.n_actuators),
                amplitude=np.zeros(self.n_actuators),
                pressure_vectors=np.zeros((self.n_actuators, 3)),
                actuator_topology=np.zeros(self.actuator_grid),
                spatial_vibration_field=np.zeros(self.vibration_grid),
                uls_source=uls_vector,
            )

        elapsed = (time.monotonic() - t0) * 1000
        logger.debug("HapticDecoder: decoded in %.2f ms", elapsed)
        return packet
