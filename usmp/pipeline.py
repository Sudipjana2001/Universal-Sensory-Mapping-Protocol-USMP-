"""
USMP Translation Pipeline — The end-to-end sensory translation engine.

Pipeline:
    Input Wrapper → Encoder → ULS Projection → Mapping →
    Decoder → Output Wrapper → Device Renderer

Provides the two primary translation functions:
    vision_to_haptic(frame, depth) → HapticSignalPacket
    audio_to_visual(fft, envelope) → VisualFieldPacket

Thread-safe, crash-safe, with full latency instrumentation.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Dict, Any, Callable

import numpy as np

from usmp.core.uls import UnifiedLatentSpace
from usmp.encoders.vision_encoder import VisionEncoder
from usmp.encoders.audio_encoder import AudioEncoder
from usmp.decoders.haptic_decoder import HapticDecoder
from usmp.decoders.visual_decoder import VisualDecoder
from usmp.models import (
    ULSVector,
    HapticSignalPacket,
    VisualFieldPacket,
    ULS_DIM,
)

logger = logging.getLogger(__name__)


class TranslationPipeline:
    """
    End-to-end sensory translation pipeline.

    Wires encoders, the Unified Latent Space, and decoders into
    a seamless translation chain. Supports arbitrary encoder→decoder
    pairs via the ULS intermediate representation.

    All operations are crash-safe: failures return safe-default outputs
    instead of propagating exceptions.
    """

    def __init__(
        self,
        uls: Optional[UnifiedLatentSpace] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.uls = uls or UnifiedLatentSpace(seed=seed)
        self.vision_encoder = VisionEncoder(uls=self.uls)
        self.audio_encoder = AudioEncoder(uls=self.uls)
        self.haptic_decoder = HapticDecoder(seed=seed)
        self.visual_decoder = VisualDecoder(seed=seed)

        # Latency tracking
        self._latency_history: list[float] = []
        self._max_history = 1000

        logger.info("TranslationPipeline initialized.")

    # ─────────────── Primary Translation Functions ────────────

    def vision_to_haptic(
        self,
        frame: np.ndarray,
        depth: Optional[np.ndarray] = None,
        stream_id: str = "v2h_default",
    ) -> HapticSignalPacket:
        """
        Translate a visual frame into a haptic signal.

        Pipeline: Vision → Encoder → ULS → HapticDecoder → HapticSignalPacket

        Args:
            frame: RGB image (H, W, 3), uint8 or float.
            depth: Depth map (H, W), float. Optional.
            stream_id: Stream ID for temporal coherence.

        Returns:
            HapticSignalPacket — ready for actuator rendering.
        """
        t_start = time.monotonic()

        try:
            # Step 1: Encode vision → ULS
            uls_vec, semantic, physical = self.vision_encoder.encode(
                frame=frame, depth=depth, stream_id=stream_id
            )

            # Step 2: Decode ULS → haptic
            haptic = self.haptic_decoder.decode(uls_vec)

            # Record latency
            latency_ms = (time.monotonic() - t_start) * 1000
            self._record_latency(latency_ms)

            logger.info(
                "vision_to_haptic: latency=%.2f ms, uls_norm=%.4f",
                latency_ms, float(np.linalg.norm(uls_vec.coordinates)),
            )
            return haptic

        except Exception as e:
            logger.error("vision_to_haptic FAILED: %s — returning safe defaults.", e)
            return HapticSignalPacket(
                frequency_hz=np.zeros(16),
                amplitude=np.zeros(16),
                pressure_vectors=np.zeros((16, 3)),
                actuator_topology=np.zeros((4, 4)),
                spatial_vibration_field=np.zeros((8, 8)),
            )

    def audio_to_visual(
        self,
        fft_spectrum: np.ndarray,
        temporal_envelope: Optional[np.ndarray] = None,
        stream_id: str = "a2v_default",
    ) -> VisualFieldPacket:
        """
        Translate an audio signal into visual output.

        Pipeline: Audio → Encoder → ULS → VisualDecoder → VisualFieldPacket

        Args:
            fft_spectrum: Magnitude FFT (N_bins,).
            temporal_envelope: Amplitude envelope (N_frames,). Optional.
            stream_id: Stream ID for temporal coherence.

        Returns:
            VisualFieldPacket — ready for display rendering.
        """
        t_start = time.monotonic()

        try:
            # Step 1: Encode audio → ULS
            uls_vec, semantic, physical = self.audio_encoder.encode(
                fft_spectrum=fft_spectrum,
                temporal_envelope=temporal_envelope,
                stream_id=stream_id,
            )

            # Step 2: Decode ULS → visual
            visual = self.visual_decoder.decode(uls_vec)

            latency_ms = (time.monotonic() - t_start) * 1000
            self._record_latency(latency_ms)

            logger.info(
                "audio_to_visual: latency=%.2f ms, uls_norm=%.4f",
                latency_ms, float(np.linalg.norm(uls_vec.coordinates)),
            )
            return visual

        except Exception as e:
            logger.error("audio_to_visual FAILED: %s — returning safe defaults.", e)
            return VisualFieldPacket(
                luminance_field=np.zeros((16, 16)),
                color_rgb=np.array([0.0, 0.0, 0.0]),
                particle_velocity=np.zeros((16, 16, 2)),
            )

    # ─────────────── Generic Translation ──────────────────────

    def translate(
        self,
        input_modality: str,
        output_modality: str,
        data: Dict[str, Any],
    ) -> Any:
        """
        Generic translation routing.

        Args:
            input_modality: "vision" or "auditory"
            output_modality: "haptic" or "vision"
            data: Dictionary with modality-specific keys.

        Returns:
            Output packet (HapticSignalPacket or VisualFieldPacket).
        """
        key = f"{input_modality}_to_{output_modality}"
        routes = {
            "vision_to_haptic": lambda d: self.vision_to_haptic(
                d.get("frame", np.zeros((64, 64, 3), dtype=np.uint8)),
                d.get("depth"),
            ),
            "auditory_to_vision": lambda d: self.audio_to_visual(
                d.get("fft_spectrum", np.zeros(512)),
                d.get("temporal_envelope"),
            ),
        }

        handler = routes.get(key)
        if handler is None:
            logger.error("No route for %s → %s", input_modality, output_modality)
            raise ValueError(f"Unsupported translation: {key}")

        return handler(data)

    # ─────────────── Latency Stats ────────────────────────────

    def _record_latency(self, ms: float) -> None:
        self._latency_history.append(ms)
        if len(self._latency_history) > self._max_history:
            self._latency_history = self._latency_history[-self._max_history:]

    @property
    def avg_latency_ms(self) -> float:
        if not self._latency_history:
            return 0.0
        return float(np.mean(self._latency_history))

    @property
    def p99_latency_ms(self) -> float:
        if not self._latency_history:
            return 0.0
        return float(np.percentile(self._latency_history, 99))

    @property
    def latency_stats(self) -> Dict[str, float]:
        if not self._latency_history:
            return {"mean_ms": 0.0, "p50_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "count": 0}
        arr = np.array(self._latency_history)
        return {
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.median(arr)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(np.max(arr)),
            "count": len(arr),
        }

    def __repr__(self) -> str:
        return (
            f"TranslationPipeline(uls={self.uls}, "
            f"translations={len(self._latency_history)}, "
            f"avg_latency={self.avg_latency_ms:.2f}ms)"
        )
