"""
Tests for the Translation Pipeline.

Validates:
    - vision_to_haptic returns a valid HapticSignalPacket
    - audio_to_visual returns a valid VisualFieldPacket
    - All output fields are within physical bounds
    - End-to-end latency is reasonable
    - Crash safety with bad inputs
"""

import numpy as np
import pytest
from usmp.pipeline import TranslationPipeline
from usmp.models import HapticSignalPacket, VisualFieldPacket


@pytest.fixture
def pipeline():
    return TranslationPipeline(seed=42)


class TestVisionToHaptic:
    def test_returns_haptic_packet(self, pipeline):
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = pipeline.vision_to_haptic(frame)
        assert isinstance(result, HapticSignalPacket)

    def test_with_depth(self, pipeline):
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        depth = np.random.rand(64, 64).astype(np.float64)
        result = pipeline.vision_to_haptic(frame, depth)
        assert isinstance(result, HapticSignalPacket)

    def test_frequency_bounds(self, pipeline):
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = pipeline.vision_to_haptic(frame)
        assert np.all(result.frequency_hz >= 0.0)
        assert np.all(result.frequency_hz <= 1000.0)

    def test_amplitude_bounds(self, pipeline):
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = pipeline.vision_to_haptic(frame)
        assert np.all(result.amplitude >= 0.0)
        assert np.all(result.amplitude <= 1.0)

    def test_vibration_field_bounds(self, pipeline):
        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = pipeline.vision_to_haptic(frame)
        assert np.all(result.spatial_vibration_field >= 0.0)
        assert np.all(result.spatial_vibration_field <= 1.0)

    def test_crash_safety_bad_frame(self, pipeline):
        """Invalid frame should not crash, should return safe defaults."""
        result = pipeline.vision_to_haptic(np.array([]))
        assert isinstance(result, HapticSignalPacket)

    def test_crash_safety_nan_frame(self, pipeline):
        frame = np.full((32, 32, 3), np.nan)
        result = pipeline.vision_to_haptic(frame)
        assert isinstance(result, HapticSignalPacket)
        assert np.all(np.isfinite(result.frequency_hz))

    def test_latency(self, pipeline):
        """Pipeline latency should be < 100ms for Python prototype."""
        frame = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
        for _ in range(10):
            pipeline.vision_to_haptic(frame)
        assert pipeline.avg_latency_ms < 100.0


class TestAudioToVisual:
    def test_returns_visual_packet(self, pipeline):
        fft = np.random.rand(512) * 100
        result = pipeline.audio_to_visual(fft)
        assert isinstance(result, VisualFieldPacket)

    def test_with_envelope(self, pipeline):
        fft = np.random.rand(512) * 100
        envelope = np.random.rand(100)
        result = pipeline.audio_to_visual(fft, envelope)
        assert isinstance(result, VisualFieldPacket)

    def test_color_bounds(self, pipeline):
        fft = np.random.rand(512) * 100
        result = pipeline.audio_to_visual(fft)
        assert np.all(result.color_rgb >= 0.0)
        assert np.all(result.color_rgb <= 1.0)

    def test_luminance_bounds(self, pipeline):
        fft = np.random.rand(512) * 100
        result = pipeline.audio_to_visual(fft)
        assert np.all(result.luminance_field >= 0.0)
        assert np.all(result.luminance_field <= 1.0)

    def test_crash_safety_bad_fft(self, pipeline):
        result = pipeline.audio_to_visual(np.array([]))
        assert isinstance(result, VisualFieldPacket)

    def test_crash_safety_nan_fft(self, pipeline):
        fft = np.full(256, np.nan)
        result = pipeline.audio_to_visual(fft)
        assert isinstance(result, VisualFieldPacket)
        assert np.all(np.isfinite(result.color_rgb))


class TestGenericTranslate:
    def test_vision_to_haptic_route(self, pipeline):
        result = pipeline.translate("vision", "haptic", {
            "frame": np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8),
        })
        assert isinstance(result, HapticSignalPacket)

    def test_audio_to_vision_route(self, pipeline):
        result = pipeline.translate("auditory", "vision", {
            "fft_spectrum": np.random.rand(512) * 100,
        })
        assert isinstance(result, VisualFieldPacket)

    def test_unsupported_route(self, pipeline):
        with pytest.raises(ValueError):
            pipeline.translate("haptic", "auditory", {})


class TestLatencyStats:
    def test_empty_stats(self):
        pipeline = TranslationPipeline()
        stats = pipeline.latency_stats
        assert stats["count"] == 0

    def test_stats_after_translations(self, pipeline):
        for _ in range(5):
            pipeline.vision_to_haptic(
                np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
            )
        stats = pipeline.latency_stats
        assert stats["count"] == 5
        assert stats["mean_ms"] > 0
