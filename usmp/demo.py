"""
USMP Demo — Runnable demonstration of the full translation pipeline.

Generates synthetic sensory inputs, runs both translation pipelines
(Vision→Haptic, Audio→Visual), and prints results with latency data.

Usage:
    python -m usmp.demo
"""

from __future__ import annotations

import time
import logging
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)


def main() -> None:
    from usmp.pipeline import TranslationPipeline
    from usmp.validation.canonical_tests import run_canonical_tests
    from usmp.calibration.profiles import low_vision_profile
    from usmp.calibration.calibrator import SensoryCalibrator

    print()
    print("╔" + "═" * 58 + "╗")
    print("║   USMP — Universal Sensory Mapping Protocol Demo          ║")
    print("║   Synthetic Perception Infrastructure                     ║")
    print("╚" + "═" * 58 + "╝")

    pipeline = TranslationPipeline(seed=42)

    # ─── Demo 1: Vision → Haptic ──────────────────────────────

    print("\n━━━ Demo 1: Vision → Haptic Translation ━━━━━━━━━━━━━━━━")

    # Synthetic deep-red, high-intensity frame
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    frame[:, :, 0] = 200  # Strong red channel
    frame[:, :, 1] = 30
    frame[:, :, 2] = 30

    # Synthetic depth map (closer in center)
    y, x = np.mgrid[0:128, 0:128]
    depth = 1.0 - np.exp(-((x - 64)**2 + (y - 64)**2) / 2000.0)
    depth = depth.astype(np.float64)

    haptic = pipeline.vision_to_haptic(frame, depth)

    print(f"  Input:  128×128 deep-red frame + depth map")
    print(f"  Output: HapticSignalPacket")
    print(f"    Frequencies:       {haptic.frequency_hz[:4].round(1)}... Hz")
    print(f"    Amplitudes:        {haptic.amplitude[:4].round(3)}...")
    print(f"    Pressure (act #0): {haptic.pressure_vectors[0].round(3)} N")
    print(f"    Topology shape:    {haptic.actuator_topology.shape}")
    print(f"    Vibration field:   {haptic.spatial_vibration_field.shape}")
    print(f"    Latency:           {pipeline.avg_latency_ms:.2f} ms")

    # ─── Demo 2: Audio → Visual ──────────────────────────────

    print("\n━━━ Demo 2: Audio → Visual Translation ━━━━━━━━━━━━━━━━━")

    # Synthetic 40Hz bass FFT (strong low frequencies)
    fft = np.zeros(512, dtype=np.float64)
    fft[:20] = np.linspace(100, 50, 20)  # Strong bass
    fft[20:50] = np.linspace(50, 10, 30)  # Mid falloff
    fft[50:] = np.random.rand(462) * 5    # Noise floor

    envelope = np.abs(np.sin(np.linspace(0, 4 * np.pi, 100))) * 0.8

    visual = pipeline.audio_to_visual(fft, envelope)

    print(f"  Input:  512-bin FFT (40Hz bass dominant) + envelope")
    print(f"  Output: VisualFieldPacket")
    print(f"    Color RGB:         [{visual.color_rgb[0]:.3f}, {visual.color_rgb[1]:.3f}, {visual.color_rgb[2]:.3f}]")
    print(f"    Luminance field:   {visual.luminance_field.shape}")
    print(f"    Lum range:         [{visual.luminance_field.min():.3f}, {visual.luminance_field.max():.3f}]")
    print(f"    Animation speed:   {visual.animation_speed:.2f}")
    print(f"    Opacity:           {visual.opacity:.2f}")
    print(f"    Latency:           {pipeline.avg_latency_ms:.2f} ms")

    # ─── Demo 3: Batch Translation + Latency ─────────────────

    print("\n━━━ Demo 3: Batch Performance (100 translations) ━━━━━━━")

    for i in range(100):
        frame_rand = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        pipeline.vision_to_haptic(frame_rand)

    stats = pipeline.latency_stats
    print(f"  Translations:  {stats['count']}")
    print(f"  Mean latency:  {stats['mean_ms']:.2f} ms")
    print(f"  P50 latency:   {stats['p50_ms']:.2f} ms")
    print(f"  P99 latency:   {stats['p99_ms']:.2f} ms")
    print(f"  Max latency:   {stats['max_ms']:.2f} ms")

    # ─── Demo 4: Calibration ─────────────────────────────────

    print("\n━━━ Demo 4: Accessibility Calibration ━━━━━━━━━━━━━━━━━━")

    profile = low_vision_profile()
    calibrator = SensoryCalibrator(profile)
    print(f"  Profile:  {profile.name}")
    print(f"  Weights:  {profile.dimension_weights[:6].round(2)}...")

    # ─── Demo 5: Canonical Validation ─────────────────────────

    print("\n━━━ Demo 5: Cross-Modal Canonical Validation ━━━━━━━━━━━")
    results = run_canonical_tests()
    for name, metrics in results.items():
        status = "✓" if metrics["passed"] else "✗"
        print(f"  {status} {name}: max_dist={metrics['max_distance']:.4f}, cmcs={metrics['cmcs']:.4f}")

    # ─── Summary ──────────────────────────────────────────────

    print("\n╔" + "═" * 58 + "╗")
    print("║   Demo Complete — USMP is operational.                    ║")
    print("║   'Not multimodal AI. Synthetic perception infrastructure.'║")
    print("╚" + "═" * 58 + "╝")
    print()


if __name__ == "__main__":
    main()
