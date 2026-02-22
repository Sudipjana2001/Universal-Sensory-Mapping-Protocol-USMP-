"""
USMP CLI — Command-line interface for sensory translation.

Usage:
    python -m usmp translate --input vision --output haptic --file frame.npy
    python -m usmp validate
    python -m usmp info
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import logging

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("usmp.cli")


def cmd_translate(args: argparse.Namespace) -> None:
    """Run a sensory translation."""
    from usmp.pipeline import TranslationPipeline

    pipeline = TranslationPipeline(seed=42)

    if args.input == "vision" and args.output == "haptic":
        # Load or generate frame
        if args.file:
            try:
                frame = np.load(args.file)
                logger.info("Loaded frame from: %s (shape=%s)", args.file, frame.shape)
            except Exception as e:
                logger.error("Cannot load file: %s — using synthetic frame.", e)
                frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        else:
            frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            logger.info("Using synthetic 64×64 RGB frame.")

        depth = None
        if args.depth_file:
            try:
                depth = np.load(args.depth_file)
            except Exception:
                depth = None

        haptic = pipeline.vision_to_haptic(frame, depth)
        print("\n" + "=" * 60)
        print("  VISION → HAPTIC Translation Result")
        print("=" * 60)
        print(f"  Frequencies (Hz):  {haptic.frequency_hz[:4]}...")
        print(f"  Amplitudes:        {haptic.amplitude[:4]}...")
        print(f"  Pressure (first):  {haptic.pressure_vectors[0]}")
        print(f"  Vibration field:   {haptic.spatial_vibration_field.shape}")
        print(f"  Duration:          {haptic.duration_ms} ms")
        print(f"  Latency:           {pipeline.avg_latency_ms:.2f} ms")
        print("=" * 60)

    elif args.input == "auditory" and args.output == "vision":
        if args.file:
            try:
                fft = np.load(args.file)
            except Exception:
                fft = np.random.rand(512).astype(np.float64) * 100
        else:
            fft = np.random.rand(512).astype(np.float64) * 100
            logger.info("Using synthetic 512-bin FFT spectrum.")

        visual = pipeline.audio_to_visual(fft)
        print("\n" + "=" * 60)
        print("  AUDIO → VISUAL Translation Result")
        print("=" * 60)
        print(f"  Color RGB:         {visual.color_rgb}")
        print(f"  Luminance field:   {visual.luminance_field.shape}")
        print(f"  Animation speed:   {visual.animation_speed:.2f}")
        print(f"  Opacity:           {visual.opacity:.2f}")
        print(f"  Latency:           {pipeline.avg_latency_ms:.2f} ms")
        print("=" * 60)

    else:
        logger.error("Unsupported translation: %s → %s", args.input, args.output)
        sys.exit(1)


def cmd_validate(args: argparse.Namespace) -> None:
    """Run canonical validation tests."""
    from usmp.validation.canonical_tests import run_canonical_tests

    print("\n" + "=" * 60)
    print("  USMP Canonical Mapping Validation")
    print("=" * 60)

    results = run_canonical_tests()
    all_passed = True
    for name, metrics in results.items():
        status = "✓ PASS" if metrics["passed"] else "✗ FAIL"
        if not metrics["passed"]:
            all_passed = False
        print(f"\n  {status}  {name}")
        for k, v in metrics.items():
            if k != "passed":
                print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    print("\n" + "=" * 60)
    print(f"  Overall: {'ALL PASSED ✓' if all_passed else 'SOME FAILED ✗'}")
    print("=" * 60)

    sys.exit(0 if all_passed else 1)


def cmd_info(args: argparse.Namespace) -> None:
    """Print USMP system information."""
    import usmp
    from usmp.models import ULS_DIM, ULS_DIMENSIONS, Modality

    print("\n" + "=" * 60)
    print("  USMP — Universal Sensory Mapping Protocol")
    print("=" * 60)
    print(f"  Version:          {usmp.__version__}")
    print(f"  Protocol:         {usmp.__protocol_version__}")
    print(f"  ULS Dimensions:   {ULS_DIM}")
    print(f"  Modalities:       {[m.value for m in Modality]}")
    print(f"\n  Dimension Names:")
    for i, name in enumerate(ULS_DIMENSIONS):
        print(f"    [{i:2d}] {name}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="usmp",
        description="USMP — Universal Sensory Mapping Protocol CLI",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # translate
    p_translate = subparsers.add_parser("translate", help="Run a sensory translation")
    p_translate.add_argument("--input", "-i", required=True, choices=["vision", "auditory"])
    p_translate.add_argument("--output", "-o", required=True, choices=["haptic", "vision"])
    p_translate.add_argument("--file", "-f", default=None, help="Path to input .npy file")
    p_translate.add_argument("--depth-file", default=None, help="Path to depth .npy file")
    p_translate.set_defaults(func=cmd_translate)

    # validate
    p_validate = subparsers.add_parser("validate", help="Run canonical validation tests")
    p_validate.set_defaults(func=cmd_validate)

    # info
    p_info = subparsers.add_parser("info", help="Print USMP system information")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
