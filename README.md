# USMP — Universal Sensory Mapping Protocol

> **Not multimodal AI. Synthetic perception infrastructure.**

USMP is a hardware-agnostic, real-time, multi-modal translation protocol that enables bidirectional transformation of sensory data across human perceptual domains. It provides a standardized mathematical and computational framework to translate high-dimensional data from any input sense to any output sense.

---

## Architecture

```
┌─────────────┐    ┌──────────┐    ┌─────────────────┐    ┌──────────┐    ┌──────────────┐
│ Raw Sensor   │───▶│ Encoder  │───▶│ Unified Latent  │───▶│ Decoder  │───▶│ Output Device│
│ (Camera/Mic  │    │ Wrapper  │    │ Space (ULS)     │    │ Wrapper  │    │ (Haptic/AR/  │
│  LiDAR/IMU)  │    │          │    │  ℝ^11 Manifold  │    │          │    │  Display)    │
└─────────────┘    └──────────┘    └─────────────────┘    └──────────┘    └──────────────┘
```

### Unified Latent Space (11 Dimensions)

| # | Dimension | Description |
|---|-----------|-------------|
| 0 | `frequency_spectrum` | Dominant frequency / hue |
| 1 | `intensity_energy` | Signal energy / luminance |
| 2 | `temporal_dynamics` | Rate of change / motion |
| 3-5 | `spatial_x/y/z` | 3D position / centroid |
| 6 | `texture_granularity` | Edge density / spectral flatness |
| 7 | `structural_density` | Depth variance / harmonic ratio |
| 8 | `entropy_complexity` | Shannon entropy |
| 9 | `emotional_resonance` | Color warmth / bass energy |
| 10 | `cognitive_salience` | Contrast / spectral contrast |

---

## Quick Start

```bash
# Install
cd d:\StoS
pip install -r requirements.txt

# Run demo
python -m usmp.demo

# Run CLI
python -m usmp info
python -m usmp translate --input vision --output haptic
python -m usmp validate

# Run tests
python -m pytest tests/ -v
```

---

## Project Structure

```
StoS/
├── usmp/                        # Core Python package
│   ├── core/
│   │   ├── uls.py               # Unified Latent Space engine
│   │   └── packet.py            # USMP Sensory Packet
│   ├── encoders/
│   │   ├── vision_encoder.py    # RGB + Depth → ULS
│   │   └── audio_encoder.py     # FFT + Envelope → ULS
│   ├── decoders/
│   │   ├── haptic_decoder.py    # ULS → Haptic signals
│   │   └── visual_decoder.py    # ULS → Visual fields
│   ├── calibration/             # Per-user perceptual profiles
│   ├── streaming/               # Real-time packet flow + sync
│   ├── plugins/                 # Extensible encoder/decoder registry
│   ├── validation/              # Psychophysics-based quality metrics
│   ├── learning/                # Adaptive feedback optimization
│   ├── viz/                     # Visualization dashboard
│   ├── pipeline.py              # End-to-end translation engine
│   ├── models.py                # Core data models
│   ├── cli.py                   # Command-line interface
│   └── demo.py                  # Runnable demonstration
├── schema/
│   ├── usmp_packet.schema.json  # JSON Schema (draft-2020-12)
│   └── examples/                # Example packets
├── docs/whitepaper/             # Technical whitepaper (8 chapters)
├── tests/                       # Comprehensive test suite
└── requirements.txt
```

---

## Current Translation Pipelines

| Input | Output | Function |
|-------|--------|----------|
| Vision (RGB+Depth) | Haptic | `pipeline.vision_to_haptic(frame, depth)` |
| Audio (FFT+Envelope) | Visual | `pipeline.audio_to_visual(fft, envelope)` |

---

## Design Principles

- **Crash-safe**: Every operation guards against NaN, Inf, dimension mismatches
- **Edge-first**: All processing runs on-device, zero cloud dependency
- **Probabilistic**: Embeddings include uncertainty (μ + Σ)
- **Temporally coherent**: Exponential smoothing prevents perceptual jitter
- **Extensible**: Plugin architecture for new modalities (EEG, BCI, taste)
- **Accessible**: Built-in profiles for low-vision, hearing-impaired, reduced-mobility

---

## License

Research & Development — All rights reserved.
