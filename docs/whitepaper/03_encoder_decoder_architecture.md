# Chapter 3: Encoder-Decoder Architecture

## 3.1 Overview

Every sensor in USMP is wrapped in a standardized **Sensory Wrapper** — an encoder that transforms raw sensor data into protocol-compliant structures. Each wrapper produces three outputs:

1. **ULS Vector** — the latent embedding (μ, Σ, confidence)
2. **Semantic Metadata** — emotional resonance, structural density, salience, entropy
3. **Physical Metadata** — sensor calibration, noise model, precision, sampling rate

## 3.2 Vision Encoder

**Input**: RGB frame (H×W×3) + Depth map (H×W)

| Feature | ULS Dim | Extraction Method |
|---------|---------|-------------------|
| Dominant hue | frequency | atan2-based hue approximation |
| Mean luminance | intensity | Grayscale mean |
| Motion proxy | temporal | Mean abs frame difference |
| Depth centroid X/Y/Z | spatial | Depth-weighted centroid |
| Edge density | texture | Sobel gradient thresholding |
| Depth variance | structural_density | σ(depth) |
| Histogram entropy | entropy | Shannon entropy (64-bin) |
| Color warmth | emotional_resonance | (R + 0.5G) / (B + 0.5G) |
| Michelson contrast | cognitive_salience | (p95 - p5) / (p95 + p5) |

## 3.3 Audio Encoder

**Input**: FFT magnitude spectrum (N_bins) + Temporal envelope (N_frames)

| Feature | ULS Dim | Extraction Method |
|---------|---------|-------------------|
| Spectral centroid | frequency | Weighted freq mean |
| RMS energy | intensity | √(mean(fft²)), log-scaled |
| Onset rate | temporal | Envelope derivative peaks |
| Low/Mid/High band energy | spatial | Tercile energy ratios |
| Spectral flatness | texture | Geometric/arithmetic mean |
| Harmonic ratio | structural_density | Peak/mean ratio |
| Spectral entropy | entropy | Shannon entropy of spectrum |
| Bass energy ratio | emotional_resonance | Energy < 200Hz / total |
| Spectral contrast | cognitive_salience | Band peak-valley ratios |

## 3.4 Haptic Decoder

**Output**: HapticSignalPacket

| ULS Dim | Output Parameter | Mapping |
|---------|-----------------|---------|
| frequency | Base vibration freq | 20 + f × 480 Hz |
| intensity | Amplitude | Direct [0, 1] |
| temporal | Frequency modulation | Sinusoidal depth |
| spatial | Pressure vectors | 3D force per actuator |
| texture | Vibratory pattern | Periodic spatial grid |
| structural_density | Pressure magnitude | Scaling factor |
| entropy | Jitter / noise | Random perturbation |
| emotional_resonance | Warmth overlay | Low-freq buzz (15Hz) |
| cognitive_salience | Focus concentration | Center-weighted amplitude |

## 3.5 Visual Decoder

**Output**: VisualFieldPacket

| ULS Dim | Output Parameter | Mapping |
|---------|-----------------|---------|
| frequency | Hue | HSV → RGB conversion |
| intensity | Brightness | Luminance field base |
| temporal | Animation speed | Temporal multiplier |
| spatial | Particle flow | Velocity vector field |
| texture | Luminance pattern | Sinusoidal modulation |
| structural_density | Opacity | 0.3 + 0.7 × density |
| entropy | Turbulence | Random perturbation |
| emotional_resonance | Color saturation | Saturation boost |
| cognitive_salience | Spotlight | Gaussian center focus |

## 3.6 USMP Sensory Packet

All encoder outputs are packaged into a USMPPacket containing:

- **Header**: packet ID, protocol version, timestamp, sync clock
- **Identity**: modality enum, sensor UUID
- **Latent embedding**: ULS coordinates + covariance + confidence
- **Signal data**: raw shape, feature tensor
- **Semantic metadata**: ERV, SDI, PSS, entropy
- **Physical metadata**: sensor type, sampling rate, noise floor
- **Temporal data**: window duration, phase, continuity score
- **Security**: encryption algorithm, key ID, IV
- **Compression**: codec, ratio, lossy flag
- **Integrity**: SHA-256 checksum

## 3.7 Future Encoders

The plugin architecture enables future modality support:

| Modality | Input | Status |
|----------|-------|--------|
| EEG/BCI | Neural oscillation bands | Plugin-ready |
| LiDAR | Point cloud | Plugin-ready |
| IMU | Accelerometer + gyro | Plugin-ready |
| Radar | Doppler returns | Plugin-ready |
| Olfactory | Chemical sensor array | Future |
| Gustatory | Taste receptor array | Future |
