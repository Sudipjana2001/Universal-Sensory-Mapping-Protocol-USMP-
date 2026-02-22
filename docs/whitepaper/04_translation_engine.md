# Chapter 4: Translation Engine

## 4.1 Pipeline Architecture

```
Input Sensor → Wrapper → Encoder → ULS Projection → Mapping → Decoder → Output Wrapper → Device
```

### 4.1.1 Pipeline Stages

| Stage | Input | Output | Latency Budget |
|-------|-------|--------|----------------|
| Sensor capture | Physical signal | Raw tensor | 1–2 ms |
| Wrapper normalization | Raw tensor | Validated tensor | < 1 ms |
| Feature extraction | Validated tensor | Feature vector | 2–5 ms |
| ULS projection | Feature vector | ULS point (μ, Σ) | < 1 ms |
| Temporal smoothing | ULS point | Smoothed ULS point | < 0.1 ms |
| Decoder mapping | ULS point | Output signals | 2–5 ms |
| Device rendering | Output signals | Physical stimulus | 5–10 ms |
| **Total** | | | **< 20 ms** |

## 4.2 Mapping Engine

The mapping engine supports four transform types:

### 4.2.1 Deterministic Transforms
Analytic functions with closed-form solutions. Used for well-understood perceptual relationships.

```
f: ℝ^d → ℝ^k  (differentiable, invertible where possible)
```

Example: Frequency → Hue mapping via HSV color space.

### 4.2.2 Neural Learned Transforms
For complex, non-linear cross-modal relationships. Hybrid model: small MLP trained on psychophysics data.

### 4.2.3 Constraint-Based Mappings
Physical constraints that limit output ranges (e.g., actuator frequency limits, display gamut).

### 4.2.4 Physics-Aware Transforms
Mappings that respect physical laws (e.g., acoustic wave propagation, force distribution).

## 4.3 Perceptual Coherence Rules

1. **Monotonicity**: Higher intensity in → higher intensity out
2. **Continuity**: Smooth input transitions → smooth output transitions
3. **Proportionality**: Weber-compliant scaling (ΔR/R = constant)
4. **Salience preservation**: Perceptually important features remain prominent
5. **Emotional coherence**: Warm inputs → warm outputs

## 4.4 Temporal Continuity Enforcement

- Exponential Moving Average (EMA) smoothing per stream
- Configurable smoothing factor α ∈ [0, 1]
- Per-stream temporal history
- Jitter suppression for sub-threshold changes

## 4.5 Multi-Target Rendering

A single ULS point can be simultaneously decoded to multiple outputs:

```
ULS Point → HapticDecoder → Haptic vest
         → VisualDecoder → AR headset
         → AudioDecoder  → Spatial speakers  (future)
```

All outputs are perceptually consistent because they derive from the same ULS coordinate.

## 4.6 Worked Examples

### Vision → Haptic

| Step | Data | Description |
|------|------|-------------|
| Input | 128×128 RGB + depth | Deep red scene, near objects |
| Feature extraction | [0.0, 0.7, 0.1, ...] | Low freq, high intensity |
| ULS projection | u ∈ ℝ^11 | Cluster near "deep/heavy/warm" |
| Haptic decode | Freq: 40Hz, Amp: 0.7, Pressure: high | Dense, low-frequency vibration |

### Audio → Visual

| Step | Data | Description |
|------|------|-------------|
| Input | 512-bin FFT | Strong 40Hz bass |
| Feature extraction | [0.05, 0.7, ...] | Low centroid, high energy |
| ULS projection | u ∈ ℝ^11 | Same cluster as deep-red vision |
| Visual decode | Color: warm red, Lum: high, Anim: slow | Slow-pulsing red glow |
