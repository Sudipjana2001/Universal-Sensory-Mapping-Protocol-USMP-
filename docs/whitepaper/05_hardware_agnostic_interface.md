# Chapter 5: Hardware-Agnostic Sensory Interface (HASI)

## 5.1 Overview

HASI provides a subscription-based sensory API layer enabling any device to consume and render USMP sensory streams without knowledge of the upstream sensor type.

## 5.2 Capabilities

### 5.2.1 Device Capability Discovery
Each device advertises its capabilities via a **HASI Descriptor**:
- Supported modalities (input/output)
- Resolution limits (spatial, temporal, frequency)
- Latency bounds (capture, render)
- Actuator/sensor count and topology
- Supported compression codecs
- Power profile

### 5.2.2 Dynamic Rendering Adaptation
The rendering pipeline adapts output to match device capabilities:
- Higher-resolution devices receive finer spatial grids
- Lower-latency devices receive less smoothing
- Battery-constrained devices receive compressed packets

### 5.2.3 Latency Negotiation
Devices negotiate acceptable latency bounds at subscription time. The pipeline adjusts:
- Smoothing window size
- Compression level
- Feature extraction depth

### 5.2.4 Fallback Rendering
When a device cannot render the full output:
1. Reduce spatial resolution
2. Drop low-confidence dimensions
3. Simplify to primary signal (e.g., single actuator frequency)
4. If all else fails: binary stimulus (on/off)

## 5.3 Target Device Matrix

| Device Category | Input | Output | Example |
|----------------|-------|--------|---------|
| Smartphone | Camera, Mic | Display, Haptic motor | iPhone, Pixel |
| AR/VR Headset | Camera, IMU | Display, Spatial audio | Quest, Vision Pro |
| Haptic Vest | — | Actuator grid | bHaptics, Teslasuit |
| Wearable | IMU, HR sensor | Vibration motor | Smartwatch |
| Tactile Display | — | Pin array | Braille display |
| Smart Speaker | Mic | Speaker array | HomePod |
| Neurointerface | EEG (future) | Stimulation (future) | BCI headband |

## 5.4 API Design

```python
# Subscribe to a sensory stream
stream = hasi.subscribe(
    modality="haptic",
    device_id="vest-001",
    latency_budget_ms=20,
    resolution="high",
)

# Receive packets
for packet in stream:
    device.render(packet)
```

## 5.5 Interoperability

USMP packets are codec-agnostic. Devices agree on:
- Packet format (USMP/1.0)
- Compression codec (negotiated)
- Encryption layer (optional)
- Synchronization clock source
