# Chapter 8: Adaptive Learning

## 8.1 Overview

USMP includes an on-device adaptive learning loop that continuously improves translation quality based on user feedback. No data ever leaves the device.

## 8.2 Feedback Collection

The `FeedbackCollector` module captures user quality ratings:

```
User rates translation quality: [0, 1]
  0.0 = "Completely wrong / unrecognizable"
  0.5 = "Somewhat representative but off"
  1.0 = "Perfect perceptual match"
```

Each feedback entry records:
- Current mapping weights
- Quality score
- Source and target modalities
- Timestamp

## 8.3 Mapping Optimization

The `MappingOptimizer` uses **gradient-free optimization** (Nelder-Mead simplex) to find weight vectors that maximize user-reported quality.

### Why Gradient-Free?
- ULS mapping quality is not differentiable (it depends on subjective human feedback)
- Nelder-Mead works with only function evaluations, no gradients
- Converges in 50–100 iterations for 11-dimensional problems
- Computationally lightweight (< 10ms per optimization step)

### Optimization Objective

```
maximize  Q(w) = Σᵢ sim(w, wᵢ) × qualityᵢ  /  Σᵢ sim(w, wᵢ)
```

where `sim(w, wᵢ) = exp(-‖w - wᵢ‖²)` is the similarity to known configurations.

## 8.4 Transfer Learning

Mappings learned for one modality pair can bootstrap others:
- Vision→Haptic learned weights can inform Vision→Audio
- Shared ULS dimensions (intensity, entropy, salience) transfer directly
- Modality-specific dimensions (frequency, spatial) need re-tuning

## 8.5 Perceptual Quality Metrics

Four psychophysics-grounded metrics assess translation quality:

| Metric | What it measures | Target |
|--------|-----------------|--------|
| CMCS | Cross-modal cluster consistency | > 0.7 |
| PFI | Encode-decode information preservation | > 0.8 |
| TCS | Temporal trajectory smoothness | > 0.8 |
| Weber | Proportional scaling compliance | > 0.6 |

## 8.6 Calibration Personalization

The learning loop can also optimize per-user calibration profiles:
- Sensitivity curves adapt to individual perception
- Accessibility presets serve as initialization
- 10–20 feedback samples typically sufficient for convergence

## 8.7 Privacy Guarantees

- All feedback data stored locally (never transmitted)
- Optimization runs entirely on-device
- Per-user profiles encrypted at rest
- User can delete all feedback data at any time
