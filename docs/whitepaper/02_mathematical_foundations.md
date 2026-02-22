# Chapter 2: Mathematical Foundations

## 2.1 Unified Latent Space (ULS) Formalization

The ULS is defined as a Riemannian manifold:

```
U ⊆ ℝ^d,  d = 11
```

equipped with a metric tensor **g** that preserves perceptual distances.

### 2.1.1 Canonical Dimensions

| Index | Symbol | Name | Range | Description |
|-------|--------|------|-------|-------------|
| 0 | f | frequency_spectrum | [0, 1] | Dominant frequency / hue |
| 1 | I | intensity_energy | [0, 1] | Signal energy / luminance |
| 2 | τ | temporal_dynamics | [0, 1] | Rate of change / motion |
| 3 | x | spatial_x | [0, 1] | Spatial position X |
| 4 | y | spatial_y | [0, 1] | Spatial position Y |
| 5 | z | spatial_z | [0, 1] | Spatial position Z / depth |
| 6 | T | texture_granularity | [0, 1] | Edge density / flatness |
| 7 | ρ | structural_density | [0, 1] | Compactness / harmonic ratio |
| 8 | H | entropy_complexity | [0, 1] | Shannon entropy (normalized) |
| 9 | E | emotional_resonance | [0, 1] | Warmth / affective proxy |
| 10 | C | cognitive_salience | [0, 1] | Contrast / attention draw |

## 2.2 Encoder-Decoder Maps

For each modality m ∈ M:

```
Encoder:  E_m : S_m → U      (maps raw sensor space to ULS)
Decoder:  D_m : U → S_m      (maps ULS back to sensor space)
```

### 2.2.1 Metric-Preserving Constraint

For perceptually similar stimuli s₁, s₂ ∈ S_m:

```
d_perceptual(s₁, s₂)  ≈  d_ULS(E_m(s₁), E_m(s₂))
```

where d_ULS uses the Riemannian metric g.

### 2.2.2 Invertibility

Where physically possible, encoders are approximately invertible:

```
D_m(E_m(s)) ≈ s,  ∀s ∈ S_m
```

Measured by the Perceptual Fidelity Index (PFI):

```
PFI(s) = exp(-MSE(E_m(s), E_m(D_m(E_m(s)))))
```

## 2.3 Probabilistic Embeddings

Each input maps to a distribution rather than a point:

```
E_m(s) → (μ, Σ)  ∈  ℝ^d × ℝ^(d×d)
```

where μ is the mean embedding and Σ is the (diagonal) covariance matrix representing uncertainty. This enables:

- Confidence-weighted distance metrics
- Uncertainty propagation through the translation pipeline
- Graceful degradation under noisy inputs

### 2.3.1 Confidence-Weighted Distance

```
d_CW(a, b) = √( Σᵢ wᵢ(aᵢ - bᵢ)² )
where wᵢ = (conf_a_i + conf_b_i) / 2
```

### 2.3.2 Mahalanobis Distance

```
d_M(a, b) = √( Σᵢ (aᵢ - bᵢ)² / (σ²_aᵢ + σ²_bᵢ) )
```

## 2.4 Temporal Coherence

For a stream of successive inputs s(t), s(t+1), ...:

```
‖E_m(s(t+1)) - E_m(s(t))‖  should be small when  ‖s(t+1) - s(t)‖  is small
```

Enforced via exponential moving average smoothing:

```
u(t) = α · E_m(s(t)) + (1 - α) · u(t-1)
```

where α ∈ [0, 1] is the smoothing parameter.

### 2.4.1 Temporal Coherence Score (TCS)

```
TCS = 1 / (1 + CV(velocities))
```

where CV = std(velocities) / mean(velocities) is the coefficient of variation of the ULS trajectory velocity.

## 2.5 Cross-Modal Alignment

The fundamental invariant of USMP:

```
For perceptually equivalent stimuli  s_v ∈ S_vision,  s_a ∈ S_audio,  s_h ∈ S_haptic:

    d_ULS(E_vision(s_v), E_audio(s_a))  <  ε
    d_ULS(E_audio(s_a), E_haptic(s_h))  <  ε
```

Validated via the Cross-Modal Consistency Score (CMCS):

```
CMCS = 1 / (1 + d_inter / d_intra)
```

where d_inter is the centroid distance between modality groups and d_intra is the average intra-group spread.

## 2.6 Topological Consistency

The encoding maps must preserve the **neighborhood structure** of the input space:

- Continuous inputs → continuous ULS trajectories
- Perceptual boundaries → ULS cluster boundaries
- Smooth transitions in S_m → smooth transitions in U

## 2.7 Weber's Law Compliance

The mapping should respect psychophysics:

```
ΔR / R = k  (constant)
```

where ΔR is the just-noticeable difference in the response and R is the stimulus magnitude. This ensures sub-threshold changes are not amplified into perceivable artifacts.
