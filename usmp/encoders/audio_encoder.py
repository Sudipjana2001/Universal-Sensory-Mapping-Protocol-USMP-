"""
Audio Encoder — Cross-Modal Sensory Wrapper for auditory inputs.

Converts FFT spectra + temporal envelopes into USMP-compliant ULS embeddings.
Extracts: spectral centroid, energy bands, onset rate, harmonic ratio,
spectral entropy, and more.

Crash-safe: all operations handle malformed inputs gracefully.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

import numpy as np
from scipy.stats import entropy as scipy_entropy

from usmp.models import (
    ULSVector,
    ULS_DIM,
    SemanticMetadata,
    PhysicalMetadata,
    Modality,
)
from usmp.core.uls import UnifiedLatentSpace

logger = logging.getLogger(__name__)


class AudioEncoder:
    """
    Encodes FFT spectrum + temporal envelope into ULS vectors.

    Feature mapping:
        1. Spectral centroid → frequency_spectrum
        2. RMS energy → intensity_energy
        3. Onset rate → temporal_dynamics
        4-6. Spectral spread (low/mid/high bands) → spatial_x/y/z
        7. Spectral flatness → texture_granularity
        8. Harmonic-to-noise ratio → structural_density
        9. Spectral entropy → entropy_complexity
        10. Bass energy ratio → emotional_resonance
        11. Spectral contrast → cognitive_salience
    """

    def __init__(
        self,
        uls: Optional[UnifiedLatentSpace] = None,
        sample_rate: float = 44100.0,
    ) -> None:
        self.uls = uls or UnifiedLatentSpace()
        self.sample_rate = max(1.0, float(sample_rate))
        self._prev_envelope: Optional[np.ndarray] = None

    def encode(
        self,
        fft_spectrum: np.ndarray,
        temporal_envelope: Optional[np.ndarray] = None,
        stream_id: str = "audio_default",
    ) -> Tuple[ULSVector, SemanticMetadata, PhysicalMetadata]:
        """
        Encode FFT spectrum + temporal envelope into ULS.

        Args:
            fft_spectrum: Magnitude FFT spectrum (N_bins,). Must be non-negative.
            temporal_envelope: Amplitude envelope over time (N_frames,). Optional.
            stream_id: Stream identifier for temporal coherence.

        Returns:
            Tuple of (ULSVector, SemanticMetadata, PhysicalMetadata).
        """
        t0 = time.monotonic()

        try:
            fft_spectrum = self._validate_fft(fft_spectrum)
            temporal_envelope = self._validate_envelope(temporal_envelope)
        except Exception as e:
            logger.error("AudioEncoder: input validation failed: %s", e)
            return self._safe_fallback()

        try:
            features = self._extract_features(fft_spectrum, temporal_envelope)
            confidence = self._estimate_confidence(fft_spectrum)
        except Exception as e:
            logger.error("AudioEncoder: feature extraction failed: %s", e)
            return self._safe_fallback()

        uls_vec = self.uls.project(
            features=features,
            confidence=confidence,
            stream_id=stream_id,
        )

        semantic = self._build_semantic(features, fft_spectrum)
        physical = PhysicalMetadata(
            sensor_type="microphone_fft",
            sampling_rate_hz=self.sample_rate,
            precision_bits=16,
            noise_floor_db=-60.0,
            spatial_reference_frame="source",
            calibration_timestamp=time.time(),
        )

        self._prev_envelope = temporal_envelope.copy() if temporal_envelope is not None else None

        elapsed = (time.monotonic() - t0) * 1000
        logger.debug("AudioEncoder: encoded in %.2f ms", elapsed)

        return uls_vec, semantic, physical

    # ──────────────── Feature Extraction ──────────────────────

    def _extract_features(
        self, fft: np.ndarray, envelope: Optional[np.ndarray]
    ) -> np.ndarray:
        features = np.zeros(ULS_DIM, dtype=np.float64)

        n_bins = len(fft)
        freqs = np.linspace(0, self.sample_rate / 2, n_bins)
        total_energy = float(np.sum(fft)) + 1e-12
        fft_norm = fft / total_energy

        # 1. Spectral centroid (normalized to [0, 1])
        centroid = float(np.sum(freqs * fft_norm))
        features[0] = np.clip(centroid / (self.sample_rate / 2), 0, 1)

        # 2. RMS energy (log scale, normalized)
        rms = float(np.sqrt(np.mean(fft ** 2)))
        features[1] = np.clip(np.log1p(rms) / 10.0, 0, 1)

        # 3. Onset rate (temporal envelope derivative)
        features[2] = self._onset_rate(envelope)

        # 4-6. Spectral band energies (low / mid / high → spatial)
        third = n_bins // 3
        features[3] = float(np.sum(fft[:third])) / total_energy                 # low
        features[4] = float(np.sum(fft[third:2*third])) / total_energy           # mid
        features[5] = float(np.sum(fft[2*third:])) / total_energy                # high

        # 7. Spectral flatness (geometric / arithmetic mean ratio)
        features[6] = self._spectral_flatness(fft)

        # 8. Harmonic-to-noise ratio (proxy)
        features[7] = self._harmonic_ratio(fft)

        # 9. Spectral entropy
        features[8] = self._spectral_entropy(fft_norm)

        # 10. Bass energy ratio → emotional resonance
        bass_cutoff = max(1, int(n_bins * 200 / (self.sample_rate / 2)))
        features[9] = float(np.sum(fft[:bass_cutoff])) / total_energy

        # 11. Spectral contrast
        features[10] = self._spectral_contrast(fft)

        return features

    def _onset_rate(self, envelope: Optional[np.ndarray]) -> float:
        """Rate of amplitude onsets in the temporal envelope."""
        if envelope is None or len(envelope) < 2:
            return 0.0
        try:
            diff = np.diff(envelope)
            onsets = np.sum(diff > np.std(diff))
            return float(np.clip(onsets / max(len(diff), 1), 0, 1))
        except Exception:
            return 0.0

    def _spectral_flatness(self, fft: np.ndarray) -> float:
        """Wiener entropy: geometric mean / arithmetic mean."""
        try:
            fft_pos = fft[fft > 1e-12]
            if len(fft_pos) == 0:
                return 0.0
            geo = float(np.exp(np.mean(np.log(fft_pos))))
            arith = float(np.mean(fft_pos))
            return float(np.clip(geo / (arith + 1e-12), 0, 1))
        except Exception:
            return 0.0

    def _harmonic_ratio(self, fft: np.ndarray) -> float:
        """Simple proxy: ratio of peak magnitude to mean."""
        try:
            peak = float(np.max(fft))
            mean = float(np.mean(fft)) + 1e-12
            return float(np.clip(peak / mean / 10.0, 0, 1))
        except Exception:
            return 0.5

    def _spectral_entropy(self, fft_norm: np.ndarray) -> float:
        """Normalized spectral entropy."""
        try:
            ent = scipy_entropy(fft_norm + 1e-12, base=2)
            max_ent = np.log2(len(fft_norm))
            return float(np.clip(ent / max(max_ent, 1), 0, 1))
        except Exception:
            return 0.5

    def _spectral_contrast(self, fft: np.ndarray) -> float:
        """Ratio of peaks to valleys across bands."""
        try:
            n_bands = 6
            band_size = max(1, len(fft) // n_bands)
            contrasts = []
            for i in range(n_bands):
                band = fft[i * band_size:(i + 1) * band_size]
                if len(band) > 0:
                    peak = float(np.max(band))
                    valley = float(np.min(band))
                    contrasts.append((peak - valley) / (peak + valley + 1e-12))
            return float(np.clip(np.mean(contrasts), 0, 1))
        except Exception:
            return 0.5

    # ──────────────── Metadata ────────────────────────────────

    def _build_semantic(
        self, features: np.ndarray, fft: np.ndarray
    ) -> SemanticMetadata:
        return SemanticMetadata(
            emotional_resonance_vector=np.array([
                features[9],        # bass → valence
                features[1],        # energy → arousal
                features[10] - 0.5, # contrast → dominance
            ]),
            structural_density_index=features[7],
            perceptual_salience_score=features[10],
            entropy=features[8],
        )

    def _estimate_confidence(self, fft: np.ndarray) -> np.ndarray:
        conf = np.full(ULS_DIM, 0.8, dtype=np.float64)
        # Low confidence if signal is mostly noise (high flatness)
        flatness = self._spectral_flatness(fft)
        if flatness > 0.8:
            conf *= 0.5
        if self._prev_envelope is None:
            conf[2] = 0.1  # onset rate uncertain
        return conf

    # ──────────────── Validation ──────────────────────────────

    def _validate_fft(self, fft: np.ndarray) -> np.ndarray:
        fft = np.asarray(fft, dtype=np.float64).ravel()
        fft = np.abs(fft)  # ensure non-negative
        mask = ~np.isfinite(fft)
        if mask.any():
            fft[mask] = 0.0
        if len(fft) == 0:
            raise ValueError("Empty FFT spectrum")
        return fft

    def _validate_envelope(self, envelope: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if envelope is None:
            return None
        envelope = np.asarray(envelope, dtype=np.float64).ravel()
        envelope = np.clip(envelope, 0.0, 1e6)
        mask = ~np.isfinite(envelope)
        if mask.any():
            envelope[mask] = 0.0
        return envelope

    def _safe_fallback(self) -> Tuple[ULSVector, SemanticMetadata, PhysicalMetadata]:
        return (
            ULSVector(np.zeros(ULS_DIM)),
            SemanticMetadata(),
            PhysicalMetadata(sensor_type="microphone_fft"),
        )
