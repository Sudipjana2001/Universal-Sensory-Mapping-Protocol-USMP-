//! Audio Encoder — FFT spectrum + Temporal envelope → ULS embedding.
//!
//! Maps spectral features to ULS dimensions:
//! centroid, RMS energy, onset flux, spectral spread, flatness,
//! harmonic ratio, rhythm density, harmonic complexity, warmth, salience.

use usmp_core::error::UsmpResult;
use usmp_core::traits::Encoder;
use usmp_core::types::{
    Modality, PhysicalMetadata, SemanticMetadata, ULSVector, ULS_DIM,
};
use usmp_core::uls::UnifiedLatentSpace;

/// Encodes audio FFT spectra into ULS vectors.
///
/// # OOP Design
/// Implements the `Encoder` trait. Maintains previous spectrum
/// for spectral flux (onset detection).
pub struct AudioEncoder {
    uls: UnifiedLatentSpace,
    prev_spectrum: Option<Vec<f64>>,
}

impl AudioEncoder {
    pub fn new() -> Self {
        Self {
            uls: UnifiedLatentSpace::new(0.3),
            prev_spectrum: None,
        }
    }

    /// Extract features from an FFT magnitude spectrum.
    pub fn extract_features(&mut self, fft: &[f64], envelope: Option<&[f64]>) -> Vec<f64> {
        let mut features = vec![0.0; ULS_DIM];

        if fft.is_empty() {
            return features;
        }

        let total_energy: f64 = fft.iter().map(|x| x * x).sum();
        let sum: f64 = fft.iter().sum();
        let n = fft.len() as f64;

        // [0] Spectral centroid → frequency_spectrum.
        let centroid = if sum > 1e-12 {
            fft.iter()
                .enumerate()
                .map(|(i, &v)| i as f64 * v)
                .sum::<f64>()
                / sum
                / n
        } else {
            0.5
        };
        features[0] = centroid.clamp(0.0, 1.0);

        // [1] RMS energy → intensity_energy.
        features[1] = (total_energy / n).sqrt().clamp(0.0, 1.0);

        // [2] Spectral flux (onset proxy) → temporal_dynamics.
        features[2] = match &self.prev_spectrum {
            Some(prev) => {
                let flux: f64 = fft
                    .iter()
                    .zip(prev.iter())
                    .map(|(&a, &b)| (a - b).powi(2))
                    .sum::<f64>()
                    / n;
                flux.sqrt().clamp(0.0, 1.0)
            }
            None => 0.0,
        };
        self.prev_spectrum = Some(fft.to_vec());

        // [3] Spectral spread → spatial_x.
        let spread = if sum > 1e-12 {
            let c_abs = centroid * n;
            let var: f64 = fft
                .iter()
                .enumerate()
                .map(|(i, &v)| v * (i as f64 - c_abs).powi(2))
                .sum::<f64>()
                / sum;
            (var.sqrt() / n).clamp(0.0, 1.0)
        } else {
            0.5
        };
        features[3] = spread;

        // [4] Low-frequency energy ratio → spatial_y.
        let low_cutoff = fft.len() / 4;
        let low_energy: f64 = fft[..low_cutoff.max(1)].iter().map(|x| x * x).sum();
        features[4] = if total_energy > 1e-12 {
            (low_energy / total_energy).clamp(0.0, 1.0)
        } else {
            0.5
        };

        // [5] High-frequency energy ratio → spatial_z.
        let high_start = (3 * fft.len()) / 4;
        let high_energy: f64 = fft[high_start..].iter().map(|x| x * x).sum();
        features[5] = if total_energy > 1e-12 {
            (high_energy / total_energy).clamp(0.0, 1.0)
        } else {
            0.5
        };

        // [6] Spectral flatness → texture_granularity.
        let log_mean = fft
            .iter()
            .map(|&x| (x.abs() + 1e-12).ln())
            .sum::<f64>()
            / n;
        let arith_mean = sum / n + 1e-12;
        let geom_mean = log_mean.exp();
        features[6] = (geom_mean / arith_mean).clamp(0.0, 1.0);

        // [7] Harmonic ratio → structural_density.
        features[7] = {
            let fundamental = fft.iter().cloned().fold(f64::MIN, f64::max);
            if fundamental > 1e-12 {
                let harmonics: f64 = fft.iter().step_by(2).sum::<f64>();
                (harmonics / (sum + 1e-12)).clamp(0.0, 1.0)
            } else {
                0.5
            }
        };

        // [8] Rhythm density from envelope → entropy_complexity.
        features[8] = if let Some(env) = envelope {
            let e_sum: f64 = env.iter().sum();
            let e_n = env.len() as f64;
            if e_sum > 1e-12 {
                let mut entropy = 0.0;
                for &val in env {
                    let p = val / e_sum;
                    if p > 1e-12 {
                        entropy -= p * p.log2();
                    }
                }
                (entropy / (e_n.log2() + 1e-12)).clamp(0.0, 1.0)
            } else {
                0.5
            }
        } else {
            0.5
        };

        // [9] Warmth → emotional_resonance (low freq emphasis).
        features[9] = features[4]; // low-freq ratio as warmth

        // [10] Spectral contrast → cognitive_salience.
        let max_bin = fft.iter().cloned().fold(f64::MIN, f64::max);
        let min_bin = fft.iter().cloned().fold(f64::MAX, f64::min);
        features[10] = if max_bin + min_bin > 1e-12 {
            ((max_bin - min_bin) / (max_bin + min_bin)).clamp(0.0, 1.0)
        } else {
            0.5
        };

        features
    }

    fn build_semantic(&self, features: &[f64]) -> SemanticMetadata {
        SemanticMetadata {
            emotional_resonance: [
                features.get(9).copied().unwrap_or(0.0),
                features.get(1).copied().unwrap_or(0.0),
                features.get(10).copied().unwrap_or(0.0) * 0.5,
            ],
            structural_density: features.get(7).copied().unwrap_or(0.5),
            perceptual_salience: features.get(10).copied().unwrap_or(0.5),
            entropy: features.get(8).copied().unwrap_or(0.5),
        }
    }
}

impl Default for AudioEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for AudioEncoder {
    fn modality(&self) -> Modality {
        Modality::Auditory
    }

    fn encode(
        &mut self,
        features: &[f64],
        stream_id: &str,
    ) -> UsmpResult<(ULSVector, SemanticMetadata, PhysicalMetadata)> {
        let extracted = self.extract_features(features, None);
        let uls_vec = self.uls.project(&extracted, stream_id);
        let semantic = self.build_semantic(&extracted);
        let physical = PhysicalMetadata {
            sensor_type: "microphone_fft".to_string(),
            sampling_rate_hz: 44100.0,
            precision_bits: 16,
            noise_floor_db: -60.0,
            spatial_reference_frame: "local".to_string(),
            calibration_timestamp: uls_vec.timestamp,
        };
        Ok((uls_vec, semantic, physical))
    }

    fn reset(&mut self) {
        self.prev_spectrum = None;
        self.uls.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_encoder_produces_uls() {
        let mut enc = AudioEncoder::new();
        let fft: Vec<f64> = (0..512).map(|i| (i as f64 / 512.0).sin()).collect();
        let features = enc.extract_features(&fft, None);
        assert_eq!(features.len(), ULS_DIM);
    }

    #[test]
    fn test_audio_encode_trait() {
        let mut enc = AudioEncoder::new();
        let fft: Vec<f64> = (0..256).map(|i| (i as f64 * 0.01).sin()).collect();
        let result = enc.encode(&fft, "audio_test");
        assert!(result.is_ok());
    }

    #[test]
    fn test_spectral_flux_on_change() {
        let mut enc = AudioEncoder::new();
        let fft1: Vec<f64> = vec![0.5; 256];
        let fft2: Vec<f64> = vec![1.0; 256];
        enc.extract_features(&fft1, None);
        let feat2 = enc.extract_features(&fft2, None);
        assert!(feat2[2] > 0.0); // temporal dynamics > 0 after change
    }
}
