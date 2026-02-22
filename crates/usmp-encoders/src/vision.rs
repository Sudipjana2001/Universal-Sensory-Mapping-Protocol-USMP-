//! Vision Encoder — RGB + Depth → ULS embedding.
//!
//! Extracts perceptual features from synthetic vision data:
//! dominant hue, luminance, temporal motion, spatial position,
//! edge density, structural density, entropy, warmth, salience.

use usmp_core::error::UsmpResult;
use usmp_core::traits::Encoder;
use usmp_core::types::{
    Modality, PhysicalMetadata, SemanticMetadata, ULSVector, ULS_DIM,
};
use usmp_core::uls::UnifiedLatentSpace;

/// Encodes RGB + Depth frames into ULS vectors.
///
/// # OOP Design
/// Implements the `Encoder` trait, providing vision-specific feature extraction.
/// Maintains temporal state (previous frame) for motion detection.
pub struct VisionEncoder {
    uls: UnifiedLatentSpace,
    prev_frame_mean: Option<f64>,
}

impl VisionEncoder {
    pub fn new() -> Self {
        Self {
            uls: UnifiedLatentSpace::new(0.3),
            prev_frame_mean: None,
        }
    }

    /// Extract features from raw RGB pixel data.
    ///
    /// Expects data as flattened [R, G, B, R, G, B, ...] normalized to [0, 1].
    pub fn extract_features(&mut self, pixels: &[f64], depth: Option<&[f64]>) -> Vec<f64> {
        let mut features = vec![0.0; ULS_DIM];

        if pixels.len() < 3 {
            return features;
        }

        // Parse RGB channels and gather 1-pass statistics.
        let n_pixels = pixels.len() / 3;
        let (mut sum_r, mut sum_g, mut sum_b) = (0.0, 0.0, 0.0);
        let mut sum_gray = 0.0;
        let mut sum_gray_sq = 0.0;
        let mut min_gray: f64 = 1.0;
        let mut max_gray: f64 = 0.0;
        let mut bins = [0u32; 16];

        for i in 0..n_pixels {
            let r = pixels[i * 3].clamp(0.0, 1.0);
            let g = pixels[i * 3 + 1].clamp(0.0, 1.0);
            let b = pixels[i * 3 + 2].clamp(0.0, 1.0);
            let gray = 0.299 * r + 0.587 * g + 0.114 * b;

            sum_r += r;
            sum_g += g;
            sum_b += b;
            sum_gray += gray;
            sum_gray_sq += gray * gray;
            min_gray = min_gray.min(gray);
            max_gray = max_gray.max(gray);

            // Histogram for entropy
            let bin = (gray * 15.0).floor() as usize;
            bins[bin.min(15)] += 1;
        }

        let n = n_pixels as f64;
        let mean_r = sum_r / n;
        let mean_g = sum_g / n;
        let mean_b = sum_b / n;
        let mean_gray = sum_gray / n;

        // [0] Dominant hue (atan2 approximation).
        let hue = f64::atan2(
            3.0_f64.sqrt() * (mean_g - mean_b),
            2.0 * mean_r - mean_g - mean_b,
        );
        features[0] = (hue + std::f64::consts::PI) / (2.0 * std::f64::consts::PI);

        // [1] Intensity (mean luminance).
        features[1] = mean_gray;

        // [2] Temporal dynamics (motion proxy).
        features[2] = match self.prev_frame_mean {
            Some(prev) => (mean_gray - prev).abs(),
            None => 0.0,
        };
        self.prev_frame_mean = Some(mean_gray);

        // [3-5] Spatial position from depth centroid.
        if let Some(d) = depth {
            let d_mean = d.iter().sum::<f64>() / d.len().max(1) as f64;
            features[3] = 0.5; // cx placeholder
            features[4] = 0.5; // cy placeholder
            features[5] = d_mean.clamp(0.0, 1.0);
        } else {
            features[3] = 0.5;
            features[4] = 0.5;
            features[5] = 0.5;
        }

        // [6] Texture granularity — variance proxy (1-pass).
        let variance = (sum_gray_sq / n) - (mean_gray * mean_gray);
        features[6] = variance.max(0.0).sqrt().clamp(0.0, 1.0);

        // [7] Structural density (depth variance).
        features[7] = if let Some(d) = depth {
            let d_mean = d.iter().sum::<f64>() / d.len().max(1) as f64;
            let d_var: f64 =
                d.iter().map(|x| (x - d_mean).powi(2)).sum::<f64>() / d.len().max(1) as f64;
            d_var.sqrt().clamp(0.0, 1.0)
        } else {
            0.5
        };

        // [8] Entropy — histogram-based (1-pass).
        features[8] = {
            let mut entropy = 0.0;
            for &count in &bins {
                if count > 0 {
                    let p = count as f64 / n;
                    entropy -= p * p.log2();
                }
            }
            (entropy / 4.0).clamp(0.0, 1.0) // normalize by log2(16)
        };

        // [9] Emotional resonance (warmth — red bias).
        let warm = mean_r + 0.5 * mean_g;
        let cool = mean_b + 0.5 * mean_g;
        features[9] = (warm / (cool + 1e-12) / 3.0).clamp(0.0, 1.0);

        // [10] Cognitive salience — Michelson contrast.
        features[10] = if max_gray + min_gray > 1e-12 {
            ((max_gray - min_gray) / (max_gray + min_gray)).clamp(0.0, 1.0)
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

impl Default for VisionEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder for VisionEncoder {
    fn modality(&self) -> Modality {
        Modality::Vision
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
            sensor_type: "camera_rgb_depth".to_string(),
            sampling_rate_hz: 30.0,
            precision_bits: 8,
            noise_floor_db: -40.0,
            spatial_reference_frame: "camera".to_string(),
            calibration_timestamp: uls_vec.timestamp,
        };
        Ok((uls_vec, semantic, physical))
    }

    fn reset(&mut self) {
        self.prev_frame_mean = None;
        self.uls.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vision_encoder_produces_uls() {
        let mut enc = VisionEncoder::new();
        let pixels: Vec<f64> = [0.8, 0.1, 0.1].repeat(64);
        let features = enc.extract_features(&pixels, None);
        assert_eq!(features.len(), ULS_DIM);
    }

    #[test]
    fn test_vision_encode_trait() {
        let mut enc = VisionEncoder::new();
        let pixels: Vec<f64> = (0..192).map(|i| (i as f64 / 192.0)).collect();
        let result = enc.encode(&pixels, "test_stream");
        assert!(result.is_ok());
        let (uls, _sem, phys) = result.unwrap();
        assert_eq!(uls.coordinates.len(), ULS_DIM);
        assert_eq!(phys.sensor_type, "camera_rgb_depth");
    }
}
