//! Unified Latent Space Engine.
//!
//! Manages projections into the 11-dimensional ULS manifold with:
//! - Online normalization (Welford's algorithm)
//! - Temporal smoothing (exponential moving average)
//! - Canonical anchor registration
//! - Distance metrics (Euclidean, Mahalanobis)

use nalgebra::SVector;
use std::collections::HashMap;

use crate::types::{ULSVector, ULS_DIM};

/// The Unified Latent Space engine.
///
/// # OOP Design
/// This is the central singleton-like object that manages latent space
/// projections. It maintains per-stream temporal state and global anchors.
pub struct UnifiedLatentSpace {
    /// Smoothing factor α ∈ [0, 1]. 1.0 = no smoothing.
    smoothing_alpha: f64,

    /// Per-stream smoothed state for temporal coherence.
    stream_states: HashMap<String, SVector<f64, ULS_DIM>>,

    /// Canonical anchors: named reference points in ULS.
    anchors: HashMap<String, ULSVector>,

    /// Running mean for online normalization (Welford).
    welford_mean: SVector<f64, ULS_DIM>,
    /// Running variance (Welford).
    welford_var: SVector<f64, ULS_DIM>,
    /// Sample count for normalization.
    welford_count: u64,
}

impl UnifiedLatentSpace {
    /// Create a new ULS engine with the given smoothing factor.
    ///
    /// # Arguments
    /// * `smoothing_alpha` — EMA factor. 1.0 = no smoothing, 0.1 = heavy smoothing.
    pub fn new(smoothing_alpha: f64) -> Self {
        Self {
            smoothing_alpha: smoothing_alpha.clamp(0.0, 1.0),
            stream_states: HashMap::new(),
            anchors: HashMap::new(),
            welford_mean: SVector::zeros(),
            welford_var: SVector::from_element(1.0),
            welford_count: 0,
        }
    }

    /// Project a raw feature vector into the ULS.
    ///
    /// Applies:
    /// 1. Dimension padding/truncation
    /// 2. NaN/Inf sanitization
    /// 3. Online normalization (Welford)
    /// 4. Temporal smoothing (EMA per stream)
    pub fn project(&mut self, features: &[f64], stream_id: &str) -> ULSVector {
        // Step 1: Build coordinates, sanitizing inputs.
        let mut coords = SVector::<f64, ULS_DIM>::zeros();
        let n = features.len().min(ULS_DIM);
        for i in 0..n {
            coords[i] = if features[i].is_finite() {
                features[i]
            } else {
                0.0
            };
        }

        // Step 2: Update Welford online statistics.
        self.welford_count += 1;
        let count = self.welford_count as f64;
        let delta = coords - self.welford_mean;
        self.welford_mean += delta / count;
        let delta2 = coords - self.welford_mean;
        self.welford_var += (delta.component_mul(&delta2) - self.welford_var) / count;

        // Step 3: Normalize using running statistics.
        let std_dev = self.welford_var.map(|v| {
            let s = v.abs().sqrt();
            if s > 1e-12 { s } else { 1.0 }
        });
        let normalized = (coords - self.welford_mean).component_div(&std_dev);

        // Step 4: Temporal smoothing (EMA).
        let smoothed = if let Some(prev) = self.stream_states.get(stream_id) {
            let alpha = self.smoothing_alpha;
            normalized * alpha + prev * (1.0 - alpha)
        } else {
            normalized
        };
        self.stream_states
            .insert(stream_id.to_string(), smoothed);

        let mut vec = ULSVector::new(smoothed);
        vec.sanitize();
        vec
    }

    /// Euclidean distance between two ULS vectors.
    pub fn distance(a: &ULSVector, b: &ULSVector) -> f64 {
        a.distance_to(b)
    }

    /// Mahalanobis-like distance using per-dimension covariance.
    pub fn mahalanobis_distance(a: &ULSVector, b: &ULSVector) -> f64 {
        let diff = a.coordinates - b.coordinates;
        let var_sum = a.covariance + b.covariance;
        let mut sum = 0.0;
        for i in 0..ULS_DIM {
            let v = var_sum[i];
            let denom = if v > 1e-12 { v } else { 1.0 };
            sum += (diff[i] * diff[i]) / denom;
        }
        sum.sqrt()
    }

    /// Register a named canonical anchor point.
    pub fn register_anchor(&mut self, name: &str, anchor: ULSVector) {
        self.anchors.insert(name.to_string(), anchor);
    }

    /// Retrieve an anchor by name.
    pub fn get_anchor(&self, name: &str) -> Option<&ULSVector> {
        self.anchors.get(name)
    }

    /// Find the nearest registered anchor to a query vector.
    pub fn nearest_anchor(&self, query: &ULSVector) -> Option<(&str, f64)> {
        self.anchors
            .iter()
            .map(|(name, anchor)| (name.as_str(), query.distance_to(anchor)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    }

    /// Reset all temporal state.
    pub fn reset(&mut self) {
        self.stream_states.clear();
        self.welford_mean = SVector::zeros();
        self.welford_var = SVector::from_element(1.0);
        self.welford_count = 0;
    }
}

impl Default for UnifiedLatentSpace {
    fn default() -> Self {
        Self::new(0.3)
    }
}

impl std::fmt::Display for UnifiedLatentSpace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ULS(α={:.2}, streams={}, anchors={}, samples={})",
            self.smoothing_alpha,
            self.stream_states.len(),
            self.anchors.len(),
            self.welford_count
        )
    }
}

// ─── Unit Tests ──────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_project_dimensionality() {
        let mut uls = UnifiedLatentSpace::default();
        let vec = uls.project(&[1.0, 2.0, 3.0], "test");
        assert_eq!(vec.coordinates.len(), ULS_DIM);
    }

    #[test]
    fn test_nan_safety() {
        let mut uls = UnifiedLatentSpace::default();
        let data = [f64::NAN; ULS_DIM];
        let vec = uls.project(&data, "test");
        for i in 0..ULS_DIM {
            assert!(vec.coordinates[i].is_finite());
        }
    }

    #[test]
    fn test_inf_safety() {
        let mut uls = UnifiedLatentSpace::default();
        let data = [f64::INFINITY; ULS_DIM];
        let vec = uls.project(&data, "test");
        for i in 0..ULS_DIM {
            assert!(vec.coordinates[i].is_finite());
        }
    }

    #[test]
    fn test_distance_symmetry() {
        let a = ULSVector::from_slice(&[1.0; ULS_DIM]);
        let b = ULSVector::from_slice(&[2.0; ULS_DIM]);
        assert!((a.distance_to(&b) - b.distance_to(&a)).abs() < 1e-10);
    }

    #[test]
    fn test_distance_identity() {
        let a = ULSVector::from_slice(&[1.0; ULS_DIM]);
        assert!(a.distance_to(&a) < 1e-10);
    }

    #[test]
    fn test_triangle_inequality() {
        let a = ULSVector::from_slice(&[0.0; ULS_DIM]);
        let b = ULSVector::from_slice(&[1.0; ULS_DIM]);
        let c = ULSVector::from_slice(&[2.0; ULS_DIM]);
        let ab = a.distance_to(&b);
        let bc = b.distance_to(&c);
        let ac = a.distance_to(&c);
        assert!(ac <= ab + bc + 1e-10);
    }

    #[test]
    fn test_anchor_registration() {
        let mut uls = UnifiedLatentSpace::default();
        let anchor = ULSVector::from_slice(&[1.0; ULS_DIM]);
        uls.register_anchor("test", anchor.clone());
        let retrieved = uls.get_anchor("test").unwrap();
        assert!((retrieved.coordinates - anchor.coordinates).norm() < 1e-10);
    }

    #[test]
    fn test_nearest_anchor() {
        let mut uls = UnifiedLatentSpace::default();
        uls.register_anchor("origin", ULSVector::from_slice(&[0.0; ULS_DIM]));
        uls.register_anchor("far", ULSVector::from_slice(&[100.0; ULS_DIM]));
        let query = ULSVector::from_slice(&[0.1; ULS_DIM]);
        let (name, _dist) = uls.nearest_anchor(&query).unwrap();
        assert_eq!(name, "origin");
    }

    #[test]
    fn test_temporal_smoothing() {
        let mut uls = UnifiedLatentSpace::new(0.3);
        let mut prev_norm = 0.0;
        for i in 0..10 {
            let features: Vec<f64> = (0..ULS_DIM).map(|_| i as f64 + 0.5).collect();
            let vec = uls.project(&features, "smooth_test");
            let norm = vec.norm();
            if i > 1 {
                // Smoothing should result in gradual changes.
                assert!((norm - prev_norm).abs() < 50.0);
            }
            prev_norm = norm;
        }
    }
}
