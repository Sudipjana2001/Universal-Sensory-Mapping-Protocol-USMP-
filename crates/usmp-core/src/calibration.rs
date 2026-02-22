//! Calibration — Per-user perceptual profiles and accessibility presets.

use nalgebra::SVector;
use serde::{Deserialize, Serialize};

use crate::types::{ULSVector, ULS_DIM};

/// Per-user calibration profile.
///
/// Stores dimension-level weights and thresholds that modify
/// how ULS projections behave for an individual user.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationProfile {
    pub profile_id: String,
    pub name: String,
    /// Per-dimension scaling weights ∈ [0, 2]. 1.0 = default.
    pub dimension_weights: SVector<f64, ULS_DIM>,
    /// Per-dimension perception thresholds ∈ [0, 1].
    pub thresholds: SVector<f64, ULS_DIM>,
    /// Accessibility flags.
    pub accessibility: Vec<String>,
}

impl CalibrationProfile {
    pub fn new(id: &str, name: &str) -> Self {
        Self {
            profile_id: id.to_string(),
            name: name.to_string(),
            dimension_weights: SVector::from_element(1.0),
            thresholds: SVector::zeros(),
            accessibility: Vec::new(),
        }
    }

    /// Apply calibration to a ULS vector (immutable, returns new vector).
    pub fn apply(&self, vector: &ULSVector) -> ULSVector {
        let mut calibrated = vector.clone();
        for i in 0..ULS_DIM {
            // Zero out sub-threshold signals.
            if calibrated.coordinates[i].abs() < self.thresholds[i] {
                calibrated.coordinates[i] = 0.0;
            }
            // Apply weight.
            calibrated.coordinates[i] *= self.dimension_weights[i];
        }
        calibrated
    }
}

impl Default for CalibrationProfile {
    fn default() -> Self {
        Self::new("default", "Default Profile")
    }
}

// ─── Accessibility Presets ───────────────────────────────────

/// Low-vision preset: reduces visual-dependent dimensions.
pub fn low_vision_profile() -> CalibrationProfile {
    let mut p = CalibrationProfile::new("low_vision", "Low Vision Accessibility");
    p.dimension_weights[0] = 0.3; // reduce color dependence
    p.dimension_weights[1] = 0.5; // reduce intensity
    p.dimension_weights[9] = 1.5; // boost emotional resonance
    p.accessibility.push("low_vision".to_string());
    p
}

/// Hearing-impaired preset: boosts spatial and tactile channels.
pub fn hearing_impaired_profile() -> CalibrationProfile {
    let mut p = CalibrationProfile::new("hearing_impaired", "Hearing Impaired Accessibility");
    p.dimension_weights[3] = 1.5;
    p.dimension_weights[4] = 1.5;
    p.dimension_weights[5] = 1.5;
    p.dimension_weights[6] = 1.5;
    p.thresholds[0] = 0.2;
    p.accessibility.push("hearing_impaired".to_string());
    p
}

/// Reduced-mobility preset: minimizes haptic intensity.
pub fn reduced_mobility_profile() -> CalibrationProfile {
    let mut p = CalibrationProfile::new("reduced_mobility", "Reduced Mobility Accessibility");
    p.dimension_weights[1] = 0.3;
    p.dimension_weights[7] = 0.3;
    p.accessibility.push("reduced_mobility".to_string());
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_weights() {
        let p = CalibrationProfile::default();
        for i in 0..ULS_DIM {
            assert!((p.dimension_weights[i] - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn test_apply_weights() {
        let mut p = CalibrationProfile::default();
        p.dimension_weights[0] = 0.5;
        let vec = ULSVector::from_slice(&[1.0; ULS_DIM]);
        let result = p.apply(&vec);
        assert!((result.coordinates[0] - 0.5).abs() < 1e-10);
        assert!((result.coordinates[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_threshold_zeroing() {
        let mut p = CalibrationProfile::default();
        p.thresholds[0] = 0.5;
        let vec = ULSVector::from_slice(&[0.3; ULS_DIM]);
        let result = p.apply(&vec);
        assert!((result.coordinates[0]).abs() < 1e-10); // below threshold
    }

    #[test]
    fn test_low_vision_preset() {
        let p = low_vision_profile();
        assert!(p.dimension_weights[0] < 1.0);
        assert!(p.accessibility.contains(&"low_vision".to_string()));
    }
}
