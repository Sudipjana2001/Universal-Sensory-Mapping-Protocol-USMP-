//! Perceptual Validation Metrics — Psychophysics-grounded quality measures.

use crate::types::{ULSVector, ULS_DIM};

/// Cross-Modal Consistency Score (CMCS).
/// Measures cluster alignment between two groups of ULS vectors.
/// Returns ∈ [0, 1]. Higher = better alignment.
pub fn cross_modal_consistency(group_a: &[ULSVector], group_b: &[ULSVector]) -> f64 {
    if group_a.is_empty() || group_b.is_empty() {
        return 0.0;
    }

    let centroid = |group: &[ULSVector]| -> [f64; ULS_DIM] {
        let mut c = [0.0; ULS_DIM];
        for v in group {
            for i in 0..ULS_DIM {
                c[i] += v.coordinates[i];
            }
        }
        let n = group.len() as f64;
        for x in c.iter_mut() {
            *x /= n;
        }
        c
    };

    let ca = centroid(group_a);
    let cb = centroid(group_b);

    let inter_dist: f64 = ca.iter().zip(cb.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();

    let intra_dist = |group: &[ULSVector], cent: &[f64; ULS_DIM]| -> f64 {
        let total: f64 = group.iter().map(|v| {
            (0..ULS_DIM).map(|i| (v.coordinates[i] - cent[i]).powi(2)).sum::<f64>().sqrt()
        }).sum();
        total / group.len() as f64
    };

    let intra_a = intra_dist(group_a, &ca);
    let intra_b = intra_dist(group_b, &cb);
    let intra_avg = (intra_a + intra_b) / 2.0 + 1e-12;

    (1.0 / (1.0 + inter_dist / intra_avg)).clamp(0.0, 1.0)
}

/// Perceptual Fidelity Index (PFI).
/// Measures encode→decode→re-encode information preservation.
/// Returns ∈ [0, 1]. Higher = better fidelity.
pub fn perceptual_fidelity(original: &ULSVector, reconstructed: &ULSVector) -> f64 {
    let diff = original.coordinates - reconstructed.coordinates;
    let mse: f64 = diff.iter().map(|x| x * x).sum::<f64>() / ULS_DIM as f64;
    (-mse).exp()
}

/// Temporal Coherence Score (TCS).
/// Evaluates smoothness of successive ULS translations.
/// Returns ∈ [0, 1]. Higher = smoother transitions.
pub fn temporal_coherence(sequence: &[ULSVector]) -> f64 {
    if sequence.len() < 2 {
        return 1.0;
    }

    let velocities: Vec<f64> = sequence
        .windows(2)
        .map(|w| w[0].distance_to(&w[1]))
        .collect();

    let mean: f64 = velocities.iter().sum::<f64>() / velocities.len() as f64;
    if mean < 1e-12 {
        return 1.0;
    }

    let variance: f64 = velocities.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / velocities.len() as f64;
    let cv = variance.sqrt() / (mean + 1e-12);

    (1.0 / (1.0 + cv)).clamp(0.0, 1.0)
}

/// Weber Fraction Compliance.
/// Checks if the mapping respects Weber's law: ΔR/R = constant.
/// Returns ∈ [0, 1]. Higher = better compliance.
pub fn weber_compliance(stimuli: &[ULSVector], responses: &[ULSVector], dimension: usize) -> f64 {
    if stimuli.len() != responses.len() || stimuli.len() < 3 {
        return 0.0;
    }

    let dim = dimension.min(ULS_DIM - 1);
    let mut pairs: Vec<(f64, f64)> = stimuli
        .iter()
        .zip(responses.iter())
        .map(|(s, r)| (s.coordinates[dim], r.coordinates[dim]))
        .collect();

    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let fractions: Vec<f64> = pairs
        .windows(2)
        .map(|w| {
            let delta_r = (w[1].1 - w[0].1).abs();
            let r_base = w[0].1.abs() + 1e-12;
            delta_r / r_base
        })
        .collect();

    if fractions.is_empty() {
        return 0.0;
    }

    let mean: f64 = fractions.iter().sum::<f64>() / fractions.len() as f64;
    let variance: f64 = fractions.iter().map(|f| (f - mean).powi(2)).sum::<f64>() / fractions.len() as f64;
    let cv = variance.sqrt() / (mean + 1e-12);

    (1.0 / (1.0 + cv)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_perfect_fidelity() {
        let v = ULSVector::from_slice(&[0.5; ULS_DIM]);
        assert!((perceptual_fidelity(&v, &v) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_empty_cmcs() {
        assert!(cross_modal_consistency(&[], &[]).abs() < 1e-10);
    }

    #[test]
    fn test_single_vector_tcs() {
        let v = ULSVector::from_slice(&[0.5; ULS_DIM]);
        assert!((temporal_coherence(&[v]) - 1.0).abs() < 1e-10);
    }
}
