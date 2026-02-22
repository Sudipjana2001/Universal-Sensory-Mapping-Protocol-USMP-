//! Adaptive Learning — On-device feedback collection and mapping optimization.
//!
//! Collects user quality ratings for translation configurations and uses
//! stochastic hill climbing to tune ULS mapping weights locally.

use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};

use nalgebra::SVector;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::types::ULS_DIM;

/// A single user feedback record.
#[derive(Debug, Clone)]
pub struct FeedbackEntry {
    /// The dimensional scaling weights used during translation.
    pub mapping_weights: SVector<f64, ULS_DIM>,
    /// The user's provided quality score (0.0 to 1.0).
    pub quality_score: f64,
    /// Timestamp of the feedback collection.
    pub timestamp: f64,
}

impl FeedbackEntry {
    pub fn new(mapping_weights: SVector<f64, ULS_DIM>, quality_score: f64) -> Self {
        Self {
            mapping_weights,
            quality_score: quality_score.clamp(0.0, 1.0),
            timestamp: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0),
        }
    }
}

/// Collects and stores user feedback for translation quality.
pub struct FeedbackCollector {
    entries: VecDeque<FeedbackEntry>,
    max_entries: usize,
}

impl FeedbackCollector {
    /// Creates a new feedback collector.
    pub fn new(max_entries: usize) -> Self {
        Self {
            entries: VecDeque::with_capacity(max_entries),
            max_entries,
        }
    }

    /// Record a user feedback entry.
    pub fn add(&mut self, mapping_weights: SVector<f64, ULS_DIM>, quality_score: f64) {
        let entry = FeedbackEntry::new(mapping_weights, quality_score);
        if self.entries.len() >= self.max_entries {
            self.entries.pop_front();
        }
        self.entries.push_back(entry);
    }

    /// Returns a slice of the stored entries.
    pub fn entries(&self) -> &VecDeque<FeedbackEntry> {
        &self.entries
    }

    /// Number of collected feedback records.
    pub fn count(&self) -> usize {
        self.entries.len()
    }

    /// Empties the collection.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// The mean quality score of all recorded feedback.
    pub fn average_quality(&self) -> f64 {
        if self.entries.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.entries.iter().map(|e| e.quality_score).sum();
        sum / self.entries.len() as f64
    }
}

impl Default for FeedbackCollector {
    fn default() -> Self {
        Self::new(10000)
    }
}

/// Optimizes ULS mapping weights using collected feedback.
///
/// Uses zero-dependency Stochastic Hill Climbing to find weight vectors
/// that maximize user quality ratings locally.
pub struct MappingOptimizer {
    pub current_weights: SVector<f64, ULS_DIM>,
    rng: StdRng,
}

impl MappingOptimizer {
    pub fn new(seed: u64) -> Self {
        Self {
            current_weights: SVector::from_element(1.0),
            rng: StdRng::seed_from_u64(seed),
        }
    }

    /// Predicts the quality of a given weight vector based on historical feedback
    /// using Gaussian radial basis function similarities.
    fn predict_quality(&self, test_weights: &SVector<f64, ULS_DIM>, entries: &VecDeque<FeedbackEntry>) -> f64 {
        let mut sim_y_sum = 0.0;
        let mut sim_total = 0.0;

        for entry in entries {
            let diff = test_weights - entry.mapping_weights;
            let dist_sq = diff.norm_squared();
            let similarity = (-dist_sq).exp(); // RBF
            sim_y_sum += similarity * entry.quality_score;
            sim_total += similarity;
        }

        if sim_total < 1e-12 {
            0.5 // Default fallback entirely neutral if no similarity
        } else {
            sim_y_sum / sim_total
        }
    }

    /// Optimize mapping weights based on collected feedback.
    ///
    /// Returns the active (possibly improved) weight vector.
    pub fn optimize(&mut self, collector: &FeedbackCollector, max_iterations: usize) -> SVector<f64, ULS_DIM> {
        if collector.count() < 3 {
            return self.current_weights;
        }

        let mut best_weights = self.current_weights;
        let mut best_score = self.predict_quality(&best_weights, collector.entries());
        
        let initial_score = best_score;
        let step_size = 0.1; // StdDev for gaussian noise perturbation

        for _ in 0..max_iterations {
            let mut candidate = best_weights;
            
            // Perturb each dimension safely.
            for i in 0..ULS_DIM {
                let noise: f64 = (self.rng.gen::<f64>() - 0.5) * 2.0 * step_size;
                candidate[i] = (candidate[i] + noise).clamp(0.01, 5.0);
            }

            let candidate_score = self.predict_quality(&candidate, collector.entries());

            // Hill climbing: strict geometric improvement
            if candidate_score > best_score {
                best_weights = candidate;
                best_score = candidate_score;
            }
        }

        // Only adopt if we found a measurable improvement
        if best_score > initial_score + 1e-4 {
            self.current_weights = best_weights;
        }

        self.current_weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feedback_collector_limits() {
        let mut collector = FeedbackCollector::new(2);
        let w = SVector::from_element(1.0);
        collector.add(w, 0.5);
        collector.add(w, 0.6);
        assert_eq!(collector.count(), 2);
        
        // This should evict the 0.5 score
        collector.add(w, 1.0);
        assert_eq!(collector.count(), 2);
        assert!((collector.average_quality() - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_mapping_optimizer_converges() {
        let mut collector = FeedbackCollector::new(100);
        
        // Let's create a scenario where lowering intensity (index 1) gives high scores,
        // while the default weights give low scores.
        
        let mut bad_weights = SVector::from_element(1.0); // Baseline
        collector.add(bad_weights, 0.1);

        let mut good_weights = SVector::from_element(1.0);
        good_weights[1] = 0.3; // Low intensity is good!
        collector.add(good_weights, 0.9);

        // Suboptimal weights
        let mut ok_weights = SVector::from_element(1.0);
        ok_weights[1] = 0.6;
        collector.add(ok_weights, 0.5);

        let mut optimizer = MappingOptimizer::new(42);
        
        // It starts with the default `[1.0; 11]` weights.
        assert_eq!(optimizer.current_weights[1], 1.0);

        optimizer.optimize(&collector, 500);

        // The optimizer should have lowered the intensity coordinate (index 1) 
        // toward the 0.3 value that scored a 0.9.
        assert!(optimizer.current_weights[1] < 0.6);
    }
}
