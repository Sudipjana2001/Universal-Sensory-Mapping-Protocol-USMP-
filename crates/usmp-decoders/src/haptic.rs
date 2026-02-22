//! Haptic Decoder — ULS → haptic actuator signal rendering.
//!
//! Maps ULS dimensions to physical haptic parameters:
//! vibration frequency, amplitude, pressure vectors, actuator topology.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use usmp_core::error::UsmpResult;
use usmp_core::traits::Decoder;
use usmp_core::types::{HapticSignalPacket, Modality, ULSVector};

/// Decodes ULS embeddings into haptic actuator signals.
///
/// # OOP Design
/// Implements the `Decoder` trait. Uses deterministic RNG for
/// spatially-varying vibration fields (reproducible with seed).
pub struct HapticDecoder {
    rng: StdRng,
    grid_size: usize,
    n_actuators: usize,
}

impl HapticDecoder {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            grid_size: 8,
            n_actuators: 16,
        }
    }

    /// Generate the haptic signal from a ULS vector.
    fn generate_signal(&mut self, vector: &ULSVector) -> HapticSignalPacket {
        let coords = &vector.coordinates;

        // Map ULS dimensions to haptic parameters.
        let base_freq = 20.0 + coords[0].clamp(0.0, 1.0) * 480.0; // 20-500 Hz
        let intensity = coords[1].clamp(0.0, 1.0);
        let texture = coords[6].clamp(0.0, 1.0);
        let warmth = coords[9].clamp(0.0, 1.0);

        // Per-actuator frequencies.
        let frequency_hz: Vec<f64> = (0..self.n_actuators)
            .map(|i| {
                let offset = (i as f64 / self.n_actuators as f64 - 0.5) * 0.2;
                (base_freq * (1.0 + offset + texture * 0.1)).clamp(20.0, 500.0)
            })
            .collect();

        // Per-actuator amplitudes.
        let amplitude: Vec<f64> = (0..self.n_actuators)
            .map(|i| {
                let spatial_fade = 1.0 - (i as f64 / self.n_actuators as f64 - 0.5).abs();
                (intensity * spatial_fade * (1.0 + warmth * 0.3)).clamp(0.0, 1.0)
            })
            .collect();

        // Pressure vectors (3D force per actuator).
        let pressure_vectors: Vec<[f64; 3]> = (0..self.n_actuators)
            .map(|i| {
                let angle = 2.0 * std::f64::consts::PI * i as f64 / self.n_actuators as f64;
                let sx = coords[3].clamp(0.0, 1.0);
                let sy = coords[4].clamp(0.0, 1.0);
                let sz = coords[5].clamp(0.0, 1.0);
                [
                    (angle.cos() * sx * intensity).clamp(-1.0, 1.0),
                    (angle.sin() * sy * intensity).clamp(-1.0, 1.0),
                    (sz * intensity * 0.5).clamp(-1.0, 1.0),
                ]
            })
            .collect();

        // Actuator topology (4×4 flat grid).
        let mut actuator_topology = Vec::with_capacity(16);
        for r in 0..4 {
            for c in 0..4 {
                let dist = ((r as f64 - 1.5).powi(2) + (c as f64 - 1.5).powi(2)).sqrt() / 2.12;
                actuator_topology.push(intensity * (1.0 - dist).max(0.0));
            }
        }

        // Spatial vibration field (8×8 flat).
        let grid_size = self.grid_size;
        let mut spatial_vibration_field = Vec::with_capacity(grid_size * grid_size);
        for r in 0..grid_size {
            for c in 0..grid_size {
                let jitter: f64 = self.rng.gen::<f64>() * 0.05;
                let wave = ((r as f64 + c as f64) * texture * 0.5).sin() * 0.5 + 0.5;
                spatial_vibration_field.push((wave * intensity + jitter).clamp(0.0, 1.0));
            }
        }

        HapticSignalPacket {
            frequency_hz,
            amplitude,
            pressure_vectors,
            actuator_topology,
            spatial_vibration_field,
            duration_ms: 20.0,
        }
    }
}

impl Decoder for HapticDecoder {
    fn modality(&self) -> Modality {
        Modality::Haptic
    }

    fn decode_haptic(&self, vector: &ULSVector) -> UsmpResult<HapticSignalPacket> {
        // Clone to get mutable access to RNG — Decoder trait is &self.
        let mut copy = Self::new(42);
        copy.rng = self.rng.clone();
        Ok(copy.generate_signal(vector))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use usmp_core::types::ULS_DIM;

    #[test]
    fn test_haptic_decode() {
        let decoder = HapticDecoder::new(42);
        let vec = ULSVector::from_slice(&[0.5; ULS_DIM]);
        let result = decoder.decode_haptic(&vec);
        assert!(result.is_ok());
        let pkt = result.unwrap();
        assert_eq!(pkt.frequency_hz.len(), 16);
        assert_eq!(pkt.amplitude.len(), 16);
        assert_eq!(pkt.actuator_topology.len(), 16);
        assert_eq!(pkt.spatial_vibration_field.len(), 64);
    }

    #[test]
    fn test_freq_bounds() {
        let decoder = HapticDecoder::new(42);
        let vec = ULSVector::from_slice(&[1.0; ULS_DIM]);
        let pkt = decoder.decode_haptic(&vec).unwrap();
        for freq in &pkt.frequency_hz {
            assert!(*freq >= 20.0 && *freq <= 500.0);
        }
    }

    #[test]
    fn test_amplitude_bounds() {
        let decoder = HapticDecoder::new(42);
        let vec = ULSVector::from_slice(&[0.8; ULS_DIM]);
        let pkt = decoder.decode_haptic(&vec).unwrap();
        for amp in &pkt.amplitude {
            assert!(*amp >= 0.0 && *amp <= 1.0);
        }
    }
}
