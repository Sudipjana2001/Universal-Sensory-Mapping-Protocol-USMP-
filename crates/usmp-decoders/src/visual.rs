//! Visual Decoder — ULS → visual display rendering.
//!
//! Maps ULS dimensions to visual output parameters:
//! luminance field, RGB color, particle velocity, animation speed.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use usmp_core::error::UsmpResult;
use usmp_core::traits::Decoder;
use usmp_core::types::{Modality, ULSVector, VisualFieldPacket};

/// Decodes ULS embeddings into visual display parameters.
///
/// # OOP Design
/// Implements the `Decoder` trait for visual output devices.
/// Uses ULS coordinates to drive luminance, color, particle field, and animation.
pub struct VisualDecoder {
    rng: StdRng,
    field_size: usize,
}

impl VisualDecoder {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: StdRng::seed_from_u64(seed),
            field_size: 16,
        }
    }

    /// Generate visual output from a ULS vector.
    fn generate_visual(&mut self, vector: &ULSVector) -> VisualFieldPacket {
        let coords = &vector.coordinates;

        let intensity = coords[1].clamp(0.0, 1.0);
        let hue = coords[0].clamp(0.0, 1.0);
        let texture = coords[6].clamp(0.0, 1.0);
        let warmth = coords[9].clamp(0.0, 1.0);
        let temporal = coords[2].clamp(0.0, 1.0);

        // HSV-to-RGB conversion for hue mapping.
        let (r, g, b) = hsv_to_rgb(hue * 360.0, 0.7 + warmth * 0.3, intensity);
        let color_rgb = [r, g, b];

        let field_size = self.field_size;

        // Luminance field (16×16 flat).
        let mut luminance_field = Vec::with_capacity(field_size * field_size);
        for row in 0..field_size {
            for col in 0..field_size {
                let nx = col as f64 / field_size as f64;
                let ny = row as f64 / field_size as f64;
                let pattern = ((nx * texture * 10.0).sin() * 0.3
                    + (ny * texture * 10.0).cos() * 0.3
                    + 0.5)
                    * intensity;
                let jitter: f64 = self.rng.gen::<f64>() * 0.02;
                luminance_field.push((pattern + jitter).clamp(0.0, 1.0));
            }
        }

        // Particle velocity field (16×16 flat).
        let mut particle_velocity = Vec::with_capacity(field_size * field_size);
        for row in 0..field_size {
            for col in 0..field_size {
                let cx = col as f64 / field_size as f64 - 0.5;
                let cy = row as f64 / field_size as f64 - 0.5;
                let angle = cy.atan2(cx) + temporal * std::f64::consts::PI;
                let speed = (cx * cx + cy * cy).sqrt() * intensity * 0.5;
                particle_velocity.push([
                    (angle.cos() * speed).clamp(-1.0, 1.0),
                    (angle.sin() * speed).clamp(-1.0, 1.0),
                ]);
            }
        }

        let animation_speed =
            (temporal * 2.0 + coords[10].clamp(0.0, 1.0) * 0.5).clamp(0.0, 5.0);

        VisualFieldPacket {
            luminance_field,
            color_rgb,
            particle_velocity,
            animation_speed,
            opacity: intensity,
        }
    }
}

impl Decoder for VisualDecoder {
    fn modality(&self) -> Modality {
        Modality::Vision
    }

    fn decode_visual(&self, vector: &ULSVector) -> UsmpResult<VisualFieldPacket> {
        let mut copy = Self::new(42);
        copy.rng = self.rng.clone();
        Ok(copy.generate_visual(vector))
    }
}

/// Convert HSV to RGB. h ∈ [0, 360], s ∈ [0, 1], v ∈ [0, 1].
fn hsv_to_rgb(h: f64, s: f64, v: f64) -> (f64, f64, f64) {
    let h = h % 360.0;
    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r1, g1, b1) = match h as u32 {
        0..=59 => (c, x, 0.0),
        60..=119 => (x, c, 0.0),
        120..=179 => (0.0, c, x),
        180..=239 => (0.0, x, c),
        240..=299 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    (r1 + m, g1 + m, b1 + m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use usmp_core::types::ULS_DIM;

    #[test]
    fn test_visual_decode() {
        let decoder = VisualDecoder::new(42);
        let vec = ULSVector::from_slice(&[0.5; ULS_DIM]);
        let result = decoder.decode_visual(&vec);
        assert!(result.is_ok());
        let pkt = result.unwrap();
        assert_eq!(pkt.luminance_field.len(), 256);
        assert_eq!(pkt.particle_velocity.len(), 256);
    }

    #[test]
    fn test_color_bounds() {
        let decoder = VisualDecoder::new(42);
        let vec = ULSVector::from_slice(&[0.8; ULS_DIM]);
        let pkt = decoder.decode_visual(&vec).unwrap();
        for c in &pkt.color_rgb {
            assert!(*c >= 0.0 && *c <= 1.0);
        }
    }

    #[test]
    fn test_opacity_tracks_intensity() {
        let decoder = VisualDecoder::new(42);
        let bright = ULSVector::from_slice(&[1.0; ULS_DIM]);
        let dark = ULSVector::from_slice(&[0.0; ULS_DIM]);
        let bright_pkt = decoder.decode_visual(&bright).unwrap();
        let dark_pkt = decoder.decode_visual(&dark).unwrap();
        assert!(bright_pkt.opacity > dark_pkt.opacity);
    }

    #[test]
    fn test_hsv_to_rgb_pure_red() {
        let (r, g, b) = hsv_to_rgb(0.0, 1.0, 1.0);
        assert!((r - 1.0).abs() < 1e-6);
        assert!(g.abs() < 1e-6);
        assert!(b.abs() < 1e-6);
    }
}
