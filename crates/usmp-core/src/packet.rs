//! USMP Sensory Packet — Protocol-level data container.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::types::{Modality, ULSVector, SemanticMetadata, PhysicalMetadata};

/// The canonical USMP Sensory Packet.
///
/// Contains everything needed to transmit, verify, and reconstruct
/// a sensory data frame across devices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct USMPPacket {
    // ── Header ───────────────────────────────────
    pub packet_id: String,
    pub protocol_version: String,
    pub timestamp: f64,
    pub sync_clock_ns: u64,

    // ── Identity ─────────────────────────────────
    pub modality: Modality,
    pub sensor_id: String,

    // ── Embedding ────────────────────────────────
    pub uls_embedding: Option<ULSVector>,
    pub feature_tensor: Option<Vec<f64>>,
    pub raw_signal_shape: Option<Vec<usize>>,

    // ── Metadata ─────────────────────────────────
    pub semantic: SemanticMetadata,
    pub physical: PhysicalMetadata,

    // ── Temporal ─────────────────────────────────
    pub window_ms: f64,
    pub phase: f64,
    pub continuity_score: f64,

    // ── Integrity ────────────────────────────────
    pub checksum_algorithm: String,
    pub checksum_digest: String,
}

impl USMPPacket {
    /// Create a new packet with sensible defaults.
    pub fn new(modality: Modality, sensor_id: &str) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        Self {
            packet_id: Uuid::new_v4().to_string(),
            protocol_version: "USMP/1.0".to_string(),
            timestamp: now,
            sync_clock_ns: 0,
            modality,
            sensor_id: sensor_id.to_string(),
            uls_embedding: None,
            feature_tensor: None,
            raw_signal_shape: None,
            semantic: SemanticMetadata::default(),
            physical: PhysicalMetadata::default(),
            window_ms: 20.0,
            phase: 0.0,
            continuity_score: 1.0,
            checksum_algorithm: "sha256".to_string(),
            checksum_digest: String::new(),
        }
    }

    /// Compute and store the SHA-256 checksum of this packet.
    pub fn compute_checksum(&mut self) -> String {
        self.checksum_digest.clear();
        let json = serde_json::to_string(self).unwrap_or_default();
        let hash = Sha256::digest(json.as_bytes());
        self.checksum_digest = format!("{:x}", hash);
        self.checksum_digest.clone()
    }

    /// Verify the packet's checksum.
    pub fn verify_checksum(&self) -> bool {
        let saved = self.checksum_digest.clone();
        let mut temp = self.clone();
        temp.checksum_digest.clear();
        let json = serde_json::to_string(&temp).unwrap_or_default();
        let hash = Sha256::digest(json.as_bytes());
        let computed = format!("{:x}", hash);
        computed == saved
    }

    /// Serialize to JSON string.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }

    /// Deserialize from JSON string.
    pub fn from_json(json: &str) -> Option<Self> {
        serde_json::from_str(json).ok()
    }
}

impl Default for USMPPacket {
    fn default() -> Self {
        Self::new(Modality::Unknown, "default")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_packet_round_trip() {
        let mut pkt = USMPPacket::new(Modality::Vision, "cam-001");
        pkt.compute_checksum();
        let json = pkt.to_json();
        let restored = USMPPacket::from_json(&json).unwrap();
        assert_eq!(restored.modality, Modality::Vision);
        assert_eq!(restored.sensor_id, "cam-001");
    }

    #[test]
    fn test_checksum_verify() {
        let mut pkt = USMPPacket::new(Modality::Haptic, "vest-001");
        pkt.compute_checksum();
        assert!(pkt.verify_checksum());
    }

    #[test]
    fn test_checksum_tamper_detection() {
        let mut pkt = USMPPacket::new(Modality::Auditory, "mic-001");
        pkt.compute_checksum();
        pkt.sensor_id = "tampered".to_string();
        assert!(!pkt.verify_checksum());
    }
}
