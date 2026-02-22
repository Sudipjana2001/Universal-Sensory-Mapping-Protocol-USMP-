//! Streaming — Buffered packet flow and temporal synchronization.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use crate::packet::USMPPacket;

/// Thread-safe, bounded packet stream with back-pressure.
///
/// When the buffer is full, the oldest packet is dropped (back-pressure).
pub struct USMPStream {
    stream_id: String,
    buffer: Arc<Mutex<VecDeque<USMPPacket>>>,
    buffer_size: usize,
    active: bool,
    total_packets: u64,
    dropped_packets: u64,
}

impl USMPStream {
    pub fn new(stream_id: &str, buffer_size: usize) -> Self {
        Self {
            stream_id: stream_id.to_string(),
            buffer: Arc::new(Mutex::new(VecDeque::with_capacity(buffer_size))),
            buffer_size: buffer_size.max(1),
            active: true,
            total_packets: 0,
            dropped_packets: 0,
        }
    }

    /// Push a packet. Returns false if the stream is stopped.
    pub fn push(&mut self, packet: USMPPacket) -> bool {
        if !self.active {
            return false;
        }
        if let Ok(mut buf) = self.buffer.lock() {
            if buf.len() >= self.buffer_size {
                buf.pop_front();
                self.dropped_packets += 1;
            }
            buf.push_back(packet);
            self.total_packets += 1;
            true
        } else {
            false
        }
    }

    /// Get the last N packets.
    pub fn get_window(&self, n: usize) -> Vec<USMPPacket> {
        if let Ok(buf) = self.buffer.lock() {
            buf.iter().rev().take(n).rev().cloned().collect()
        } else {
            Vec::new()
        }
    }

    pub fn stop(&mut self) { self.active = false; }
    pub fn start(&mut self) { self.active = true; }
    pub fn clear(&mut self) {
        if let Ok(mut buf) = self.buffer.lock() { buf.clear(); }
    }
    pub fn len(&self) -> usize {
        self.buffer.lock().map(|b| b.len()).unwrap_or(0)
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    pub fn stream_id(&self) -> &str { &self.stream_id }
    pub fn total_packets(&self) -> u64 { self.total_packets }
    pub fn dropped_packets(&self) -> u64 { self.dropped_packets }
}

/// Temporal synchronizer — aligns packets across multiple streams.
pub struct TemporalSynchronizer {
    tolerance_ns: u64,
    buffers: HashMap<String, Vec<USMPPacket>>,
}

impl TemporalSynchronizer {
    pub fn new(tolerance_ms: f64) -> Self {
        Self {
            tolerance_ns: (tolerance_ms * 1_000_000.0) as u64,
            buffers: HashMap::new(),
        }
    }

    pub fn add_stream(&mut self, stream_id: &str) {
        self.buffers.entry(stream_id.to_string()).or_default();
    }

    pub fn push(&mut self, stream_id: &str, packet: USMPPacket) {
        self.buffers
            .entry(stream_id.to_string())
            .or_default()
            .push(packet);
        // Prevent unbounded growth.
        if let Some(buf) = self.buffers.get_mut(stream_id) {
            if buf.len() > 100 {
                *buf = buf.split_off(buf.len() - 100);
            }
        }
    }

    /// Try to synchronize: returns a packet from each stream within tolerance.
    pub fn synchronize(&mut self) -> Option<HashMap<String, USMPPacket>> {
        if self.buffers.len() < 2 {
            return None;
        }

        let stream_ids: Vec<String> = self.buffers.keys().cloned().collect();
        let ref_id = &stream_ids[0];

        let ref_pkt = self.buffers.get(ref_id)?.last()?.clone();
        let ref_time = ref_pkt.sync_clock_ns;

        let mut result = HashMap::new();
        result.insert(ref_id.clone(), ref_pkt);

        for sid in &stream_ids[1..] {
            let nearest = self.find_nearest(sid, ref_time)?;
            result.insert(sid.clone(), nearest);
        }
        Some(result)
    }

    fn find_nearest(&self, stream_id: &str, ref_ns: u64) -> Option<USMPPacket> {
        let buf = self.buffers.get(stream_id)?;
        buf.iter()
            .min_by_key(|p| {
                let diff = if p.sync_clock_ns > ref_ns {
                    p.sync_clock_ns - ref_ns
                } else {
                    ref_ns - p.sync_clock_ns
                };
                diff
            })
            .filter(|p| {
                let diff = if p.sync_clock_ns > ref_ns {
                    p.sync_clock_ns - ref_ns
                } else {
                    ref_ns - p.sync_clock_ns
                };
                diff <= self.tolerance_ns
            })
            .cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Modality;

    #[test]
    fn test_stream_push_and_window() {
        let mut stream = USMPStream::new("test", 10);
        for _ in 0..5 {
            stream.push(USMPPacket::new(Modality::Vision, "cam"));
        }
        assert_eq!(stream.len(), 5);
        assert_eq!(stream.get_window(3).len(), 3);
    }

    #[test]
    fn test_stream_backpressure() {
        let mut stream = USMPStream::new("test", 3);
        for _ in 0..10 {
            stream.push(USMPPacket::new(Modality::Vision, "cam"));
        }
        assert_eq!(stream.len(), 3);
        assert_eq!(stream.dropped_packets(), 7);
    }

    #[test]
    fn test_stream_stop() {
        let mut stream = USMPStream::new("test", 10);
        stream.stop();
        assert!(!stream.push(USMPPacket::new(Modality::Vision, "cam")));
    }
}
