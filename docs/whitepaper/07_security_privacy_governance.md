# Chapter 7: Security, Privacy, and Governance

## 7.1 Security Model

### 7.1.1 Packet Integrity
Every USMP packet includes an integrity checksum:
- Algorithm: SHA-256 (default), SHA-512, BLAKE2b
- Computed over all packet fields except the checksum itself
- Verified on reception before processing

### 7.1.2 Encryption
Optional packet-level encryption:
- AES-256-GCM (hardware-accelerated on most platforms)
- ChaCha20-Poly1305 (software-friendly alternative)
- Per-session key exchange (TLS 1.3 / Noise Protocol)
- Key rotation support via key IDs

### 7.1.3 Authentication
Device-level authentication:
- Mutual TLS for device-to-device communication
- USMP device certificates
- Capability attestation

## 7.2 Privacy Model

### 7.2.1 Edge-First Privacy
The primary privacy guarantee: **sensory data never leaves the device**.

- All encoding, projection, and decoding happens on-device
- No telemetry, no cloud inference, no data upload
- ULS embeddings are compact (11 floats) — not recoverable to raw signals

### 7.2.2 Data Minimization
- Raw sensor data is discarded after feature extraction
- Only ULS embeddings + metadata are stored/transmitted
- Configurable retention policies per stream

### 7.2.3 Consent Model
- Per-modality consent (user can disable specific senses)
- Per-device consent (which devices receive which streams)
- Audit log of all sensory data flows

## 7.3 Protocol Governance

### 7.3.1 Versioning
Protocol version format: `USMP/major.minor`
- Major: Breaking changes to packet format or ULS dimensions
- Minor: Backward-compatible additions (new metadata fields, codecs)

### 7.3.2 Standardization Roadmap

| Phase | Timeline | Milestone |
|-------|----------|-----------|
| Phase 1 | Current | Reference implementation (Python) |
| Phase 2 | +6 months | Production implementation (Rust) |
| Phase 3 | +12 months | Device SDK (iOS, Android, Linux) |
| Phase 4 | +18 months | Industry working group formation |
| Phase 5 | +24 months | Formal specification (RFC/ISO) |

### 7.3.3 Ecosystem Strategy
- Open-source reference implementation
- Plugin marketplace for community-contributed encoders/decoders
- Certification program for USMP-compliant devices
- Interoperability test suite
- Developer documentation and tutorials
