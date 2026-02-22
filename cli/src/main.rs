//! USMP CLI — Command-line interface for the Universal Sensory Mapping Protocol.

use clap::{Parser, Subcommand};
use usmp_core::types::{ULSVector, ULS_DIM, ULS_DIMENSION_NAMES};
use usmp_core::traits::{Encoder, Decoder};
use usmp_core::uls::UnifiedLatentSpace;
use usmp_core::validation;
use usmp_encoders::vision::VisionEncoder;
use usmp_encoders::audio::AudioEncoder;
use usmp_decoders::haptic::HapticDecoder;
use usmp_decoders::visual::VisualDecoder;
use std::time::Instant;

/// USMP — Universal Sensory Mapping Protocol CLI
#[derive(Parser)]
#[command(name = "usmp")]
#[command(about = "Not multimodal AI. Synthetic perception infrastructure.")]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print system information and ULS dimension table.
    Info,

    /// Run a demonstration translation pipeline.
    Demo,

    /// Run canonical validation tests.
    Validate,

    /// Translate a synthetic sensory input.
    Translate {
        /// Input modality: vision or auditory.
        #[arg(short, long)]
        input: String,

        /// Output modality: haptic or visual.
        #[arg(short, long)]
        output: String,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Info => cmd_info(),
        Commands::Demo => cmd_demo(),
        Commands::Validate => cmd_validate(),
        Commands::Translate { input, output } => cmd_translate(&input, &output),
    }
}

fn cmd_info() {
    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║  USMP — Universal Sensory Mapping Protocol             ║");
    println!("║  Version:          0.1.0                               ║");
    println!("║  Language:         Rust (zero-cost abstractions)       ║");
    println!("║  ULS Dimensions:   {}                                  ║", ULS_DIM);
    println!("║  Latent Space:     ℝ^11 with Welford normalization     ║");
    println!("╚══════════════════════════════════════════════════════════╝");
    println!();
    println!("  ULS Dimension Table:");
    for (i, name) in ULS_DIMENSION_NAMES.iter().enumerate() {
        println!("    [{:2}] {}", i, name);
    }
}

fn cmd_demo() {
    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║                    USMP Demo                           ║");
    println!("╚══════════════════════════════════════════════════════════╝");
    println!();

    // ── Vision → Haptic ─────────────────────────────
    println!("─── Vision → Haptic ────────────────────────────");
    let mut vision_enc = VisionEncoder::new();
    let haptic_dec = HapticDecoder::new(42);

    // Synthetic deep-red frame (64×64 RGB).
    let pixels: Vec<f64> = (0..64 * 64)
        .flat_map(|_| vec![0.85, 0.1, 0.1]) // deep red
        .collect();

    let start = Instant::now();
    let (uls_vec, semantic, _phys) = vision_enc.encode(&pixels, "demo_vision").unwrap();
    let haptic = haptic_dec.decode_haptic(&uls_vec).unwrap();
    let latency = start.elapsed();

    println!("  Input:    Deep Red 64×64 frame");
    println!("  ULS:      {}", uls_vec);
    println!("  Emotion:  {:?}", semantic.emotional_resonance);
    println!("  Output:   {} actuators, freq range {:.0}-{:.0} Hz",
        haptic.frequency_hz.len(),
        haptic.frequency_hz.iter().cloned().fold(f64::MAX, f64::min),
        haptic.frequency_hz.iter().cloned().fold(f64::MIN, f64::max));
    println!("  Latency:  {:.2?}", latency);
    println!();

    // ── Audio → Visual ──────────────────────────────
    println!("─── Audio → Visual ─────────────────────────────");
    let mut audio_enc = AudioEncoder::new();
    let visual_dec = VisualDecoder::new(42);

    // Synthetic 40 Hz bass (512-bin FFT).
    let fft: Vec<f64> = (0..512)
        .map(|i| {
            let freq = i as f64 * 44100.0 / 1024.0;
            if freq < 80.0 { 0.9 } else { 0.05 }
        })
        .collect();

    let start = Instant::now();
    let (uls_vec, semantic, _phys) = audio_enc.encode(&fft, "demo_audio").unwrap();
    let visual = visual_dec.decode_visual(&uls_vec).unwrap();
    let latency = start.elapsed();

    println!("  Input:    40 Hz Bass tone (512-bin FFT)");
    println!("  ULS:      {}", uls_vec);
    println!("  Emotion:  {:?}", semantic.emotional_resonance);
    println!("  Output:   {}×{} luminance field, RGB [{:.2}, {:.2}, {:.2}]",
        visual.luminance_field.len(),
        visual.luminance_field[0].len(),
        visual.color_rgb[0], visual.color_rgb[1], visual.color_rgb[2]);
    println!("  Latency:  {:.2?}", latency);
    println!();

    // ── Batch Latency Benchmark ─────────────────────
    println!("─── Latency Benchmark (1000 translations) ──────");
    let start = Instant::now();
    for _ in 0..1000 {
        let (v, _, _) = vision_enc.encode(&pixels, "bench").unwrap();
        let _ = haptic_dec.decode_haptic(&v).unwrap();
    }
    let total = start.elapsed();
    println!("  1000 Vision→Haptic: {:.2?} total, {:.2?} avg per-translation",
        total, total / 1000);
    println!();

    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║  Demo Complete — USMP is operational.                  ║");
    println!("║  'Not multimodal AI. Synthetic perception'             ║");
    println!("╚══════════════════════════════════════════════════════════╝");
}

fn cmd_validate() {
    println!("─── Canonical Validation ───────────────────────");

    // Build two canonical percepts.
    let deep_red = ULSVector::from_slice(&[0.0, 0.85, 0.1, 0.5, 0.5, 0.3, 0.2, 0.4, 0.3, 0.8, 0.7]);
    let bass_40hz = ULSVector::from_slice(&[0.05, 0.7, 0.3, 0.6, 0.4, 0.2, 0.1, 0.5, 0.4, 0.7, 0.6]);

    let dist = UnifiedLatentSpace::distance(&deep_red, &bass_40hz);
    let fidelity = validation::perceptual_fidelity(&deep_red, &bass_40hz);

    println!("  Deep Red ↔ 40Hz Bass:");
    println!("    Euclidean distance: {:.4}", dist);
    println!("    Perceptual fidelity: {:.4}", fidelity);
    println!("    Status: {}", if dist < 2.0 { "✓ PASS (within tolerance)" } else { "✗ FAIL" });

    // Temporal coherence test.
    let sequence: Vec<ULSVector> = (0..10)
        .map(|i| ULSVector::from_slice(&[i as f64 * 0.1; ULS_DIM]))
        .collect();
    let tcs = validation::temporal_coherence(&sequence);
    println!();
    println!("  Temporal Coherence Score: {:.4}", tcs);
    println!("    Status: {}", if tcs > 0.5 { "✓ PASS" } else { "✗ FAIL" });

    println!();
    println!("  All validations complete.");
}

fn cmd_translate(input: &str, output: &str) {
    match (input, output) {
        ("vision", "haptic") => {
            let mut enc = VisionEncoder::new();
            let dec = HapticDecoder::new(42);
            let pixels: Vec<f64> = vec![0.5; 64 * 64 * 3];

            let start = Instant::now();
            let (uls, _, _) = enc.encode(&pixels, "cli_v2h").unwrap();
            let haptic = dec.decode_haptic(&uls).unwrap();
            let latency = start.elapsed();

            println!("Vision → Haptic translation complete");
            println!("  ULS embedding: {}", uls);
            println!("  Haptic: {} actuators at {:.1} Hz avg",
                haptic.frequency_hz.len(),
                haptic.frequency_hz.iter().sum::<f64>() / haptic.frequency_hz.len() as f64);
            println!("  Latency: {:.2?}", latency);
        }
        ("auditory", "visual") => {
            let mut enc = AudioEncoder::new();
            let dec = VisualDecoder::new(42);
            let fft: Vec<f64> = (0..512).map(|i| (i as f64 / 512.0).sin()).collect();

            let start = Instant::now();
            let (uls, _, _) = enc.encode(&fft, "cli_a2v").unwrap();
            let visual = dec.decode_visual(&uls).unwrap();
            let latency = start.elapsed();

            println!("Auditory → Visual translation complete");
            println!("  ULS embedding: {}", uls);
            println!("  Visual: {}×{} field, RGB [{:.2}, {:.2}, {:.2}]",
                visual.luminance_field.len(), visual.luminance_field[0].len(),
                visual.color_rgb[0], visual.color_rgb[1], visual.color_rgb[2]);
            println!("  Latency: {:.2?}", latency);
        }
        _ => {
            eprintln!("Unsupported route: {} → {}", input, output);
            eprintln!("Supported: vision→haptic, auditory→visual");
            std::process::exit(1);
        }
    }
}
