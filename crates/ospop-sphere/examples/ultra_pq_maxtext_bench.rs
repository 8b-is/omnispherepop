//! Live release benchmark for **Ultra-`p/q`-MaxText** (`FP_OPS = 0`, `#![no_std]` core):
//! Runs a full causal MaxText Transformer Decoder Layer (GQA + Bhaskara Integer RoPE +
//! Integer RMSNorm + Integer Rational SwiGLU + Continued-Fraction `p/q · 2^m` Progressive
//! 1-Plane / 2-Plane Dual-Bitplane Weights) + SafeTensors/`8BQ0` export + 4-way PHX-USP parity.

use std::time::Instant;

use ospop_sphere::ultra_pq_maxtext::{
    run_ultra_pq_maxtext_pipeline, UltraPqMaxTextConfig, UltraPqMaxTextLayer,
};

fn main() {
    println!("=== Ultra-p/q-MaxText v1.12.0 | Zero-Float (FP_OPS = 0) Decoder Benchmark ===");

    let cfg = UltraPqMaxTextConfig {
        layer_idx: 14,
        total_layers: 32,
        d_model: 256,
        n_heads: 8,
        n_kv_heads: 2,
        head_dim: 32,
        mlp_dim: 512,
        hadamard: true,
    };
    let seq_len = 16usize;

    let t0 = Instant::now();
    let receipt = run_ultra_pq_maxtext_pipeline(cfg, seq_len, 108);
    let total_us = t0.elapsed().as_micros();

    // Also time pure causal forward pass latency cleanly
    let layer = UltraPqMaxTextLayer::from_synthetic_maxtext_shard(cfg, 108);
    let tokens: Vec<i32> = (0..(seq_len * cfg.d_model))
        .map(|i| (((i as i32 * 37) % 1024) - 512) * 32)
        .collect();
    let tf = Instant::now();
    let out = layer.forward_causal_seq_q16(&tokens, seq_len);
    let fwd_us = tf.elapsed().as_micros();

    let comp_x = receipt.fp32_bytes as f64 / receipt.packed_bytes as f64;
    let gain_2p = if receipt.two_plane_mse_q16 > 0 {
        receipt.pq_cf_mse_q16 as f64 / receipt.two_plane_mse_q16 as f64
    } else {
        0.0
    };

    println!(
        "\n[Geometry] MaxText Layer {}/{} | d_model={} | GQA {}Q:{}KV (head_dim={}) | SwiGLU mlp_dim={} | seq_len={}",
        cfg.layer_idx, cfg.total_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.mlp_dim, seq_len
    );
    println!(
        "  Footprint : {} B packed vs {} B FP32 ({:.2}x smaller; 2-plane Q/V/O + 1-plane K/SwiGLU)",
        receipt.packed_bytes, receipt.fp32_bytes, comp_x
    );
    println!(
        "  Scale MSE : 1-plane pow2={} | 1-plane CF p/q={} | 2-plane progressive p/q={} ({:.2}x lower MSE!)",
        receipt.pow2_scale_mse_q16, receipt.pq_cf_mse_q16, receipt.two_plane_mse_q16, gain_2p
    );
    println!(
        "  Causal Fwd: {} us for {} tokens ({} us/tok, zero FP dequant, zero floats) | out[0]={}",
        fwd_us,
        seq_len,
        fwd_us / (seq_len as u128),
        out[0]
    );
    println!(
        "  Wire & USP: SafeTensors={} B ({} tensors) | 8BQ0 tail={:02x?} | Frame64={} | USP 4-way={} (witness=0x{:08x}) | total={} us",
        receipt.safetensors_bytes,
        receipt.safetensors_tensors,
        &receipt.header_8bq[60..64],
        receipt.frame64_ok,
        receipt.usp_4way_parity,
        receipt.usp_witness_u32,
        total_us
    );
}
