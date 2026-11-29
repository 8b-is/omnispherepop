//! Live release benchmark for **Ultra-`p/q`-MoE + `CavemanKvCache`** (`v1.13.0`, `FP_OPS = 0`, `#![no_std]`):
//! Runs a DeepSeek-V3/Mixtral Sparse Mixture-of-Experts (`E=8`, `top_k=2`) with 2-plane router +
//! 1-plane SwiGLU experts + auxiliary-loss-free integer router bias balancing + 1.58-bit Walsh-Hadamard
//! `PqRationalScale` dual-bitplane `CavemanKvCache` (`>10x` KV RAM savings vs FP32) + zero-dequantization
//! causal attention + SafeTensors/`8BQ0` export + 4-way PHX-USP (`Cpu == Apple == Amd == Nvidia`) parity.

use std::time::Instant;

use ospop_sphere::ultra_pq_moe::{
    caveman_kv_attend_q16, run_ultra_pq_moe_pipeline, CavemanKvCache, UltraPqMoeConfig,
    UltraPqMoeLayer,
};

fn main() {
    println!("=== Ultra-p/q-MoE + CavemanKvCache v1.13.0 | Zero-Float (FP_OPS = 0) Benchmark ===");

    let cfg = UltraPqMoeConfig::deepseek_v3_micro();
    let seq_len = 16usize;

    let t0 = Instant::now();
    let receipt = run_ultra_pq_moe_pipeline(cfg, seq_len, 108);
    let total_us = t0.elapsed().as_micros();

    // Pure sparse MoE forward pass latency
    let mut layer = UltraPqMoeLayer::from_synthetic_shard(cfg, 108);
    let tokens: Vec<i32> = (0..(seq_len * cfg.d_model))
        .map(|i| (((i as i32 * 37) % 1024) - 512) * 32)
        .collect();
    let tf = Instant::now();
    let moe_out = layer.forward_seq_q16(&tokens, seq_len, true);
    let moe_us = tf.elapsed().as_micros();

    // Pure CavemanKvCache compact + zero-dequant causal attention latency
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let mut kv = CavemanKvCache::with_capacity(cfg.n_kv_heads, cfg.head_dim, seq_len, cfg.hadamard);
    let tkv = Instant::now();
    for t in 0..seq_len {
        let base = t * cfg.d_model;
        kv.append_token_q16(&tokens[base..base + kv_dim], &tokens[base..base + kv_dim]);
    }
    let mut attn_head = vec![0i32; cfg.head_dim];
    for t in 0..seq_len {
        let q = &tokens[t * cfg.d_model..t * cfg.d_model + cfg.head_dim];
        let _ = caveman_kv_attend_q16(&kv, q, 0, t, &mut attn_head);
    }
    let kv_us = tkv.elapsed().as_micros();

    let moe_comp_x = receipt.moe_fp32_bytes as f64 / receipt.moe_packed_bytes.max(1) as f64;
    let kv_comp_x = receipt.kv_fp32_bytes as f64 / receipt.kv_packed_bytes.max(1) as f64;
    let sparse_savings_pct =
        100.0 * (1.0 - (receipt.active_expert_evals as f64 / receipt.dense_expert_evals.max(1) as f64));

    println!(
        "\n[Geometry] Layer {}/{} | E={} experts, top_k={} | d_model={} | mlp_dim={} | GQA {}Q:{}KV (hd={}) | seq_len={}",
        cfg.layer_idx,
        cfg.total_layers,
        cfg.num_experts,
        cfg.top_k,
        cfg.d_model,
        cfg.mlp_dim,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        seq_len
    );
    println!(
        "  MoE Weights : {} B packed vs {} B FP32 ({:.2}x smaller; 2-plane router + 1-plane SwiGLU experts)",
        receipt.moe_packed_bytes, receipt.moe_fp32_bytes, moe_comp_x
    );
    println!(
        "  Sparse MoE  : {}/{} active expert evals ({:.1}% sparse compute saved) | {} us ({} us/tok) | out[0]={}",
        receipt.active_expert_evals,
        receipt.dense_expert_evals,
        sparse_savings_pct,
        moe_us,
        moe_us / (seq_len as u128),
        moe_out.output_q16[0]
    );
    println!(
        "  Bias Balance: DeepSeek-V3 aux-loss-free imbalance {} -> {} | expert loads={:?}",
        receipt.imbalance_before, receipt.imbalance_after, receipt.expert_loads
    );
    println!(
        "  Caveman KV  : {} B packed vs {} B FP32 ({:.2}x smaller!) | zero-dequant attn MSE={} (Q16) | {} us ({} us/tok)",
        receipt.kv_packed_bytes,
        receipt.kv_fp32_bytes,
        kv_comp_x,
        receipt.kv_attn_mse_q16,
        kv_us,
        kv_us / (seq_len as u128)
    );
    println!(
        "  Wire & USP  : SafeTensors={} B ({} tensors) | 8BQ0 tail={:02x?} | Frame64={} | USP 4-way={} (witness=0x{:08x}) | total={} us",
        receipt.safetensors_bytes,
        receipt.safetensors_tensors,
        &receipt.header_8bq[60..64],
        receipt.frame64_ok,
        receipt.usp_4way_parity,
        receipt.usp_witness_u32,
        total_us
    );
}
