//! Live release benchmark for `ospop-sphere`:
//! 1) Part 1: MaxText/Flax -> HF/OSPOP `PARAM_MAPPING` + fused stride-transposed Hadamard ternary pack
//!    + zero-dequantization bitplane GEMV + SafeTensors & `8BQ0` emission (`FP_OPS = 0`).
//! 2) Part 2: Sovereign `{<3,<3,<3 x 108}` `SphereLoop108` vs Baseline PTQ ablation (`FP_OPS = 0`).

use std::time::Instant;

use ospop_ports::splitmix64;
use ospop_sphere::maxtext_bridge::{
    fused_transpose_quantize_ternary_q16, map_maxtext_param_name, ternary_bitplane_gemv_q16,
};
use ospop_sphere::safetensors_wire::{encode_8bq_header, verify_safetensors_envelope, SafeTensorsBuilder};
use ospop_sphere::sphere_loop108::run_sphere_vs_ptq_ablation;
use ospop_sphere::Q16_ONE;

fn main() {
    println!("=== ospop-sphere v1.11.0 | Zero-Float (FP_OPS = 0) Benchmark ===");

    // --- PART 1: MaxText/Orbax -> Fused Transpose + Hadamard Ternary + Zero-Dequant GEMV ---
    let flax_key = "params-decoder-layers-layers_14-self_attention-query-kernel";
    let mapped = map_maxtext_param_name(flax_key, 32).expect("maxtext key");
    let (in_dim, out_dim) = (256usize, 128usize);
    let mut seed = 0x0001_088B_u64;
    let mut flax_w = Vec::with_capacity(in_dim * out_dim);
    for _ in 0..(in_dim * out_dim) {
        seed = splitmix64(seed);
        let centered = (((seed & 0xFFFF) as i32) - 32_768) >> 1;
        flax_w.push(centered);
    }

    let t0 = Instant::now();
    let tile = fused_transpose_quantize_ternary_q16(
        &mapped.hf_name,
        &flax_w,
        in_dim,
        out_dim,
        mapped.needs_transpose,
        256,
        true,
    );
    let pack_us = t0.elapsed().as_micros();

    let x: Vec<i32> = (0..in_dim)
        .map(|i| ((i as i32 % 17) - 8) * (Q16_ONE / 16))
        .collect();
    let mut y = vec![0i32; out_dim];
    let mut x_rot = vec![0i32; in_dim];

    let t_gemv = Instant::now();
    let gemv_iters = 200;
    for _ in 0..gemv_iters {
        ternary_bitplane_gemv_q16(&tile, &x, &mut y, &mut x_rot);
    }
    let gemv_ns = t_gemv.elapsed().as_nanos() / gemv_iters;

    let mut st = SafeTensorsBuilder::new();
    st.add_packed_tile(&tile, false);
    let st_bytes = st.finish();
    let (st_count, st_payload) = verify_safetensors_envelope(&st_bytes).expect("valid st");
    let hdr_8bq = encode_8bq_header(
        tile.rows as u32,
        tile.cols as u32,
        tile.group_size as u16,
        tile.group_scales.len() as u32,
        tile.witness_u32,
        tile.hadamard,
    );
    let frame = tile.seal_phx_frame64(14);
    assert!(frame.check_spark_contract().is_ok());

    println!("\n[Part 1] MaxText/Flax -> HF/OSPOP Fused Stride-Transpose + Hadamard 1.58b");
    println!("  flax_key  : {flax_key}");
    println!(
        "  hf_key    : {} (transpose={}, tier={:?})",
        mapped.hf_name, mapped.needs_transpose, mapped.precision_tier
    );
    println!(
        "  pack      : {}x{} -> {} B packed vs {} B FP32 ({:.2}x smaller) in {} us",
        tile.rows,
        tile.cols,
        tile.packed_bytes(),
        tile.fp32_bytes(),
        tile.fp32_bytes() as f64 / tile.packed_bytes() as f64,
        pack_us
    );
    println!(
        "  bitplane GEMV : {} ns/call (zero FP dequant) | y[0]={} | witness=0x{:08x}",
        gemv_ns, y[0], tile.witness_u32
    );
    println!(
        "  wire      : SafeTensors={} B ({} tensors, {} B payload) | 8BQ0 tail={:02x?}",
        st_bytes.len(),
        st_count,
        st_payload,
        &hdr_8bq[60..64]
    );

    // --- PART 2: Sovereign {<3,<3,<3 x 108} SphereLoop108 vs Baseline PTQ ---
    let t1 = Instant::now();
    let ablation = run_sphere_vs_ptq_ablation(64, 16, 32, 4, 108);
    let loop_us = t1.elapsed().as_micros();

    let b = &ablation.baseline_ptq;
    let s = &ablation.sovereign_sphere;
    let ratio = if s.ternary_eval_mse_q16 > 0 {
        b.ternary_eval_mse_q16 as f64 / s.ternary_eval_mse_q16 as f64
    } else {
        0.0
    };

    println!("\n[Part 2] {{<3,<3,<3 x 108}} SphereLoop108 vs Baseline PTQ (batch=64, 16->32->4)");
    println!(
        "  Baseline PTQ (108 Q16 steps -> post-hoc ternary): init_mse={} -> ternary_eval_mse={}",
        b.initial_train_mse_q16, b.ternary_eval_mse_q16
    );
    println!(
        "  SphereLoop108 (STE+Hadamard+Sphere+SkipAdamW+CORDIS): init_mse={} -> ternary_eval_mse={} ({:.2}x lower MSE!)",
        s.initial_train_mse_q16, s.ternary_eval_mse_q16, ratio
    );
    println!(
        "  CORDIS rollbacks={} | SkipStepAdamW skips={} | USP 4-way parity={} (witness=0x{:08x})",
        s.cordis_rollbacks, s.skip_steps, s.usp_4way_parity, s.usp_witness_u32
    );
    println!(
        "  Packed w1+w2: {} B vs {} B FP32 | SafeTensors={} B ({} tensors) | total ablation time={} us",
        s.w1_tile.packed_bytes() + s.w2_tile.packed_bytes(),
        s.w1_tile.fp32_bytes() + s.w2_tile.fp32_bytes(),
        s.safetensors_bytes,
        s.safetensors_tensors,
        loop_us
    );
}
