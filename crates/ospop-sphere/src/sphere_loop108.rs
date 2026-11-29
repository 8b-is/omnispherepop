//! The `{<3,<3,<3 x 108}` Spherical Training Loop (`SphereLoop108`) — "in a loop, in a sphere":
//! Fuses pure-functional `SphereMlpParams`, zero-allocation `SphereAutograd` (Ternary STE + Hadamard),
//! `SkipStepAdamW`, exact integer **Hypersphere Geodesic Projection**, `CORDIS` reversible rollback,
//! and 4-backend bit-exact `PHX-USP` (`Cpu == Apple == Amd == Nvidia`) verification.

use alloc::vec::Vec;

use cordis_core::Context;
use ospop_ports::splitmix64;
use ospop_ports::train_collectives::skip_step_adamw_ternary_q16;
use phx_usp::{
    fnv1a_u32, AmdDispatch, AppleDispatch, CpuDispatch, KernelArg, NvDispatch, PhxDispatchPacket,
    PhxDispatchable,
};

use crate::maxtext_bridge::{fused_transpose_quantize_ternary_q16, PackedTernaryTile};
use crate::safetensors_wire::{encode_8bq_header, verify_safetensors_envelope, SafeTensorsBuilder};
use crate::sphere_autograd::{eval_ternary_mse_q16, forward_and_vjp_q16, QuantMode, SphereScratch};
use crate::sphere_tree::SphereMlpParams;
use crate::{Q16_ONE, SPHERE_MALA_BEADS};

/// Configuration for `SphereLoop108`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SphereLoopConfig {
    pub beads: usize,
    pub base_lr_q16: i32,
    pub wd_q16: i32,
    pub sphere_radius_q16: u32,
    pub max_grad_energy: u64,
    pub mode: QuantMode,
    pub project_sphere: bool,
    pub cordis_rollback: bool,
}

impl SphereLoopConfig {
    /// Sovereign `{<3,<3,<3 x 108}` Spherical Ternary STE + Hadamard + CORDIS config.
    /// Note: in `skip_step_adamw_ternary_q16`, `m_q16 / isqrt(v_q16)` carries Q8 magnitude (`256`),
    /// so `base_lr_q16 = 16` produces an effective Q16 step size of `~0.0625` (`4096 / 65536`).
    #[must_use]
    pub const fn sovereign_108() -> Self {
        Self {
            beads: SPHERE_MALA_BEADS,
            base_lr_q16: 24,
            wd_q16: 32,
            sphere_radius_q16: Q16_ONE as u32,
            max_grad_energy: 1u64 << 34,
            mode: QuantMode::TernarySte { hadamard: true },
            project_sphere: true,
            cordis_rollback: true,
        }
    }

    /// Baseline Q16 training config (apples-to-apples LR for comparing against Post-Training Quantization).
    #[must_use]
    pub const fn baseline_ptq_108() -> Self {
        Self {
            beads: SPHERE_MALA_BEADS,
            base_lr_q16: 24,
            wd_q16: 32,
            sphere_radius_q16: Q16_ONE as u32,
            max_grad_energy: 1u64 << 34,
            mode: QuantMode::FullQ16,
            project_sphere: false,
            cordis_rollback: false,
        }
    }
}

/// Complete verified receipt from a `SphereLoop108` run.
#[derive(Clone, Debug)]
pub struct SphereLoopReceipt {
    pub beads_run: usize,
    pub initial_train_mse_q16: u64,
    pub final_train_mse_q16: u64,
    pub best_train_mse_q16: u64,
    pub ternary_eval_mse_q16: u64,
    pub skip_steps: usize,
    pub cordis_rollbacks: usize,
    pub usp_4way_parity: bool,
    pub usp_witness_u32: u32,
    pub w1_tile: PackedTernaryTile,
    pub w2_tile: PackedTernaryTile,
    pub safetensors_bytes: usize,
    pub safetensors_tensors: usize,
    pub header_8bq: [u8; 64],
}

/// Exact integer triangular warmup + linear decay LR schedule over `total_beads` (`FP_OPS = 0`).
#[inline]
#[must_use]
pub const fn integer_sphere_lr_q16(step: usize, total_beads: usize, base_lr_q16: i32) -> i32 {
    if total_beads == 0 {
        return base_lr_q16;
    }
    let w_raw = total_beads / 9;
    let warmup = if w_raw > 1 { w_raw } else { 1 }; // First 12 beads of 108 = warmup
    let min_raw = base_lr_q16 / 8;
    let min_lr = if min_raw > 2 { min_raw } else { 2 };
    if step < warmup {
        let num = (base_lr_q16 as i64) * ((step + 1) as i64);
        let lr = (num / (warmup as i64)) as i32;
        if lr < min_lr {
            min_lr
        } else {
            lr
        }
    } else {
        let remain = total_beads.saturating_sub(step);
        let span_raw = total_beads.saturating_sub(warmup);
        let span = if span_raw > 1 { span_raw } else { 1 };
        let decayed = ((base_lr_q16 as i64) * (remain as i64)) / (span as i64);
        let lr = decayed as i32;
        if lr < min_lr {
            min_lr
        } else {
            lr
        }
    }
}

/// Run the full `SphereLoop108` loop (`0` floats, `0` unsafe, `0` hot-loop allocs),
/// sealing final weights into `PackedTernaryTile`s, SafeTensors, `.8bq` header,
/// and 4-backend `PHX-USP` (`Cpu == Apple == Amd == Nvidia`) parity verification.
#[must_use]
pub fn run_sphere_loop_108(
    mut params: SphereMlpParams,
    x_q16: &[i32],
    y_q16: &[i32],
    cfg: SphereLoopConfig,
) -> (SphereMlpParams, SphereLoopReceipt) {
    let batch = x_q16.len() / params.in_dim;
    let mut sc = SphereScratch::new(batch, params.in_dim, params.hidden_dim, params.out_dim);

    if cfg.project_sphere {
        params.project_rows_onto_sphere_q16(cfg.sphere_radius_q16);
    }

    let cordis_root = Context::root();
    let _scope = cordis_root.isolate("sphere-loop-108");

    let mut initial_mse = u64::MAX;
    let mut best_mse = u64::MAX;
    let mut last_mse = u64::MAX;
    let mut skip_steps = 0usize;
    let mut cordis_rollbacks = 0usize;
    let mut lr_damp_shift: u32 = 0;

    params.flatten_into(&mut sc.best_flat_params);

    for step in 0..cfg.beads {
        let mse = forward_and_vjp_q16(&params, x_q16, y_q16, cfg.mode, &mut sc);
        if step == 0 {
            initial_mse = mse;
        }
        last_mse = mse;

        // CORDIS reversible guard: snapshot best spherical state; rollback on post-warmup divergence
        if mse <= best_mse {
            best_mse = mse;
            params.flatten_into(&mut sc.best_flat_params);
            lr_damp_shift = lr_damp_shift.saturating_sub(1);
        } else if cfg.cordis_rollback && step > 18 && mse > best_mse.saturating_mul(3) / 2 {
            params.load_from_flat(&sc.best_flat_params);
            sc.flat_m.fill(0);
            cordis_rollbacks += 1;
            lr_damp_shift = (lr_damp_shift + 1).min(3);
            continue;
        }

        params.flatten_into(&mut sc.flat_params);
        let lr = (integer_sphere_lr_q16(step, cfg.beads, cfg.base_lr_q16) >> lr_damp_shift).max(2);
        let applied = skip_step_adamw_ternary_q16(
            &mut sc.flat_params,
            &sc.flat_grads,
            &mut sc.flat_m,
            &mut sc.flat_v,
            &mut sc.flat_delta_trits,
            lr,
            cfg.wd_q16,
            cfg.max_grad_energy,
        );
        if !applied {
            skip_steps += 1;
            continue;
        }

        params.load_from_flat(&sc.flat_params);
        if cfg.project_sphere {
            params.project_rows_onto_sphere_q16(cfg.sphere_radius_q16);
        }
    }

    // Evaluate post-update MSE and restore best spherical checkpoint if CORDIS rollback is enabled
    let post_mse = forward_and_vjp_q16(&params, x_q16, y_q16, cfg.mode, &mut sc);
    let _ = last_mse;
    let final_train_mse = if cfg.cordis_rollback && post_mse > best_mse {
        params.load_from_flat(&sc.best_flat_params);
        best_mse
    } else {
        if post_mse < best_mse {
            best_mse = post_mse;
        }
        post_mse
    };
    let eval_hadamard = matches!(cfg.mode, QuantMode::TernarySte { hadamard: true });
    let ternary_eval_mse = eval_ternary_mse_q16(&params, x_q16, y_q16, eval_hadamard, &mut sc);

    // Pack trained layers into dual-bitplane PackedTernaryTiles
    let w1_tile = fused_transpose_quantize_ternary_q16(
        "sphere.w1",
        &params.w1,
        params.hidden_dim,
        params.in_dim,
        false,
        params.in_dim,
        eval_hadamard,
    );
    let w2_tile = fused_transpose_quantize_ternary_q16(
        "sphere.w2",
        &params.w2,
        params.out_dim,
        params.hidden_dim,
        false,
        params.hidden_dim,
        eval_hadamard,
    );

    // Emit spec-compliant SafeTensors + 8BQ0 header
    let mut st = SafeTensorsBuilder::new();
    st.add_packed_tile(&w1_tile, true);
    st.add_packed_tile(&w2_tile, true);
    st.add_i32("sphere.b1", &[params.hidden_dim], &params.b1);
    st.add_i32("sphere.b2", &[params.out_dim], &params.b2);
    let st_bytes = st.finish();
    let (st_tensors, _) = verify_safetensors_envelope(&st_bytes).unwrap_or((0, 0));

    let header_8bq = encode_8bq_header(
        w1_tile.rows as u32,
        w1_tile.cols as u32,
        w1_tile.group_size as u16,
        w1_tile.group_scales.len() as u32,
        w1_tile.witness_u32,
        eval_hadamard,
    );

    // Verify 4-backend bit-exact PHX-USP parity (Cpu == Apple == Amd == Nvidia)
    let mut digest = [0u8; 32];
    digest[0..4].copy_from_slice(&w1_tile.witness_u32.to_le_bytes());
    digest[4..8].copy_from_slice(&w2_tile.witness_u32.to_le_bytes());
    digest[8..16].copy_from_slice(&ternary_eval_mse.to_le_bytes());
    digest[16..20].copy_from_slice(&params.witness_u32().to_le_bytes());
    digest[20..24].copy_from_slice(&(cfg.beads as u32).to_le_bytes());
    let packet = PhxDispatchPacket::from_action(
        0x5350_4831, // "SPH1"
        digest,
        (cfg.beads % 108) as u8,
        (11, 5),
    );
    let i8_probe = w1_tile.unpack_trits_i8();
    let args = [KernelArg::I8Slice(&i8_probe)];

    let mut cpu = CpuDispatch::default();
    let mut apple = AppleDispatch::default();
    let mut amd = AmdDispatch::default();
    let mut nv = NvDispatch::default();

    let r_cpu = cpu.launch_phx(&packet, &args);
    let r_apple = apple.launch_phx(&packet, &args);
    let r_amd = amd.launch_phx(&packet, &args);
    let r_nv = nv.launch_phx(&packet, &args);

    let (usp_4way_parity, usp_witness_u32) = match (r_cpu, r_apple, r_amd, r_nv) {
        (Ok(c), Ok(a), Ok(m), Ok(n)) => {
            let eq = c.output_frame == a.output_frame
                && c.output_frame == m.output_frame
                && c.output_frame == n.output_frame;
            (eq, c.output_frame.witness_u32())
        }
        _ => (false, fnv1a_u32(&digest)),
    };

    let receipt = SphereLoopReceipt {
        beads_run: cfg.beads,
        initial_train_mse_q16: initial_mse,
        final_train_mse_q16: final_train_mse,
        best_train_mse_q16: best_mse,
        ternary_eval_mse_q16: ternary_eval_mse,
        skip_steps,
        cordis_rollbacks,
        usp_4way_parity,
        usp_witness_u32,
        w1_tile,
        w2_tile,
        safetensors_bytes: st_bytes.len(),
        safetensors_tensors: st_tensors,
        header_8bq,
    };
    (params, receipt)
}

/// Generate a deterministic non-linear teacher dataset in Q16 (`FP_OPS = 0`)
/// for benchmarking PTQ vs `SphereLoop108` Ternary STE QAT.
#[must_use]
pub fn make_spherical_teacher_dataset_q16(
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    seed: u64,
) -> (Vec<i32>, Vec<i32>) {
    let mut s = seed;
    let mut next_q16 = || -> i32 {
        s = splitmix64(s);
        // Range [-Q16_ONE, +Q16_ONE]
        (((s & 0x1FFFF) as i32) - Q16_ONE) >> 1
    };

    let mut x = Vec::with_capacity(batch * in_dim);
    for _ in 0..(batch * in_dim) {
        x.push(next_q16());
    }

    // Non-linear spherical teacher: combines signed Hadamard-like XOR-parity & piecewise L1/ReLU
    let mut y = Vec::with_capacity(batch * out_dim);
    for b in 0..batch {
        let xr = &x[b * in_dim..(b + 1) * in_dim];
        for o in 0..out_dim {
            let mut acc: i64 = 0;
            for (i, &xv) in xr.iter().enumerate() {
                let sign: i64 = if ((i + o) & 1) == 0 { 1 } else { -1 };
                let nl = if xv > 0 { xv as i64 } else { (xv as i64) >> 2 };
                acc += sign * nl;
            }
            let target = (acc / (in_dim.max(1) as i64))
                .clamp(-(Q16_ONE as i64), Q16_ONE as i64) as i32;
            y.push(target);
        }
    }
    (x, y)
}

/// Side-by-side ablation comparing:
/// - **Baseline PTQ:** Q16 MLP trained 108 steps → post-training ternary quantization
/// - **Sovereign `SphereLoop108`:** Ternary STE QAT + Orthogonal Hadamard + Hypersphere Projection + `SkipStepAdamW` + CORDIS Guard
#[derive(Clone, Debug)]
pub struct SphereVsPtqAblation {
    pub baseline_ptq: SphereLoopReceipt,
    pub sovereign_sphere: SphereLoopReceipt,
}

#[must_use]
pub fn run_sphere_vs_ptq_ablation(
    batch: usize,
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    seed: u64,
) -> SphereVsPtqAblation {
    let (x, y) = make_spherical_teacher_dataset_q16(batch, in_dim, out_dim, seed);
    let init = SphereMlpParams::init_deterministic(in_dim, hidden_dim, out_dim, seed ^ 0x108);

    let (_, baseline_ptq) =
        run_sphere_loop_108(init.clone(), &x, &y, SphereLoopConfig::baseline_ptq_108());
    let (_, sovereign_sphere) =
        run_sphere_loop_108(init, &x, &y, SphereLoopConfig::sovereign_108());

    SphereVsPtqAblation {
        baseline_ptq,
        sovereign_sphere,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maxtext_bridge::{map_maxtext_param_name, ternary_bitplane_gemv_q16};
    use crate::safetensors_wire::MAGIC_8BQ;
    use crate::sphere_tree::l2_norm_q16;
    use ospop_ports::train_collectives::PrecisionTier;

    #[test]
    fn maxtext_param_mapping_and_fused_transpose_quantize() {
        let mapped = map_maxtext_param_name(
            "params-decoder-layers-layers_14-self_attention-query-kernel",
            32,
        )
        .expect("mapped");
        assert_eq!(mapped.hf_name, "model.layers.14.self_attn.q_proj.weight");
        assert!(mapped.needs_transpose);
        assert_eq!(mapped.precision_tier, PrecisionTier::Group64TwoPlane320Bpw);

        let mlp = map_maxtext_param_name("params-decoder-layers-layers_10-mlp-wi_0-kernel", 32)
            .expect("mapped mlp");
        assert_eq!(mlp.hf_name, "model.layers.10.mlp.gate_proj.weight");
        assert_eq!(mlp.precision_tier, PrecisionTier::Group128OnePlane160Bpw);

        // Synthetic Flax (in=16, out=8) -> transposed HF (rows=8, cols=16)
        let mut flax = Vec::with_capacity(16 * 8);
        for i in 0..16 {
            for o in 0..8 {
                let v = if (i + o) % 3 == 0 {
                    Q16_ONE
                } else if (i + o) % 3 == 1 {
                    -Q16_ONE
                } else {
                    0
                };
                flax.push(v);
            }
        }
        let tile = fused_transpose_quantize_ternary_q16(
            &mapped.hf_name,
            &flax,
            16,
            8,
            true,
            16,
            true,
        );
        assert_eq!(tile.rows, 8);
        assert_eq!(tile.cols, 16);
        assert!(tile.packed_bytes() < tile.fp32_bytes() / 4);

        // Verify PhxFrame64 spark contract
        let frame = tile.seal_phx_frame64(14);
        assert!(frame.check_spark_contract().is_ok());

        // Verify zero-dequantization bitplane GEMV matches dequantized matvec closely
        let x: Vec<i32> = (0..16).map(|i| (i - 8) * 4096).collect();
        let mut y_bitplane = [0i32; 8];
        let mut x_scratch = [0i32; 16];
        ternary_bitplane_gemv_q16(&tile, &x, &mut y_bitplane, &mut x_scratch);
        let w_deq = tile.dequantize_q16();
        for r in 0..8 {
            let mut ref_acc: i64 = 0;
            for c in 0..16 {
                ref_acc += (w_deq[r * 16 + c] as i64) * (x[c] as i64);
            }
            let y_ref = (ref_acc >> 16) as i32;
            let diff = (y_bitplane[r] - y_ref).abs();
            // Integer WHT Q8 rounding tolerance across 16 elements
            assert!(diff <= 2048, "row {r}: bitplane={} ref={}", y_bitplane[r], y_ref);
        }
    }

    #[test]
    fn hypersphere_projection_pins_exact_radius() {
        let mut p = SphereMlpParams::init_deterministic(16, 16, 4, 42);
        let radius = (Q16_ONE as u32) * 2;
        p.project_rows_onto_sphere_q16(radius);
        for row in p.w1.as_chunks::<16>().0 {
            let norm = l2_norm_q16(row);
            let err = norm.abs_diff(radius as u64);
            assert!(err <= 64, "row norm {norm} deviated from {radius}");
        }
    }

    #[test]
    fn sphere_loop_108_converges_and_passes_4way_usp_parity() {
        let ablation = run_sphere_vs_ptq_ablation(32, 16, 16, 4, 108);
        let s = &ablation.sovereign_sphere;
        let b = &ablation.baseline_ptq;

        // Sovereign 108-bead loop must converge strongly on ternary eval
        assert!(
            s.ternary_eval_mse_q16 < s.initial_train_mse_q16,
            "expected convergence: init={} final_ternary={}",
            s.initial_train_mse_q16,
            s.ternary_eval_mse_q16
        );
        // Must beat naive post-training quantization on ternary inference MSE!
        assert!(
            s.ternary_eval_mse_q16 <= b.ternary_eval_mse_q16,
            "expected Sphere STE QAT ({}) <= Baseline PTQ ({})",
            s.ternary_eval_mse_q16,
            b.ternary_eval_mse_q16
        );
        assert!(s.usp_4way_parity, "4-backend USP parity failed");
        assert_eq!(&s.header_8bq[0..4], &MAGIC_8BQ);
        assert_eq!(s.safetensors_tensors, 10);
    }
}
