#![forbid(unsafe_code)]

use std::time::Instant;

use cordis_core::{Context, Kernel};
use ospop_core::loopkit;
use phx_usp::AppleDispatch;
use wst_core::RewardWeightsQ16;
use wst_hug::{default_quantize_arms, install_phx_wst_usp_stack, WstHug};

fn main() {
    let snap = ospop_academy::demo_snapshot().expect("demo snapshot");
    let weights = snap
        .tensors()
        .get("layer.weight")
        .expect("layer.weight")
        .clone();

    // 1. CORDIS convergence + 4-Backend Bit-Exact PhxThoughtFrame64 Proof
    let mut kernel = Kernel::new(Context::root());
    install_phx_wst_usp_stack(&mut kernel, snap.clone()).expect("CORDIS stack convergence");
    let verified_frame = kernel
        .root_ctx()
        .with_service::<phx_usp::PhxThoughtFrame64, phx_usp::PhxThoughtFrame64>(
            "phx.usp.verified_frame",
            |f| *f,
        )
        .expect("verified 4-backend frame");
    println!(
        "=== 1. CORDIS (+) PHX (+) USP 4-Backend Bit-Exact Proof ===\n  Cpu == Apple == Amd == Nvidia: PASS | witness=0x{:08x} | printable={} | checksum={}",
        verified_frame.witness_u32(),
        verified_frame.is_printable(),
        verified_frame.checksum_i64()
    );

    // 2. Baseline: Hand-designed loopkit::run_quantize_ratchet (budget = 24)
    let budget = 24usize;
    let t_ratchet = Instant::now();
    let ratchet = loopkit::run_quantize_ratchet("layer.weight", &weights, 128, budget)
        .expect("loopkit ratchet");
    let ratchet_us = t_ratchet.elapsed().as_micros();

    // 3. Graph-Native Thompson Sampling (GNTS) with O(deg) Edge Teleportation (budget = 24)
    let t_gnts = Instant::now();
    let mut hug = WstHug::new(
        snap,
        "layer.weight",
        AppleDispatch::new(),
        default_quantize_arms(),
        RewardWeightsQ16::default(),
    );
    for _ in 0..budget {
        hug.step().expect("GNTS hug step");
    }
    let gnts_us = t_gnts.elapsed().as_micros();
    let teleport_pct = (hug.teleport_hits * 100) / (budget as u64);

    println!("\n=== 2. LIVE Benchmark: GNTS (CORDIS-WST) vs loopkit::run_quantize_ratchet (budget={budget}) ===");
    println!(
        "  loopkit ratchet : best_mse={:.6} ({}) | steps={} | kept={} | wall={} us",
        ratchet.best_metric,
        ratchet.best_hypothesis,
        ratchet.steps_executed,
        ratchet.kept_count,
        ratchet_us
    );
    println!(
        "  CORDIS-WST GNTS : best_mse={:.6} ({:?}) | exec={} | teleport={}/{} ({}%) | nodes={} edges={} | wall={} us",
        hug.best_mse,
        hug.best_action,
        hug.executions,
        hug.teleport_hits,
        budget,
        teleport_pct,
        hug.graph.node_count(),
        hug.graph.edge_count(),
        gnts_us
    );
}
