#![forbid(unsafe_code)]

use cordis_core::{Kernel, KernelError};
use ospop_core::snapshot::Snapshot;
use ospop_runtime::{Program, Runtime, Scheme, Threshold};
use phx_usp::{
    AmdDispatch, AppleDispatch, CpuDispatch, Doorbell, KernelArg, NvDispatch, PhxDispatchPacket,
    PhxDispatchReceipt, PhxDispatchable, PhxThoughtFrame64,
};
use serde_json::Value;
use wst_core::{
    node_id_from_digest, ActionTag, HadamardTag, NodeFeaturesQ16, NodeId, RewardQ16,
    RewardWeightsQ16, SchemeTag, UltraGraph, WNode, WstPolicy, Q16_ONE,
};

#[derive(Clone, Debug)]
pub struct HugStepReceipt {
    pub step: u8,
    pub action: ActionTag,
    pub teleported: bool,
    pub mse_q16: i32,
    pub reward_q16: i32,
    pub phx_receipt: PhxDispatchReceipt,
}

/// CORDIS-WST "Hugging" Agent wrapping `ospop_runtime::Runtime` + `UltraGraph` + `WstPolicy` + `PhxDispatchable`.
pub struct WstHug<D: PhxDispatchable> {
    pub graph: UltraGraph,
    pub policy: WstPolicy,
    pub runtime: Runtime,
    pub backend: D,
    pub tensor: String,
    pub current: NodeId,
    pub snapshot_digest: [u8; 32],
    pub mala_step: u8,
    pub two_heats: (u8, u8),
    pub teleport_hits: u64,
    pub executions: u64,
    pub best_mse: f64,
    pub best_action: ActionTag,
}

impl<D: PhxDispatchable> WstHug<D> {
    pub fn new(
        snapshot: Snapshot,
        tensor: &str,
        backend: D,
        arms: Vec<ActionTag>,
        weights: RewardWeightsQ16,
    ) -> Self {
        let digest = digest_from_hex(snapshot.id());
        let root_id = node_id_from_digest(&digest);
        let mut graph = UltraGraph::new();
        graph.insert_node(WNode {
            id: root_id,
            digest,
            t: 0,
            features: NodeFeaturesQ16::default(),
        });
        let mut runtime = Runtime::new();
        runtime.load_snapshot(snapshot);
        Self {
            graph,
            policy: WstPolicy::new(root_id ^ 0x6201_0862, arms, weights),
            runtime,
            backend,
            tensor: tensor.to_string(),
            current: root_id,
            snapshot_digest: digest,
            mala_step: 0,
            two_heats: (10, 6),
            teleport_hits: 0,
            executions: 0,
            best_mse: f64::INFINITY,
            best_action: ActionTag::NoOp,
        }
    }

    pub fn action_to_program(&self, action: ActionTag) -> Program {
        match action {
            ActionTag::Quantize {
                group_log2,
                scheme,
                hadamard,
            } => Program::Quantize {
                tensor: self.tensor.clone(),
                group_size: 1usize << group_log2,
                threshold: Threshold::Auto,
                scheme: match scheme {
                    SchemeTag::Ternary => Scheme::Ternary,
                    SchemeTag::Qdelta(l) => Scheme::Qdelta { level: l as usize },
                },
                hadamard: !matches!(hadamard, HadamardTag::None),
                hadamard_2d_rows: match hadamard {
                    HadamardTag::TwoD(r) => Some(1usize << r),
                    _ => None,
                },
            },
            ActionTag::AnyRate {
                group_log2,
                planes,
                hadamard,
            } => Program::AnyRate {
                tensor: self.tensor.clone(),
                group_size: 1usize << group_log2,
                planes: planes as usize,
                hadamard,
            },
            _ => Program::Inspect,
        }
    }

    /// Execute one bounded (`mala_step mod 108`) WST hug step:
    /// observe -> GNTS choose -> O(deg) Edge Teleportation OR Execute+PHX Dispatch -> update posterior.
    pub fn step(&mut self) -> Result<HugStepReceipt, String> {
        self.policy.set_two_heats(self.two_heats.0, self.two_heats.1);
        let action = self.policy.choose(&self.graph, self.current);

        // Mandatory VERIFY_PCC safe-point at mala_step == 108 (reset modulo 108)
        if self.mala_step >= 107 {
            let pcc_pkt = PhxDispatchPacket {
                frame: phx_usp::PhxFrame64::sentinel(Doorbell::VerifyPcc),
                witness: phx_usp::fnv1a_u32(&phx_usp::PhxFrame64::sentinel(Doorbell::VerifyPcc).bytes),
            };
            let _ = self
                .backend
                .launch_phx(&pcc_pkt, &[])
                .map_err(|e| format!("VERIFY_PCC failed: {e:?}"))?;
            self.mala_step = 0;
        }

        // Fast path: O(deg) Edge Teleportation when (current, action) was already evaluated!
        if let Some((edge_id, phx_receipt, fallback_reward)) = self
            .graph
            .find_teleport_edge(self.current, action)
            .map(|e| (e.id, e.receipt, e.reward))
        {
            let reward = self
                .graph
                .bump_teleport_visit(edge_id)
                .unwrap_or(fallback_reward);
            self.teleport_hits += 1;
            self.policy.update(&self.graph, self.current, action, reward);
            let step = self.mala_step;
            self.mala_step = (self.mala_step + 1) % 108;
            return Ok(HugStepReceipt {
                step,
                action,
                teleported: true,
                mse_q16: Q16_ONE - reward.fidelity_q16,
                reward_q16: reward.scalar_q16(self.policy.weights),
                phx_receipt,
            });
        }

        // Cold path: execute Program + dispatch PHX 64B packet through USP backend + record UltraGraph edge!
        let program = self.action_to_program(action);
        let val = self.runtime.execute(&program)?;
        self.executions += 1;

        let (features, reward, mse) = extract_q16_obs(&val);
        if mse < self.best_mse {
            self.best_mse = mse;
            self.best_action = action;
            // Warm up Tummo slightly on improvement, damp Water on stagnation
            self.two_heats = ((self.two_heats.0 + 1).min(15), self.two_heats.1.saturating_sub(1).max(2));
        } else {
            self.two_heats = (self.two_heats.0.saturating_sub(1).max(2), (self.two_heats.1 + 1).min(15));
        }

        let packet = PhxDispatchPacket::from_action(
            action.to_u32(),
            self.snapshot_digest,
            self.mala_step,
            self.two_heats,
        );
        let phx_receipt = self
            .backend
            .launch_phx(&packet, &[KernelArg::I32Slice(&features.vals)])
            .map_err(|e| format!("PHX USP dispatch error: {e:?}"))?;

        let mut next_digest = self.snapshot_digest;
        next_digest[0..4].copy_from_slice(&phx_receipt.output_frame.witness_u32().to_le_bytes());
        let next_id = node_id_from_digest(&next_digest);
        self.graph.insert_node(WNode {
            id: next_id,
            digest: next_digest,
            t: self.graph.node_count() as u64,
            features,
        });
        self.graph.record(
            self.current,
            next_id,
            action,
            packet.frame,
            packet.witness,
            phx_receipt,
            reward,
        );
        self.policy.update(&self.graph, self.current, action, reward);

        let step = self.mala_step;
        self.mala_step = (self.mala_step + 1) % 108;

        Ok(HugStepReceipt {
            step,
            action,
            teleported: false,
            mse_q16: Q16_ONE - reward.fidelity_q16,
            reward_q16: reward.scalar_q16(self.policy.weights),
            phx_receipt,
        })
    }
}

/// Default PHX/OSPOP quantization frontier arm set (matches + extends `loopkit::run_quantize_ratchet`).
#[must_use]
pub fn default_quantize_arms() -> Vec<ActionTag> {
    let mut arms = Vec::new();
    for g_log2 in [4u8, 5, 6, 7] {
        // group_size = 16, 32, 64, 128
        arms.push(ActionTag::Quantize {
            group_log2: g_log2,
            scheme: SchemeTag::Ternary,
            hadamard: HadamardTag::None,
        });
        arms.push(ActionTag::Quantize {
            group_log2: g_log2,
            scheme: SchemeTag::Ternary,
            hadamard: HadamardTag::OneD,
        });
    }
    arms.push(ActionTag::Quantize {
        group_log2: 4,
        scheme: SchemeTag::Ternary,
        hadamard: HadamardTag::TwoD(4), // 16 rows
    });
    arms.push(ActionTag::Quantize {
        group_log2: 6,
        scheme: SchemeTag::Qdelta(3),
        hadamard: HadamardTag::None,
    });
    for (g_log2, planes, had) in [
        (7u8, 2u8, true),
        (7, 3, true),
        (6, 3, true),
        (5, 4, true),
    ] {
        arms.push(ActionTag::AnyRate {
            group_log2: g_log2,
            planes,
            hadamard: had,
        });
    }
    arms
}

/// Register the full CORDIS ⊕ PHX ⊕ WST ⊕ USP plugin stack and converge to Active.
pub fn install_phx_wst_usp_stack(kernel: &mut Kernel, snapshot: Snapshot) -> Result<(), KernelError> {
    kernel.register_plugin("snapshot", &[], &["snapshot"], false, move |ctx, effects| {
        effects.push(ctx.provide("snapshot", snapshot.clone())?);
        Ok(())
    });

    kernel.register_plugin("gpu.device", &[], &["gpu.device"], false, |ctx, effects| {
        effects.push(ctx.provide("gpu.device", AppleDispatch::new())?);
        Ok(())
    });

    kernel.register_plugin(
        "phx.usp.verify4",
        &["snapshot", "gpu.device"],
        &["phx.usp.verified_frame"],
        false,
        |ctx, effects| {
            let digest = ctx.with_service::<Snapshot, [u8; 32]>("snapshot", |s| digest_from_hex(s.id()))?;
            let frame = verify_four_backends_identical(digest)
                .map_err(KernelError::Plugin)?;
            effects.push(ctx.provide("phx.usp.verified_frame", frame)?);
            Ok(())
        },
    );

    kernel.converge()?;
    Ok(())
}

/// Proves all 4 USP backends (`Cpu`, `Apple`, `Amd`, `Nvidia`) produce byte-identical `PhxThoughtFrame64`.
pub fn verify_four_backends_identical(snapshot_digest: [u8; 32]) -> Result<PhxThoughtFrame64, String> {
    let packet = PhxDispatchPacket::from_action(
        ActionTag::Quantize {
            group_log2: 7,
            scheme: SchemeTag::Ternary,
            hadamard: HadamardTag::OneD,
        }
        .to_u32(),
        snapshot_digest,
        0,
        (12, 4),
    );
    let probe = [1024i32, -512, 256, -128, 62, 108, 0, -1];
    let args = [KernelArg::I32Slice(&probe), KernelArg::ScalarU32(128)];

    let r_cpu = CpuDispatch::new()
        .launch_phx(&packet, &args)
        .map_err(|e| format!("cpu: {e:?}"))?;
    let r_apple = AppleDispatch::new()
        .launch_phx(&packet, &args)
        .map_err(|e| format!("apple: {e:?}"))?;
    let r_amd = AmdDispatch::new()
        .launch_phx(&packet, &args)
        .map_err(|e| format!("amd: {e:?}"))?;
    let r_nv = NvDispatch::new()
        .launch_phx(&packet, &args)
        .map_err(|e| format!("nvidia: {e:?}"))?;

    if r_cpu.output_frame != r_apple.output_frame
        || r_cpu.output_frame != r_amd.output_frame
        || r_cpu.output_frame != r_nv.output_frame
    {
        return Err("4-backend PhxThoughtFrame64 divergence detected".into());
    }
    Ok(r_cpu.output_frame)
}

fn digest_from_hex(hex_str: &str) -> [u8; 32] {
    let mut out = [0u8; 32];
    let bytes = hex_str.as_bytes();
    for i in 0..32 {
        if 2 * i + 1 < bytes.len() {
            let hi = hex_nibble(bytes[2 * i]);
            let lo = hex_nibble(bytes[2 * i + 1]);
            out[i] = (hi << 4) | lo;
        }
    }
    out
}

fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

fn extract_q16_obs(v: &Value) -> (NodeFeaturesQ16, RewardQ16, f64) {
    let (mse, sparsity, packed_b) = if v["op"].as_str() == Some("any_rate") {
        let last = v["curve"]
            .as_array()
            .and_then(|arr| arr.last());
        let m = last.and_then(|c| c["mse"].as_f64()).unwrap_or(1.0);
        let s = last.and_then(|c| c["sparsity"].as_f64()).unwrap_or(0.0);
        let p = v["artifact_bytes"].as_f64().unwrap_or(1.0);
        (m, s, p)
    } else {
        (
            v["mse"].as_f64().unwrap_or(1.0),
            v["sparsity"].as_f64().unwrap_or(0.0),
            v["packed_bytes_packed5"].as_f64().unwrap_or(1.0),
        )
    };
    let float_b = v["float_bytes"].as_f64().unwrap_or(4.0).max(1.0);
    let comp = (1.0 - packed_b / float_b).clamp(0.0, 1.0);
    let fidelity = (1.0 / (1.0 + mse * 10.0)).clamp(0.0, 1.0);
    let replay_ok = v["ultragraph_dot_matches_scalar"].as_bool().unwrap_or(true);
    let had_ok = v["hadamard_orthogonal_ok"].as_bool().unwrap_or(true);

    let to_q16 = |x: f64| -> i32 { (x.clamp(0.0, 1.0) * 65_536.0) as i32 };
    let mut feat = NodeFeaturesQ16::default();
    feat.vals[0] = to_q16(sparsity);
    feat.vals[1] = to_q16(mse.min(1.0));
    feat.vals[2] = to_q16(comp);
    feat.vals[3] = if replay_ok { Q16_ONE } else { 0 };
    feat.vals[4] = if had_ok { Q16_ONE } else { 0 };
    feat.vals[5] = if v["hadamard"].as_bool().unwrap_or(false) { Q16_ONE } else { 0 };

    let reward = RewardQ16 {
        fidelity_q16: to_q16(fidelity),
        compression_q16: to_q16(comp),
        replay_q16: if replay_ok && had_ok { Q16_ONE } else { 0 },
        stability_q16: to_q16(1.0 - (mse * 2.0).min(1.0)),
    };
    (feat, reward, mse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cordis_core::{Context, FiberState};

    #[test]
    fn cordis_phx_wst_usp_stack_converges_and_gnts_teleports() {
        let snap = ospop_academy::demo_snapshot().unwrap();
        let mut kernel = Kernel::new(Context::root());
        install_phx_wst_usp_stack(&mut kernel, snap.clone()).unwrap();
        assert!(kernel.root_ctx().has_service("phx.usp.verified_frame"));
        assert_eq!(kernel.state(1), Some(FiberState::Active));

        let mut hug = WstHug::new(
            snap,
            "layer.weight",
            AppleDispatch::new(),
            default_quantize_arms(),
            RewardWeightsQ16::default(),
        );
        for _ in 0..24 {
            let r = hug.step().unwrap();
            assert!(r.phx_receipt.output_frame.is_printable());
        }
        assert!(hug.teleport_hits >= 8, "expected >=33% teleportation, got {}", hug.teleport_hits);
        assert!(hug.best_mse.is_finite() && hug.best_mse > 0.0);
    }
}
