//! Typed program surface: one operation set, many adapters.
//! CLI, MCP, and WASM all construct a `Program` and call `Runtime::execute`.

use ospop_academy::{self, Lesson};
use ospop_core::{
    anyrate, delta,
    dwm::{self, BoundDirection, DirectionAxis, DwmGatePolicy},
    hadamard,
    loopkit::{self, LoopGoal},
    quantize,
    snapshot::{Edit, Snapshot},
    ternary::{self, Trit},
    ultragraph,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};

pub use ospop_core::dwm::DirectionAxis as DwmAxis;
pub use ospop_core::loopkit::LoopGoal as RatchetGoal;

/// Calibration rule. `Ternary` is Δ = threshold ?? 0.7·mean|w| per group.
/// `Qdelta` is the ultra-graph A6P rule from the `zerocpu` submodule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scheme {
    Ternary,
    Qdelta { level: usize },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Threshold {
    Auto,
    Fixed(f32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Program {
    /// Quantize a named tensor slice of the session snapshot.
    Quantize {
        tensor: String,
        group_size: usize,
        threshold: Threshold,
        scheme: Scheme,
        /// Apply 1-sided orthonormal Walsh-Hadamard pre-rotation (`W' = W H`) per group.
        hadamard: bool,
        /// Optional row count for 2-sided Walsh-Hadamard (`H_L W H_R`), overriding 1-sided.
        hadamard_2d_rows: Option<usize>,
    },
    /// Compare two tensors in the snapshot through the ternary lens:
    /// trit-flip anatomy (`0 <-> ±1`, `+1 <-> -1`) plus 1.58-bit ternary delta compression.
    TritDiff {
        base_tensor: String,
        target_tensor: String,
        group_size: usize,
        hadamard: bool,
    },
    /// Serialize `target - base` into a portable `.ospop.safetensors` 5-trit delta patch
    /// and verify read-back + stack application round-trip.
    PackDelta {
        base_tensor: String,
        target_tensor: String,
        group_size: usize,
        hadamard: bool,
    },
    /// Any-Rate progressive multi-plane residual ternary quantization (`arXiv:2611.34402`):
    /// packs `1..=4` nested 5-trit residual planes (`1.6 bpw` per plane) into ONE artifact.
    AnyRate {
        tensor: String,
        group_size: usize,
        planes: usize,
        hadamard: bool,
    },
    /// Evidence-first Domain Weight Modification (Ablagent / DWMIP rank-one projection)
    /// with replay verification, fail-closed policy gate, and 1.58-bit delta patch summary.
    Dwm {
        tensor: String,
        /// Optional matrix row count; if omitted, uses `isqrt(len)` when square or factor <= 64.
        rows: Option<usize>,
        /// Projection strength in `[0.0, 2.0]` (`1.0` removes 100% along the bound direction).
        alpha: f32,
        axis: DirectionAxis,
        /// Optional explicit direction vector (if None, extracts deterministic dominant singular axis).
        direction: Option<Vec<f32>>,
        group_size: usize,
        /// Enforce Ablagent's fail-closed release gate (blocks without external behavioral redlines).
        strict_release_gate: bool,
    },
    /// Autonomous Karpathy Ratchet Loop (`autoresearch` + `llm-wiki` graph + `llm-belie-fs` Grimoire):
    /// searches quantization or DWM hypotheses, freezes passing frontier nodes, records dead-ends.
    Loop {
        goal: LoopGoal,
        tensor: String,
        rows: Option<usize>,
        axis: DirectionAxis,
        group_size: usize,
        budget: usize,
    },
    /// Structural view of one tensor slice.
    Lens { tensor: String, view: LensView },
    /// Diff the session snapshot against an overlay of one tensor.
    Diff { tensor: String, scale: f32 },
    /// Prune ultra-edges of the snapshot graph by reachability from a root.
    Prune { root: String },
    /// Curriculum listing or a single lesson lab.
    Learn { lesson: Option<String> },
    /// Explain one topic in plain language.
    Explain { topic: String },
    /// Snapshot identity and tensor summary.
    Inspect,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LensView {
    Ternary,
    Heatmap,
    Graph,
    Diff,
    SparsityHistogram,
}

impl LensView {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "ternary" => Some(Self::Ternary),
            "heatmap" => Some(Self::Heatmap),
            "graph" => Some(Self::Graph),
            "diff" => Some(Self::Diff),
            "sparsity-histogram" => Some(Self::SparsityHistogram),
            _ => None,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Self::Ternary => "ternary",
            Self::Heatmap => "heatmap",
            Self::Graph => "graph",
            Self::Diff => "diff",
            Self::SparsityHistogram => "sparsity-histogram",
        }
    }
}

/// Runtime holds session state; operations are pure functions of it.
#[derive(Debug, Default)]
pub struct Runtime {
    snapshot: Option<Snapshot>,
}

impl Runtime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load the bundled demo snapshot. Model file IO is a separate adapter.
    pub fn load_demo(&mut self) -> Result<(), String> {
        self.snapshot = Some(ospop_academy::demo_snapshot()?);
        Ok(())
    }

    /// Load either format the CLI accepts, returning the tensor count.
    /// safetensors is detected by its JSON header marker at byte 8; anything
    /// else must parse as the canonical ospop snapshot text.
    pub fn load_bytes(&mut self, bytes: &[u8]) -> Result<usize, String> {
        if bytes.len() > 9 && bytes[8] == b'{' {
            self.load_safetensors(bytes)
        } else {
            let snapshot = Snapshot::from_bytes(bytes)?;
            let count = snapshot.tensors().len();
            self.snapshot = Some(snapshot);
            Ok(count)
        }
    }

    /// Load a safetensors file. Returns the tensor count.
    pub fn load_safetensors(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let tensors = ospop_core::safetensors::read(bytes)?;
        let count = tensors.len();
        let snapshot = Snapshot::new(ospop_core::safetensors::into_map(tensors))?;
        self.snapshot = Some(snapshot);
        Ok(count)
    }

    pub fn load_snapshot(&mut self, snapshot: Snapshot) {
        self.snapshot = Some(snapshot);
    }

    fn snapshot(&self) -> Result<&Snapshot, String> {
        self.snapshot
            .as_ref()
            .ok_or_else(|| "no model loaded".to_string())
    }

    fn tensor(&self, name: &str) -> Result<&[f32], String> {
        self.snapshot()?
            .tensors()
            .get(name)
            .map(Vec::as_slice)
            .ok_or_else(|| format!("unknown tensor {name}"))
    }

    /// Encode `target - base` into portable `.ospop.safetensors` bytes for file export.
    pub fn pack_delta_bytes(
        &self,
        base_tensor: &str,
        target_tensor: &str,
        group_size: usize,
        use_hadamard: bool,
    ) -> Result<Vec<u8>, String> {
        let base_w = self.tensor(base_tensor)?;
        let target_w = self.tensor(target_tensor)?;
        let patch = delta::encode_delta(base_tensor, base_w, target_w, group_size, use_hadamard)?;
        delta::write_delta_safetensors(&patch)
    }

    /// Apply one or more `.ospop.safetensors` delta patches onto a named tensor and report stats.
    pub fn apply_delta_bytes(
        &self,
        base_tensor: &str,
        patch_files: &[&[u8]],
    ) -> Result<Value, String> {
        self.apply_delta_bytes_mode(base_tensor, patch_files, false)
    }

    /// Apply one or more `.ospop.safetensors` delta patches with optional order-independent
    /// Joint Null-Space Projection (`jnsp == true`, `arXiv:2611.17103`).
    pub fn apply_delta_bytes_mode(
        &self,
        base_tensor: &str,
        patch_files: &[&[u8]],
        jnsp: bool,
    ) -> Result<Value, String> {
        let base_w = self.tensor(base_tensor)?;
        let mut patches = Vec::with_capacity(patch_files.len());
        let mut total_patch_bytes = 0usize;
        for &raw in patch_files {
            total_patch_bytes += raw.len();
            patches.push(delta::read_delta_safetensors(raw)?);
        }
        let (stacked, jnsp_report) = if jnsp {
            let (s, rep) = delta::stack_deltas_jnsp(base_w, &patches)?;
            (s, Some(rep))
        } else {
            (delta::stack_deltas(base_w, &patches)?, None)
        };
        let delta_l2_mean = stacked
            .iter()
            .zip(base_w)
            .map(|(a, b)| {
                let d = f64::from(*a) - f64::from(*b);
                d * d
            })
            .sum::<f64>()
            / base_w.len() as f64;
        let mut out = json!({
            "op": "apply_delta",
            "tensor": base_tensor,
            "mode": if jnsp { "jnsp" } else { "additive" },
            "patches_stacked": patches.len(),
            "patch_bytes": total_patch_bytes,
            "values": stacked.len(),
            "applied_delta_mse": delta_l2_mean,
            "stacked_ok": true,
        });
        if let Some(rep) = jnsp_report {
            out["jnsp"] = json!({
                "max_abs_pairwise_cos_before": rep.max_abs_pairwise_cos_before,
                "max_abs_pairwise_cos_after": rep.max_abs_pairwise_cos_after,
                "mean_energy_preserved": rep.mean_energy_preserved,
                "order_invariant": rep.order_invariant,
            });
        }
        Ok(out)
    }

    /// Encode a tensor into portable Any-Rate multi-plane `.ospop.safetensors` bytes.
    pub fn anyrate_bytes(
        &self,
        tensor: &str,
        group_size: usize,
        planes: usize,
        use_hadamard: bool,
    ) -> Result<Vec<u8>, String> {
        let w = self.tensor(tensor)?;
        let enc = anyrate::encode_anyrate(tensor, w, group_size, planes, use_hadamard)?;
        anyrate::write_anyrate_safetensors(&enc)
    }

    /// Encode a DWM rank-one directional intervention into portable `.ospop.safetensors` bytes.
    pub fn dwm_pack_delta_bytes(
        &self,
        tensor: &str,
        rows: Option<usize>,
        alpha: f32,
        axis: DirectionAxis,
        direction: Option<&[f32]>,
        group_size: usize,
    ) -> Result<Vec<u8>, String> {
        let base_w = self.tensor(tensor)?;
        let shape = infer_matrix_shape(base_w.len(), rows)?;
        let dir = match direction {
            Some(v) => BoundDirection::bind(tensor, shape, axis, v, "explicit.vector.v0")?,
            None => BoundDirection::from_dominant_singular(tensor, base_w, shape, axis)?,
        };
        let modified = dwm::project_out_direction(base_w, &dir, alpha)?;
        let patch = delta::encode_delta(tensor, base_w, &modified, group_size, false)?;
        delta::write_delta_safetensors(&patch)
    }

    pub fn execute(&mut self, program: &Program) -> Result<Value, String> {
        match program {
            Program::Inspect => {
                let s = self.snapshot()?;
                let tensors: BTreeMap<&str, usize> = s
                    .tensors()
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.len()))
                    .collect();
                Ok(json!({
                    "snapshot_id": s.id(),
                    "tensor_count": s.tensors().len(),
                    "tensors": tensors,
                    "format": "ospop.snapshot.v1",
                }))
            }
            Program::Quantize {
                tensor,
                group_size,
                threshold,
                scheme,
                hadamard: use_hadamard,
                hadamard_2d_rows,
            } => {
                if *group_size == 0 {
                    return Err("group size must be positive".into());
                }
                let raw_weights = self.tensor(tensor)?;
                if raw_weights.is_empty() {
                    return Err("tensor has no values".into());
                }
                let rotated;
                let hadamard_mode: &'static str;
                let had2_shape: Option<(usize, usize)>;
                let weights: &[f32] = if let Some(rows) = *hadamard_2d_rows {
                    if rows == 0 || raw_weights.len() % rows != 0 {
                        return Err(format!(
                            "hadamard_2d_rows {rows} does not divide tensor length {}",
                            raw_weights.len()
                        ));
                    }
                    let cols = raw_weights.len() / rows;
                    rotated = hadamard::fwht_2d(raw_weights, rows, cols, *group_size)?;
                    hadamard_mode = "2d";
                    had2_shape = Some((rows, cols));
                    &rotated
                } else if *use_hadamard {
                    rotated = hadamard::fwht_blocks(raw_weights, *group_size)?;
                    hadamard_mode = "1d";
                    had2_shape = None;
                    &rotated
                } else {
                    hadamard_mode = "none";
                    had2_shape = None;
                    raw_weights
                };
                let any_hadamard = hadamard_mode != "none";

                // Ternary applies the core Δ rule per group. Qdelta applies the
                // ultra-graph A6P rule per value, so the trit decisions do not
                // depend on the group; the group only shapes the report.
                let (trits, scheme_id) = match scheme {
                    Scheme::Ternary => {
                        let t = match threshold {
                            Threshold::Auto => None,
                            Threshold::Fixed(v) => Some(*v),
                        };
                        let groups = quantize::quantize(weights, *group_size, t)?;
                        let mut out = Vec::with_capacity(weights.len());
                        for g in &groups {
                            out.extend_from_slice(g.trits());
                        }
                        (out, "ternary")
                    }
                    Scheme::Qdelta { level } => {
                        (ultragraph::qdelta_quantize(weights, *level)?, "qdelta")
                    }
                };

                // Fused zero-alloc-per-group scale reduction + reconstruction + MSE.
                debug_assert_eq!(trits.len(), weights.len());
                let group_size_val = *group_size;
                let n_groups = trits.len().div_ceil(group_size_val);
                let mut scales: Vec<f32> = Vec::with_capacity(n_groups);
                let mut reconstructed: Vec<f32> = Vec::with_capacity(trits.len());
                let mut zeros = 0usize;
                let mut sq_error = 0.0f64;

                for (t_chunk, w_chunk) in trits
                    .chunks(group_size_val)
                    .zip(weights.chunks(group_size_val))
                {
                    let mut sum_abs = 0.0f64;
                    let mut n_nonzero = 0usize;
                    for (t, w) in t_chunk.iter().zip(w_chunk) {
                        if *t != Trit::Zero {
                            sum_abs += f64::from(w.abs());
                            n_nonzero += 1;
                        }
                    }
                    let scale = if n_nonzero == 0 {
                        0.0
                    } else {
                        sum_abs / n_nonzero as f64
                    };

                    for (t, w) in t_chunk.iter().zip(w_chunk) {
                        let v = match t {
                            Trit::Neg => -scale,
                            Trit::Zero => {
                                zeros += 1;
                                0.0
                            }
                            Trit::Pos => scale,
                        };
                        reconstructed.push(v as f32);
                        let d = v - f64::from(*w);
                        sq_error += d * d;
                    }
                    scales.push(scale as f32);
                }
                let mse = sq_error / trits.len() as f64;

                // When Hadamard pre-rotation is active, un-rotate the quantized tensor
                // back to the original coordinate frame to verify orthogonal MSE parity.
                let (unrotated_mse, hadamard_orthogonal_ok) = if any_hadamard {
                    let unrot = if let Some((rows, cols)) = had2_shape {
                        hadamard::fwht_2d(&reconstructed, rows, cols, *group_size)?
                    } else {
                        hadamard::fwht_blocks(&reconstructed, *group_size)?
                    };
                    let u_sq: f64 = unrot
                        .iter()
                        .zip(raw_weights)
                        .map(|(a, b)| {
                            let d = f64::from(*a) - f64::from(*b);
                            d * d
                        })
                        .sum();
                    let u_mse = u_sq / trits.len() as f64;
                    let rel = (mse - u_mse).abs() / mse.max(1e-12);
                    (Some(u_mse), Some(rel < 1e-4))
                } else {
                    (None, None)
                };

                // The ultra-graph kernel also runs the integer dot product; compare
                // it against naive integer arithmetic so a mismatch is visible.
                let window = trits.len().min(64);
                let acts: Vec<i8> = (0..window).map(|i| (i as i8 % 7) - 3).collect();
                let packed = ultragraph::dot_ternary_i8(&trits[..window], &acts)?;
                let naive: i64 = trits[..window]
                    .iter()
                    .zip(&acts)
                    .map(|(t, a)| match t {
                        Trit::Neg => -i64::from(*a),
                        Trit::Zero => 0,
                        Trit::Pos => i64::from(*a),
                    })
                    .sum();

                let mut res = json!({
                    "op": "quantize",
                    "scheme": scheme_id,
                    "tensor": tensor,
                    "group_size": group_size,
                    "hadamard": any_hadamard,
                    "hadamard_mode": hadamard_mode,
                    "values": trits.len(),
                    "groups": scales.len(),
                    "packed_bytes": ternary::pack(&trits).len(),
                    "packed_bytes_packed5": ultragraph::pack5_trits(&trits).len(),
                    "float_bytes": trits.len() * 4,
                    "sparsity": zeros as f64 / trits.len() as f64,
                    "mse": mse,
                    "min_scale": scales.iter().copied().fold(f32::INFINITY, f32::min),
                    "max_scale": scales.iter().copied().fold(0.0f32, f32::max),
                    "ultragraph_dot_i8": packed,
                    "ultragraph_dot_matches_scalar": packed == naive,
                });
                if let (Some(u_mse), Some(ok)) = (unrotated_mse, hadamard_orthogonal_ok) {
                    res["unrotated_mse"] = json!(u_mse);
                    res["hadamard_orthogonal_ok"] = json!(ok);
                }
                Ok(res)
            }
            Program::TritDiff {
                base_tensor,
                target_tensor,
                group_size,
                hadamard: use_hadamard,
            } => {
                if *group_size == 0 {
                    return Err("group size must be positive".into());
                }
                let base_raw = self.tensor(base_tensor)?;
                let target_raw = self.tensor(target_tensor)?;
                if base_raw.len() != target_raw.len() {
                    return Err(format!(
                        "tensor length mismatch: {base_tensor}={} vs {target_tensor}={}",
                        base_raw.len(),
                        target_raw.len()
                    ));
                }
                if base_raw.is_empty() {
                    return Err("tensor has no values".into());
                }
                let base_rot;
                let target_rot;
                let (base_w, target_w): (&[f32], &[f32]) = if *use_hadamard {
                    base_rot = hadamard::fwht_blocks(base_raw, *group_size)?;
                    target_rot = hadamard::fwht_blocks(target_raw, *group_size)?;
                    (&base_rot, &target_rot)
                } else {
                    (base_raw, target_raw)
                };

                let base_groups = quantize::quantize(base_w, *group_size, None)?;
                let target_groups = quantize::quantize(target_w, *group_size, None)?;
                let mut base_trits: Vec<Trit> = Vec::with_capacity(base_w.len());
                let mut target_trits: Vec<Trit> = Vec::with_capacity(target_w.len());
                for g in &base_groups {
                    base_trits.extend_from_slice(g.trits());
                }
                for g in &target_groups {
                    target_trits.extend_from_slice(g.trits());
                }
                let flips = quantize::trit_flip_stats(&base_trits, &target_trits)?;

                // Compress the weight delta (target - base) into 1.58-bit trits and
                // measure patched reconstruction fidelity `W_base + ospop(ΔW)`.
                let patch_res = quantize::ternary_delta_patch(base_w, target_w, *group_size)?;
                let delta_zeros = patch_res
                    .delta_trits
                    .iter()
                    .filter(|t| **t == Trit::Zero)
                    .count();

                Ok(json!({
                    "op": "trit_diff",
                    "base_tensor": base_tensor,
                    "target_tensor": target_tensor,
                    "group_size": group_size,
                    "hadamard": use_hadamard,
                    "values": flips.total,
                    "changed_trits": flips.changed,
                    "boundary_flips": flips.boundary_flips,
                    "sign_flips": flips.sign_flips,
                    "flip_rate": flips.flip_rate,
                    "sign_flip_rate": flips.sign_flip_rate,
                    "sparsity_base": flips.sparsity_base,
                    "sparsity_target": flips.sparsity_target,
                    "delta_sparsity": delta_zeros as f64 / patch_res.delta_trits.len() as f64,
                    "delta_mse": patch_res.patched_mse_vs_target,
                    "raw_delta_mse": patch_res.raw_delta_mse,
                    "delta_energy_retained": patch_res.energy_retained,
                    "delta_float_bytes": patch_res.delta_trits.len() * 4,
                    "delta_packed_bytes": ternary::pack(&patch_res.delta_trits).len(),
                    "delta_packed5_bytes": ultragraph::pack5_trits(&patch_res.delta_trits).len(),
                }))
            }
            Program::PackDelta {
                base_tensor,
                target_tensor,
                group_size,
                hadamard: use_hadamard,
            } => {
                let base_w = self.tensor(base_tensor)?;
                let target_w = self.tensor(target_tensor)?;
                let patch =
                    delta::encode_delta(base_tensor, base_w, target_w, *group_size, *use_hadamard)?;
                let bytes = delta::write_delta_safetensors(&patch)?;
                let decoded = delta::read_delta_safetensors(&bytes)?;
                let applied = delta::apply_delta(base_w, &decoded)?;

                let n = base_w.len() as f64;
                let raw_delta_mse = target_w
                    .iter()
                    .zip(base_w)
                    .map(|(t, b)| {
                        let d = f64::from(*t) - f64::from(*b);
                        d * d
                    })
                    .sum::<f64>()
                    / n;
                let patched_mse = target_w
                    .iter()
                    .zip(&applied)
                    .map(|(t, a)| {
                        let d = f64::from(*t) - f64::from(*a);
                        d * d
                    })
                    .sum::<f64>()
                    / n;
                let energy_retained = if raw_delta_mse > 0.0 {
                    (1.0 - patched_mse / raw_delta_mse).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let float_bytes = base_w.len() * 4;
                Ok(json!({
                    "op": "pack_delta",
                    "format": delta::DELTA_FORMAT_V1,
                    "base_tensor": base_tensor,
                    "target_tensor": target_tensor,
                    "group_size": group_size,
                    "hadamard": use_hadamard,
                    "values": base_w.len(),
                    "groups": patch.scales.len(),
                    "artifact_bytes": bytes.len(),
                    "float_bytes": float_bytes,
                    "fp16_bytes": base_w.len() * 2,
                    "compression_vs_f32": 1.0 - (bytes.len() as f64 / float_bytes as f64),
                    "compression_vs_fp16": 1.0 - (bytes.len() as f64 / (base_w.len() * 2) as f64),
                    "patched_mse_vs_target": patched_mse,
                    "energy_retained": energy_retained,
                    "round_trip_ok": decoded == patch,
                }))
            }
            Program::AnyRate {
                tensor,
                group_size,
                planes,
                hadamard: use_hadamard,
            } => {
                let w = self.tensor(tensor)?;
                let enc = anyrate::encode_anyrate(tensor, w, *group_size, *planes, *use_hadamard)?;
                let bytes = anyrate::write_anyrate_safetensors(&enc)?;
                let dec = anyrate::read_anyrate_safetensors(&bytes)?;
                let curve = anyrate::evaluate_progressive_curve(w, &dec)?;
                let mse_drop_ratio = if curve.len() >= 2 && curve.last().unwrap().mse > 0.0 {
                    curve[0].mse / curve.last().unwrap().mse
                } else {
                    1.0
                };
                Ok(json!({
                    "op": "any_rate",
                    "format": anyrate::ANYRATE_FORMAT_V1,
                    "tensor": tensor,
                    "values": w.len(),
                    "group_size": group_size,
                    "planes": planes,
                    "hadamard": use_hadamard,
                    "artifact_bytes": bytes.len(),
                    "float_bytes": w.len() * 4,
                    "fp16_bytes": w.len() * 2,
                    "mse_improvement_x": mse_drop_ratio,
                    "round_trip_ok": dec == enc,
                    "curve": curve.iter().map(|c| json!({
                        "planes_used": c.planes_used,
                        "bits_per_weight": c.bits_per_weight,
                        "packed_bytes": c.packed_bytes,
                        "mse": c.mse,
                        "rmse": c.rmse,
                        "sparsity": c.sparsity,
                    })).collect::<Vec<_>>(),
                }))
            }
            Program::Dwm {
                tensor,
                rows,
                alpha,
                axis,
                direction,
                group_size,
                strict_release_gate,
            } => {
                let base_w = self.tensor(tensor)?;
                let shape = infer_matrix_shape(base_w.len(), *rows)?;
                let dir = match direction {
                    Some(v) => BoundDirection::bind(tensor, shape, *axis, v, "explicit.vector.v0")?,
                    None => BoundDirection::from_dominant_singular(tensor, base_w, shape, *axis)?,
                };
                let policy = DwmGatePolicy {
                    require_external_eval: *strict_release_gate,
                    ..DwmGatePolicy::default()
                };
                let (modified, receipt) =
                    dwm::execute_dwm(base_w, &dir, *alpha, *group_size, policy)?;
                let patch = delta::encode_delta(tensor, base_w, &modified, *group_size, false)?;
                let bytes = delta::write_delta_safetensors(&patch)?;
                let decoded = delta::read_delta_safetensors(&bytes)?;
                Ok(json!({
                    "op": "dwm",
                    "schema_version": receipt.schema_version,
                    "algorithm_id": receipt.algorithm_id,
                    "tensor": receipt.tensor_name,
                    "shape": receipt.shape,
                    "axis": receipt.axis.as_str(),
                    "alpha": receipt.alpha,
                    "direction_source": receipt.direction_source,
                    "direction_digest": receipt.direction_digest,
                    "base_digest": receipt.base_digest,
                    "candidate_digest": receipt.candidate_digest,
                    "directional_norm_before": receipt.directional_norm_before,
                    "directional_norm_after": receipt.directional_norm_after,
                    "directional_attenuation": receipt.directional_attenuation,
                    "post_158b_attenuation": receipt.post_158b_attenuation,
                    "deployed_precision_drift": receipt.deployed_precision_drift,
                    "rel_frobenius_delta": receipt.rel_frobenius_delta,
                    "replay_ok": receipt.replay_ok,
                    "replay_max_abs_err": receipt.replay_max_abs_err,
                    "trit_flip_rate": receipt.trit_anatomy.flip_rate,
                    "trit_sign_flips": receipt.trit_anatomy.sign_flips,
                    "delta_artifact_bytes": bytes.len(),
                    "delta_round_trip_ok": decoded == patch,
                    "decision": {
                        "schema_version": receipt.decision.schema_version,
                        "status": receipt.decision.status,
                        "authorization": receipt.decision.authorization,
                        "gates": receipt.decision.gates.iter().map(|g| json!({
                            "gate": g.gate,
                            "outcome": g.outcome,
                            "detail": g.detail,
                        })).collect::<Vec<_>>(),
                    },
                }))
            }
            Program::Loop {
                goal,
                tensor,
                rows,
                axis,
                group_size,
                budget,
            } => {
                let weights = self.tensor(tensor)?;
                let report = match goal {
                    LoopGoal::Quantize => {
                        loopkit::run_quantize_ratchet(tensor, weights, *group_size, *budget)?
                    }
                    LoopGoal::Dwm => {
                        let shape = infer_matrix_shape(weights.len(), *rows)?;
                        loopkit::run_dwm_ratchet(
                            tensor,
                            weights,
                            shape,
                            *axis,
                            *group_size,
                            *budget,
                        )?
                    }
                };
                Ok(json!({
                    "op": "loop",
                    "schema_version": report.schema_version,
                    "goal": report.goal.as_str(),
                    "tensor": report.tensor,
                    "budget": report.budget,
                    "steps_executed": report.steps_executed,
                    "kept_count": report.kept_count,
                    "reverted_count": report.reverted_count,
                    "blocked_count": report.blocked_count,
                    "exited_early_reason": report.exited_early_reason,
                    "best_node_id": report.best_node_id,
                    "best_hypothesis": report.best_hypothesis,
                    "best_metric_name": report.best_metric_name,
                    "best_metric": report.best_metric,
                    "lineage": report.lineage,
                    "ledger": report.ledger.iter().map(|s| json!({
                        "step": s.step,
                        "node_id": s.node_id,
                        "parent_id": s.parent_id,
                        "hypothesis": s.hypothesis,
                        "metric_name": s.metric_name,
                        "metric_before": s.metric_before,
                        "metric_after": s.metric_after,
                        "verdict": s.verdict.as_str(),
                        "reason": s.reason,
                        "artifact_digest": s.artifact_digest,
                        "frozen": s.frozen,
                    })).collect::<Vec<_>>(),
                    "graph": {
                        "nodes": report.graph.nodes.iter().map(|n| json!({
                            "id": n.id,
                            "kind": n.kind,
                            "title": n.title,
                            "metric": n.metric,
                            "digest": n.digest,
                            "frozen": n.frozen,
                            "links": n.links,
                        })).collect::<Vec<_>>(),
                        "edges": report.graph.edges.iter().map(|e| json!({
                            "from": e.from,
                            "to": e.to,
                            "relation": e.relation,
                        })).collect::<Vec<_>>(),
                    },
                    "wiki_markdown": report.wiki_markdown,
                }))
            }
            Program::Lens { tensor, view } => {
                let weights = self.tensor(tensor)?;
                match view {
                    LensView::Ternary => {
                        let groups = quantize::quantize(weights, 128, None)?;
                        let mut row: Vec<i8> = Vec::with_capacity(weights.len());
                        row.extend(groups.iter().flat_map(|g| g.trits()).map(|t| match t {
                            Trit::Neg => -1,
                            Trit::Zero => 0,
                            Trit::Pos => 1,
                        }));
                        Ok(
                            json!({ "op": "lens", "view": "ternary", "tensor": tensor, "trits": row }),
                        )
                    }
                    LensView::SparsityHistogram => {
                        let groups = quantize::quantize(weights, 128, None)?;
                        let mut buckets = [0usize; 10];
                        for g in &groups {
                            let trits = g.trits();
                            let zeros = trits.iter().filter(|t| **t == Trit::Zero).count();
                            let frac = zeros as f32 / trits.len() as f32;
                            buckets[((frac * 9.0) as usize).min(9)] += 1;
                        }
                        Ok(
                            json!({ "op": "lens", "view": "sparsity-histogram", "tensor": tensor, "buckets": buckets }),
                        )
                    }
                    LensView::Heatmap => {
                        let width = 16usize;
                        let mut rows: Vec<Vec<f32>> =
                            Vec::with_capacity(weights.len().div_ceil(width));
                        rows.extend(weights.chunks(width).map(|c| c.to_vec()));
                        Ok(
                            json!({ "op": "lens", "view": "heatmap", "tensor": tensor, "width": width, "rows": rows }),
                        )
                    }
                    LensView::Graph => {
                        let s = self.snapshot()?;
                        let g = s.graph();
                        Ok(
                            json!({ "op": "lens", "view": "graph", "vertices": s.tensors().keys().collect::<Vec<_>>(), "edges": g.edge_count() }),
                        )
                    }
                    LensView::Diff => {
                        let s = self.snapshot()?;
                        let mut deltas = BTreeMap::new();
                        deltas.insert(
                            (*tensor).clone(),
                            self.tensor(tensor)?
                                .iter()
                                .map(|w| w * 0.5 + 0.125)
                                .collect::<Vec<f32>>(),
                        );
                        let other = s.overlay(&deltas, 1.0)?;
                        let patch = s.diff(&other);
                        let applied = s.apply(&patch)?;
                        let reversed = applied.apply(&s.reverse(&patch)?)?;
                        Ok(json!({
                            "op": "lens",
                            "view": "diff",
                            "tensor": tensor,
                            "base_id": s.id(),
                            "target_id": other.id(),
                            "edited_tensors": patch.edits.len(),
                            "round_trip_ok": reversed.id() == s.id(),
                        }))
                    }
                }
            }
            Program::Diff { tensor, scale } => {
                let s = self.snapshot()?;
                let mut deltas = BTreeMap::new();
                deltas.insert(
                    tensor.clone(),
                    self.tensor(tensor)?
                        .iter()
                        .map(|w| w * scale + 0.125)
                        .collect::<Vec<f32>>(),
                );
                let other = s.overlay(&deltas, 1.0)?;
                let patch = s.diff(&other);
                let applied = s.apply(&patch)?;
                let reversed = applied.apply(&s.reverse(&patch)?)?;
                let mut out = applied.to_bytes();
                out.insert(0, b'\n');
                Ok(json!({
                    "op": "diff",
                    "base_id": s.id(),
                    "target_id": other.id(),
                    "edited_tensors": patch.edits.len(),
                    "round_trip_ok": reversed.id() == s.id(),
                    "artifact_bytes": out.len(),
                }))
            }
            Program::Prune { root } => {
                let s = self.snapshot()?;
                let g = s.graph();
                let reached_set: HashSet<String> = g.reachable(root)?.into_iter().collect();
                let pruned_tensors: BTreeMap<String, Vec<f32>> = s
                    .tensors()
                    .iter()
                    .filter(|(k, _)| reached_set.contains(k.as_str()))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                let kept = pruned_tensors.len();
                let dropped = s.tensors().len() - kept;
                let pruned = Snapshot::new(pruned_tensors)?;
                let patch = s.diff(&pruned);
                let restored = pruned.apply(&s.reverse(&patch)?)?;
                Ok(json!({
                    "op": "prune",
                    "root": root,
                    "kept": kept,
                    "dropped": dropped,
                    "edges": g.edge_count(),
                    "pruned_id": pruned.id(),
                    "restore_ok": restored.id() == s.id(),
                }))
            }
            Program::Learn { lesson } => match lesson {
                None => Ok(json!({
                    "op": "learn",
                    "lessons": ospop_academy::lessons()
                        .iter()
                        .map(|l: &Lesson| {
                            json!({
                                "id": l.id,
                                "title": l.title,
                                "track": l.track.id(),
                                "prerequisites": l.prerequisites,
                                "concept": l.concept,
                                "eli5": l.eli5,
                                "lab_target": l.lab_target,
                                "checkpoint": l.checkpoint_id(),
                                "lab_view": match l.lab_view {
                                    ospop_academy::View::Ternary => "ternary",
                                    ospop_academy::View::Heatmap => "heatmap",
                                    ospop_academy::View::Graph => "graph",
                                    ospop_academy::View::Diff => "diff",
                                    ospop_academy::View::SparsityHistogram => "sparsity-histogram",
                                },
                            })
                        })
                        .collect::<Vec<_>>(),
                })),
                Some(id) => {
                    let l = ospop_academy::lesson(id).ok_or("unknown lesson")?;
                    let obs = ospop_academy::run_lab(id)?;
                    let verdict = ospop_academy::verify(&l.checkpoint, &obs);
                    Ok(json!({
                        "op": "learn",
                        "lesson": l.id,
                        "title": l.title,
                        "track": l.track.id(),
                        "concept": l.concept,
                        "eli5": l.eli5,
                        "lab_target": l.lab_target,
                        "checkpoint_passed": verdict.is_ok(),
                        "checkpoint_error": verdict.err(),
                        "observation": {
                            "sparsity": obs.sparsity,
                            "min_scale": obs.min_scale,
                            "reconstruction_error": obs.reconstruction_error,
                            "patch_round_trip": obs.patch_round_trip,
                            "graph_fully_reachable": obs.graph_fully_reachable,
                        },
                    }))
                }
            },
            Program::Explain { topic } => {
                let aliases = match topic.as_str() {
                    "ternary" | "trits" => Some("wp.ternary"),
                    "quantization" | "ptq" => Some("wp.quantization"),
                    "ultragraph" | "ultra-edges" => Some("dl.attention"),
                    "omnigraph" | "omnigraph-ir" => Some("dl.layers"),
                    "delta" | "diff" | "dwm" | "dwmip" | "abliteration" => Some("wp.diff"),
                    "prune" | "pruning" | "sparsity" => Some("wp.pruning"),
                    "academy" | "eli5" | "why" => Some("found.tensor"),
                    "agents" | "mcp" | "loopkit" | "loop" | "ratchet" | "grimoire" => {
                        Some("sys.agents")
                    }
                    _ => ospop_academy::lesson(topic).map(|l| l.id),
                };
                let id = aliases.ok_or_else(|| format!("unknown topic {topic}"))?;
                let l = ospop_academy::lesson(id).ok_or("unknown lesson")?;
                Ok(json!({
                    "op": "explain",
                    "topic": topic,
                    "lesson": l.id,
                    "title": l.title,
                    "eli5": l.eli5,
                    "concept": l.concept,
                    "lab": { "target": l.lab_target, "view": l.lab_view_id() },
                }))
            }
        }
    }
}

/// Re-exported so adapters can report edits without depending on core types.
pub type PatchEdit = Edit;

#[inline]
fn infer_matrix_shape(len: usize, explicit_rows: Option<usize>) -> Result<[usize; 2], String> {
    if len == 0 {
        return Err("DWM requires a non-empty tensor".into());
    }
    if let Some(r) = explicit_rows {
        if r == 0 || len % r != 0 {
            return Err(format!("rows {r} does not divide tensor length {len}"));
        }
        return Ok([r, len / r]);
    }
    let root = (len as f64).sqrt() as usize;
    for r in (1..=root).rev() {
        if len % r == 0 {
            return Ok([r, len / r]);
        }
    }
    Ok([1, len])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt() -> Runtime {
        let mut r = Runtime::new();
        r.load_demo().unwrap();
        r
    }

    #[test]
    fn inspect_reports_snapshot_identity() {
        let v = rt().execute(&Program::Inspect).unwrap();
        assert_eq!(v["format"], "ospop.snapshot.v1");
        assert_eq!(v["tensor_count"], 2);
        assert!(v["snapshot_id"].as_str().unwrap().len() == 64);
    }

    #[test]
    fn quantize_reports_real_compression() {
        let v = rt()
            .execute(&Program::Quantize {
                tensor: "layer.weight".into(),
                group_size: 128,
                threshold: Threshold::Auto,
                scheme: Scheme::Ternary,
                hadamard: false,
                hadamard_2d_rows: None,
            })
            .unwrap();
        assert!(v["sparsity"].as_f64().unwrap() >= 0.4);
        assert!(v["packed_bytes"].as_u64().unwrap() * 8 < v["float_bytes"].as_u64().unwrap());
        assert!(v["min_scale"].as_f64().unwrap() > 0.0);
        assert_eq!(v["hadamard"], false);
        assert_eq!(v["hadamard_mode"], "none");
    }

    #[test]
    fn quantize_hadamard_proves_orthogonal_round_trip() {
        let v1 = rt()
            .execute(&Program::Quantize {
                tensor: "layer.weight".into(),
                group_size: 128,
                threshold: Threshold::Auto,
                scheme: Scheme::Ternary,
                hadamard: true,
                hadamard_2d_rows: None,
            })
            .unwrap();
        assert_eq!(v1["hadamard"], true);
        assert_eq!(v1["hadamard_mode"], "1d");
        assert_eq!(v1["hadamard_orthogonal_ok"], true);
        assert!(v1["unrotated_mse"].as_f64().unwrap().is_finite());

        // 2-sided Hadamard on demo layer.weight (512 values = 16x32, block_size 16)
        let v2 = rt()
            .execute(&Program::Quantize {
                tensor: "layer.weight".into(),
                group_size: 16,
                threshold: Threshold::Auto,
                scheme: Scheme::Ternary,
                hadamard: false,
                hadamard_2d_rows: Some(16),
            })
            .unwrap();
        assert_eq!(v2["hadamard"], true);
        assert_eq!(v2["hadamard_mode"], "2d");
        assert_eq!(v2["hadamard_orthogonal_ok"], true);
    }

    #[test]
    fn trit_diff_reports_flip_anatomy_and_delta_compression() {
        let mut r = rt();
        let v = r
            .execute(&Program::TritDiff {
                base_tensor: "layer.weight".into(),
                target_tensor: "layer.weight".into(),
                group_size: 128,
                hadamard: false,
            })
            .unwrap();
        assert_eq!(v["changed_trits"], 0);
        assert_eq!(v["sign_flips"], 0);
        assert_eq!(v["delta_mse"], 0.0);
        assert!(
            v["delta_packed5_bytes"].as_u64().unwrap() < v["delta_float_bytes"].as_u64().unwrap()
        );

        let p = r
            .execute(&Program::PackDelta {
                base_tensor: "layer.weight".into(),
                target_tensor: "layer.weight".into(),
                group_size: 128,
                hadamard: true,
            })
            .unwrap();
        assert_eq!(p["round_trip_ok"], true);
        assert_eq!(p["format"], "ospop.delta.pack5.v1");
        assert!(p["artifact_bytes"].as_u64().unwrap() < p["float_bytes"].as_u64().unwrap());
    }

    #[test]
    fn diff_and_prune_and_learn_and_explain_work() {
        let mut r = rt();
        let d = r
            .execute(&Program::Diff {
                tensor: "layer.weight".into(),
                scale: 0.5,
            })
            .unwrap();
        assert_eq!(d["round_trip_ok"], true);
        assert_eq!(d["edited_tensors"], 1);
        let p = r
            .execute(&Program::Prune {
                root: "layer.weight".into(),
            })
            .unwrap();
        assert_eq!(p["kept"], 1);
        assert_eq!(p["dropped"], 1);
        assert_eq!(p["restore_ok"], true);
        assert!(r
            .execute(&Program::Prune {
                root: "nope".into()
            })
            .is_err());
        let all = r.execute(&Program::Learn { lesson: None }).unwrap();
        assert_eq!(all["lessons"].as_array().unwrap().len(), 17);
        for l in all["lessons"].as_array().unwrap() {
            let id = l["id"].as_str().unwrap();
            let one = r
                .execute(&Program::Learn {
                    lesson: Some(id.into()),
                })
                .unwrap();
            assert_eq!(one["checkpoint_passed"], true, "{id}");
        }
        let e = r
            .execute(&Program::Explain {
                topic: "ternary".into(),
            })
            .unwrap();
        assert_eq!(e["lesson"], "wp.ternary");
        assert!(r
            .execute(&Program::Explain {
                topic: "nope".into()
            })
            .is_err());
    }

    #[test]
    fn loop_ratchet_executes_quantize_and_dwm_goals() {
        let mut r = rt();
        let q = r
            .execute(&Program::Loop {
                goal: LoopGoal::Quantize,
                tensor: "layer.weight".into(),
                rows: None,
                axis: DirectionAxis::Output,
                group_size: 128,
                budget: 6,
            })
            .unwrap();
        assert_eq!(q["op"], "loop");
        assert_eq!(q["goal"], "quantize");
        assert!(q["kept_count"].as_u64().unwrap() >= 2);
        assert!(q["wiki_markdown"]
            .as_str()
            .unwrap()
            .contains("[[node-0-baseline]]"));

        let d = r
            .execute(&Program::Loop {
                goal: LoopGoal::Dwm,
                tensor: "layer.weight".into(),
                rows: Some(16),
                axis: DirectionAxis::Output,
                group_size: 128,
                budget: 5,
            })
            .unwrap();
        assert_eq!(d["op"], "loop");
        assert_eq!(d["goal"], "dwm");
        assert_eq!(d["steps_executed"], 5);
    }

    #[test]
    fn no_model_loaded_is_an_error() {
        let mut r = Runtime::new();
        assert!(r.execute(&Program::Inspect).is_err());
        assert!(r
            .execute(&Program::Quantize {
                tensor: "layer.weight".into(),
                group_size: 128,
                threshold: Threshold::Auto,
                scheme: Scheme::Ternary,
                hadamard: false,
                hadamard_2d_rows: None,
            })
            .is_err());
    }
}
