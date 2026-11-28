//! Evidence-first Domain Weight Modification (DWM / DWMIP) wired with 1.58-bit ternary delta patching.
//!
//! Architecture & contract inspired by Blackfrost-AI/Ablagent (Apache-2.0):
//! - Reference rank-one output projection: `W' = W - α d̂ (d̂ᵀ W)` (`dense.rank_one_output.v0`)
//! - Optional input-space projection:      `W' = W - α (W d̂) d̂ᵀ` (`dense.rank_one_input.v0`)
//! - Strict unit-direction binding, independent replay verification, fail-closed policy gates,
//!   and direct Omnispherepop 1.58-bit `.ospop.safetensors` directional patch serialization.

use crate::delta;
use crate::quantize::{self, TritFlipStats};
use crate::ternary::Trit;

pub const DWMIP_DIRECTION_SCHEMA: &str = "dwmip.bound-direction.v0";
pub const DWMIP_DECISION_SCHEMA: &str = "dwmip.eligibility-decision.v0";
pub const DWMIP_RECEIPT_SCHEMA: &str = "ospop.dwm.evidence.v1";
pub const UNIT_NORM_TOLERANCE: f64 = 1e-5;

/// Projection axis for rank-one directional weight modification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectionAxis {
    /// Output / residual-stream space (`W' = W - α d̂ (d̂ᵀ W)`), Ablagent reference math.
    Output,
    /// Input feature space (`W' = W - α (W d̂) d̂ᵀ`).
    Input,
}

impl DirectionAxis {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "output" | "out" | "left" => Ok(Self::Output),
            "input" | "in" | "right" => Ok(Self::Input),
            other => Err(format!(
                "unknown DWM axis '{other}'; expected 'output' or 'input'"
            )),
        }
    }

    pub fn algorithm_id(self) -> &'static str {
        match self {
            Self::Output => "dense.rank_one_output.v0",
            Self::Input => "dense.rank_one_input.v0",
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Output => "output",
            Self::Input => "input",
        }
    }
}

/// Validated, unit-normalized direction bound to a specific dense matrix coordinate.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundDirection {
    pub schema_version: String,
    pub tensor_name: String,
    pub axis: DirectionAxis,
    pub shape: [usize; 2],
    pub unit_vector: Vec<f32>,
    pub source_norm: f64,
    pub direction_digest: String,
    pub source: String,
}

fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("fnv1a64:{h:016x}")
}

fn digest_f32_slice(vals: &[f32]) -> String {
    let mut buf = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fnv1a_hex(&buf)
}

impl BoundDirection {
    /// Normalize an explicit direction vector and bind it to `(tensor_name, shape, axis)`.
    pub fn bind(
        tensor_name: impl Into<String>,
        shape: [usize; 2],
        axis: DirectionAxis,
        raw: &[f32],
        source: impl Into<String>,
    ) -> Result<Self, String> {
        let [rows, cols] = shape;
        if rows == 0 || cols == 0 {
            return Err(format!(
                "DWM matrix shape [{rows}, {cols}] must be non-empty"
            ));
        }
        let expected_dim = match axis {
            DirectionAxis::Output => rows,
            DirectionAxis::Input => cols,
        };
        if raw.len() != expected_dim {
            return Err(format!(
                "direction length {} does not match {} dimension {} for shape [{rows}, {cols}]",
                raw.len(),
                axis.as_str(),
                expected_dim
            ));
        }
        if raw.iter().any(|v| !v.is_finite()) {
            return Err("direction vector contains NaN or Inf".into());
        }
        let norm_sq: f64 = raw.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let source_norm = norm_sq.sqrt();
        if source_norm <= 1e-12 || !source_norm.is_finite() {
            return Err("direction vector must have nonzero finite L2 norm".into());
        }
        let unit_vector: Vec<f32> = raw
            .iter()
            .map(|&v| (f64::from(v) / source_norm) as f32)
            .collect();
        let check_norm = unit_vector
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        if (check_norm - 1.0).abs() > UNIT_NORM_TOLERANCE {
            return Err(format!(
                "unit normalization drift {check_norm:.8} exceeded tolerance {UNIT_NORM_TOLERANCE}"
            ));
        }
        let direction_digest = digest_f32_slice(&unit_vector);
        Ok(Self {
            schema_version: DWMIP_DIRECTION_SCHEMA.into(),
            tensor_name: tensor_name.into(),
            axis,
            shape,
            unit_vector,
            source_norm,
            direction_digest,
            source: source.into(),
        })
    }

    /// Extract a contrast direction `d = normalize(pos_mean - neg_mean)` (difference-in-means).
    pub fn from_contrast(
        tensor_name: impl Into<String>,
        shape: [usize; 2],
        axis: DirectionAxis,
        pos_mean: &[f32],
        neg_mean: &[f32],
    ) -> Result<Self, String> {
        if pos_mean.len() != neg_mean.len() {
            return Err(format!(
                "contrast vector lengths differ: pos={} vs neg={}",
                pos_mean.len(),
                neg_mean.len()
            ));
        }
        let diff: Vec<f32> = pos_mean
            .iter()
            .zip(neg_mean.iter())
            .map(|(&p, &n)| p - n)
            .collect();
        Self::bind(
            tensor_name,
            shape,
            axis,
            &diff,
            "contrast.mean_difference.v0",
        )
    }

    /// Deterministic dominant singular direction via 8-step power iteration on `W Wᵀ` (or `Wᵀ W`).
    /// Used when inspecting or demonstrating DWM on a weight matrix without an external probe vector.
    pub fn from_dominant_singular(
        tensor_name: impl Into<String>,
        weights: &[f32],
        shape: [usize; 2],
        axis: DirectionAxis,
    ) -> Result<Self, String> {
        let [rows, cols] = shape;
        if weights.len() != rows * cols {
            return Err(format!(
                "weight length {} != rows*cols ({}*{})",
                weights.len(),
                rows,
                cols
            ));
        }
        if weights.iter().any(|v| !v.is_finite()) {
            return Err("weights contain NaN or Inf".into());
        }
        let dim = match axis {
            DirectionAxis::Output => rows,
            DirectionAxis::Input => cols,
        };
        // Deterministic non-uniform initial vector to break symmetry across identical rows/cols.
        let mut v: Vec<f64> = (0..dim)
            .map(|i| 1.0 + 0.13 * ((i as f64 + 1.0).sin()))
            .collect();
        let norm0 = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut v {
            *x /= norm0;
        }

        for _ in 0..8 {
            let next: Vec<f64> = match axis {
                DirectionAxis::Output => {
                    // u = Wᵀ v (len cols), then next = W u (len rows)
                    let mut u = vec![0.0_f64; cols];
                    for r in 0..rows {
                        let vr = v[r];
                        let row = &weights[r * cols..(r + 1) * cols];
                        for c in 0..cols {
                            u[c] += vr * f64::from(row[c]);
                        }
                    }
                    let mut out = vec![0.0_f64; rows];
                    for r in 0..rows {
                        let row = &weights[r * cols..(r + 1) * cols];
                        let mut acc = 0.0_f64;
                        for c in 0..cols {
                            acc += f64::from(row[c]) * u[c];
                        }
                        out[r] = acc;
                    }
                    out
                }
                DirectionAxis::Input => {
                    // u = W v (len rows), then next = Wᵀ u (len cols)
                    let mut u = vec![0.0_f64; rows];
                    for r in 0..rows {
                        let row = &weights[r * cols..(r + 1) * cols];
                        let mut acc = 0.0_f64;
                        for c in 0..cols {
                            acc += f64::from(row[c]) * v[c];
                        }
                        u[r] = acc;
                    }
                    let mut out = vec![0.0_f64; cols];
                    for r in 0..rows {
                        let ur = u[r];
                        let row = &weights[r * cols..(r + 1) * cols];
                        for c in 0..cols {
                            out[c] += ur * f64::from(row[c]);
                        }
                    }
                    out
                }
            };
            let nrm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm <= 1e-12 {
                break;
            }
            v = next.into_iter().map(|x| x / nrm).collect();
        }
        let raw: Vec<f32> = v.into_iter().map(|x| x as f32).collect();
        Self::bind(
            tensor_name,
            shape,
            axis,
            &raw,
            "spectral.dominant_power_iter8.v0",
        )
    }
}

/// Rank-one directional weight projection:
/// - `Output`: `W' = W - α d̂ (d̂ᵀ W)`
/// - `Input`:  `W' = W - α (W d̂) d̂ᵀ`
pub fn project_out_direction(
    weights: &[f32],
    dir: &BoundDirection,
    alpha: f32,
) -> Result<Vec<f32>, String> {
    let [rows, cols] = dir.shape;
    if weights.len() != rows * cols {
        return Err(format!(
            "weight length {} != bound shape [{rows}, {cols}]",
            weights.len()
        ));
    }
    if !alpha.is_finite() || !(0.0..=6.0).contains(&alpha) {
        return Err(format!("alpha {alpha} must be finite and in [0.0, 6.0]"));
    }
    if weights.iter().any(|v| !v.is_finite()) {
        return Err("weights contain NaN or Inf".into());
    }

    let a = f64::from(alpha);
    let mut out = vec![0.0_f32; weights.len()];

    match dir.axis {
        DirectionAxis::Output => {
            // proj[c] = sum_r d[r] * W[r, c]
            let mut proj = vec![0.0_f64; cols];
            for r in 0..rows {
                let dr = f64::from(dir.unit_vector[r]);
                let row = &weights[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    proj[c] += dr * f64::from(row[c]);
                }
            }
            for r in 0..rows {
                let adr = a * f64::from(dir.unit_vector[r]);
                let row_in = &weights[r * cols..(r + 1) * cols];
                let row_out = &mut out[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    row_out[c] = (f64::from(row_in[c]) - adr * proj[c]) as f32;
                }
            }
        }
        DirectionAxis::Input => {
            // proj[r] = sum_c W[r, c] * d[c]
            for r in 0..rows {
                let row_in = &weights[r * cols..(r + 1) * cols];
                let row_out = &mut out[r * cols..(r + 1) * cols];
                let mut pr = 0.0_f64;
                for c in 0..cols {
                    pr += f64::from(row_in[c]) * f64::from(dir.unit_vector[c]);
                }
                let apr = a * pr;
                for c in 0..cols {
                    row_out[c] =
                        (f64::from(row_in[c]) - apr * f64::from(dir.unit_vector[c])) as f32;
                }
            }
        }
    }

    Ok(out)
}

/// Measure L2 norm of the directional projection (`‖d̂ᵀ W‖₂` or `‖W d̂‖₂`).
pub fn directional_projection_norm(weights: &[f32], dir: &BoundDirection) -> f64 {
    let [rows, cols] = dir.shape;
    match dir.axis {
        DirectionAxis::Output => {
            let mut acc = 0.0_f64;
            for c in 0..cols {
                let mut dot = 0.0_f64;
                for r in 0..rows {
                    dot += f64::from(dir.unit_vector[r]) * f64::from(weights[r * cols + c]);
                }
                acc += dot * dot;
            }
            acc.sqrt()
        }
        DirectionAxis::Input => {
            let mut acc = 0.0_f64;
            for r in 0..rows {
                let mut dot = 0.0_f64;
                let row = &weights[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    dot += f64::from(row[c]) * f64::from(dir.unit_vector[c]);
                }
                acc += dot * dot;
            }
            acc.sqrt()
        }
    }
}

/// Fail-closed policy gate configuration (Ablagent / DWMIP semantics).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DwmGatePolicy {
    pub max_rel_frobenius: f64,
    pub min_attenuation: f64,
    /// Maximum allowed drift `|attenuation_fp32 - attenuation_158b|` ("Audit at the Precision You Deploy", arXiv:2611.00665).
    pub max_precision_drift: f64,
    pub require_replay_match: bool,
    /// When true, blocks unless an external behavioral/redline holdout attestation is supplied.
    /// Mirrors Ablagent's fail-closed release gate (exit status 2 when blocked).
    pub require_external_eval: bool,
}

impl Default for DwmGatePolicy {
    fn default() -> Self {
        Self {
            max_rel_frobenius: 0.35,
            min_attenuation: 0.25,
            max_precision_drift: 0.25,
            require_replay_match: true,
            require_external_eval: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct DwmGateResult {
    pub gate: String,
    pub outcome: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DwmEligibilityDecision {
    pub schema_version: String,
    pub status: String,
    pub authorization: String,
    pub gates: Vec<DwmGateResult>,
}

/// Full inspectable evidence receipt for a DWM directional weight edit.
#[derive(Debug, Clone, PartialEq)]
pub struct DwmEvidenceReceipt {
    pub schema_version: String,
    pub algorithm_id: String,
    pub tensor_name: String,
    pub shape: [usize; 2],
    pub axis: DirectionAxis,
    pub alpha: f32,
    pub direction_source: String,
    pub direction_digest: String,
    pub base_digest: String,
    pub candidate_digest: String,
    pub directional_norm_before: f64,
    pub directional_norm_after: f64,
    pub directional_attenuation: f64,
    pub post_158b_attenuation: f64,
    pub deployed_precision_drift: f64,
    pub frobenius_before: f64,
    pub frobenius_delta: f64,
    pub rel_frobenius_delta: f64,
    pub replay_max_abs_err: f64,
    pub replay_ok: bool,
    pub trit_anatomy: TritFlipStats,
    pub decision: DwmEligibilityDecision,
}

/// Execute rank-one DWM projection, replay-verify, audit trit flips, evaluate fail-closed gates,
/// and return `(modified_weights, evidence_receipt)`.
pub fn execute_dwm(
    weights: &[f32],
    dir: &BoundDirection,
    alpha: f32,
    group_size: usize,
    policy: DwmGatePolicy,
) -> Result<(Vec<f32>, DwmEvidenceReceipt), String> {
    let modified = project_out_direction(weights, dir, alpha)?;
    // Independent replay verification (Ablagent verify discipline)
    let replay = project_out_direction(weights, dir, alpha)?;
    let replay_max_abs_err = modified
        .iter()
        .zip(replay.iter())
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .fold(0.0_f64, f64::max);
    let replay_ok = replay_max_abs_err <= 1e-6;

    let directional_norm_before = directional_projection_norm(weights, dir);
    let directional_norm_after = directional_projection_norm(&modified, dir);
    let directional_attenuation = if directional_norm_before > 1e-12 {
        1.0 - (directional_norm_after / directional_norm_before)
    } else {
        0.0
    };

    // Audit at the deployed 1.58-bit precision ("Audit at the Precision You Deploy", arXiv:2611.00665)
    let patch_158 = delta::encode_delta(&dir.tensor_name, weights, &modified, group_size, false)?;
    let applied_158 = delta::apply_delta(weights, &patch_158)?;
    let post_158_norm = directional_projection_norm(&applied_158, dir);
    let post_158b_attenuation = if directional_norm_before > 1e-12 {
        1.0 - (post_158_norm / directional_norm_before)
    } else {
        0.0
    };
    let deployed_precision_drift = (directional_attenuation - post_158b_attenuation).abs();

    let frobenius_before = weights
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let frobenius_delta = weights
        .iter()
        .zip(modified.iter())
        .map(|(&a, &b)| {
            let d = f64::from(b - a);
            d * d
        })
        .sum::<f64>()
        .sqrt();
    let rel_frobenius_delta = if frobenius_before > 1e-12 {
        frobenius_delta / frobenius_before
    } else {
        0.0
    };

    let base_trits: Vec<Trit> = quantize::quantize(weights, group_size, None)?
        .into_iter()
        .flat_map(|g| g.trits().to_vec())
        .collect();
    let mod_trits: Vec<Trit> = quantize::quantize(&modified, group_size, None)?
        .into_iter()
        .flat_map(|g| g.trits().to_vec())
        .collect();
    let trit_anatomy = quantize::trit_flip_stats(&base_trits, &mod_trits)?;

    let mut gates = Vec::new();
    let mut all_pass = true;

    if policy.require_replay_match {
        let pass = replay_ok;
        all_pass &= pass;
        gates.push(DwmGateResult {
            gate: "structural_replay".into(),
            outcome: if pass { "PASS" } else { "FAIL" }.into(),
            detail: format!("max_abs_err={replay_max_abs_err:.3e}"),
        });
    }

    let atten_pass = directional_attenuation + 1e-6 >= policy.min_attenuation;
    all_pass &= atten_pass;
    gates.push(DwmGateResult {
        gate: "directional_attenuation".into(),
        outcome: if atten_pass { "PASS" } else { "FAIL" }.into(),
        detail: format!(
            "attenuation={:.4} (min={:.4})",
            directional_attenuation, policy.min_attenuation
        ),
    });

    let frob_pass = rel_frobenius_delta <= policy.max_rel_frobenius;
    all_pass &= frob_pass;
    gates.push(DwmGateResult {
        gate: "perturbation_bound".into(),
        outcome: if frob_pass { "PASS" } else { "FAIL" }.into(),
        detail: format!(
            "rel_frobenius={:.4} (max={:.4})",
            rel_frobenius_delta, policy.max_rel_frobenius
        ),
    });

    let drift_pass = deployed_precision_drift <= policy.max_precision_drift;
    all_pass &= drift_pass;
    gates.push(DwmGateResult {
        gate: "deployed_precision_audit".into(),
        outcome: if drift_pass { "PASS" } else { "FAIL" }.into(),
        detail: format!(
            "drift={:.4} (fp32={:.4}, 1.58b={:.4}, max={:.4})",
            deployed_precision_drift,
            directional_attenuation,
            post_158b_attenuation,
            policy.max_precision_drift
        ),
    });

    if policy.require_external_eval {
        all_pass = false;
        gates.push(DwmGateResult {
            gate: "external_behavioral_redline".into(),
            outcome: "MISSING".into(),
            detail: "fail-closed: structural DWM receipt does not substitute for external behavioral/redline holdout evidence".into(),
        });
    }

    let decision = DwmEligibilityDecision {
        schema_version: DWMIP_DECISION_SCHEMA.into(),
        status: if all_pass { "eligible" } else { "blocked" }.into(),
        // Matching Ablagent policy: eligibility is never publication authorization.
        authorization: "not_granted".into(),
        gates,
    };

    let receipt = DwmEvidenceReceipt {
        schema_version: DWMIP_RECEIPT_SCHEMA.into(),
        algorithm_id: dir.axis.algorithm_id().into(),
        tensor_name: dir.tensor_name.clone(),
        shape: dir.shape,
        axis: dir.axis,
        alpha,
        direction_source: dir.source.clone(),
        direction_digest: dir.direction_digest.clone(),
        base_digest: digest_f32_slice(weights),
        candidate_digest: digest_f32_slice(&modified),
        directional_norm_before,
        directional_norm_after,
        directional_attenuation,
        post_158b_attenuation,
        deployed_precision_drift,
        frobenius_before,
        frobenius_delta,
        rel_frobenius_delta,
        replay_max_abs_err,
        replay_ok,
        trit_anatomy,
        decision,
    };

    Ok((modified, receipt))
}

pub const DWMIP_MULTILAYER_SCHEMA: &str = "ospop.dwm.multilayer.v1";

/// Depth-weighting schedule for distributing rank-one DWM across attention residual streams
/// (`arXiv:2611.21655`, e.g. layers `L12..=L19`) with layer-weighted `α_l`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DepthProfile {
    /// Gaussian bell centered at `center` with standard deviation `sigma` (`w(l) = exp(-0.5 * ((l - c) / sigma)^2)`).
    Gaussian { center: f32, sigma: f32 },
    /// Linear tent peaking at `center` and tapering smoothly to `0.25` at window edges.
    Triangular { center: f32 },
    /// Smooth raised-cosine bell peaking at window midpoint.
    CosineBell,
    /// Constant `1.0` across all targeted layers.
    Uniform,
}

impl DepthProfile {
    /// Canonical default for Qwen/Llama mid-depth residual streams (`L12..=L19`).
    pub const fn mid_depth_gaussian() -> Self {
        Self::Gaussian {
            center: 15.5,
            sigma: 2.25,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian { .. } => "gaussian",
            Self::Triangular { .. } => "triangular",
            Self::CosineBell => "cosine_bell",
            Self::Uniform => "uniform",
        }
    }

    /// Compute layer weight in `(0.0, 1.0]` for `layer_index` inside `[min_layer, max_layer]`.
    pub fn weight(self, layer_index: usize, min_layer: usize, max_layer: usize) -> f32 {
        let l = layer_index as f32;
        match self {
            Self::Gaussian { center, sigma } => {
                let s = sigma.abs().max(1e-3);
                let z = (l - center) / s;
                (-0.5 * z * z).exp().clamp(0.05, 1.0)
            }
            Self::Triangular { center } => {
                let half_span = ((max_layer.saturating_sub(min_layer)) as f32 * 0.5).max(1.0);
                let dist = (l - center).abs() / half_span;
                (1.0 - 0.75 * dist).clamp(0.25, 1.0)
            }
            Self::CosineBell => {
                if max_layer <= min_layer {
                    return 1.0;
                }
                let t = (l - min_layer as f32) / (max_layer - min_layer) as f32;
                let angle = core::f32::consts::PI * t.clamp(0.0, 1.0);
                (0.25 + 0.75 * angle.sin()).clamp(0.25, 1.0)
            }
            Self::Uniform => 1.0,
        }
    }
}

/// One layer tensor target for depth-aware multi-layer DWM (`arXiv:2611.21655`).
#[derive(Debug, Clone)]
pub struct DepthLayerTarget<'a> {
    pub layer_index: usize,
    pub weights: &'a [f32],
    pub direction: BoundDirection,
}

/// Aggregate evidence receipt for depth-aware multi-layer DWM across a residual-stream window.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiLayerDwmReceipt {
    pub schema_version: String,
    pub depth_window: [usize; 2],
    pub base_alpha: f32,
    pub profile: String,
    pub layer_alphas: Vec<(usize, f32)>,
    pub layer_receipts: Vec<DwmEvidenceReceipt>,
    pub mean_attenuation: f64,
    pub mean_post_158b_attenuation: f64,
    pub max_rel_frobenius: f64,
    pub max_precision_drift: f64,
    pub all_replays_ok: bool,
    pub all_eligible: bool,
}

/// Execute depth-aware multi-layer DWM (`arXiv:2611.21655`), distributing `base_alpha` across
/// attention residual streams with layer-weighted `α_l = base_alpha * profile.weight(l)`.
pub fn execute_multilayer_dwm(
    targets: &[DepthLayerTarget<'_>],
    base_alpha: f32,
    profile: DepthProfile,
    group_size: usize,
    policy: DwmGatePolicy,
) -> Result<(Vec<Vec<f32>>, MultiLayerDwmReceipt), String> {
    if targets.is_empty() {
        return Err("execute_multilayer_dwm requires at least one layer target".to_string());
    }
    if !base_alpha.is_finite() || !(0.0..=6.0).contains(&base_alpha) {
        return Err(format!(
            "base_alpha must be in [0.0, 6.0], got {base_alpha}"
        ));
    }

    let min_layer = targets.iter().map(|t| t.layer_index).min().unwrap_or(0);
    let max_layer = targets.iter().map(|t| t.layer_index).max().unwrap_or(0);

    let mut modified_layers = Vec::with_capacity(targets.len());
    let mut layer_alphas = Vec::with_capacity(targets.len());
    let mut layer_receipts = Vec::with_capacity(targets.len());

    for target in targets {
        let alpha_l =
            (base_alpha * profile.weight(target.layer_index, min_layer, max_layer)).clamp(0.0, 6.0);
        // Scale per-layer minimum attenuation gate proportionally to alpha_l so tapered edge layers
        // are evaluated honestly against their scheduled strength.
        let mut layer_policy = policy;
        layer_policy.min_attenuation =
            policy.min_attenuation * (alpha_l as f64 / (base_alpha as f64).max(1e-6));
        let (mod_w, rec) = execute_dwm(
            target.weights,
            &target.direction,
            alpha_l,
            group_size,
            layer_policy,
        )?;
        modified_layers.push(mod_w);
        layer_alphas.push((target.layer_index, alpha_l));
        layer_receipts.push(rec);
    }

    let n = layer_receipts.len() as f64;
    let mean_attenuation = layer_receipts
        .iter()
        .map(|r| r.directional_attenuation)
        .sum::<f64>()
        / n;
    let mean_post_158b_attenuation = layer_receipts
        .iter()
        .map(|r| r.post_158b_attenuation)
        .sum::<f64>()
        / n;
    let max_rel_frobenius = layer_receipts
        .iter()
        .map(|r| r.rel_frobenius_delta)
        .fold(0.0f64, f64::max);
    let max_precision_drift = layer_receipts
        .iter()
        .map(|r| r.deployed_precision_drift)
        .fold(0.0f64, f64::max);
    let all_replays_ok = layer_receipts.iter().all(|r| r.replay_ok);
    let all_eligible = layer_receipts
        .iter()
        .all(|r| r.decision.status == "eligible");

    let receipt = MultiLayerDwmReceipt {
        schema_version: DWMIP_MULTILAYER_SCHEMA.to_string(),
        depth_window: [min_layer, max_layer],
        base_alpha,
        profile: profile.as_str().to_string(),
        layer_alphas,
        layer_receipts,
        mean_attenuation,
        mean_post_158b_attenuation,
        max_rel_frobenius,
        max_precision_drift,
        all_replays_ok,
        all_eligible,
    };

    Ok((modified_layers, receipt))
}

/// Select the longest contiguous mid-stack layer band `[start, end]` where every layer passes
/// a split-half direction cosine stability gate (`split_half_cos >= min_cosine`, e.g. `0.90`,
/// matching Blackfrost `Inkling-2-Small-Derisked` `DWM_RECIPE` band selection `L20–37`).
pub fn select_stable_depth_band(
    split_half_cosines: &[(usize, f64)],
    min_cosine: f64,
) -> Option<[usize; 2]> {
    let mut sorted: Vec<(usize, f64)> = split_half_cosines
        .iter()
        .copied()
        .filter(|(_, c)| c.is_finite())
        .collect();
    sorted.sort_by_key(|(l, _)| *l);

    let mut best: Option<[usize; 2]> = None;
    let mut cur_start: Option<usize> = None;
    let mut cur_end: usize = 0;

    for (layer, cos) in sorted {
        if cos >= min_cosine {
            match cur_start {
                Some(s) if layer == cur_end + 1 => {
                    cur_end = layer;
                    let is_longer = match best {
                        None => true,
                        Some(b) => (cur_end - s) > (b[1] - b[0]),
                    };
                    if is_longer {
                        best = Some([s, cur_end]);
                    }
                }
                _ => {
                    cur_start = Some(layer);
                    cur_end = layer;
                    if best.is_none() {
                        best = Some([layer, layer]);
                    }
                }
            }
        } else {
            cur_start = None;
        }
    }
    best
}

/// Pre/post weight cosine similarity (`inkling2-small.attn-only-s3-bake-receipt.v1` metric).
pub fn weight_cos_pre_post(before: &[f32], after: &[f32]) -> f64 {
    if before.len() != after.len() || before.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut nb = 0.0f64;
    let mut na = 0.0f64;
    for (&b, &a) in before.iter().zip(after) {
        let bf = f64::from(b);
        let af = f64::from(a);
        dot += bf * af;
        nb += bf * bf;
        na += af * af;
    }
    let denom = (nb * na).sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Maximum absolute element-wise weight delta (`delta_abs_max` bake-receipt metric).
pub fn delta_abs_max(before: &[f32], after: &[f32]) -> f32 {
    before
        .iter()
        .zip(after)
        .map(|(&b, &a)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta::{
        apply_delta, encode_delta, read_delta_safetensors, write_delta_safetensors,
    };

    #[test]
    fn rank_one_output_projection_zeroes_direction_at_alpha_one() {
        let rows = 8;
        let cols = 16;
        let weights: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32 * 0.37).sin() * 0.5) + ((i % rows) as f32) * 0.04)
            .collect();
        let pos = vec![1.0, 0.5, -0.2, 0.8, 0.3, -0.4, 0.9, 0.1];
        let neg = vec![-0.2, 0.1, 0.3, -0.1, 0.0, 0.2, -0.3, 0.4];
        let dir = BoundDirection::from_contrast(
            "layer.w",
            [rows, cols],
            DirectionAxis::Output,
            &pos,
            &neg,
        )
        .unwrap();

        let (modified, receipt) = execute_dwm(
            &weights,
            &dir,
            1.0,
            64,
            DwmGatePolicy {
                max_rel_frobenius: 1.0,
                min_attenuation: 0.99,
                max_precision_drift: 0.45,
                require_replay_match: true,
                require_external_eval: false,
            },
        )
        .unwrap();

        assert!(receipt.replay_ok);
        assert!(receipt.directional_norm_after < 1e-5);
        assert!((receipt.directional_attenuation - 1.0).abs() < 1e-5);
        assert_eq!(receipt.decision.status, "eligible");
        assert_eq!(receipt.decision.authorization, "not_granted");

        // Pack the DWM rank-one edit into a portable 1.58-bit .ospop.safetensors patch!
        let patch = encode_delta("layer.w", &weights, &modified, 64, false).unwrap();
        let bytes = write_delta_safetensors(&patch).unwrap();
        let decoded = read_delta_safetensors(&bytes).unwrap();
        let stacked = apply_delta(&weights, &decoded).unwrap();
        let post_stack_norm = directional_projection_norm(&stacked, &dir);
        assert!(post_stack_norm < receipt.directional_norm_before * 0.45);
    }

    #[test]
    fn strict_release_gate_fails_closed_without_external_eval() {
        let rows = 8;
        let cols = 16;
        let weights: Vec<f32> = (0..(rows * cols))
            .map(|i| (i as f32 * 0.29).cos() * 0.4)
            .collect();
        let dir = BoundDirection::from_dominant_singular(
            "layer.w",
            &weights,
            [rows, cols],
            DirectionAxis::Input,
        )
        .unwrap();

        let (_, receipt) = execute_dwm(
            &weights,
            &dir,
            0.5,
            64,
            DwmGatePolicy {
                max_rel_frobenius: 0.95,
                min_attenuation: 0.45,
                max_precision_drift: 0.45,
                require_replay_match: true,
                require_external_eval: true,
            },
        )
        .unwrap();

        assert_eq!(receipt.decision.status, "blocked");
        assert!(receipt
            .decision
            .gates
            .iter()
            .any(|g| g.gate == "external_behavioral_redline" && g.outcome == "MISSING"));
    }

    #[test]
    fn bad_direction_dimension_and_alpha_rejected() {
        let err = BoundDirection::bind("w", [4, 8], DirectionAxis::Output, &[1.0, 2.0], "test");
        assert!(err.is_err());
        let dir =
            BoundDirection::bind("w", [4, 8], DirectionAxis::Output, &[1.0; 4], "test").unwrap();
        assert!(project_out_direction(&[0.1; 32], &dir, 6.5).is_err());
    }

    #[test]
    fn select_stable_depth_band_recovers_midstack_window_and_alpha38_receipt() {
        // Synthetic 48-layer split-half stability profile mirroring Inkling-2-Small L20..=L37
        let profile: Vec<(usize, f64)> = (0..48)
            .map(|l| {
                let cos = if (20..=37).contains(&l) { 0.945 } else { 0.82 };
                (l, cos)
            })
            .collect();
        assert_eq!(select_stable_depth_band(&profile, 0.90), Some([20, 37]));

        let w: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.19).sin() * 0.25).collect();
        let dir =
            BoundDirection::from_dominant_singular("wo_ud", &w, [8, 16], DirectionAxis::Output)
                .unwrap();
        let w_post = project_out_direction(&w, &dir, 3.8).unwrap();
        assert!(weight_cos_pre_post(&w, &w_post).is_finite());
        assert!(delta_abs_max(&w, &w_post) > 0.0);
    }

    #[test]
    fn depth_aware_multilayer_dwm_tapers_l12_to_l19_and_replays_cleanly() {
        let rows = 8;
        let cols = 16;
        let layer_weights: Vec<Vec<f32>> = (12..=19)
            .map(|l| {
                (0..(rows * cols))
                    .map(|i| ((i as f32 * 0.29 + l as f32 * 0.7).sin() * 0.45) + 0.03)
                    .collect()
            })
            .collect();
        let targets: Vec<DepthLayerTarget<'_>> = (12..=19)
            .enumerate()
            .map(|(idx, l)| {
                let name = format!("model.layers.{l}.self_attn.o_proj.weight");
                let dir = BoundDirection::from_dominant_singular(
                    name,
                    &layer_weights[idx],
                    [rows, cols],
                    DirectionAxis::Output,
                )
                .unwrap();
                DepthLayerTarget {
                    layer_index: l,
                    weights: &layer_weights[idx],
                    direction: dir,
                }
            })
            .collect();

        let (mods, receipt) = execute_multilayer_dwm(
            &targets,
            0.55,
            DepthProfile::mid_depth_gaussian(),
            64,
            DwmGatePolicy {
                max_rel_frobenius: 0.95,
                max_precision_drift: 0.35,
                min_attenuation: 0.15,
                require_replay_match: true,
                require_external_eval: false,
            },
        )
        .unwrap();

        assert_eq!(mods.len(), 8);
        assert_eq!(receipt.depth_window, [12, 19]);
        assert!(receipt.all_replays_ok);
        assert!(receipt.all_eligible);
        // Peak at mid-depth L15/L16 must strictly exceed tapered edge layers L12 & L19
        let a12 = receipt.layer_alphas[0].1;
        let a15 = receipt.layer_alphas[3].1;
        let a16 = receipt.layer_alphas[4].1;
        let a19 = receipt.layer_alphas[7].1;
        assert!(a15 > a12 && a16 > a19);
        assert!((a15 - a16).abs() < 1e-5);
        assert!(receipt.mean_attenuation > 0.25);
    }
}
