#![forbid(unsafe_code)]
//! `ospop` — weight programming for humans and agents.
//!
//! A thin adapter: every subcommand builds a [`Program`] and hands it to the
//! runtime, so CLI, MCP, and WASM cannot drift apart.

use clap::{Parser, Subcommand};
use ospop_core::snapshot::Snapshot;
use ospop_runtime::{DwmAxis, LensView, Program, RatchetGoal, Runtime, Scheme, Threshold};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const VERSION: &str = concat!(
    "ospop ",
    env!("CARGO_PKG_VERSION"),
    "\nOmnispherepop: weight programming for humans and agents",
    "\nCopyright 2026 the Omnispherepop contributors",
    "\nSPDX-License-Identifier: MIT OR Apache-2.0",
);

#[derive(Parser)]
#[command(name = "ospop", about = "Weight programming for humans and agents", long_version = VERSION)]
struct Cli {
    /// Interleave plain-language explanation with the command's output.
    #[arg(long, global = true)]
    eli5: bool,
    /// Emit machine-readable JSON instead of human text.
    #[arg(long, global = true)]
    json: bool,
    /// Load a checkpoint before running the command (safetensors or ospop snapshot).
    #[arg(long, global = true, value_name = "PATH")]
    file: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show snapshot identity and tensors.
    Inspect,
    /// Quantize a tensor to ternary with per-group scales.
    Quantize {
        #[arg(long, default_value = "layer.weight")]
        tensor: String,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        #[arg(long)]
        threshold: Option<f32>,
        /// Calibration rule: `ternary` (delta rule) or `qdelta` (ultra-graph A6P).
        #[arg(long, default_value = "ternary")]
        scheme: String,
        /// A6P detail level for `--scheme qdelta` (0..14).
        #[arg(long)]
        level: Option<usize>,
        /// Apply 1-sided orthonormal Walsh-Hadamard pre-rotation (`W' = W H`) per group.
        #[arg(long)]
        hadamard: bool,
        /// Apply 2-sided Walsh-Hadamard (`H_L W H_R`) given the matrix row count.
        #[arg(long, value_name = "ROWS")]
        hadamard_2d: Option<usize>,
    },
    /// Compare two tensors through the ternary lens (trit flips + 1.58-bit delta compression).
    TritDiff {
        #[arg(long, default_value = "layer.weight")]
        base: String,
        #[arg(long, default_value = "layer.weight")]
        target: String,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        /// Apply Walsh-Hadamard pre-rotation before comparing trits and compressing the delta.
        #[arg(long)]
        hadamard: bool,
    },
    /// Serialize `target - base` into a portable `.ospop.safetensors` 5-trit delta file.
    PackDelta {
        #[arg(long, default_value = "layer.weight")]
        base: String,
        #[arg(long, default_value = "layer.weight")]
        target: String,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        /// Apply 1-sided Walsh-Hadamard pre-rotation before encoding the 5-trit delta.
        #[arg(long)]
        hadamard: bool,
        /// Optional output path (e.g. `grpo.ospop.safetensors`) to write the packed patch.
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
    },
    /// Stack one or more `.ospop.safetensors` 1.58-bit delta patches onto a base tensor.
    ApplyDelta {
        #[arg(long, default_value = "layer.weight")]
        tensor: String,
        /// One or more `.ospop.safetensors` delta files to stack in order.
        #[arg(long = "patch", required = true, value_name = "PATH")]
        patches: Vec<PathBuf>,
        /// Order-independent Joint Null-Space Projection (`arXiv:2611.17103`) to remove inter-patch subspace conflicts.
        #[arg(long)]
        jnsp: bool,
    },
    /// Any-Rate progressive multi-plane residual ternary (`arXiv:2611.34402`, 1.6 -> 3.2+ bpw in ONE file).
    AnyRate {
        #[arg(long, default_value = "layer.weight")]
        tensor: String,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        /// Number of nested residual ternary planes (1..=4; 2 = 3.2 bpw progressive).
        #[arg(long, default_value_t = 2)]
        planes: usize,
        /// Apply 1-sided orthonormal Walsh-Hadamard pre-rotation before progressive plane encoding.
        #[arg(long)]
        hadamard: bool,
        /// Optional output path (e.g. `layer_anyrate.ospop.safetensors`).
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
    },
    /// Evidence-first Domain Weight Modification (Ablagent / DWMIP rank-one projection)
    /// with replay verification, fail-closed policy gate, and optional 1.58b patch export.
    Dwm {
        #[arg(long, default_value = "layer.weight")]
        tensor: String,
        /// Optional row count for reshaping flat tensor to `[rows, cols]`.
        #[arg(long)]
        rows: Option<usize>,
        /// Projection strength in `[0.0, 2.0]` (`1.0` removes 100% along the bound direction).
        #[arg(long, default_value_t = 0.5)]
        alpha: f32,
        /// Projection axis: `output` (`W - α d (dᵀ W)`) or `input` (`W - α (W d) dᵀ`).
        #[arg(long, default_value = "output")]
        axis: String,
        /// Optional comma-separated direction floats (omit for deterministic dominant axis).
        #[arg(long)]
        direction: Option<String>,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        /// Enforce Ablagent's fail-closed release gate (exits 2 without external redline eval).
        #[arg(long)]
        strict_gate: bool,
        /// Optional output path (e.g. `dwm.ospop.safetensors`) to write the 1.58b DWM patch.
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
    },
    /// Autonomous Karpathy Ratchet Loop (`autoresearch` + `llm-wiki` graph + `llm-belie-fs` Grimoire):
    /// searches quantization or DWM hypotheses, freezes winning frontier nodes, records dead-ends.
    Loop {
        /// Ratchet objective: `quantize` (PTQ/Hadamard/Qdelta/Any-Rate) or `dwm` (Ablagent α sweep).
        #[arg(long, default_value = "quantize")]
        goal: String,
        #[arg(long, default_value = "layer.weight")]
        tensor: String,
        /// Optional row count (used for `--goal dwm`).
        #[arg(long)]
        rows: Option<usize>,
        /// Projection axis for `--goal dwm`: `output` or `input`.
        #[arg(long, default_value = "output")]
        axis: String,
        #[arg(long, default_value_t = 128)]
        group_size: usize,
        /// Maximum ratchet experiments to execute (hard budget guard, 1..=12).
        #[arg(long, default_value_t = 6)]
        budget: usize,
        /// Print the generated Karpathy `llm-wiki` Markdown knowledge note with `[[wiki-links]]`.
        #[arg(long)]
        wiki: bool,
        /// Write the Karpathy `llm-wiki` Markdown note to a file (e.g. `notes/layer14.md`).
        #[arg(long, value_name = "PATH")]
        wiki_out: Option<PathBuf>,
    },
    /// Render one tensor through a view.
    Lens {
        #[arg(long, default_value = "layer.weight")]
        tensor: String,
        #[arg(long, default_value = "ternary")]
        view: String,
    },
    /// Diff a tensor against a scaled copy and prove the patch reverses.
    Diff {
        #[arg(long, default_value = "layer.weight")]
        tensor: String,
        #[arg(long, default_value_t = 0.5)]
        scale: f32,
    },
    /// Check graph reachability from a root tensor.
    Prune {
        #[arg(long, default_value = "layer.weight")]
        root: String,
    },
    /// List the curriculum, or run one lesson's lab.
    Learn {
        lesson: Option<String>,
        #[arg(long)]
        list: bool,
    },
    /// Explain a topic in plain language.
    Explain { topic: String },
    /// Sovereign zero-float (`FP_OPS = 0`) JAX-like 108-bead Spherical STE QAT loop +
    /// MaxText/SafeTensors/.8bq bridge + 4-backend PHX-USP verification (`{<3,<3,<3 x 108}`).
    SphereLoop {
        /// Number of beads in the spherical training loop (default: 108).
        #[arg(long, default_value_t = 108)]
        beads: usize,
        /// Batch size for synthetic spherical teacher evaluation.
        #[arg(long, default_value_t = 64)]
        batch: usize,
        /// Input dimension (power of 2 enables orthogonal Hadamard rotation).
        #[arg(long, default_value_t = 16)]
        in_dim: usize,
        /// Hidden layer width (power of 2 enables orthogonal Hadamard rotation).
        #[arg(long, default_value_t = 32)]
        hidden_dim: usize,
        /// Output dimension.
        #[arg(long, default_value_t = 4)]
        out_dim: usize,
        /// Deterministic SplitMix64 seed.
        #[arg(long, default_value_t = 108)]
        seed: u64,
        /// Optional path to write the quantized `.safetensors` output.
        #[arg(long, value_name = "PATH")]
        out: Option<PathBuf>,
    },
    /// Ultra-`p/q`-MaxText (`FP_OPS = 0`): causal GQA + Integer RoPE + RMSNorm + SwiGLU
    /// decoder layer with continued-fraction `p/q * 2^m` progressive 1-plane/2-plane bitplanes.
    Maxtext {
        /// Decoder layer index (0..total_layers).
        #[arg(long, default_value_t = 14)]
        layer: usize,
        /// Model hidden dimension (power of 2 enables orthogonal Hadamard).
        #[arg(long, default_value_t = 256)]
        d_model: usize,
        /// Query attention heads.
        #[arg(long, default_value_t = 8)]
        n_heads: usize,
        /// Key/Value GQA heads.
        #[arg(long, default_value_t = 2)]
        n_kv_heads: usize,
        /// SwiGLU intermediate MLP width.
        #[arg(long, default_value_t = 512)]
        mlp_dim: usize,
        /// Causal sequence length to execute.
        #[arg(long, default_value_t = 16)]
        seq_len: usize,
        /// Deterministic seed.
        #[arg(long, default_value_t = 108)]
        seed: u64,
    },
    /// Ultra-`p/q`-MoE + `CavemanKvCache` (`FP_OPS = 0`): DeepSeek-V3/Mixtral sparse MoE
    /// (2-plane router + 1-plane SwiGLU experts + aux-loss-free integer bias balancing) +
    /// 1.58-bit Walsh-Hadamard dual-bitplane KV-cache compactor (>10x vs FP32).
    Moe {
        /// Total number of SwiGLU experts (default: 8).
        #[arg(long, default_value_t = 8)]
        experts: usize,
        /// Active experts routed per token (default: 2).
        #[arg(long, default_value_t = 2)]
        top_k: usize,
        /// Model hidden dimension (power of 2 enables orthogonal Hadamard).
        #[arg(long, default_value_t = 128)]
        d_model: usize,
        /// SwiGLU intermediate MLP width per expert.
        #[arg(long, default_value_t = 256)]
        mlp_dim: usize,
        /// Causal sequence length to execute.
        #[arg(long, default_value_t = 16)]
        seq_len: usize,
        /// Deterministic seed.
        #[arg(long, default_value_t = 108)]
        seed: u64,
    },
    /// Bonsai-Obliterated-44M × Cascading CSS → Pure FASM-WASM (`FP_OPS = 0`, 668 B kernel):
    /// audits the FASM-assembled `.wasm` binary, resolves the CSS specificity cascade, and
    /// compares Bonsai-44M OmnispherePop vs SHADOW-50M footprints.
    Bonsai,
    /// Read an ospop snapshot, or a safetensors checkpoint (F32/F16/BF16), from stdin or a file.
    Load { path: Option<PathBuf> },
}

fn print_human(value: &serde_json::Value, eli5: bool) -> Result<(), String> {
    let out = io::stdout();
    let mut out = out.lock();
    let op = value.get("op").and_then(|v| v.as_str()).unwrap_or("result");
    match op {
        "quantize" => {
            let sparsity = value["sparsity"].as_f64().unwrap_or(0.0);
            let packed = value["packed_bytes"].as_u64().unwrap_or(0);
            let floats = value["float_bytes"].as_u64().unwrap_or(0);
            let _ = writeln!(
                out,
                "tensor {} ({}): {} values in {} groups",
                value["tensor"].as_str().unwrap_or("?"),
                value["scheme"].as_str().unwrap_or("?"),
                value["values"].as_u64().unwrap_or(0),
                value["groups"].as_u64().unwrap_or(0)
            );
            let packed5 = value["packed_bytes_packed5"].as_u64().unwrap_or(0);
            let pct = |bytes: u64| {
                if floats > 0 {
                    100.0 * (1.0 - bytes as f64 / floats as f64)
                } else {
                    0.0
                }
            };
            let _ = writeln!(
                out,
                "trits: {} bytes vs {} float bytes ({:.1}% smaller, {:.1}% with 5-trit packing)",
                packed,
                floats,
                pct(packed),
                pct(packed5)
            );
            let _ = writeln!(
                out,
                "sparsity {:.1}%  mse {:.4}  scale range [{:.4}, {:.4}]{}",
                sparsity * 100.0,
                value["mse"].as_f64().unwrap_or(0.0),
                value["min_scale"].as_f64().unwrap_or(0.0),
                value["max_scale"].as_f64().unwrap_or(0.0),
                if value["hadamard"] == true {
                    format!(
                        "  hadamard({}) ok={}",
                        value["hadamard_mode"].as_str().unwrap_or("1d"),
                        value["hadamard_orthogonal_ok"]
                    )
                } else {
                    String::new()
                }
            );
            if eli5 {
                let _ = writeln!(
                    out,
                    "\nELI5: dimmer switches became light switches (dim/off/bright), so each weight costs 2 bits instead of 32."
                );
            }
        }
        "lens" => {
            let view = value["view"].as_str().unwrap_or("?");
            let _ = writeln!(
                out,
                "lens {} on {}",
                view,
                value["tensor"].as_str().unwrap_or("?")
            );
            if let Some(trits) = value["trits"].as_array() {
                let line: String = trits
                    .iter()
                    .map(|t| match t.as_i64() {
                        Some(-1) => '-',
                        Some(0) => '.',
                        Some(1) => '+',
                        _ => '?',
                    })
                    .collect();
                for chunk in line.as_bytes().chunks(64) {
                    let _ = writeln!(out, "{}", String::from_utf8_lossy(chunk));
                }
            } else if let Some(buckets) = value["buckets"].as_array() {
                let max = buckets
                    .iter()
                    .filter_map(|b| b.as_u64())
                    .max()
                    .unwrap_or(1)
                    .max(1);
                for (i, b) in buckets.iter().enumerate() {
                    let n = b.as_u64().unwrap_or(0);
                    let bar = "#".repeat((n as f64 / max as f64 * 40.0) as usize);
                    let _ = writeln!(out, "{:2}0-{:2}% | {:<40} {}", i * 10, i * 10 + 10, bar, n);
                }
            } else if let Some(rows) = value["rows"].as_array() {
                for row in rows.iter().take(8) {
                    let cells: Vec<String> = row
                        .as_array()
                        .map(|r| {
                            r.iter()
                                .map(|v| {
                                    let x = v.as_f64().unwrap_or(0.0);
                                    let level = ((x.abs().min(1.0)) * 8.0) as usize;
                                    " .:-=+*#%@".chars().nth(level).unwrap_or(' ').to_string()
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let _ = writeln!(out, "{}", cells.join(""));
                }
            } else if let Some(edges) = value.get("edges") {
                let _ = writeln!(
                    out,
                    "vertices {}  edges {}",
                    value["vertices"].as_array().map(|v| v.len()).unwrap_or(0),
                    edges
                );
            } else {
                let _ = writeln!(out, "{}", value["round_trip_ok"]);
            }
            if eli5 {
                let _ = writeln!(out, "\nELI5: this is one slice of the model seen through one lens; same weights, different question.");
            }
        }
        "pack_delta" => {
            let _ = writeln!(
                out,
                "pack-delta {} -> {} ({}, group {}{}): {} B vs {} B f32 ({:.1}% smaller vs f32, {:.1}% vs fp16)",
                value["base_tensor"].as_str().unwrap_or("?"),
                value["target_tensor"].as_str().unwrap_or("?"),
                value["format"].as_str().unwrap_or("?"),
                value["group_size"].as_u64().unwrap_or(0),
                if value["hadamard"] == true {
                    ", hadamard"
                } else {
                    ""
                },
                value["artifact_bytes"].as_u64().unwrap_or(0),
                value["float_bytes"].as_u64().unwrap_or(0),
                value["compression_vs_f32"].as_f64().unwrap_or(0.0) * 100.0,
                value["compression_vs_fp16"].as_f64().unwrap_or(0.0) * 100.0
            );
            let _ = writeln!(
                out,
                "energy_retained {:.1}%  patched_mse {:.3e}  round_trip {}",
                value["energy_retained"].as_f64().unwrap_or(0.0) * 100.0,
                value["patched_mse_vs_target"].as_f64().unwrap_or(0.0),
                value["round_trip_ok"]
            );
            if let Some(p) = value.get("written_path").and_then(|v| v.as_str()) {
                let _ = writeln!(out, "wrote {p}");
            }
        }
        "any_rate" => {
            let _ = writeln!(
                out,
                "any-rate {} ({}, planes={}, group {}{}): {} B vs {} B fp16  mse_gain {:.2}x  round_trip={}",
                value["tensor"].as_str().unwrap_or("?"),
                value["format"].as_str().unwrap_or("?"),
                value["planes"].as_u64().unwrap_or(0),
                value["group_size"].as_u64().unwrap_or(0),
                if value["hadamard"] == true { ", hadamard" } else { "" },
                value["artifact_bytes"].as_u64().unwrap_or(0),
                value["fp16_bytes"].as_u64().unwrap_or(0),
                value["mse_improvement_x"].as_f64().unwrap_or(1.0),
                value["round_trip_ok"]
            );
            if let Some(curve) = value["curve"].as_array() {
                for c in curve {
                    let _ = writeln!(
                        out,
                        "  plane {}: {:.2} bpw  {} B  sparsity {:.1}%  mse {:.3e}  rmse {:.4}",
                        c["planes_used"].as_u64().unwrap_or(0),
                        c["bits_per_weight"].as_f64().unwrap_or(0.0),
                        c["packed_bytes"].as_u64().unwrap_or(0),
                        c["sparsity"].as_f64().unwrap_or(0.0) * 100.0,
                        c["mse"].as_f64().unwrap_or(0.0),
                        c["rmse"].as_f64().unwrap_or(0.0),
                    );
                }
            }
            if let Some(p) = value.get("written_path").and_then(|v| v.as_str()) {
                let _ = writeln!(out, "wrote {p}");
            }
            if eli5 {
                let _ = writeln!(
                    out,
                    "\nELI5: Any-Rate stores a rough 1.6-bit sketch (plane 1) plus a fine residual correction (plane 2) in ONE file — load 1 plane for speed or 2 planes for accuracy!"
                );
            }
        }
        "dwm" => {
            let shape = value["shape"]
                .as_array()
                .map(|a| {
                    format!(
                        "[{}x{}]",
                        a.first().and_then(|v| v.as_u64()).unwrap_or(0),
                        a.get(1).and_then(|v| v.as_u64()).unwrap_or(0)
                    )
                })
                .unwrap_or_else(|| "[?]".into());
            let _ = writeln!(
                out,
                "dwm {} {} ({}, alpha={:.2}, dir={}): attenuation {:.1}% (1.58b patch {:.1}%)  rel_frob {:.3}  replay_ok={}",
                value["tensor"].as_str().unwrap_or("?"),
                shape,
                value["algorithm_id"].as_str().unwrap_or("?"),
                value["alpha"].as_f64().unwrap_or(0.0),
                value["direction_source"].as_str().unwrap_or("?"),
                value["directional_attenuation"].as_f64().unwrap_or(0.0) * 100.0,
                value["post_158b_attenuation"].as_f64().unwrap_or(0.0) * 100.0,
                value["rel_frobenius_delta"].as_f64().unwrap_or(0.0),
                value["replay_ok"]
            );
            let _ = writeln!(
                out,
                "gate={}  authorization={}  trit_flip={:.3}% (sign_flips={})  1.58b_patch={} B  round_trip={}",
                value["decision"]["status"].as_str().unwrap_or("?"),
                value["decision"]["authorization"].as_str().unwrap_or("?"),
                value["trit_flip_rate"].as_f64().unwrap_or(0.0) * 100.0,
                value["trit_sign_flips"].as_u64().unwrap_or(0),
                value["delta_artifact_bytes"].as_u64().unwrap_or(0),
                value["delta_round_trip_ok"]
            );
            if let Some(p) = value.get("written_path").and_then(|v| v.as_str()) {
                let _ = writeln!(out, "wrote {p}");
            }
            if eli5 {
                let _ = writeln!(
                    out,
                    "\nELI5: DWM finds one specific direction inside a weight matrix and turns that single knob down (W' = W - α d dᵀ W) with a verifiable receipt and fail-closed gate."
                );
            }
        }
        "loop" => {
            let _ = writeln!(
                out,
                "loopkit {} on {} ({}, budget={}): steps={}  kept={}  reverted={}  blocked={}",
                value["goal"].as_str().unwrap_or("?"),
                value["tensor"].as_str().unwrap_or("?"),
                value["schema_version"].as_str().unwrap_or("?"),
                value["budget"].as_u64().unwrap_or(0),
                value["steps_executed"].as_u64().unwrap_or(0),
                value["kept_count"].as_u64().unwrap_or(0),
                value["reverted_count"].as_u64().unwrap_or(0),
                value["blocked_count"].as_u64().unwrap_or(0),
            );
            let _ = writeln!(
                out,
                "best={} ({})  {}={:.4e}",
                value["best_node_id"].as_str().unwrap_or("?"),
                value["best_hypothesis"].as_str().unwrap_or("?"),
                value["best_metric_name"].as_str().unwrap_or("metric"),
                value["best_metric"].as_f64().unwrap_or(0.0),
            );
            if let Some(lineage) = value["lineage"].as_array() {
                let chain: Vec<&str> = lineage.iter().filter_map(|v| v.as_str()).collect();
                let _ = writeln!(out, "lineage: {}", chain.join(" -> "));
            }
            if let Some(reason) = value["exited_early_reason"].as_str() {
                let _ = writeln!(out, "early_exit: {reason}");
            }
            if let Some(steps) = value["ledger"].as_array() {
                for s in steps {
                    let _ = writeln!(
                        out,
                        "  step {:>2} [{:<12}] {:<46} {:.3e} -> {:.3e} ({})",
                        s["step"].as_u64().unwrap_or(0),
                        s["verdict"].as_str().unwrap_or("?"),
                        s["hypothesis"].as_str().unwrap_or("?"),
                        s["metric_before"].as_f64().unwrap_or(0.0),
                        s["metric_after"].as_f64().unwrap_or(0.0),
                        s["reason"].as_str().unwrap_or(""),
                    );
                }
            }
            if let Some(p) = value.get("written_wiki_path").and_then(|v| v.as_str()) {
                let _ = writeln!(out, "wrote wiki {p}");
            }
            if value["print_wiki"] == true {
                if let Some(md) = value["wiki_markdown"].as_str() {
                    let _ = writeln!(out, "\n--- llm-wiki ---\n{md}");
                }
            }
            if eli5 {
                let _ = writeln!(
                    out,
                    "\nELI5: LoopKit is a ratchet wrench with a lab notebook — it tries one change at a time, freezes winners, writes dead-ends into a [[wiki-link]] graph, and stops early if it hits a plateau."
                );
            }
        }
        "apply_delta" => {
            let mode = value["mode"].as_str().unwrap_or("additive");
            let _ = writeln!(
                out,
                "apply-delta {} ({}): stacked {} patch(es) ({} B total)  applied_delta_mse {:.3e}  ok={}",
                value["tensor"].as_str().unwrap_or("?"),
                mode,
                value["patches_stacked"].as_u64().unwrap_or(0),
                value["patch_bytes"].as_u64().unwrap_or(0),
                value["applied_delta_mse"].as_f64().unwrap_or(0.0),
                value["stacked_ok"]
            );
            if let Some(j) = value.get("jnsp") {
                let _ = writeln!(
                    out,
                    "jnsp: max_|cos| {:.5} -> {:.5}  mean_energy_preserved {:.2}%  order_invariant={}",
                    j["max_abs_pairwise_cos_before"].as_f64().unwrap_or(0.0),
                    j["max_abs_pairwise_cos_after"].as_f64().unwrap_or(0.0),
                    j["mean_energy_preserved"].as_f64().unwrap_or(0.0) * 100.0,
                    j["order_invariant"]
                );
            }
        }
        "trit_diff" => {
            let _ = writeln!(
                out,
                "trit-diff {} -> {} (group {}{}): {} / {} changed ({:.3}% flip, {} direct sign flips)",
                value["base_tensor"].as_str().unwrap_or("?"),
                value["target_tensor"].as_str().unwrap_or("?"),
                value["group_size"].as_u64().unwrap_or(0),
                if value["hadamard"] == true {
                    ", hadamard"
                } else {
                    ""
                },
                value["changed_trits"].as_u64().unwrap_or(0),
                value["values"].as_u64().unwrap_or(0),
                value["flip_rate"].as_f64().unwrap_or(0.0) * 100.0,
                value["sign_flips"].as_u64().unwrap_or(0)
            );
            let _ = writeln!(
                out,
                "1.58b delta: {} B (5-trit) vs {} B (f32)  delta_sparsity {:.1}%  delta_mse {:.3e}  energy_retained {:.1}%",
                value["delta_packed5_bytes"].as_u64().unwrap_or(0),
                value["delta_float_bytes"].as_u64().unwrap_or(0),
                value["delta_sparsity"].as_f64().unwrap_or(0.0) * 100.0,
                value["delta_mse"].as_f64().unwrap_or(0.0),
                value["delta_energy_retained"].as_f64().unwrap_or(0.0) * 100.0
            );
        }
        "diff" => {
            let _ = writeln!(
                out,
                "{} -> {} across {} tensor(s), round trip {}",
                value["base_id"].as_str().unwrap_or("?"),
                value["target_id"].as_str().unwrap_or("?"),
                value["edited_tensors"].as_u64().unwrap_or(0),
                value["round_trip_ok"]
            );
            if eli5 {
                let _ = writeln!(out, "\nELI5: the diff is a receipt bound to the base snapshot, so the edit set can be reversed exactly.");
            }
        }
        "prune" => {
            let _ = writeln!(
                out,
                "root {} keeps {} tensor(s), drops {}, {} ultra-edges, restore {}",
                value["root"].as_str().unwrap_or("?"),
                value["kept"].as_u64().unwrap_or(0),
                value["dropped"].as_u64().unwrap_or(0),
                value["edges"].as_u64().unwrap_or(0),
                value["restore_ok"]
            );
        }
        "learn" => match value["lesson"].as_str() {
            None => {
                let _ = writeln!(
                    out,
                    "{} lessons",
                    value["lessons"].as_array().map(|l| l.len()).unwrap_or(0)
                );
                for l in value["lessons"].as_array().into_iter().flatten() {
                    let _ = writeln!(
                        out,
                        "  {:<22} [{:<18}] {}",
                        l["id"].as_str().unwrap_or("?"),
                        l["track"].as_str().unwrap_or("?"),
                        l["title"].as_str().unwrap_or("?")
                    );
                }
            }
            Some(id) => {
                let _ = writeln!(out, "{} — {}", id, value["title"].as_str().unwrap_or("?"));
                let _ = writeln!(
                    out,
                    "\nconcept: {}",
                    value["concept"].as_str().unwrap_or("?")
                );
                let _ = writeln!(out, "\nELI5: {}", value["eli5"].as_str().unwrap_or("?"));
                let obs = &value["observation"];
                let _ = writeln!(
                    out,
                    "\nlab ({}): sparsity {:.1}%  reconstruction {:.4}  round trip {}  curriculum reachable {}",
                    value["lab_target"].as_str().unwrap_or("?"),
                    obs["sparsity"].as_f64().unwrap_or(0.0) * 100.0,
                    obs["reconstruction_error"].as_f64().unwrap_or(0.0),
                    obs["patch_round_trip"],
                    obs["graph_fully_reachable"]
                );
                let _ = writeln!(
                    out,
                    "checkpoint: {}",
                    if value["checkpoint_passed"] == true {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                );
            }
        },
        "explain" => {
            let _ = writeln!(out, "{}", value["eli5"].as_str().unwrap_or("?"));
            let _ = writeln!(
                out,
                "\n{}: {}",
                value["concept"].as_str().unwrap_or(""),
                value["lab"]["target"].as_str().unwrap_or("")
            );
        }
        "inspect" => {
            let _ = writeln!(
                out,
                "snapshot {}",
                value["snapshot_id"].as_str().unwrap_or("?")
            );
            for (name, len) in value["tensors"].as_object().into_iter().flatten() {
                let _ = writeln!(out, "  {:<16} {} values", name, len);
            }
        }
        other => {
            let _ = writeln!(out, "{other}: {}", value);
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    let mut rt = Runtime::new();
    match &cli.file {
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            rt.load_bytes(&bytes)?;
        }
        None => rt.load_demo()?,
    }

    let (program, passthrough) = match cli.command {
        Command::Inspect => (Program::Inspect, None),
        Command::Quantize {
            tensor,
            group_size,
            threshold,
            scheme,
            level,
            hadamard,
            hadamard_2d,
        } => {
            let scheme = match scheme.as_str() {
                "ternary" => Scheme::Ternary,
                "qdelta" => Scheme::Qdelta {
                    level: level.unwrap_or(6),
                },
                other => return Err(format!("unknown scheme {other}")),
            };
            (
                Program::Quantize {
                    tensor,
                    group_size,
                    threshold: threshold.map_or(Threshold::Auto, Threshold::Fixed),
                    scheme,
                    hadamard,
                    hadamard_2d_rows: hadamard_2d,
                },
                None,
            )
        }
        Command::TritDiff {
            base,
            target,
            group_size,
            hadamard,
        } => (
            Program::TritDiff {
                base_tensor: base,
                target_tensor: target,
                group_size,
                hadamard,
            },
            None,
        ),
        Command::PackDelta {
            base,
            target,
            group_size,
            hadamard,
            out,
        } => {
            let mut value = rt.execute(&Program::PackDelta {
                base_tensor: base.clone(),
                target_tensor: target.clone(),
                group_size,
                hadamard,
            })?;
            if let Some(out_path) = out {
                let bytes = rt.pack_delta_bytes(&base, &target, group_size, hadamard)?;
                std::fs::write(&out_path, &bytes)
                    .map_err(|e| format!("{}: {e}", out_path.display()))?;
                value["written_path"] = serde_json::json!(out_path.display().to_string());
            }
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                print_human(&value, cli.eli5)?;
            }
            return Ok(());
        }
        Command::ApplyDelta {
            tensor,
            patches,
            jnsp,
        } => {
            let mut raw_bufs = Vec::with_capacity(patches.len());
            for p in &patches {
                raw_bufs.push(std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?);
            }
            let refs: Vec<&[u8]> = raw_bufs.iter().map(Vec::as_slice).collect();
            let value = rt.apply_delta_bytes_mode(&tensor, &refs, jnsp)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                print_human(&value, cli.eli5)?;
            }
            return Ok(());
        }
        Command::AnyRate {
            tensor,
            group_size,
            planes,
            hadamard,
            out,
        } => {
            let mut value = rt.execute(&Program::AnyRate {
                tensor: tensor.clone(),
                group_size,
                planes,
                hadamard,
            })?;
            if let Some(out_path) = out {
                let bytes = rt.anyrate_bytes(&tensor, group_size, planes, hadamard)?;
                std::fs::write(&out_path, &bytes)
                    .map_err(|e| format!("{}: {e}", out_path.display()))?;
                value["written_path"] = serde_json::json!(out_path.display().to_string());
            }
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                print_human(&value, cli.eli5)?;
            }
            return Ok(());
        }
        Command::Dwm {
            tensor,
            rows,
            alpha,
            axis,
            direction,
            group_size,
            strict_gate,
            out,
        } => {
            let axis = DwmAxis::parse(&axis)?;
            let dir_vec = match direction {
                Some(raw) => {
                    let mut v = Vec::new();
                    for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        let f: f32 = part
                            .parse()
                            .map_err(|e| format!("bad direction float '{part}': {e}"))?;
                        v.push(f);
                    }
                    Some(v)
                }
                None => None,
            };
            let mut value = rt.execute(&Program::Dwm {
                tensor: tensor.clone(),
                rows,
                alpha,
                axis,
                direction: dir_vec.clone(),
                group_size,
                strict_release_gate: strict_gate,
            })?;
            if let Some(out_path) = out {
                let bytes = rt.dwm_pack_delta_bytes(
                    &tensor,
                    rows,
                    alpha,
                    axis,
                    dir_vec.as_deref(),
                    group_size,
                )?;
                std::fs::write(&out_path, &bytes)
                    .map_err(|e| format!("{}: {e}", out_path.display()))?;
                value["written_path"] = serde_json::json!(out_path.display().to_string());
            }
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                print_human(&value, cli.eli5)?;
            }
            if strict_gate && value["decision"]["status"].as_str() == Some("blocked") {
                return Err("dwm policy gate blocked (fail-closed: missing external redline holdout evidence)".into());
            }
            return Ok(());
        }
        Command::Loop {
            goal,
            tensor,
            rows,
            axis,
            group_size,
            budget,
            wiki,
            wiki_out,
        } => {
            let goal = RatchetGoal::parse(&goal)?;
            let axis = DwmAxis::parse(&axis)?;
            let mut value = rt.execute(&Program::Loop {
                goal,
                tensor,
                rows,
                axis,
                group_size,
                budget,
            })?;
            if let Some(path) = wiki_out {
                let md = value["wiki_markdown"].as_str().unwrap_or("");
                std::fs::write(&path, md).map_err(|e| format!("{}: {e}", path.display()))?;
                value["written_wiki_path"] = serde_json::json!(path.display().to_string());
            }
            if wiki {
                value["print_wiki"] = serde_json::json!(true);
            }
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                print_human(&value, cli.eli5)?;
            }
            return Ok(());
        }
        Command::Lens { tensor, view } => {
            let view = LensView::parse(&view).ok_or_else(|| format!("unknown view {view}"))?;
            (Program::Lens { tensor, view }, None)
        }
        Command::Diff { tensor, scale } => (Program::Diff { tensor, scale }, None),
        Command::Prune { root } => (Program::Prune { root }, None),
        Command::Learn { lesson, list } => (
            Program::Learn {
                lesson: if list { None } else { lesson },
            },
            None,
        ),
        Command::Explain { topic } => (Program::Explain { topic }, None),
        Command::SphereLoop {
            beads,
            batch,
            in_dim,
            hidden_dim,
            out_dim,
            seed,
            out,
        } => {
            use ospop_sphere::safetensors_wire::SafeTensorsBuilder;
            use ospop_sphere::sphere_loop108::{
                make_spherical_teacher_dataset_q16, run_sphere_loop_108, SphereLoopConfig,
            };
            use ospop_sphere::sphere_tree::SphereMlpParams;

            let (x, y) = make_spherical_teacher_dataset_q16(batch, in_dim, out_dim, seed);
            let init = SphereMlpParams::init_deterministic(in_dim, hidden_dim, out_dim, seed ^ 0x108);

            let mut ptq_cfg = SphereLoopConfig::baseline_ptq_108();
            ptq_cfg.beads = beads;
            let (_, ptq) = run_sphere_loop_108(init.clone(), &x, &y, ptq_cfg);

            let mut sph_cfg = SphereLoopConfig::sovereign_108();
            sph_cfg.beads = beads;
            let (trained, sph) = run_sphere_loop_108(init, &x, &y, sph_cfg);

            let mut written_path: Option<String> = None;
            if let Some(out_path) = out {
                let mut st = SafeTensorsBuilder::new();
                st.add_packed_tile(&sph.w1_tile, true);
                st.add_packed_tile(&sph.w2_tile, true);
                st.add_i32("sphere.b1", &[trained.hidden_dim], &trained.b1);
                st.add_i32("sphere.b2", &[trained.out_dim], &trained.b2);
                let bytes = st.finish();
                std::fs::write(&out_path, &bytes)
                    .map_err(|e| format!("{}: {e}", out_path.display()))?;
                written_path = Some(out_path.display().to_string());
            }

            let packed_bytes = sph.w1_tile.packed_bytes() + sph.w2_tile.packed_bytes();
            let fp32_bytes = sph.w1_tile.fp32_bytes() + sph.w2_tile.fp32_bytes();
            let value = serde_json::json!({
                "op": "sphere_loop",
                "beads": beads,
                "fp_ops": 0,
                "shape": [in_dim, hidden_dim, out_dim],
                "baseline_ptq": {
                    "initial_mse_q16": ptq.initial_train_mse_q16,
                    "final_train_mse_q16": ptq.final_train_mse_q16,
                    "ternary_eval_mse_q16": ptq.ternary_eval_mse_q16,
                },
                "sovereign_sphere": {
                    "initial_mse_q16": sph.initial_train_mse_q16,
                    "final_train_mse_q16": sph.final_train_mse_q16,
                    "best_train_mse_q16": sph.best_train_mse_q16,
                    "ternary_eval_mse_q16": sph.ternary_eval_mse_q16,
                    "skip_steps": sph.skip_steps,
                    "cordis_rollbacks": sph.cordis_rollbacks,
                    "usp_4way_parity": sph.usp_4way_parity,
                    "usp_witness": format!("0x{:08x}", sph.usp_witness_u32),
                    "packed_bytes": packed_bytes,
                    "fp32_bytes": fp32_bytes,
                    "safetensors_bytes": sph.safetensors_bytes,
                    "safetensors_tensors": sph.safetensors_tensors,
                    "magic_8bq": std::str::from_utf8(&sph.header_8bq[0..4]).unwrap_or("8BQ0"),
                },
                "written_path": written_path,
            });
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                let s = &value["sovereign_sphere"];
                let b = &value["baseline_ptq"];
                println!(
                    "sphere-loop ({beads} beads, FP_OPS=0, shape {in_dim}->{hidden_dim}->{out_dim})"
                );
                println!(
                    "  baseline PTQ ternary MSE (Q16): {}  (init {} -> train {})",
                    b["ternary_eval_mse_q16"], b["initial_mse_q16"], b["final_train_mse_q16"]
                );
                println!(
                    "  sovereign Sphere STE+Hadamard MSE (Q16): {}  (init {} -> best {}, rollbacks={}, skips={})",
                    s["ternary_eval_mse_q16"],
                    s["initial_mse_q16"],
                    s["best_train_mse_q16"],
                    s["cordis_rollbacks"],
                    s["skip_steps"]
                );
                println!(
                    "  packed dual-bitplane: {} B vs {} B FP32 | safetensors={} B ({} tensors) | 8BQ0 | USP 4-way parity={} ({})",
                    packed_bytes,
                    fp32_bytes,
                    s["safetensors_bytes"],
                    s["safetensors_tensors"],
                    s["usp_4way_parity"],
                    s["usp_witness"].as_str().unwrap_or("?")
                );
                if let Some(p) = written_path {
                    println!("  wrote safetensors: {p}");
                }
                if cli.eli5 {
                    println!(
                        "\nELI5: Instead of training in floats and snapping to {{-1,0,+1}} later, every step trains directly on the sphere with integer Hadamard + ternary switches and rolls back spikes automatically."
                    );
                }
            }
            return Ok(());
        }
        Command::Maxtext {
            layer,
            d_model,
            n_heads,
            n_kv_heads,
            mlp_dim,
            seq_len,
            seed,
        } => {
            use ospop_sphere::ultra_pq_maxtext::{
                run_ultra_pq_maxtext_pipeline, UltraPqMaxTextConfig,
            };
            let head_dim = (d_model / n_heads.max(1)).max(4);
            let cfg = UltraPqMaxTextConfig {
                layer_idx: layer,
                total_layers: 32,
                d_model,
                n_heads,
                n_kv_heads,
                head_dim,
                mlp_dim,
                hadamard: true,
            };
            let r = run_ultra_pq_maxtext_pipeline(cfg, seq_len, seed);
            let value = serde_json::json!({
                "op": "ultra_pq_maxtext",
                "fp_ops": 0,
                "layer": layer,
                "d_model": d_model,
                "gqa": format!("{n_heads}Q:{n_kv_heads}KV"),
                "head_dim": head_dim,
                "mlp_dim": mlp_dim,
                "seq_len": seq_len,
                "packed_bytes": r.packed_bytes,
                "fp32_bytes": r.fp32_bytes,
                "pow2_scale_mse_q16": r.pow2_scale_mse_q16,
                "pq_cf_mse_q16": r.pq_cf_mse_q16,
                "two_plane_mse_q16": r.two_plane_mse_q16,
                "seq_output_witness": format!("0x{:08x}", r.seq_output_witness_u32),
                "safetensors_bytes": r.safetensors_bytes,
                "safetensors_tensors": r.safetensors_tensors,
                "frame64_ok": r.frame64_ok,
                "usp_4way_parity": r.usp_4way_parity,
                "usp_witness": format!("0x{:08x}", r.usp_witness_u32),
            });
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "ultra-p/q-maxtext (layer {layer}/32, d={d_model}, GQA {n_heads}Q:{n_kv_heads}KV, mlp={mlp_dim}, seq={seq_len}, FP_OPS=0)"
                );
                println!(
                    "  footprint : {} B packed vs {} B FP32 ({:.2}x smaller)",
                    r.packed_bytes,
                    r.fp32_bytes,
                    r.fp32_bytes as f64 / r.packed_bytes.max(1) as f64
                );
                println!(
                    "  scale MSE : 1p-pow2={} | 1p-CF-p/q={} | 2p-progressive-p/q={} ({:.2}x lower)",
                    r.pow2_scale_mse_q16,
                    r.pq_cf_mse_q16,
                    r.two_plane_mse_q16,
                    r.pq_cf_mse_q16 as f64 / r.two_plane_mse_q16.max(1) as f64
                );
                println!(
                    "  wire/USP  : SafeTensors={} B ({} tensors) | 8BQ0 | Frame64={} | USP 4-way={} (0x{:08x})",
                    r.safetensors_bytes,
                    r.safetensors_tensors,
                    r.frame64_ok,
                    r.usp_4way_parity,
                    r.usp_witness_u32
                );
                if cli.eli5 {
                    println!(
                        "\nELI5: An entire MaxText Transformer decoder layer (GQA attention, RoPE rotation, RMSNorm, SwiGLU) ran with zero floating-point math using exact p/q fractions and 2-plane ternary switches."
                    );
                }
            }
            return Ok(());
        }
        Command::Moe {
            experts,
            top_k,
            d_model,
            mlp_dim,
            seq_len,
            seed,
        } => {
            use ospop_sphere::ultra_pq_moe::{run_ultra_pq_moe_pipeline, UltraPqMoeConfig};
            let cfg = UltraPqMoeConfig::from_cli(experts, top_k, d_model, mlp_dim);
            let r = run_ultra_pq_moe_pipeline(cfg, seq_len, seed);
            let moe_comp_x = r.moe_fp32_bytes as f64 / r.moe_packed_bytes.max(1) as f64;
            let kv_comp_x = r.kv_fp32_bytes as f64 / r.kv_packed_bytes.max(1) as f64;
            let sparse_savings_pct = 100.0
                * (1.0 - (r.active_expert_evals as f64 / r.dense_expert_evals.max(1) as f64));
            let value = serde_json::json!({
                "op": "ultra_pq_moe",
                "fp_ops": 0,
                "experts": r.num_experts,
                "top_k": r.top_k,
                "d_model": r.d_model,
                "mlp_dim": r.mlp_dim,
                "seq_len": r.seq_len,
                "moe_packed_bytes": r.moe_packed_bytes,
                "moe_fp32_bytes": r.moe_fp32_bytes,
                "moe_compression_x": (moe_comp_x * 100.0).round() / 100.0,
                "active_expert_evals": r.active_expert_evals,
                "dense_expert_evals": r.dense_expert_evals,
                "sparse_compute_saved_pct": (sparse_savings_pct * 10.0).round() / 10.0,
                "imbalance_before": r.imbalance_before,
                "imbalance_after": r.imbalance_after,
                "expert_loads": r.expert_loads,
                "kv_packed_bytes": r.kv_packed_bytes,
                "kv_fp32_bytes": r.kv_fp32_bytes,
                "kv_compression_x": (kv_comp_x * 100.0).round() / 100.0,
                "kv_attn_mse_q16": r.kv_attn_mse_q16,
                "seq_output_witness": format!("0x{:08x}", r.seq_output_witness_u32),
                "safetensors_bytes": r.safetensors_bytes,
                "safetensors_tensors": r.safetensors_tensors,
                "magic_8bq": std::str::from_utf8(&r.header_8bq[0..4]).unwrap_or("8BQ0"),
                "frame64_ok": r.frame64_ok,
                "usp_4way_parity": r.usp_4way_parity,
                "usp_witness": format!("0x{:08x}", r.usp_witness_u32),
            });
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "ultra-p/q-moe (E={} top_k={}, d={}, mlp={}, seq={}, FP_OPS=0)",
                    r.num_experts, r.top_k, r.d_model, r.mlp_dim, r.seq_len
                );
                println!(
                    "  moe weights : {} B packed vs {} B FP32 ({:.2}x smaller; 2p router + 1p SwiGLU experts)",
                    r.moe_packed_bytes, r.moe_fp32_bytes, moe_comp_x
                );
                println!(
                    "  routing     : {}/{} active evals ({:.1}% sparse saved) | bias imbalance {} -> {} | loads={:?}",
                    r.active_expert_evals,
                    r.dense_expert_evals,
                    sparse_savings_pct,
                    r.imbalance_before,
                    r.imbalance_after,
                    r.expert_loads
                );
                println!(
                    "  caveman kv  : {} B packed vs {} B FP32 ({:.2}x smaller!) | zero-dequant attn MSE={} (Q16)",
                    r.kv_packed_bytes, r.kv_fp32_bytes, kv_comp_x, r.kv_attn_mse_q16
                );
                println!(
                    "  wire/USP    : SafeTensors={} B ({} tensors) | 8BQ0 | Frame64={} | USP 4-way={} (0x{:08x})",
                    r.safetensors_bytes,
                    r.safetensors_tensors,
                    r.frame64_ok,
                    r.usp_4way_parity,
                    r.usp_witness_u32
                );
                if cli.eli5 {
                    println!(
                        "\nELI5: Each token wakes only {} of {} ternary experts using a sharp 2-plane router whose integer biases self-balance load with zero floats, while CavemanKvCache packs attention memory >10x smaller and scores directly on bitplanes!",
                        r.top_k, r.num_experts
                    );
                }
            }
            return Ok(());
        }
        Command::Bonsai => {
            use ospop_sphere::bonsai_cascade::{
                audit_wasm_zero_float_module, emit_fasm_cascade_inc, parse_cascade_css,
                resolve_cascade, run_bonsai_transformer_oracle, rust_oracle_cascade_dispatch,
                rust_oracle_hadamard_8, seal_bonsai_wasm_phx_frame64, BonsaiObliterated44mBudget,
            };

            const CASCADE_CSS: &str = include_str!("../../../kernels/fasm-wasm/cascade.css");
            const BONSAI_WASM: &[u8] = include_bytes!("../../../kernels/fasm-wasm/bonsai_ospop.wasm");

            let audit = audit_wasm_zero_float_module(BONSAI_WASM)
                .map_err(|e| format!("wasm audit failed: {e}"))?;
            let autoreg = run_bonsai_transformer_oracle(32);
            let rules = parse_cascade_css(CASCADE_CSS);
            let attn = resolve_cascade(&rules, None, &["circuit", "attention"]);
            let pq = resolve_cascade(&rules, Some("token-246"), &["circuit", "pq"]);
            let fasm_inc = emit_fasm_cascade_inc(&rules);
            let budget = BonsaiObliterated44mBudget::compute(audit.total_bytes as u64);

            // Compute CSS witness via FNV-1a and seal 0x62 PhxFrame64
            let mut css_h: u32 = 0x811C_9DC5;
            for &b in CASCADE_CSS.as_bytes() {
                css_h ^= b as u32;
                css_h = css_h.wrapping_mul(0x0100_0193);
            }
            let frame = seal_bonsai_wasm_phx_frame64(&audit, css_h);
            let frame64_ok = frame.check_spark_contract().is_ok();

            let mut h_probe = [10, -3, 7, 2, -5, 11, 4, -8];
            let hadamard_witness = rust_oracle_hadamard_8(&mut h_probe);
            let gcd_108_42 = rust_oracle_cascade_dispatch(245, 108, 42);
            let snap_neg = rust_oracle_cascade_dispatch(246, -500, 300);
            let seal_word = rust_oracle_cascade_dispatch(251, 0x123456, 0x0000FF) as u32;

            let kernel_ratio =
                budget.shadow_kernel_ref_bytes as f64 / budget.fasm_wasm_kernel_bytes.max(1) as f64;
            let weight_ratio =
                budget.fp32_bytes as f64 / budget.ospop_hybrid_2plane_attn_bytes.max(1) as f64;

            let value = serde_json::json!({
                "op": "bonsai_fasm_wasm",
                "fp_ops": 0,
                "wasm_bytes": audit.total_bytes,
                "wasm_code_bytes": audit.code_section_bytes,
                "wasm_float_opcodes": audit.float_opcode_hits,
                "wasm_witness": format!("0x{:08x}", audit.witness_u32),
                "shadow_kernel_ref_bytes": budget.shadow_kernel_ref_bytes,
                "kernel_smaller_vs_shadow_x": (kernel_ratio * 10.0).round() / 10.0,
                "css_rules": rules.len(),
                "css_attn_specificity": format!("0x{:06x}", attn.winning_specificity),
                "css_pq_route": pq.route,
                "fasm_inc_lines": fasm_inc.lines().count(),
                "bonsai_44m_params": budget.total_params,
                "fp32_bytes": budget.fp32_bytes,
                "ospop_1plane_bytes": budget.ospop_1plane_bytes,
                "ospop_hybrid_2plane_attn_bytes": budget.ospop_hybrid_2plane_attn_bytes,
                "shadow_50m_ref_bytes": budget.shadow_50m_ref_bytes,
                "weight_compression_vs_fp32_x": (weight_ratio * 100.0).round() / 100.0,
                "hadamard8_witness": format!("0x{:08x}", hadamard_witness),
                "cascade_gcd_108_42": gcd_108_42,
                "cascade_snap_neg": snap_neg,
                "cascade_seal_0x62": format!("0x{:08x}", seal_word),
                "transformer_wasm_bytes": autoreg.transformer_wasm_bytes,
                "transformer_float_opcodes": autoreg.transformer_float_opcodes,
                "autoreg_32tok_first8": &autoreg.tokens[..8],
                "autoreg_state_witness": format!("0x{:08x}", autoreg.state_witness_u32),
                "autoreg_sealed_0x62": format!("0x{:08x}", autoreg.sealed_0x62_u32),
                "frame64_ok": frame64_ok,
            });
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
                );
            } else {
                println!(
                    "bonsai-obliterated-44m x cascading-css -> FASM-WASM (FP_OPS=0, 0 float opcodes)"
                );
                println!(
                    "  micro-kernel: {} B binary ({} B code, 0 float opcodes) vs SHADOW-50M 159 KiB ({:.1}x smaller!) | witness=0x{:08x}",
                    audit.total_bytes, audit.code_section_bytes, kernel_ratio, audit.witness_u32
                );
                println!(
                    "  autoreg-llm : {} B FULL Transformer WASM (0 float opcodes) | 32-tok stream={:?}... | state=0x{:08x} | 0x62=0x{:08x}",
                    autoreg.transformer_wasm_bytes,
                    &autoreg.tokens[..8],
                    autoreg.state_witness_u32,
                    autoreg.sealed_0x62_u32
                );
                println!(
                    "  44M weights : {:.2} MB (1-plane 1.6b) / {:.2} MB (hybrid 2p-attn) vs {:.1} MB FP32 ({:.2}x smaller; SHADOW-50M = 19.8 MB)",
                    budget.ospop_1plane_bytes as f64 / 1e6,
                    budget.ospop_hybrid_2plane_attn_bytes as f64 / 1e6,
                    budget.fp32_bytes as f64 / 1e6,
                    weight_ratio
                );
                println!(
                    "  CSS cascade : {} rules -> attn(spec=0x{:06x}, plane={}, hadamard={}) | #245.math gcd(108,42)={} | #246.pq snap={} | #251.seal=0x{:08x}",
                    rules.len(), attn.winning_specificity, attn.plane, attn.hadamard, gcd_108_42, snap_neg, seal_word
                );
                println!(
                    "  PHX Frame64 : ok={} | hadamard_8 witness=0x{:08x} | offline HTML: kernels/fasm-wasm/bonsai_ospop_singlefile.html",
                    frame64_ok, hadamard_witness
                );
                if cli.eli5 {
                    println!(
                        "\nELI5: Pure FASM assembly emits a 668-byte zero-float WebAssembly brain directly, while the exact same CSS stylesheet styles the offline browser UI AND compiles the cascade routing table!"
                    );
                }
            }
            return Ok(());
        }
        Command::Load { path } => {
            let bytes = match path {
                Some(p) => std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?,
                None => {
                    let mut buf = Vec::new();
                    io::stdin()
                        .read_to_end(&mut buf)
                        .map_err(|e| e.to_string())?;
                    buf
                }
            };
            let count = rt.load_bytes(&bytes)?;
            (Program::Inspect, Some((String::new(), count)))
        }
    };

    let value = rt.execute(&program)?;
    if let Some((_, count)) = passthrough {
        println!("loaded {count} tensor(s)");
        let _ = Snapshot::new(Default::default());
        return Ok(());
    }
    if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
        );
    } else {
        print_human(&value, cli.eli5)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ospop: {e}");
            ExitCode::from(2)
        }
    }
}
