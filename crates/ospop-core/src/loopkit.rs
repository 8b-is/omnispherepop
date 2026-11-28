//! `loopkit` — Karpathy Ratchet Loops (`autoresearch`) + Compounding Experiment Knowledge Graph
//! (`llm-wiki`) + Append-Only Grimoire Receipts (`llm-belie-fs`) for Weight Engineering.
//!
//! Unifies three layers in zero-unsafe Rust:
//! 1. **Ratchet Loop:** Propose -> Execute -> Verify deterministic evidence -> `KEEP` (freeze
//!    passed node, advance frontier) or `REVERT` (record dead-end, never retry same failure).
//! 2. **Hard Exits:** Strict step budget + same-result-twice plateau detector (zero cost leaks).
//! 3. **Compounding Knowledge Graph (`[[wiki-links]]`):** Every run emits a queryable DAG
//!    (`walk_lineage`) and Karpathy `llm-wiki` Markdown notes with frozen gates & dead-end memory.

use crate::{
    anyrate,
    dwm::{self, BoundDirection, DirectionAxis, DwmGatePolicy},
    hadamard, quantize,
    ternary::Trit,
    ultragraph,
};
use std::collections::BTreeSet;
use std::fmt::Write as _;

pub const LOOPKIT_SCHEMA_V1: &str = "ospop.loopkit.grimoire.v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopGoal {
    /// Autonomous Karpathy ratchet search over PTQ / Hadamard / Qdelta / Any-Rate candidates.
    Quantize,
    /// Autonomous Ablagent/DWMIP + deployed-precision ratchet search over directional strength α.
    Dwm,
}

impl LoopGoal {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "quantize" | "quantize-search" | "ptq" => Ok(Self::Quantize),
            "dwm" | "dwm-search" | "abliterate" | "believes" => Ok(Self::Dwm),
            other => Err(format!(
                "unknown loopkit goal '{other}'; expected 'quantize' or 'dwm'"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Quantize => "quantize",
            Self::Dwm => "dwm",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopVerdict {
    Keep,
    Revert,
    Blocked,
    ExitPlateau,
}

impl LoopVerdict {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "KEEP",
            Self::Revert => "REVERT",
            Self::Blocked => "BLOCKED",
            Self::ExitPlateau => "EXIT_PLATEAU",
        }
    }
}

/// One append-only entry in the Grimoire / autoresearch experiment ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct GrimoireStep {
    pub step: usize,
    pub node_id: String,
    pub parent_id: String,
    pub hypothesis: String,
    pub metric_name: String,
    pub metric_before: f64,
    pub metric_after: f64,
    pub verdict: LoopVerdict,
    pub reason: String,
    pub artifact_digest: String,
    pub frozen: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KnowledgeNode {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub metric: f64,
    pub digest: String,
    pub frozen: bool,
    pub links: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct KnowledgeEdge {
    pub from: String,
    pub to: String,
    pub relation: String,
}

/// Karpathy `llm-wiki` + Graph Engineering DAG of frozen passes & recorded dead-ends.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentGraph {
    pub nodes: Vec<KnowledgeNode>,
    pub edges: Vec<KnowledgeEdge>,
}

impl ExperimentGraph {
    /// Walk provenance lineage backward from `node_id` to the immutable baseline root.
    pub fn walk_lineage(&self, node_id: &str) -> Vec<String> {
        let mut chain = vec![node_id.to_string()];
        let mut cur = node_id.to_string();
        for _ in 0..self.nodes.len() {
            let parent = self
                .edges
                .iter()
                .find(|e| {
                    e.to == cur && (e.relation == "improved_by" || e.relation == "derived_from")
                })
                .map(|e| e.from.clone());
            match parent {
                Some(p) if !chain.contains(&p) => {
                    chain.push(p.clone());
                    cur = p;
                }
                _ => break,
            }
        }
        chain.reverse();
        chain
    }

    /// Render a Karpathy `llm-wiki` Markdown knowledge note with `[[wiki-links]]`,
    /// frozen passed frontier, and dead-end memory so future agents never repeat failed runs.
    pub fn to_markdown_wiki(&self, title: &str, best_node_id: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "# {title}\n");
        let lineage = self.walk_lineage(best_node_id);
        let _ = writeln!(
            out,
            "**Best Frozen Node:** `[[{best_node_id}]]`  \n**Lineage:** {}\n",
            lineage
                .iter()
                .map(|n| format!("[[{n}]]"))
                .collect::<Vec<_>>()
                .join(" -> ")
        );
        let _ = writeln!(out, "## Frozen Passed Nodes\n");
        for n in self.nodes.iter().filter(|n| n.frozen) {
            let _ = writeln!(
                out,
                "- [[{}]] ({}) — {} | metric `{:.6e}` | digest `{}`",
                n.id, n.kind, n.title, n.metric, n.digest
            );
        }
        let dead: Vec<&KnowledgeNode> = self
            .nodes
            .iter()
            .filter(|n| n.kind == "dead_end" || n.kind == "blocked")
            .collect();
        if !dead.is_empty() {
            let _ = writeln!(out, "\n## Dead Ends (Do Not Retry)\n");
            for n in dead {
                let _ = writeln!(
                    out,
                    "- [[{}]] ({}) — {} | metric `{:.6e}`",
                    n.id, n.kind, n.title, n.metric
                );
            }
        }
        let _ = writeln!(out, "\n## Graph Edges\n");
        for e in &self.edges {
            let _ = writeln!(out, "- `[[{}]] --({})--> [[{}]]`", e.from, e.relation, e.to);
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoopRunReport {
    pub schema_version: String,
    pub goal: LoopGoal,
    pub tensor: String,
    pub budget: usize,
    pub steps_executed: usize,
    pub kept_count: usize,
    pub reverted_count: usize,
    pub blocked_count: usize,
    pub exited_early_reason: Option<String>,
    pub best_node_id: String,
    pub best_hypothesis: String,
    pub best_metric_name: String,
    pub best_metric: f64,
    pub lineage: Vec<String>,
    pub ledger: Vec<GrimoireStep>,
    pub graph: ExperimentGraph,
    pub wiki_markdown: String,
}

fn fnv_digest(tag: &str, metric: f64) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in tag.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in &metric.to_bits().to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("grimoire:{h:016x}")
}

fn eval_single_plane_mse(
    weights: &[f32],
    group_size: usize,
    use_hadamard: bool,
    qdelta_level: Option<usize>,
) -> Result<f64, String> {
    let target = if use_hadamard {
        hadamard::fwht_blocks(weights, group_size)?
    } else {
        weights.to_vec()
    };
    let trits: Vec<Trit> = match qdelta_level {
        Some(lvl) => ultragraph::qdelta_quantize(&target, lvl)?,
        None => quantize::quantize(&target, group_size, None)?
            .into_iter()
            .flat_map(|g| g.trits().to_vec())
            .collect(),
    };
    let mut recon_rot = Vec::with_capacity(weights.len());
    for (g_idx, chunk) in trits.chunks(group_size).enumerate() {
        let slice = &target[g_idx * group_size..g_idx * group_size + chunk.len()];
        let mut abs_sum = 0.0_f64;
        let mut nz = 0usize;
        for (t, &w) in chunk.iter().zip(slice) {
            if *t != Trit::Zero {
                abs_sum += f64::from(w.abs());
                nz += 1;
            }
        }
        let scale = if nz == 0 {
            0.0_f32
        } else {
            (abs_sum / nz as f64) as f32
        };
        for t in chunk {
            recon_rot.push(match t {
                Trit::Neg => -scale,
                Trit::Zero => 0.0,
                Trit::Pos => scale,
            });
        }
    }
    let recon = if use_hadamard {
        hadamard::fwht_blocks(&recon_rot, group_size)?
    } else {
        recon_rot
    };
    let mse: f64 = weights
        .iter()
        .zip(&recon)
        .map(|(&a, &b)| f64::from(a - b).powi(2))
        .sum::<f64>()
        / weights.len() as f64;
    Ok(mse)
}

/// Autonomous **Karpathy Ratchet Loop** over quantization hypotheses (`plain`, `hadamard`,
/// `qdelta A6P-L4`, `any-rate 2-plane`, `any-rate 2-plane + hadamard`, `any-rate 3-plane + hadamard`).
///
/// Strictly keeps only lower-MSE candidates, freezes passed nodes, records dead-ends, and exits
/// early if a signature repeats twice (same-result-twice guard).
pub fn run_quantize_ratchet(
    tensor: &str,
    weights: &[f32],
    group_size: usize,
    budget: usize,
) -> Result<LoopRunReport, String> {
    if weights.is_empty() {
        return Err("loopkit requires non-empty weights".into());
    }
    let budget = budget.clamp(1, 12);

    // Baseline = plain 1-plane ternary PTQ
    let base_mse = eval_single_plane_mse(weights, group_size, false, None)?;
    let base_id = "node-0-baseline".to_string();
    let base_digest = fnv_digest("plain-1plane", base_mse);

    let mut nodes = vec![KnowledgeNode {
        id: base_id.clone(),
        kind: "baseline".into(),
        title: format!("plain 1-plane ternary (G={group_size})"),
        metric: base_mse,
        digest: base_digest,
        frozen: true,
        links: vec![],
    }];
    let mut edges = Vec::new();
    let mut ledger = Vec::new();
    let mut seen_signatures: BTreeSet<String> = BTreeSet::new();

    type QuantCandidate<'a> = (&'static str, Box<dyn Fn() -> Result<f64, String> + 'a>);
    let candidates: Vec<QuantCandidate<'_>> = vec![
        (
            "hadamard-1d-1plane (W H, 1.6 bpw)",
            Box::new(|| eval_single_plane_mse(weights, group_size, true, None)),
        ),
        (
            "qdelta-A6P-L4 (ultra-graph Q16.16, 1.6 bpw)",
            Box::new(|| eval_single_plane_mse(weights, group_size, false, Some(4))),
        ),
        (
            "any-rate-2plane-plain (3.2 bpw nested)",
            Box::new(|| {
                let enc = anyrate::encode_anyrate(tensor, weights, group_size, 2, false)?;
                let curve = anyrate::evaluate_progressive_curve(weights, &enc)?;
                Ok(curve[1].mse)
            }),
        ),
        (
            "any-rate-2plane-hadamard (3.2 bpw nested + W H)",
            Box::new(|| {
                let enc = anyrate::encode_anyrate(tensor, weights, group_size, 2, true)?;
                let curve = anyrate::evaluate_progressive_curve(weights, &enc)?;
                Ok(curve[1].mse)
            }),
        ),
        (
            "any-rate-3plane-plain (4.8 bpw nested)",
            Box::new(|| {
                let enc = anyrate::encode_anyrate(tensor, weights, group_size, 3, false)?;
                let curve = anyrate::evaluate_progressive_curve(weights, &enc)?;
                Ok(curve[2].mse)
            }),
        ),
        (
            "any-rate-3plane-hadamard (4.8 bpw nested + W H)",
            Box::new(|| {
                let enc = anyrate::encode_anyrate(tensor, weights, group_size, 3, true)?;
                let curve = anyrate::evaluate_progressive_curve(weights, &enc)?;
                Ok(curve[2].mse)
            }),
        ),
        (
            "qdelta-A6P-L6-hadamard (ultra-graph Q16.16 + W H)",
            Box::new(|| eval_single_plane_mse(weights, group_size, true, Some(6))),
        ),
    ];

    let mut best_id = base_id.clone();
    let mut best_hyp = format!("plain 1-plane ternary (G={group_size})");
    let mut best_mse = base_mse;
    let mut kept = 0usize;
    let mut reverted = 0usize;
    let mut exited_early = None;

    for (idx, (hyp, eval_fn)) in candidates.into_iter().take(budget).enumerate() {
        let step = idx + 1;
        let cand_mse = eval_fn()?;
        let sig = format!("{:.6e}", cand_mse);
        let node_id = format!("node-{step}");
        let digest = fnv_digest(hyp, cand_mse);

        if !seen_signatures.insert(sig) {
            exited_early = Some(format!(
                "same-result-twice plateau exit at step {step} (mse={cand_mse:.4e})"
            ));
            ledger.push(GrimoireStep {
                step,
                node_id: node_id.clone(),
                parent_id: best_id.clone(),
                hypothesis: hyp.into(),
                metric_name: "mse".into(),
                metric_before: best_mse,
                metric_after: cand_mse,
                verdict: LoopVerdict::ExitPlateau,
                reason: "duplicate metric signature observed twice".into(),
                artifact_digest: digest.clone(),
                frozen: false,
            });
            nodes.push(KnowledgeNode {
                id: node_id.clone(),
                kind: "dead_end".into(),
                title: hyp.into(),
                metric: cand_mse,
                digest,
                frozen: false,
                links: vec![best_id.clone()],
            });
            edges.push(KnowledgeEdge {
                from: best_id.clone(),
                to: node_id,
                relation: "reverted_dead_end".into(),
            });
            break;
        }

        if cand_mse < best_mse * 0.995 {
            kept += 1;
            let prev_best = best_id.clone();
            let prev_mse = best_mse;
            best_id = node_id.clone();
            best_hyp = hyp.into();
            best_mse = cand_mse;
            ledger.push(GrimoireStep {
                step,
                node_id: node_id.clone(),
                parent_id: prev_best.clone(),
                hypothesis: hyp.into(),
                metric_name: "mse".into(),
                metric_before: prev_mse,
                metric_after: cand_mse,
                verdict: LoopVerdict::Keep,
                reason: format!("strict MSE reduction ({:.2}x better)", prev_mse / cand_mse),
                artifact_digest: digest.clone(),
                frozen: true,
            });
            nodes.push(KnowledgeNode {
                id: node_id.clone(),
                kind: "experiment".into(),
                title: hyp.into(),
                metric: cand_mse,
                digest,
                frozen: true,
                links: vec![prev_best.clone()],
            });
            edges.push(KnowledgeEdge {
                from: prev_best,
                to: node_id,
                relation: "improved_by".into(),
            });
        } else {
            reverted += 1;
            ledger.push(GrimoireStep {
                step,
                node_id: node_id.clone(),
                parent_id: best_id.clone(),
                hypothesis: hyp.into(),
                metric_name: "mse".into(),
                metric_before: best_mse,
                metric_after: cand_mse,
                verdict: LoopVerdict::Revert,
                reason: "did not beat frozen frontier MSE".into(),
                artifact_digest: digest.clone(),
                frozen: false,
            });
            nodes.push(KnowledgeNode {
                id: node_id.clone(),
                kind: "dead_end".into(),
                title: hyp.into(),
                metric: cand_mse,
                digest,
                frozen: false,
                links: vec![best_id.clone()],
            });
            edges.push(KnowledgeEdge {
                from: best_id.clone(),
                to: node_id,
                relation: "reverted_dead_end".into(),
            });
        }
    }

    let graph = ExperimentGraph { nodes, edges };
    let lineage = graph.walk_lineage(&best_id);
    let wiki_markdown =
        graph.to_markdown_wiki(&format!("LoopKit Quantize Graph: {tensor}"), &best_id);

    Ok(LoopRunReport {
        schema_version: LOOPKIT_SCHEMA_V1.into(),
        goal: LoopGoal::Quantize,
        tensor: tensor.into(),
        budget,
        steps_executed: ledger.len(),
        kept_count: kept,
        reverted_count: reverted,
        blocked_count: 0,
        exited_early_reason: exited_early,
        best_node_id: best_id,
        best_hypothesis: best_hyp,
        best_metric_name: "mse".into(),
        best_metric: best_mse,
        lineage,
        ledger,
        graph,
        wiki_markdown,
    })
}

/// Autonomous **Evidence-First DWM Ratchet Loop** (`Ablagent/DWMIP` + `llm-belie-fs` +
/// `arXiv:2611.00665` deployed-precision audit): sweeps directional ablation strength `α`
/// to maximize verified 1.58-bit attenuation while strictly enforcing `perturbation_bound`
/// and `deployed_precision_audit` gates.
pub fn run_dwm_ratchet(
    tensor: &str,
    weights: &[f32],
    shape: [usize; 2],
    axis: DirectionAxis,
    group_size: usize,
    budget: usize,
) -> Result<LoopRunReport, String> {
    let budget = budget.clamp(1, 8);
    let dir = BoundDirection::from_dominant_singular(tensor, weights, shape, axis)?;
    let policy = DwmGatePolicy::default();

    let base_id = "node-0-baseline".to_string();
    let mut nodes = vec![KnowledgeNode {
        id: base_id.clone(),
        kind: "baseline".into(),
        title: format!("unmodified base ({})", dir.direction_digest),
        metric: 0.0,
        digest: fnv_digest("dwm-base", 0.0),
        frozen: true,
        links: vec![],
    }];
    let mut edges = Vec::new();
    let mut ledger = Vec::new();

    let alphas = [0.25_f32, 0.45, 0.60, 0.75, 0.90, 1.00, 1.15, 1.30];
    let mut best_id = base_id.clone();
    let mut best_hyp = "unmodified base".to_string();
    let mut best_atten = 0.0_f64;
    let mut kept = 0usize;
    let mut reverted = 0usize;
    let mut blocked = 0usize;

    for (idx, &alpha) in alphas.iter().take(budget).enumerate() {
        let step = idx + 1;
        let hyp = format!("dwm-{} alpha={alpha:.2}", axis.as_str());
        let node_id = format!("node-{step}");
        let (_, receipt) = dwm::execute_dwm(weights, &dir, alpha, group_size, policy)?;
        let atten_158 = receipt.post_158b_attenuation;
        let digest = receipt.candidate_digest.clone();

        if receipt.decision.status != "eligible" {
            blocked += 1;
            let failed_gates: Vec<String> = receipt
                .decision
                .gates
                .iter()
                .filter(|g| g.outcome != "PASS")
                .map(|g| format!("{}={}", g.gate, g.outcome))
                .collect();
            ledger.push(GrimoireStep {
                step,
                node_id: node_id.clone(),
                parent_id: best_id.clone(),
                hypothesis: hyp.clone(),
                metric_name: "post_158b_attenuation".into(),
                metric_before: best_atten,
                metric_after: atten_158,
                verdict: LoopVerdict::Blocked,
                reason: format!("gate blocked: {}", failed_gates.join(", ")),
                artifact_digest: digest.clone(),
                frozen: false,
            });
            nodes.push(KnowledgeNode {
                id: node_id.clone(),
                kind: "blocked".into(),
                title: hyp,
                metric: atten_158,
                digest,
                frozen: false,
                links: vec![best_id.clone()],
            });
            edges.push(KnowledgeEdge {
                from: best_id.clone(),
                to: node_id,
                relation: "reverted_dead_end".into(),
            });
            continue;
        }

        if atten_158 > best_atten + 0.01 {
            kept += 1;
            let prev_id = best_id.clone();
            let prev_atten = best_atten;
            best_id = node_id.clone();
            best_hyp = hyp.clone();
            best_atten = atten_158;
            ledger.push(GrimoireStep {
                step,
                node_id: node_id.clone(),
                parent_id: prev_id.clone(),
                hypothesis: hyp.clone(),
                metric_name: "post_158b_attenuation".into(),
                metric_before: prev_atten,
                metric_after: atten_158,
                verdict: LoopVerdict::Keep,
                reason: format!(
                    "all gates PASS (drift={:.3}, rel_frob={:.3})",
                    receipt.deployed_precision_drift, receipt.rel_frobenius_delta
                ),
                artifact_digest: digest.clone(),
                frozen: true,
            });
            nodes.push(KnowledgeNode {
                id: node_id.clone(),
                kind: "experiment".into(),
                title: hyp,
                metric: atten_158,
                digest,
                frozen: true,
                links: vec![prev_id.clone()],
            });
            edges.push(KnowledgeEdge {
                from: prev_id,
                to: node_id,
                relation: "improved_by".into(),
            });
        } else {
            reverted += 1;
            ledger.push(GrimoireStep {
                step,
                node_id: node_id.clone(),
                parent_id: best_id.clone(),
                hypothesis: hyp.clone(),
                metric_name: "post_158b_attenuation".into(),
                metric_before: best_atten,
                metric_after: atten_158,
                verdict: LoopVerdict::Revert,
                reason: "no attenuation gain over frozen frontier".into(),
                artifact_digest: digest.clone(),
                frozen: false,
            });
            nodes.push(KnowledgeNode {
                id: node_id.clone(),
                kind: "dead_end".into(),
                title: hyp,
                metric: atten_158,
                digest,
                frozen: false,
                links: vec![best_id.clone()],
            });
            edges.push(KnowledgeEdge {
                from: best_id.clone(),
                to: node_id,
                relation: "reverted_dead_end".into(),
            });
        }
    }

    let graph = ExperimentGraph { nodes, edges };
    let lineage = graph.walk_lineage(&best_id);
    let wiki_markdown = graph.to_markdown_wiki(&format!("LoopKit DWM Graph: {tensor}"), &best_id);

    Ok(LoopRunReport {
        schema_version: LOOPKIT_SCHEMA_V1.into(),
        goal: LoopGoal::Dwm,
        tensor: tensor.into(),
        budget,
        steps_executed: ledger.len(),
        kept_count: kept,
        reverted_count: reverted,
        blocked_count: blocked,
        exited_early_reason: None,
        best_node_id: best_id,
        best_hypothesis: best_hyp,
        best_metric_name: "post_158b_attenuation".into(),
        best_metric: best_atten,
        lineage,
        ledger,
        graph,
        wiki_markdown,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_ratchet_improves_monotonically_and_builds_wiki_graph() {
        let weights: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.19).sin() * 0.08) + ((i as f32 * 0.43).cos() * 0.03))
            .collect();
        let rep = run_quantize_ratchet("layer.weight", &weights, 128, 6).unwrap();
        assert!(rep.kept_count >= 2);
        assert!(rep.lineage.len() >= 3);
        assert!(rep.wiki_markdown.contains("[[node-0-baseline]]"));
        assert!(rep.wiki_markdown.contains("## Frozen Passed Nodes"));
        // Verify frontier strictly improved over baseline
        let base_mse = rep.graph.nodes[0].metric;
        assert!(rep.best_metric < base_mse * 0.5);
    }

    #[test]
    fn dwm_ratchet_enforces_gates_and_records_blocked_dead_ends() {
        let weights: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.31).sin() * 0.4) + ((i % 16) as f32) * 0.03)
            .collect();
        let rep = run_dwm_ratchet(
            "layer.weight",
            &weights,
            [16, 32],
            DirectionAxis::Output,
            128,
            6,
        )
        .unwrap();
        assert_eq!(rep.steps_executed, 6);
        assert!(rep.kept_count >= 1);
        assert!(rep.best_metric > 0.25);
        assert!(rep.wiki_markdown.contains("LoopKit DWM Graph"));
    }
}
