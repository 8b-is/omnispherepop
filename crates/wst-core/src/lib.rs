#![no_std]
#![forbid(unsafe_code)]
#![deny(clippy::float_arithmetic)]

extern crate alloc;

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use phx_usp::{fnv1a_u32, PhxDispatchReceipt, PhxFrame64};

pub mod rl;
pub use rl::WstPolicy;

pub const Q16_ONE: i32 = 65_536;
pub const FEAT_DIM: usize = 16;

pub type NodeId = u64;
pub type EdgeId = u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SchemeTag {
    Ternary,
    Qdelta(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HadamardTag {
    None,
    OneD,
    TwoD(u8), // log2(rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AxisTag {
    Input,
    Output,
}

/// Compact hashable RL arm descriptor mapped 1-to-1 to `ospop_runtime::Program` & `PhxFrame64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ActionTag {
    Quantize {
        group_log2: u8,
        scheme: SchemeTag,
        hadamard: HadamardTag,
    },
    AnyRate {
        group_log2: u8,
        planes: u8,
        hadamard: bool,
    },
    Dwm {
        alpha_q8: u8,
        axis: AxisTag,
    },
    UnboundPooReset,
    NoOp,
}

impl ActionTag {
    /// Deterministic 32-bit compact encoding embedded in `PhxFrame64` bytes `[8..12]`.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        match self {
            Self::Quantize {
                group_log2,
                scheme,
                hadamard,
            } => {
                let s = match scheme {
                    SchemeTag::Ternary => 0u32,
                    SchemeTag::Qdelta(l) => 1u32 | ((l as u32) << 4),
                };
                let h = match hadamard {
                    HadamardTag::None => 0u32,
                    HadamardTag::OneD => 1u32,
                    HadamardTag::TwoD(r) => 2u32 | ((r as u32) << 4),
                };
                0x1000_0000 | ((group_log2 as u32) << 16) | (s << 8) | h
            }
            Self::AnyRate {
                group_log2,
                planes,
                hadamard,
            } => {
                0x1800_0000
                    | ((group_log2 as u32) << 16)
                    | ((planes as u32) << 8)
                    | (hadamard as u32)
            }
            Self::Dwm { alpha_q8, axis } => {
                let ax = match axis {
                    AxisTag::Input => 0u32,
                    AxisTag::Output => 1u32,
                };
                0x2000_0000 | ((alpha_q8 as u32) << 8) | ax
            }
            Self::UnboundPooReset => 0xFB00_00FB, // Sentinel 251 (0xFB)
            Self::NoOp => 0,
        }
    }
}

/// Fixed-size zero-float Q16 feature vector (`[i32; 16]`, zero `unsafe`!).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NodeFeaturesQ16 {
    pub vals: [i32; FEAT_DIM],
}

/// Multi-objective Q16 reward vector (`65536 = 1.0`, zero floats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewardQ16 {
    pub fidelity_q16: i32,
    pub compression_q16: i32,
    pub replay_q16: i32,
    pub stability_q16: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RewardWeightsQ16 {
    pub fidelity_q16: i32,
    pub compression_q16: i32,
    pub replay_q16: i32,
    pub stability_q16: i32,
}

impl Default for RewardWeightsQ16 {
    fn default() -> Self {
        Self {
            fidelity_q16: 39_322,    // 0.60
            compression_q16: 13_107, // 0.20
            replay_q16: 6_554,       // 0.10
            stability_q16: 6_554,    // 0.10
        }
    }
}

impl RewardQ16 {
    #[inline]
    #[must_use]
    pub const fn scalar_q16(self, w: RewardWeightsQ16) -> i32 {
        let s: i64 = (self.fidelity_q16 as i64) * (w.fidelity_q16 as i64)
            + (self.compression_q16 as i64) * (w.compression_q16 as i64)
            + (self.replay_q16 as i64) * (w.replay_q16 as i64)
            + (self.stability_q16 as i64) * (w.stability_q16 as i64);
        (s >> 16) as i32
    }
}

#[derive(Clone, Debug)]
pub struct WNode {
    pub id: NodeId,
    pub digest: [u8; 32],
    pub t: u64,
    pub features: NodeFeaturesQ16,
}

/// A transition in Weight-Space-Time carrying the exact 64B `PhxFrame64` + witness + `PhxDispatchReceipt`.
#[derive(Clone, Debug)]
pub struct WEdge {
    pub id: EdgeId,
    pub from: NodeId,
    pub to: NodeId,
    pub action: ActionTag,
    pub frame: PhxFrame64,
    pub witness: u32,
    pub receipt: PhxDispatchReceipt,
    pub reward: RewardQ16,
    pub visits: u32,
}

#[must_use]
pub fn node_id_from_digest(digest: &[u8; 32]) -> NodeId {
    u64::from_le_bytes([
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
    ])
}

#[must_use]
pub fn edge_hash(from: NodeId, action: ActionTag, to: NodeId) -> EdgeId {
    let mut buf = [0u8; 20];
    buf[0..8].copy_from_slice(&from.to_le_bytes());
    buf[8..12].copy_from_slice(&action.to_u32().to_le_bytes());
    buf[12..20].copy_from_slice(&to.to_le_bytes());
    let lo = fnv1a_u32(&buf) as u64;
    let hi = fnv1a_u32(&buf[4..20]) as u64;
    (hi << 32) | lo
}

/// Append-only Weight-Space-Time UltraGraph (`#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`).
#[derive(Default)]
pub struct UltraGraph {
    nodes: BTreeMap<NodeId, WNode>,
    edges: BTreeMap<EdgeId, WEdge>,
    out: BTreeMap<NodeId, Vec<EdgeId>>,
    by_tensor: BTreeMap<[u8; 32], Vec<NodeId>>,
}

impl UltraGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn insert_node(&mut self, node: WNode) -> NodeId {
        let id = node.id;
        self.by_tensor.entry(node.digest).or_default().push(id);
        self.nodes.entry(id).or_insert(node);
        id
    }

    /// O(deg) Edge Teleportation lookup: if `(from, action)` was already executed (`visits >= 1`),
    /// return the cached edge so GNTS skips re-execution deterministically!
    #[must_use]
    pub fn find_teleport_edge(&self, from: NodeId, action: ActionTag) -> Option<&WEdge> {
        self.outgoing(from)
            .find(|e| e.action == action && e.visits >= 1)
    }

    /// Increment `visits` on an existing teleported edge without re-allocating.
    pub fn bump_teleport_visit(&mut self, edge_id: EdgeId) -> Option<RewardQ16> {
        if let Some(e) = self.edges.get_mut(&edge_id) {
            e.visits = e.visits.saturating_add(1);
            return Some(e.reward);
        }
        None
    }

    /// Record a new or repeated WST transition with exponential moving average in Q16 (`9/10` + `1/10`).
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        from: NodeId,
        to: NodeId,
        action: ActionTag,
        frame: PhxFrame64,
        witness: u32,
        receipt: PhxDispatchReceipt,
        reward: RewardQ16,
    ) -> EdgeId {
        let id = edge_hash(from, action, to);
        if let Some(e) = self.edges.get_mut(&id) {
            e.visits = e.visits.saturating_add(1);
            e.reward.fidelity_q16 = (e.reward.fidelity_q16 * 9 + reward.fidelity_q16) / 10;
            e.reward.compression_q16 = (e.reward.compression_q16 * 9 + reward.compression_q16) / 10;
            e.reward.replay_q16 = (e.reward.replay_q16 * 9 + reward.replay_q16) / 10;
            e.reward.stability_q16 = (e.reward.stability_q16 * 9 + reward.stability_q16) / 10;
            return id;
        }
        self.out.entry(from).or_default().push(id);
        self.edges.insert(
            id,
            WEdge {
                id,
                from,
                to,
                action,
                frame,
                witness,
                receipt,
                reward,
                visits: 1,
            },
        );
        id
    }

    pub fn outgoing(&self, node: NodeId) -> impl Iterator<Item = &WEdge> {
        self.out
            .get(&node)
            .into_iter()
            .flatten()
            .filter_map(|e| self.edges.get(e))
    }

    /// Depth-`k` subgraph feature embedding (mean Q16 vector over visited neighborhood).
    #[must_use]
    pub fn embed_q16(&self, node: NodeId, depth: u8) -> [i32; FEAT_DIM] {
        let mut acc = [0i64; FEAT_DIM];
        let mut count = 0i64;
        let mut frontier = vec![node];

        for _ in 0..depth {
            let mut next = Vec::new();
            for id in frontier.drain(..) {
                if let Some(nd) = self.nodes.get(&id) {
                    let mut i = 0;
                    while i < FEAT_DIM {
                        acc[i] = acc[i].saturating_add(nd.features.vals[i] as i64);
                        i += 1;
                    }
                    count += 1;
                }
                for e in self.outgoing(id) {
                    if e.visits >= 2 {
                        next.push(e.to);
                    }
                }
            }
            frontier = next;
            if frontier.is_empty() {
                break;
            }
        }

        let mut out = [0i32; FEAT_DIM];
        if count > 0 {
            let mut i = 0;
            while i < FEAT_DIM {
                out[i] = (acc[i] / count) as i32;
                i += 1;
            }
        }
        out
    }
}
