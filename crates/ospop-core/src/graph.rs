use std::collections::{HashMap, HashSet, VecDeque};

/// Hyperedge: fires (adds `targets` to the reached set) iff
/// every vertex in `sources` is already reached.
/// Sources/targets are sorted & deduped dense `u32` vertex IDs.
#[derive(Debug, Clone)]
struct Edge {
    sources: Box<[u32]>,
    targets: Box<[u32]>,
}

/// Directed hypergraph, string-labelled.
///
/// Vertex names are interned once to dense `u32` indices; the
/// `vertex_names` vector is kept sorted so that a `u32`-sorted
/// result equals a `String`-sorted result (preserving the original
/// `BTreeSet`-ordered output contract).
#[derive(Debug, Clone)]
pub struct Graph {
    vertex_names: Vec<String>, // sorted; index == vertex ID
    vertex_ids: HashMap<String, u32>,
    edges: Vec<Edge>,          // indexed by edge ID
    edge_ids: HashSet<String>, // duplicate-ID detection
    /// `source_index[v]` = edge indices whose `sources` contains `v`.
    source_index: Vec<Vec<u32>>,
}

/// Reusable scratch buffers for repeated `reachable` calls on large graphs.
#[derive(Debug, Default, Clone)]
pub struct ReachScratch {
    counts: Vec<u32>,
    reached: Vec<bool>,
    worklist: VecDeque<u32>,
    result: Vec<u32>,
}

impl ReachScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Graph {
    pub fn new(vertices: impl IntoIterator<Item = String>) -> Self {
        let mut vertex_names: Vec<String> = vertices.into_iter().collect();
        vertex_names.sort_unstable();
        vertex_names.dedup();
        let vertex_ids: HashMap<String, u32> = vertex_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i as u32))
            .collect();
        let n = vertex_names.len();
        Self {
            vertex_names,
            vertex_ids,
            edges: Vec::new(),
            edge_ids: HashSet::new(),
            source_index: vec![Vec::new(); n],
        }
    }

    pub fn add_edge(
        &mut self,
        id: String,
        sources: Vec<String>,
        targets: Vec<String>,
        recurrent: bool,
    ) -> Result<(), String> {
        if id.is_empty() || self.edge_ids.contains(&id) {
            return Err("empty or duplicate edge ID".into());
        }
        if sources.is_empty() || targets.is_empty() {
            return Err("empty endpoint set".into());
        }

        // Intern + dedup + sort -> cache-friendly sorted u32 slices.
        let mut src = Vec::<u32>::with_capacity(sources.len());
        for s in &sources {
            let v = self
                .vertex_ids
                .get(s)
                .copied()
                .ok_or_else(|| format!("dangling endpoint: {s}"))?;
            src.push(v);
        }
        src.sort_unstable();
        src.dedup();

        let mut tgt = Vec::<u32>::with_capacity(targets.len());
        for t in &targets {
            let v = self
                .vertex_ids
                .get(t)
                .copied()
                .ok_or_else(|| format!("dangling endpoint: {t}"))?;
            tgt.push(v);
        }
        tgt.sort_unstable();
        tgt.dedup();

        if src.is_empty() || tgt.is_empty() {
            return Err("empty endpoint set".into());
        }
        // O(|s|+|t|) two-pointer disjointness — no hash-set allocation.
        if !recurrent && !is_disjoint(&src, &tgt) {
            return Err("overlap requires recurrent edge".into());
        }

        let edge_id = u32::try_from(self.edges.len()).map_err(|_| "edge count exceeds u32::MAX")?;
        for &v in &src {
            self.source_index[v as usize].push(edge_id);
        }
        self.edges.push(Edge {
            sources: src.into_boxed_slice(),
            targets: tgt.into_boxed_slice(),
        });
        self.edge_ids.insert(id);
        Ok(())
    }

    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Least fixed point: an edge fires only when **all** its sources are reached.
    ///
    /// Single-pass worklist algorithm — each vertex is pushed at most once and each
    /// `(source, edge)` incidence is incremented at most once, so total work is
    /// `O(V + Σ|sources| + Σ|targets|)`.
    pub fn reachable(&self, start: &str) -> Result<Vec<String>, String> {
        let mut scratch = ReachScratch::new();
        self.reachable_with(start, &mut scratch)
    }

    /// Same as [`Self::reachable`], but reuses caller-provided buffers.
    pub fn reachable_with(
        &self,
        start: &str,
        scratch: &mut ReachScratch,
    ) -> Result<Vec<String>, String> {
        let start_id = *self.vertex_ids.get(start).ok_or("unknown vertex")?;

        let n = self.vertex_names.len();
        let m = self.edges.len();

        scratch.counts.clear();
        scratch.counts.resize(m, 0);
        scratch.reached.clear();
        scratch.reached.resize(n, false);
        scratch.worklist.clear();
        scratch.result.clear();

        scratch.reached[start_id as usize] = true;
        scratch.worklist.push_back(start_id);
        scratch.result.push(start_id);

        while let Some(v) = scratch.worklist.pop_front() {
            for &e in &self.source_index[v as usize] {
                let edge = &self.edges[e as usize];
                let c = &mut scratch.counts[e as usize];
                *c += 1;
                // Fires exactly once: as soon as the *last* source is popped.
                if *c == edge.sources.len() as u32 {
                    for &t in &edge.targets {
                        if !scratch.reached[t as usize] {
                            scratch.reached[t as usize] = true;
                            scratch.worklist.push_back(t);
                            scratch.result.push(t);
                        }
                    }
                }
            }
        }

        // `vertex_names` is sorted -> `u32` sort == `String` sort (same order as `BTreeSet`).
        scratch.result.sort_unstable();
        Ok(scratch
            .result
            .iter()
            .map(|&id| self.vertex_names[id as usize].clone())
            .collect())
    }
}

/// Two-pointer disjointness on sorted slices. `O(|a| + |b|)`.
#[inline]
fn is_disjoint(a: &[u32], b: &[u32]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return false,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_scratch_reuses_buffers_and_preserves_lex_order() {
        let mut g = Graph::new(["z", "m", "a", "b"].into_iter().map(str::to_owned));
        g.add_edge("e1".into(), vec!["z".into()], vec!["b".into()], false)
            .unwrap();
        g.add_edge(
            "e2".into(),
            vec!["z".into(), "b".into()],
            vec!["a".into()],
            false,
        )
        .unwrap();

        let mut scratch = ReachScratch::new();
        assert_eq!(
            g.reachable_with("z", &mut scratch).unwrap(),
            ["a", "b", "z"]
        );
        assert_eq!(g.reachable_with("m", &mut scratch).unwrap(), ["m"]);
        assert_eq!(
            g.reachable_with("z", &mut scratch).unwrap(),
            ["a", "b", "z"]
        );
    }
}
