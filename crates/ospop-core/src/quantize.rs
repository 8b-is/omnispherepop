use crate::ternary::Trit;
#[derive(Debug, Clone)]
pub struct Group {
    trits: Vec<Trit>,
    scale: f32,
}
impl Group {
    pub fn trits(&self) -> &[Trit] {
        &self.trits
    }
    pub fn scale(&self) -> f32 {
        self.scale
    }
}
/// Reference PTQ with strict thresholding and per-group mean nonzero scale.
pub fn quantize(
    weights: &[f32],
    group_size: usize,
    threshold: Option<f32>,
) -> Result<Vec<Group>, String> {
    if group_size == 0 {
        return Err("group size must be positive".into());
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("nonfinite weight".into());
    }
    if threshold.is_some_and(|t| !t.is_finite() || t < 0.) {
        return Err("invalid threshold".into());
    }
    Ok(weights
        .chunks(group_size)
        .map(|chunk| {
            let delta = threshold.map(f64::from).unwrap_or_else(|| {
                0.7 * chunk.iter().map(|w| f64::from(*w).abs()).sum::<f64>() / chunk.len() as f64
            });
            let trits: Vec<_> = chunk
                .iter()
                .map(|w| {
                    if f64::from(*w) < -delta {
                        Trit::Neg
                    } else if f64::from(*w) > delta {
                        Trit::Pos
                    } else {
                        Trit::Zero
                    }
                })
                .collect();
            let selected: Vec<_> = chunk
                .iter()
                .zip(&trits)
                .filter(|(_, t)| **t != Trit::Zero)
                .collect();
            let scale = if selected.is_empty() {
                0.
            } else {
                (selected
                    .iter()
                    .map(|(w, _)| f64::from(**w).abs())
                    .sum::<f64>()
                    / selected.len() as f64) as f32
            };
            Group { trits, scale }
        })
        .collect())
}

pub fn reconstruct(groups: &[Group]) -> Vec<f32> {
    groups
        .iter()
        .flat_map(|g| {
            g.trits.iter().map(move |t| match t {
                Trit::Neg => -g.scale,
                Trit::Zero => 0.,
                Trit::Pos => g.scale,
            })
        })
        .collect()
}

/// Fixed-order f64 reference accumulation, checked f32 output. Group scaling
/// uses multiplication; only ternary inner products use add/subtract/skip.
pub fn dot(groups: &[Group], activations: &[f32]) -> Result<f32, String> {
    let len = groups
        .iter()
        .try_fold(0usize, |n, g| n.checked_add(g.trits.len()))
        .ok_or("activation length overflow")?;
    if len != activations.len() {
        return Err("activation length mismatch".into());
    }
    if activations.iter().any(|a| !a.is_finite()) {
        return Err("nonfinite activation".into());
    }
    let mut offset = 0;
    let mut sum = 0f64;
    for group in groups {
        let mut inner = 0f64;
        for (t, a) in group.trits.iter().zip(&activations[offset..]) {
            match t {
                Trit::Neg => inner -= f64::from(*a),
                Trit::Pos => inner += f64::from(*a),
                Trit::Zero => {}
            }
        }
        sum += f64::from(group.scale) * inner;
        offset += group.trits.len();
    }
    let output = sum as f32;
    if !output.is_finite() {
        return Err("dot product overflow".into());
    }
    Ok(output)
}

/// Measured trit-transition anatomy between two quantized weight tensors (e.g. base vs RLVR/fine-tuned).
#[derive(Debug, Clone, PartialEq)]
pub struct TritFlipStats {
    pub total: usize,
    pub changed: usize,
    pub sign_flips: usize,
    pub boundary_flips: usize,
    pub flip_rate: f64,
    pub sign_flip_rate: f64,
    pub sparsity_base: f64,
    pub sparsity_target: f64,
}

/// Compare two equal-length trit slices and report exact transition statistics.
///
/// Rejects empty slices or mismatched lengths.
pub fn trit_flip_stats(base: &[Trit], target: &[Trit]) -> Result<TritFlipStats, String> {
    if base.is_empty() {
        return Err("trit_flip_stats requires non-empty trit slices".into());
    }
    if base.len() != target.len() {
        return Err(format!(
            "trit length mismatch: base={} vs target={}",
            base.len(),
            target.len()
        ));
    }
    let mut changed = 0usize;
    let mut sign_flips = 0usize;
    let mut boundary_flips = 0usize;
    let mut zeros_base = 0usize;
    let mut zeros_target = 0usize;

    for (&b, &t) in base.iter().zip(target) {
        if b == Trit::Zero {
            zeros_base += 1;
        }
        if t == Trit::Zero {
            zeros_target += 1;
        }
        if b != t {
            changed += 1;
            match (b, t) {
                (Trit::Pos, Trit::Neg) | (Trit::Neg, Trit::Pos) => sign_flips += 1,
                _ => boundary_flips += 1,
            }
        }
    }
    let total = base.len();
    Ok(TritFlipStats {
        total,
        changed,
        sign_flips,
        boundary_flips,
        flip_rate: changed as f64 / total as f64,
        sign_flip_rate: sign_flips as f64 / total as f64,
        sparsity_base: zeros_base as f64 / total as f64,
        sparsity_target: zeros_target as f64 / total as f64,
    })
}

/// Result of compressing a dense update `ΔW = target - base` into 1.58-bit ternary trits
/// and applying `W_base + ospop(ΔW)`.
#[derive(Debug, Clone)]
pub struct TernaryDeltaPatch {
    pub patched: Vec<f32>,
    pub delta_trits: Vec<Trit>,
    pub raw_delta_mse: f64,
    pub patched_mse_vs_target: f64,
    pub energy_retained: f64,
}

/// Quantize only the weight update `target - base` into per-group ternary trits and apply
/// `base + reconstruct(ospop(target - base))`.
///
/// Rejects mismatched lengths, empty slices, zero `group_size`, or non-finite inputs.
pub fn ternary_delta_patch(
    base: &[f32],
    target: &[f32],
    group_size: usize,
) -> Result<TernaryDeltaPatch, String> {
    if base.is_empty() {
        return Err("ternary_delta_patch requires non-empty slices".into());
    }
    if base.len() != target.len() {
        return Err(format!(
            "ternary_delta_patch length mismatch: base={} vs target={}",
            base.len(),
            target.len()
        ));
    }
    let delta: Vec<f32> = target.iter().zip(base).map(|(t, b)| t - b).collect();
    let groups = quantize(&delta, group_size, None)?;
    let recon_delta = reconstruct(&groups);
    let delta_trits: Vec<Trit> = groups
        .iter()
        .flat_map(|g| g.trits().iter().copied())
        .collect();

    let n = base.len() as f64;
    let raw_delta_mse = delta.iter().map(|d| f64::from(*d).powi(2)).sum::<f64>() / n;
    let patched: Vec<f32> = base.iter().zip(&recon_delta).map(|(b, d)| b + d).collect();
    let patched_mse_vs_target = patched
        .iter()
        .zip(target)
        .map(|(p, t)| (f64::from(*p) - f64::from(*t)).powi(2))
        .sum::<f64>()
        / n;
    let energy_retained = if raw_delta_mse > 0.0 {
        (1.0 - patched_mse_vs_target / raw_delta_mse).clamp(0.0, 1.0)
    } else {
        1.0
    };
    Ok(TernaryDeltaPatch {
        patched,
        delta_trits,
        raw_delta_mse,
        patched_mse_vs_target,
        energy_retained,
    })
}
