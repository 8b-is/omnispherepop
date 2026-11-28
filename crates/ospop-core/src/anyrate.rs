//! Any-Rate Progressive Multi-Plane Residual Ternary Quantization (`arXiv:2611.34402`).
//!
//! Encodes a dense float tensor into `P` nested 5-trit packed residual planes (`1.6 * P` bpw):
//! - Plane 0 (`1.6 bpw`): `T_0 = ospop(W_rot)`
//! - Plane 1 (`3.2 bpw`): `T_1 = ospop(W_rot - T_0)`
//! - Plane k (`1.6*(k+1) bpw`): `T_k = ospop(W_rot - sum_{j<k} T_j)`
//!
//! Any consumer can load **1 plane (`1.6 bpw`)**, **2 planes (`3.2 bpw`)**, or all `P` planes
//! progressively from ONE `.ospop.safetensors` (`ospop.anyrate.pack5.v1`) artifact without
//! re-quantizing!

use crate::{hadamard, quantize, ternary::Trit, ultragraph};
use serde_json::{json, Value};

pub const ANYRATE_FORMAT_V1: &str = "ospop.anyrate.pack5.v1";

#[derive(Debug, Clone, PartialEq)]
pub struct AnyRatePlane {
    pub trits_pack5: Vec<u8>,
    pub scales: Vec<f32>,
    pub sparsity: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnyRateTensor {
    pub tensor: String,
    pub values: usize,
    pub group_size: usize,
    pub hadamard: bool,
    pub planes: Vec<AnyRatePlane>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlaneQuality {
    pub planes_used: usize,
    pub bits_per_weight: f64,
    pub packed_bytes: usize,
    pub mse: f64,
    pub rmse: f64,
    pub sparsity: f64,
}

/// Encode `weights` into `num_planes` (1..=4) nested 5-trit residual planes.
pub fn encode_anyrate(
    tensor: &str,
    weights: &[f32],
    group_size: usize,
    num_planes: usize,
    use_hadamard: bool,
) -> Result<AnyRateTensor, String> {
    if weights.is_empty() {
        return Err("encode_anyrate requires non-empty weights".into());
    }
    if group_size == 0 {
        return Err("group_size must be positive".into());
    }
    if !(1..=4).contains(&num_planes) {
        return Err(format!("num_planes must be in 1..=4, got {num_planes}"));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err("encode_anyrate rejects NaN or Inf weights".into());
    }

    let target = if use_hadamard {
        hadamard::fwht_blocks(weights, group_size)?
    } else {
        weights.to_vec()
    };

    let mut residual = target.clone();
    let mut accum = vec![0.0_f32; weights.len()];
    let mut planes = Vec::with_capacity(num_planes);

    for _ in 0..num_planes {
        let groups = quantize::quantize(&residual, group_size, None)?;
        let mut all_trits = Vec::with_capacity(weights.len());
        let mut scales = Vec::with_capacity(groups.len());
        let mut zeros = 0usize;
        let mut offset = 0usize;

        for g in &groups {
            let g_trits = g.trits();
            let slice = &residual[offset..offset + g_trits.len()];
            let mut abs_sum = 0.0_f64;
            let mut nz = 0usize;
            for (t, &w) in g_trits.iter().zip(slice) {
                if *t == Trit::Zero {
                    zeros += 1;
                } else {
                    abs_sum += f64::from(w.abs());
                    nz += 1;
                }
            }
            let scale = if nz == 0 {
                0.0_f32
            } else {
                (abs_sum / nz as f64) as f32
            };
            scales.push(scale);
            for (i, t) in g_trits.iter().enumerate() {
                all_trits.push(*t);
                let qv = match t {
                    Trit::Neg => -scale,
                    Trit::Zero => 0.0,
                    Trit::Pos => scale,
                };
                accum[offset + i] += qv;
            }
            offset += g_trits.len();
        }

        for i in 0..weights.len() {
            residual[i] = target[i] - accum[i];
        }

        let trits_pack5 = ultragraph::pack5_trits(&all_trits);
        planes.push(AnyRatePlane {
            trits_pack5,
            scales,
            sparsity: zeros as f64 / weights.len() as f64,
        });
    }

    Ok(AnyRateTensor {
        tensor: tensor.to_string(),
        values: weights.len(),
        group_size,
        hadamard: use_hadamard,
        planes,
    })
}

/// Progressively decode the first `max_planes` (`1..=encoded.planes.len()`) of an [`AnyRateTensor`].
pub fn decode_anyrate(encoded: &AnyRateTensor, max_planes: usize) -> Result<Vec<f32>, String> {
    if max_planes == 0 || max_planes > encoded.planes.len() {
        return Err(format!(
            "max_planes {} out of range 1..={}",
            max_planes,
            encoded.planes.len()
        ));
    }
    let mut accum = vec![0.0_f32; encoded.values];
    for plane in &encoded.planes[..max_planes] {
        let trits = ultragraph::unpack5_trits(&plane.trits_pack5, encoded.values)?;
        let expected_groups = encoded.values.div_ceil(encoded.group_size);
        if plane.scales.len() != expected_groups {
            return Err(format!(
                "plane scale count {} != expected groups {expected_groups}",
                plane.scales.len()
            ));
        }
        for (g_idx, chunk) in trits.chunks(encoded.group_size).enumerate() {
            let scale = plane.scales[g_idx];
            let base = g_idx * encoded.group_size;
            for (i, t) in chunk.iter().enumerate() {
                let qv = match t {
                    Trit::Neg => -scale,
                    Trit::Zero => 0.0,
                    Trit::Pos => scale,
                };
                accum[base + i] += qv;
            }
        }
    }
    if encoded.hadamard {
        hadamard::fwht_blocks(&accum, encoded.group_size)
    } else {
        Ok(accum)
    }
}

/// Measure reconstruction quality at every prefix plane count `1..=encoded.planes.len()`.
pub fn evaluate_progressive_curve(
    weights: &[f32],
    encoded: &AnyRateTensor,
) -> Result<Vec<PlaneQuality>, String> {
    if weights.len() != encoded.values {
        return Err("weight length mismatch in evaluate_progressive_curve".into());
    }
    let mut curve = Vec::with_capacity(encoded.planes.len());
    let mut cum_bytes = 0usize;
    for p in 1..=encoded.planes.len() {
        let plane = &encoded.planes[p - 1];
        cum_bytes += plane.trits_pack5.len() + plane.scales.len() * 4;
        let recon = decode_anyrate(encoded, p)?;
        let mse: f64 = weights
            .iter()
            .zip(&recon)
            .map(|(&a, &b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / weights.len() as f64;
        curve.push(PlaneQuality {
            planes_used: p,
            bits_per_weight: (cum_bytes as f64 * 8.0) / weights.len() as f64,
            packed_bytes: cum_bytes,
            mse,
            rmse: mse.sqrt(),
            sparsity: plane.sparsity,
        });
    }
    Ok(curve)
}

/// Serialize an [`AnyRateTensor`] into a standard safetensors container (`ospop.anyrate.pack5.v1`).
pub fn write_anyrate_safetensors(encoded: &AnyRateTensor) -> Result<Vec<u8>, String> {
    let mut payload = Vec::new();
    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".into(),
        json!({
            "format": ANYRATE_FORMAT_V1,
            "tensor": encoded.tensor,
            "values": encoded.values.to_string(),
            "group_size": encoded.group_size.to_string(),
            "planes": encoded.planes.len().to_string(),
            "hadamard": if encoded.hadamard { "true" } else { "false" },
        }),
    );

    for (idx, plane) in encoded.planes.iter().enumerate() {
        let t_start = payload.len();
        payload.extend_from_slice(&plane.trits_pack5);
        let t_end = payload.len();
        header.insert(
            format!("plane{idx}.trits_pack5"),
            json!({
                "dtype": "U8",
                "shape": [plane.trits_pack5.len()],
                "data_offsets": [t_start, t_end],
            }),
        );

        let s_start = payload.len();
        for &sc in &plane.scales {
            payload.extend_from_slice(&sc.to_le_bytes());
        }
        let s_end = payload.len();
        header.insert(
            format!("plane{idx}.scales"),
            json!({
                "dtype": "F32",
                "shape": [plane.scales.len()],
                "data_offsets": [s_start, s_end],
            }),
        );
    }

    let hdr_bytes = serde_json::to_vec(&Value::Object(header)).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Read an [`AnyRateTensor`] back from `.ospop.safetensors` bytes.
pub fn read_anyrate_safetensors(bytes: &[u8]) -> Result<AnyRateTensor, String> {
    if bytes.len() < 8 {
        return Err("anyrate safetensors too short".into());
    }
    let hdr_len = u64::from_le_bytes(bytes[..8].try_into().map_err(|_| "bad header")?) as usize;
    if 8 + hdr_len > bytes.len() {
        return Err("anyrate safetensors truncated header".into());
    }
    let hdr: Value = serde_json::from_slice(&bytes[8..8 + hdr_len])
        .map_err(|e| format!("bad anyrate header json: {e}"))?;
    let meta = hdr
        .get("__metadata__")
        .ok_or("anyrate missing __metadata__")?;
    let fmt = meta.get("format").and_then(Value::as_str).unwrap_or("");
    if fmt != ANYRATE_FORMAT_V1 {
        return Err(format!(
            "unsupported anyrate format '{fmt}', expected '{ANYRATE_FORMAT_V1}'"
        ));
    }
    let tensor = meta
        .get("tensor")
        .and_then(Value::as_str)
        .ok_or("missing tensor")?
        .to_string();
    let values: usize = meta
        .get("values")
        .and_then(Value::as_str)
        .ok_or("missing values")?
        .parse()
        .map_err(|e| format!("bad values: {e}"))?;
    let group_size: usize = meta
        .get("group_size")
        .and_then(Value::as_str)
        .ok_or("missing group_size")?
        .parse()
        .map_err(|e| format!("bad group_size: {e}"))?;
    let num_planes: usize = meta
        .get("planes")
        .and_then(Value::as_str)
        .ok_or("missing planes")?
        .parse()
        .map_err(|e| format!("bad planes: {e}"))?;
    let use_hadamard = meta.get("hadamard").and_then(Value::as_str) == Some("true");

    let data = &bytes[8 + hdr_len..];
    let mut planes = Vec::with_capacity(num_planes);
    for idx in 0..num_planes {
        let t_entry = hdr
            .get(format!("plane{idx}.trits_pack5"))
            .ok_or_else(|| format!("missing plane{idx}.trits_pack5"))?;
        let t_off = t_entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or("missing trits offsets")?;
        let ts = t_off[0].as_u64().ok_or("bad offset")? as usize;
        let te = t_off[1].as_u64().ok_or("bad offset")? as usize;
        if te > data.len() || ts > te {
            return Err("trits slice out of bounds".into());
        }
        let trits_pack5 = data[ts..te].to_vec();

        let s_entry = hdr
            .get(format!("plane{idx}.scales"))
            .ok_or_else(|| format!("missing plane{idx}.scales"))?;
        let s_off = s_entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or("missing scales offsets")?;
        let ss = s_off[0].as_u64().ok_or("bad offset")? as usize;
        let se = s_off[1].as_u64().ok_or("bad offset")? as usize;
        if se > data.len() || ss > se || (se - ss) % 4 != 0 {
            return Err("scales slice out of bounds".into());
        }
        let scales: Vec<f32> = data[ss..se]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let unpacked = ultragraph::unpack5_trits(&trits_pack5, values)?;
        let zeros = unpacked.iter().filter(|t| **t == Trit::Zero).count();
        planes.push(AnyRatePlane {
            trits_pack5,
            scales,
            sparsity: zeros as f64 / values as f64,
        });
    }

    Ok(AnyRateTensor {
        tensor,
        values,
        group_size,
        hadamard: use_hadamard,
        planes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_plane_progressive_ternary_slashes_mse_and_round_trips() {
        let mut weights: Vec<f32> = (0..1024)
            .map(|i| ((i as f32 * 0.17).sin() * 0.04) + ((i as f32 * 0.53).cos() * 0.02))
            .collect();
        // Inject heavy-tailed outlier channels like real LLM attention layers
        for i in (0..1024).step_by(128) {
            weights[i] *= 8.0;
        }

        let enc = encode_anyrate("layer14.o_proj", &weights, 128, 3, true).unwrap();
        let bytes = write_anyrate_safetensors(&enc).unwrap();
        let dec = read_anyrate_safetensors(&bytes).unwrap();
        assert_eq!(dec, enc);

        let curve = evaluate_progressive_curve(&weights, &dec).unwrap();
        assert_eq!(curve.len(), 3);
        // Each progressive plane strictly slashes residual MSE from ONE nested file!
        assert!(
            curve[1].mse < curve[0].mse * 0.65,
            "expected strong MSE drop from plane 1 ({}) to plane 2 ({})",
            curve[0].mse,
            curve[1].mse
        );
        assert!(
            curve[2].mse < curve[1].mse * 0.75,
            "expected monotonic MSE drop from plane 2 ({}) to plane 3 ({})",
            curve[1].mse,
            curve[2].mse
        );
        // Exact nested prefix property: decoding plane 1 of 3-plane equals standalone 1-plane!
        let enc1 = encode_anyrate("layer14.o_proj", &weights, 128, 1, true).unwrap();
        assert_eq!(
            decode_anyrate(&dec, 1).unwrap(),
            decode_anyrate(&enc1, 1).unwrap()
        );
    }
}
