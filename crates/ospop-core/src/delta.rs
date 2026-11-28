//! Portable `.ospop.safetensors` 1.58-bit ternary delta serializer and stacker.
//!
//! Stores a weight update `ΔW = W_target - W_base` as standard Hugging Face
//! safetensors with two tensors plus `__metadata__`:
//! - `<tensor>.trits_pack5` (`U8`, 5 trits per byte via `zerocpu::ternary::pack5`)
//! - `<tensor>.scales` (`F32`, one scale per quantization group)
//! - `__metadata__`: `format = "ospop.delta.pack5.v1"`, `tensor`, `values`,
//!   `group_size`, `hadamard` (`"true"` / `"false"`).
//!
//! Multiple `.ospop.safetensors` patches can be stacked sequentially onto a single
//! base tensor (`W_base + Δ_1 + Δ_2 + ...`) at inference time.

use crate::{hadamard, quantize, ternary::Trit, ultragraph};

/// Canonical format identifier embedded in `__metadata__.format`.
pub const DELTA_FORMAT_V1: &str = "ospop.delta.pack5.v1";

/// In-memory representation of a portable 1.58-bit 5-trit ternary delta patch.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaPatch {
    pub tensor: String,
    pub values: usize,
    pub group_size: usize,
    pub hadamard: bool,
    pub trits_pack5: Vec<u8>,
    pub scales: Vec<f32>,
}

/// Encode `ΔW = target - base` into a portable 1.58-bit 5-trit [`DeltaPatch`].
///
/// Rejects empty names, empty slices, mismatched lengths, zero `group_size`,
/// invalid Hadamard block geometry, or non-finite values.
pub fn encode_delta(
    tensor: impl Into<String>,
    base: &[f32],
    target: &[f32],
    group_size: usize,
    use_hadamard: bool,
) -> Result<DeltaPatch, String> {
    let tensor = tensor.into();
    if tensor.is_empty() {
        return Err("delta patch tensor name must be non-empty".into());
    }
    if base.is_empty() {
        return Err("delta patch requires non-empty weights".into());
    }
    if base.len() != target.len() {
        return Err(format!(
            "delta length mismatch for {tensor}: base={} vs target={}",
            base.len(),
            target.len()
        ));
    }
    if group_size == 0 {
        return Err("delta group_size must be positive".into());
    }
    if base.iter().any(|w| !w.is_finite()) || target.iter().any(|w| !w.is_finite()) {
        return Err(format!(
            "delta input for {tensor} contains non-finite weight"
        ));
    }

    let delta_raw: Vec<f32> = target.iter().zip(base).map(|(t, b)| t - b).collect();
    let delta_w = if use_hadamard {
        hadamard::fwht_blocks(&delta_raw, group_size)?
    } else {
        delta_raw
    };
    let groups = quantize::quantize(&delta_w, group_size, None)?;
    let trits: Vec<Trit> = groups
        .iter()
        .flat_map(|g| g.trits().iter().copied())
        .collect();
    let scales: Vec<f32> = groups.iter().map(quantize::Group::scale).collect();
    let trits_pack5 = ultragraph::pack5_trits(&trits);

    Ok(DeltaPatch {
        tensor,
        values: base.len(),
        group_size,
        hadamard: use_hadamard,
        trits_pack5,
        scales,
    })
}

/// Serialize a [`DeltaPatch`] into standard safetensors bytes (`.ospop.safetensors`).
///
/// Rejects empty names, zero `values`/`group_size`, non-finite scales, or
/// inconsistent packed trit/scale lengths.
pub fn write_delta_safetensors(patch: &DeltaPatch) -> Result<Vec<u8>, String> {
    if patch.tensor.is_empty() {
        return Err("delta patch tensor name must be non-empty".into());
    }
    if patch.values == 0 || patch.group_size == 0 {
        return Err("delta patch values and group_size must be positive".into());
    }
    let expected_pack5 = patch.values.div_ceil(ultragraph::TRITS_PER_BYTE);
    if patch.trits_pack5.len() != expected_pack5 {
        return Err(format!(
            "trits_pack5 length mismatch: got {}, expected {expected_pack5}",
            patch.trits_pack5.len()
        ));
    }
    let expected_groups = patch.values.div_ceil(patch.group_size);
    if patch.scales.len() != expected_groups {
        return Err(format!(
            "scales length mismatch: got {}, expected {expected_groups}",
            patch.scales.len()
        ));
    }
    if patch.scales.iter().any(|s| !s.is_finite()) {
        return Err("delta patch contains non-finite scale".into());
    }

    let trits_key = format!("{}.trits_pack5", patch.tensor);
    let scales_key = format!("{}.scales", patch.tensor);
    let t_len = patch.trits_pack5.len();
    let s_bytes_len = patch.scales.len() * 4;

    let mut header = serde_json::Map::new();
    header.insert(
        "__metadata__".into(),
        serde_json::json!({
            "format": DELTA_FORMAT_V1,
            "tensor": patch.tensor,
            "values": patch.values.to_string(),
            "group_size": patch.group_size.to_string(),
            "hadamard": if patch.hadamard { "true" } else { "false" },
        }),
    );
    header.insert(
        trits_key,
        serde_json::json!({
            "dtype": "U8",
            "shape": [t_len],
            "data_offsets": [0, t_len],
        }),
    );
    header.insert(
        scales_key,
        serde_json::json!({
            "dtype": "F32",
            "shape": [patch.scales.len()],
            "data_offsets": [t_len, t_len + s_bytes_len],
        }),
    );

    let header_bytes =
        serde_json::to_vec(&serde_json::Value::Object(header)).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + t_len + s_bytes_len);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&patch.trits_pack5);
    for &s in &patch.scales {
        out.extend_from_slice(&s.to_le_bytes());
    }
    Ok(out)
}

/// Strictly parse `.ospop.safetensors` bytes back into a [`DeltaPatch`].
///
/// Rejects malformed headers, wrong format tag, missing keys, invalid byte ranges,
/// non-finite scales, or invalid 5-trit codes.
pub fn read_delta_safetensors(bytes: &[u8]) -> Result<DeltaPatch, String> {
    if bytes.len() < 8 {
        return Err("delta file shorter than 8-byte safetensors header".into());
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or("delta header length overflow")?;
    if header_end > bytes.len() {
        return Err(format!(
            "delta header claims {header_len} bytes, file has {}",
            bytes.len() - 8
        ));
    }
    let header_str =
        std::str::from_utf8(&bytes[8..header_end]).map_err(|_| "delta header is not UTF-8")?;
    let json: serde_json::Value =
        serde_json::from_str(header_str).map_err(|e| format!("delta header is not JSON: {e}"))?;
    let obj = json.as_object().ok_or("delta header is not an object")?;

    let meta = obj
        .get("__metadata__")
        .and_then(|v| v.as_object())
        .ok_or("delta safetensors missing __metadata__")?;
    let fmt = meta
        .get("format")
        .and_then(|v| v.as_str())
        .ok_or("delta __metadata__ missing format")?;
    if fmt != DELTA_FORMAT_V1 {
        return Err(format!(
            "unsupported delta format '{fmt}', expected '{DELTA_FORMAT_V1}'"
        ));
    }
    let tensor = meta
        .get("tensor")
        .and_then(|v| v.as_str())
        .ok_or("delta __metadata__ missing tensor")?
        .to_string();
    let values: usize = meta
        .get("values")
        .and_then(|v| v.as_str())
        .ok_or("delta __metadata__ missing values")?
        .parse()
        .map_err(|_| "delta __metadata__.values is not a valid usize")?;
    let group_size: usize = meta
        .get("group_size")
        .and_then(|v| v.as_str())
        .ok_or("delta __metadata__ missing group_size")?
        .parse()
        .map_err(|_| "delta __metadata__.group_size is not a valid usize")?;
    let hadamard = match meta.get("hadamard").and_then(|v| v.as_str()) {
        Some("true") => true,
        Some("false") => false,
        other => return Err(format!("invalid delta __metadata__.hadamard: {other:?}")),
    };
    if values == 0 || group_size == 0 {
        return Err("delta values and group_size must be positive".into());
    }

    let data = &bytes[header_end..];
    let get_range = |key: &str, expected_dtype: &str| -> Result<(usize, usize), String> {
        let entry = obj
            .get(key)
            .and_then(|v| v.as_object())
            .ok_or_else(|| format!("delta missing entry '{key}'"))?;
        let dtype = entry
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("{key}: missing dtype"))?;
        if dtype != expected_dtype {
            return Err(format!(
                "{key}: expected dtype {expected_dtype}, got {dtype}"
            ));
        }
        let offs = entry
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("{key}: missing data_offsets"))?;
        if offs.len() != 2 {
            return Err(format!("{key}: data_offsets must have 2 elements"));
        }
        let b = offs[0]
            .as_u64()
            .ok_or_else(|| format!("{key}: bad begin offset"))? as usize;
        let e = offs[1]
            .as_u64()
            .ok_or_else(|| format!("{key}: bad end offset"))? as usize;
        if b > e || e > data.len() {
            return Err(format!(
                "{key}: range [{b}, {e}) out of bounds (payload {})",
                data.len()
            ));
        }
        Ok((b, e))
    };

    let (tb, te) = get_range(&format!("{tensor}.trits_pack5"), "U8")?;
    let (sb, se) = get_range(&format!("{tensor}.scales"), "F32")?;
    if tb < se && sb < te {
        return Err("delta trits_pack5 and scales ranges overlap".into());
    }

    let trits_pack5 = data[tb..te].to_vec();
    // Validate 5-trit packing right at parse time.
    let _ = ultragraph::unpack5_trits(&trits_pack5, values)?;

    let scale_bytes = &data[sb..se];
    let expected_groups = values.div_ceil(group_size);
    if scale_bytes.len() != expected_groups * 4 {
        return Err(format!(
            "scales byte length {} != expected {}",
            scale_bytes.len(),
            expected_groups * 4
        ));
    }
    let mut scales = Vec::with_capacity(expected_groups);
    for chunk in scale_bytes.chunks_exact(4) {
        let s = f32::from_le_bytes(chunk.try_into().unwrap());
        if !s.is_finite() {
            return Err("delta patch contains non-finite scale".into());
        }
        scales.push(s);
    }

    Ok(DeltaPatch {
        tensor,
        values,
        group_size,
        hadamard,
        trits_pack5,
        scales,
    })
}

/// Reconstruct the float32 delta from a [`DeltaPatch`] (un-rotating if `hadamard == true`)
/// and add it onto `base` (`W_base + ospop(ΔW)`).
///
/// Rejects length mismatch or invalid packed trits.
pub fn apply_delta(base: &[f32], patch: &DeltaPatch) -> Result<Vec<f32>, String> {
    if base.len() != patch.values {
        return Err(format!(
            "apply_delta length mismatch for {}: base={} vs patch={}",
            patch.tensor,
            base.len(),
            patch.values
        ));
    }
    let trits = ultragraph::unpack5_trits(&patch.trits_pack5, patch.values)?;
    let mut delta_w = Vec::with_capacity(patch.values);
    for (g_idx, chunk) in trits.chunks(patch.group_size).enumerate() {
        let scale = patch.scales[g_idx];
        for t in chunk {
            let v = match t {
                Trit::Neg => -scale,
                Trit::Zero => 0.0,
                Trit::Pos => scale,
            };
            delta_w.push(v);
        }
    }
    let delta_eff = if patch.hadamard {
        hadamard::fwht_blocks(&delta_w, patch.group_size)?
    } else {
        delta_w
    };
    Ok(base.iter().zip(&delta_eff).map(|(b, d)| b + d).collect())
}

/// Stack multiple `.ospop.safetensors` [`DeltaPatch`] overlays sequentially onto `base`.
pub fn stack_deltas(base: &[f32], patches: &[DeltaPatch]) -> Result<Vec<f32>, String> {
    let mut cur = base.to_vec();
    for patch in patches {
        cur = apply_delta(&cur, patch)?;
    }
    Ok(cur)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack5_delta_safetensors_round_trips_and_stacks() {
        let base: Vec<f32> = (0..512).map(|i| ((i as f32 * 0.13).sin()) * 0.5).collect();
        let target: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, w)| w + ((i as f32 * 0.71).cos()) * 0.02)
            .collect();

        for use_hadamard in [false, true] {
            let patch = encode_delta("layer14.o_proj", &base, &target, 128, use_hadamard).unwrap();
            let bytes = write_delta_safetensors(&patch).unwrap();
            assert!(
                bytes.len() < base.len() * 4 / 3,
                "expected strong compression: {} vs {}",
                bytes.len(),
                base.len() * 4
            );
            let decoded = read_delta_safetensors(&bytes).unwrap();
            assert_eq!(decoded, patch);

            let applied = apply_delta(&base, &decoded).unwrap();
            let raw_mse: f64 = target
                .iter()
                .zip(&base)
                .map(|(t, b)| f64::from(t - b).powi(2))
                .sum::<f64>()
                / base.len() as f64;
            let patched_mse: f64 = target
                .iter()
                .zip(&applied)
                .map(|(t, a)| f64::from(t - a).powi(2))
                .sum::<f64>()
                / base.len() as f64;
            assert!(
                patched_mse < raw_mse * 0.50,
                "expected >50% delta energy retention (hadamard={use_hadamard}): patched={patched_mse} vs raw={raw_mse}"
            );
        }

        // Verify stacking two independent patches sequentially works cleanly.
        let p1 = encode_delta("layer14.o_proj", &base, &target, 128, false).unwrap();
        let target2: Vec<f32> = target.iter().map(|w| w + 0.005).collect();
        let p2 = encode_delta("layer14.o_proj", &target, &target2, 128, true).unwrap();
        let stacked = stack_deltas(&base, &[p1, p2]).unwrap();
        assert_eq!(stacked.len(), base.len());
    }

    #[test]
    fn malformed_delta_safetensors_rejected() {
        assert!(read_delta_safetensors(&[0u8; 4]).is_err());
        let hdr = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bad = (hdr.len() as u64).to_le_bytes().to_vec();
        bad.extend_from_slice(hdr);
        bad.extend_from_slice(&1.0f32.to_le_bytes());
        assert!(read_delta_safetensors(&bad).is_err());
    }
}
