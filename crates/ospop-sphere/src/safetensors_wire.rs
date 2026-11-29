//! Sovereign `#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`
//! SafeTensors binary encoder/header-parser + `.8bq` (`8BQ0`) header emitter.
//! Enables Candle, Burn, MLX, and `8b-esmlx-quant` to ingest `ospop-sphere` outputs directly
//! without pulling in `serde_json` or Python.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::maxtext_bridge::PackedTernaryTile;

/// 4-byte `.8bq` magic matching `8b-esmlx-quant`.
pub const MAGIC_8BQ: [u8; 4] = *b"8BQ0";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WireError {
    TruncatedHeader,
    HeaderTooLarge,
    InvalidUtf8,
    MalformedJson,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeTensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

/// Spec-compliant SafeTensors builder (`u64` LE header len + JSON + raw payload bytes).
pub struct SafeTensorsBuilder {
    entries: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
}

impl Default for SafeTensorsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl SafeTensorsBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Append an `I8` tensor (e.g., balanced ternary `{-1, 0, +1}` weights).
    pub fn add_i8(&mut self, name: &str, shape: &[usize], data: &[i8]) {
        let mut bytes = Vec::with_capacity(data.len());
        for &v in data {
            bytes.push(v as u8);
        }
        self.entries
            .push((name.to_string(), "I8", shape.to_vec(), bytes));
    }

    /// Append an `I32` tensor (e.g., Q16 group scales or biases).
    pub fn add_i32(&mut self, name: &str, shape: &[usize], data: &[i32]) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.entries
            .push((name.to_string(), "I32", shape.to_vec(), bytes));
    }

    /// Append a `U64` tensor (e.g., raw dual-bitplane `pos_words` / `neg_words`).
    pub fn add_u64(&mut self, name: &str, shape: &[usize], data: &[u64]) {
        let mut bytes = Vec::with_capacity(data.len() * 8);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.entries
            .push((name.to_string(), "U64", shape.to_vec(), bytes));
    }

    /// Convenience: pack a [`PackedTernaryTile`] as `{name}.pos_words` (`U64`),
    /// `{name}.neg_words` (`U64`), and `{name}.scales_q16` (`I32`), plus Candle/Burn
    /// friendly `{name}.trits` (`I8`) when `include_i8_view` is true.
    pub fn add_packed_tile(&mut self, tile: &PackedTernaryTile, include_i8_view: bool) {
        self.add_u64(
            &format!("{}.pos_words", tile.name),
            &[tile.pos_words.len()],
            &tile.pos_words,
        );
        self.add_u64(
            &format!("{}.neg_words", tile.name),
            &[tile.neg_words.len()],
            &tile.neg_words,
        );
        let scales_q16: Vec<i32> = tile.group_scales.iter().map(|s| s.to_q16()).collect();
        self.add_i32(
            &format!("{}.scales_q16", tile.name),
            &[scales_q16.len()],
            &scales_q16,
        );
        if include_i8_view {
            let trits = tile.unpack_trits_i8();
            self.add_i8(&format!("{}.trits", tile.name), &[tile.rows, tile.cols], &trits);
        }
    }

    /// Serialize into a valid `.safetensors` byte buffer (`FP_OPS = 0`).
    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        let mut header = String::from("{\"__metadata__\":{\"format\":\"ospop-sphere-v1.11\",\"fp_ops\":\"0\"}");
        let mut offset = 0usize;
        let mut total_payload = 0usize;
        for (_, _, _, bytes) in &self.entries {
            total_payload += bytes.len();
        }

        for (name, dtype, shape, bytes) in &self.entries {
            let start = offset;
            let end = offset + bytes.len();
            offset = end;
            header.push_str(",\"");
            header.push_str(name);
            header.push_str("\":{\"dtype\":\"");
            header.push_str(dtype);
            header.push_str("\",\"shape\":[");
            for (i, dim) in shape.iter().enumerate() {
                if i > 0 {
                    header.push(',');
                }
                header.push_str(&format!("{dim}"));
            }
            header.push_str(&format!("],\"data_offsets\":[{start},{end}]}}"));
        }
        header.push('}');

        let header_bytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(header_bytes);
        for (_, _, _, bytes) in self.entries {
            out.extend_from_slice(&bytes);
        }
        out
    }
}

/// Verify a `.safetensors` buffer header length, UTF-8 validity, and extract tensor count + payload length.
pub fn verify_safetensors_envelope(bytes: &[u8]) -> Result<(usize, usize), WireError> {
    if bytes.len() < 8 {
        return Err(WireError::TruncatedHeader);
    }
    let header_len = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]) as usize;
    if header_len > 64 * 1024 * 1024 || bytes.len() < 8 + header_len {
        return Err(WireError::HeaderTooLarge);
    }
    let header_str = core::str::from_utf8(&bytes[8..8 + header_len]).map_err(|_| WireError::InvalidUtf8)?;
    if !header_str.starts_with('{') || !header_str.ends_with('}') {
        return Err(WireError::MalformedJson);
    }
    // Count tensor entries by counting `"data_offsets":[` occurrences
    let tensor_count = header_str.matches("\"data_offsets\":[").count();
    let payload_len = bytes.len() - (8 + header_len);
    Ok((tensor_count, payload_len))
}

/// Emit a 64-byte `8BQ0` bare-metal header compatible with `8b-esmlx-quant`.
#[must_use]
pub fn encode_8bq_header(
    rows: u32,
    cols: u32,
    group_size: u16,
    n_groups: u32,
    witness_u32: u32,
    hadamard: bool,
) -> [u8; 64] {
    let mut hdr = [0u8; 64];
    hdr[0..4].copy_from_slice(&MAGIC_8BQ);
    hdr[4..6].copy_from_slice(&1u16.to_le_bytes()); // version = 1
    hdr[6..8].copy_from_slice(&group_size.to_le_bytes());
    hdr[8..12].copy_from_slice(&rows.to_le_bytes());
    hdr[12..16].copy_from_slice(&cols.to_le_bytes());
    hdr[16..20].copy_from_slice(&n_groups.to_le_bytes());
    hdr[20] = u8::from(hadamard);
    hdr[21] = 2; // dual-bitplane ternary 1.58b
    hdr[24..28].copy_from_slice(&witness_u32.to_le_bytes());
    hdr[60..64].copy_from_slice(&[0x50, 0x48, 0x58, 0x62]); // PHX 0x62 tail seal
    hdr
}
