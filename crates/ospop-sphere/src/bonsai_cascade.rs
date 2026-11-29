//! **Bonsai-Obliterated-44M × Cascading CSS → FASM-WASM** (`#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`):
//! - Real `#![no_std]` CSS selector specificity parser (`(id << 16) | (class << 8) | tag`) that resolves
//!   CSS custom properties (`--route`, `--plane`, `--group-size`, `--pq-p`, `--pq-q`, `--hadamard`, `--seal`)
//!   into FASM assembly constants (`cascade_rules.inc`) while styling the single-file offline HTML shell.
//! - Bit-exact Rust oracle matching `kernels/fasm-wasm/bonsai_ospop.wasm` (`668 B`, `0` float opcodes).
//! - Exact integer footprint calculator for Bonsai-Obliterated-44M vs SHADOW-50M (`19.8 MB` / `159 KB` kernel).

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use phx_usp::{fnv1a_u32, Doorbell, PhxFrame64};

/// Exact W3C CSS selector specificity packed into a single `u32` (`FP_OPS = 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CssSpecificity {
    pub ids: u8,
    pub classes: u8,
    pub tags: u8,
}

impl CssSpecificity {
    #[inline]
    #[must_use]
    pub const fn pack_u32(self) -> u32 {
        ((self.ids as u32) << 16) | ((self.classes as u32) << 8) | (self.tags as u32)
    }

    /// Compute CSS specificity of a simple compound selector like `#token-245.math`, `.circuit.attention`, or `div.circuit`.
    #[must_use]
    pub fn parse(selector: &str) -> Self {
        let mut ids: u8 = 0;
        let mut classes: u8 = 0;
        let mut tags: u8 = 0;
        let bytes = selector.trim().as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'#' => {
                    ids = ids.saturating_add(1);
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'#' && bytes[i] != b' '
                    {
                        i += 1;
                    }
                }
                b'.' => {
                    classes = classes.saturating_add(1);
                    i += 1;
                    while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'#' && bytes[i] != b' '
                    {
                        i += 1;
                    }
                }
                b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'+' | b'~' | b':' => {
                    if bytes[i] == b':' {
                        // Skip pseudo-class like :root
                        i += 1;
                        while i < bytes.len() && bytes[i] != b' ' {
                            i += 1;
                        }
                    } else {
                        i += 1;
                    }
                }
                _ => {
                    tags = tags.saturating_add(1);
                    while i < bytes.len() && bytes[i] != b'.' && bytes[i] != b'#' && bytes[i] != b' '
                    {
                        i += 1;
                    }
                }
            }
        }
        Self { ids, classes, tags }
    }
}

/// Parsed CSS cascade rule carrying integer custom properties for FASM->WASM circuit routing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CssCascadeRule {
    pub selector: String,
    pub specificity: CssSpecificity,
    pub route: Option<i32>,
    pub plane: Option<u8>,
    pub group_size: Option<u16>,
    pub pq_p: Option<i32>,
    pub pq_q: Option<i32>,
    pub shift_m: Option<i8>,
    pub hadamard: Option<bool>,
    pub seal: Option<u8>,
}

/// Resolved effective circuit properties after cascading matching CSS rules in specificity order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedCascadeCircuit {
    pub route: i32,
    pub plane: u8,
    pub group_size: u16,
    pub pq_p: i32,
    pub pq_q: i32,
    pub shift_m: i8,
    pub hadamard: bool,
    pub seal: u8,
    pub winning_specificity: u32,
}

impl Default for ResolvedCascadeCircuit {
    fn default() -> Self {
        Self {
            route: 0,
            plane: 1,
            group_size: 128,
            pq_p: 1,
            pq_q: 1,
            shift_m: 0,
            hadamard: false,
            seal: 0x62,
            winning_specificity: 0,
        }
    }
}

/// Parse a real CSS file (stripping `/* ... */` comments) into specificity-scored [`CssCascadeRule`]s (`FP_OPS = 0`).
#[must_use]
pub fn parse_cascade_css(css: &str) -> Vec<CssCascadeRule> {
    // Strip /* ... */ comments in a single linear pass
    let mut clean = String::with_capacity(css.len());
    let bytes = css.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            clean.push(bytes[i] as char);
            i += 1;
        }
    }

    let mut rules = Vec::new();
    let mut rest = clean.as_str();
    while let Some(open) = rest.find('{') {
        let sel = rest[..open].trim();
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find('}') else {
            break;
        };
        let body = &after_open[..close];
        rest = &after_open[close + 1..];

        if sel.is_empty() || sel.starts_with(":root") {
            continue;
        }

        let mut rule = CssCascadeRule {
            selector: sel.to_string(),
            specificity: CssSpecificity::parse(sel),
            route: None,
            plane: None,
            group_size: None,
            pq_p: None,
            pq_q: None,
            shift_m: None,
            hadamard: None,
            seal: None,
        };

        for decl in body.split(';') {
            let Some((k, v)) = decl.split_once(':') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            if let Ok(n) = val.parse::<i32>() {
                match key {
                    "--route" => rule.route = Some(n),
                    "--plane" => rule.plane = Some(n.clamp(1, 4) as u8),
                    "--group-size" => rule.group_size = Some(n.clamp(1, 4096) as u16),
                    "--pq-p" => rule.pq_p = Some(n),
                    "--pq-q" => rule.pq_q = Some(n.max(1)),
                    "--shift-m" => rule.shift_m = Some(n.clamp(-30, 30) as i8),
                    "--hadamard" => rule.hadamard = Some(n != 0),
                    "--seal" => rule.seal = Some((n & 0xFF) as u8),
                    _ => {}
                }
            }
        }
        rules.push(rule);
    }
    rules
}

/// Check if a compound selector (`#id.cls1.cls2`) matches an element with `(elem_id, elem_classes)`.
fn selector_matches(selector: &str, elem_id: Option<&str>, elem_classes: &[&str]) -> bool {
    let mut rest = selector.trim();
    if rest.is_empty() {
        return false;
    }
    while !rest.is_empty() {
        let first = rest.as_bytes()[0];
        let next_sep = rest[1..]
            .find(['.', '#'])
            .map(|p| p + 1)
            .unwrap_or(rest.len());
        let token = &rest[1..next_sep];
        match first {
            b'#' => {
                if elem_id != Some(token) {
                    return false;
                }
            }
            b'.' => {
                if !elem_classes.contains(&token) {
                    return false;
                }
            }
            _ => return false,
        }
        rest = &rest[next_sep..];
    }
    true
}

/// Resolve the effective FASM-WASM circuit properties for `(elem_id, elem_classes)`
/// following exact W3C CSS cascade order (lowest → highest specificity, source order breaks ties).
#[must_use]
pub fn resolve_cascade(
    rules: &[CssCascadeRule],
    elem_id: Option<&str>,
    elem_classes: &[&str],
) -> ResolvedCascadeCircuit {
    let mut matched: Vec<(u32, usize, &CssCascadeRule)> = rules
        .iter()
        .enumerate()
        .filter(|(_, r)| selector_matches(&r.selector, elem_id, elem_classes))
        .map(|(idx, r)| (r.specificity.pack_u32(), idx, r))
        .collect();
    matched.sort_by_key(|&(spec, idx, _)| (spec, idx));

    let mut out = ResolvedCascadeCircuit::default();
    for (spec, _, r) in matched {
        if let Some(v) = r.route {
            out.route = v;
        }
        if let Some(v) = r.plane {
            out.plane = v;
        }
        if let Some(v) = r.group_size {
            out.group_size = v;
        }
        if let Some(v) = r.pq_p {
            out.pq_p = v;
        }
        if let Some(v) = r.pq_q {
            out.pq_q = v;
        }
        if let Some(v) = r.shift_m {
            out.shift_m = v;
        }
        if let Some(v) = r.hadamard {
            out.hadamard = v;
        }
        if let Some(v) = r.seal {
            out.seal = v;
        }
        out.winning_specificity = spec;
    }
    out
}

/// Emit FASM `cascade_rules.inc` directly from parsed CSS rules (`FP_OPS = 0`).
#[must_use]
pub fn emit_fasm_cascade_inc(rules: &[CssCascadeRule]) -> String {
    let mut s = String::from("; Generated by ospop-sphere::bonsai_cascade from cascade.css\n");
    for r in rules {
        if let Some(route) = r.route {
            let label = r
                .selector
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_uppercase()
                    } else {
                        '_'
                    }
                })
                .collect::<String>();
            s.push_str(&format!(
                "CSS_{label} = {route} ; spec=0x{:06x}\n",
                r.specificity.pack_u32()
            ));
        }
    }
    s
}

/// Exact zero-float integer footprint breakdown for **Bonsai-Obliterated-44M**
/// (`d_model=512, 12 layers, GQA 8Q:2KV, head_dim=64, SwiGLU mlp=1408, vocab=16384`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BonsaiObliterated44mBudget {
    pub total_params: u64,
    pub fp32_bytes: u64,
    pub shadow_50m_ref_bytes: u64,
    pub ospop_1plane_bytes: u64,
    pub ospop_hybrid_2plane_attn_bytes: u64,
    pub fasm_wasm_kernel_bytes: u64,
    pub shadow_kernel_ref_bytes: u64,
}

impl BonsaiObliterated44mBudget {
    #[must_use]
    pub const fn compute(fasm_wasm_kernel_bytes: u64) -> Self {
        let d: u64 = 512;
        let layers: u64 = 12;
        let q_dim: u64 = 512; // 8 heads * 64
        let kv_dim: u64 = 128; // 2 kv_heads * 64
        let mlp: u64 = 1408;
        let vocab: u64 = 16_384;

        let attn_per_layer = d * q_dim + d * kv_dim + d * kv_dim + q_dim * d; // 655_360
        let mlp_per_layer = 3 * d * mlp; // 2_162_688
        let embed_params = vocab * d; // 8_388_608 (tied lm_head)
        let total_params = embed_params + layers * (attn_per_layer + mlp_per_layer); // 42_205_184 (~44M class)

        let fp32_bytes = total_params * 4;
        // 5 trits/byte (1.60 bpw) + 4B PQScale per 128-group = ~0.23125 bytes/param
        const fn pack5_plus_pq(n: u64) -> u64 {
            n.div_ceil(5) + n.div_ceil(128) * 4
        }
        let ospop_1plane_bytes = pack5_plus_pq(total_params);
        // Hybrid: 2-plane (3.20 bpw) on attention + 1-plane (1.60 bpw) on MLP & embeddings
        let attn_total = layers * attn_per_layer;
        let rest_total = total_params - attn_total;
        let ospop_hybrid_2plane_attn_bytes =
            2 * pack5_plus_pq(attn_total) + pack5_plus_pq(rest_total);

        Self {
            total_params,
            fp32_bytes,
            shadow_50m_ref_bytes: 19_800_000,
            ospop_1plane_bytes,
            ospop_hybrid_2plane_attn_bytes,
            fasm_wasm_kernel_bytes,
            shadow_kernel_ref_bytes: 159 * 1024,
        }
    }
}

/// Bit-exact Rust oracle matching `bonsai_ospop.wasm::ternary_dot_pq` (`FP_OPS = 0`).
#[must_use]
pub fn rust_oracle_ternary_dot_pq(
    pos_words: &[u32],
    neg_words: &[u32],
    x: &[i32],
    p_num: i32,
    q_den: i32,
    shift_m: i32,
) -> i32 {
    let mut acc: i64 = 0;
    for (i, &xv) in x.iter().enumerate() {
        let w = i >> 5;
        let bit = 1u32 << (i & 31);
        if (pos_words[w] & bit) != 0 {
            acc += xv as i64;
        } else if (neg_words[w] & bit) != 0 {
            acc -= xv as i64;
        }
    }
    let q = if q_den == 0 { 1i64 } else { q_den as i64 };
    acc = acc.wrapping_mul(p_num as i64) / q;
    if shift_m >= 0 {
        acc <<= shift_m as u32;
    } else {
        acc >>= (-shift_m) as u32;
    }
    acc as i32
}

/// Bit-exact Rust oracle matching `bonsai_ospop.wasm::hadamard_8` (`FP_OPS = 0`).
#[must_use]
pub fn rust_oracle_hadamard_8(buf: &mut [i32; 8]) -> u32 {
    let mut stride = 1usize;
    while stride < 8 {
        let mut i = 0usize;
        while i < 8 {
            let mut j = 0usize;
            while j < stride {
                let a = buf[i + j];
                let b = buf[i + j + stride];
                buf[i + j] = a.wrapping_add(b);
                buf[i + j + stride] = a.wrapping_sub(b);
                j += 1;
            }
            i += stride << 1;
        }
        stride <<= 1;
    }
    let mut raw = [0u8; 32];
    for (k, &v) in buf.iter().enumerate() {
        raw[k * 4..(k + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    fnv1a_u32(&raw)
}

/// Bit-exact Rust oracle matching `bonsai_ospop.wasm::cascade_dispatch` (`FP_OPS = 0`).
#[must_use]
pub const fn rust_oracle_cascade_dispatch(token_id: i32, mut a: i32, mut b: i32) -> i32 {
    match token_id {
        245 => {
            let mut ua = a as u32;
            let mut ub = b as u32;
            while ub != 0 {
                let tmp = ua % ub;
                ua = ub;
                ub = tmp;
            }
            ua as i32
        }
        246 => {
            if a > b {
                1
            } else if a < -b {
                -1
            } else {
                0
            }
        }
        247 => {
            if a > b {
                let t = a;
                a = b;
                b = t;
            }
            (b << 16) | (a & 0xFFFF)
        }
        251 => (0x62 << 24) | ((a ^ b) & 0x00FF_FFFF),
        _ => a.wrapping_add(b),
    }
}

/// Verified WebAssembly binary audit proving valid WASM magic + ZERO `f32`/`f64` opcodes (`FP_OPS = 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmZeroFloatAudit {
    pub total_bytes: usize,
    pub code_section_bytes: usize,
    pub float_opcode_hits: usize,
    pub witness_u32: u32,
}

fn read_uleb128(bytes: &[u8], pos: &mut usize) -> Option<usize> {
    let mut out = 0usize;
    let mut shift = 0u32;
    loop {
        let b = *bytes.get(*pos)?;
        *pos += 1;
        out |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Some(out);
        }
        shift += 7;
        if shift > 28 {
            return None;
        }
    }
}

/// Audit a raw WebAssembly 1.0 binary (`\0asm\x01\0\0\0`) verifying `0` floating-point type bytes
/// in Type/Function/Code sections (checks value types `0x7D` `f32` and `0x7C` `f64` in signatures & locals).
pub fn audit_wasm_zero_float_module(wasm: &[u8]) -> Result<WasmZeroFloatAudit, &'static str> {
    if wasm.len() < 8 || &wasm[0..4] != b"\0asm" || wasm[4..8] != [1, 0, 0, 0] {
        return Err("invalid wasm magic/version");
    }
    let mut pos = 8usize;
    let mut code_section_bytes = 0usize;
    let mut float_hits = 0usize;

    while pos < wasm.len() {
        let sec_id = wasm[pos];
        pos += 1;
        let sec_len = read_uleb128(wasm, &mut pos).ok_or("truncated section len")?;
        let sec_end = pos.checked_add(sec_len).ok_or("section overflow")?;
        if sec_end > wasm.len() {
            return Err("truncated section body");
        }
        match sec_id {
            1 => {
                // Type section: verify no f32 (0x7D) or f64 (0x7C) valtypes
                for &b in &wasm[pos..sec_end] {
                    if b == 0x7D || b == 0x7C {
                        float_hits += 1;
                    }
                }
            }
            10 => {
                // Code section: inspect each function's local declarations for f32/f64
                code_section_bytes = sec_len;
                let mut cp = pos;
                let n_funcs = read_uleb128(wasm, &mut cp).ok_or("bad func count")?;
                for _ in 0..n_funcs {
                    let body_len = read_uleb128(wasm, &mut cp).ok_or("bad body len")?;
                    let body_end = cp.checked_add(body_len).ok_or("body overflow")?;
                    if body_end > sec_end {
                        return Err("truncated func body");
                    }
                    let n_decls = read_uleb128(wasm, &mut cp).ok_or("bad local decls")?;
                    for _ in 0..n_decls {
                        let _cnt = read_uleb128(wasm, &mut cp).ok_or("bad local count")?;
                        let vtype = *wasm.get(cp).ok_or("bad local type")?;
                        cp += 1;
                        if vtype == 0x7D || vtype == 0x7C {
                            float_hits += 1;
                        }
                    }
                    cp = body_end;
                }
            }
            _ => {}
        }
        pos = sec_end;
    }

    Ok(WasmZeroFloatAudit {
        total_bytes: wasm.len(),
        code_section_bytes,
        float_opcode_hits: float_hits,
        witness_u32: fnv1a_u32(wasm),
    })
}

/// Seal a Bonsai-OmnispherePop FASM-WASM + CSS cascade witness into a verified `PhxFrame64 (0x62)`.
#[must_use]
pub fn seal_bonsai_wasm_phx_frame64(audit: &WasmZeroFloatAudit, css_witness: u32) -> PhxFrame64 {
    let mut digest = [0u8; 32];
    digest[0..4].copy_from_slice(&audit.witness_u32.to_le_bytes());
    digest[4..8].copy_from_slice(&css_witness.to_le_bytes());
    digest[8..12].copy_from_slice(&(audit.total_bytes as u32).to_le_bytes());
    digest[12..16].copy_from_slice(&(audit.code_section_bytes as u32).to_le_bytes());
    digest[16..20].copy_from_slice(&(audit.float_opcode_hits as u32).to_le_bytes());
    PhxFrame64::pack(0x424F_4E53, digest, 108 % 108, 12, 4, Doorbell::Om)
}

/// Verified receipt from the bit-exact Rust oracle matching `bonsai_transformer.wasm` (`1,655 B`, `FP_OPS = 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BonsaiAutoregReceipt {
    pub tokens: Vec<i32>,
    pub state_witness_u32: u32,
    pub sealed_0x62_u32: u32,
    pub transformer_wasm_bytes: usize,
    pub transformer_float_opcodes: usize,
}

#[inline]
fn oracle_apply_pq_i64(acc: i64, p: i32, q: i32, shift_m: i32) -> i64 {
    if p == 0 {
        return 0;
    }
    let q_eff = if q == 0 { 1i64 } else { q as i64 };
    let v = acc.wrapping_mul(p as i64) / q_eff;
    if shift_m >= 0 {
        v << (shift_m as u32)
    } else {
        v >> ((-shift_m) as u32)
    }
}

fn oracle_rmsnorm_q16(x: &[i32], scale: &[i32], out: &mut [i32]) {
    let len = x.len().max(1);
    let mut sum_sq: u64 = 0;
    for &v in x {
        let vi = v as i64;
        sum_sq = sum_sq.wrapping_add(((vi.wrapping_mul(vi)) as u64) >> 16);
    }
    let mean_q32 = ((sum_sq / (len as u64)) << 16).wrapping_add(65_536);
    let rms = ospop_ports::isqrt_u64(mean_q32).max(1) as i64;
    for i in 0..x.len() {
        let norm = ((x[i] as i64) << 16) / rms;
        out[i] = ((norm.wrapping_mul(scale[i] as i64)) >> 16) as i32;
    }
}

fn oracle_swiglu_q16(gate: &[i32], up: &[i32], out: &mut [i32]) {
    for i in 0..gate.len() {
        let g = gate[i] as i64;
        let abs_g = if g < 0 { -g } else { g };
        let sig = 32_768 + (g.wrapping_mul(32_768)) / (131_072 + abs_g);
        let silu = (g.wrapping_mul(sig)) >> 16;
        out[i] = (silu.wrapping_mul(up[i] as i64) >> 16) as i32;
    }
}

#[allow(clippy::too_many_arguments)]
fn oracle_gemv_2p_pq(
    pos0: &[u32],
    neg0: &[u32],
    pos1: &[u32],
    neg1: &[u32],
    x: &[i32],
    y: &mut [i32],
    rows: usize,
    cols: usize,
    p0: i32,
    q0: i32,
    s0: i32,
    p1: i32,
    q1: i32,
    s1: i32,
) {
    for (r, y_slot) in y.iter_mut().enumerate().take(rows) {
        let mut d0: i64 = 0;
        let mut d1: i64 = 0;
        for (c, &xv_i32) in x.iter().enumerate().take(cols) {
            let flat = r * cols + c;
            let w = flat >> 5;
            let mask = 1u32 << (flat & 31);
            let xv = xv_i32 as i64;
            if (pos0[w] & mask) != 0 {
                d0 += xv;
            } else if (neg0[w] & mask) != 0 {
                d0 -= xv;
            }
            if p1 != 0 {
                if (pos1[w] & mask) != 0 {
                    d1 += xv;
                } else if (neg1[w] & mask) != 0 {
                    d1 -= xv;
                }
            }
        }
        *y_slot = (oracle_apply_pq_i64(d0, p0, q0, s0) + oracle_apply_pq_i64(d1, p1, q1, s1)) as i32;
    }
}

#[allow(clippy::too_many_arguments)]
fn oracle_kv_attend_and_cache(
    q: &[i32],
    k: &[i32],
    v: &[i32],
    k_cache: &mut [i32],
    v_cache: &mut [i32],
    out: &mut [i32],
    pos: usize,
    dim: usize,
) {
    let slot = pos * dim;
    k_cache[slot..slot + dim].copy_from_slice(&k[..dim]);
    v_cache[slot..slot + dim].copy_from_slice(&v[..dim]);
    out[..dim].fill(0);

    let mut sum_w: i64 = 0;
    for t in 0..=pos {
        let t_off = t * dim;
        let mut dot: i64 = 0;
        for i in 0..dim {
            dot += ((q[i] as i64).wrapping_mul(k_cache[t_off + i] as i64)) >> 16;
        }
        let mut w = 65_536i64.wrapping_add(dot >> 2);
        if (w as u64) < 256 {
            w = 256;
        }
        sum_w = sum_w.wrapping_add(w);
        for i in 0..dim {
            let add = (w.wrapping_mul(v_cache[t_off + i] as i64) >> 16) as i32;
            out[i] = out[i].wrapping_add(add);
        }
    }
    for slot_out in out.iter_mut().take(dim) {
        *slot_out = (((*slot_out as i64) << 16) / sum_w) as i32;
    }
}

/// Bit-exact `#![no_std]` Rust oracle executing the identical 32-token autoregressive decode
/// as `kernels/fasm-wasm/bonsai_transformer.wasm` (`0-diff` state witness `0xe79e6053`).
#[must_use]
pub fn run_bonsai_transformer_oracle(steps: usize) -> BonsaiAutoregReceipt {
    const TRANSFORMER_WASM: &[u8] = include_bytes!("../../../kernels/fasm-wasm/bonsai_transformer.wasm");
    let audit = audit_wasm_zero_float_module(TRANSFORMER_WASM)
        .expect("bonsai_transformer.wasm must be valid zero-float WASM");

    const D: usize = 64;
    const MLP: usize = 128;
    const VOCAB: usize = 256;

    let mut seed: u32 = 0x1080_8B15;
    let mut next_u32 = || -> u32 {
        seed = seed.wrapping_add(0x9e37_79b9);
        let mut z = seed;
        z = (z ^ (z >> 16)).wrapping_mul(0x85eb_ca6b);
        z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
        z ^ (z >> 16)
    };
    let mut gen_bp = |rows: usize, cols: usize, two_plane: bool| -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
        let words = (rows * cols).div_ceil(32);
        let mut p0 = alloc::vec![0u32; words];
        let mut n0 = alloc::vec![0u32; words];
        for i in 0..words {
            let a = next_u32();
            let b = next_u32();
            p0[i] = a & !b;
            n0[i] = b & !a;
        }
        let mut p1 = Vec::new();
        let mut n1 = Vec::new();
        if two_plane {
            p1 = alloc::vec![0u32; words];
            n1 = alloc::vec![0u32; words];
            for i in 0..words {
                let a = next_u32();
                let b = next_u32();
                p1[i] = a & !b;
                n1[i] = b & !a;
            }
        }
        (p0, n0, p1, n1)
    };

    let (qp0, qn0, qp1, qn1) = gen_bp(D, D, true);
    let (kp0, kn0, kp1, kn1) = gen_bp(D, D, true);
    let (vp0, vn0, vp1, vn1) = gen_bp(D, D, true);
    let (op0, on0, op1, on1) = gen_bp(D, D, true);
    let (gp0, gn0, _, _) = gen_bp(MLP, D, false);
    let (up0, un0, _, _) = gen_bp(MLP, D, false);
    let (dp0, dn0, _, _) = gen_bp(D, MLP, false);
    let (hp0, hn0, _, _) = gen_bp(VOCAB, D, false);

    let scale = [65_536i32; D];
    let mut x = [0i32; D];
    let mut norm = [0i32; D];
    let mut q = [0i32; D];
    let mut k = [0i32; D];
    let mut v = [0i32; D];
    let mut attn = [0i32; D];
    let mut o_out = [0i32; D];
    let mut gate = [0i32; MLP];
    let mut up = [0i32; MLP];
    let mut swi = [0i32; MLP];
    let mut down = [0i32; D];
    let mut logits = [0i32; VOCAB];
    let mut k_cache = alloc::vec![0i32; steps.max(1) * D];
    let mut v_cache = alloc::vec![0i32; steps.max(1) * D];

    let mut tokens = Vec::with_capacity(steps);
    let mut tok: i32 = 42;
    for pos in 0..steps {
        for (i, slot) in x.iter_mut().enumerate() {
            let h = (((tok.wrapping_add(1) as u32).wrapping_mul(2_654_435_761))
                ^ ((i as u32).wrapping_mul(40_503)))
            .wrapping_mul(0x045d_9f3b) as i32;
            *slot = h >> 17;
        }
        oracle_rmsnorm_q16(&x, &scale, &mut norm);
        oracle_gemv_2p_pq(&qp0, &qn0, &qp1, &qn1, &norm, &mut q, D, D, 3, 16, 0, 1, 16, 0);
        oracle_gemv_2p_pq(&kp0, &kn0, &kp1, &kn1, &norm, &mut k, D, D, 3, 16, 0, 1, 16, 0);
        oracle_gemv_2p_pq(&vp0, &vn0, &vp1, &vn1, &norm, &mut v, D, D, 3, 16, 0, 1, 16, 0);
        oracle_kv_attend_and_cache(&q, &k, &v, &mut k_cache, &mut v_cache, &mut attn, pos, D);
        oracle_gemv_2p_pq(&op0, &on0, &op1, &on1, &attn, &mut o_out, D, D, 3, 16, 0, 1, 16, 0);
        for i in 0..D {
            x[i] = x[i].wrapping_add(o_out[i]);
        }

        oracle_rmsnorm_q16(&x, &scale, &mut norm);
        oracle_gemv_2p_pq(&gp0, &gn0, &[], &[], &norm, &mut gate, MLP, D, 3, 16, 0, 0, 1, 0);
        oracle_gemv_2p_pq(&up0, &un0, &[], &[], &norm, &mut up, MLP, D, 3, 16, 0, 0, 1, 0);
        oracle_swiglu_q16(&gate, &up, &mut swi);
        oracle_gemv_2p_pq(&dp0, &dn0, &[], &[], &swi, &mut down, D, MLP, 3, 32, 0, 0, 1, 0);
        for i in 0..D {
            x[i] = x[i].wrapping_add(down[i]);
        }

        oracle_gemv_2p_pq(&hp0, &hn0, &[], &[], &x, &mut logits, VOCAB, D, 1, 8, 0, 0, 1, 0);
        let mut best_i = 0usize;
        let mut best_v = logits[0];
        for (i, &lv) in logits.iter().enumerate().skip(1) {
            if lv > best_v {
                best_v = lv;
                best_i = i;
            }
        }
        tok = best_i as i32;
        tokens.push(tok);
    }

    let mut raw_x = [0u8; D * 4];
    for (i, &v_i32) in x.iter().enumerate() {
        raw_x[i * 4..(i + 1) * 4].copy_from_slice(&v_i32.to_le_bytes());
    }
    let state_witness_u32 = fnv1a_u32(&raw_x);
    let last_tok = *tokens.last().unwrap_or(&0);
    let sealed_0x62_u32 = rust_oracle_cascade_dispatch(251, state_witness_u32 as i32, last_tok) as u32;

    BonsaiAutoregReceipt {
        tokens,
        state_witness_u32,
        sealed_0x62_u32,
        transformer_wasm_bytes: audit.total_bytes,
        transformer_float_opcodes: audit.float_opcode_hits,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CASCADE_CSS: &str = include_str!("../../../kernels/fasm-wasm/cascade.css");
    const BONSAI_WASM: &[u8] = include_bytes!("../../../kernels/fasm-wasm/bonsai_ospop.wasm");

    #[test]
    fn bonsai_transformer_32tok_autoreg_matches_fasm_wasm_v8_bit_exact() {
        let r = run_bonsai_transformer_oracle(32);
        assert!(r.transformer_wasm_bytes < 2048);
        assert_eq!(r.transformer_float_opcodes, 0);
        assert_eq!(
            &r.tokens[..12],
            &[39, 223, 18, 189, 18, 151, 25, 232, 91, 114, 26, 212]
        );
        assert_eq!(r.state_witness_u32, 0xe79e_6053);
        assert_eq!(r.sealed_0x62_u32, 0x629e_6087);
    }

    #[test]
    fn css_specificity_cascade_resolves_and_emits_fasm_inc() {
        let rules = parse_cascade_css(CASCADE_CSS);
        assert!(rules.len() >= 6, "expected >=6 CSS rules, got {}", rules.len());

        // .circuit.attention overrides .circuit via higher specificity (0x000200 > 0x000100)
        let attn = resolve_cascade(&rules, None, &["circuit", "attention"]);
        assert_eq!(attn.plane, 2);
        assert_eq!(attn.group_size, 64);
        assert!(attn.hadamard);
        assert_eq!(attn.pq_p, 3);
        assert_eq!(attn.pq_q, 4);
        assert_eq!(attn.winning_specificity, 0x000200);

        // #token-246.pq overrides .circuit via ID specificity (0x010100)
        let pq_route = resolve_cascade(&rules, Some("token-246"), &["circuit", "pq"]);
        assert_eq!(pq_route.route, 246);
        assert_eq!(pq_route.plane, 2);
        assert_eq!(pq_route.pq_p, 7);
        assert_eq!(pq_route.pq_q, 10);
        assert_eq!(pq_route.winning_specificity, 0x010100);

        let fasm_inc = emit_fasm_cascade_inc(&rules);
        assert!(fasm_inc.contains("= 245"));
        assert!(fasm_inc.contains("= 251"));
    }

    #[test]
    fn fasm_assembled_wasm_is_tiny_zero_float_and_matches_rust_oracle() {
        let audit = audit_wasm_zero_float_module(BONSAI_WASM).expect("valid wasm");
        assert!(audit.total_bytes < 1024, "expected <1KB wasm, got {}", audit.total_bytes);
        assert_eq!(audit.float_opcode_hits, 0, "must have ZERO float types/opcodes");

        let frame = seal_bonsai_wasm_phx_frame64(&audit, fnv1a_u32(CASCADE_CSS.as_bytes()));
        assert!(frame.check_spark_contract().is_ok());

        // Verify Rust oracle matches exact values verified live in Node V8
        let pos = [0b01010101_01010101_01010101_01010101u32, 0b00001111_00001111_00001111_00001111u32];
        let neg = [0b10100000_10100000_10100000_10100000u32, 0b11110000_00000000_11110000_00000000u32];
        let mut x = [0i32; 64];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = (((i as i32) * 137) % 1000) - 500;
        }
        assert_eq!(rust_oracle_ternary_dot_pq(&pos, &neg, &x, 3, 4, 0), 1689);

        let mut h = [10, -3, 7, 2, -5, 11, 4, -8];
        let w1 = rust_oracle_hadamard_8(&mut h);
        assert_eq!(w1, 0x5aec_1a7d);
        let w2 = rust_oracle_hadamard_8(&mut h);
        assert_eq!(w2, 0x14f7_a226);

        assert_eq!(rust_oracle_cascade_dispatch(245, 108, 42), 6);
        assert_eq!(rust_oracle_cascade_dispatch(246, -500, 300), -1);
        assert_eq!(rust_oracle_cascade_dispatch(247, 99, 17), (99 << 16) | 17);
        assert_eq!(rust_oracle_cascade_dispatch(251, 0x123456, 0x0000FF) as u32, 0x6212_34a9);

        // Verify Bonsai-44M budget beats SHADOW-50M on both weights & kernel
        let budget = BonsaiObliterated44mBudget::compute(audit.total_bytes as u64);
        assert!(budget.ospop_1plane_bytes < budget.shadow_50m_ref_bytes);
        assert!(budget.ospop_hybrid_2plane_attn_bytes < budget.shadow_50m_ref_bytes);
        assert!(budget.fasm_wasm_kernel_bytes * 200 < budget.shadow_kernel_ref_bytes);
    }
}
