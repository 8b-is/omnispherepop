//! Bridge to the [ultra-graph](https://github.com/8b-is/ultra-graph) kernels,
//! vendored as a git submodule at `third_party/ultra-graph`.
//!
//! Two things come from `zerocpu`:
//!
//! * **5-trit packing** — `3^5 = 243 < 256`, so five trits fit one byte (1.6 bits
//!   per value) instead of the 4-per-byte codec in [`crate::ternary`].
//! * **A6P Q-delta thresholding** — integer thresholds over Q16.16 values, which
//!   is a genuinely different calibration from Δ = 0.7·mean|w|.
//!
//! Hot paths (`pack5_trits`, `unpack5_trits`, `dot_ternary_i8`) use zero-allocation
//! L1-cached compile-time LUTs and unrolled branchless loops while remaining
//! bit-for-bit identical to `zerocpu`.

use crate::ternary::Trit;
use zerocpu::trit;

/// Trits per byte for the ultra-graph packing (1.6 bits per value).
pub const TRITS_PER_BYTE: usize = zerocpu::ternary::TRITS_PER_BYTE;

/// Number of A6P detail levels.
pub const QDELTA_LEVELS: usize = zerocpu::trit::A6P_LEVELS;

/// Q16.16 fixed-point scale (f64 — required for bit-exact quantize on large `|w|`).
const Q: f64 = 65_536.0;

/// Exact Q16.16 scale as `f32` (`2^16`).
const Q_F32: f32 = 65_536.0;

/// Base-3 place values for the <=4-trit tail of a 5-trit byte.
const PACK5_PLACE: [u8; 5] = [1, 3, 9, 27, 81];

/// Compile-time 243-entry LUT decoding one 5-trit byte (`3^5 = 243`) directly to `[Trit; 5]`,
/// eliminating all runtime integer divisions/modulos and intermediate allocations.
const PACK5_DECODE_LUT: [[Trit; 5]; 243] = {
    const MAP: [Trit; 3] = [Trit::Neg, Trit::Zero, Trit::Pos];
    let mut lut = [[Trit::Zero; 5]; 243];
    let mut byte = 0usize;
    while byte < 243 {
        let mut b = byte;
        let t0 = MAP[b % 3];
        b /= 3;
        let t1 = MAP[b % 3];
        b /= 3;
        let t2 = MAP[b % 3];
        b /= 3;
        let t3 = MAP[b % 3];
        b /= 3;
        let t4 = MAP[b % 3];
        lut[byte] = [t0, t1, t2, t3, t4];
        byte += 1;
    }
    lut
};

#[inline(always)]
const fn to_digit(t: Trit) -> u8 {
    // Trit is #[repr(i8)] with Neg = -1, Zero = 0, Pos = 1 -> digit in {0, 1, 2}.
    (t as i8 + 1) as u8
}

#[inline]
fn to_trit(v: i8) -> Result<Trit, String> {
    match v {
        -1 => Ok(Trit::Neg),
        0 => Ok(Trit::Zero),
        1 => Ok(Trit::Pos),
        other => Err(format!("non-ternary code from zerocpu: {other}")),
    }
}

/// Encode `src` 5-trits-per-byte into `dst[..src.len().div_ceil(5)]`.
#[inline]
fn pack5_into(src: &[Trit], dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), src.len().div_ceil(TRITS_PER_BYTE));
    let full = src.len() / TRITS_PER_BYTE;
    let (body, tail) = dst.split_at_mut(full);

    for (d, c) in body.iter_mut().zip(src.chunks_exact(TRITS_PER_BYTE)) {
        *d = to_digit(c[0])
            + 3 * (to_digit(c[1])
                + 3 * (to_digit(c[2]) + 3 * (to_digit(c[3]) + 3 * to_digit(c[4]))));
    }

    let byte = match src[full * TRITS_PER_BYTE..] {
        [] => 0,
        [a] => PACK5_PLACE[0] * to_digit(a),
        [a, b] => PACK5_PLACE[0] * to_digit(a) + PACK5_PLACE[1] * to_digit(b),
        [a, b, c] => {
            PACK5_PLACE[0] * to_digit(a)
                + PACK5_PLACE[1] * to_digit(b)
                + PACK5_PLACE[2] * to_digit(c)
        }
        [a, b, c, d] => {
            PACK5_PLACE[0] * to_digit(a)
                + PACK5_PLACE[1] * to_digit(b)
                + PACK5_PLACE[2] * to_digit(c)
                + PACK5_PLACE[3] * to_digit(d)
        }
        _ => unreachable!(),
    };
    if let Some(slot) = tail.first_mut() {
        *slot = byte;
    }
}

/// Pack trits 5-per-byte (`3^5 = 243`, bit-identical to `zerocpu::ternary::pack5`)
/// with zero intermediate heap allocations.
#[inline]
pub fn pack5_trits(trits: &[Trit]) -> Vec<u8> {
    let mut out = vec![0u8; trits.len().div_ceil(TRITS_PER_BYTE)];
    pack5_into(trits, &mut out);
    out
}

/// Unpack 5-per-byte via compile-time 243-entry L1 LUT, rejecting wrong lengths and codes >= 243.
#[inline]
pub fn unpack5_trits(bytes: &[u8], len: usize) -> Result<Vec<Trit>, String> {
    let expected = len.div_ceil(TRITS_PER_BYTE);
    if bytes.len() != expected {
        return Err(format!(
            "packed length mismatch: {} bytes for {len} trits",
            bytes.len()
        ));
    }
    let full = len / TRITS_PER_BYTE;
    let rem = len % TRITS_PER_BYTE;
    let mut out = Vec::with_capacity(len);

    let (body, tail) = bytes.split_at(full);
    for &b in body {
        if b >= 243 {
            return Err(format!("non-ternary pack5 byte: {b}"));
        }
        out.extend_from_slice(&PACK5_DECODE_LUT[b as usize]);
    }
    if rem != 0 {
        let b = tail[0];
        if b >= 243 {
            return Err(format!("non-ternary pack5 byte: {b}"));
        }
        out.extend_from_slice(&PACK5_DECODE_LUT[b as usize][..rem]);
    }
    Ok(out)
}

/// Pack two progressive balanced-ternary planes (`plane0` + `plane1`, `arXiv:2611.34402`)
/// into a single nested Base-243 buffer `[pack5(plane0) || pack5(plane1)]`, bit-identical
/// to `zerocpu::ternary::pack5_residual`, with a single heap allocation.
#[inline]
pub fn pack5_residual_trits(plane0: &[Trit], plane1: &[Trit]) -> Result<Vec<u8>, String> {
    if plane0.len() != plane1.len() {
        return Err(format!(
            "pack5_residual_trits plane length mismatch: {} vs {}",
            plane0.len(),
            plane1.len()
        ));
    }
    let stride = plane0.len().div_ceil(TRITS_PER_BYTE);
    let mut out = vec![0u8; stride * 2];
    let (lo, hi) = out.split_at_mut(stride);
    pack5_into(plane0, lo);
    pack5_into(plane1, hi);
    Ok(out)
}

/// Progressive Base-243 residual decoder matching `zerocpu::ternary::unpack5_residual`.
///
/// - `active_planes == 1`: decodes ONLY the leading `ceil(len / 5)` bytes (`1.6 bpw` edge mode).
/// - `active_planes == 2`: decodes both planes (`3.2 bpw` desktop/server mode).
pub fn unpack5_residual_trits(
    bytes: &[u8],
    len: usize,
    active_planes: usize,
) -> Result<(Vec<Trit>, Option<Vec<Trit>>), String> {
    if active_planes != 1 && active_planes != 2 {
        return Err(format!(
            "unpack5_residual_trits active_planes must be 1 or 2, got {active_planes}"
        ));
    }
    let stride = len.div_ceil(TRITS_PER_BYTE);
    let required = stride * active_planes;
    if bytes.len() < required {
        return Err(format!(
            "packed5 residual buffer too short: got {} bytes, need at least {}",
            bytes.len(),
            required
        ));
    }
    let p0 = unpack5_trits(&bytes[..stride], len)?;
    let p1 = if active_planes == 2 {
        Some(unpack5_trits(&bytes[stride..stride * 2], len)?)
    } else {
        None
    };
    Ok((p0, p1))
}

/// Fixed-point Q16.16 threshold for an A6P detail level, as an `f32`.
#[inline]
pub fn qdelta_threshold(level: usize) -> Result<f32, String> {
    if level >= QDELTA_LEVELS {
        return Err(format!("level must be < {QDELTA_LEVELS}, got {level}"));
    }
    Ok(trit::delta_for_level(level).map_err(|e| e.to_string())? as f32 / Q_F32)
}

/// Quantize with the ultra-graph A6P rule: values are converted to Q16.16, then
/// thresholded at `delta_for_level`. Inclusive comparisons, unlike the core's
/// strict Δ rule, so a value exactly at the threshold survives.
#[inline]
pub fn qdelta_quantize(weights: &[f32], level: usize) -> Result<Vec<Trit>, String> {
    let delta = trit::delta_for_level(level).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(weights.len());
    for &w in weights {
        if !w.is_finite() {
            return Err("nonfinite weight".into());
        }
        let fixed = (f64::from(w) * Q).round();
        if fixed.abs() > i64::MAX as f64 / 2.0 {
            return Err("weight out of Q16.16 range".into());
        }
        out.push(to_trit(
            trit::quantize(fixed as i64, delta).map_err(|e| e.to_string())?,
        )?);
    }
    Ok(out)
}

/// Zero-heap-allocation SIMD ternary dot product over int8 activations (`i64` accumulator).
///
/// Streams 512-lane L1-resident stack tiles directly into `zerocpu::ternary::dot_ternary`
/// (which dispatches to ARM64 NEON `dot_i8` on aarch64), eliminating heap allocations while
/// preserving `#![forbid(unsafe_code)]`.
#[inline]
pub fn dot_ternary_i8(weights: &[Trit], activations: &[i8]) -> Result<i64, String> {
    if weights.len() != activations.len() {
        return Err("ternary dot length mismatch".into());
    }
    const TILE: usize = 512;

    let n_head = (weights.len() / TILE) * TILE;
    let (w_head, w_tail) = weights.split_at(n_head);
    let (a_head, a_tail) = activations.split_at(n_head);

    let mut w_buf = [0i8; TILE];
    let mut total = 0i64;

    for (wc, ac) in w_head.chunks_exact(TILE).zip(a_head.chunks_exact(TILE)) {
        for (dst, &t) in w_buf.iter_mut().zip(wc) {
            *dst = t.as_i8();
        }
        total += zerocpu::ternary::dot_ternary(&w_buf, ac);
    }
    if !w_tail.is_empty() {
        let n = w_tail.len();
        for (dst, &t) in w_buf[..n].iter_mut().zip(w_tail) {
            *dst = t.as_i8();
        }
        total += zerocpu::ternary::dot_ternary(&w_buf[..n], a_tail);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack5_round_trips_and_matches_zerocpu_exactly() {
        let trits: Vec<Trit> = (0..37)
            .map(|i| match i % 3 {
                0 => Trit::Neg,
                1 => Trit::Zero,
                _ => Trit::Pos,
            })
            .collect();
        let packed = pack5_trits(&trits);
        let codes: Vec<i8> = trits.iter().map(|t| t.as_i8()).collect();
        assert_eq!(packed, zerocpu::ternary::pack5(&codes));
        assert_eq!(packed.len(), 8, "5 trits per byte");
        assert_eq!(unpack5_trits(&packed, trits.len()).unwrap(), trits);
        assert!(unpack5_trits(&packed[..7], trits.len()).is_err());
        assert!(unpack5_trits(&packed, trits.len() + TRITS_PER_BYTE).is_err());
        assert!(unpack5_trits(&[243], 5).is_err());
        assert!(unpack5_trits(&packed, 38).is_ok());
    }

    #[test]
    fn pack5_is_denser_than_the_core_codec() {
        let trits = vec![Trit::Pos; 512];
        assert!(pack5_trits(&trits).len() < crate::ternary::pack(&trits).len());
    }

    #[test]
    fn qdelta_thresholds_follow_the_ultragraph_table() {
        assert_eq!(qdelta_threshold(0).unwrap(), 0.25);
        assert_eq!(qdelta_threshold(14).unwrap(), 1.0 / Q_F32);
        assert!(qdelta_threshold(QDELTA_LEVELS).is_err());
    }

    #[test]
    fn qdelta_quantizes_inclusive_at_the_threshold() {
        let t = qdelta_quantize(&[0.25, 0.2499, -0.25, 0.0], 0).unwrap();
        assert_eq!(t, vec![Trit::Pos, Trit::Zero, Trit::Neg, Trit::Zero]);
        assert!(qdelta_quantize(&[f32::NAN], 0).is_err());
        assert!(qdelta_quantize(&[1.0], QDELTA_LEVELS).is_err());
    }

    #[test]
    fn dot_ternary_matches_scalar_and_zerocpu_arithmetic() {
        let w: Vec<Trit> = (0..131)
            .map(|i| match i % 3 {
                0 => Trit::Pos,
                1 => Trit::Neg,
                _ => Trit::Zero,
            })
            .collect();
        let x: Vec<i8> = (0..131).map(|i| ((i * 7) % 127) as i8 - 63).collect();
        let codes: Vec<i8> = w.iter().map(|t| t.as_i8()).collect();
        assert_eq!(
            dot_ternary_i8(&w, &x).unwrap(),
            zerocpu::ternary::dot_ternary(&codes, &x)
        );
        assert!(dot_ternary_i8(&w, &x[..2]).is_err());
    }

    #[test]
    fn pack5_residual_round_trips_progressively_and_matches_zerocpu() {
        let p0: Vec<Trit> = (0..37)
            .map(|i| match i % 3 {
                0 => Trit::Neg,
                1 => Trit::Zero,
                _ => Trit::Pos,
            })
            .collect();
        let p1: Vec<Trit> = (0..37)
            .map(|i| match (i * 2 + 1) % 3 {
                0 => Trit::Pos,
                1 => Trit::Neg,
                _ => Trit::Zero,
            })
            .collect();
        let packed = pack5_residual_trits(&p0, &p1).unwrap();
        let p0_i8: Vec<i8> = p0.iter().map(|t| t.as_i8()).collect();
        let p1_i8: Vec<i8> = p1.iter().map(|t| t.as_i8()).collect();
        let mut expected_zerocpu = zerocpu::pack5(&p0_i8);
        expected_zerocpu.extend_from_slice(&zerocpu::pack5(&p1_i8));
        assert_eq!(packed, expected_zerocpu);

        let (dec0_edge, dec1_edge) = unpack5_residual_trits(&packed, p0.len(), 1).unwrap();
        assert_eq!(dec0_edge, p0);
        assert!(dec1_edge.is_none());

        let (dec0, dec1) = unpack5_residual_trits(&packed, p0.len(), 2).unwrap();
        assert_eq!(dec0, p0);
        assert_eq!(dec1.unwrap(), p1);
    }
}
