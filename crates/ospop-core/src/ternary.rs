//! Balanced ternary `{-1, 0, +1}` representation and LUT-accelerated 4-trit codec.

#[repr(i8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trit {
    Neg = -1,
    Zero = 0,
    Pos = 1,
}

impl Trit {
    /// Branchless signed integer value in `{-1, 0, +1}`.
    #[inline(always)]
    pub const fn as_i8(self) -> i8 {
        self as i8
    }

    /// Branchless 2-bit canonical code (`Zero = 0`, `Pos = 1`, `Neg = 2`).
    #[inline(always)]
    const fn code2(self) -> u8 {
        let v = self as i8;
        // Zero (0) -> 0, Pos (1) -> 1, Neg (-1 = 0xFF) -> (3 - 1) = 2.
        ((v & 3) as u8) - (((v as u8) >> 7) & 1)
    }
}

/// Compile-time 256-entry LUT (1 KiB) decoding 1 packed byte into 4 trits.
///
/// Entries whose byte contains a reserved lane (`code == 3`) hold `[Zero; 4]`
/// placeholders and are never read because [`has_reserved_code`] rejects such
/// bytes before the LUT lookup.
const PACK4_DECODE_LUT: [[Trit; 4]; 256] = {
    const MAP: [Trit; 3] = [Trit::Zero, Trit::Pos, Trit::Neg];
    let mut lut = [[Trit::Zero; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let c0 = b & 3;
        let c1 = (b >> 2) & 3;
        let c2 = (b >> 4) & 3;
        let c3 = (b >> 6) & 3;
        if c0 != 3 && c1 != 3 && c2 != 3 && c3 != 3 {
            lut[b] = [MAP[c0], MAP[c1], MAP[c2], MAP[c3]];
        }
        b += 1;
    }
    lut
};

/// Single-ALU SWAR reserved-code detector: a 2-bit lane is `3` iff both bits are `1`.
#[inline(always)]
const fn has_reserved_code(b: u8) -> bool {
    (b & (b >> 1)) & 0x55 != 0
}

/// Pack four trits per byte, low bits first; tail bits are zero.
#[inline]
pub fn pack(values: &[Trit]) -> Vec<u8> {
    let mut out = vec![0u8; values.len().div_ceil(4)];
    let full = values.len() >> 2;

    let (body, tail) = out.split_at_mut(full);
    for (dst, c) in body.iter_mut().zip(values.chunks_exact(4)) {
        *dst = c[0].code2() | (c[1].code2() << 2) | (c[2].code2() << 4) | (c[3].code2() << 6);
    }

    let byte = match values[full << 2..] {
        [] => 0,
        [a] => a.code2(),
        [a, b] => a.code2() | (b.code2() << 2),
        [a, b, c] => a.code2() | (b.code2() << 2) | (c.code2() << 4),
        _ => unreachable!(),
    };
    if let Some(slot) = tail.first_mut() {
        *slot = byte;
    }
    out
}

/// Validate length, reserved codes, and canonical padding before decoding via L1-cached LUT.
#[inline]
pub fn unpack(bytes: &[u8], len: usize) -> Result<Vec<Trit>, String> {
    let expected = len.div_ceil(4);
    if bytes.len() != expected {
        return Err("packed length mismatch".into());
    }
    let rem = len & 3;
    if rem != 0 && bytes.last().is_some_and(|b| b >> (2 * rem) != 0) {
        return Err("nonzero tail padding".into());
    }

    let full_bytes = len >> 2;
    let mut out = Vec::with_capacity(len);

    let (body, tail) = bytes.split_at(full_bytes);
    for &b in body {
        if has_reserved_code(b) {
            return Err("reserved trit code".to_string());
        }
        out.extend_from_slice(&PACK4_DECODE_LUT[b as usize]);
    }
    if rem != 0 {
        let b = tail[0];
        if has_reserved_code(b) {
            return Err("reserved trit code".to_string());
        }
        out.extend_from_slice(&PACK4_DECODE_LUT[b as usize][..rem]);
    }
    Ok(out)
}
