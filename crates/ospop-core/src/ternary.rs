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

/// Compile-time 256-entry LUT decoding 1 packed byte into 4 trits (`None` if any lane uses reserved code `3`).
const PACK4_DECODE_LUT: [Option<[Trit; 4]>; 256] = {
    let mut lut = [None; 256];
    let mut b = 0usize;
    while b < 256 {
        let c0 = b & 3;
        let c1 = (b >> 2) & 3;
        let c2 = (b >> 4) & 3;
        let c3 = (b >> 6) & 3;
        if c0 != 3 && c1 != 3 && c2 != 3 && c3 != 3 {
            const MAP: [Trit; 3] = [Trit::Zero, Trit::Pos, Trit::Neg];
            lut[b] = Some([MAP[c0], MAP[c1], MAP[c2], MAP[c3]]);
        }
        b += 1;
    }
    lut
};

/// Pack four trits per byte, low bits first; tail bits are zero.
pub fn pack(values: &[Trit]) -> Vec<u8> {
    let total_bytes = values.len().div_ceil(4);
    let mut out = vec![0u8; total_bytes];
    let full = values.len() >> 2;
    let chunks = values.chunks_exact(4);
    let rem = chunks.remainder();
    for (dst, c) in out[..full].iter_mut().zip(chunks) {
        *dst = c[0].code2() | (c[1].code2() << 2) | (c[2].code2() << 4) | (c[3].code2() << 6);
    }
    if !rem.is_empty() {
        let mut byte = 0u8;
        for (i, &t) in rem.iter().enumerate() {
            byte |= t.code2() << (2 * i);
        }
        out[full] = byte;
    }
    out
}

/// Validate length, reserved codes, and canonical padding before decoding via L1-cached LUT.
pub fn unpack(bytes: &[u8], len: usize) -> Result<Vec<Trit>, String> {
    let expected = len.div_ceil(4);
    if bytes.len() != expected {
        return Err("packed length mismatch".into());
    }
    let rem = len & 3;
    if rem != 0 && bytes.last().is_some_and(|b| b >> (2 * rem) != 0) {
        return Err("nonzero tail padding".into());
    }
    let mut out = Vec::with_capacity(len);
    let full_bytes = len >> 2;
    for &b in &bytes[..full_bytes] {
        let quad = PACK4_DECODE_LUT[b as usize].ok_or_else(|| "reserved trit code".to_string())?;
        out.extend_from_slice(&quad);
    }
    if rem != 0 {
        let quad = PACK4_DECODE_LUT[bytes[full_bytes] as usize]
            .ok_or_else(|| "reserved trit code".to_string())?;
        out.extend_from_slice(&quad[..rem]);
    }
    Ok(out)
}
