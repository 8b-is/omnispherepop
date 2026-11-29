//! Single-source `#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0` USP compute kernels.
//! Identical semantics across CPU reference, Apple MSL, AMDGCN, and NVIDIA PTX.

/// Canonical 32-bit FNV-1a witness hash (`PRINTABLE = HELD /\ READ`).
#[inline]
#[must_use]
pub const fn fnv1a_u32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    let mut i = 0usize;
    while i < bytes.len() {
        h ^= bytes[i] as u32;
        h = h.wrapping_mul(0x0100_0193);
        i += 1;
    }
    h
}

/// Exact integer square root (`FP_OPS = 0`).
#[inline]
#[must_use]
pub const fn isqrt_u64(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros() + 1) >> 1);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// Ternarized GEMM (`C = A (*) B`): `A` is 2-bit packed ternary (4 weights/byte: 0=Zero, 1=+1, 2=-1),
/// `B` is row-major `i8` `(k, n)`, `C` is row-major `i32` `(m, n)`.
pub fn ternary_gemm(a_packed: &[u8], b: &[i8], c: &mut [i32], m: usize, k: usize, n: usize) {
    let mut row = 0usize;
    while row < m {
        let mut col = 0usize;
        while col < n {
            let mut acc: i32 = 0;
            let mut kk = 0usize;
            while kk < k {
                let idx = row * k + kk;
                let byte = a_packed[idx >> 2];
                let code = (byte >> ((idx & 3) << 1)) & 3;
                let bv = b[kk * n + col] as i32;
                match code {
                    1 => acc = acc.wrapping_add(bv),
                    2 => acc = acc.wrapping_sub(bv),
                    _ => {}
                }
                kk += 1;
            }
            c[row * n + col] = acc;
            col += 1;
        }
        row += 1;
    }
}

/// In-place integer Walsh-Hadamard block butterfly (power-of-two `block_size`), normalized by integer
/// `isqrt(block_size)` (exact for `block_size` = 4, 16, 64, 256, or scaled Q8 for non-square powers of 2).
pub fn hadamard_block_i32(data: &mut [i32], block_size: usize) {
    if block_size == 0 || !block_size.is_power_of_two() || data.len() < block_size {
        return;
    }
    let n_blocks = data.len() / block_size;
    let norm_q8 = isqrt_u64((block_size as u64) << 16).max(1) as i64; // sqrt(block_size) in Q8
    let mut blk = 0usize;
    while blk < n_blocks {
        let base = blk * block_size;
        let mut stride = 1usize;
        while stride < block_size {
            let mut i = 0usize;
            while i < block_size {
                let mut j = 0usize;
                while j < stride {
                    let a = data[base + i + j];
                    let b = data[base + i + j + stride];
                    data[base + i + j] = a.wrapping_add(b);
                    data[base + i + j + stride] = a.wrapping_sub(b);
                    j += 1;
                }
                i += stride << 1;
            }
            stride <<= 1;
        }
        let mut k = 0usize;
        while k < block_size {
            let scaled = ((data[base + k] as i64) << 8) / norm_q8;
            data[base + k] = scaled as i32;
            k += 1;
        }
        blk += 1;
    }
}

/// Zero-float DWM rank-one projection in Q16: `W' = W - alpha_q16 * (W . d_q16) (x) d_q16`.
pub fn dwm_project_q16(w_q16: &mut [i32], d_q16: &[i32], alpha_q16: i32, rows: usize, cols: usize) {
    let mut r = 0usize;
    while r < rows {
        let row_base = r * cols;
        let mut dot_q16: i64 = 0;
        let mut c = 0usize;
        while c < cols {
            dot_q16 += ((w_q16[row_base + c] as i64) * (d_q16[c] as i64)) >> 16;
            c += 1;
        }
        let k_q16 = (dot_q16 * (alpha_q16 as i64)) >> 16;
        let mut c2 = 0usize;
        while c2 < cols {
            let delta = (k_q16 * (d_q16[c2] as i64)) >> 16;
            w_q16[row_base + c2] = w_q16[row_base + c2].saturating_sub(delta as i32);
            c2 += 1;
        }
        r += 1;
    }
}
