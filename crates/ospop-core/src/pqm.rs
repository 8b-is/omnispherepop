//! Exact zero-float `p/q * 2^m` grouped ternary and Progressive 2-Plane Any-Rate integer kernels.
//!
//! Matches `kernels/triton/pqm_anyrate2_triton.py` and the AyeOS/Smart-Tree `pqm_trit_kernel.py` v2
//! wire contract bit-for-bit:
//! - Balanced ternary weights `w in {-1, 0, +1}` (`i8`)
//! - Reduced positive per-group rational scale `(p, q)` (`i32`, `gcd(p, q) == 1`) + dyadic exponent `m` (`i16`)
//! - Pure-`i64` base-`2^24` two-limb Euclidean division with round-to-nearest ties-to-even (RNE)
//!   supporting `|acc| <= 2^37`, `1 <= p, q <= 2^31 - 1`, `m in [-62, +31]` with zero `i64` overflow.

/// Exact pure-`i64` base-`2^24` two-limb Euclidean division with round-to-nearest ties-to-even (RNE).
///
/// Computes `round_rne(acc * (p / q) * 2^m)` without floating-point arithmetic and without
/// overflowing `i64` for all `|acc| <= 2^37`, `1 <= p, q <= i32::MAX`, and `m in [-62, +31]`
/// (provided the final rounded output fits in `i64`).
#[inline]
pub fn pqm_scale_rne_i64(acc: i64, p: i32, q: i32, m: i16) -> i64 {
    if acc == 0 || p <= 0 || q <= 0 {
        return 0;
    }
    let neg = acc < 0;
    let a = acc.unsigned_abs() as i64;
    let p64 = p as i64;
    let q64 = q as i64;
    let m64 = m as i64;

    let a_hi = a >> 24;
    let a_lo = a & 0xFF_FFFF;
    let hi_p = a_hi.wrapping_mul(p64);
    let lo_p = a_lo.wrapping_mul(p64);

    let q_hi = hi_p / q64;
    let r_hi = hi_p - q_hi * q64;
    let mid = (r_hi << 24) + lo_p;
    let q_lo = mid / q64;
    let rem = mid - q_lo * q64;

    let q_hi_n = q_hi + (q_lo >> 24);
    let q_lo_n = q_lo & 0xFF_FFFF;

    let res = if m64 == 0 {
        let val = (q_hi_n << 24) + q_lo_n;
        let twice_r = rem << 1;
        let ru = (twice_r > q64) || (twice_r == q64 && (val & 1) != 0);
        val + (ru as i64)
    } else if m64 > 0 {
        let shift = (m64.min(31)) as u32;
        let rem_s = rem << shift;
        let add_q = rem_s / q64;
        let rem2 = rem_s - add_q * q64;
        let val = (((q_hi_n << 24) + q_lo_n).wrapping_shl(shift)).wrapping_add(add_q);
        let twice_r = rem2 << 1;
        let ru = (twice_r > q64) || (twice_r == q64 && (val & 1) != 0);
        val.wrapping_add(ru as i64)
    } else {
        let k = (-m64).min(62) as u32;
        if k <= 24 {
            let val = (q_hi_n.wrapping_shl(24 - k)).wrapping_add(q_lo_n >> k);
            let mask = (1i64 << k) - 1;
            let frac = q_lo_n & mask;
            let half = 1i64 << (k - 1);
            let ru = (frac > half) || (frac == half && (rem != 0 || (val & 1) != 0));
            val + (ru as i64)
        } else {
            let k2 = k - 24;
            let val = q_hi_n >> k2;
            let mask2 = (1i64 << k2) - 1;
            let hi_frac = q_hi_n & mask2;
            let half2 = 1i64 << (k2 - 1);
            let sticky = q_lo_n != 0 || rem != 0;
            let ru = (hi_frac > half2) || (hi_frac == half2 && (sticky || (val & 1) != 0));
            val + (ru as i64)
        }
    };
    if neg {
        res.wrapping_neg()
    } else {
        res
    }
}

/// Pure-integer 1-plane (`1.6 bpw`) grouped `p/q * 2^m` Q16.16 ternary dot product.
pub fn pqm_anyrate1_dot_q16(
    x_q16: &[i64],
    w0: &[i8],
    p0: &[i32],
    q0: &[i32],
    m0: &[i16],
    group_size: usize,
) -> i64 {
    assert!(group_size > 0, "group_size must be > 0");
    assert_eq!(x_q16.len(), w0.len());
    let groups = x_q16.len().div_ceil(group_size);
    assert!(p0.len() >= groups && q0.len() >= groups && m0.len() >= groups);

    let mut total = 0i64;
    for g in 0..groups {
        let start = g * group_size;
        let end = (start + group_size).min(x_q16.len());
        let mut acc0 = 0i64;
        for (&x, &w) in x_q16[start..end].iter().zip(&w0[start..end]) {
            acc0 += (w as i64) * x;
        }
        total = total.wrapping_add(pqm_scale_rne_i64(acc0, p0[g], q0[g], m0[g]));
    }
    total
}

/// Pure-integer fused 2-plane (`3.2 bpw`) Progressive Residual Any-Rate grouped `p/q * 2^m` dot product.
///
/// Single pass over `x_q16`, accumulating both plane 0 and residual plane 1 in exact `i64`
/// with bit-exact parity to `pqm_anyrate2_g64_kernel` in `kernels/triton/pqm_anyrate2_triton.py`.
#[allow(clippy::too_many_arguments)]
pub fn pqm_anyrate2_dot_q16(
    x_q16: &[i64],
    w0: &[i8],
    p0: &[i32],
    q0: &[i32],
    m0: &[i16],
    w1: &[i8],
    p1: &[i32],
    q1: &[i32],
    m1: &[i16],
    group_size: usize,
) -> i64 {
    assert!(group_size > 0, "group_size must be > 0");
    assert_eq!(x_q16.len(), w0.len());
    assert_eq!(x_q16.len(), w1.len());
    let groups = x_q16.len().div_ceil(group_size);
    assert!(
        p0.len() >= groups
            && q0.len() >= groups
            && m0.len() >= groups
            && p1.len() >= groups
            && q1.len() >= groups
            && m1.len() >= groups
    );

    let mut total = 0i64;
    for g in 0..groups {
        let start = g * group_size;
        let end = (start + group_size).min(x_q16.len());
        let mut acc0 = 0i64;
        let mut acc1 = 0i64;
        for ((&x, &t0), &t1) in x_q16[start..end]
            .iter()
            .zip(&w0[start..end])
            .zip(&w1[start..end])
        {
            acc0 += (t0 as i64) * x;
            acc1 += (t1 as i64) * x;
        }
        total = total.wrapping_add(pqm_scale_rne_i64(acc0, p0[g], q0[g], m0[g]));
        total = total.wrapping_add(pqm_scale_rne_i64(acc1, p1[g], q1[g], m1[g]));
    }
    total
}

/// Reduce a positive `(p, q)` pair by Euclidean GCD.
#[inline]
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Convert a positive `f32` scale into reduced positive `(p, q, m)` using highly-composite
/// denominator `q_base = 60060` (`2^2 * 3 * 5 * 7 * 11 * 13`) matching `quantize_weight_pqm_anyrate_fast`.
pub fn float_to_pqm(scale: f32) -> (i32, i32, i16) {
    const Q_BASE: u64 = 60_060;
    if !scale.is_finite() || scale <= 0.0 {
        return (0, 1, 0);
    }
    let m_exp = (scale.log2().floor() as i32).clamp(-62, 31);
    let mant = (scale as f64) * 2.0f64.powi(-m_exp);
    let p_raw = (mant * (Q_BASE as f64)).round().max(1.0) as u64;
    let g = gcd_u64(p_raw, Q_BASE);
    ((p_raw / g) as i32, (Q_BASE / g) as i32, m_exp as i16)
}

/// Quantized 2-plane `p/q * 2^m` representation of a single weight row.
#[derive(Debug, Clone)]
pub struct PqmAnyRate2Row {
    pub w0: Vec<i8>,
    pub p0: Vec<i32>,
    pub q0: Vec<i32>,
    pub m0: Vec<i16>,
    pub w1: Vec<i8>,
    pub p1: Vec<i32>,
    pub q1: Vec<i32>,
    pub m1: Vec<i16>,
    pub group_size: usize,
}

/// Quantize a flat `f32` weight row into 2 progressive balanced-ternary planes with exact `p/q * 2^m` scales.
pub fn quantize_row_pqm_anyrate2(weights: &[f32], group_size: usize) -> PqmAnyRate2Row {
    assert!(group_size > 0, "group_size must be > 0");
    let k = weights.len();
    let groups = k.div_ceil(group_size);
    let mut res = weights.to_vec();

    let mut w_planes = [vec![0i8; k], vec![0i8; k]];
    let mut p_planes = [vec![0i32; groups], vec![0i32; groups]];
    let mut q_planes = [vec![1i32; groups], vec![1i32; groups]];
    let mut m_planes = [vec![0i16; groups], vec![0i16; groups]];

    for pl in 0..2 {
        for g in 0..groups {
            let start = g * group_size;
            let end = (start + group_size).min(k);
            let slice = &mut res[start..end];
            let abs_mean =
                (slice.iter().map(|v| v.abs()).sum::<f32>() / (slice.len() as f32)).max(1e-8);
            let mut dot_wt = 0.0f32;
            let mut nnz = 0u32;
            for (i, &val) in slice.iter().enumerate() {
                let t = (val / abs_mean).round().clamp(-1.0, 1.0) as i8;
                w_planes[pl][start + i] = t;
                if t != 0 {
                    dot_wt += val * (t as f32);
                    nnz += 1;
                }
            }
            let alpha = if nnz > 0 {
                (dot_wt / (nnz as f32)).max(0.0)
            } else {
                0.0
            };
            let (p, q, m) = float_to_pqm(alpha);
            p_planes[pl][g] = p;
            q_planes[pl][g] = q;
            m_planes[pl][g] = m;
            let alpha_exact = if p > 0 {
                ((p as f64 / q as f64) * 2.0f64.powi(m as i32)) as f32
            } else {
                0.0
            };
            for (i, slot) in slice.iter_mut().enumerate() {
                *slot -= (w_planes[pl][start + i] as f32) * alpha_exact;
            }
        }
    }

    let [w0, w1] = w_planes;
    let [p0, p1] = p_planes;
    let [q0, q1] = q_planes;
    let [m0, m1] = m_planes;
    PqmAnyRate2Row {
        w0,
        p0,
        q0,
        m0,
        w1,
        p1,
        q1,
        m1,
        group_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact `i128` arbitrary-width reference for `round_rne(acc * p * 2^m / q)`.
    fn oracle_i128_rne(acc: i64, p: i32, q: i32, m: i16) -> i64 {
        if acc == 0 || p <= 0 || q <= 0 {
            return 0;
        }
        let neg = acc < 0;
        let a = (acc as i128).unsigned_abs();
        let p_u = p as u128;
        let q_u = q as u128;
        let (num, den) = if m >= 0 {
            ((a * p_u) << (m as u32), q_u)
        } else {
            (a * p_u, q_u << ((-m) as u32))
        };
        let quot = num / den;
        let rem = num % den;
        let twice_r = rem << 1;
        let round_up = twice_r > den || (twice_r == den && (quot & 1) != 0);
        let mag = (quot + u128::from(round_up)) as i64;
        if neg {
            -mag
        } else {
            mag
        }
    }

    #[test]
    fn pqm_scale_rne_matches_i128_oracle_on_swiglu_and_ties() {
        let cases: &[(i64, i32, i32, i16)] = &[
            (0, 1, 1, 0),
            (1, 1, 2, 0),
            (3, 1, 2, 0),
            (-1, 1, 2, 0),
            (-3, 1, 2, 0),
            (5, 1, 2, 0),
            (1, 1, 1, -1),
            (3, 1, 1, -1),
            (-3, 1, 1, -1),
            (1 << 24, 1, 1, -25),
            (3 << 24, 1, 1, -25),
            ((1 << 24) + 1, 1, 1, -25),
            (1 << 37, i32::MAX, i32::MAX, 0),
            (-(1 << 37), i32::MAX, 1, -24),
            (1 << 37, i32::MAX, 1, -62),
            // Adversarial SwiGLU |x| = 4096 in Q16.16 * 64 trits = 2^34
            (64 * 4096 * 65536, 1_500_000_000, 1_000_000_007, -12),
            (-64 * 4096 * 65536, i32::MAX, i32::MAX - 1, -24),
            (64 * 4096 * 65536, i32::MAX, i32::MAX, 3),
            (64 * 4096 * 65536, i32::MAX, 3, -12),
        ];
        for &(acc, p, q, m) in cases {
            assert_eq!(
                pqm_scale_rne_i64(acc, p, q, m),
                oracle_i128_rne(acc, p, q, m),
                "mismatch for ({acc}, {p}, {q}, {m})"
            );
        }

        // 10,000 deterministic LCG stress vectors across the full domain
        let mut state: u64 = 0x2026_1128_8B15_C0DE;
        let mut next_u64 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        for _ in 0..10_000 {
            let bits = (next_u64() % 37 + 1) as u32;
            let raw = (next_u64() & ((1u64 << bits) - 1)) as i64;
            let acc = if (next_u64() & 1) == 0 { raw } else { -raw };
            let p = ((next_u64() % (i32::MAX as u64 - 1)) + 1) as i32;
            let q = ((next_u64() % (i32::MAX as u64 - 1)) + 1) as i32;
            let m = ((next_u64() % 79) as i16) - 62; // [-62, +16]
                                                     // Skip cases whose mathematical output exceeds i64 range
            let log_est = (acc.unsigned_abs().max(1).ilog2() as i32) + (p.ilog2() as i32)
                - (q.ilog2() as i32)
                + (m as i32);
            if log_est >= 59 {
                continue;
            }
            assert_eq!(
                pqm_scale_rne_i64(acc, p, q, m),
                oracle_i128_rne(acc, p, q, m),
                "stress mismatch for ({acc}, {p}, {q}, {m})"
            );
        }
    }

    #[test]
    fn pqm_anyrate2_beats_1plane_on_dot_accuracy() {
        let weights: Vec<f32> = (0..256)
            .map(|i| ((i as f32) * 0.37).sin() * 0.08 + ((i as f32) * 0.11).cos() * 0.03)
            .collect();
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.23).cos() * 1.5).collect();
        let x_q16: Vec<i64> = x.iter().map(|&v| (v * 65536.0).round() as i64).collect();
        let fp_dot: f32 = weights.iter().zip(&x).map(|(w, xv)| w * xv).sum();

        let row = quantize_row_pqm_anyrate2(&weights, 64);
        let y1 =
            pqm_anyrate1_dot_q16(&x_q16, &row.w0, &row.p0, &row.q0, &row.m0, 64) as f32 / 65536.0;
        let y2 = pqm_anyrate2_dot_q16(
            &x_q16, &row.w0, &row.p0, &row.q0, &row.m0, &row.w1, &row.p1, &row.q1, &row.m1, 64,
        ) as f32
            / 65536.0;

        let err1 = (y1 - fp_dot).abs();
        let err2 = (y2 - fp_dot).abs();
        assert!(
            err2 < err1,
            "2-plane error ({err2}) should beat 1-plane error ({err1})"
        );
    }
}
