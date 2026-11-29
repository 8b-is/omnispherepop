//! AllenAI #2 (`datamap-rs`) + #3 (`Dolma` Bloom Filter) bare-metal `#![no_std]` zero-float port:
//! interference-aware wave-memory dedup and fixed-ring inner-monologue trace curator.

use crate::splitmix64;

/// Stack-backed `no_std` Dolma-style Bloom Filter (`WORDS * 64` bits, 4 Kirsch-Mitzenmacher probes).
#[derive(Clone, Debug)]
pub struct DolmaBloom<const WORDS: usize> {
    bits: [u64; WORDS],
    inserts: u64,
}

impl<const WORDS: usize> Default for DolmaBloom<WORDS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const WORDS: usize> DolmaBloom<WORDS> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bits: [0u64; WORDS],
            inserts: 0,
        }
    }

    #[inline]
    fn hashes(bytes: &[u8]) -> (u64, u64) {
        let mut h1: u64 = 0xCBF2_9CE4_8422_2325;
        let mut i = 0usize;
        while i < bytes.len() {
            h1 ^= bytes[i] as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01B3);
            i += 1;
        }
        let h2 = splitmix64(h1 ^ (bytes.len() as u64)) | 1;
        (h1, h2)
    }

    /// Insert `bytes` into the Bloom filter. Returns `true` if ALL 4 bits were already set (probable duplicate).
    pub fn check_and_insert(&mut self, bytes: &[u8]) -> bool {
        let total_bits = (WORDS as u64) * 64;
        if total_bits == 0 {
            return false;
        }
        let (h1, h2) = Self::hashes(bytes);
        let mut already_present = true;
        let mut k = 0u64;
        while k < 4 {
            let bit_idx = h1.wrapping_add(k.wrapping_mul(h2)) % total_bits;
            let word = (bit_idx >> 6) as usize;
            let mask = 1u64 << (bit_idx & 63);
            if (self.bits[word] & mask) == 0 {
                already_present = false;
                self.bits[word] |= mask;
            }
            k += 1;
        }
        if !already_present {
            self.inserts += 1;
        }
        already_present
    }

    #[must_use]
    pub fn contains(&self, bytes: &[u8]) -> bool {
        let total_bits = (WORDS as u64) * 64;
        if total_bits == 0 {
            return false;
        }
        let (h1, h2) = Self::hashes(bytes);
        let mut k = 0u64;
        while k < 4 {
            let bit_idx = h1.wrapping_add(k.wrapping_mul(h2)) % total_bits;
            let word = (bit_idx >> 6) as usize;
            let mask = 1u64 << (bit_idx & 63);
            if (self.bits[word] & mask) == 0 {
                return false;
            }
            k += 1;
        }
        true
    }

    #[must_use]
    pub const fn unique_inserts(&self) -> u64 {
        self.inserts
    }
}

/// Curated 64-byte PHX trace entry annotated with Q16 salience and printable witness status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceRecord {
    pub frame: [u8; 64],
    pub salience_q16: i32,
    pub printable: bool,
}

impl Default for TraceRecord {
    fn default() -> Self {
        Self {
            frame: [0u8; 64],
            salience_q16: 0,
            printable: false,
        }
    }
}

/// Fixed-capacity `#![no_std]` `datamap-rs`-inspired streaming trace curator (zero Rayon, zero heap).
pub struct DatamapRing<const CAP: usize, const BLOOM_WORDS: usize> {
    ring: [TraceRecord; CAP],
    head: usize,
    len: usize,
    bloom: DolmaBloom<BLOOM_WORDS>,
    pub dropped_duplicates: u64,
    pub dropped_low_salience: u64,
}

impl<const CAP: usize, const BLOOM_WORDS: usize> Default for DatamapRing<CAP, BLOOM_WORDS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize, const BLOOM_WORDS: usize> DatamapRing<CAP, BLOOM_WORDS> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ring: [TraceRecord {
                frame: [0u8; 64],
                salience_q16: 0,
                printable: false,
            }; CAP],
            head: 0,
            len: 0,
            bloom: DolmaBloom::new(),
            dropped_duplicates: 0,
            dropped_low_salience: 0,
        }
    }

    /// Filter + dedup + annotate + enqueue a 64B PHX trace (`min_salience_q16` gate).
    pub fn ingest(&mut self, frame: [u8; 64], salience_q16: i32, min_salience_q16: i32) -> bool {
        if salience_q16 < min_salience_q16 || frame[63] != 0x62 {
            self.dropped_low_salience += 1;
            return false;
        }
        if self.bloom.check_and_insert(&frame) {
            self.dropped_duplicates += 1;
            return false;
        }
        if CAP == 0 {
            return false;
        }
        let slot = (self.head + self.len) % CAP;
        self.ring[slot] = TraceRecord {
            frame,
            salience_q16,
            printable: (frame[7] & 0x03) == 0x03,
        };
        if self.len < CAP {
            self.len += 1;
        } else {
            self.head = (self.head + 1) % CAP;
        }
        true
    }

    pub fn pop(&mut self) -> Option<TraceRecord> {
        if self.len == 0 {
            return None;
        }
        let rec = self.ring[self.head];
        self.head = (self.head + 1) % CAP;
        self.len -= 1;
        Some(rec)
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}
