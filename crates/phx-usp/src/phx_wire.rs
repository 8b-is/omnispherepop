//! PHX 64-Byte Wire Format, 13-Sentinel Hardware Doorbell, `PhxDispatchPacket`, and `VERIFY_PCC` Contract.

use crate::usp_core::{Dispatch, KernelArg};
use crate::usp_kernels::fnv1a_u32;

pub const PHX_SEAL_BYTE: u8 = 0x62;
pub const PHX_MALA_MODULUS: u8 = 108;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhxUspError {
    WitnessMismatch,
    NotPrintable,
    MalaBoundExceeded,
    InvalidDoorbell,
    DispatchFailed,
}

/// 13 Base-243 Sentinels (`243..=255`) repurposed directly as USP hardware doorbell codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Doorbell {
    MaSilence = 243,
    YieldHotSwap = 244,
    Om = 245,
    Ma = 246,
    Ni = 247,
    Pad = 248,
    Me = 249,
    Hung = 250,
    UnboundPoo = 251, // .oOo. Poo .oOo. — universal CORDIS/WST/GPU escape reset
    HeatTummo = 252,  // Aggressive SM partition
    HeatWater = 253,  // Efficient / damping SM partition
    VerifyPcc = 254,  // Mandatory safe-point full re-hash
    EmptyRet = 255,   // Pure read return
}

impl Doorbell {
    /// Deterministic integer `TwoHeats` SM-partition router (`FP_OPS = 0`).
    #[inline]
    #[must_use]
    pub const fn from_heat(tummo_u4: u8, water_u4: u8) -> Self {
        let t = (tummo_u4 & 0x0F) as u16;
        let w = (water_u4 & 0x0F) as u16;
        if t >= 3 * w && t > 0 {
            Self::HeatTummo
        } else if w >= 3 * t && w > 0 {
            Self::HeatWater
        } else {
            Self::Om
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_u8(b: u8) -> Option<Self> {
        match b {
            243 => Some(Self::MaSilence),
            244 => Some(Self::YieldHotSwap),
            245 => Some(Self::Om),
            246 => Some(Self::Ma),
            247 => Some(Self::Ni),
            248 => Some(Self::Pad),
            249 => Some(Self::Me),
            250 => Some(Self::Hung),
            251 => Some(Self::UnboundPoo),
            252 => Some(Self::HeatTummo),
            253 => Some(Self::HeatWater),
            254 => Some(Self::VerifyPcc),
            255 => Some(Self::EmptyRet),
            _ => None,
        }
    }

    /// Encode AMD bare-metal 32-bit doorbell: `(sentinel << 24) | (ring_idx & 0xFFFFFF)`.
    #[inline]
    #[must_use]
    pub const fn encode_aql_doorbell(self, ring_idx: u32) -> u32 {
        ((self as u32) << 24) | (ring_idx & 0x00FF_FFFF)
    }

    #[inline]
    #[must_use]
    pub const fn sm_partition(self) -> u8 {
        match self {
            Self::HeatTummo => 3,  // High-clock / aggressive partition
            Self::HeatWater => 1,  // Efficient / damping partition
            Self::UnboundPoo => 2, // Speculative / misaligned bypass partition
            _ => 0,                // Balanced / Om verified partition
        }
    }
}

/// 64-byte cache-line-aligned PHX Dispatch Frame (`bytes[0..4] = "PHX\x62"`, `bytes[63] = 0x62`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhxFrame64 {
    pub bytes: [u8; 64],
}

const _: () = assert!(core::mem::size_of::<PhxFrame64>() == 64);

impl PhxFrame64 {
    #[must_use]
    pub fn pack(
        action_tag: u32,
        snapshot_digest: [u8; 32],
        mala_step: u8,
        tummo_u4: u8,
        water_u4: u8,
        doorbell: Doorbell,
    ) -> Self {
        let mut bytes = [0u8; 64];
        bytes[0..4].copy_from_slice(&[0x50, 0x48, 0x58, PHX_SEAL_BYTE]); // "PHX\x62"
        bytes[4] = mala_step % PHX_MALA_MODULUS;
        bytes[5] = ((tummo_u4 & 0x0F) << 4) | (water_u4 & 0x0F);
        bytes[6] = doorbell as u8;
        bytes[7] = 0x01; // HELD bit set by producer; READ bit (0x02) set by consumer
        bytes[8..12].copy_from_slice(&action_tag.to_le_bytes());
        bytes[12..44].copy_from_slice(&snapshot_digest);
        // Deterministic Base-243 neutral fill in bytes[44..59]
        let mut i = 44;
        while i < 59 {
            bytes[i] = 121;
            i += 1;
        }
        let w = fnv1a_u32(&bytes[0..59]);
        bytes[59..63].copy_from_slice(&w.to_le_bytes());
        bytes[63] = PHX_SEAL_BYTE;
        Self { bytes }
    }

    #[must_use]
    pub fn sentinel(doorbell: Doorbell) -> Self {
        Self::pack(0, [0u8; 32], 0, 8, 8, doorbell)
    }

    #[inline]
    #[must_use]
    pub const fn mala_step(&self) -> u8 {
        self.bytes[4]
    }

    #[inline]
    #[must_use]
    pub const fn two_heats(&self) -> (u8, u8) {
        (self.bytes[5] >> 4, self.bytes[5] & 0x0F)
    }

    #[inline]
    #[must_use]
    pub const fn doorbell(&self) -> Doorbell {
        match Doorbell::from_u8(self.bytes[6]) {
            Some(d) => d,
            None => Doorbell::Om,
        }
    }

    #[inline]
    #[must_use]
    pub const fn witness_u32(&self) -> u32 {
        u32::from_le_bytes([
            self.bytes[59],
            self.bytes[60],
            self.bytes[61],
            self.bytes[62],
        ])
    }

    pub fn set_mala_step(&mut self, step: u8) {
        self.bytes[4] = step % PHX_MALA_MODULUS;
        self.reseal();
    }

    pub fn set_doorbell(&mut self, doorbell: Doorbell) {
        self.bytes[6] = doorbell as u8;
        self.reseal();
    }

    pub fn reseal(&mut self) {
        let w = fnv1a_u32(&self.bytes[0..59]);
        self.bytes[59..63].copy_from_slice(&w.to_le_bytes());
        self.bytes[63] = PHX_SEAL_BYTE;
    }

    pub fn check_spark_contract(&self) -> Result<(), PhxUspError> {
        if self.bytes[0..4] != [0x50, 0x48, 0x58, PHX_SEAL_BYTE]
            || self.bytes[63] != PHX_SEAL_BYTE
        {
            return Err(PhxUspError::WitnessMismatch);
        }
        if self.bytes[4] >= PHX_MALA_MODULUS {
            return Err(PhxUspError::MalaBoundExceeded);
        }
        if Doorbell::from_u8(self.bytes[6]).is_none() {
            return Err(PhxUspError::InvalidDoorbell);
        }
        if fnv1a_u32(&self.bytes[0..59]) != self.witness_u32() {
            return Err(PhxUspError::WitnessMismatch);
        }
        Ok(())
    }
}

/// 64-byte GPU-emitted ThoughtFrame carrying quantized reward/checksum + `PRINTABLE = HELD /\ READ` witness.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhxThoughtFrame64 {
    pub bytes: [u8; 64],
}

const _: () = assert!(core::mem::size_of::<PhxThoughtFrame64>() == 64);

impl PhxThoughtFrame64 {
    /// Deterministic construction from input packet + computed integer summary (`FP_OPS = 0`).
    #[must_use]
    pub fn from_compute(
        input: &PhxFrame64,
        checksum_i64: i64,
        scale_p: u16,
        scale_q: u16,
        trit_density_q16: u32,
    ) -> Self {
        let mut bytes = [0u8; 64];
        bytes[0..4].copy_from_slice(&[0x50, 0x48, 0x58, PHX_SEAL_BYTE]);
        bytes[4] = input.bytes[4]; // mala_step
        bytes[5] = input.bytes[5]; // TwoHeats
        bytes[6] = input.bytes[6]; // Doorbell
        bytes[7] = 0x03; // PRINTABLE = HELD (0x01) | READ (0x02)
        bytes[8..16].copy_from_slice(&checksum_i64.to_le_bytes());
        bytes[16..18].copy_from_slice(&scale_p.to_le_bytes());
        bytes[18..20].copy_from_slice(&scale_q.max(1).to_le_bytes());
        bytes[20..24].copy_from_slice(&trit_density_q16.to_le_bytes());
        bytes[24..56].copy_from_slice(&input.bytes[12..44]); // snapshot digest
        bytes[56..59].copy_from_slice(&[121, 121, 121]);
        let w = fnv1a_u32(&bytes[0..59]);
        bytes[59..63].copy_from_slice(&w.to_le_bytes());
        bytes[63] = PHX_SEAL_BYTE;
        Self { bytes }
    }

    #[inline]
    #[must_use]
    pub const fn is_printable(&self) -> bool {
        (self.bytes[7] & 0x03) == 0x03
    }

    #[inline]
    #[must_use]
    pub const fn witness_u32(&self) -> u32 {
        u32::from_le_bytes([
            self.bytes[59],
            self.bytes[60],
            self.bytes[61],
            self.bytes[62],
        ])
    }

    #[inline]
    #[must_use]
    pub const fn checksum_i64(&self) -> i64 {
        i64::from_le_bytes([
            self.bytes[8],
            self.bytes[9],
            self.bytes[10],
            self.bytes[11],
            self.bytes[12],
            self.bytes[13],
            self.bytes[14],
            self.bytes[15],
        ])
    }

    #[inline]
    #[must_use]
    pub const fn trit_density_q16(&self) -> u32 {
        u32::from_le_bytes([
            self.bytes[20],
            self.bytes[21],
            self.bytes[22],
            self.bytes[23],
        ])
    }

    pub fn verify(&self) -> Result<(), PhxUspError> {
        if !self.is_printable() {
            return Err(PhxUspError::NotPrintable);
        }
        if self.bytes[63] != PHX_SEAL_BYTE || fnv1a_u32(&self.bytes[0..59]) != self.witness_u32() {
            return Err(PhxUspError::WitnessMismatch);
        }
        Ok(())
    }
}

/// The ONLY argument-passing envelope for every USP dispatch.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhxDispatchPacket {
    pub frame: PhxFrame64,
    pub witness: u32,
}

impl PhxDispatchPacket {
    #[must_use]
    pub fn from_action(
        action_tag: u32,
        snapshot_digest: [u8; 32],
        mala_step: u8,
        two_heats: (u8, u8),
    ) -> Self {
        let db = Doorbell::from_heat(two_heats.0, two_heats.1);
        let frame = PhxFrame64::pack(
            action_tag,
            snapshot_digest,
            mala_step,
            two_heats.0,
            two_heats.1,
            db,
        );
        let witness = fnv1a_u32(&frame.bytes);
        Self { frame, witness }
    }

    pub fn verify(&self) -> Result<(), PhxUspError> {
        if fnv1a_u32(&self.frame.bytes) != self.witness {
            return Err(PhxUspError::WitnessMismatch);
        }
        self.frame.check_spark_contract()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhxDispatchReceipt {
    pub doorbell: Doorbell,
    pub input_witness: u32,
    pub output_frame: PhxThoughtFrame64,
    pub sm_partition: u8,
    pub aql_doorbell_word: u32,
}

/// Strict refinement of `Dispatch`: accepts one `PhxDispatchPacket`, unconditionally verifies `VERIFY_PCC`.
pub trait PhxDispatchable: Dispatch<Error = PhxUspError> {
    fn launch_phx(
        &mut self,
        packet: &PhxDispatchPacket,
        args: &[KernelArg<'_>],
    ) -> Result<PhxDispatchReceipt, PhxUspError>;

    fn verify_output(&self, out: &PhxThoughtFrame64) -> Result<PhxThoughtFrame64, PhxUspError> {
        out.verify()?;
        Ok(*out)
    }
}
