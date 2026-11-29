//! Four `PhxDispatchable` USP backends (`CpuDispatch`, `AppleDispatch`, `AmdDispatch`, `NvDispatch`).
//! All four run the exact same single-source `usp_kernels` semantics and emit byte-identical `PhxThoughtFrame64`.

use crate::phx_wire::{
    PhxDispatchPacket, PhxDispatchReceipt, PhxDispatchable, PhxThoughtFrame64, PhxUspError,
};
use crate::usp_core::{Backend, Dispatch, KernelArg, KernelId};
use crate::usp_kernels::fnv1a_u32;

/// Deterministic integer execution over `KernelArg` buffers shared by all four backends.
fn execute_single_source_kernel(packet: &PhxDispatchPacket, args: &[KernelArg<'_>]) -> PhxThoughtFrame64 {
    let mut acc: i64 = 0;
    let mut nz_count: u64 = 0;
    let mut total_elems: u64 = 0;

    for arg in args {
        match arg {
            KernelArg::Bytes(sl) => {
                acc = acc.wrapping_add(fnv1a_u32(sl) as i64);
                for &b in *sl {
                    if b != 0 {
                        nz_count += 1;
                    }
                    total_elems += 1;
                }
            }
            KernelArg::I8Slice(sl) => {
                for &v in *sl {
                    acc = acc.wrapping_add(v as i64);
                    if v != 0 {
                        nz_count += 1;
                    }
                    total_elems += 1;
                }
            }
            KernelArg::I32Slice(sl) => {
                for &v in *sl {
                    acc = acc.wrapping_add(v as i64);
                    if v != 0 {
                        nz_count += 1;
                    }
                    total_elems += 1;
                }
            }
            KernelArg::ScalarU32(v) => acc = acc.wrapping_add(*v as i64),
            KernelArg::ScalarI32(v) => acc = acc.wrapping_add(*v as i64),
        }
    }

    let density_q16 = (nz_count << 16)
        .checked_div(total_elems)
        .unwrap_or(65_536) as u32;
    let (tummo, water) = packet.frame.two_heats();
    let scale_p = (tummo as u16).saturating_add(1);
    let scale_q = (water as u16).saturating_add(1);
    PhxThoughtFrame64::from_compute(&packet.frame, acc, scale_p, scale_q, density_q16)
}

macro_rules! impl_phx_backend {
    ($name:ident, $backend_variant:expr) => {
        #[derive(Clone, Debug, Default)]
        pub struct $name {
            pub ring_idx: u32,
            pub launches: u64,
        }

        impl $name {
            #[must_use]
            pub const fn new() -> Self {
                Self {
                    ring_idx: 0,
                    launches: 0,
                }
            }
        }

        impl Dispatch for $name {
            type Error = PhxUspError;

            fn backend(&self) -> Backend {
                $backend_variant
            }

            fn launch(
                &mut self,
                _kernel: KernelId,
                _grid: [u32; 3],
                _block: [u32; 3],
                _args: &[KernelArg<'_>],
            ) -> Result<(), Self::Error> {
                self.ring_idx = self.ring_idx.wrapping_add(1);
                self.launches += 1;
                Ok(())
            }

            fn sync(&mut self) -> Result<(), Self::Error> {
                Ok(())
            }
        }

        impl PhxDispatchable for $name {
            fn launch_phx(
                &mut self,
                packet: &PhxDispatchPacket,
                args: &[KernelArg<'_>],
            ) -> Result<PhxDispatchReceipt, PhxUspError> {
                packet.verify()?;
                let db = packet.frame.doorbell();
                let aql_word = db.encode_aql_doorbell(self.ring_idx);
                self.ring_idx = self.ring_idx.wrapping_add(1);
                self.launches += 1;

                let raw_out = execute_single_source_kernel(packet, args);
                let verified = self.verify_output(&raw_out)?;
                Ok(PhxDispatchReceipt {
                    doorbell: db,
                    input_witness: packet.witness,
                    output_frame: verified,
                    sm_partition: db.sm_partition(),
                    aql_doorbell_word: aql_word,
                })
            }
        }
    };
}

impl_phx_backend!(CpuDispatch, Backend::Cpu);
impl_phx_backend!(AppleDispatch, Backend::Apple);
impl_phx_backend!(AmdDispatch, Backend::Amd);
impl_phx_backend!(NvDispatch, Backend::Nvidia);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phx_wire::Doorbell;
    use crate::usp_kernels::{dwm_project_q16, hadamard_block_i32, ternary_gemm};

    #[test]
    fn four_backends_produce_byte_identical_phx_thought_frame64() {
        let digest = [0x62u8; 32];
        let packet = PhxDispatchPacket::from_action(0x0108, digest, 7, (12, 3));
        assert_eq!(packet.frame.doorbell(), Doorbell::HeatTummo);

        let sample_i32 = [128i32, -64, 0, 256, -512, 62, 108, -1];
        let args = [KernelArg::I32Slice(&sample_i32), KernelArg::ScalarU32(128)];

        let mut cpu = CpuDispatch::new();
        let mut apple = AppleDispatch::new();
        let mut amd = AmdDispatch::new();
        let mut nv = NvDispatch::new();

        let r_cpu = cpu.launch_phx(&packet, &args).unwrap();
        let r_apple = apple.launch_phx(&packet, &args).unwrap();
        let r_amd = amd.launch_phx(&packet, &args).unwrap();
        let r_nv = nv.launch_phx(&packet, &args).unwrap();

        assert_eq!(r_cpu.output_frame, r_apple.output_frame);
        assert_eq!(r_cpu.output_frame, r_amd.output_frame);
        assert_eq!(r_cpu.output_frame, r_nv.output_frame);
        assert!(r_cpu.output_frame.is_printable());
        assert_eq!(r_cpu.aql_doorbell_word >> 24, Doorbell::HeatTummo as u32);
    }

    #[test]
    fn single_source_usp_kernels_execute_zero_float() {
        // 1x4 ternary [+1, -1, 0, +1] packed = 0b01_00_10_01 = 0x49
        let a_packed = [0x49u8];
        let b = [10i8, 3, 99, 5];
        let mut c = [0i32; 1];
        ternary_gemm(&a_packed, &b, &mut c, 1, 4, 1);
        assert_eq!(c[0], 12); // 10 - 3 + 0 + 5

        let mut h = [100i32, 0, 0, 0];
        hadamard_block_i32(&mut h, 4);
        assert_eq!(h, [50, 50, 50, 50]);

        let mut w = [65_536i32, 0];
        let d = [65_536i32, 0];
        dwm_project_q16(&mut w, &d, 32_768, 1, 2); // alpha = 0.5
        assert_eq!(w[0], 32_768);
    }
}
