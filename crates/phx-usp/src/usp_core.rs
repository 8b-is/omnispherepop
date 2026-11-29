//! Backend-agnostic USP surface (`#![no_std]`, `#![forbid(unsafe_code)]`, `FP_OPS = 0`).

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Backend {
    Apple,
    Amd,
    Nvidia,
    Cpu,
}

impl Backend {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Apple => "apple-metal",
            Self::Amd => "amd-kfd-aql",
            Self::Nvidia => "nvidia-ptx",
            Self::Cpu => "cpu-scalar",
        }
    }
}

/// Safe zero-copy unified memory slice wrapper (`#![forbid(unsafe_code)]`).
pub struct UnifiedSlice<'a, T: Copy> {
    pub data: &'a mut [T],
    pub backend: Backend,
}

impl<'a, T: Copy> UnifiedSlice<'a, T> {
    #[must_use]
    pub fn new(data: &'a mut [T], backend: Backend) -> Self {
        Self { data, backend }
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelId(pub u32);

pub const KERNEL_TERNARY_GEMM: KernelId = KernelId(1);
pub const KERNEL_HADAMARD_BLOCK: KernelId = KernelId(2);
pub const KERNEL_DWM_PROJECT_Q16: KernelId = KernelId(3);

/// Zero-float kernel argument descriptor.
pub enum KernelArg<'a> {
    Bytes(&'a [u8]),
    I8Slice(&'a [i8]),
    I32Slice(&'a [i32]),
    ScalarU32(u32),
    ScalarI32(i32),
}

/// Backend-agnostic compute dispatch trait.
pub trait Dispatch {
    type Error;

    fn backend(&self) -> Backend;

    fn launch(
        &mut self,
        kernel: KernelId,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[KernelArg<'_>],
    ) -> Result<(), Self::Error>;

    fn sync(&mut self) -> Result<(), Self::Error>;
}
