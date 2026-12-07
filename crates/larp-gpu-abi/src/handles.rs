use core::num::NonZeroU64;

macro_rules! define_handle {
    ($name:ident) => {
        #[repr(transparent)]
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
        pub struct $name(pub NonZeroU64);

        impl $name {
            #[inline]
            pub const fn from_parts(index: u32, generation: u32) -> Self {
                let g = if generation == 0 { 1 } else { generation };
                // Non-zero upper 32 bits guarantee NonZeroU64::new_unchecked safety.
                let raw = ((g as u64) << 32) | (index as u64);
                Self(unsafe { NonZeroU64::new_unchecked(raw) })
            }

            #[inline]
            pub const fn index(self) -> u32 {
                self.0.get() as u32
            }

            #[inline]
            pub const fn generation(self) -> u32 {
                (self.0.get() >> 32) as u32
            }

            #[inline]
            pub const fn raw(self) -> u64 {
                self.0.get()
            }

            #[inline]
            pub const fn from_raw(raw: u64) -> Option<Self> {
                match NonZeroU64::new(raw) {
                    Some(nz) => Some(Self(nz)),
                    None => None,
                }
            }
        }

        const _: () = assert!(size_of::<$name>() == 8);
    };
}

define_handle!(BufferId);
define_handle!(ImageId);
define_handle!(HeapId);
define_handle!(DescHeapHandle);
define_handle!(PipelineId);
define_handle!(CmdListHandle);
define_handle!(FenceHandle);
define_handle!(AccelStructHandle);
define_handle!(SwapchainHandle);
define_handle!(QueryPoolHandle);
define_handle!(CmdSigHandle);
define_handle!(UpscalerHandle);
define_handle!(FrameGenHandle);
