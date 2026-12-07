#[allow(unused_imports)]
use super::*;

impl Host {
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn read_back_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        // A piece of a heap of ours (`crate::heaps`): a copy fills what is
        // read from it.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::ReadBack,
            pool,
            size,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            note_buffer("read-back", &buffer, size);
            return Some(buffer);
        }
        crate::made::at("read-back buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                note_buffer("read-back", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no read-back buffer");
                None
            }
        }
    }

    /// A buffer in the upload heap, mapped for writing, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn upload_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        // A piece of a heap of ours (`crate::heaps`): the CPU fills what it
        // sends, so what the piece held before does not matter.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Upload,
            pool,
            size,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live upload buffer, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                note_buffer("upload", &buffer, size);
                return Some((buffer, data.cast()));
            }
        }
        crate::made::at("upload buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    note_buffer("upload", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

pub(super) const BUFFERS: u32 = 2;

/// The swap chain's back buffers: [`BUFFERS`], or more where Streamline's
/// frame generation owns it (`crate::slfg::buffers`).
pub(super) fn buffers() -> u32 {
    if crate::slfg::ready() { crate::slfg::buffers() } else { BUFFERS }
}

/// Whether the swap chain was made to present without waiting for the
/// screen's refresh and with tearing allowed (the system says it can:
/// `DXGI_FEATURE_PRESENT_ALLOW_TEARING`). A present that names it goes to the
/// screen when it is made, which a screen of variable refresh follows
/// (G-SYNC, FreeSync); one that does not is held to the fixed refresh, in a
/// window as on the whole screen. Set where the swap chain is made.
pub(super) static TEARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) static OVERSIZED_SWAPCHAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The swap chain's flags, at its making and at every resize (which must
/// name them again).
pub(super) fn swap_chain_flags() -> DXGI_SWAP_CHAIN_FLAG {
    if TEARING.load(Ordering::Relaxed) { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) }
}

/// The flags of a present at interval 0 ([`TEARING`]).
pub(crate) fn present_flags() -> DXGI_PRESENT {
    if TEARING.load(Ordering::Relaxed) { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) }
}

pub(super) struct Presenter {
    pub(super) swap_chain: IDXGISwapChain3,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: DXGI_FORMAT,
    pub(super) copy: HostList,
    /// With presents sent ahead ([`late`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    pub(super) ahead: Vec<(HostList, u64)>,
    pub(super) hwnd: HWND,
    pub(super) meter: Meter,
}
