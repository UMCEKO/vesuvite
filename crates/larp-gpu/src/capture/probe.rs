#[allow(unused_imports)]
use super::*;

#[cfg(feature = "diagnostics")]
/// Pixels per side of the grid [`probe`] reads.
pub(super) const GRID: u32 = 4;
#[cfg(feature = "diagnostics")]
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
pub(super) const SLOT: u64 = 512;

#[cfg(all(windows, feature = "diagnostics"))]
/// Records copies of a grid of pixels of `texture` (8-bit color, in the
/// copy-source state) into a readback buffer, to tell black frames.
pub(crate) fn probe(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91) {
        return None;
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT * u64::from(GRID * GRID),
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
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        for i in 0..GRID * GRID {
            let (x, y) = (
                (2 * (i % GRID) + 1) * d.Width as u32 / (2 * GRID),
                (2 * (i / GRID) + 1) * d.Height / (2 * GRID),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * u64::from(i),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let pixel = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        Some(buffer)
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
/// Whether every pixel [`probe`] read is (near) black.
pub(crate) fn black(buffer: &ID3D12Resource) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished (every submission is waited for).
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let bytes =
            std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * u64::from(GRID * GRID)) as usize);
        let level = bytes
            .chunks(SLOT as usize)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .max()
            .unwrap_or(0);
        buffer.Unmap(0, None);
        let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        if levels.len() == 12 {
            levels.pop_front();
        }
        levels.push_back(level);
        level < 8
    }
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(crate) fn probe(cmd: larp_gpu_abi::CmdListHandle, image: larp_gpu_abi::ImageId) -> Option<larp_gpu_abi::BufferId> {
    use larp_gpu_abi::{
        Box3d, MemoryKind, MemoryPool, PlacedSubresourceFootprint, SubresourceFootprint, TextureCopyLocation,
    };
    let backend = crate::backend::backend()?;
    let d = backend.image_desc(image);
    if !matches!(d.format.0, 27..=29 | 87 | 90 | 91) {
        return None;
    }
    let buffer = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, SLOT * u64::from(GRID * GRID), false, false)
        .ok()?;
    for i in 0..GRID * GRID {
        let (x, y) = (
            (2 * (i % GRID) + 1) * d.width as u32 / (2 * GRID),
            (2 * (i / GRID) + 1) * d.height / (2 * GRID),
        );
        let to = TextureCopyLocation::PlacedFootprint {
            buffer,
            footprint: PlacedSubresourceFootprint {
                offset: SLOT * u64::from(i),
                footprint: SubresourceFootprint { format: d.format, width: 1, height: 1, depth: 1, row_pitch: 256 },
            },
        };
        let from = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
        let pixel = Box3d { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
        backend.cmd_copy_texture_region(cmd, &to, [0, 0, 0], &from, Some(pixel));
    }
    Some(buffer)
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(crate) fn black(buffer: larp_gpu_abi::BufferId) -> bool {
    let Some(backend) = crate::backend::backend() else { return false };
    let Some(data) = backend.buffer_mapped_ptr(buffer) else { return false };
    // SAFETY: probe copies finished and mapped buffer holds SLOT * GRID * GRID bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data, (SLOT * u64::from(GRID * GRID)) as usize) };
    let level = bytes
        .chunks(SLOT as usize)
        .flat_map(|pixel| pixel[..3].iter().copied())
        .max()
        .unwrap_or(0);
    let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    if levels.len() == 12 {
        levels.pop_front();
    }
    levels.push_back(level);
    level < 8
}

#[cfg(feature = "diagnostics")]
/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
pub(super) static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

#[cfg(feature = "diagnostics")]
pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}
