#[allow(unused_imports)]
use super::*;

/// Records a copy of `texture` (in the copy-source state) into a
/// readback buffer.
#[cfg(windows)]
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    read_back_of(device, list, texture, 0)
}

#[cfg(windows)]
pub(super) fn read_back_of(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    sub: u32,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    // SAFETY: a live texture; outputs for one subresource.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            sub,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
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
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

/// Saves a frame read back by [`read_back`] (8-bit color only).
#[cfg(windows)]
pub(crate) fn save_read_back(
    frame: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let f = footprint.Footprint;
    let bgra = match f.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
        other => {
            tracing::warn!(format = other.0, "capture: picture not saved; not 8-bit colour");
            return;
        }
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (every submission is waited for); the
    // mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let len = f.RowPitch as usize * f.Height as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        save(frame, f.Width, f.Height, f.RowPitch as usize, bgra, rows);
        buffer.Unmap(0, None);
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn read_back(
    cmd: larp_gpu_abi::CmdListHandle,
    image: larp_gpu_abi::ImageId,
) -> Option<(larp_gpu_abi::BufferId, larp_gpu_abi::PlacedSubresourceFootprint)> {
    read_back_of(cmd, image, 0)
}

#[cfg(target_os = "linux")]
pub(super) fn read_back_of(
    cmd: larp_gpu_abi::CmdListHandle,
    image: larp_gpu_abi::ImageId,
    sub: u32,
) -> Option<(larp_gpu_abi::BufferId, larp_gpu_abi::PlacedSubresourceFootprint)> {
    use larp_gpu_abi::{MemoryKind, MemoryPool, PlacedSubresourceFootprint, TextureCopyLocation};
    let backend = crate::backend::backend()?;
    let desc = backend.image_desc(image);
    let mut footprint = PlacedSubresourceFootprint::default();
    let total = backend.copyable_footprints(&desc, sub, 1, 0, std::slice::from_mut(&mut footprint));
    if total == 0 {
        return None;
    }
    let buffer = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, total, false, false).ok()?;
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer, footprint },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image, subresource: sub },
        None,
    );
    Some((buffer, footprint))
}

#[cfg(target_os = "linux")]
pub(super) fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

#[cfg(target_os = "linux")]
pub(super) fn ufloat_to_f32(bits: u32, mantissa_bits: u32) -> f32 {
    let mant_mask = (1u32 << mantissa_bits) - 1;
    let exp = ((bits >> mantissa_bits) & 0x1f) as i32;
    let man = (bits & mant_mask) as f32;
    let scale = (1u32 << mantissa_bits) as f32;
    match exp {
        0 => (man / scale) * 2f32.powi(-14),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / scale) * 2f32.powi(e - 15),
    }
}

#[cfg(target_os = "linux")]
pub(super) fn rgb9e5_to_f32(v: u32) -> [f32; 3] {
    let r = (v & 0x1ff) as f32;
    let g = ((v >> 9) & 0x1ff) as f32;
    let b = ((v >> 18) & 0x1ff) as f32;
    let exp = ((v >> 27) & 0x1f) as i32;
    let scale = 2.0f32.powi(exp - 15 - 9);
    [r * scale, g * scale, b * scale]
}

#[cfg(target_os = "linux")]
pub(crate) fn format_bpp(format: larp_gpu_abi::DxgiFormat) -> Option<u32> {
    use larp_gpu_abi::DxgiFormat;
    match format {
        DxgiFormat::R8_UNORM => Some(1),
        DxgiFormat::R16_FLOAT => Some(2),
        DxgiFormat::R8G8B8A8_TYPELESS
        | DxgiFormat::R8G8B8A8_UNORM
        | DxgiFormat::R8G8B8A8_UNORM_SRGB
        | DxgiFormat::B8G8R8A8_UNORM
        | DxgiFormat::B8G8R8A8_TYPELESS
        | DxgiFormat::B8G8R8A8_UNORM_SRGB
        | DxgiFormat::R10G10B10A2_TYPELESS
        | DxgiFormat::R10G10B10A2_UNORM
        | DxgiFormat::R10G10B10A2_UINT
        | DxgiFormat::R11G11B10_FLOAT
        | DxgiFormat::R16G16_FLOAT
        | DxgiFormat::R32_FLOAT
        | DxgiFormat::R32_UINT
        | DxgiFormat::R9G9B9E5_SHAREDEXP => Some(4),
        DxgiFormat::R16G16B16A16_TYPELESS | DxgiFormat::R16G16B16A16_FLOAT => Some(8),
        DxgiFormat::R32G32B32A32_TYPELESS | DxgiFormat::R32G32B32A32_FLOAT => Some(16),
        _ => None,
    }
}

#[cfg(target_os = "linux")]
pub(super) fn rows_to_rgba8(
    format: larp_gpu_abi::DxgiFormat,
    width: u32,
    height: u32,
    row_pitch: usize,
    rows: &[u8],
) -> Option<Vec<u8>> {
    use larp_gpu_abi::DxgiFormat;
    let (w, h) = (width as usize, height as usize);
    let mut rgba = Vec::with_capacity(w.saturating_mul(h).saturating_mul(4));
    match format {
        DxgiFormat::R8_UNORM => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w];
                for &v in row {
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
            }
        }
        DxgiFormat::R16_FLOAT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 2];
                for p in row.chunks_exact(2) {
                    let f = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                    let v = if f.is_finite() { (f.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 };
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
            }
        }
        DxgiFormat::R8G8B8A8_TYPELESS | DxgiFormat::R8G8B8A8_UNORM | DxgiFormat::R8G8B8A8_UNORM_SRGB => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                rgba.extend_from_slice(row);
            }
        }
        DxgiFormat::B8G8R8A8_UNORM | DxgiFormat::B8G8R8A8_TYPELESS | DxgiFormat::B8G8R8A8_UNORM_SRGB => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                for p in row.chunks_exact(4) {
                    rgba.extend_from_slice(&[p[2], p[1], p[0], p[3]]);
                }
            }
        }
        DxgiFormat::R10G10B10A2_TYPELESS | DxgiFormat::R10G10B10A2_UNORM | DxgiFormat::R10G10B10A2_UINT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                for p in row.chunks_exact(4) {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let r = (((v & 0x3ff) * 255) / 1023) as u8;
                    let g = ((((v >> 10) & 0x3ff) * 255) / 1023) as u8;
                    let b = ((((v >> 20) & 0x3ff) * 255) / 1023) as u8;
                    let a = ((((v >> 30) & 0x3) * 255) / 3) as u8;
                    rgba.extend_from_slice(&[r, g, b, a]);
                }
            }
        }
        DxgiFormat::R11G11B10_FLOAT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                for p in row.chunks_exact(4) {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let r = ufloat_to_f32(v & 0x7ff, 6);
                    let g = ufloat_to_f32((v >> 11) & 0x7ff, 6);
                    let b = ufloat_to_f32((v >> 22) & 0x3ff, 5);
                    let to_u8 = |f: f32| if f.is_finite() { (f.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 };
                    rgba.extend_from_slice(&[to_u8(r), to_u8(g), to_u8(b), 255]);
                }
            }
        }
        DxgiFormat::R9G9B9E5_SHAREDEXP => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                for p in row.chunks_exact(4) {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let [r, g, b] = rgb9e5_to_f32(v);
                    let to_u8 = |f: f32| if f.is_finite() { (f.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 };
                    rgba.extend_from_slice(&[to_u8(r), to_u8(g), to_u8(b), 255]);
                }
            }
        }
        DxgiFormat::R16G16_FLOAT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                for p in row.chunks_exact(4) {
                    let r = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                    let g = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
                    let to_u8 = |f: f32| if f.is_finite() { (f.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 };
                    rgba.extend_from_slice(&[to_u8(r), to_u8(g), 0, 255]);
                }
            }
        }
        DxgiFormat::R32_FLOAT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                for p in row.chunks_exact(4) {
                    let f = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let v = if f.is_finite() { (f.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 };
                    rgba.extend_from_slice(&[v, v, v, 255]);
                }
            }
        }
        DxgiFormat::R32_UINT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 4];
                for p in row.chunks_exact(4) {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    if v == 0 {
                        rgba.extend_from_slice(&[0, 0, 0, 255]);
                    } else {
                        let r = ((v.wrapping_mul(73) & 0xff) as u8).max(64);
                        let g = ((v.wrapping_mul(151) >> 4) & 0xff) as u8;
                        let b = ((v.wrapping_mul(233) >> 8) & 0xff) as u8;
                        rgba.extend_from_slice(&[r, g, b, 255]);
                    }
                }
            }
        }
        DxgiFormat::R16G16B16A16_TYPELESS | DxgiFormat::R16G16B16A16_FLOAT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 8];
                for p in row.chunks_exact(8) {
                    let c = [0, 2, 4, 6].map(|i| {
                        let f = f16_to_f32(u16::from_le_bytes([p[i], p[i + 1]]));
                        if f.is_finite() { (f.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 }
                    });
                    rgba.extend_from_slice(&c);
                }
            }
        }
        DxgiFormat::R32G32B32A32_TYPELESS | DxgiFormat::R32G32B32A32_FLOAT => {
            for y in 0..h {
                let row = &rows[y * row_pitch..y * row_pitch + w * 16];
                for p in row.chunks_exact(16) {
                    let c = [0, 4, 8, 12].map(|i| {
                        let f = f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]);
                        if f.is_finite() { (f.clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 }
                    });
                    rgba.extend_from_slice(&c);
                }
            }
        }
        _ => return None,
    }
    Some(rgba)
}

#[cfg(target_os = "linux")]
pub(crate) fn save_read_back(
    frame: u64,
    buffer: larp_gpu_abi::BufferId,
    footprint: &larp_gpu_abi::PlacedSubresourceFootprint,
) {
    let f = footprint.footprint;
    let Some(backend) = crate::backend::backend() else { return };
    let Some(data) = backend.buffer_mapped_ptr(buffer) else { return };
    let len = f.row_pitch as usize * f.height as usize;
    // SAFETY: the copy finished before save_read_back and the readback buffer holds len bytes.
    let rows = unsafe { std::slice::from_raw_parts(data, len) };
    let Some(rgba) = rows_to_rgba8(f.format, f.width, f.height, f.row_pitch as usize, rows) else {
        tracing::warn!(format = f.format.0, "capture: picture not saved; unsupported format");
        return;
    };
    save(frame, f.width, f.height, f.width as usize * 4, false, &rgba);
}
