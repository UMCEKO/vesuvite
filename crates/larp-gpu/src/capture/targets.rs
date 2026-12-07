#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
pub(super) fn float_target_stats(
    format: larp_gpu_abi::DxgiFormat,
    width: u32,
    height: u32,
    row_pitch: usize,
    rows: &[u8],
) -> Option<(f32, f32, f32, f32, f32, f32, f32)> {
    if !matches!(format.0, 10 | 26 | 34 | 41 | 54 | 61 | 67) {
        return None;
    }
    let (w, h) = (width as usize, height as usize);
    let mut sampled = 0usize;
    let mut zero = 0usize;
    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut neg = 0usize;
    let mut min_pos = f32::INFINITY;
    let mut max_lin = f32::NEG_INFINITY;
    let mut sum_lin = 0.0f64;
    let mut finite_ch = 0usize;
    let mut vals = [0.0f32; 3];
    for y in (0..h).step_by(2) {
        let row = &rows[y * row_pitch..];
        for x in (0..w).step_by(2) {
            let nch = match format.0 {
                10 => {
                    let p = &row[x * 8..x * 8 + 6];
                    vals[0] = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                    vals[1] = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
                    vals[2] = f16_to_f32(u16::from_le_bytes([p[4], p[5]]));
                    3
                }
                26 => {
                    let p = &row[x * 4..x * 4 + 4];
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    vals[0] = ufloat_to_f32(v & 0x7ff, 6);
                    vals[1] = ufloat_to_f32((v >> 11) & 0x7ff, 6);
                    vals[2] = ufloat_to_f32((v >> 22) & 0x3ff, 5);
                    3
                }
                34 => {
                    let p = &row[x * 4..x * 4 + 4];
                    vals[0] = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                    vals[1] = f16_to_f32(u16::from_le_bytes([p[2], p[3]]));
                    2
                }
                41 => {
                    let p = &row[x * 4..x * 4 + 4];
                    vals[0] = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    1
                }
                54 => {
                    let p = &row[x * 2..x * 2 + 2];
                    vals[0] = f16_to_f32(u16::from_le_bytes([p[0], p[1]]));
                    1
                }
                67 => {
                    let p = &row[x * 4..x * 4 + 4];
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    vals = rgb9e5_to_f32(v);
                    3
                }
                _ => {
                    vals[0] = f32::from(row[x]) / 255.0;
                    1
                }
            };
            let rgb = &vals[..nch];
            sampled += 1;
            if rgb.iter().any(|c| c.is_nan()) {
                nan += 1;
            }
            if rgb.iter().any(|c| c.is_infinite()) {
                inf += 1;
            }
            if rgb.iter().any(|c| c.is_finite() && *c < 0.0) {
                neg += 1;
            }
            if rgb.iter().all(|&c| c == 0.0) {
                zero += 1;
            }
            for &c in rgb {
                if c.is_finite() {
                    if c > 0.0 {
                        min_pos = min_pos.min(c);
                    }
                    max_lin = max_lin.max(c);
                    sum_lin += f64::from(c);
                    finite_ch += 1;
                }
            }
        }
    }
    let denom = sampled.max(1) as f32;
    Some((
        zero as f32 * 100.0 / denom,
        nan as f32 * 100.0 / denom,
        inf as f32 * 100.0 / denom,
        neg as f32 * 100.0 / denom,
        if min_pos.is_finite() { min_pos } else { 0.0 },
        if finite_ch > 0 { (sum_lin / finite_ch as f64) as f32 } else { 0.0 },
        if max_lin.is_finite() { max_lin } else { 0.0 },
    ))
}

#[cfg(target_os = "linux")]
pub(crate) fn capture_image_to_path(
    host: &crate::host::Host,
    image: larp_gpu_abi::ImageId,
    width: u32,
    height: u32,
    format: larp_gpu_abi::DxgiFormat,
    label: &str,
    path: &std::path::Path,
) -> bool {
    use larp_gpu_abi::{
        BarrierAccess, BarrierLayout, BarrierSync, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
        QueueKind, SubresourceFootprint, TextureBarrier, TextureCopyLocation,
    };
    if width == 0 || height == 0 {
        return false;
    }
    let Some(bpp) = format_bpp(format) else {
        tracing::debug!(label, format = format.0, "capture: skipping unsupported dump target format");
        return false;
    };
    let backend = host.backend();
    let row_pitch = width.saturating_mul(bpp).saturating_add(255) & !255;
    let size = u64::from(row_pitch).saturating_mul(u64::from(height));
    let Ok(buffer) = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, size, false, false) else {
        return false;
    };
    let Ok(cmd) = backend.create_cmd_list(QueueKind::Graphics, true) else {
        backend.destroy_buffer(buffer);
        return false;
    };
    let to_copy = TextureBarrier {
        sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
        access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0],
        layout: [BarrierLayout::COMMON.0, BarrierLayout::COPY_SOURCE.0],
        image,
        sub: [0; 6],
        discard: false,
    };
    let to_common = TextureBarrier {
        sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
        access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::COMMON.0],
        layout: [BarrierLayout::COPY_SOURCE.0, BarrierLayout::COMMON.0],
        image,
        sub: [0; 6],
        discard: false,
    };
    let footprint = PlacedSubresourceFootprint {
        offset: 0,
        footprint: SubresourceFootprint { format, width, height, depth: 1, row_pitch },
    };
    backend.cmd_barrier(cmd, &[], &[to_copy], &[]);
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer, footprint },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image, subresource: 0 },
        None,
    );
    backend.cmd_barrier(cmd, &[], &[to_common], &[]);
    let _ = backend.close_cmd_list(cmd);
    let submitted = host.submit(QueueKind::Graphics, &[cmd]);
    if let Ok(v) = submitted {
        host.wait_fence(v);
    }
    backend.destroy_cmd_list(cmd);
    if let Err(e) = submitted {
        tracing::warn!(label, error = %e, "capture: target dump submit failed");
        backend.destroy_buffer(buffer);
        return false;
    }
    let Some(ptr) = backend.buffer_mapped_ptr(buffer) else {
        backend.destroy_buffer(buffer);
        return false;
    };
    // SAFETY: graphics queue fence completed and buffer holds size bytes.
    let rows = unsafe { std::slice::from_raw_parts(ptr, size as usize) };
    if width <= 4 && height <= 4 && format.0 == 2 {
        for y in 0..height as usize {
            let row = &rows[y * row_pitch as usize..];
            for x in 0..width as usize {
                let p = &row[x * 16..x * 16 + 16];
                let rgba = [0, 4, 8, 12].map(|i| f32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]));
                tracing::info!(label, width, height, x, y, format = format.0, ?rgba, "capture: small float4 target");
            }
        }
    }
    let float_stats = float_target_stats(format, width, height, row_pitch as usize, rows);
    let uint_stats = if format == larp_gpu_abi::DxgiFormat::R32_UINT {
        let mut nonzero = 0usize;
        let mut min_v = u32::MAX;
        let mut max_v = 0u32;
        let total = (width as usize).saturating_mul(height as usize);
        for y in 0..height as usize {
            let row = &rows[y * row_pitch as usize..y * row_pitch as usize + (width as usize) * 4];
            for p in row.chunks_exact(4) {
                let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                if v != 0 {
                    nonzero += 1;
                }
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
        let nonzero_pct = (nonzero as f64) * 100.0 / (total.max(1) as f64);
        Some((nonzero_pct, if total == 0 { 0 } else { min_v }, max_v))
    } else {
        None
    };
    let rgba = rows_to_rgba8(format, width, height, row_pitch as usize, rows);
    backend.destroy_buffer(buffer);
    let Some(rgba) = rgba else {
        return false;
    };
    write_rgba_png(path, width, height, &rgba);
    if let Some((zero_pct, nan_pct, inf_pct, neg_pct, min_pos, mean_lin, max_lin)) = float_stats {
        tracing::info!(
            label,
            width,
            height,
            format = format.0,
            zero_pct,
            nan_pct,
            inf_pct,
            neg_pct,
            min_pos,
            mean_lin,
            max_lin,
            path = %path.display(),
            "capture: target dumped"
        );
    } else if let Some((nonzero_pct, min_val, max_val)) = uint_stats {
        tracing::info!(
            label,
            width,
            height,
            format = format.0,
            nonzero_pct,
            min = min_val,
            max = max_val,
            path = %path.display(),
            "capture: target dumped"
        );
    } else {
        tracing::info!(label, width, height, format = format.0, path = %path.display(), "capture: target dumped");
    }
    true
}

#[cfg(target_os = "linux")]
pub(crate) fn capture_buffer_probe(
    host: &crate::host::Host,
    label: &str,
    title_addr: u64,
    size: u32,
    gpu_src: Option<(larp_gpu_abi::BufferId, u64)>,
    cpu_bytes: &[u8],
) {
    use larp_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier, MemoryKind, MemoryPool, QueueKind};
    let read_len = usize::min(size as usize, 256).max(cpu_bytes.len().min(256));
    let mut gpu_bytes = Vec::new();
    if let Some((src_buf, src_off)) = gpu_src
        && read_len > 0
    {
        let backend = host.backend();
        let copy_len = (read_len as u64).min(256);
        if let Ok(rb) = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, 256, false, false) {
            if let Ok(cmd) = backend.create_cmd_list(QueueKind::Graphics, true) {
                let pre = GlobalBarrier {
                    sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                    access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0],
                };
                backend.cmd_barrier(cmd, &[pre], &[], &[]);
                backend.cmd_copy_buffer_region(cmd, rb, 0, src_buf, src_off, copy_len);
                let _ = backend.close_cmd_list(cmd);
                let submitted = host.submit(QueueKind::Graphics, &[cmd]);
                if let Ok(v) = submitted {
                    host.wait_fence(v);
                    if let Some(ptr) = backend.buffer_mapped_ptr(rb) {
                        // SAFETY: graphics queue fence completed and rb holds 256 bytes.
                        gpu_bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, copy_len as usize) });
                    }
                }
                backend.destroy_cmd_list(cmd);
            }
            backend.destroy_buffer(rb);
        }
    }
    let to_hex = |bytes: &[u8]| -> Vec<String> {
        bytes
            .chunks_exact(4)
            .map(|c| format!("{:#010x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()
    };
    let to_f32 = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let gpu_hex = to_hex(&gpu_bytes);
    let gpu_f32 = to_f32(&gpu_bytes);
    let cpu_hex = to_hex(cpu_bytes);
    let cpu_f32 = to_f32(cpu_bytes);
    tracing::info!(
        label,
        title_addr = format_args!("{title_addr:#x}"),
        size,
        gpu_buf = ?gpu_src.map(|(b, off)| (b.index(), off)),
        gpu_u32 = ?gpu_hex,
        gpu_f32 = ?gpu_f32,
        cpu_u32 = ?cpu_hex,
        cpu_f32 = ?cpu_f32,
        "pbr_probe: buffer readback"
    );
}

#[cfg(feature = "diagnostics")]
/// Title textures a dumped frame ([`dumped`]) renders to or writes, in
/// first-use order, saved
/// at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png`
/// (what each holds at the end of the frame; formats normalized to show
/// structure: floats scaled by their largest value, depth by its range).
/// The host copies are held: the title may release a target before the
/// frame is presented.
pub(super) static TARGETS: std::sync::Mutex<Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

/// Whether the targets, cells and bytes of what is recorded now (`window`:
/// the frame the next present shows) are dumped: a capture asked for on
/// demand ([`key`], the file `now`), or with `LARP_DUMP_TARGETS` set
/// every captured frame ([`recorded`]).
#[cfg(feature = "diagnostics")]
pub(super) fn dumped(window: u64) -> bool {
    static ALL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // `recorded` first: its `listed` is what finds the file.
    recorded(window).is_some_and(|frame| {
        folder().is_some()
            && (on_demand(frame)
                || *ALL.get_or_init(|| std::env::var_os("LARP_DUMP_TARGETS").is_some()))
    })
}

#[cfg(feature = "diagnostics")]
/// Notes a title texture the frame being built renders to or writes.
pub(crate) fn note_target(resource: crate::object::This) {
    if resource.is_null() || !dumped(crate::queue::presented() + 1) {
        return;
    }
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if !targets.iter().any(|&(r, _)| r == resource as usize)
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        targets.push((resource as usize, copy));
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
/// At the present of frame `frame`: saves the noted targets.
pub(crate) fn dump_targets(frame: u64) {
    let targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(host) = crate::host::host() else { return };
    for (i, (resource, copy)) in targets.iter().enumerate() {
        let texture = &copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        dump_one(host, copy, frame, i, *resource as crate::object::This, &d);
    }
    dump_cells(frame);
    dump_bytes(frame);
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(crate) fn dump_targets(frame: u64) {
    let _targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    dump_cells(frame);
    dump_bytes(frame);
}
