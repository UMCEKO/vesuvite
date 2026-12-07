#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
pub(crate) fn capture_image(
    host: &crate::host::Host,
    image: larp_gpu_abi::ImageId,
    width: u32,
    height: u32,
    format: larp_gpu_abi::DxgiFormat,
    frame: u64,
) -> Option<bool> {
    use larp_gpu_abi::{
        BarrierAccess, BarrierLayout, BarrierSync, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
        QueueKind, SubresourceFootprint, TextureBarrier, TextureCopyLocation,
    };
    let folder = folder()?;
    if width == 0 || height == 0 {
        return None;
    }
    let Some(bpp) = format_bpp(format) else {
        tracing::warn!(frame, format = format.0, "capture: unsupported swapchain format");
        return None;
    };
    let backend = host.backend();
    let row_pitch = width.saturating_mul(bpp).saturating_add(255) & !255;
    let size = u64::from(row_pitch).saturating_mul(u64::from(height));
    let buffer = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, size, false, false)
        .ok()?;
    let Ok(cmd) = backend.create_cmd_list(QueueKind::Graphics, true) else {
        backend.destroy_buffer(buffer);
        return None;
    };
    let to_copy = TextureBarrier {
        sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
        access: [BarrierAccess::COMMON.0, BarrierAccess::COPY_SOURCE.0],
        layout: [BarrierLayout::COMMON.0, BarrierLayout::COPY_SOURCE.0],
        image,
        sub: [0; 6],
        discard: false,
    };
    let to_present = TextureBarrier {
        sync: [BarrierSync::COPY.0, BarrierSync::ALL.0],
        access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::COMMON.0],
        layout: [BarrierLayout::COPY_SOURCE.0, BarrierLayout::PRESENT.0],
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
    backend.cmd_barrier(cmd, &[], &[to_present], &[]);
    let _ = backend.close_cmd_list(cmd);
    let submitted = host.submit(QueueKind::Graphics, &[cmd]);
    if let Ok(v) = submitted {
        host.wait_fence(v);
    }
    backend.destroy_cmd_list(cmd);
    if let Err(e) = submitted {
        tracing::warn!(frame, error = %e, "capture: readback submit failed");
        backend.destroy_buffer(buffer);
        return None;
    }
    let Some(ptr) = backend.buffer_mapped_ptr(buffer) else {
        backend.destroy_buffer(buffer);
        return None;
    };
    // SAFETY: graphics queue fence completed and buffer holds size bytes.
    let rows = unsafe { std::slice::from_raw_parts(ptr, size as usize) };
    let rgba = rows_to_rgba8(format, width, height, row_pitch as usize, rows);
    backend.destroy_buffer(buffer);
    let rgba = rgba?;
    let total = (width as usize).saturating_mul(height as usize);
    let non_black = rgba.chunks_exact(4).filter(|p| p[0] > 0 || p[1] > 0 || p[2] > 0).count();
    let non_black_ratio = non_black as f64 / total.max(1) as f64;
    let _ = std::fs::create_dir_all(folder);
    let path = folder.join(format!("frame-{frame}.png"));
    save(frame, width, height, width as usize * 4, false, &rgba);
    tracing::info!(
        frame,
        width,
        height,
        format = format.0,
        non_black,
        total,
        non_black_ratio,
        path = %path.display(),
        "capture: frame read back"
    );
    Some(non_black == 0)
}

#[cfg(target_os = "linux")]
pub(super) fn explicit_dump_frame() -> Option<u64> {
    static FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAME.get_or_init(|| std::env::var("LARP_DUMP_FRAME").ok().and_then(|v| v.trim().parse().ok()))
}

#[cfg(target_os = "linux")]
pub(crate) fn dump_world_offset() -> Option<u64> {
    static OFFSET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OFFSET.get_or_init(|| std::env::var("LARP_DUMP_WORLD_OFFSET").ok().and_then(|v| v.trim().parse().ok()))
}

#[cfg(target_os = "linux")]
pub(super) fn world_dump_frame() -> Option<u64> {
    let offset = dump_world_offset()?;
    world_first().map(|f0| f0.saturating_add(offset))
}

#[cfg(target_os = "linux")]
pub(crate) fn dump_frame() -> Option<u64> {
    let cur = crate::frame::current();
    let explicit = explicit_dump_frame();
    let world = world_dump_frame();
    if explicit == Some(cur) || world == Some(cur) {
        return Some(cur);
    }
    explicit.or(world)
}

#[cfg(target_os = "linux")]
pub(crate) fn dump_frame_active_at(frame: u64) -> bool {
    explicit_dump_frame() == Some(frame) || world_dump_frame() == Some(frame)
}

#[cfg(target_os = "linux")]
pub(crate) fn dump_frame_active() -> bool {
    dump_frame_active_at(crate::frame::current())
}

#[cfg(target_os = "linux")]
pub(super) static DUMPING_NOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(target_os = "linux")]
pub(super) static DUMPING_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
#[cfg(target_os = "linux")]
pub(super) static PASS_TRACE: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

#[cfg(target_os = "linux")]
#[inline]
pub(crate) fn is_dumping_now() -> bool {
    DUMPING_NOW.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(target_os = "linux")]
pub(crate) fn begin_dump_frame(frame: u64) {
    use std::sync::atomic::Ordering;
    if DUMPING_FRAME.swap(frame, Ordering::Relaxed) != frame {
        PASS_TRACE.lock().unwrap_or_else(|e| e.into_inner()).clear();
        crate::draw::reset_dump_cpu_stats();
        DUMPING_NOW.store(true, Ordering::Release);
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn record_pass(line: String) {
    let mut guard = PASS_TRACE.lock().unwrap_or_else(|e| e.into_inner());
    let n = guard.len();
    guard.push(format!("op={n} {line}"));
}

#[cfg(target_os = "linux")]
pub(crate) fn flush_dump_frame() {
    use std::sync::atomic::Ordering;
    if !DUMPING_NOW.swap(false, Ordering::AcqRel) {
        return;
    }
    let frame = DUMPING_FRAME.load(Ordering::Relaxed);
    let lines = std::mem::take(&mut *PASS_TRACE.lock().unwrap_or_else(|e| e.into_inner()));
    let count = lines.len();
    let dir = dump_dir(frame);
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("passes.txt");
    match std::fs::write(&path, lines.join("\n")) {
        Ok(()) => tracing::info!(frame, passes = count, path = %path.display(), "capture: dumped frame pass trace"),
        Err(e) => tracing::warn!(error = %e, frame, passes = count, path = %path.display(), "capture: failed to write passes.txt"),
    }
    crate::draw::log_dump_cpu_stats(frame);
}

#[cfg(target_os = "linux")]
pub(crate) fn dump_dir(frame: u64) -> PathBuf {
    static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    if let Some(dir) = DIR.get_or_init(|| std::env::var_os("LARP_DUMP_DIR").map(PathBuf::from)) {
        if !dir.starts_with("/projects/gta-larp") {
            return dir.clone();
        }
        tracing::warn!(path = %dir.display(), "capture: refusing LARP_DUMP_DIR inside repo, using default");
    }
    PathBuf::from(format!("/projects/.hz-tmp/larp-vk/dump-f{frame}"))
}

#[cfg(target_os = "linux")]
pub(super) fn write_rgba_png(path: &std::path::Path, width: u32, height: u32, rgba: &[u8]) {
    let (w, h) = (width as usize, height as usize);
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for y in 0..h {
        raw.push(0);
        let row = &rgba[y * w * 4..(y + 1) * w * 4];
        for p in row.chunks_exact(4) {
            raw.extend_from_slice(&p[..3]);
        }
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    if let Err(e) = std::fs::write(path, png) {
        tracing::warn!(error = %e, path = %path.display(), "capture: target dump not saved");
    }
}
