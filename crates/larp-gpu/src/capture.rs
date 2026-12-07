//! Presented frames written to PNG files, to see what reaches the screen:
//! with `LARP_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size. The target dumps, the operations, cells and bytes are in builds
//! with diagnostics only: for the frames `LARP_CAPTURE_FRAMES` lists with
//! `LARP_DUMP_TARGETS` set, and for a frame asked for on demand
//! ([`key`], F7; or a file named `now` in the folder).

use std::path::PathBuf;

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(windows)]
use windows::Win32::Graphics::Dxgi::Common::*;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| {
            #[cfg(target_os = "linux")]
            {
                std::env::var_os("LARP_CAPTURE")
                    .or_else(|| std::env::var_os("LARP_CAPTURE_DIR"))
                    .map(PathBuf::from)
            }
            #[cfg(not(target_os = "linux"))]
            {
                std::env::var_os("LARP_CAPTURE").map(PathBuf::from)
            }
        })
        .as_ref()
}

/// The frame asked for on demand ([`listed`]), `u64::MAX` for none.
static NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// Whether `frame` is one asked for on demand: the frame of [`NOW`] and,
/// with `LARP_CAPTURE_FRAMES=<n>`, the `n - 1` after it. For an event
/// no key press can be timed to (the first frames after a screen closes):
/// the key is pressed ahead of it and the event falls inside the run of
/// frames.
fn on_demand(frame: u64) -> bool {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let frames = *FRAMES.get_or_init(|| {
        std::env::var("LARP_CAPTURE_FRAMES").ok().and_then(|n| n.parse().ok()).filter(|&n| n != 0).unwrap_or(1)
    });
    let now = NOW.load(std::sync::atomic::Ordering::Relaxed);
    now != u64::MAX && frame >= now && frame - now < frames
}

/// The capture key was pressed (`larp_hle`'s input: F7, in builds with
/// diagnostics): a frame is captured whole: its picture, its operations
/// and every target it writes ([`dump_targets`]; some thousand files,
/// during which the title stands).
///
/// The capture is of two presents' stretches, dumped at the second
/// ([`recorded`]): the title records a frame's lists up to a whole present
/// ahead of the one that shows them (of the 142 lists a world frame sent
/// between two presents, 93 were recorded before the first), so one
/// stretch holds from a tenth of a frame's operations to nearly all. The
/// stretch in hand is not taken: part of it is over.
pub fn key() {
    if folder().is_none() {
        tracing::warn!("capture key: no capture folder (LARP_CAPTURE; CAPTURE=1 at the launch); nothing captured");
        return;
    }
    let frame = crate::queue::presented() + 3;
    NOW.store(frame, std::sync::atomic::Ordering::Relaxed);
    tracing::debug!(frame, "capture key: this frame is captured with its targets");
}

/// The capture that what is recorded now belongs to, `window` being the
/// frame the next present shows: that frame if it is captured
/// ([`listed`]), or the one after it when that one was asked for on demand
/// ([`key`]: its capture begins a present early).
#[cfg(feature = "diagnostics")]
fn recorded(window: u64) -> Option<u64> {
    if listed(window) {
        Some(window)
    } else {
        (NOW.load(std::sync::atomic::Ordering::Relaxed) == window + 1).then_some(window + 1)
    }
}

/// Frames listed in `LARP_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level.
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let named = LIST
        .get_or_init(|| {
            let list = std::env::var("LARP_CAPTURE_FRAMES").unwrap_or_default();
            list.split(',')
                .filter_map(|f| f.trim().parse().ok())
                .collect()
        })
        .contains(&n);
    // `LARP_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first
    // one that ran 500 draws or more (a title's first 3D frames: their
    // numbers depend on how long the menus were shown), and the 30th and
    // the 80th (the title opens with a cutscene made in the
    // engine: later shots of it, in case the first is dark by design).
    // A file named `now` in the capture folder: a frame is captured (and
    // the file removed), as at the capture key ([`key`]).
    static CHECKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    use std::sync::atomic::Ordering::Relaxed;
    if CHECKED.swap(n, Relaxed) != n
        && let Some(f) = folder()
        && std::fs::remove_file(f.join("now")).is_ok()
    {
        NOW.store(n + 2, Relaxed);
    }
    let on_demand = on_demand(n);
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let after = n.wrapping_sub(first);
    named || on_demand || first != u64::MAX && [2, 6, 30, 80].contains(&after)
}

/// With a capture folder, for the frames [`listed`]: `what` is added to
/// the frame's `frame-<n>-ops.txt`, one line per draw, dispatch, copy,
/// clear or drop in the order recorded (the title records on several threads, so
/// lines of different lists interleave; each names its list). The file
/// says which pass writes which target, to find the pass whose output
/// stays empty.
#[cfg(feature = "diagnostics")]
pub(crate) fn op(list: usize, what: impl FnOnce() -> String) {
    use std::io::Write;
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    if recorded(window).is_none() {
        // Before the world: the last lines are kept, and written out when
        // it starts (`before-world-ops.txt`): what the title drew just
        // before (the title shows a title card there, whose text
        // did not show).
        if world_on() && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX {
            // At most 300 lines of a frame: the world's first frame alone
            // (thousands of operations, recorded before it is known to be
            // the world's) pushed everything before it out.
            static IN_FRAME: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
            {
                let mut in_frame = IN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                if in_frame.0 != frame {
                    *in_frame = (frame, 0);
                }
                in_frame.1 += 1;
                if in_frame.1 > 300 {
                    return;
                }
            }
            let what = what();
            let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= RING_LINES {
                ring.pop_front();
            }
            ring.push_back(format!("frame {frame} list {list:#x} {what}"));
        }
        return;
    }
    let Some(folder) = folder() else {
        return;
    };
    // The newest frames' files, each with its count of lines. More than one
    // stays open: the title records on several threads, and one that took
    // its frame before a present adds its line after another has begun the
    // next frame's file. With one file, made anew whenever the frame
    // changed, that late line emptied the file of the frame before: of
    // frames captured in a row, every one but the first and the last kept
    // a dozen lines.
    static FILES: std::sync::Mutex<Vec<(u64, u64, std::fs::File)>> = std::sync::Mutex::new(Vec::new());
    const OPEN: usize = 3;
    let what = what();
    let mut files = FILES.lock().unwrap_or_else(|e| e.into_inner());
    let at = match files.iter().position(|f| f.0 == frame) {
        Some(at) => at,
        // A frame older than every open one: its file is closed and is not made anew.
        None if files.iter().any(|f| f.0 > frame) => return,
        None => {
            let Ok(made) = std::fs::File::create(folder.join(format!("frame-{frame}-ops.txt"))) else {
                return;
            };
            if files.len() == OPEN {
                files.remove(0);
            }
            files.push((frame, 0, made));
            files.len() - 1
        }
    };
    let (_, n, f) = &mut files[at];
    *n += 1;
    let _ = writeln!(f, "{n} list {list:#x} {what}");
    LAST_OP.with(|l| l.set(*n));
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// The number of the last line this thread added with [`op`].
    static LAST_OP: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The number, in the frame's `frame-<n>-ops.txt`, of the last line this
/// thread added.
#[cfg(feature = "diagnostics")]
pub(crate) fn last_op() -> u64 {
    LAST_OP.with(std::cell::Cell::get)
}

/// Runs `f`, whose lines [`last_op`] does not name: the number stays the
/// line before them (a wait recorded for a draw already noted).
#[cfg(feature = "diagnostics")]
pub(crate) fn keep_last_op<R>(f: impl FnOnce() -> R) -> R {
    let last = last_op();
    let r = f();
    LAST_OP.with(|l| l.set(last));
    r
}

/// The last lines of [`op`] before the world.
#[cfg(feature = "diagnostics")]
static RING: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
const RING_LINES: usize = 6000;

/// Whether `LARP_CAPTURE_WORLD` is set.
fn world_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_CAPTURE_WORLD").is_some())
}

/// The first frame that ran 500 draws or more (`LARP_CAPTURE_WORLD`).
static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static WORLD_FIRST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

#[cfg(target_os = "linux")]
pub(crate) fn world_first() -> Option<u64> {
    let f = WORLD_FIRST.load(std::sync::atomic::Ordering::Relaxed);
    (f != u64::MAX).then_some(f)
}

/// At the present of `frame`: the draws run on the host so far.
pub(crate) fn frame_drew(frame: u64, drawn: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if drawn.saturating_sub(before) >= 500 {
        let cur = crate::frame::current().max(frame);
        if WORLD_FIRST.compare_exchange(u64::MAX, cur, Relaxed, Relaxed).is_ok() {
            tracing::info!(frame, current = cur, "capture: first 3D world frame detected");
        }
        if world_on() && WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok() {
            tracing::debug!(frame, "capture: the first frame of 500 draws or more; frames {} and {} are captured", frame + 2, frame + 6);
            #[cfg(feature = "diagnostics")]
            if let Some(folder) = folder() {
                let lines: Vec<String> = std::mem::take(&mut *RING.lock().unwrap_or_else(|e| e.into_inner())).into();
                let _ = std::fs::write(folder.join("before-world-ops.txt"), lines.join("\n"));
            }
        }
    }
}

/// Whether frame `n` is saved.
pub(crate) fn wanted(n: u64) -> bool {
    // Before the world, with `LARP_CAPTURE_WORLD`: every 16th frame too
    // (small pictures of menus, loading screens and title cards).
    let before_world = world_on() && n.is_multiple_of(16) && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX;
    // In the world: every 8th frame's picture, a timeline of the opening
    // cutscene (its shots do not fall on the same frame numbers from run to
    // run, so single frames cannot be compared between runs).
    // `LARP_CAPTURE_WORLD_EVERY=<n>`: every nth instead (a fault that
    // shows for a few frames).
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        let n = std::env::var("LARP_CAPTURE_WORLD_EVERY").ok().and_then(|v| v.trim().parse().ok());
        n.filter(|&n| n != 0).unwrap_or(8)
    });
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let in_world = world_on() && first != u64::MAX && n > first && (n - first).is_multiple_of(every);
    folder().is_some() && (n.is_power_of_two() || listed(n) || before_world || in_world)
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`.
pub(crate) fn save(n: u64, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    save_as(&format!("frame-{n}"), width, height, pitch, bgra, rows);
}

/// Saves 8-bit RGBA or BGRA rows as `<name>.png`, at half size. The rows
/// are taken here; the picture is compressed and written by a thread of
/// its own (on the submitting thread that was 18% of its time with every
/// 8th frame saved: a run's profile).
fn save_as(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    let Some(folder) = folder() else { return };
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    // Filter byte 0 per row, then RGB of every other pixel of every other row.
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[(2 * y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let p = &row[(2 * x).min(width as usize - 1) * 4..][..3];
            if bgra {
                raw.extend([p[2], p[1], p[0]]);
            } else {
                raw.extend_from_slice(p);
            }
        }
    }
    let path = folder.join(format!("{name}.png"));
    let write = move || {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut header = Vec::new();
        header.extend(w.to_be_bytes());
        header.extend(h.to_be_bytes());
        header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
        chunk(&mut png, b"IHDR", &header);
        let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
        let (idat, rc) = zlib_rs::compress_slice(&mut compressed, &raw, zlib_rs::DeflateConfig::new(3));
        debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        chunk(&mut png, b"IDAT", idat);
        chunk(&mut png, b"IEND", &[]);
        match std::fs::write(&path, png) {
            Ok(()) => tracing::trace!(path = %path.display(), "capture: picture saved"),
            Err(e) => tracing::warn!(error = %e, path = %path.display(), "capture: picture not saved"),
        }
    };
    if let Err(e) = std::thread::Builder::new().name("capture".into()).spawn(write) {
        tracing::warn!(error = %e, "capture: picture not saved; no thread for it");
    }
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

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
fn read_back_of(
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
fn read_back_of(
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
fn f16_to_f32(h: u16) -> f32 {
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
fn ufloat_to_f32(bits: u32, mantissa_bits: u32) -> f32 {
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
fn rgb9e5_to_f32(v: u32) -> [f32; 3] {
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
fn rows_to_rgba8(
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
fn explicit_dump_frame() -> Option<u64> {
    static FRAME: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FRAME.get_or_init(|| std::env::var("LARP_DUMP_FRAME").ok().and_then(|v| v.trim().parse().ok()))
}

#[cfg(target_os = "linux")]
pub(crate) fn dump_world_offset() -> Option<u64> {
    static OFFSET: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OFFSET.get_or_init(|| std::env::var("LARP_DUMP_WORLD_OFFSET").ok().and_then(|v| v.trim().parse().ok()))
}

#[cfg(target_os = "linux")]
fn world_dump_frame() -> Option<u64> {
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
static DUMPING_NOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(target_os = "linux")]
static DUMPING_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
#[cfg(target_os = "linux")]
static PASS_TRACE: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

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
fn write_rgba_png(path: &std::path::Path, width: u32, height: u32, rgba: &[u8]) {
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

#[cfg(target_os = "linux")]
fn float_target_stats(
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
static TARGETS: std::sync::Mutex<Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

/// Whether the targets, cells and bytes of what is recorded now (`window`:
/// the frame the next present shows) are dumped: a capture asked for on
/// demand ([`key`], the file `now`), or with `LARP_DUMP_TARGETS` set
/// every captured frame ([`recorded`]).
#[cfg(feature = "diagnostics")]
fn dumped(window: u64) -> bool {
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

/// One entry of `LARP_DUMP_DRAW_BYTES`: a shader hash (a prefix of it)
/// and the views to read at an offset another view's word gives.
#[cfg(feature = "diagnostics")]
pub(crate) struct BytesWanted {
    pub(crate) hash: String,
    pub(crate) follows: Vec<Follow>,
}

/// `target@source.word[>>shift][&mask][*scale][#len][^count/stride]`: `len`
/// bytes (64 unless given) of view `target` from byte `((value >> shift) &
/// mask) * scale`, `value` being the 32-bit word number `word` of view
/// `source` in title memory when the draw is recorded. Views are named as
/// in the op record (`s1+8`, `root3`, `u8`). With `^count/stride`, the same
/// for each of `count` elements of `source`, `stride` bytes apart (element
/// `e`'s word at byte `e * stride + word * 4`).
///
/// Target `slot` (`slot@source.word...`, `#len` unused): instead of bytes,
/// what the view heap's slot at that index holds on the host
/// (`HostHeap::describe_pick`), each distinct index once with the elements
/// that name it.
///
/// With `pick`, written `heap@u<index>&<slot mask>>><shift>&<element
/// mask>*scale#len`: the buffer view at the view heap's slot `value & slot
/// mask`, `value` being user data `index`, from byte `((value >> shift) &
/// element mask) * scale` (a list a program picks from the heap by a
/// packed word).
#[cfg(feature = "diagnostics")]
pub(crate) struct Follow {
    pub(crate) target: String,
    pub(crate) source: String,
    pub(crate) word: u64,
    pub(crate) shift: u32,
    pub(crate) mask: u64,
    pub(crate) scale: u64,
    pub(crate) len: u64,
    /// Elements of `source` and the bytes between them (1, 0 unless given).
    pub(crate) count: u64,
    pub(crate) stride: u64,
    pub(crate) pick: Option<Pick>,
}

/// The most elements one follow repeats over.
#[cfg(feature = "diagnostics")]
pub(crate) const FOLLOW_ELEMENTS: u64 = 1 << 16;

/// The heap pick of a [`Follow`]: the user data's index, the mask that
/// gives the heap slot, and the shift and mask that give the element.
#[cfg(feature = "diagnostics")]
pub(crate) struct Pick {
    pub(crate) user: u32,
    pub(crate) slot_mask: u64,
    pub(crate) shift: u32,
    pub(crate) element_mask: u64,
}

/// The most bytes one follow reads, over all its elements (a ring of
/// records: the sea's patch records are 361,200 bytes, its 496-byte
/// entries at s1+32 719,200).
#[cfg(feature = "diagnostics")]
pub(crate) const FOLLOW_MOST: u64 = 1 << 20;

/// `LARP_DUMP_DRAW_BYTES=<hash>[:<follow>...][,...]`, parsed once.
#[cfg(feature = "diagnostics")]
fn bytes_switch() -> &'static [BytesWanted] {
    static WANTED: std::sync::OnceLock<Vec<BytesWanted>> = std::sync::OnceLock::new();
    WANTED.get_or_init(|| {
        let text = std::env::var("LARP_DUMP_DRAW_BYTES").unwrap_or_default();
        let view = |v: &str| {
            let number = |n: &str| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit());
            v.strip_prefix("root").is_some_and(number)
                || v.strip_prefix('u').is_some_and(number)
                || v.strip_prefix('s').and_then(|r| r.split_once('+')).is_some_and(|(a, b)| number(a) && number(b))
        };
        let follow = |f: &str| -> Option<Follow> {
            let (f, count, stride) = match f.split_once('^') {
                Some((f, repeat)) => {
                    let (count, stride) = repeat.split_once('/')?;
                    let count = count.parse::<u64>().ok().filter(|&c| c != 0)?.min(FOLLOW_ELEMENTS);
                    (f, count, stride.parse::<u64>().ok()?)
                }
                None => (f, 1, 0),
            };
            let (f, len) = match f.split_once('#') {
                Some((f, len)) => (f, len.parse::<u64>().ok().filter(|&l| l != 0)?.min(FOLLOW_MOST)),
                None => (f, 64),
            };
            let (target, rest) = f.split_once('@')?;
            if target == "heap" {
                let (rest, scale) = rest.split_once('*').unwrap_or((rest, "1"));
                let (user, rest) = rest.strip_prefix('u')?.split_once('&')?;
                let (slot_mask, rest) = rest.split_once(">>")?;
                let (shift, element_mask) = rest.split_once('&')?;
                if count != 1 {
                    return None;
                }
                return Some(Follow {
                    target: target.to_owned(),
                    source: format!("u{user}"),
                    word: 0,
                    shift: 0,
                    mask: u64::from(u32::MAX),
                    scale: scale.parse().ok()?,
                    len,
                    count,
                    stride,
                    pick: Some(Pick {
                        user: user.parse().ok()?,
                        slot_mask: slot_mask.parse().ok()?,
                        shift: shift.parse().ok().filter(|&s| s < 32)?,
                        element_mask: element_mask.parse().ok()?,
                    }),
                });
            }
            let (source, rest) = rest.rsplit_once('.')?;
            let (rest, scale) = rest.split_once('*').unwrap_or((rest, "1"));
            let (rest, mask) = match rest.split_once('&') {
                Some((rest, mask)) => (rest, mask.parse().ok()?),
                None => (rest, u64::from(u32::MAX)),
            };
            let (word, shift) = match rest.split_once(">>") {
                Some((word, shift)) => (word, shift.parse().ok().filter(|&s| s < 32)?),
                None => (rest, 0),
            };
            let follow = Follow {
                target: target.to_owned(),
                source: source.to_owned(),
                word: word.parse().ok()?,
                shift,
                mask,
                scale: scale.parse().ok()?,
                len,
                count,
                stride,
                pick: None,
            };
            ((target == "slot" || view(target)) && view(source)).then_some(follow)
        };
        let mut out = Vec::new();
        for entry in text.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let mut parts = entry.split(':');
            let hash = parts.next().unwrap_or_default().to_ascii_lowercase();
            let mut follows = Vec::new();
            for f in parts {
                match follow(f) {
                    Some(f) => follows.push(f),
                    None => tracing::warn!(
                        entry,
                        follow = f,
                        "LARP_DUMP_DRAW_BYTES: a follow is \
                         <view or slot>@<view>.<word>[>><shift>][&<mask>][*<scale>][#<bytes>][^<count>/<stride>], \
                         views s<slot>+<dword>, root<slot> or u<index>, or \
                         heap@u<index>&<slot mask>>><shift>&<element mask>[*<scale>][#<bytes>] (numbers decimal); \
                         this one is left out"
                    ),
                }
            }
            out.push(BytesWanted { hash, follows });
        }
        if !out.is_empty() {
            tracing::debug!(
                programs = out.len(),
                "LARP_DUMP_DRAW_BYTES: in dumped frames, the draws of these programs get the first bytes of each \
                 buffer they read, host copy and title memory, in frame-<n>-bytes.txt"
            );
        }
        out
    })
}

/// The entries of `LARP_DUMP_DRAW_BYTES`, in a frame whose targets are
/// dumped; `None` otherwise (and always with the switch unset).
#[cfg(feature = "diagnostics")]
pub(crate) fn bytes_wanted() -> Option<&'static [BytesWanted]> {
    let wanted = bytes_switch();
    (!wanted.is_empty() && dumped(crate::queue::presented() + 1)).then_some(wanted)
}

/// Bytes read of a view, at most: a pass's whole block of constants (the
/// exposure programs' is 1392 bytes, its switches from byte 0x3f0 on).
#[cfg(feature = "diagnostics")]
pub(crate) const BYTES_SLOT: u64 = 2048;
/// Slots of the readback buffer of [`draw_bytes`] (8 MiB).
#[cfg(feature = "diagnostics")]
const BYTES_SLOTS: u64 = 1 << 12;

/// A view [`draw_bytes`] is to read: its name and kind (`s1+8 srv`), the
/// title address and the bytes to read there (at most [`BYTES_SLOT`]),
/// what else to say of it, and where the host holds the bytes (buffer,
/// offset, what the buffer is, the bytes of the view's memory it holds
/// from there) or why that is not read.
#[cfg(feature = "diagnostics")]
pub(crate) struct ByteView {
    pub(crate) label: String,
    pub(crate) address: u64,
    pub(crate) len: u64,
    pub(crate) note: String,
    #[cfg(windows)]
    pub(crate) host: Result<(ID3D12Resource, u64, String, u64), String>,
    #[cfg(target_os = "linux")]
    pub(crate) host: Result<(larp_gpu_abi::BufferId, u64, String, u64), String>,
}

/// A view as read: the title's bytes (none: unreadable), and the host's
/// slot and bytes copied there with what the buffer is, or why not.
#[cfg(feature = "diagnostics")]
struct ByteRead {
    label: String,
    address: u64,
    len: u64,
    note: String,
    title: Option<Vec<u8>>,
    host: Result<(u64, u64, String), String>,
}

/// The draws of the named programs in the dumped frames.
#[cfg(feature = "diagnostics")]
struct Bytes {
    #[cfg(windows)]
    buffer: ID3D12Resource,
    #[cfg(target_os = "linux")]
    buffer: larp_gpu_abi::BufferId,
    /// Slots handed out.
    next: u64,
    /// Per draw: frame, its line in the frame's operations, the stage,
    /// lines that are not views, its views.
    draws: Vec<(u64, u64, String, Vec<String>, Vec<ByteRead>)>,
    /// Views whose host bytes were not read for want of slots.
    full: u64,
}

#[cfg(feature = "diagnostics")]
static BYTE_READS: std::sync::Mutex<Option<Bytes>> = std::sync::Mutex::new(None);

/// With `LARP_DUMP_DRAW_BYTES`, before a draw (line `op` of the frame's
/// operations) of `stage`: reads each of `views` in title memory now, and
/// records on `list` copies of the host's bytes into the readback buffer,
/// for `frame-<n>-bytes.txt` ([`dump_bytes`]). `notes`: lines to print
/// with the draw.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn draw_bytes(
    list: &crate::host::HostList,
    op: u64,
    stage: String,
    notes: Vec<String>,
    views: Vec<ByteView>,
) {
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: BYTES_SLOT * BYTES_SLOTS,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let mut buffer: Option<ID3D12Resource> = None;
        let Some(host) = crate::host::host() else { return };
        // SAFETY: plain creation.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        let Some(buffer) = buffer.filter(|_| made.is_ok()) else {
            tracing::warn!("LARP_DUMP_DRAW_BYTES: the readback buffer could not be made");
            return;
        };
        crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, &buffer);
        *guard = Some(Bytes { buffer, next: 0, draws: Vec::new(), full: 0 });
    }
    let Some(bytes) = guard.as_mut() else { return };
    let mut barrier = false;
    let mut reads = Vec::with_capacity(views.len());
    for v in views {
        let len = v.len.min(BYTES_SLOT);
        let mut title = vec![0u8; len as usize];
        let title = (v.address != 0 && crate::host::read_title(v.address as *const u8, &mut title)).then_some(title);
        let host = v.host.and_then(|(buffer, offset, what, held)| {
            // SAFETY: a live resource.
            let width = unsafe { buffer.GetDesc() }.Width;
            // No further than the buffer, nor than what it holds of the
            // view's memory (past that are another copy's bytes).
            let n = len.min(width.saturating_sub(offset)).min(held);
            if n == 0 {
                return Err(format!("{what}: offset {offset:#x} past its end ({width:#x}), or nothing held there"));
            }
            if bytes.next >= BYTES_SLOTS {
                bytes.full += 1;
                return Err(format!("{what}: no room left in the readback buffer"));
            }
            let slot = bytes.next;
            bytes.next += 1;
            // What shaders of the list wrote before, first.
            if !barrier {
                crate::barriers::wait(list, crate::barriers::Wait::Dump);
                barrier = true;
            }
            // SAFETY: an open list; both buffers live, the ranges inside
            // them (cut above).
            unsafe { list.list.CopyBufferRegion(&bytes.buffer, slot * BYTES_SLOT, &buffer, offset, n) };
            Ok((slot, n, format!("{what}+{offset:#x}")))
        });
        reads.push(ByteRead { label: v.label, address: v.address, len, note: v.note, title, host });
    }
    bytes.draws.push((frame, op, stage, notes, reads));
}

/// At the present of frame `frame`, every submission having run: writes
/// `frame-<n>-bytes.txt`, per draw [`draw_bytes`] noted (by its line in
/// `frame-<n>-ops.txt`) each view's bytes in title memory and in the host's
/// copy, marked where the two differ, and logs the counts.
#[cfg(all(windows, feature = "diagnostics"))]
fn dump_bytes(frame: u64) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(bytes), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mut mine, later): (Vec<_>, Vec<_>) = bytes.draws.drain(..).partition(|d| d.0 <= frame);
    bytes.draws = later;
    let full = std::mem::take(&mut bytes.full);
    let used = bytes.next;
    if bytes.draws.is_empty() {
        bytes.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    mine.sort_by_key(|d| d.1);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished; the mapping spans the slots handed out.
    let host: &[u8] = unsafe {
        if bytes.buffer.Map(0, None, Some(&mut data)).is_err() {
            tracing::warn!(frame, "LARP_DUMP_DRAW_BYTES: the readback buffer could not be mapped");
            return;
        }
        std::slice::from_raw_parts(data.cast::<u8>(), (BYTES_SLOT * used) as usize)
    };
    let words = |b: &[u8]| {
        let mut s = String::new();
        for w in b.chunks(4) {
            match <[u8; 4]>::try_from(w) {
                Ok(w) => {
                    let _ = write!(s, " {:08x}", u32::from_le_bytes(w));
                }
                Err(_) => {
                    s.push(' ');
                    for byte in w {
                        let _ = write!(s, "{byte:02x}");
                    }
                }
            }
        }
        s
    };
    let (mut views, mut unread, mut untitled, mut differ) = (0u64, 0u64, 0u64, 0u64);
    let mut text = String::new();
    for (_, op, stage, notes, reads) in &mine {
        let _ = writeln!(text, "op {op} stage {stage}");
        for n in notes {
            let _ = writeln!(text, "  {n}");
        }
        for r in reads {
            views += 1;
            let ours = r.host.as_ref().ok().map(|&(slot, n, _)| {
                let at = (slot * BYTES_SLOT) as usize;
                &host[at..at + n as usize]
            });
            let _ = write!(text, "  {} {:#x} {} bytes", r.label, r.address, r.len);
            if !r.note.is_empty() {
                let _ = write!(text, " ({})", r.note);
            }
            match (&r.title, ours, &r.host) {
                (Some(title), Some(ours), Ok((_, _, what))) => {
                    let common = title.len().min(ours.len());
                    let different = (0..common).filter(|&i| title[i] != ours[i]).count();
                    if different == 0 {
                        let cut = if ours.len() < title.len() { " (host cut at the end of what it holds)" } else { "" };
                        let _ = writeln!(text, " host {what}: same{cut}\n    both {}", words(title));
                    } else {
                        differ += 1;
                        let _ = writeln!(
                            text,
                            " host {what}: DIFFERS ({different} of {common} bytes)\n    title{}\n    host {}",
                            words(title),
                            words(ours)
                        );
                    }
                }
                (title, ours, host) => {
                    let host_what = match host {
                        Ok((_, _, what)) => format!("host {what}"),
                        Err(why) => {
                            unread += 1;
                            format!("host not read: {why}")
                        }
                    };
                    if title.is_none() {
                        untitled += 1;
                    }
                    let _ = writeln!(text, " {host_what}; title {}", if title.is_some() { "read" } else { "unreadable" });
                    if let Some(title) = title {
                        let _ = writeln!(text, "    title{}", words(title));
                    }
                    if let Some(ours) = ours {
                        let _ = writeln!(text, "    host {}", words(ours));
                    }
                }
            }
        }
    }
    // SAFETY: mapped above.
    unsafe { bytes.buffer.Unmap(0, None) };
    let draws = mine.len();
    tracing::debug!(
        frame,
        draws,
        views,
        host_not_read = unread,
        title_unreadable = untitled,
        differ,
        no_room = full,
        "draw bytes (LARP_DUMP_DRAW_BYTES): draws and views recorded, views whose host bytes could not be read, \
         whose title bytes could not, and whose two copies differ"
    );
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-bytes.txt"))) else { return };
    let _ = writeln!(
        file,
        "draw bytes (LARP_DUMP_DRAW_BYTES): per draw (its line in frame-{frame}-ops.txt), the first bytes of each \
         buffer its program reads: title memory when the draw was recorded, the host copy read back on the draw's \
         list before it; words are 32-bit little-endian. The host copy is the one the layer's lookup gives now: a \
         host slot made earlier from another copy, or left null, is not seen here. A `slot@` line says what the host's \
         view heap slot at an index the title's words give holds when the draw is recorded (NULL: no resource, reads \
         zeros); slots waiting for a texture's host copy are made later, at submission\n{draws} draws, {views} views, {unread} host not read, \
         {untitled} title unreadable, {differ} differ, {full} not read for want of room"
    );
    let _ = file.write_all(text.as_bytes());
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(crate) fn draw_bytes(
    cmd: larp_gpu_abi::CmdListHandle,
    op: u64,
    stage: String,
    notes: Vec<String>,
    views: Vec<ByteView>,
) {
    use larp_gpu_abi::{BarrierAccess, BarrierSync, GlobalBarrier, MemoryKind, MemoryPool};
    let Some(backend) = crate::backend::backend() else { return };
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let Ok(buffer) = backend.create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::Diagnostics,
            BYTES_SLOT * BYTES_SLOTS,
            false,
            false,
        ) else {
            tracing::warn!("LARP_DUMP_DRAW_BYTES: the readback buffer could not be made");
            return;
        };
        *guard = Some(Bytes { buffer, next: 0, draws: Vec::new(), full: 0 });
    }
    let Some(bytes) = guard.as_mut() else { return };
    let mut barrier = false;
    let mut reads = Vec::with_capacity(views.len());
    for v in views {
        let len = v.len.min(BYTES_SLOT);
        let mut title = vec![0u8; len as usize];
        let title = (v.address != 0 && crate::host::read_title(v.address as *const u8, &mut title)).then_some(title);
        let host = v.host.and_then(|(buffer, offset, what, held)| {
            let width = backend.buffer_desc(buffer).width;
            let n = len.min(width.saturating_sub(offset)).min(held);
            if n == 0 {
                return Err(format!("{what}: offset {offset:#x} past its end ({width:#x}), or nothing held there"));
            }
            if bytes.next >= BYTES_SLOTS {
                bytes.full += 1;
                return Err(format!("{what}: no room left in the readback buffer"));
            }
            let slot = bytes.next;
            bytes.next += 1;
            if !barrier {
                let gb = GlobalBarrier {
                    sync: [BarrierSync::ALL.0, BarrierSync::COPY.0],
                    access: [BarrierAccess::UNORDERED_ACCESS.0, BarrierAccess::COPY_SOURCE.0],
                };
                backend.cmd_barrier(cmd, &[gb], &[], &[]);
                barrier = true;
            }
            backend.cmd_copy_buffer_region(cmd, bytes.buffer, slot * BYTES_SLOT, buffer, offset, n);
            Ok((slot, n, format!("{what}+{offset:#x}")))
        });
        reads.push(ByteRead { label: v.label, address: v.address, len, note: v.note, title, host });
    }
    bytes.draws.push((frame, op, stage, notes, reads));
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
fn dump_bytes(frame: u64) {
    use std::fmt::Write as _;
    use std::io::Write as _;
    let Some(backend) = crate::backend::backend() else { return };
    let mut guard = BYTE_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(bytes), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mut mine, later): (Vec<_>, Vec<_>) = bytes.draws.drain(..).partition(|d| d.0 <= frame);
    bytes.draws = later;
    let full = std::mem::take(&mut bytes.full);
    let used = bytes.next;
    if bytes.draws.is_empty() {
        bytes.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    mine.sort_by_key(|d| d.1);
    let Some(data) = backend.buffer_mapped_ptr(bytes.buffer) else {
        tracing::warn!(frame, "LARP_DUMP_DRAW_BYTES: the readback buffer could not be mapped");
        return;
    };
    // SAFETY: copies finished before present and mapped buffer covers BYTES_SLOT * used bytes.
    let host: &[u8] = unsafe { std::slice::from_raw_parts(data, (BYTES_SLOT * used) as usize) };
    let words = |b: &[u8]| {
        let mut s = String::new();
        for w in b.chunks(4) {
            match <[u8; 4]>::try_from(w) {
                Ok(w) => {
                    let _ = write!(s, " {:08x}", u32::from_le_bytes(w));
                }
                Err(_) => {
                    s.push(' ');
                    for byte in w {
                        let _ = write!(s, "{byte:02x}");
                    }
                }
            }
        }
        s
    };
    let (mut views, mut unread, mut untitled, mut differ) = (0u64, 0u64, 0u64, 0u64);
    let mut text = String::new();
    for (_, op, stage, notes, reads) in &mine {
        let _ = writeln!(text, "op {op} stage {stage}");
        for n in notes {
            let _ = writeln!(text, "  {n}");
        }
        for r in reads {
            views += 1;
            let ours = r.host.as_ref().ok().map(|&(slot, n, _)| {
                let at = (slot * BYTES_SLOT) as usize;
                &host[at..at + n as usize]
            });
            let _ = write!(text, "  {} {:#x} {} bytes", r.label, r.address, r.len);
            if !r.note.is_empty() {
                let _ = write!(text, " ({})", r.note);
            }
            match (&r.title, ours, &r.host) {
                (Some(title), Some(ours), Ok((_, _, what))) => {
                    let common = title.len().min(ours.len());
                    let different = (0..common).filter(|&i| title[i] != ours[i]).count();
                    if different == 0 {
                        let cut = if ours.len() < title.len() { " (host cut at the end of what it holds)" } else { "" };
                        let _ = writeln!(text, " host {what}: same{cut}\n    both {}", words(title));
                    } else {
                        differ += 1;
                        let _ = writeln!(
                            text,
                            " host {what}: DIFFERS ({different} of {common} bytes)\n    title{}\n    host {}",
                            words(title),
                            words(ours)
                        );
                    }
                }
                (title, ours, host) => {
                    let host_what = match host {
                        Ok((_, _, what)) => format!("host {what}"),
                        Err(why) => {
                            unread += 1;
                            format!("host not read: {why}")
                        }
                    };
                    if title.is_none() {
                        untitled += 1;
                    }
                    let _ = writeln!(text, " {host_what}; title {}", if title.is_some() { "read" } else { "unreadable" });
                    if let Some(title) = title {
                        let _ = writeln!(text, "    title{}", words(title));
                    }
                    if let Some(ours) = ours {
                        let _ = writeln!(text, "    host {}", words(ours));
                    }
                }
            }
        }
    }
    let draws = mine.len();
    tracing::debug!(frame, draws, views, host_not_read = unread, title_unreadable = untitled, differ, no_room = full, "draw bytes (LARP_DUMP_DRAW_BYTES)");
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-bytes.txt"))) else { return };
    let _ = writeln!(file, "{draws} draws, {views} views, {unread} host not read, {untitled} title unreadable, {differ} differ, {full} not read for want of room");
    let _ = file.write_all(text.as_bytes());
}

/// The grid [`probe_cells`] reads: cells across and down. Cell `i` is the
/// pixel at ((2 (i mod 8) + 1) width / 16, (2 (i / 8) + 1) height / 12).
#[cfg(feature = "diagnostics")]
const CELLS: (u32, u32) = (8, 6);
/// Pixels the readback buffer of [`probe_cells`] holds (512 bytes each).
#[cfg(feature = "diagnostics")]
const CELL_SLOTS: u64 = 1 << 20;

/// What the draws of the dumped frames did to a grid of pixels of their
/// first target.
#[cfg(feature = "diagnostics")]
struct Cells {
    #[cfg(windows)]
    buffer: ID3D12Resource,
    #[cfg(target_os = "linux")]
    buffer: larp_gpu_abi::BufferId,
    /// Slots handed out.
    next: u64,
    /// Per draw: frame, its line in the frame's operations, the target,
    /// the grid's first slot before the draw and after it.
    draws: Vec<(u64, u64, usize, u64, u64)>,
    /// Draws not read for want of slots.
    full: u64,
}

#[cfg(feature = "diagnostics")]
static CELL_READS: std::sync::Mutex<Option<Cells>> = std::sync::Mutex::new(None);

/// With `LARP_DUMP_TARGETS`, in a listed frame: records copies of a grid
/// of pixels of `texture` (a bound render target of 8-bit colour, level 0)
/// into the readback buffer, and gives the grid's first slot. Called before
/// and after a draw, the two say which of the grid's pixels the draw
/// changed ([`cells_of_draw`]): the draw that put something where nothing
/// should be is then named in `frame-<n>-cells.txt`.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn probe_cells(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource) -> Option<u64> {
    if !dumped(crate::queue::presented() + 1) {
        return None;
    }
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91)
        || d.SampleDesc.Count != 1
        || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Width < 64
        || d.Height < 64
    {
        return None;
    }
    let n = u64::from(CELLS.0 * CELLS.1);
    let (buffer, base) = {
        let mut cells = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
        if cells.is_none() {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SLOT * CELL_SLOTS,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                crate::host::host()?
                    .device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut buffer,
                    )
                    .ok()?;
            }
            crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, buffer.as_ref()?);
            *cells = Some(Cells { buffer: buffer?, next: 0, draws: Vec::new(), full: 0 });
        }
        let cells = cells.as_mut()?;
        if cells.next + n > CELL_SLOTS {
            cells.full += 1;
            return None;
        }
        cells.next += n;
        (cells.buffer.clone(), cells.next - n)
    };
    const RENDER_TARGET: u32 = 0x4;
    // The target is bound, so in the render target layout.
    let [read, back] = crate::barriers::read_first(texture, RENDER_TARGET, false)?;
    // SAFETY: an open list; locations naming live resources.
    unsafe {
        crate::barriers::record_textures(list, &[read]);
        for i in 0..CELLS.0 * CELLS.1 {
            let (x, y) = (
                (2 * (i % CELLS.0) + 1) * d.Width as u32 / (2 * CELLS.0),
                (2 * (i / CELLS.0) + 1) * d.Height / (2 * CELLS.1),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * (base + u64::from(i)),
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
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let pixel = D3D12_BOX { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        crate::barriers::record_textures(list, &[back]);
    }
    Some(base)
}

/// Notes a draw (line `op` of the frame's operations) into `target` whose
/// grid was read into the slots from `before` and, after it, from `after`.
#[cfg(feature = "diagnostics")]
pub(crate) fn cells_of_draw(op: u64, target: usize, before: u64, after: u64) {
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    if let Some(cells) = CELL_READS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        cells.draws.push((frame, op, target, before, after));
    }
}

/// At the present of frame `frame`, every submission having run: writes
/// `frame-<n>-cells.txt`, one line per draw that changed a pixel of the
/// grid (its line in `frame-<n>-ops.txt`, the target, each changed cell as
/// `cell:before>after`, bytes in memory order).
#[cfg(all(windows, feature = "diagnostics"))]
fn dump_cells(frame: u64) {
    use std::io::Write;
    let mut guard = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(cells), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mine, later): (Vec<_>, Vec<_>) = cells.draws.drain(..).partition(|d| d.0 <= frame);
    cells.draws = later;
    let full = std::mem::take(&mut cells.full);
    let used = cells.next;
    if cells.draws.is_empty() {
        cells.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-cells.txt"))) else { return };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished; the mapping spans the slots handed out.
    unsafe {
        if cells.buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * used) as usize);
        let at = |slot: u64| {
            let o = (SLOT * slot) as usize;
            u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let _ = writeln!(
            file,
            "grid {}x{} of each draw's first target; {} draws read, {} not for want of slots",
            CELLS.0,
            CELLS.1,
            mine.len(),
            full
        );
        for &(_, op, target, before, after) in &mine {
            let changed: Vec<String> = (0..u64::from(CELLS.0 * CELLS.1))
                .filter(|&i| at(before + i) != at(after + i))
                .map(|i| format!("{i}:{:08x}>{:08x}", at(before + i), at(after + i)))
                .collect();
            if !changed.is_empty() {
                let _ = writeln!(file, "{op} {target:#x} {}", changed.join(" "));
            }
        }
        cells.buffer.Unmap(0, None);
    }
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(crate) fn probe_cells(cmd: larp_gpu_abi::CmdListHandle, image: larp_gpu_abi::ImageId) -> Option<u64> {
    use larp_gpu_abi::{
        BarrierAccess, BarrierLayout, BarrierSync, Box3d, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
        SubresourceFootprint, TextureBarrier, TextureCopyLocation,
    };
    if !dumped(crate::queue::presented() + 1) {
        return None;
    }
    let backend = crate::backend::backend()?;
    let d = backend.image_desc(image);
    if !matches!(d.format.0, 27..=29 | 87 | 90 | 91)
        || d.sample_desc.count != 1
        || d.dimension != 3
        || d.width < 64
        || d.height < 64
    {
        return None;
    }
    let n = u64::from(CELLS.0 * CELLS.1);
    let (buffer, base) = {
        let mut cells = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
        if cells.is_none() {
            let buffer = backend
                .create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, SLOT * CELL_SLOTS, false, false)
                .ok()?;
            *cells = Some(Cells { buffer, next: 0, draws: Vec::new(), full: 0 });
        }
        let cells = cells.as_mut()?;
        if cells.next + n > CELL_SLOTS {
            cells.full += 1;
            return None;
        }
        cells.next += n;
        (cells.buffer, cells.next - n)
    };
    let read = TextureBarrier {
        sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
        access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
        layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
        image,
        sub: [0; 6],
        discard: false,
    };
    let back = TextureBarrier {
        sync: [BarrierSync::COPY.0, BarrierSync::RENDER_TARGET.0],
        access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::RENDER_TARGET.0],
        layout: [BarrierLayout::COPY_SOURCE.0, BarrierLayout::RENDER_TARGET.0],
        image,
        sub: [0; 6],
        discard: false,
    };
    backend.cmd_barrier(cmd, &[], &[read], &[]);
    for i in 0..CELLS.0 * CELLS.1 {
        let (x, y) = (
            (2 * (i % CELLS.0) + 1) * d.width as u32 / (2 * CELLS.0),
            (2 * (i / CELLS.0) + 1) * d.height / (2 * CELLS.1),
        );
        let to = TextureCopyLocation::PlacedFootprint {
            buffer,
            footprint: PlacedSubresourceFootprint {
                offset: SLOT * (base + u64::from(i)),
                footprint: SubresourceFootprint { format: d.format, width: 1, height: 1, depth: 1, row_pitch: 256 },
            },
        };
        let from = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
        let pixel = Box3d { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
        backend.cmd_copy_texture_region(cmd, &to, [0, 0, 0], &from, Some(pixel));
    }
    backend.cmd_barrier(cmd, &[], &[back], &[]);
    Some(base)
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
fn dump_cells(frame: u64) {
    use std::io::Write;
    let Some(backend) = crate::backend::backend() else { return };
    let mut guard = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(cells), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mine, later): (Vec<_>, Vec<_>) = cells.draws.drain(..).partition(|d| d.0 <= frame);
    cells.draws = later;
    let full = std::mem::take(&mut cells.full);
    let used = cells.next;
    if cells.draws.is_empty() {
        cells.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-cells.txt"))) else { return };
    let Some(data) = backend.buffer_mapped_ptr(cells.buffer) else { return };
    // SAFETY: copies finished before present and mapped buffer covers SLOT * used bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data, (SLOT * used) as usize) };
    let at = |slot: u64| {
        let o = (SLOT * slot) as usize;
        u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
    };
    let _ = writeln!(
        file,
        "grid {}x{} of each draw's first target; {} draws read, {} not for want of slots",
        CELLS.0,
        CELLS.1,
        mine.len(),
        full
    );
    for &(_, op, target, before, after) in &mine {
        let changed: Vec<String> = (0..u64::from(CELLS.0 * CELLS.1))
            .filter(|&i| at(before + i) != at(after + i))
            .map(|i| format!("{i}:{:08x}>{:08x}", at(before + i), at(after + i)))
            .collect();
        if !changed.is_empty() {
            let _ = writeln!(file, "{op} {target:#x} {}", changed.join(" "));
        }
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
fn dump_one(
    host: &crate::host::Host,
    copy: &crate::resource::HostTexture,
    frame: u64,
    i: usize,
    resource: crate::object::This,
    d: &D3D12_RESOURCE_DESC,
) {
    let Ok(list) = host.new_list() else { return };
    let texture = &copy.texture;
    // Every submission has run: the texture is in the layouts they left,
    // and the dump's list takes it to where a copy reads it and back.
    let (there, back) = crate::barriers::bracket(copy, crate::barriers::ACCESS_COPY_SOURCE);
    let read = {
        crate::barriers::record_textures(&list.list, &there);
        let read = read_back(&host.device, &list.list, texture);
        // The stencil plane of a depth-stencil target, which the title's
        // lighting reads (material class in the low bits; 0x08 "inside a
        // room", which the lamps of a room are multiplied by): the plane
        // after the depth plane of a one-level, one-slice texture.
        let stencil = (matches!(d.Format.0, 19..=22 | 44..=47)
            && d.MipLevels == 1
            && d.DepthOrArraySize == 1)
            .then(|| read_back_of(&host.device, &list.list, texture, 1))
            .flatten();
        crate::barriers::record_textures(&list.list, &back);
        (read, stencil)
    };
    let (read, stencil) = read;
    list.close();
    host.execute(&[&list]);
    if let Some((buffer, footprint)) = stencil {
        stencil_values(&buffer, &footprint, frame, resource);
    }
    let Some((buffer, footprint)) = read else { return };
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let pitch = f.RowPitch as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
        // A 24-bit depth plane comes back as 32-bit words: which depth values
        // (low 24 bits) and which top bytes it holds, the most common first.
        if matches!(d.Format.0, 44..=47) {
            let mut depths = std::collections::HashMap::<u32, u32>::new();
            let mut tops = std::collections::HashMap::<u32, u32>::new();
            for y in 0..f.Height as usize {
                for x in 0..f.Width as usize {
                    let at = y * pitch + x * 4;
                    let w = u32::from_le_bytes(rows[at..at + 4].try_into().unwrap_or([0; 4]));
                    *depths.entry(w & 0xff_ffff).or_default() += 1;
                    *tops.entry(w >> 24).or_default() += 1;
                }
            }
            let most = |m: std::collections::HashMap<u32, u32>| {
                let mut v: Vec<(u32, u32)> = m.into_iter().collect();
                v.sort_by_key(|e| std::cmp::Reverse(e.1));
                (v.len(), v.into_iter().take(12).collect::<Vec<_>>())
            };
            tracing::debug!(?resource, depths = ?most(depths), top_bytes = ?most(tops), "capture: a 24-bit depth plane's values (value, texels)");
        }
        if let Some(rgba) = to_rgba(f.Format.0 as u32, f.Width as usize, f.Height as usize, pitch, rows) {
            let name = format!(
                "frame-{frame}-{i:02}-{resource:?}-{}x{}-f{}",
                d.Width, d.Height, d.Format.0
            );
            save_as(&name, f.Width, f.Height, f.Width as usize * 4, false, &rgba);
        } else {
            tracing::debug!(format = f.Format.0, ?resource, "capture: a target not dumped, for its format");
        }
        buffer.Unmap(0, None);
    }
}



#[cfg(all(windows, feature = "diagnostics"))]
/// Logs which values a stencil plane read back by [`read_back_of`] holds
/// (the most common first), how many texels have each of its bits, and the
/// box of the texels with bit 3 (0x08).
fn stencil_values(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    frame: u64,
    resource: crate::object::This,
) {
    let f = footprint.Footprint;
    let (w, h, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows of
    // one byte a texel, the last row without its padding.
    unsafe {
        if h == 0 || w == 0 || buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * (h - 1) + w);
        let mut values = [0u32; 256];
        let mut bits = [0u32; 8];
        // Left, top, right, bottom of the texels with bit 3.
        let mut inside = [u32::MAX, u32::MAX, 0, 0];
        for y in 0..h {
            for (x, &v) in rows[y * pitch..y * pitch + w].iter().enumerate() {
                values[usize::from(v)] += 1;
                for (bit, count) in bits.iter_mut().enumerate() {
                    *count += u32::from(v >> bit & 1);
                }
                if v & 8 != 0 {
                    inside = [
                        inside[0].min(x as u32),
                        inside[1].min(y as u32),
                        inside[2].max(x as u32),
                        inside[3].max(y as u32),
                    ];
                }
            }
        }
        let mut most: Vec<(usize, u32)> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|v| v.1 != 0)
            .collect();
        most.sort_by_key(|v| std::cmp::Reverse(v.1));
        most.truncate(16);
        tracing::debug!(
            frame,
            ?resource,
            width = w,
            height = h,
            values = ?most,
            texels_with_bit = ?bits,
            bit3_box = ?inside,
            "capture: a stencil plane's values (value, texels)"
        );
        buffer.Unmap(0, None);
    }
}



#[cfg(feature = "diagnostics")]
fn half(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

#[cfg(feature = "diagnostics")]
/// A float packed in `bits` with a 5-bit exponent and `man` mantissa bits
/// (the 11- and 10-bit floats of R11G11B10).
fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

#[cfg(feature = "diagnostics")]
/// Rows of a host format as 8-bit RGBA: 8-bit color as is, everything else
/// as channel values scaled so the largest finite one is white (single
/// channels: lowest black, highest white, as grey). `None` for formats not
/// handled.
fn to_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| &rows[y * pitch + x * n..][..n];
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    // Channel values as floats, then scaled.
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        27..=32 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[0], p[1], p[2], 255]);
                }
            }
            return Some(out);
        }
        // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
        87 | 88 | 90..=93 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[2], p[1], p[0], 255]);
                }
            }
            return Some(out);
        }
        23..=25 | 89 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [(v & 0x3ff) as f32, (v >> 10 & 0x3ff) as f32, (v >> 20 & 0x3ff) as f32]
        })),
        26 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)]
        })),
        9..=10 => (8, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))])),
        11..=14 => (8, Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i))))),
        33..=34 => (4, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0])),
        1..=2 => (16, Box::new(move |b| {
            [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))
        })),
        15..=16 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)), f32::from_bits(u32_at(b, 1)), 0.0])),
        35..=38 => (4, Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0])),
        48..=52 => (2, Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0])),
        // Single channels (and depth planes): shown as grey.
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    let values: Vec<[f32; 3]> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| decode(px(x, y, n)))
        .collect();
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    // How much of the target holds anything: a lit scene and one bright
    // lamp on black have the same highest value.
    let above = values.iter().filter(|v| v.iter().any(|c| c.is_finite() && *c > low)).count();
    let nonzero_percent = above as f32 * 100.0 / values.len().max(1) as f32;
    // Texels with a channel that is no number, and with an infinite one:
    // the range and the share above leave them out, and the picture shows
    // them white.
    let share = |of: fn(&f32) -> bool| {
        values.iter().filter(|v| v.iter().any(of)).count() as f32 * 100.0 / values.len().max(1) as f32
    };
    let (nan_percent, infinite_percent) = (share(|c| c.is_nan()), share(|c| c.is_infinite()));
    tracing::debug!(format, low, high, nonzero_percent, nan_percent, infinite_percent, "capture: a target's values");
    // Small float colour targets (the 1x1 luminance and exposure targets):
    // every texel's four channels as numbers. The picture has no alpha and
    // eight bits a channel.
    if matches!(format, 1..=2 | 9..=10) && w * h <= 16 {
        for y in 0..h {
            for x in 0..w {
                let b = px(x, y, n);
                let texel: [f32; 4] = if n == 16 {
                    [0, 1, 2, 3].map(|i| f32::from_bits(u32_at(b, i)))
                } else {
                    [0, 1, 2, 3].map(|i| half(u16_at(b, i)))
                };
                tracing::debug!(format, x, y, ?texel, "capture: a target's texel");
            }
        }
    }
    // R32_UINT targets hold packed light (the title reads them back as
    // R9G9B9E5): as floats their low, high and share above the lowest say
    // nothing. How many texels hold any bit, and the highest channel value
    // of the packed reading.
    if format == 42 {
        let (mut set, mut packed_high) = (0usize, 0f32);
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                set += usize::from(v != 0);
                let scale = 2f32.powi((v >> 27) as i32 - 24);
                for k in 0..3 {
                    packed_high = packed_high.max((v >> (9 * k) & 0x1ff) as f32 * scale);
                }
            }
        }
        let nonzero_bits_percent = set as f32 * 100.0 / (w * h).max(1) as f32;
        tracing::debug!(format, nonzero_bits_percent, packed_high, "capture: a target's values as packed light");
        // The same words as plain numbers, by class. Tables of indices and
        // masks say nothing as floats or as packed light: in the title's
        // shadow-mask table 0 is a block in full shadow, a word up to 255
        // one value for the block, above that a block of the atlas, and all
        // ones a texel never written.
        let mut classes = [0usize; 6];
        let mut highest_below_ones = 0u32;
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                classes[match v {
                    0 => 0,
                    1..=15 => 1,
                    16..=255 => 2,
                    256..=0x00ff_ffff => 3,
                    u32::MAX => 5,
                    _ => 4,
                }] += 1;
                if v != u32::MAX {
                    highest_below_ones = highest_below_ones.max(v);
                }
            }
        }
        tracing::debug!(
            format,
            width = w,
            height = h,
            zero = classes[0],
            one_to_15 = classes[1],
            to_255 = classes[2],
            to_24_bits = classes[3],
            larger = classes[4],
            all_ones = classes[5],
            highest_below_ones,
            "capture: a target's values as words"
        );
    }
    // Float colours (scene light) go through a cube root: scaled linearly,
    // a night scene under one lamp of 50 units came out all black.
    let curved = matches!(format, 1..=2 | 9..=10 | 26);
    for v in values {
        // What is no number is shown in a colour no scaled value takes
        // beside its neighbours: magenta for a texel with a NaN, cyan for
        // one with an infinity.
        if v.iter().any(|c| c.is_nan()) {
            out.extend([255, 0, 255, 255]);
            continue;
        }
        if v.iter().any(|c| c.is_infinite()) {
            out.extend([0, 255, 255, 255]);
            continue;
        }
        let c = v.map(|c| {
            let t = ((c - low) / range).clamp(0.0, 1.0);
            ((if curved { t.cbrt() } else { t }) * 255.0) as u8
        });
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some(out)
}

#[cfg(feature = "diagnostics")]
/// Pixels per side of the grid [`probe`] reads.
const GRID: u32 = 4;
#[cfg(feature = "diagnostics")]
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
const SLOT: u64 = 512;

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
static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

#[cfg(feature = "diagnostics")]
pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}
