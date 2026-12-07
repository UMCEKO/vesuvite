#[allow(unused_imports)]
use super::*;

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
pub(super) fn bytes_switch() -> &'static [BytesWanted] {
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
pub(super) const BYTES_SLOTS: u64 = 1 << 12;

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
pub(super) struct ByteRead {
    pub(super) label: String,
    pub(super) address: u64,
    pub(super) len: u64,
    pub(super) note: String,
    pub(super) title: Option<Vec<u8>>,
    pub(super) host: Result<(u64, u64, String), String>,
}

/// The draws of the named programs in the dumped frames.
#[cfg(feature = "diagnostics")]
pub(super) struct Bytes {
    #[cfg(windows)]
    pub(super) buffer: ID3D12Resource,
    #[cfg(target_os = "linux")]
    pub(super) buffer: larp_gpu_abi::BufferId,
    /// Slots handed out.
    pub(super) next: u64,
    /// Per draw: frame, its line in the frame's operations, the stage,
    /// lines that are not views, its views.
    pub(super) draws: Vec<(u64, u64, String, Vec<String>, Vec<ByteRead>)>,
    /// Views whose host bytes were not read for want of slots.
    pub(super) full: u64,
}

#[cfg(feature = "diagnostics")]
pub(super) static BYTE_READS: std::sync::Mutex<Option<Bytes>> = std::sync::Mutex::new(None);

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
pub(super) fn dump_bytes(frame: u64) {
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
pub(super) fn dump_bytes(frame: u64) {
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
