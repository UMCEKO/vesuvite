#[allow(unused_imports)]
use super::*;

/// The submission ordinal at the title's present, before the host's.
pub(super) static PRESENT_AT: AtomicU64 = AtomicU64::new(0);

/// At the title's present, before anything of it is sent.
pub(crate) fn present_begins() {
    if on() {
        PRESENT_AT.store(crate::host::started(), Relaxed);
    }
}

// ----------------------------------------------------------------------------
// Keys and triggers

/// F8 (the toggle) pressed, for the next present.
pub(super) static TOGGLE_ASKED: AtomicBool = AtomicBool::new(false);
/// Continuous recording is on.
pub(super) static TOGGLE: AtomicBool = AtomicBool::new(false);

/// The recorder's key was pressed (`larp_hle`'s input, F8): start or
/// stop continuous recording.
pub fn key() {
    TOGGLE_ASKED.store(true, Relaxed);
}

pub(super) struct Saves {
    pub(super) written: u32,
    pub(super) armed_at: u64,
}

pub(super) static SAVES: Mutex<Saves> = Mutex::new(Saves { written: 0, armed_at: 0 });

/// After the title's present of `frame` and the host's: the frame's
/// ordinals, the flash detector, the keys, a save, the toggle's frames.
pub(crate) fn presented(frame: u64) {
    let Some(c) = config() else { return };
    let host_present = crate::host::started();
    {
        let mut frames = lock(&FRAMES);
        let into = if TOGGLE.load(Relaxed) { &mut frames.toggle } else { &mut frames.ring };
        let f = frame_in(into, frame);
        f.present = Some(PRESENT_AT.load(Relaxed));
        f.host_present = Some(host_present);
        // Also where no watched execution is submitted (`submitted` trims
        // too): the ring holds the frames kept and the one in hand.
        while frames.ring.len() > RING_FRAMES + 1 {
            frames.ring.pop_front();
        }
    }
    // What was left on lists never submitted.
    {
        let mut pending = lock(&PENDING);
        if let Some(p) = pending.as_mut() {
            let mut lost = 0;
            p.retain(|_, v| {
                let old = v.last().is_none_or(|e| e.record_frame + GIVE_UP < frame);
                lost += if old { v.len() as u64 } else { 0 };
                !old
            });
            add(at::PENDING_LOST, lost);
        }
    }
    if TOGGLE_ASKED.swap(false, Relaxed) {
        if TOGGLE.load(Relaxed) {
            toggle_off(frame, "F8");
        } else {
            toggle_on(c, frame);
        }
    }
    let flash = if c.flash { flash_poll() } else { None };
    if let Some((at_frame, blocks, score)) = flash {
        TRIGGERS[0].fetch_add(1, Relaxed);
        trigger(frame, format!("a flash in frame {at_frame} ({blocks} blocks, score {score:.3}), found at the present of frame {frame}"), at_frame);
    }
    if TOGGLE.load(Relaxed) {
        close_toggle_frames(frame);
        let written = SESSION_WRITTEN.load(Relaxed);
        if written > c.session_cap {
            toggle_off(frame, "the session's bytes on disk reached LARP_RECORD_TOGGLE_GB");
        }
    }
}

pub(super) fn trigger(frame: u64, why: String, named: u64) {
    let allowed = {
        let mut s = lock(&SAVES);
        let ok = !TOGGLE.load(Relaxed) && s.written < MOST_SAVES && frame >= s.armed_at;
        if ok {
            s.written += 1;
            s.armed_at = frame + REARM;
        }
        ok.then_some(s.written)
    };
    match allowed {
        Some(n) => save(frame, named, n, &why),
        None => {
            if TRIGGERS[1].fetch_add(1, Relaxed) < 16 {
                tracing::debug!("pass recorder: {why}; not saved (no saves left, not re-armed, or continuous recording on)");
            }
        }
    }
}

/// The folder records go under: the run's capture folder, else the data
/// folder, else the working folder.
pub(super) fn base() -> PathBuf {
    crate::capture::folder()
        .cloned()
        .or_else(|| std::env::var_os("LARP_DATA_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

// ----------------------------------------------------------------------------
// The writer

pub(super) enum Job {
    /// A file: an optional PRB1 header, then the bytes.
    Write(PathBuf, Option<[u32; 5]>, Vec<u8>),
    Append(PathBuf, String),
}

pub(super) fn writer() -> &'static Mutex<std::sync::mpsc::Sender<Job>> {
    static WRITER: OnceLock<Mutex<std::sync::mpsc::Sender<Job>>> = OnceLock::new();
    WRITER.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        let spawned = std::thread::Builder::new().name("pass recorder".into()).spawn(move || write_loop(&receive));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "pass recorder: no writer thread; nothing is saved");
        }
        Mutex::new(send)
    })
}

pub(super) fn send(job: Job) {
    let bytes = match &job {
        Job::Write(_, _, b) => b.len() as u64,
        Job::Append(_, t) => t.len() as u64,
    };
    QUEUED.fetch_add(bytes, Relaxed);
    add(at::QUEUED_BYTES, bytes);
    if lock(writer()).send(job).is_err() {
        QUEUED.fetch_sub(bytes, Relaxed);
    }
}

pub(super) fn write_file(path: &Path, head: Option<[u32; 5]>, bytes: &[u8]) -> u64 {
    use std::io::Write;
    let made = std::fs::File::create(path).and_then(|mut f| {
        if let Some(h) = head {
            f.write_all(b"PRB1")?;
            for w in h {
                f.write_all(&w.to_le_bytes())?;
            }
        }
        f.write_all(bytes)
    });
    match made {
        Ok(()) => {
            let n = bytes.len() as u64 + if head.is_some() { 24 } else { 0 };
            add(at::WRITTEN_BYTES, n);
            SESSION_WRITTEN.fetch_add(n, Relaxed);
            n
        }
        Err(e) => {
            static SAID: AtomicU32 = AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(error = %e, path = %path.display(), "pass recorder: a file was not written");
            }
            0
        }
    }
}

pub(super) fn append(path: &Path, text: &str) {
    use std::io::Write;
    let _ = std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(text.as_bytes()));
}

/// The writer thread: every job queued, then the chunks that are ready. The
/// jobs come first and all of them, so that a frame's index lines are not
/// kept waiting behind the chunks of the frames before it.
pub(super) fn write_loop(receive: &std::sync::mpsc::Receiver<Job>) {
    let run = |job: Job| match job {
        Job::Write(path, head, bytes) => {
            write_file(&path, head, &bytes);
            QUEUED.fetch_sub(bytes.len() as u64, Relaxed);
        }
        Job::Append(path, text) => {
            append(&path, &text);
            QUEUED.fetch_sub(text.len() as u64, Relaxed);
        }
    };
    loop {
        match receive.recv_timeout(std::time::Duration::from_millis(4)) {
            Ok(job) => {
                run(job);
                while let Ok(job) = receive.try_recv() {
                    run(job);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
        write_chunks();
    }
}

/// The toggle's chunks whose copies have all run on the card (or whose
/// lists were never submitted): written out and given back to the pool.
/// A chunk is written as one file, `pack-<n>.bin`, and each copy in it is a
/// line of the folder's `packs.txt`: the copy's name as the index has it,
/// the pack, the copy's first byte and length in it, and for a texture the
/// five words a `PRB1` header holds. A file for each copy is some two
/// hundred files a frame, and under Proton the writer makes a few hundred a
/// second: the pool then stood full and ten frames in eleven were dropped.
pub(super) fn write_chunks() {
    use std::fmt::Write;
    static PACKS: AtomicU64 = AtomicU64::new(0);
    let finished = crate::host::finished();
    let now = crate::queue::presented();
    let ready: Vec<(usize, HostBuf, u64, Vec<Entry>)> = with_alloc(|a| {
        let mut ready = Vec::new();
        for (i, ch) in a.chunks.iter_mut().enumerate() {
            let Some(sealed) = ch.sealed else { continue };
            if !ch.busy || ch.writing {
                continue;
            }
            let given_up = now > sealed + GIVE_UP;
            // A dropped copy is still the card's to write until its list ran.
            let done = ch.entries.iter().all(|e| e.ordinal.map_or(given_up, |o| o <= finished));
            if done {
                ch.writing = true;
                ready.push((i, ch.buffer.clone(), ch.used, std::mem::take(&mut ch.entries)));
            }
        }
        ready
    });
    for (i, buffer, used, entries) in ready {
        let pack = format!("pack-{}.bin", PACKS.fetch_add(1, Relaxed));
        let mapped = with_mapped_read(&buffer, used as usize, |bytes| {
            let mut lines = String::new();
            let mut folder = None;
            for e in &entries {
                match (&e.path, !e.dropped && e.ordinal.is_some_and(|o| o <= finished)) {
                    (Some(path), true) => {
                        let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
                        let _ = write!(lines, "{name} {pack} {} {}", e.offset, e.len);
                        for w in e.head.iter().flatten() {
                            let _ = write!(lines, " {w}");
                        }
                        lines.push('\n');
                        folder = folder.or(path.parent());
                    }
                    _ => add(at::LOST, u64::from(!e.dropped)),
                }
            }
            if let Some(folder) = folder
                && write_file(&folder.join(&pack), None, bytes) > 0
            {
                append(&folder.join("packs.txt"), &lines);
            }
        });
        if !mapped {
            for e in &entries {
                add(at::LOST, u64::from(!e.dropped));
            }
        }
        with_alloc(|a| {
            let ch = &mut a.chunks[i];
            (ch.used, ch.busy, ch.sealed, ch.writing) = (0, false, None, false);
        });
    }
}

// ----------------------------------------------------------------------------
// The ring's save

#[cfg(windows)]
pub(super) struct Saver {
    pub(super) list: HostList,
    pub(super) staging: ID3D12Resource,
}

#[cfg(windows)]
// SAFETY: the host's objects are free-threaded; the list is used under the lock alone.
unsafe impl Send for Saver {}

#[cfg(target_os = "linux")]
pub(super) struct Saver {
    pub(super) cmd: larp_gpu_abi::CmdListHandle,
    pub(super) fence: larp_gpu_abi::FenceHandle,
    pub(super) fence_val: u64,
    pub(super) staging: larp_gpu_abi::BufferId,
}

pub(super) static SAVER: Mutex<Option<Saver>> = Mutex::new(None);

pub(super) fn save(frame: u64, named: u64, n: u32, why: &str) {
    let started = std::time::Instant::now();
    let frames: Vec<Frame> = {
        let mut all = lock(&FRAMES);
        let n = all.ring.iter().take_while(|f| f.frame <= frame).count();
        all.ring.drain(..n).collect()
    };
    let (ring, head, cap) = match with_alloc(|a| {
        a.frozen = true;
        a.ring.as_ref().map(|r| (r.buffer.clone(), r.head, r.cap))
    }) {
        Some(r) => r,
        None => {
            with_alloc(|a| a.frozen = false);
            tracing::debug!("pass recorder: {why}; nothing in the ring to save");
            return;
        }
    };
    let folder = base().join(format!("record-{named}-{n}"));
    if let Err(e) = std::fs::create_dir_all(&folder) {
        with_alloc(|a| a.frozen = false);
        tracing::warn!(error = %e, folder = %folder.display(), "pass recorder: no folder for the save");
        return;
    }
    // The ring's copies still there: (byte in the ring, bytes, file, header).
    let mut reads: Vec<(u64, u64, PathBuf, Option<[u32; 5]>)> = Vec::new();
    let valid = |pos: u64| head <= pos + cap;
    for f in &frames {
        for e in &f.execs {
            for t in &e.copies {
                if let Outcome::Copied(Dest::Ring { pos, len }) = t.outcome
                    && valid(pos)
                {
                    reads.push((pos % cap, len, folder.join(format!("f{}-{}", e.frame, t.tail(e.id))), Some(t.header())));
                }
            }
            for (k, c) in e.consts.iter().enumerate() {
                if let Ok(Dest::Ring { pos, len }) = c.card
                    && valid(pos)
                {
                    reads.push((pos % cap, len, folder.join(format!("f{}-e{}-c{k}-card.bin", e.frame, e.id)), None));
                }
            }
        }
    }
    let total: u64 = reads.iter().map(|r| r.1).sum();
    let read = read_back(&ring, &reads);
    with_alloc(|a| a.frozen = false);
    let index = index_text(&frames, "ring save", why, Some((&|pos: u64| valid(pos)) as &dyn Fn(u64) -> bool), &[]);
    send(Job::Write(folder.join("index.txt"), None, index.into_bytes()));
    for f in &frames {
        constant_files(&folder, f);
    }
    TRIGGERS[2].fetch_add(1, Relaxed);
    tracing::debug!(
        "pass recorder: {why}: saved {} frames ({}..{}) to {}: {} of {} copies read back from the ring ({} MiB), the \
         title held {:.1} ms",
        frames.len(),
        frames.first().map_or(0, |f| f.frame),
        frames.last().map_or(0, |f| f.frame),
        folder.display(),
        read,
        reads.len(),
        total >> 20,
        started.elapsed().as_secs_f64() * 1e3,
    );
}

/// Reads `reads` back from `ring` in batches through the read-back buffer,
/// each batch a list run and waited for; hands the bytes to the writer.
/// The copies read back.
#[cfg(windows)]
pub(super) fn read_back(ring: &ID3D12Resource, reads: &[(u64, u64, PathBuf, Option<[u32; 5]>)]) -> usize {
    let Some(host) = crate::host::host() else { return 0 };
    let mut saver = lock(&SAVER);
    if saver.is_none() {
        let list = host.new_closed_list().ok();
        let staging = buffer(D3D12_HEAP_TYPE_READBACK, STAGING, D3D12_RESOURCE_STATE_COPY_DEST);
        if let (Some(list), Some(staging)) = (list, staging) {
            *saver = Some(Saver { list, staging });
        }
    }
    let Some(s) = saver.as_ref() else {
        tracing::warn!("pass recorder: no list or read-back buffer for a save");
        return 0;
    };
    let mut done = 0;
    let mut i = 0;
    while i < reads.len() {
        // A batch: what fits the staging buffer; a copy larger than it alone,
        // through a buffer of its own.
        let mut end = i;
        let mut used = 0u64;
        while end < reads.len() && used.next_multiple_of(ALIGN) + reads[end].1 <= STAGING {
            used = used.next_multiple_of(ALIGN) + reads[end].1;
            end += 1;
        }
        let own = (end == i).then(|| buffer(D3D12_HEAP_TYPE_READBACK, reads[i].1, D3D12_RESOURCE_STATE_COPY_DEST)).flatten();
        if end == i {
            end = i + 1;
            if own.is_none() {
                i = end;
                continue;
            }
        }
        let into = own.as_ref().unwrap_or(&s.staging);
        s.list.reset();
        let mut at = Vec::with_capacity(end - i);
        let mut offset = 0u64;
        for r in &reads[i..end] {
            offset = offset.next_multiple_of(ALIGN);
            // SAFETY: an open list; live buffers; ranges inside both.
            unsafe { s.list.list.CopyBufferRegion(into, offset, ring, r.0, r.1) };
            at.push(offset);
            offset += r.1;
        }
        s.list.close();
        host.execute(&[&s.list]);
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: offset as usize };
        // SAFETY: the list was waited for; the mapping spans its copies.
        if unsafe { into.Map(0, Some(&range), Some(&mut data)) }.is_ok() && !data.is_null() {
            for (r, &o) in reads[i..end].iter().zip(&at) {
                // SAFETY: inside the mapped range.
                let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(o as usize), r.1 as usize) }.to_vec();
                send(Job::Write(r.2.clone(), r.3, bytes));
                done += 1;
            }
            // SAFETY: mapped above; nothing written.
            unsafe { into.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        }
        i = end;
    }
    done
}

#[cfg(target_os = "linux")]
pub(super) fn read_back(ring: &larp_gpu_abi::BufferId, reads: &[(u64, u64, PathBuf, Option<[u32; 5]>)]) -> usize {
    use larp_gpu_abi::QueueKind;
    let Some(backend) = crate::backend::backend() else { return 0 };
    let mut saver = lock(&SAVER);
    if saver.is_none() {
        let cmd = backend.create_cmd_list(QueueKind::Graphics, false).ok();
        let fence = backend.create_fence(0).ok();
        let staging = make_readback_buffer(STAGING);
        if let (Some(cmd), Some(fence), Some(staging)) = (cmd, fence, staging) {
            *saver = Some(Saver { cmd, fence, fence_val: 0, staging });
        }
    }
    let Some(s) = saver.as_mut() else {
        tracing::warn!("pass recorder: no list or read-back buffer for a save");
        return 0;
    };
    let mut done = 0;
    let mut i = 0;
    while i < reads.len() {
        let mut end = i;
        let mut used = 0u64;
        while end < reads.len() && used.next_multiple_of(ALIGN) + reads[end].1 <= STAGING {
            used = used.next_multiple_of(ALIGN) + reads[end].1;
            end += 1;
        }
        let own = (end == i).then(|| make_readback_buffer(reads[i].1)).flatten();
        if end == i {
            end = i + 1;
            if own.is_none() {
                i = end;
                continue;
            }
        }
        let into = own.unwrap_or(s.staging);
        if backend.open_cmd_list(s.cmd).is_err() {
            if let Some(buf) = own {
                backend.destroy_buffer(buf);
            }
            break;
        }
        let mut at = Vec::with_capacity(end - i);
        let mut offset = 0u64;
        for r in &reads[i..end] {
            offset = offset.next_multiple_of(ALIGN);
            backend.cmd_copy_buffer_region(s.cmd, into, offset, *ring, r.0, r.1);
            at.push(offset);
            offset += r.1;
        }
        if backend.close_cmd_list(s.cmd).is_ok() {
            s.fence_val += 1;
            let val = s.fence_val;
            if backend.queue_submit(QueueKind::Graphics, &[s.cmd], &[], &[(s.fence, val)]).is_ok()
                && backend.fence_wait_cpu(s.fence, val, u64::MAX).is_ok()
            {
                with_mapped_read(&into, offset as usize, |bytes| {
                    for (r, &o) in reads[i..end].iter().zip(&at) {
                        let slice = bytes[o as usize..o as usize + r.1 as usize].to_vec();
                        send(Job::Write(r.2.clone(), r.3, slice));
                        done += 1;
                    }
                });
            }
        }
        if let Some(buf) = own {
            backend.destroy_buffer(buf);
        }
        i = end;
    }
    done
}

/// The constants' title bytes of frame `f`'s executions, as raw files.
/// A frame's constants as the title had them at the bind and at the
/// submission: one file, `f<frame>-consts.bin`, each range a line of
/// `packs.txt` as a chunk's copies are ([`write_chunks`]).
pub(super) fn constant_files(folder: &Path, f: &Frame) {
    use std::fmt::Write;
    let pack = format!("f{}-consts.bin", f.frame);
    let (mut bytes, mut lines) = (Vec::new(), String::new());
    let mut put = |name: String, b: &[u8]| {
        let _ = writeln!(lines, "{name} {pack} {} {}", bytes.len(), b.len());
        bytes.extend_from_slice(b);
    };
    for e in &f.execs {
        for (k, c) in e.consts.iter().enumerate() {
            if !c.bind.is_empty() {
                put(format!("f{}-e{}-c{k}-bind.bin", e.frame, e.id), &c.bind);
            }
            if let Some(s) = &c.submit {
                put(format!("f{}-e{}-c{k}-submit.bin", e.frame, e.id), s);
            }
        }
    }
    if !bytes.is_empty() {
        send(Job::Write(folder.join(&pack), None, bytes));
        send(Job::Append(folder.join("packs.txt"), lines));
    }
}
