#[allow(unused_imports)]
use super::*;

/// An upload waiting for a drain.
pub(super) struct Pending {
    pub(super) late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
pub(super) struct Late {
    pub(super) hosted: Arc<Hosted>,
    pub(super) shape: Arc<Shape>,
    pub(super) address: u64,
    pub(super) state: Mutex<Bytes>,
    /// Told when a read ends or the upload is dropped (a drain waits for a
    /// read the texture thread is in).
    pub(super) settled: std::sync::Condvar,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

#[cfg(target_os = "linux")]
pub(crate) type Retile = Option<crate::retile::RetileJob>;
#[cfg(not(target_os = "linux"))]
pub(crate) type Retile = ();

pub(super) enum Bytes {
    /// Not read yet.
    Waiting,
    /// One thread is reading them.
    Reading,
    /// In upload memory (the buffer and the offset in it; none: they could
    /// not be detiled, no copy), with the bytes counted against [`BOUND`].
    Read(Option<(HostBuffer, u64)>, u64, Retile),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Late {
    pub(super) fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64) -> Arc<Late> {
        Arc::new(Late { hosted, shape, address, state: Mutex::new(Bytes::Waiting), settled: std::sync::Condvar::new() })
    }

    pub(super) fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Reads and detiles `late`'s bytes unless that is done, being done by the
/// other reader (a drain then waits for it) or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
pub(super) fn read_late(late: &Late, by_drain: bool) {
    {
        let mut state = late.state();
        while by_drain && matches!(*state, Bytes::Reading) {
            state = late.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if !matches!(*state, Bytes::Waiting) {
            return;
        }
        *state = Bytes::Reading;
    }
    let _zone = larp_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // No lock is held over the read: a release marks the upload and goes on.
    let settle = |to: Bytes| {
        let mut state = late.state();
        let kept = matches!(*state, Bytes::Reading);
        if kept {
            *state = to;
        }
        drop(state);
        late.settled.notify_all();
        kept
    };
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late.hosted.texture(if by_drain { Maker::Drain } else { Maker::Thread }).is_none() {
        if settle(Bytes::Read(None, 0, Default::default())) {
            add(REFUSED, 1);
            let gone = {
                let mut shard = registry().addr_bucket(late.address).lock.write().unwrap_or_else(|e| e.into_inner());
                let its = shard.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    shard.remove_entry(late.address);
                }
                its
            };
            if gone {
                crate::descriptor::stage::left(late.address, late.address + 1);
                told(late.address);
            }
        }
        return;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let cut = |total: u64| {
        upload_then(
            total,
            |q| by_drain || q.bytes == 0 || q.bytes + total <= BOUND,
            |q, cut| {
                if !by_drain {
                    q.bytes += total;
                }
                cut
            },
        )
    };
    #[cfg(target_os = "linux")]
    let gpu = footprints.is_some_and(|f| {
        crate::retile::wanted(f.total) && with_queue(|q| by_drain || q.bytes == 0 || q.bytes + f.total <= BOUND)
    });
    #[cfg(not(target_os = "linux"))]
    let gpu = false;
    let memory = if gpu { None } else { footprints.and_then(|f| cut(f.total)) };
    let Some(f) = footprints.filter(|_| gpu || memory.is_some()) else {
        // No upload memory: the drain's turn, which goes without the copy.
        settle(if by_drain { Bytes::Read(None, 0, Default::default()) } else { Bytes::Waiting });
        return;
    };
    let mut hash = None;
    let mut memory = memory;
    let mut placed: Option<(HostBuffer, u64)> = None;
    #[allow(unused_mut)]
    let mut retile: Retile = Default::default();
    let mut cut_failed = false;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let (detiled, _missing) = with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &late.shape.runs));
        }
        #[cfg(target_os = "linux")]
        if gpu {
            if let Some(r) = crate::retile::prepare_parts(&late.shape.layout, tiled, f.total, &f.parts) {
                placed = Some((r.buffer, r.at));
                retile = Some(r.job);
                if !by_drain {
                    with_queue(|q| q.bytes += f.total);
                }
                return true;
            }
            memory = cut(f.total);
        }
        let Some((buffer, offset, at)) = memory.take() else {
            cut_failed = true;
            return false;
        };
        placed = Some((buffer, offset));
        crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
    });
    if cut_failed {
        settle(if by_drain { Bytes::Read(None, 0, Default::default()) } else { Bytes::Waiting });
        return;
    }
    let counted = if by_drain { 0 } else { f.total };
    if !settle(Bytes::Read(placed.filter(|_| detiled), counted, retile)) {
        // Released while it was read: the bytes may be anything.
        add(READ_RELEASED, 1);
        return;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        return;
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    #[cfg(feature = "diagnostics")]
    late.hosted.read_for_copy(late.address, &late.shape, _missing);
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        let mut shard = registry().addr_bucket(late.address).lock.write().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = shard.entries.get_mut(&late.address)
            && Arc::ptr_eq(&e.hosted, &late.hosted)
        {
            if hash.is_some() {
                e.hash = hash;
            }
            #[cfg(feature = "diagnostics")]
            {
                let serial = e.serial;
                not_there(&shard, (late.address, serial), &late.shape, _missing, by_drain, crate::frame::current());
            }
        }
    }
}

/// Hands `late` to the texture thread, started at the first one. Without
/// the thread the drain reads it.
pub(super) fn send_late(late: &Arc<Late>) {
    static THREAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Arc<Late>>>>> = OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Arc<Late>>();
        let work = move || {
            crate::host::frame_thread();
            for late in receive {
                read_late(&late, false);
            }
        };
        match std::thread::Builder::new().name("larp-textures".into()).spawn(work) {
            Ok(_) => Some(Mutex::new(send)),
            Err(e) => {
                tracing::warn!("texture events: no texture thread, the drains read the textures' bytes: {e}");
                None
            }
        }
    });
    if let Some(send) = thread {
        let _ = send.lock().unwrap_or_else(|e| e.into_inner()).send(late.clone());
    }
}

pub(super) struct Arena {
    pub(super) buffer: HostBuffer,
    pub(super) data: *mut u8,
    pub(super) used: u64,
}

#[derive(Default)]
pub(super) struct Queue {
    pub(super) uploads: Vec<Pending>,
    /// Title slots the events wrote, to make at the drain.
    pub(super) mirrors: Vec<u64>,
    /// Title slots to make null at the drain if their host slot still shows
    /// that texture (its memory was released).
    pub(super) unbind: Vec<(u64, Arc<Hosted>)>,
    /// Upload bytes waiting.
    pub(super) bytes: u64,
    pub(super) arena: Option<Arena>,
    /// Uploads into title texture objects' host copies (the video planes),
    /// in event order, their bytes taken at the event ([`take_objects`]).
    pub(super) objects: Vec<ObjectUpload>,
}
// SAFETY: D3D12 objects are free-threaded; the arena's mapping is written
// only by the thread that cut the piece.
unsafe impl Send for Queue {}

/// Upload memory a cut lacks ([`Queue::cut`]): a buffer of its own of
/// that many bytes, or a new arena.
pub(super) enum Want {
    Own(u64),
    Arena,
}

/// Upload memory made for a [`Want`], with no lock held ([`make_upload`]).
pub(super) enum Made {
    Own(HostBuffer, *mut u8),
    Arena(Arena),
}

/// A cut of upload memory: the buffer, the offset in it, where the CPU
/// writes the bytes.
pub(super) type Cut = (HostBuffer, u64, *mut u8);

/// The upload memory `want` asks for. Called with no lock held: a creation
/// is a driver call.
#[cfg(windows)]
pub(super) fn make_upload(want: Want) -> Option<Made> {
    let host = crate::host::host()?;
    Some(match want {
        Want::Own(len) => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, len)?;
            Made::Own(buffer, data)
        }
        Want::Arena => {
            let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, ARENA)?;
            crate::host::name(&buffer, || "texture events' upload memory".into());
            Made::Arena(Arena { buffer, data, used: 0 })
        }
    })
}

#[cfg(target_os = "linux")]
pub(super) fn make_upload(want: Want) -> Option<Made> {
    let backend = crate::backend::backend()?;
    Some(match want {
        Want::Own(len) => {
            let buffer = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, len, false, false).ok()?;
            let Some(data) = backend.buffer_mapped_ptr(buffer) else {
                backend.destroy_buffer(buffer);
                return None;
            };
            Made::Own(crate::host::OwnedBuffer::new(buffer), data)
        }
        Want::Arena => {
            let buffer = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, ARENA, false, false).ok()?;
            let Some(data) = backend.buffer_mapped_ptr(buffer) else {
                backend.destroy_buffer(buffer);
                return None;
            };
            backend.set_buffer_debug_name(buffer, "texture events' upload memory");
            Made::Arena(Arena { buffer: crate::host::OwnedBuffer::new(buffer), data, used: 0 })
        }
    })
}

impl Queue {
    /// `len` bytes of upload memory on [`PLACEMENT`], cut from the arena, or
    /// what must be made first. `made`, memory made for an earlier `Want` of
    /// the same `len`: a buffer of its own is taken; an arena replaces the
    /// current one only if that still lacks room. What is not used any more
    /// (the made arena, or the one it replaced) is handed back, to be let go
    /// after the lock.
    pub(super) fn cut(&mut self, len: u64, made: Option<Made>) -> Result<(Cut, Option<Made>), Want> {
        if len > OWN_UPLOAD {
            return match made {
                Some(Made::Own(buffer, data)) => Ok(((buffer, 0, data), None)),
                _ => Err(Want::Own(len)),
            };
        }
        let len = len.next_multiple_of(PLACEMENT);
        let spare = if self.arena.as_ref().is_none_or(|a| a.used + len > ARENA) {
            match made {
                Some(Made::Arena(a)) => self.arena.replace(a).map(Made::Arena),
                _ => return Err(Want::Arena),
            }
        } else {
            made
        };
        let a = self.arena.as_mut().ok_or(Want::Arena)?;
        let at = a.used;
        a.used += len;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Ok(((a.buffer.clone(), at, unsafe { a.data.add(at as usize) }), spare))
    }
}

/// `len` bytes of upload memory cut under `QUEUE`, and `then` run on the
/// queue with the cut in the same lock section. `may` decides under the
/// lock whether to cut at all (`None` if not).
///
/// `QUEUE` protects the queue only: memory to be made (a new arena, or a
/// buffer of its own over [`OWN_UPLOAD`]) is made with the lock let go
/// ([`make_upload`]), so that the drains are not held up by a creation;
/// then the lock is taken again, `may` decided again, and the cut made
/// with the new memory, which replaces the arena only if it still lacks
/// room (another cut may have made one meanwhile; the spare is let go after
/// the lock).
pub(super) fn upload_then<R>(len: u64, may: impl Fn(&Queue) -> bool, then: impl FnOnce(&mut Queue, Cut) -> R) -> Option<R> {
    let want = {
        let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let q = g.get_or_insert_with(Queue::default);
        if !may(q) {
            return None;
        }
        match q.cut(len, None) {
            Ok((cut, _)) => return Some(then(q, cut)),
            Err(want) => want,
        }
    };
    let made = make_upload(want)?;
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    let q = g.get_or_insert_with(Queue::default);
    if !may(q) {
        drop(g);
        drop(made);
        return None;
    }
    let (cut, spare) = q.cut(len, Some(made)).ok()?;
    let r = then(q, cut);
    drop(g);
    drop(spare);
    Some(r)
}

pub(super) static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

pub(super) fn with_queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    let mut g = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Queue::default))
}

/// One event at a time: its registry decision, host texture and upload.
pub(super) static EVENT: Mutex<()> = Mutex::new(());

thread_local! {
    pub(super) static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by the texture thread, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
pub(super) enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}
