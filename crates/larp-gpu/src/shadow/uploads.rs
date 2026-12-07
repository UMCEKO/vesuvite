#[allow(unused_imports)]
use super::*;

/// Why a taken buffer's or a buffer object's bytes go up from title
/// memory.
#[derive(Clone, Copy)]
pub(crate) enum Upload {
    /// Its initial data, or a write lock closed before its copy was made
    /// (a buffer object: its first use).
    First,
    /// A write lock closed.
    Written,
    /// A readback object's CPU write, found at a lock's close
    /// (`crate::copyback`, which counts it).
    Readback,
}

/// An upload of title memory to a copy in the card's memory, waiting for
/// the next submission ([`owned_sends`]): the caller copies `len` bytes
/// from `offset` in `upload` to the start of `copy` ahead of the
/// submission's lists.
pub(crate) struct OwnedSend {
    pub(crate) copy: Arc<Shadow>,
    pub(crate) upload: crate::staging::HostBuffer,
    pub(crate) offset: u64,
    pub(crate) len: u64,
    /// The upload arena it was cut from (`crate::staging::Piece`); none for
    /// a buffer of its own, which the caller retires once it is on the queue.
    pub(super) arena: Option<usize>,
}

impl OwnedSend {
    /// Whether `upload` is a buffer of its own (retired by the caller).
    pub(crate) fn own_buffer(&self) -> bool {
        self.arena.is_none()
    }
}

/// The uploads waiting, and the upload memory they are cut from.
pub(super) struct Sends {
    pub(super) sends: Vec<OwnedSend>,
    pub(super) staging: crate::staging::Staging,
}

pub(super) static OWNED_SENDS: Mutex<Sends> = Mutex::new(Sends {
    sends: Vec::new(),
    staging: crate::staging::Staging::new("upload memory of buffer objects and taken buffers", crate::bufobj::upload_memory),
});

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let released = match OWNED_SENDS.try_lock() {
        Ok(mut sends) => sends.staging.trim(finished, now),
        Err(_) => return,
    };
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "buffer objects: released idle upload arenas");
    }
}

/// Whether [`OWNED_SENDS`] may hold any (asked at every submission).
pub(super) static OWNED_WAITING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Uploads of taken buffers' bytes since the start, by [`Upload`]: count
/// and bytes each, then those that found no upload buffer.
pub(crate) static OWNED_UPLOADS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`OWNED_SENDS`] taken for a copy's first upload ([`Upload::First`]) by
/// [`lookup`], with the piece of upload memory cut for it: under the table's
/// write lock, before the copy is stored in the table and before that lock
/// is let go. The caller stores the copy, lets the table go and queues the
/// upload ([`owned_upload_held`]). Another thread finds the copy only once
/// the table is let go, so its next submission ([`owned_sends`]) waits for
/// this lock and takes the upload, and a close's upload of the copy
/// ([`object_written`], [`taken_written`], [`readback_written`]) queues
/// behind it, with later bytes. A submission asks first whether any upload
/// waits ([`owned_sends_waiting`]): told so here, before the table is let
/// go.
///
/// The piece is cut here, before anything is stored: `Err` where upload
/// memory must be made first. The caller then stores nothing, lets both
/// locks go, makes it ([`crate::staging::Want::make`]) and tries the store
/// again with it (`made`), so that the copy is never in the table while its
/// first upload is not queued and [`OWNED_SENDS`] is free. What of `made`
/// is not used stays in it, for the caller to drop with no lock held.
///
/// The one place the two locks nest, in this order. Nothing done under
/// [`OWNED_SENDS`] takes the table's lock, waits for a thread that holds
/// it, or makes memory on the host: the cut from upload memory made
/// already, the store of the copy with what goes with it (the buffer
/// object's first use, the readback's note of its copy, the staged views'
/// change: locks of their own, under which nothing else is taken), the
/// read of title memory (it does not wait for a change of the mapping,
/// `crate::safecopy::read`), and the counts' and checks' own locks. Its
/// cost: the table's write lock, which every recording thread's
/// find waits for, is held while this waits for an upload under way on
/// another thread (a cut and a read of title memory), at a copy's first use
/// only; this copy's own bytes are read with the table let go.
pub(super) fn first_sends(
    len: u64,
    made: &mut Option<crate::staging::Made>,
) -> Result<(std::sync::MutexGuard<'static, Sends>, crate::staging::Piece), crate::staging::Want> {
    let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    let piece = sends.staging.cut_from(len, made)?;
    OWNED_WAITING.store(true, Ordering::Release);
    Ok((sends, piece))
}

/// The bytes of title memory under the copy `shadow` (a taken buffer's, a
/// buffer object's), now, into upload memory that goes to the copy on the
/// card ahead of the next submission's lists ([`owned_sends`];
/// `Host::small_send`). The piece is cut, the bytes read and the upload
/// queued in one section of [`OWNED_SENDS`]: a later upload holds later
/// bytes, whichever threads make them. Upload memory is made with the lock
/// let go (`crate::staging`): the submitting thread waits for this lock.
pub(super) fn owned_upload(shadow: &Arc<Shadow>, why: Upload) {
    let mut made: Option<crate::staging::Made> = None;
    loop {
        let mut sends = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
        match sends.staging.cut_from(shadow.len, &mut made) {
            Ok(piece) => {
                owned_upload_held(sends, piece, shadow, why);
                // (Made for another length: dropped unlocked.)
                drop(made);
                return;
            }
            Err(want) => {
                drop(sends);
                drop(made.take());
                match want.make() {
                    Some(m) => made = Some(m),
                    None => {
                        no_upload(shadow);
                        return;
                    }
                }
            }
        }
    }
}

/// No upload memory could be made for the copy `shadow`'s upload: its bytes
/// did not go up (counted; said once).
pub(super) fn no_upload(shadow: &Shadow) {
    if shadow.uploaded.is_some() {
        crate::bufobj::no_upload();
    } else if OWNED_UPLOADS[4].fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::warn!(
            start = format_args!("{:#x}", shadow.start),
            len = shadow.len,
            "taken buffer: its bytes could not go up to its copy, no upload buffer"
        );
    }
}

/// [`owned_upload`] with [`OWNED_SENDS`] held already (`sends`) and the
/// piece of upload memory cut in that same section (`piece`, of
/// `shadow.len` bytes at least).
pub(super) fn owned_upload_held(
    mut sends: std::sync::MutexGuard<'static, Sends>,
    piece: crate::staging::Piece,
    shadow: &Arc<Shadow>,
    why: Upload,
) {
    let len = shadow.len;
    let crate::staging::Piece { buffer: upload, offset, data, arena } = piece;
    // SAFETY: the upload memory's mapping, `len` bytes at least.
    let into = unsafe { std::slice::from_raw_parts_mut(data, len as usize) };
    match &shadow.uploaded {
        Some(object) => {
            let why = match why {
                Upload::First => crate::bufobj::Sent::First,
                Upload::Written | Upload::Readback => crate::bufobj::Sent::Close,
            };
            // Diagnostics builds' check hashes what goes up: read beside,
            // not from the upload memory (write-combined).
            #[cfg(feature = "diagnostics")]
            {
                let mut beside = vec![0u8; len as usize];
                if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
                    beside.fill(0);
                }
                into.copy_from_slice(&beside);
                crate::bufobj::sent(object, why, &beside);
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                if !crate::host::read_title(shadow.start as *const u8, into) {
                    into.fill(0);
                }
                crate::bufobj::sent(object, why, into);
            }
        }
        None => {
            // A readback object: what goes up is what the layer left on the
            // card, hashed beside (the upload memory is write-combined).
            if let Some(rb) = &shadow.readback {
                let mut beside = vec![0u8; len as usize];
                if !crate::host::read_title(shadow.start as *const u8, &mut beside) {
                    beside.fill(0);
                }
                into.copy_from_slice(&beside);
                crate::copyback::readbacks::sent_up(rb, &beside);
            } else if !crate::host::read_title(shadow.start as *const u8, into) {
                // A page not readable reads as zeros.
                into.fill(0);
            }
            if !matches!(why, Upload::Readback) {
                let i = why as usize * 2;
                OWNED_UPLOADS[i].fetch_add(1, Ordering::Relaxed);
                OWNED_UPLOADS[i + 1].fetch_add(len, Ordering::Relaxed);
            }
        }
    }
    sends.sends.push(OwnedSend { copy: shadow.clone(), upload, offset, len, arena });
    OWNED_WAITING.store(true, Ordering::Release);
}

/// Whether uploads of taken buffers or buffer objects wait for a
/// submission ([`owned_sends`]).
pub(crate) fn owned_sends_waiting() -> bool {
    OWNED_WAITING.load(Ordering::Acquire)
}

/// The uploads waiting, in the order they were made, taken by submission
/// `number`: the caller copies each ahead of the submission's lists and
/// retires the upload buffers of their own once they are on the queue. The
/// arenas they were cut from are used again once that submission has
/// finished.
pub(crate) fn owned_sends(number: u64) -> Vec<OwnedSend> {
    let mut s = OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner());
    OWNED_WAITING.store(false, Ordering::Release);
    let sends = std::mem::take(&mut s.sends);
    for send in &sends {
        s.staging.taken(send.arena, number);
    }
    sends
}
