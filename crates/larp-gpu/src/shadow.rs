//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! Root views of the engine's size are taken exactly that far, whole
//! (`crate::rootsize`, `Shadow::take_exact`).
//! The rules about ranges shaders write are the same there.
//!
//! The copy-back of what shaders wrote runs on a thread of its own (the
//! relay), beside the submitting thread and outside the submission lock;
//! `crate::host::late` says what it does (it is off in the timing run;
//! what follows is not). So a copy keeps:
//!
//! - the ranges shaders may be writing are counted per submission
//!   ([`Flights`]): a range two flights declared stays closed to refreshes
//!   until both have been copied back;
//! - the merge of what the card wrote never stores into memory the card
//!   may be writing ([`merge_piece`]): what it learns goes into title
//!   memory and into the copy's reference (the snapshot, or the CPU's side
//!   of a copy in the card's memory), under that reference's lock. Into
//!   title memory it stores only the bytes the card changed: the title's
//!   threads may be writing the bytes between them ([`store_runs`]);
//! - what goes up to a copy in the card's memory is numbered
//!   ([`card_dirty`]), so that a merge can tell the title's bytes the card
//!   had not received from bytes the card wrote.
//!
//! The table of title buffers' lock, and the lock of the uploads waiting
//! ([`first_sends`]), protect what they hold; a host call that makes memory
//! is made with no such lock held, since the frame's threads wait for
//! them, and its result is stored under the lock with the entry looked up
//! again ([`lookup`], [`owned_upload`], `crate::staging`).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

#[cfg(target_os = "linux")]
use larp_gpu_abi::{BufferId, HeapId, MemoryKind, MemoryPool};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

#[cfg(windows)]
use crate::host::host;
use crate::host::HostList;
use crate::watch::PAGE;

#[cfg(windows)]
type HostBuffer = ID3D12Resource;
#[cfg(target_os = "linux")]
type HostBuffer = BufferId;

#[cfg(windows)]
type HostHeap = windows::Win32::Graphics::Direct3D12::ID3D12Heap;
#[cfg(target_os = "linux")]
type HostHeap = HeapId;

#[cfg(windows)]
type HostFlags = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS;
#[cfg(target_os = "linux")]
type HostFlags = u32;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: HostBuffer,
    /// `buffer`'s bytes and creation flags, asked of the host once
    /// ([`Shadow::host_shape`]).
    host_shape: std::sync::OnceLock<(u64, HostFlags)>,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Pending>,
    /// How many submissions not yet copied back declared each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// The frame a title buffer's copy was last asked for in (for the
    /// count of small copies asked for per frame, [`SMALL`]).
    seen: AtomicU64,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// `buffer` is in the card's memory and `data` maps it there
    /// (write-combined, over the bus): the CPU writes it and must not read
    /// it ([`WINDOW_MAPPED_MOST`]).
    mapped: bool,
    /// The memory is the GPU's
    /// ([`Shadow::owned`]). `buffer` is in the card's memory and the only
    /// holder of the bytes; `data` is null and nothing is copied either way.
    owned: bool,
    /// Of such a copy: a buffer of the write-combined heap the GPU owns from
    /// its creation to its release (`crate::wcheap`), not the alias pool.
    taken: bool,
    /// Of such a copy: a buffer of pieces (`crate::pieces`), over the
    /// pieces' addresses of its slots, not a title buffer's.
    pieces: bool,
    /// Of such a copy: the title's graphics heap fed in the card's memory
    /// (`crate::heapfeed`, [`Shadow::fed_copy`]). Shaped as the copy of
    /// memory the GPU owns, but its truth is title memory, whose bytes go
    /// up to it at its making and at each range the title announces
    /// written; what shaders write stays in it.
    fed: bool,
    /// Of the fed heap: the host heap `buffer` is placed over, for buffers
    /// of the same bytes on another element grid ([`Shadow::on_element`]).
    lines: Option<Lines>,
    /// Of such a copy: a buffer object the CPU writes and the GPU only
    /// reads (`crate::bufobj`). Shaped as the copy of memory the GPU owns,
    /// but its truth is title memory, whose bytes go up to it at its first
    /// use and at each close of a write lock on it.
    uploaded: Option<Arc<crate::bufobj::Object>>,
    /// Of a taken buffer's copy: a readback object (`crate::copyback`),
    /// whose ranges the lists declare written are copied back into title
    /// memory behind their submission.
    readback: Option<Arc<crate::copyback::readbacks::Readback>>,
    /// What the copy holds of final ranges (streamed chunks, the
    /// write-combined heap's buffers), and at which generation
    /// (`crate::finals`).
    held: crate::finals::Held,
    #[cfg(target_os = "linux")]
    read_in: AtomicU64,
    /// The frame [`Shadow::gpu_writes`] last declared shader writes; 0 if never.
    #[cfg(target_os = "linux")]
    last_gpu_write_frame: AtomicU64,
    /// Slab copies into `buffer` were queued since the CPU side last settled them ([`Shadow::settle_slab_gpu_copies`]).
    #[cfg(target_os = "linux")]
    slab_gpu_copied: AtomicBool,
    /// Keeps the alias-pool heap `buffer` is placed in alive until the buffer is retired (fields drop after `Drop::drop`).
    #[cfg(target_os = "linux")]
    pool_heap: Option<Arc<crate::poolheap::HeapGuard>>,
}

/// The host heap a copy's buffer is placed in, from [`LEAD`] to its end,
/// and the buffers placed in it from another 64 KiB line on
/// ([`Shadow::on_element`]).
struct Lines {
    heap: HostHeap,
    /// The copy's buffer's bytes; the heap has [`LEAD`] more below them.
    bytes: u64,
    /// By the heap byte it starts at: the buffer from there to the heap's
    /// end. Made at the first view that needs it and kept while the copy
    /// stands.
    made: Mutex<Vec<(u64, HostBuffer)>>,
}

/// Bytes of a fed heap's host heap below its copy's buffer: two 64 KiB
/// lines, from which buffers start before the copy, for typed views in
/// its first lines off the copy's element grid (12-byte elements move
/// 4 bytes a line, so two lines below reach every dword) ([`grid_start`]).
const LEAD: u64 = 2 << 16;

/// For a view `offset` bytes into a copy placed `lead` bytes into its host
/// heap, with elements of `element` bytes: the heap byte, on a 64 KiB line
/// and not the copy's own first byte, from which a buffer has the view's
/// first byte a whole number of elements in. Lines above the copy's start
/// are tried before those below it, nearest first. `None` if no line up to
/// the view's byte has it, or `element` is 0.
fn grid_start(offset: u64, element: u64, lead: u64) -> Option<u64> {
    const LINE: u64 = 1 << 16;
    if element == 0 {
        return None;
    }
    let at = lead.checked_add(offset)?;
    // The grid repeats within `element` lines either way.
    let above = (1..element).map(|k| lead + k * LINE);
    let below = (1..element).filter_map(|k| lead.checked_sub(k * LINE));
    above.chain(below).find(|&from| from <= at && (at - from).is_multiple_of(element))
}

mod cards;
#[allow(unused_imports)]
pub use cards::*;

mod pending;
#[allow(unused_imports)]
pub use pending::*;

mod wide;
#[allow(unused_imports)]
pub use wide::*;

mod scan;
#[allow(unused_imports)]
pub use scan::*;

mod stats;
#[allow(unused_imports)]
pub use stats::*;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Bytes from a title address to the end of the host buffer: a copy in
    /// the card's memory is made on 64 KiB ([`Shadow::owned_copy`],
    /// [`Shadow::uploaded_copy`]), so a view the host wants on 256 bytes
    /// has room past the title's last byte.
    pub(crate) fn room(&self, address: u64) -> u64 {
        let width = if self.owned { self.len.next_multiple_of(1 << 16) } else { self.len };
        (self.start + width).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// An answer of [`find`] the bind path kept (`crate::draw`) is used again: a window's use is noted
    /// as [`loose`] notes each ask, so that [`let_go_idle`] lets it go only
    /// after the idle time from its last use.
    pub(crate) fn used_again(&self) {
        if self.window {
            crate::host::note_used(&self.used);
        }
    }

    /// A use by `list` of `len` bytes at `address` of a copy it asked for
    /// already ([`Shadow::refresh`]) with nothing emptied since
    /// (`HostList::refresh_key`): the list holds the copy and brings it up
    /// to date, so what is left of the ask is the window's use noted
    /// ([`Shadow::used_again`]) and, for a buffer object's copy, the list's
    /// use of it while a write lock on it is open (a lock may open between
    /// two uses).
    pub(crate) fn used_by(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.used_again();
        if let Some(object) = &self.uploaded
            && object.lock_open()
            && list.note_open_use(object)
        {
            #[cfg(feature = "diagnostics")]
            crate::bufobj::rings::used(object, address, len, len.min(self.start + self.len - address), ask.who_words());
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, len, ask);
    }

    /// Whether the copy is a window of memory in no known buffer.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn window(&self) -> bool {
        self.window
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset. `ask`: who asks,
    /// and what the title declared (diagnostics, `crate::askwhy`).
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: refresh asked");
        // The layer's card buffer: only held.
        if self.owned {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize, ask);
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): whether
    /// [`Shadow::refresh`] of `len` bytes at `address` in `list` would push
    /// nothing now: the list asked it since its refreshes were last emptied,
    /// or holds this copy whose card buffer is the layer's.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> bool {
        if self.owned {
            return list.holds_copy(self);
        }
        let len = len.min(self.start + self.len - address);
        list.refresh_asked(self, address as usize, len as usize)
    }

    /// Whether the copy's card buffer is the layer's own (memory the GPU
    /// owns, a buffer of pieces, and unlike [`Shadow::owned`] also a buffer
    /// object's copy and the fed heap): what a list needs of it is only
    /// that the list holds it ([`Shadow::owned_use`]).
    pub(crate) fn only_held(&self) -> bool {
        self.owned
    }

    /// An ask of `list` for `asked` bytes at `address` (by `ask`) of a copy
    /// whose card buffer is the layer's ([`Shadow::only_held`]): nothing to
    /// bring up to date; the copy, and with it its buffer, lives until the
    /// list is reset, and the submission's plan counts it as read by the
    /// list (`HostList::hold_copy`, once per list). Whether this was the
    /// list's first hold of it. A buffer object's copy also notes the use
    /// if a write lock on the object is open now: a list's read of it under
    /// an open lock is asked here, or follows an ask in the same list made
    /// while that lock was open (`crate::bufobj::opened`).
    pub(crate) fn owned_use(self: &Arc<Self>, list: &HostList, address: u64, asked: u64, ask: crate::askwhy::Ask) -> bool {
        let len = asked.min(self.start + self.len - address);
        let first = list.hold_copy(self);
        // A buffer object's copy: its truth is title memory, which is not
        // the GPU's. A list that uses it while a write lock on it is open is
        // noted (the open-lock count), and the first use of each list said
        // to the open-lock diagnostic of the two watched rings.
        if let Some(object) = &self.uploaded {
            if object.lock_open() && list.note_open_use(object) {
                #[cfg(feature = "diagnostics")]
                crate::bufobj::rings::used(object, address, asked, len, ask.who_words());
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (address, len, asked, ask);
            return first;
        }
        // The fed heap: its truth is title memory, not the GPU's. With the
        // feed's check the list notes the read, for its submission.
        if self.fed {
            #[cfg(feature = "diagnostics")]
            if crate::heapfeed::check_on() {
                list.fed_read(address, len, ask);
            }
            return first;
        }
        #[cfg(feature = "diagnostics")]
        crate::regions::kept(address as usize, len as usize);
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, len);
        first
    }

    /// Brings exactly `len` bytes at `address` up to date when `list` is
    /// submitted, copied whole from title memory with nothing asked of the
    /// guards or the write watch ([`Shadow::take_exact`]): a root view read
    /// by the engine's size (`crate::rootsize`). Keeps the copy alive until
    /// the list is reset.
    pub(crate) fn refresh_exact(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: exact refresh asked");
        if self.owned {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_exact(self, address as usize, len as usize, ask);
    }

    /// The host buffer's bytes and its creation flags: what every buffer
    /// view made on it is bounded and typed by. Asked of the host once, a
    /// call into it otherwise at every view.
    pub(crate) fn host_shape(&self) -> (u64, HostFlags) {
        *self.host_shape.get_or_init(|| {
            #[cfg(windows)]
            {
                // SAFETY: a live buffer.
                let d = unsafe { self.buffer.GetDesc() };
                (d.Width, d.Flags)
            }
            #[cfg(target_os = "linux")]
            {
                crate::backend::backend().map_or((self.len, 0), |b| {
                    let d = b.buffer_desc(self.buffer);
                    (d.width, d.flags)
                })
            }
        })
    }

    fn new(buffer: HostBuffer, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            buffer,
            host_shape: std::sync::OnceLock::new(),
            data,
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            seen: AtomicU64::new(u64::MAX),
            window: false,
            mapped: false,
            owned: false,
            taken: false,
            pieces: false,
            fed: false,
            lines: None,
            uploaded: None,
            readback: None,
            held: Default::default(),
            #[cfg(target_os = "linux")]
            read_in: AtomicU64::new(0),
            #[cfg(target_os = "linux")]
            last_gpu_write_frame: AtomicU64::new(0),
            #[cfg(target_os = "linux")]
            slab_gpu_copied: AtomicBool::new(false),
            #[cfg(target_os = "linux")]
            pool_heap: None,
        }
    }

}

mod make;
#[allow(unused_imports)]
pub use make::*;

mod writes;
#[allow(unused_imports)]
pub use writes::*;

mod merge;
#[allow(unused_imports)]
pub use merge::*;

mod copies;
#[allow(unused_imports)]
pub use copies::*;

/// Diagnostics. Nothing here changes a copy or counts as a use of it.
#[cfg(feature = "diagnostics")]
impl Shadow {
    /// Where shaders find the copy: "card" (a card side), "mapped" (the
    /// card's memory the CPU maps), "fed" (the graphics heap fed in the
    /// card's memory),
    /// "pcw" and "pcb" (a window, a title buffer's copy, in the PC's
    /// memory).
    pub(crate) fn placement(&self) -> &'static str {
        if self.pieces {
            "pieces"
        } else if self.uploaded.is_some() {
            "uploaded"
        } else if self.fed {
            "fed"
        } else if self.owned {
            "owned"
        } else if self.card.is_some() {
            "card"
        } else if self.mapped {
            "mapped"
        } else if self.window {
            "pcw"
        } else {
            "pcb"
        }
    }
}

mod interval;
#[allow(unused_imports)]
pub use interval::*;

mod registry;
#[allow(unused_imports)]
pub use registry::*;

mod uploads;
#[allow(unused_imports)]
pub use uploads::*;

mod views;
#[allow(unused_imports)]
pub use views::*;

/// Diagnostics of [`view_extent`] and of the windows outside buffers in the
/// two heaps.
#[cfg(feature = "diagnostics")]
mod padded;

mod resolve;
#[allow(unused_imports)]
pub use resolve::*;

#[cfg(test)]
mod tests;

mod more_tests;
#[allow(unused_imports)]
pub use more_tests::*;

#[cfg(test)]
mod interval_index_tests;
