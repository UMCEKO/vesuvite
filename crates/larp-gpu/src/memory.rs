//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`larp_shader::emit::SLOT_MEMORY`: the
//! title's programs that walk the console's ray-tracing structures, the
//! only ones whose translations do; the structures lie in plain title
//! memory, in no buffer object, and nothing builds them).
//!
//! The copies are the ones every other access uses ([`crate::shadow`]: a
//! title buffer's copy, or the 4 MiB window of memory outside buffers), so
//! a root view and a raw address reach the same host bytes. This module
//! keeps what a shader needs to find them:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one buffer for all lists, entries only ever go from empty to
//!   filled;
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the copies exist from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs; the
//!   addresses a dispatch is given as root views are made ready before it.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. So before a dispatch the host makes ready everything it
//! can see the dispatch name: the whole copy around each root view, around
//! each pair of root constants that is a title address and around each
//! root constant that is one in 256-byte units, and the 4 MiB after each
//! (a structure may cross a window's end).
//!
//! shortcut: a copy that is numbered is kept until nothing named it for
//! [`IDLE_FRAMES`] frames, and there are at most [`COPIES`] of them (4 MiB
//! windows mostly: 4 GiB at most). Every list of such a shader brings up
//! to date the numbered copies something named in the last [`IDLE_FRAMES`]
//! frames and, if it can store by address, declares them written (the
//! bytes are compared on the CPU afterwards, as for any unordered access
//! view): a dirty-page mask written by the shader would bound both.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[cfg(target_os = "linux")]
use larp_gpu_abi::{BufferId, MemoryKind, MemoryPool};
use larp_shader::emit::{MEMORY_FAULTS, MEMORY_PAGES};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

use crate::askwhy::{Ask, Who};
use crate::descriptor::host::HostHeap;
#[cfg(windows)]
use crate::host::host;
use crate::host::HostList;
use crate::shadow::Shadow;

#[cfg(windows)]
type HostBuffer = ID3D12Resource;
#[cfg(target_os = "linux")]
type HostBuffer = BufferId;

/// Copies that can be numbered (the run of heap slots is one longer). A
/// listed frame of the opening cutscene names about 50 windows.
const COPIES: u32 = 1023;
type CopyNumber = u16;
const _: () = assert!(COPIES <= CopyNumber::MAX as u32);
/// A window of memory outside buffers (`shadow.rs`).
const CELL: u64 = 4 << 20;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// A buffer of pieces (`crate::pieces`) is numbered in sections of this
/// size (a large one is one section): a raw view reaches 2^27 dwords at
/// most, and a directory offset is 32 bits.
const SECTION: u64 = crate::pieces::LARGE;

struct Memory {
    /// Buffer, its mapping, its GPU address.
    directory: (HostBuffer, *mut u32, u64),
    /// CPU mirror of directory copy numbers only (0: no copy); offsets live only in the directory.
    copy_numbers: Vec<CopyNumber>,
    faults: (HostBuffer, *mut u32, u64),
    /// Copy `n` is `copies[n - 1]`; None: a number given back ([`Memory::give_back`]), free.
    copies: Vec<Option<Numbered>>,
    /// Numbered copies by [`CopyKey`]: backing and section (`u64::MAX` for a whole copy).
    by_shadow: HashMap<CopyKey, CopyNumber>,
    /// Zero-based copy indices given back, free.
    free: Vec<CopyNumber>,
    /// Numbers handed out so far: each hand-out's id (`Numbered::id`).
    handed: u64,
    /// Per host view heap (by address): the first slot of its run, the
    /// hand-out whose view each slot shows (0: the null view), and
    /// `handed` when the run was last brought up to date.
    heaps: HashMap<usize, HeapRun>,
    /// The frame the faults were last read in.
    frame: u64,
    /// The frame now, for `Numbered::used`.
    now: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
    /// Slabs whose numbers were given back, let go with the lock let go ([`LetGo`]).
    #[cfg(target_os = "linux")]
    evicted: Vec<Arc<crate::titleslab::ImportedSlab>>,
}

enum CopyBacking {
    Shadow(Arc<Shadow>),
    #[cfg(target_os = "linux")] Slab(Arc<crate::titleslab::ImportedSlab>),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CopyKey {
    Shadow(usize, u64),
    #[cfg(target_os = "linux")] Slab(u64, u64),
}

impl CopyBacking {
    fn shadow(&self) -> Option<&Arc<Shadow>> {
        match self { Self::Shadow(s) => Some(s), #[cfg(target_os = "linux")] Self::Slab(_) => None }
    }

    fn buffer(&self) -> &HostBuffer {
        match self { Self::Shadow(s) => &s.buffer, #[cfg(target_os = "linux")] Self::Slab(s) => &s.buffer }
    }
}

/// A numbered copy.
struct Numbered {
    backing: CopyBacking,
    /// Which hand-out of its number this is (unique over the run).
    id: u64,
    /// The last frame something named one of its pages (a root view, a
    /// constant, a fault).
    used: std::cell::Cell<u64>,
    /// The directory pages that show it.
    pages: Vec<u32>,
    /// Of a buffer of pieces: the section numbered, as its offset in the
    /// copy and its bytes; the directory's offsets and the
    /// raw view are the section's.
    section: Option<(u64, u64)>,
}

impl Numbered {
    /// The title memory the number stands for: the copy's, or its section's.
    fn span(&self) -> (u64, u64) {
        let (start, len) = match &self.backing {
            CopyBacking::Shadow(s) => s.span(),
            #[cfg(target_os = "linux")]
            CopyBacking::Slab(s) => (0, s.len),
        };
        self.section.map_or((start, len), |(at, n)| (start + at, n))
    }

    fn key(&self) -> CopyKey {
        let at = self.section.map_or(u64::MAX, |s| s.0);
        match &self.backing {
            CopyBacking::Shadow(s) => CopyKey::Shadow(Arc::as_ptr(s) as usize, at),
            #[cfg(target_os = "linux")]
            CopyBacking::Slab(s) => CopyKey::Slab(s.section_id, at),
        }
    }
}

struct HeapRun {
    base: u32,
    shown: Vec<u64>,
    handed: u64,
}

/// A number is given back only if nothing named its copy for this many
/// frames: lists recorded since have run by then, and none of those after
/// reaches the copy through the directory (they find the page empty, note
/// a fault, and it gets a number again).
const IDLE_FRAMES: u64 = 8;

/// Per frame: numbers given back, pages left without a copy for want of a
/// number (diagnostics).
static GIVEN_BACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NO_NUMBER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Copies let go because only this table still held them
/// ([`Memory::orphans`]), since the start, and their bytes.
static ORPHANS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a numbered copy is let go: only this table holds it (`holders`,
/// the strong count of its `Arc`, is 1) and nothing named it for
/// [`IDLE_FRAMES`] frames. Every table that hands a copy out holds it (a
/// title buffer's entry, the windows', the pieces', the fed heap), and so
/// does every list that reads or writes it until its reset: held by none,
/// its title buffer was released or replaced, no ask finds it again and
/// nothing brings it up to date. Its pages are emptied as for any number
/// given back, so a shader that still reaches one notes a fault and the
/// page gets the copy that answers for the memory now.
fn orphaned(holders: usize, used: u64, now: u64) -> bool {
    holders == 1 && used + IDLE_FRAMES <= now
}

/// Whether a window's number is given back for `crate::shadow::let_go_idle`: exactly its `outside` keys in the windows' table and this table hold it, and nothing named it for [`IDLE_FRAMES`] frames.
fn may_give_back(holders: usize, outside: usize, used: u64, now: u64) -> bool {
    holders == outside + 1 && used.saturating_add(IDLE_FRAMES) <= now
}

/// Whether [`Memory::orphans`] runs: `LARP_MEMORY_ORPHANS=1`, off unless
/// set. A shader that reaches such a copy's pages after it is let go reads
/// zeros for a frame where it read the copy's last contents, which no run
/// in the world has been checked for yet (#468).
fn orphans_let_go() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_MEMORY_ORPHANS").is_some_and(|v| v == "1"))
}

/// What [`Memory::orphans`] gave and the slabs evicted, retired when dropped after the table's guard; and its deferred vacates.
#[derive(Default)]
struct LetGo(Vec<Arc<Shadow>>, #[cfg(target_os = "linux")] Vec<Arc<crate::titleslab::ImportedSlab>>);

impl Drop for LetGo {
    fn drop(&mut self) {
        self.0.drain(..).for_each(crate::host::retire);
        #[cfg(target_os = "linux")]
        DEFERRED.take().into_iter().flatten().for_each(|(at, len)| invalidate_slab_pages(at, len));
        #[cfg(target_os = "linux")]
        self.1.drain(..).for_each(crate::titleslab::retire_slab);
    }
}

#[cfg(target_os = "linux")]
thread_local!(static DEFERRED: std::cell::RefCell<Option<Vec<(u64, u64)>>> = const { std::cell::RefCell::new(None) });

/// For the memory line: copies numbered and bytes, of them idle for [`IDLE_FRAMES`] frames and bytes, and [`ORPHANS`].
pub(crate) fn held() -> [u64; 6] {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out = [0u64; 6];
    if let Some(m) = memory().as_ref() {
        let now = crate::frame::current();
        for c in m.copies.iter().flatten() {
            let (_, len) = c.span();
            out[0] += 1;
            out[1] += len;
            if c.used.get() + IDLE_FRAMES <= now {
                out[2] += 1;
                out[3] += len;
            }
        }
    }
    out[4] = ORPHANS[0].load(Relaxed);
    out[5] = ORPHANS[1].load(Relaxed);
    out
}

/// Per frame, what lists reading title memory by address asked of [`ready`]: lists, copies and bytes refreshed, left idle.
static WHOLE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const W_LISTS: usize = 0;
const W_REFRESHED: usize = 1;
const W_IDLE: usize = 3;

// SAFETY: the mappings are of buffers the struct owns; all access is under
// the mutex.
unsafe impl Send for Memory {}

static MEMORY: Mutex<Option<Memory>> = Mutex::new(None);

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    #[cfg(windows)]
    fn new() -> Option<Memory> {
        let host = host()?;
        let make = |dwords: u64, what: &str| {
            let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Bind, dwords * 4)?;
            crate::host::name(&buffer, || format!("title memory by address: {what}"));
            // SAFETY: a fresh mapping of at least that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, data.cast::<u32>(), gpu))
        };
        tracing::debug!("title memory by address: a shader reads or writes through raw addresses");
        let dwords = u64::from(MEMORY_PAGES) * 2;
        // The directory is in the card's memory where the host can map it
        // there: every access of a shader that walks a structure reads it
        // first, and the next node's address waits for the read. In the
        // PC's memory each was a trip over the bus.
        let directory = match host.card_mapped_buffer(crate::hostmem::Pool::Bind, dwords * 4) {
            Some((buffer, data)) => {
                crate::host::name(&buffer, || "title memory by address: directory, in the card's memory".into());
                // SAFETY: a fresh mapping of that many bytes.
                unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                tracing::debug!("title memory by address: the directory is in the card's memory");
                (buffer, data.cast::<u32>(), gpu)
            }
            None => {
                tracing::debug!(
                    "title memory by address: the host maps no buffer in the card's memory; the directory is in the PC's"
                );
                make(dwords, "directory")?
            }
        };
        #[cfg(feature = "diagnostics")]
        DIRECTORY_ON_CARD.store(
            if crate::host::heap_kind(&directory.0).contains("PC memory") { 1 } else { 2 },
            std::sync::atomic::Ordering::Relaxed,
        );
        // The faults: in the PC's memory. Shaders store to them only for a
        // page that has no copy, and the host reads them once a frame (16
        // KiB; from the card's write-combined memory that is a read over the
        // bus).
        let fault_dwords = u64::from(MEMORY_FAULTS);
        let faults = make(fault_dwords, "faults")?;
        Some(Memory {
            directory,
            copy_numbers: vec![0; MEMORY_PAGES as usize],
            faults,
            copies: Vec::new(),
            by_shadow: HashMap::new(),
            free: Vec::new(),
            handed: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            now: crate::frame::current(),
            refused: Default::default(),
        })
    }

    #[cfg(target_os = "linux")]
    fn new() -> Option<Memory> {
        let backend = crate::backend::backend()?;
        let make = |kind: MemoryKind, dwords: u64, uav: bool, what: &str| {
            let bytes = dwords * 4;
            let buffer = backend.create_buffer(kind, MemoryPool::Bind, bytes, uav, false).ok()?;
            let Some(data) = backend.buffer_mapped_ptr(buffer) else {
                backend.destroy_buffer(buffer);
                return None;
            };
            backend.set_buffer_debug_name(buffer, &format!("title memory by address: {what}"));
            // SAFETY: fresh mapped buffer of at least `bytes` bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            let gpu = backend.buffer_gpu_address(buffer);
            Some((buffer, data.cast::<u32>(), gpu))
        };
        tracing::debug!("title memory by address: a shader reads or writes through raw addresses");
        let dwords = u64::from(MEMORY_PAGES) * 2;
        let (directory, on_card) = match make(MemoryKind::CardMapped, dwords, false, "directory") {
            Some(d) => (d, true),
            None => (make(MemoryKind::Shared, dwords, false, "directory")?, false),
        };
        #[cfg(feature = "diagnostics")]
        DIRECTORY_ON_CARD.store(if on_card { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
        let _ = on_card;
        let fault_dwords = u64::from(MEMORY_FAULTS);
        let faults = make(MemoryKind::Shared, fault_dwords, true, "faults")?;
        Some(Memory {
            directory,
            copy_numbers: vec![0; MEMORY_PAGES as usize],
            faults,
            copies: Vec::new(),
            by_shadow: HashMap::new(),
            free: Vec::new(),
            handed: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            now: crate::frame::current(),
            refused: Default::default(),
            evicted: Vec::new(),
        })
    }

    /// A table over `directory` (at least `MEMORY_PAGES * 2` dwords the caller owns), with no host buffers behind it.
    #[cfg(all(test, target_os = "linux"))]
    fn for_test(directory: *mut u32) -> Memory {
        let none = BufferId::from_parts(0x5eed, 0xd1);
        Memory {
            directory: (none, directory, 0),
            copy_numbers: vec![0; MEMORY_PAGES as usize],
            faults: (none, std::ptr::null_mut(), 0),
            copies: Vec::new(),
            by_shadow: HashMap::new(),
            free: Vec::new(),
            handed: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            now: 0,
            refused: Default::default(),
            evicted: Vec::new(),
        }
    }

    /// Gives the page of `address` its copy, if it has none and the memory
    /// is the title's; why not, if it has none after. A page that has one is
    /// noted used this frame.
    fn map(&mut self, address: u64) -> Result<(), &'static str> {
        let page = address / PAGE;
        // The last entry stays empty: addresses past the directory read it.
        if page >= u64::from(MEMORY_PAGES) - 1 {
            return Err("past the directory");
        }
        let n = self.copy_number(page);
        if n != 0 {
            if let Some(Some(c)) = self.copies.get(usize::from(n) - 1) {
                c_used(c, self.now);
            }
            return Ok(());
        }
        let start = page * PAGE;
        // A shader's pointer, or a constant taken for an address, may be anything: only memory the title has.
        if self.refused.contains(&page) {
            return Err("not the title's memory");
        }
        // A piece's address is no memory of the process's (`crate::pieces`).
        if !crate::pieces::holds(start, PAGE) && !crate::texture::committed(start as *const u8, PAGE as usize) {
            self.refused.insert(page);
            return Err("not the title's memory");
        }
        #[cfg(target_os = "linux")]
        if !crate::shadow::page_uses_shadow(start, PAGE)
            && let Some(rp) = crate::titleslab::resolve_page(start, PAGE)
        {
            let key = CopyKey::Slab(rp.slab.section_id, rp.chunk_offset);
            let n = self.numbered(key, || {
                let free = |p: u64| !crate::shadow::page_uses_shadow(p * PAGE, PAGE);
                let pages = crate::titleslab::slab_view_pages(&rp, PAGE, u64::from(MEMORY_PAGES) - 1, free);
                (CopyBacking::Slab(rp.slab.clone()), Some((rp.chunk_offset, rp.chunk_len)), pages)
            })?;
            return Ok(self.place(page, n, rp.page_offset));
        }
        // The copy a root view at that address would get; a buffer ending inside the page is passed over.
        let whole = |s: &Arc<Shadow>| s.offset_in(start).is_some_and(|_| s.left(start) >= PAGE);
        let Some(shadow) = crate::shadow::find(start, 1)
            .filter(whole)
            .or_else(|| crate::shadow::find(start, PAGE).filter(whole))
        else {
            return Err("no copy holds the page");
        };
        #[cfg(windows)]
        let uav_ok = {
            // SAFETY: a live buffer.
            unsafe { shadow.buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        };
        #[cfg(target_os = "linux")]
        let uav_ok = shadow.host_shape().1 & 0x4 != 0;
        if !uav_ok {
            return Err("its copy cannot be written by shaders");
        }
        // A buffer of pieces: the section around the page.
        let section = shadow.pieces_buffer().then(|| {
            let (first, len) = shadow.span();
            let at = (start - first) / SECTION * SECTION;
            (at, SECTION.min(len - at))
        });
        let key = CopyKey::Shadow(Arc::as_ptr(&shadow) as usize, section.map_or(u64::MAX, |s| s.0));
        let n = self.numbered(key, || {
            // Every page the copy holds whole (a structure is over 64 KiB); a nested buffer's page gets it too.
            let (first, len) = shadow.span();
            let (first, len) = section.map_or((first, len), |(at, n)| (first + at, n));
            let pages = (first.next_multiple_of(PAGE)..(first + len).saturating_sub(PAGE - 1))
                .step_by(PAGE as usize)
                .take_while(|at| at / PAGE < u64::from(MEMORY_PAGES) - 1)
                .map(|at| (at / PAGE, (at - first) as u32))
                .collect();
            (CopyBacking::Shadow(shadow.clone()), section, pages)
        })?;
        let offset = shadow.offset_in(start).unwrap_or(0) - section.map_or(0, |s| s.0);
        Ok(self.place(page, n, offset as u32))
    }

    /// The index of the copy under `key`, numbered now if it was not; `make` gives its backing, section and whole pages (page, offset).
    fn numbered(&mut self, key: CopyKey, make: impl FnOnce() -> (CopyBacking, Option<(u64, u64)>, Vec<(u64, u32)>)) -> Result<usize, &'static str> {
        if let Some(&n) = self.by_shadow.get(&key) {
            return Ok(usize::from(n));
        }
        let Some(n) = self.number() else {
            NO_NUMBER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    COPIES,
                    "title memory by address: no number left for another copy (none given back: every \
                     numbered copy was named in the last frames); its pages read zeros"
                )
            });
            return Err("no number left for another copy");
        };
        self.handed += 1;
        self.by_shadow.insert(key, CopyNumber::try_from(n).expect("copy index is bounded by COPIES"));
        let number = CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES");
        let (backing, section, whole) = make();
        let mut pages = Vec::new();
        for (page, offset) in whole {
            if self.copy_number(page) == 0 {
                self.fill(page, number, offset);
                pages.push(page as u32);
            }
        }
        let used = std::cell::Cell::new(self.now);
        self.copies[n] = Some(Numbered { backing, id: self.handed, used, pages, section });
        Ok(n)
    }

    /// Gives `page` the copy at index `n` at `offset`, if it has none, and notes the copy used.
    fn place(&mut self, page: u64, n: usize, offset: u32) {
        if self.copy_number(page) == 0 {
            self.fill(page, CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES"), offset);
            if let Some(Some(c)) = self.copies.get_mut(n) {
                c.pages.push(page as u32);
            }
        }
        if let Some(Some(c)) = self.copies.get(n) {
            c_used(c, self.now);
        }
    }

    /// Copy number for a directory page (0: no copy).
    fn copy_number(&self, page: u64) -> CopyNumber {
        self.copy_numbers[page as usize]
    }

    /// Fills directory entry `page`: the offset first, then the number, so
    /// that a shader that sees the number sees the offset too (the fence
    /// keeps the order for a directory in the card's memory, whose mapping
    /// combines writes).
    fn fill(&mut self, page: u64, n: CopyNumber, offset: u32) {
        let page = page as usize;
        let at = page * 2;
        self.copy_numbers[page] = n;
        // SAFETY: inside the directory's mapping.
        unsafe {
            let entry = self.directory.1.add(at);
            entry.add(1).write_volatile(offset);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            entry.write_volatile(u32::from(n));
        }
    }

    /// Empties directory entry `page`: the number first, so that a shader
    /// that sees no number reads no offset.
    fn empty(&mut self, page: u64) {
        let page = page as usize;
        let at = page * 2;
        self.copy_numbers[page] = 0;
        // SAFETY: inside the directory's mapping.
        unsafe {
            let entry = self.directory.1.add(at);
            entry.write_volatile(0);
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            entry.add(1).write_volatile(0);
        }
    }

    /// A free number (index into `copies`, whose entry is then None): a
    /// new one while there are, else one given back, else the one whose
    /// copy was named longest ago, if that was [`IDLE_FRAMES`] or more ago.
    fn number(&mut self) -> Option<usize> {
        if let Some(n) = self.free.pop() {
            return Some(usize::from(n));
        }
        if self.copies.len() < COPIES as usize {
            self.copies.push(None);
            return Some(self.copies.len() - 1);
        }
        let n = self
            .copies
            .iter()
            .enumerate()
            .filter_map(|(n, c)| c.as_ref().map(|c| (n, c)))
            .filter(|(_, c)| c.used.get() + IDLE_FRAMES <= self.now)
            .min_by_key(|(_, c)| c.used.get())
            .map(|(n, _)| n)?;
        self.give_back(n);
        self.free.pop().map(usize::from)
    }

    /// Takes number `n` (an index) from its copy: the directory pages that
    /// show it are emptied (a shader that reaches one notes a fault), the
    /// view heaps' slots show the next copy given the number when they are
    /// next brought up to date, and the copy is let go by its other holders
    /// in their time.
    fn give_back(&mut self, n: usize) {
        match self.take_back(n) {
            #[cfg(target_os = "linux")]
            Some(Numbered { backing: CopyBacking::Slab(slab), .. }) => self.evicted.push(slab),
            c => drop(c),
        }
    }

    /// [`Memory::give_back`], with the copy that had the number.
    fn take_back(&mut self, n: usize) -> Option<Numbered> {
        let c = self.copies.get_mut(n).and_then(Option::take)?;
        let number = CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES");
        for &page in &c.pages {
            if self.copy_number(u64::from(page)) == number {
                self.empty(u64::from(page));
            }
        }
        self.by_shadow.remove(&c.key());
        self.free
            .push(CopyNumber::try_from(n).expect("copy index is bounded by COPIES"));
        GIVEN_BACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(c)
    }

    /// Takes the numbers from the copies only this table still holds
    /// ([`orphaned`]) and gives the copies to the caller, who lets them go
    /// with the table's lock let go. A number was given back only for
    /// another copy once all [`COPIES`] were out: until then the copy of a
    /// buffer the title released long ago stayed here, with its host
    /// buffers, and no other holder was left to free it.
    fn orphans(&mut self) -> Vec<Arc<Shadow>> {
        let now = self.now;
        let numbers: Vec<usize> = self
            .copies
            .iter()
            .enumerate()
            .filter_map(|(n, c)| c.as_ref().map(|c| (n, c)))
            .filter(|(_, c)| c.backing.shadow().is_some_and(|s| orphaned(Arc::strong_count(s), c.used.get(), now)))
            .map(|(n, _)| n)
            .collect();
        let taken = numbers.into_iter().filter_map(|n| self.take_back(n));
        let gone: Vec<Arc<Shadow>> = taken.filter_map(|c| c.backing.shadow().cloned()).collect();
        if !gone.is_empty() {
            // No number was handed out, but the heaps' slots of these show the null view from their next look on.
            self.handed += 1;
            ORPHANS[0].fetch_add(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
            ORPHANS[1].fetch_add(gone.iter().map(|s| s.span().1).sum::<u64>(), std::sync::atomic::Ordering::Relaxed);
        }
        gone
    }

    /// Takes the numbers from the windows of `candidates` (copy address, its keys in the windows' table) that [`may_give_back`] allows: each with the heap runs that showed it, and the copies.
    fn give_back_windows(&mut self, candidates: &[(usize, usize)], now: u64) -> (Vec<(usize, u32)>, Vec<Numbered>) {
        let (mut out, mut taken) = (Vec::new(), Vec::new());
        for &(copy, keys) in candidates {
            let Some(&n) = self.by_shadow.get(&CopyKey::Shadow(copy, u64::MAX)) else { continue };
            let n = usize::from(n);
            let Some(c) = self.copies.get(n).and_then(Option::as_ref) else { continue };
            let Some(s) = c.backing.shadow().filter(|s| Arc::as_ptr(s) as usize == copy) else { continue };
            if !may_give_back(Arc::strong_count(s), keys, c.used.get(), now) {
                continue;
            }
            let runs = self.heaps.values().filter(|r| r.shown.get(n) == Some(&c.id)).count() as u32;
            if let Some(c) = self.take_back(n) {
                taken.push(c);
                out.push((copy, runs));
            }
        }
        // No number was handed out, but every heap run's slot of these shows the null view from its next look on.
        self.handed += u64::from(!out.is_empty());
        (out, taken)
    }

    /// The pages shaders found empty since the last frame: each gets its
    /// copy now.
    fn take_faults(&mut self) {
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing, a
            // number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(page);
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if !pages.is_empty() {
            // Each is an access that read 0 or was dropped.
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 50 {
                tracing::warn!(
                    pages = pages.len(),
                    first = format_args!("{:#x}", u64::from(pages[0]) * PAGE),
                    "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); the copies are made now"
                );
            }
        }
        for page in pages {
            let _ = self.map(u64::from(page) * PAGE);
        }
    }

    /// What a dispatch names: the copy around `address` and the 4 MiB
    /// after it.
    fn name(&mut self, address: u64) {
        let _ = self.map(address);
        let _ = self.map((address & !(CELL - 1)) + CELL);
    }
}

/// Notes copy `c` named in frame `now`.
fn c_used(c: &Numbered, now: u64) {
    c.used.set(c.used.get().max(now));
}

fn memory() -> std::sync::MutexGuard<'static, Option<Memory>> {
    MEMORY.lock().unwrap_or_else(|e| e.into_inner())
}
/// Drops the per-heap run record when a title descriptor heap's `HostHeap`
/// is destroyed (`crate::descriptor::Heap::drop`). Rare enough that the
/// lock is fine even when `MEMORY` was never made.
pub(crate) fn forget_heap(host: &HostHeap) {
    let gone = memory()
        .as_mut()
        .and_then(|m| m.heaps.remove(&(std::ptr::from_ref(host) as usize)));
    drop(gone);
}

/// For `crate::shadow::let_go_idle`, never called with the windows' table locked: takes the numbers from the idle windows of `candidates` (copy address, its keys) and runs `on_given` on those given back, each with the heap runs whose slot showed it; None if none was.
pub(crate) fn give_back_shadows_with<R>(
    candidates: &[(usize, usize)],
    on_given: impl FnOnce(&[(usize, u32)]) -> R,
) -> Option<R> {
    let mut guard = memory();
    let m = guard.as_mut()?;
    let now = crate::frame::current().max(m.now);
    let (out, taken) = m.give_back_windows(candidates, now);
    if out.is_empty() {
        drop(guard);
        return None;
    }
    // MEMORY -> LOOSE as in `ready`: no run's slot is nulled and no heap forgotten while `on_given` reads the references, and `taken` holds each `Arc` till it returns.
    let res = on_given(&out);
    drop(guard);
    // Never the last holder, so no buffer is retired here past the reaper: `res` or the windows' table still holds each.
    drop(taken);
    Some(res)
}

/// Where the directory is (diagnostics): 0 not made yet, 1 the PC's
/// memory, 2 the card's.
#[cfg(feature = "diagnostics")]
static DIRECTORY_ON_CARD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the directory of title memory by address is in the PC's memory
/// (diagnostics; `None` before it is made).
#[cfg(feature = "diagnostics")]
pub(crate) fn directory_in_pc() -> Option<bool> {
    match DIRECTORY_ON_CARD.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(true),
        2 => Some(false),
        _ => None,
    }
}

/// What a program that reads title memory by address may reach, for the
/// timing run's report on the slowest programs (diagnostics): the heaps of
/// the directory and the fault notes, and the numbered copies by
/// placement (how many, MB), with those named this frame apart.
#[cfg(feature = "diagnostics")]
pub(crate) fn where_text() -> String {
    let guard = memory();
    let Some(m) = guard.as_ref() else {
        return "directory not made yet".into();
    };
    let mut by: Vec<(&'static str, u64, u64, u64, u64)> = Vec::new();
    for c in m.copies.iter().flatten() {
        let (_, len) = c.span();
        let now = c.used.get() == m.now;
        let place = c.backing.shadow().map_or("titleslab", |s| s.placement());
        match by.iter_mut().find(|b| b.0 == place) {
            Some(b) => {
                b.1 += 1;
                b.2 += len;
                b.3 += u64::from(now);
                b.4 += if now { len } else { 0 };
            }
            None => by.push((place, 1, len, u64::from(now), if now { len } else { 0 })),
        }
    }
    let copies: Vec<String> = by
        .iter()
        .map(|(p, n, len, n_now, len_now)| {
            format!("{p} {n} ({:.1} MB; named this frame {n_now}, {:.1} MB)", *len as f64 / 1e6, *len_now as f64 / 1e6)
        })
        .collect();
    #[cfg(windows)]
    let (dir_kind, fault_kind) = (crate::host::heap_kind(&m.directory.0), crate::host::heap_kind(&m.faults.0));
    #[cfg(target_os = "linux")]
    let (dir_kind, fault_kind) = ("HostBackend".to_owned(), "HostBackend".to_owned());
    format!(
        "directory {dir_kind}, fault notes {fault_kind}, numbered copies by placement: {}",
        copies.join(", ")
    )
}

/// Copies numbered now, of them named in the last [`IDLE_FRAMES`] frames,
/// how many can be, and since the last call: numbers given back, pages
/// left without a copy for want of a number (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn numbered() -> (usize, usize, u32, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (now, recent) = memory().as_ref().map_or((0, 0), |m| {
        let now = crate::frame::current();
        let live = m.copies.iter().flatten();
        (live.clone().count(), live.filter(|c| c.used.get() + IDLE_FRAMES > now).count())
    });
    (now, recent, COPIES, GIVEN_BACK.swap(0, Relaxed), NO_NUMBER.swap(0, Relaxed))
}

/// The report's line of title memory by address (diagnostics): the numbered copies and what
/// the lists of shaders that read it asked of the refreshes ([`WHOLE`]) since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if memory().is_none() {
        return;
    }
    let (copies, recent, cap, given_back, no_number) = numbered();
    let w: [u64; 5] = std::array::from_fn(|i| WHOLE[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / frames / (1 << 20) as f64;
    tracing::debug!(
        "  title memory by address: numbered copies {copies} of {cap}, {recent} of them named in the last \
         {IDLE_FRAMES} frames; per frame {:.1} numbers given back, {:.1} pages left without a copy for want of a \
         number, {:.1} lists looked over the numbered copies and brought {:.0} copies up to date ({:.1} MB), left \
         out {:.0} named by none in the last {IDLE_FRAMES} frames ({:.1} MB)",
        per(given_back),
        per(no_number),
        per(w[W_LISTS]),
        per(w[W_REFRESHED]),
        mb(w[W_REFRESHED + 1]),
        per(w[W_IDLE]),
        mb(w[W_IDLE + 1]),
    );
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name gets its copies (`addresses`: its root views;
/// `constants`: its root constants, see the module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted (and, with `writes`, copied back after). None if the host
/// cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    constants: &[u32],
    writes: bool,
) -> Option<Ready> {
    // Declared before the table's guard: dropped after it.
    let mut let_go = LetGo::default();
    #[cfg(target_os = "linux")]
    DEFERRED.set(Some(Vec::new()));
    let mut guard = memory();
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    let frame = crate::frame::current();
    m.now = frame;
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.take_faults();
        #[cfg(target_os = "linux")]
        crate::titleslab::flush_retired();
        if orphans_let_go() {
            let_go.0.extend(m.orphans());
        }
    }
    for &address in addresses {
        m.name(address);
    }
    // A title address in two constants (low dword, then bits 32 to 39), or
    // in one in 256-byte units. A constant that only looks like one names
    // memory nothing reads; one that is not the title's memory is refused.
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0xFF).contains(&high)
            && c >= 0x1_0000
        {
            m.name(u64::from(c) | u64::from(high) << 32);
        }
        if c >= 0x0100_0000 {
            m.name(u64::from(c) << 8);
        }
    }
    #[cfg(target_os = "linux")]
    let_go.1.append(&mut m.evicted);
    let key = std::ptr::from_ref(heap) as usize;
    if !m.heaps.contains_key(&key) {
        // Held for the heap's life: not given back with a list's slots.
        let base = heap.dynamic(COPIES + 1)?;
        heap.null_raw_uav_at(base);
        m.heaps.insert(key, HeapRun { base, shown: Vec::new(), handed: 0 });
    }
    let (handed, copies) = (m.handed, &m.copies);
    let run = m.heaps.get_mut(&key)?;
    if run.handed != handed {
        // Slots of numbers handed out (or given back) since: the copy that
        // has the number now, or the null view.
        run.shown.resize(copies.len(), 0);
        for (n, c) in copies.iter().enumerate() {
            let id = c.as_ref().map_or(0, |c| c.id);
            if run.shown[n] == id {
                continue;
            }
            match c {
                Some(c) => {
                    let (_, len) = c.span();
                    let at = c.section.map_or(0, |s| s.0);
                    heap.raw_uav_at(run.base + 1 + n as u32, c.backing.buffer(), at, len);
                }
                None => heap.null_raw_uav_at(run.base + 1 + n as u32),
            }
            run.shown[n] = id;
        }
        run.handed = handed;
    }
    let base = run.base;
    const READ: usize = usize::MAX - 0x6d;
    let first_read = list.first_use(READ);
    // Each copy once per list (keyed by hand-out, looked over when numbers were handed out since), not idle ones: a shader reaching an idle copy's page by a read pointer reads it as it stands.
    let key = |kind: usize, value: u64| 3 << 62 | kind << 59 | (value as usize & ((1 << 59) - 1));
    let looks = [(0, 2, true), (1, 3, writes)];
    let now = m.now;
    for (epoch, each, wanted) in looks {
        if !wanted || !list.first_use(key(epoch, m.handed)) {
            continue;
        }
        let count = |w: usize, bytes: u64| {
            WHOLE[w].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WHOLE[w + 1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        };
        if each == 2 {
            WHOLE[W_LISTS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for c in m.copies.iter().flatten() {
            if !list.first_use(key(each, c.id)) {
                continue;
            }
            let shadow = match &c.backing {
                CopyBacking::Shadow(s) => s,
                #[cfg(target_os = "linux")]
                CopyBacking::Slab(slab) => {
                    if each == 2 { list.hold(Box::new(Arc::clone(slab))) }
                    continue;
                }
            };
            let (start, len) = c.span();
            if c.used.get() + IDLE_FRAMES <= now {
                if each == 2 {
                    count(W_IDLE, len);
                }
                continue;
            }
            if each == 2 {
                count(W_REFRESHED, len);
                shadow.refresh(list, start, len, Ask::sizeless(Who::RtWhole));
            } else if shadow.uploaded() {
                // A buffer object the title made for the CPU to write and the
                // GPU to read: that a program storing by address could reach
                // its copy through the directory is not a write of it
                // (counted).
                crate::bufobj::directory_declared();
            } else {
                shadow.gpu_writes(list, start, len);
            }
        }
    }
    #[cfg(windows)]
    if first_read {
        list.keep(&m.directory.0);
        list.keep(&m.faults.0);
    }
    #[cfg(target_os = "linux")]
    let _ = first_read;
    Some(Ready { directory: m.directory.2, faults: m.faults.2, base })
}

#[cfg(target_os = "linux")]
pub(crate) fn host_address(
    list: &crate::host::HostList,
    address: u64,
    len: u64,
    ask: Ask,
) -> Option<u64> {
    let s = crate::shadow::find(address, len)?;
    s.refresh(list, address, len, ask);
    Some(s.gpu(address))
}

#[cfg(target_os = "linux")]
pub(crate) fn host_buffer(
    list: &crate::host::HostList,
    address: u64,
    len: u64,
    ask: Ask,
) -> Option<(larp_gpu_abi::BufferId, u64)> {
    let s = crate::shadow::find(address, len)?;
    s.refresh(list, address, len, ask);
    Some((s.buffer, s.offset(address)))
}

/// Empties the directory pages of `[at, at + len)` a slab shows; inside [`ready`], once its lock is let go.
#[cfg(target_os = "linux")]
pub(crate) fn invalidate_slab_pages(at: u64, len: u64) {
    if len == 0 || DEFERRED.with_borrow_mut(|d| d.as_mut().map(|v| v.push((at, len))).is_some()) {
        return;
    }
    let mut guard = memory();
    let Some(m) = guard.as_mut() else { return };
    let last = at.saturating_add(len).div_ceil(PAGE).min(u64::from(MEMORY_PAGES) - 1);
    let slab = |n: CopyNumber| matches!(m.copies.get(usize::from(n).wrapping_sub(1)), Some(Some(Numbered { backing: CopyBacking::Slab(_), .. })));
    let hit: Vec<u64> = (at / PAGE..last).filter(|&p| slab(m.copy_number(p))).collect();
    hit.iter().for_each(|&p| m.empty(p));
    for (i, c) in m.copies.iter_mut().enumerate().filter(|_| !hit.is_empty()) {
        if let Some(Numbered { backing: CopyBacking::Slab(_), pages, .. }) = c {
            pages.retain(|&p| usize::from(m.copy_numbers[p as usize]) == i + 1);
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn invalidate_slab_section(section_id: u64) {
    let mut taken = Vec::new();
    if let Some(m) = memory().as_mut() {
        let hit = |c: &Option<Numbered>| matches!(c, Some(Numbered { backing: CopyBacking::Slab(s), .. }) if s.section_id == section_id);
        let found: Vec<usize> = (0..m.copies.len()).filter(|&n| hit(&m.copies[n])).collect();
        taken.extend(found.into_iter().filter_map(|n| m.take_back(n)));
        m.handed += u64::from(!taken.is_empty());
    }
    for c in taken {
        if let CopyBacking::Slab(slab) = c.backing { crate::titleslab::retire_slab(slab) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A numbered copy another holder still has keeps its number however long ago it was named.
    #[test]
    fn a_numbered_copy_another_holder_has_keeps_its_number() {
        for holders in [2, 3, 64] {
            assert!(!orphaned(holders, 0, 0), "{holders} holders, named this frame");
            assert!(!orphaned(holders, 0, IDLE_FRAMES), "{holders} holders, idle");
            assert!(!orphaned(holders, 0, u64::from(u32::MAX)), "{holders} holders, idle for a run");
        }
    }

    /// One only the table holds goes once nothing named it for [`IDLE_FRAMES`] frames, not a frame earlier.
    #[test]
    fn a_numbered_copy_only_the_table_holds_goes_once_idle() {
        let used = 100;
        for now in used..used + IDLE_FRAMES {
            assert!(!orphaned(1, used, now), "named in frame {used}, asked in frame {now}");
        }
        assert!(orphaned(1, used, used + IDLE_FRAMES));
        assert!(orphaned(1, used, used + 10 * IDLE_FRAMES));
        // Named in a frame after the one asked about (another thread moved
        // the frame on): not idle.
        assert!(!orphaned(1, used, used - 1));
    }

    /// A window's number goes back only with exactly its keys and this table holding it, once idle.
    #[test]
    fn may_give_back_needs_no_other_holder_and_idle_frames() {
        assert!(may_give_back(2, 1, 0, 8));
        assert!(!may_give_back(1, 1, 0, 8), "a key already let go of it");
        assert!(!may_give_back(3, 1, 0, 8));
        assert!(!may_give_back(2, 1, 1, 8));
        assert!(!may_give_back(2, 1, u64::MAX - 1, u64::MAX - 1));
    }

    #[cfg(target_os = "linux")]
    mod windows {
        use super::*;

        const WINDOW: u64 = 4 << 20;

        fn number(m: &mut Memory, s: &Arc<Shadow>, used: u64, pages: Vec<(u64, u32)>) -> usize {
            let now = std::mem::replace(&mut m.now, used);
            let key = CopyKey::Shadow(Arc::as_ptr(s) as usize, u64::MAX);
            let n = m.numbered(key, || (CopyBacking::Shadow(s.clone()), None, pages)).expect("a free number");
            m.now = now;
            n
        }

        fn entry(m: &Memory, page: u64) -> [u32; 2] {
            // SAFETY: the test's directory holds every page's two dwords.
            unsafe { [m.directory.1.add(page as usize * 2).read(), m.directory.1.add(page as usize * 2 + 1).read()] }
        }

        fn idle_window(m: &mut Memory, start: u64, used: u64) -> (Arc<Shadow>, usize) {
            let s = crate::shadow::window_for_test(start, WINDOW);
            let first = start / PAGE;
            let n = number(m, &s, used, (0..3).map(|i| (first + i, (i * PAGE) as u32)).collect());
            (s, n)
        }

        #[test]
        fn numbered_idle_window_is_given_back() {
            let mut directory = vec![0u32; MEMORY_PAGES as usize * 2];
            let mut m = Memory::for_test(directory.as_mut_ptr());
            let start = 0x5000_0000;
            let (s, n) = idle_window(&mut m, start, 0);
            let copy = Arc::as_ptr(&s) as usize;
            let id = m.copies[n].as_ref().expect("numbered").id;
            let mut shown = vec![0; n + 1];
            shown[n] = id;
            m.heaps.insert(1, HeapRun { base: 0, shown, handed: m.handed });
            m.heaps.insert(2, HeapRun { base: 0, shown: Vec::new(), handed: 0 });
            for page in start / PAGE..start / PAGE + 3 {
                assert_eq!(entry(&m, page)[0], n as u32 + 1);
            }
            let handed = m.handed;
            let (out, taken) = m.give_back_windows(&[(copy, 1)], IDLE_FRAMES);
            assert_eq!(out, [(copy, 1)]);
            for page in start / PAGE..start / PAGE + 3 {
                assert_eq!(entry(&m, page), [0, 0]);
            }
            assert!(m.by_shadow.is_empty());
            assert!(m.free.contains(&(n as CopyNumber)));
            assert_eq!(m.handed, handed + 1);
            assert_eq!(Arc::strong_count(&s), 2);
            drop(taken);
            assert_eq!(Arc::strong_count(&s), 1);
            drop(directory);
        }

        #[test]
        fn a_held_named_or_other_window_keeps_its_number() {
            let mut directory = vec![0u32; MEMORY_PAGES as usize * 2];
            let mut m = Memory::for_test(directory.as_mut_ptr());
            let (held, _) = idle_window(&mut m, 0x5000_0000, 0);
            let (named, _) = idle_window(&mut m, 0x6000_0000, 5);
            let (unasked, _) = idle_window(&mut m, 0x7000_0000, 0);
            let extra = held.clone();
            let ptr = |s: &Arc<Shadow>| Arc::as_ptr(s) as usize;
            let other = crate::shadow::window_for_test(0x7000_0000, WINDOW);
            let handed = m.handed;
            let (out, taken) = m.give_back_windows(&[(ptr(&held), 1), (ptr(&named), 1), (ptr(&other), 1)], IDLE_FRAMES);
            assert!(out.is_empty() && taken.is_empty());
            assert_eq!(m.handed, handed);
            assert_eq!(m.by_shadow.len(), 3);
            assert_eq!(entry(&m, 0x5000_0000 / PAGE)[0], 1);
            drop((extra, unasked));
            drop(directory);
        }

        /// Held by the tests that put their table in [`MEMORY`].
        static GLOBAL: Mutex<()> = Mutex::new(());

        /// `on_given` runs with MEMORY held and the taken copy alive; the copy goes only after, leaving what `on_given` kept as the last holder.
        #[test]
        fn given_windows_are_finished_under_memory_with_the_taken_copy_alive() {
            let _serial = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
            let directory: &'static mut [u32] = Box::leak(vec![0u32; MEMORY_PAGES as usize * 2].into_boxed_slice());
            let mut table = Memory::for_test(directory.as_mut_ptr());
            table.now = IDLE_FRAMES;
            let before = memory().replace(table);
            let s = crate::shadow::window_for_test(0x7e58_0000_0000, WINDOW);
            let copy = Arc::as_ptr(&s) as usize;
            number(memory().as_mut().expect("the test's table"), &s, 0, Vec::new());
            let kept = give_back_shadows_with(&[(copy, 1)], |given| {
                assert!(MEMORY.try_lock().is_err(), "MEMORY is held while the given windows are finished");
                assert_eq!(given, [(copy, 0)]);
                assert_eq!(Arc::strong_count(&s), 2, "the key and the taken copy");
                s.clone()
            })
            .expect("the idle window was given back");
            assert!(MEMORY.try_lock().is_ok(), "MEMORY is let go once done");
            assert_eq!(Arc::strong_count(&s), 2, "the taken copy is dropped: the key and what was kept");
            drop(s);
            assert_eq!(Arc::strong_count(&kept), 1);
            assert!(give_back_shadows_with(&[(copy, 1)], |_| unreachable!("nothing numbered is left")).is_none());
            let table = std::mem::replace(&mut *memory(), before).expect("the test's table");
            assert!(table.by_shadow.is_empty());
        }

        /// The sweep takes MEMORY only with LOOSE let go: beside a thread that takes MEMORY then LOOSE it never deadlocks.
        #[test]
        fn a_sweep_beside_memory_then_loose_never_deadlocks() {
            use std::sync::mpsc::RecvTimeoutError;
            const ROUNDS: usize = 5_000;
            let _serial = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
            let directory: &'static mut [u32] = Box::leak(vec![0u32; MEMORY_PAGES as usize * 2].into_boxed_slice());
            let mut table = Memory::for_test(directory.as_mut_ptr());
            table.now = IDLE_FRAMES;
            let before = memory().replace(table);
            let (done, finished) = std::sync::mpsc::channel();
            let done_b = done.clone();
            let a = std::thread::spawn(move || {
                for _ in 0..ROUNDS {
                    let guard = memory();
                    crate::shadow::with_loose_for_test(|| std::hint::black_box(guard.is_some()));
                    drop(guard);
                }
                let _ = done.send(());
            });
            let b = std::thread::spawn(move || {
                let mut went = 0;
                for _ in 0..ROUNDS {
                    let s = crate::shadow::loose_window_for_test(0x7e57_0000_0000, WINDOW);
                    let copy = Arc::as_ptr(&s) as usize;
                    number(memory().as_mut().expect("the test's table"), &s, 0, Vec::new());
                    drop(s);
                    went += crate::shadow::let_go_idle_for_test(|w| std::ptr::from_ref(w) as usize == copy);
                }
                let _ = done_b.send(());
                went
            });
            for _ in 0..2 {
                match finished.recv_timeout(std::time::Duration::from_secs(10)) {
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => {}
                    Err(RecvTimeoutError::Timeout) => panic!("the sweep and MEMORY -> LOOSE deadlocked"),
                }
            }
            let went = b.join().expect("the sweeping thread");
            a.join().expect("the MEMORY -> LOOSE thread");
            let table = std::mem::replace(&mut *memory(), before).expect("the test's table");
            assert_eq!(went, ROUNDS, "every round's numbered window was given back and let go");
            assert!(table.by_shadow.is_empty());
        }
    }
}
