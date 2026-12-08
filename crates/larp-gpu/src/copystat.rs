//! Diagnostics: where the submission copies of title memory go (which
//! ranges, how often, of what memory) and what limits their rate, logged
//! with the frame-rate line.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Counters since the last line.
pub(crate) enum C {
    Submissions,
    Copies,
    CopyBytes,
    Refreshes,
    RefreshBytes,
    Skipped,
    SkippedBytes,
    Runs,
    RunUs,
    Queries,
    QueryUs,
    MoveUs,
    Unmapped,
    /// Write-watch askings and their time.
    Watches,
    WatchUs,
    /// Bytes of watched ranges checked, and of those found unchanged.
    Checked,
    Unchanged,
    /// Copies that met an unmapped page.
    Fallbacks,
    /// Writes taken by the guard on view memory.
    GuardFaults,
    /// Frames presented since the last line (what the line divides by).
    Frames,
    /// Calls of list methods that record into a host list, and the
    /// nanoseconds they took, summed over the title's recording threads.
    RecordCalls,
    RecordNs,
    /// Waiting for host pipelines being made (`pipeline::make`).
    PipelineWaitUs,
    /// Dynamic descriptor slots: runs asked for, refused (no free run),
    /// and the nanoseconds of the searches.
    DynamicAsked,
    DynamicRefused,
    DynamicNs,
    /// Marker texts for device-removed data (`HostList::note`).
    NoteNs,
    /// Ranges given to shaders (steps), their snapshots, and the bytes
    /// compared after the submission.
    GpuWrites,
    SnapshotUs,
    BackCompared,
    /// Reading around unmapped pages after a failed bulk read.
    SparseUs,
    /// Guarding view memory (part of the write-watch askings' time).
    GuardUs,
    /// Bytes copied whole because their memory is neither write-watched
    /// nor a view (`Shadow::update_free`).
    WholeBytes,
    /// Submissions with ranges shaders write (they need the GPU's results
    /// before they return).
    BackSubmissions,
    /// The title's frame waits (`frame::wait`) and the time slept in them,
    /// over all its threads.
    PaceWaits,
    PaceUs,
    /// After a present: until the title's first list call and until its
    /// first submission; and from its last submission to its next present.
    UntilRecordUs,
    UntilSubmitUs,
    TailUs,
    /// Resetting host lists (`HostList::reset`).
    ResetNs,
    /// What shaders wrote: finding the 64 KiB pieces that differ, how many
    /// do, and putting them into title memory.
    BackScanUs,
    BackDiffer,
    BackSyncUs,
    /// Held submissions a present ran although their waits were not met.
    Forced,
    /// Ranges named through unordered access views by shaders that cannot
    /// store to buffers, not given to shaders as written, and their bytes.
    GpuWritesLeftOut,
    GpuWritesLeftOutBytes,
    /// Waits for memory values looked at (`list::ValueWait::met`) and the
    /// nanoseconds the looks took, on every thread.
    WaitChecks,
    WaitCheckNs,
    /// Host lists made (`Host::new_list`: for the lists a queue holds and
    /// for the parts of lists cut at waits) and the nanoseconds that took.
    HostLists,
    HostListNs,
    /// Host lists that ran and were dropped, not kept for another recording
    /// (`crate::list::recycle`): ones their submission did not run, and
    /// ones over the pool's count or bytes.
    HostListsNotRun,
    HostListsOver,
    /// Parts of held submissions that ran while the part behind them could
    /// have run with them (its waits were met already).
    PartsTogether,
    /// Microseconds of the copies counted in `WholeBytes`.
    WholeUs,
    /// Submissions by how long the card was waited for (under 2 ms, 2-8,
    /// 8-32, longer), and the microseconds waited in each class.
    CardUnder2,
    Card2To8,
    Card8To32,
    CardOver32,
    CardUnder2Us,
    Card2To8Us,
    Card8To32Us,
    CardOver32Us,
    /// Submissions that hand nothing back to the title (no range shaders
    /// write, no value written when done), and the microseconds the card
    /// was waited for them.
    NothingBack,
    NothingBackUs,
    /// Waits for every earlier shader write recorded into host lists: for
    /// the title's barrier groups, for its barriers on buffers, and the
    /// indirect commands bounded (each a dispatch of ours between two such
    /// waits).
    WaitsForGroups,
    WaitsForBuffers,
    IndirectBounded,
    /// Timing run: lists run and waited for on their own.
    TimedGroups,
    /// Timing run: what the waits for them took past their timestamped
    /// commands (µs): submission and wake-up, the list's start before its
    /// first command, commands past the timestamps; the first list of a
    /// submission ([`C::TimedOutsideFirstUs`]) also holds the card copies'
    /// list sent ahead of it.
    TimedOutsideUs,
    TimedOutsideFirstUs,
    /// Timing run: commands past a list's timestamps (not timed).
    UntimedCommands,
}
const COUNTERS: usize = 80;
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn add(c: C, n: u64) {
    COUNT[c as usize].fetch_add(n, Relaxed);
}

/// Counter `c` since the last [`log`] took it (for the profiler's plots).
pub(crate) fn count(c: C) -> u64 {
    COUNT[c as usize].load(Relaxed)
}

/// Per source range (start, length): copies, bytes, microseconds, memory type.
type Ranges = HashMap<(usize, usize), (u64, u64, u64, u32)>;
static RANGES: Mutex<Option<Ranges>> = Mutex::new(None);

/// Per range copied whole because its memory is not watched (start,
/// length): copies and microseconds.
static WHOLE: Mutex<Option<HashMap<(usize, usize), (u64, u64)>>> = Mutex::new(None);

/// `len` bytes at `src`, memory that is not watched, were copied whole in
/// `us`.
pub(crate) fn whole(src: usize, len: usize, us: u64) {
    add(C::WholeUs, us);
    let mut map = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry((src, len)).or_insert((0, 0));
    e.0 += 1;
    e.1 += us;
}

/// The longest wait for the card since the last line: microseconds, and
/// what ran (lists and pipelines).
static LONGEST: Mutex<(u64, String)> = Mutex::new((0, String::new()));

/// The waits for the card since the last line by what ran (lists and
/// pipelines): how many, and their microseconds.
static WAITS_BY_WORK: Mutex<Option<HashMap<String, (u64, u64)>>> = Mutex::new(None);

/// With `LARP_GPU_TIMING`: the commands' time on the card since the last
/// line by what they ran (a pipeline, or the kind of command): how many,
/// their microseconds, and the longest one's.
static COMMANDS_BY_WORK: Mutex<Option<HashMap<String, (u64, u64, u64)>>> = Mutex::new(None);

/// What the timing run's commands read, as `State::placements` names it.
/// The last four are the host's own buffers of programs that read title
/// memory by address or pick buffers from the view heap: the directory of
/// title memory by address in the PC's or the card's memory, the fault
/// notes (PC memory), the element strides by heap slot in the PC's
/// memory.
const MEM_WORDS: [&str; 9] = ["pcw", "pcb", "mapped", "card", "up", "dir-pc", "dir-card", "faults-pc", "strides-pc"];

/// The words of [`MEM_WORDS`] that a program reads in the PC's memory on
/// its common path (every access, not only a miss): host copies there,
/// and our directory or stride table there.
const PC_WORDS: [&str; 4] = ["pcw", "pcb", "dir-pc", "strides-pc"];

/// The timing run's commands by where what they read lives: reading some
/// host copy in the PC's memory, the others; then by [`PC_WORDS`], binding
/// anything in the PC's memory read on the common path, and the others;
/// then those reading each of [`MEM_WORDS`] (a command may count in
/// several): how many, microseconds.
static MEM_TIMED: Mutex<[(u64, u64); 4 + MEM_WORDS.len()]> = Mutex::new([(0, 0); 4 + MEM_WORDS.len()]);

/// How many of the timing run's slowest programs (by card time a frame,
/// as the report ranks them) get their bindings said in the report.
const WHERE_COUNT: usize = 24;

/// The keys ([`command_key`]) of the slowest programs of the last report,
/// whose commands note what they bind ([`where_note`]) until the next one.
static WHERE_WANTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// What the commands of [`WHERE_WANTED`] bind, by key: the last command's
/// text, and how many commands noted one since the last report.
static WHERE_SEEN: Mutex<Option<HashMap<String, (String, u64)>>> = Mutex::new(None);

/// Whether the command whose note is `op` is one of the slowest programs
/// of the last report: then the caller says what it binds ([`where_note`]).
pub(crate) fn where_wanted(op: &str) -> Option<String> {
    let wanted = WHERE_WANTED.lock().unwrap_or_else(|e| e.into_inner());
    if wanted.is_empty() {
        return None;
    }
    let key = command_key(op);
    wanted.contains(&key).then_some(key)
}

/// What a command of a slowest program binds ([`where_wanted`]).
pub(crate) fn where_note(key: String, text: String) {
    let mut seen = WHERE_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let e = seen.get_or_insert_with(HashMap::new).entry(key).or_insert((String::new(), 0));
    e.0 = text;
    e.1 += 1;
}

/// A command took `ms` on the card (timing run). `op` is its note: the
/// kind and size first, then the pipeline in brackets, then what it binds.
pub(crate) fn command_took(op: &str, ms: f64) {
    let us = (ms * 1e3) as u64;
    // By where what it reads lives (`State::placements`, the note's
    // `{mem ...}`).
    if let Some(at) = op.rfind("{mem ") {
        let list = op[at + 5..].split('}').next().unwrap_or("");
        let has = |w: &str| list.split(',').any(|p| p == w);
        let pc = has("pcw") || has("pcb");
        let any_pc = PC_WORDS.iter().any(|w| has(w));
        let mut by = MEM_TIMED.lock().unwrap_or_else(|e| e.into_inner());
        let mut add = |i: usize| {
            by[i].0 += 1;
            by[i].1 += us;
        };
        if pc {
            add(0);
        } else {
            add(1);
        }
        if any_pc {
            add(2);
        } else {
            add(3);
        }
        for (i, w) in MEM_WORDS.iter().enumerate() {
            if has(w) {
                add(4 + i);
            }
        }
    }
    let mut by = COMMANDS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let e = by.get_or_insert_with(HashMap::new).entry(command_key(op)).or_insert((0, 0, 0));
    e.0 += 1;
    e.1 += us;
    e.2 = e.2.max(us);
}

/// What a command's note is summed under: its pipeline (`[compute ...]`,
/// `[mesh ..., pixel ...]`) with the command's first word, or without a
/// pipeline its first two words.
fn command_key(op: &str) -> String {
    let head = op.split(" | ").next().unwrap_or(op);
    let word = head.split(' ').next().unwrap_or("");
    match (head.find('['), head.find(']')) {
        (Some(a), Some(b)) if a < b => format!("{word} {}", &head[a..=b]),
        _ => head.split(' ').take(2).collect::<Vec<_>>().join(" "),
    }
}

/// The card was waited for `us` for a submission; `what` names it if it is
/// the longest since the last line.
pub(crate) fn card_waited(us: u64, what: impl FnOnce() -> String) {
    let (n, t) = match us {
        0..2_000 => (C::CardUnder2, C::CardUnder2Us),
        2_000..8_000 => (C::Card2To8, C::Card2To8Us),
        8_000..32_000 => (C::Card8To32, C::Card8To32Us),
        _ => (C::CardOver32, C::CardOver32Us),
    };
    add(n, 1);
    add(t, us);
    // Every submission is named (some forty a frame): the same lists run
    // every frame, and the eight longest waits of a line were one list
    // eight times.
    let text = what();
    {
        let mut by = WAITS_BY_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let e = by.get_or_insert_with(HashMap::new).entry(text.clone()).or_insert((0, 0));
        e.0 += 1;
        e.1 += us;
    }
    let mut longest = LONGEST.lock().unwrap_or_else(|e| e.into_inner());
    if us > longest.0 {
        *longest = (us, text);
    }
}

/// Per range compared after a submission (start, length): times, and the
/// bytes of it written back to the title.
static COMPARED: Mutex<Option<HashMap<(usize, usize), (u64, u64)>>> = Mutex::new(None);

/// `len` bytes at `src` were compared after a submission and `written` of
/// them put back into title memory.
pub(crate) fn compared(src: usize, len: usize, written: usize) {
    crate::regions::compared(src, len, written);
    let mut map = COMPARED.lock().unwrap_or_else(|e| e.into_inner());
    let e = map.get_or_insert_with(HashMap::new).entry((src, len)).or_insert((0, 0));
    e.0 += 1;
    e.1 += written as u64;
}

/// A copy of `len` bytes from `src` (memory type `kind`) took `us`.
pub(crate) fn range(src: usize, len: usize, us: u64, kind: u32) {
    crate::regions::refreshed(src, len, us);
    let mut map = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let e = map
        .get_or_insert_with(HashMap::new)
        .entry((src, len))
        .or_insert((0, 0, 0, kind));
    e.0 += 1;
    e.1 += len as u64;
    e.2 += us;
}

/// Our own allocations alive now by block size (under 4 KiB, to 64 KiB, to 1 MiB, larger), bytes then blocks: every Rust crate in the process, counted by [`Counting`] in front of the binary's allocator.
static OWN: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The class of [`OWN`] a block of `size` bytes counts in.
fn block_class(size: usize) -> usize {
    match size {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        _ => 3,
    }
}

fn own(size: usize, made: bool) {
    let class = block_class(size);
    if made {
        OWN[class].fetch_add(size as u64, Relaxed);
        OWN[4 + class].fetch_add(1, Relaxed);
    } else {
        OWN[class].fetch_sub(size as u64, Relaxed);
        OWN[4 + class].fetch_sub(1, Relaxed);
    }
}

/// Our own blocks of [`BIG`] bytes and more alive now: where each is (0:
/// none) and its bytes. The memory map lists the process's big allocations
/// by size without saying whose they are (one run: one of 544 MB, one of
/// 401 MB, two of 174 MB, two of 115 MB); the sizes here say which of them
/// are ours.
static BIG_AT: [std::sync::atomic::AtomicUsize; 64] = [const { std::sync::atomic::AtomicUsize::new(0) }; 64];
static BIG_BYTES: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
const BIG: usize = 32 << 20;

/// A block of [`BIG`] bytes or more was made at `at`, or released there.
fn big(at: *mut u8, size: usize, made: bool) {
    if size < BIG {
        return;
    }
    for (place, bytes) in BIG_AT.iter().zip(&BIG_BYTES) {
        if made {
            if place.compare_exchange(0, at as usize, Relaxed, Relaxed).is_ok() {
                bytes.store(size as u64, Relaxed);
                return;
            }
        } else if place.load(Relaxed) == at as usize {
            bytes.store(0, Relaxed);
            place.store(0, Relaxed);
            return;
        }
    }
}

/// The sizes of our own big blocks alive, largest first, in MB.
fn big_blocks() -> String {
    let mut sizes: Vec<u64> = BIG_BYTES.iter().map(|b| b.load(Relaxed)).filter(|&b| b != 0).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    let text: Vec<String> = sizes.iter().map(|b| format!("{:.2}", *b as f64 / (1 << 20) as f64)).collect();
    if text.is_empty() { "none".into() } else { text.join(", ") }
}

/// An allocator with every block counted in [`OWN`] (two atomic additions per allocation and per release: diagnostics builds only).
pub struct Counting<A = std::alloc::System>(pub A);

// SAFETY: every call goes to the inner allocator unchanged; only counters are kept beside it.
unsafe impl<A: std::alloc::GlobalAlloc> std::alloc::GlobalAlloc for Counting<A> {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { self.0.alloc(layout) };
        if !at.is_null() {
            own(layout.size(), true);
            big(at, layout.size(), true);
        }
        at
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let at = unsafe { self.0.alloc_zeroed(layout) };
        if !at.is_null() {
            own(layout.size(), true);
            big(at, layout.size(), true);
        }
        at
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: std::alloc::Layout) {
        own(layout.size(), false);
        big(at, layout.size(), false);
        // SAFETY: the caller's contract, passed on.
        unsafe { self.0.dealloc(at, layout) };
    }

    unsafe fn realloc(&self, at: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller's contract, passed on.
        let moved = unsafe { self.0.realloc(at, layout, size) };
        if !moved.is_null() {
            own(layout.size(), false);
            own(size, true);
            big(at, layout.size(), false);
            big(moved, size, true);
        }
        moved
    }
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
#[cfg(windows)]
fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

#[cfg(target_os = "linux")]
fn process_memory() -> (u64, u64) {
    let rss = crate::os::process_rss_bytes();
    (rss, rss)
}

/// The PC's memory in bytes: physical memory free, and what is left to
/// commit.
#[cfg(windows)]
fn system_memory() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullAvailPageFile)
}

#[cfg(target_os = "linux")]
fn system_memory() -> (u64, u64) {
    let avail = crate::os::avail_ram_bytes();
    (avail, avail)
}

/// Asks which of the pages in `asked` (address, answer) are in physical
/// memory and adds the bytes each stands for (kind, bytes) to its kind.
#[cfg(windows)]
fn in_memory(asked: &mut Vec<[usize; 2]>, stands: &mut Vec<(usize, u64)>, present: &mut [u64; 10]) {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: our own process; `asked` holds that many entries of two
    // words each, as the call fills them in.
    let ok = unsafe {
        K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr().cast(), (asked.len() * 16) as u32)
    } != 0;
    if ok {
        for (a, &(kind, bytes)) in asked.iter().zip(stands.iter()) {
            // Bit 0 of the answer: the page is in the process's memory.
            if a[1] & 1 != 0 {
                present[kind] += bytes;
            }
        }
    }
    asked.clear();
    stands.clear();
}

/// Logs what the process has committed by kind, from a walk of its address
/// space, and how much of each kind is in physical memory (one page in
/// sixteen is asked about). The kinds tell the title's own memory from
/// ours: the title's heaps and page views lie at console addresses (below
/// 1 TiB), everything the host allocates lies far above. One run, seen
/// from outside at 18.0 GB private: 4.6 GB the title's heaps, 2.6 GB in
/// 162 segments of the process heap, 2.7 GB in 707 allocations of 4 MiB
/// (windows of title memory), 0.46 GB the pipeline library's file; mapped
/// and so not private: 6.2 GB the title's page pool, 2.0 GB the driver's
/// shader cache file.
/// shortcut: the walk takes about 0.6 s on a thread of its own, and a
/// query of a region of gigabytes holds up other threads' memory calls
/// for its length (89 ms for the 6.2 GB pool), so it runs with every
/// sixth memory line only.
#[cfg(windows)]
fn log_memory_map() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_WRITECOMBINE,
        VirtualQuery,
    };
    const KINDS: [&str; 10] = [
        "the title's heaps (private, console addresses)",
        "views of the title's pages (mapped, console addresses)",
        "the title's page pool (mapped, 1 GB and more)",
        "process heap segments (private, 15.8 MB each)",
        "windows of title memory and other 4 MiB allocations",
        "write-combined (buffers shared with the card)",
        "other private allocations of 1 MB and more",
        "other private allocations under 1 MB",
        "files and other mappings at host addresses",
        "programs and libraries",
    ];
    /// Console addresses lie below this.
    const HOST: usize = 1 << 40;
    /// One page asked about stands for this much.
    const STEP: usize = 64 << 10;
    let started = std::time::Instant::now();
    // Allocation, start, bytes, committed, type, protection.
    type Region = (usize, usize, usize, bool, u32, u32);
    let mut regions: Vec<Region> = Vec::new();
    let mut at = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
            break;
        }
        if m.State != MEM_FREE {
            regions.push((
                m.AllocationBase as usize,
                m.BaseAddress as usize,
                m.RegionSize,
                m.State == MEM_COMMIT,
                m.Type,
                m.Protect,
            ));
        }
        let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        if next <= at {
            break;
        }
        at = next;
    }
    // Each allocation's whole size, reserved parts included.
    let mut whole: HashMap<usize, usize> = HashMap::new();
    for r in &regions {
        *whole.entry(r.0).or_default() += r.2;
    }
    let kind = |r: &Region| -> usize {
        let size = whole.get(&r.0).copied().unwrap_or(0);
        let console = r.0 < HOST;
        if r.4 == MEM_IMAGE {
            9
        } else if r.4 == MEM_MAPPED {
            match (console, size >= 1 << 30) {
                (false, _) => 8,
                (true, true) => 2,
                (true, false) => 1,
            }
        } else if console {
            0
        } else if size == 0xfd_0000 {
            3
        } else if size == 4 << 20 {
            4
        } else if r.5 & PAGE_WRITECOMBINE != 0 {
            5
        } else if size >= 1 << 20 {
            6
        } else {
            7
        }
    };
    let mut committed = [0u64; 10];
    let mut present = [0u64; 10];
    let mut asked: Vec<[usize; 2]> = Vec::with_capacity(4096);
    let mut stands: Vec<(usize, u64)> = Vec::with_capacity(4096);
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        committed[k] += r.2 as u64;
        let mut offset = 0;
        while offset < r.2 {
            asked.push([r.1 + offset, 0]);
            stands.push((k, STEP.min(r.2 - offset) as u64));
            if asked.len() == 4096 {
                in_memory(&mut asked, &mut stands, &mut present);
            }
            offset += STEP;
        }
    }
    if !asked.is_empty() {
        in_memory(&mut asked, &mut stands, &mut present);
    }
    let text: Vec<String> = (0..KINDS.len())
        .filter(|&k| committed[k] > 0)
        .map(|k| format!("{} {} MB ({} MB in memory)", KINDS[k], committed[k] >> 20, present[k] >> 20))
        .collect();
    tracing::debug!(
        "memory map ({} regions, {} ms): {}",
        regions.len(),
        started.elapsed().as_millis(),
        text.join("; ")
    );
    // The private allocations the kinds above leave as "other" (and the
    // write-combined ones), grouped by their size: the sizes name their
    // owners (the pipeline library's file to the byte, a snapshot buffer
    // of a title heap's size, the driver's blocks). Committed bytes by
    // allocation first, then allocations by (kind, whole size).
    let mut by_allocation: HashMap<usize, (usize, u64)> = HashMap::new();
    for r in regions.iter().filter(|r| r.3) {
        let k = kind(r);
        if k == 5 || k == 6 {
            by_allocation.entry(r.0).or_insert((k, 0)).1 += r.2 as u64;
        }
    }
    let mut groups: HashMap<(usize, usize), (u64, u64)> = HashMap::new();
    for (base, &(k, bytes)) in &by_allocation {
        let group = groups.entry((k, whole.get(base).copied().unwrap_or(0))).or_default();
        group.0 += 1;
        group.1 += bytes;
    }
    let mut groups: Vec<((usize, usize), (u64, u64))> = groups.into_iter().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.1.1));
    let biggest: Vec<String> = groups
        .iter()
        .take(20)
        .map(|&((k, size), (n, bytes))| {
            format!(
                "{n} of {:.2} MB{}: {} MB",
                size as f64 / (1 << 20) as f64,
                if k == 5 { " write-combined" } else { "" },
                bytes >> 20
            )
        })
        .collect();
    tracing::debug!(
        "memory map, other private allocations by size, the {} biggest groups of {} (committed): {}",
        biggest.len(),
        groups.len(),
        biggest.join("; ")
    );
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
enum MapKind {
    XmemPhys = 0,
    TitleVa,
    GpuDriver,
    AnonHeap,
    Other,
}

#[cfg(target_os = "linux")]
const MAP_KINDS: [&str; 5] = ["xmem_phys_memfd", "title_va", "gpu_driver", "anon_heap", "other"];

#[cfg(target_os = "linux")]
fn map_kind(start: u64, path: &str) -> MapKind {
    if path.starts_with("/memfd:xmem-phys") || path.starts_with("/memfd:larp_xmem") {
        MapKind::XmemPhys
    } else if path.starts_with("/dev/nvidia") || path.starts_with("/dev/dri/") {
        MapKind::GpuDriver
    } else if start < (1u64 << 40) {
        MapKind::TitleVa
    } else if path.is_empty() || path == "[heap]" {
        MapKind::AnonHeap
    } else {
        MapKind::Other
    }
}

#[cfg(target_os = "linux")]
fn smaps_header(line: &str) -> Option<(u64, &str)> {
    let mut fields = line.split_whitespace();
    let (lo, hi) = fields.next()?.split_once('-')?;
    let start = u64::from_str_radix(lo, 16).ok()?;
    u64::from_str_radix(hi, 16).ok()?;
    let mut rest = line.trim_start();
    for _ in 0..5 {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        rest = rest[end..].trim_start();
    }
    Some((start, rest.trim()))
}

#[cfg(target_os = "linux")]
fn kb_field(line: &str, key: &str) -> Option<u64> {
    let value = line.strip_prefix(key)?.trim_start().strip_suffix("kB")?.trim();
    value.parse::<u64>().ok().map(|kb| kb.saturating_mul(1024))
}

#[cfg(target_os = "linux")]
fn parse_smaps(text: &str) -> ([[u64; 3]; 5], [u64; 5]) {
    let mut bytes = [[0u64; 3]; 5];
    let mut counts = [0u64; 5];
    let mut kind = None;
    for line in text.lines() {
        if let Some((start, path)) = smaps_header(line) {
            let k = map_kind(start, path) as usize;
            counts[k] += 1;
            kind = Some(k);
        } else if let Some(k) = kind {
            for (slot, key) in ["Size:", "Rss:", "Anonymous:"].into_iter().enumerate() {
                if let Some(v) = kb_field(line, key) {
                    bytes[k][slot] = bytes[k][slot].saturating_add(v);
                }
            }
        }
    }
    (bytes, counts)
}

#[cfg(target_os = "linux")]
fn parse_keys<const N: usize>(text: &str, keys: [&str; N]) -> [u64; N] {
    let mut out = [0u64; N];
    for line in text.lines() {
        for (slot, key) in keys.iter().enumerate() {
            if let Some(v) = kb_field(line, key) {
                out[slot] = v;
            }
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn parse_status_rss(text: &str) -> [u64; 3] {
    parse_keys(text, ["RssAnon:", "RssFile:", "RssShmem:"])
}

#[cfg(target_os = "linux")]
fn parse_rollup(text: &str) -> [u64; 4] {
    parse_keys(text, ["Rss:", "Pss:", "Anonymous:", "Swap:"])
}

/// Logs the process's mappings by kind, from the kernel's own account.
#[cfg(target_os = "linux")]
fn log_memory_map() {
    let started = std::time::Instant::now();
    let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") else {
        return;
    };
    let rollup = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let (bytes, counts) = parse_smaps(&smaps);
    let [rss, pss, anon, swap] = parse_rollup(&rollup);
    let [rss_anon, rss_file, rss_shmem] = parse_status_rss(&status);
    let mb = |v: u64| v as f64 / (1 << 20) as f64;
    let kinds: Vec<String> = (0..MAP_KINDS.len())
        .map(|k| {
            format!(
                "{} {}: {:.0} MB ({:.0} MB resident)",
                MAP_KINDS[k],
                counts[k],
                mb(bytes[k][0]),
                mb(bytes[k][1])
            )
        })
        .collect();
    tracing::debug!(
        "memory map, {} mappings in {:.0} ms: {}; rollup rss {:.0} MB pss {:.0} MB anon {:.0} MB swap {:.0} MB; status RssAnon {:.0} MB RssFile {:.0} MB RssShmem {:.0} MB",
        counts.iter().sum::<u64>(),
        started.elapsed().as_secs_f64() * 1000.0,
        kinds.join("; "),
        mb(rss),
        mb(pss),
        mb(anon),
        mb(swap),
        mb(rss_anon),
        mb(rss_file),
        mb(rss_shmem)
    );
}

#[cfg(all(test, target_os = "linux"))]
mod map_tests {
    use super::*;

    #[test]
    fn map_kind_orders_memfd_and_devices_before_title_addresses() {
        assert_eq!(map_kind(0x1000_0000, "/memfd:xmem-phys (deleted)"), MapKind::XmemPhys);
        assert_eq!(map_kind(0x1000_0000, "/memfd:larp_xmem (deleted)"), MapKind::XmemPhys);
        assert_eq!(map_kind(0x1000_0000, "/dev/nvidia0"), MapKind::GpuDriver);
        assert_eq!(map_kind(0x7f00_0000_0000, "/dev/dri/renderD128"), MapKind::GpuDriver);
        assert_eq!(map_kind(0x1000_0000, ""), MapKind::TitleVa);
        assert_eq!(map_kind((1 << 40) - 1, "/lib/x.so"), MapKind::TitleVa);
        assert_eq!(map_kind(1 << 40, ""), MapKind::AnonHeap);
        assert_eq!(map_kind(1 << 40, "[heap]"), MapKind::AnonHeap);
        assert_eq!(map_kind(1 << 40, "/usr/lib/libc.so.6"), MapKind::Other);
    }

    #[test]
    fn parse_smaps_sums_by_kind() {
        let text = "\
7f0000000000-7f0000100000 rw-s 00000000 00:01 123 /memfd:xmem-phys (deleted)
Size:               1024 kB
Rss:                 512 kB
Anonymous:             0 kB
7f0000200000-7f0000300000 rw-s 00000000 00:01 124 /memfd:xmem-phys (deleted)
Size:               1024 kB
Rss:                 256 kB
Anonymous:             4 kB
10000000-10100000 rw-p 00000000 00:00 0
Size:               1024 kB
Rss:                 100 kB
Anonymous:            100 kB
7f1000000000-7f1000001000 rw-p 00000000 00:00 0 [heap]
Size:                  4 kB
Rss:                   4 kB
Anonymous:             4 kB
7f2000000000-7f2000001000 r--p 00000000 08:01 9 /usr/lib/libc.so.6
Size:                  4 kB
Rss:                   4 kB
Anonymous:             0 kB
7f3000000000-7f3000001000 rw-s 00000000 00:05 9 /dev/nvidiactl
Size:                  8 kB
Rss:                   8 kB
Anonymous:             0 kB
";
        let (bytes, counts) = parse_smaps(text);
        assert_eq!(counts, [2, 1, 1, 1, 1]);
        assert_eq!(bytes[MapKind::XmemPhys as usize], [2 << 20, 768 << 10, 4 << 10]);
        assert_eq!(bytes[MapKind::TitleVa as usize], [1 << 20, 100 << 10, 100 << 10]);
        assert_eq!(bytes[MapKind::GpuDriver as usize], [8 << 10, 8 << 10, 0]);
        assert_eq!(bytes[MapKind::AnonHeap as usize], [4 << 10, 4 << 10, 4 << 10]);
        assert_eq!(bytes[MapKind::Other as usize], [4 << 10, 4 << 10, 0]);
    }

    #[test]
    fn parse_status_and_rollup() {
        let status = "Name:\tlarp\nRssAnon:\t    1832 kB\nRssFile:\t     100 kB\nRssShmem:\t       8 kB\n";
        assert_eq!(parse_status_rss(status), [1832 << 10, 100 << 10, 8 << 10]);
        assert_eq!(parse_status_rss("RssAnon:\t    1 kB\n"), [1 << 10, 0, 0]);
        assert_eq!(parse_status_rss(""), [0, 0, 0]);
        let rollup = "55d0-7ffd ---p 00000000 00:00 0 [rollup]\nRss:                 300 kB\nPss:                 200 kB\nAnonymous:           100 kB\nSwap:                  5 kB\n";
        assert_eq!(parse_rollup(rollup), [300 << 10, 200 << 10, 100 << 10, 5 << 10]);
        assert_eq!(parse_rollup("Rss: 7 kB\n"), [7 << 10, 0, 0, 0]);
    }

    #[test]
    fn parse_smaps_ignores_garbage() {
        assert_eq!(parse_smaps(""), ([[0; 3]; 5], [0; 5]));
        assert_eq!(parse_smaps("Rss: 100 kB\nSize: 4 kB\nnonsense\n"), ([[0; 3]; 5], [0; 5]));
    }
}

/// Logs where the memory is: the process and the PC, then what this crate
/// holds by kind (alive now), then the host buffers made since the start.
fn log_memory() {
    use std::sync::atomic::Ordering::Relaxed;
    let mb = |v: u64| v as f64 / (1 << 20) as f64;
    let (working, private) = process_memory();
    let (free, left) = system_memory();
    let copies = crate::shadow::memory();
    let textures = [0, 1].map(|i| crate::resource::HOST_TEXTURES[i].load(Relaxed));
    let made: Vec<u64> = crate::host::MADE.iter().map(|m| m.load(Relaxed)).collect();
    let windows = crate::shadow::windows();
    let textures_now = crate::resource::census();
    let census = textures_now.counts;
    let copies_made = crate::resource::COPIES_MADE.load(Relaxed);
    let card = crate::host::host()
        .and_then(|h| h.video_memory())
        .unwrap_or_default();
    // Everything the system says of the two memory groups, beside the
    // budget and use the lines below print.
    if let Some(h) = crate::host::host() {
        h.log_video_memory("with the memory line");
    }
    // What else holds memory: the map, on a thread of its own, with every
    // sixth line; and what the shader table keeps.
    static LINES: AtomicU64 = AtomicU64::new(0);
    static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if LINES.fetch_add(1, Relaxed) % 6 == 5 && !WALKING.swap(true, Relaxed) {
        let walk = std::thread::Builder::new().name("larp-memory-map".into()).spawn(|| {
            log_memory_map();
            WALKING.store(false, Relaxed);
        });
        if walk.is_err() {
            WALKING.store(false, Relaxed);
        }
    }
    let kept = crate::pipeline::kept();
    tracing::debug!(
        "memory kept beside the lines below: {} shader containers {:.0} MB, {} translations \
         {:.0} MB",
        kept[0],
        mb(kept[1]),
        kept[2],
        mb(kept[3]),
    );
    tracing::debug!(
        "memory of textures: {} title textures have no host copy yet ({:.0} MB of title memory); \
         host copies the host renders to or writes: {} alive {:.0} MB; host copies the title \
         fills: {} alive {:.0} MB ({} of them placed); {} host copies made in all; the card: \
         {:.0} MB in use of a budget of {:.0} MB, {:.0} MB of the PC's memory shared with it in use",
        census[2],
        mb(census[3]),
        census[0],
        mb(census[1]),
        census[4],
        mb(census[5]),
        census[6],
        copies_made,
        mb(card[1]),
        mb(card[0]),
        mb(card[3]),
    );
    log_texture_kinds(&textures_now);
    crate::regions::log_pool(&textures_now.in_pool, &textures_now.pool_all);
    crate::poolheap::report();
    tracing::debug!(
        "memory let go since the start: {} windows outside buffers {:.0} MB; of the windows alive, \
         {:.0} MB lie between the lowest and highest address asked for in each",
        windows[0],
        mb(windows[1]),
        mb(windows[2]),
    );
    tracing::debug!(
        "memory: {:.0} MB private ({:.0} MB of it in memory; the PC has {:.0} MB free and {:.0} MB \
         left to commit); host copies of title memory: {} alive {:.0} MB, of them {} windows \
         outside buffers {:.0} MB; snapshot buffers kept: {} reserving {:.0} MB; host textures: {} \
         alive {:.0} MB, \
         {} placed in title memory; made so far: {} upload buffers {:.0} MB, {} shared buffers \
         {:.0} MB, {} card buffers {:.0} MB",
        mb(private),
        mb(working),
        mb(free),
        mb(left),
        copies[0],
        mb(copies[1]),
        copies[2],
        mb(copies[3]),
        copies[4],
        mb(copies[5]),
        textures[0],
        mb(textures[1]),
        crate::resource::placed_textures(),
        made[0],
        mb(made[1]),
        made[2],
        mb(made[3]),
        made[4],
        mb(made[5]),
    );
    tracing::debug!(
        "memory, placed textures: {} of them were asked for again with other filler words in their description (one resource and host copy each since the filler left the key)",
        crate::resource::placed_filler_twins()
    );
    // What the line above leaves open: what is alive of the buffers "made
    // so far", what the windows hold and what holds them, and what our own
    // code has allocated.
    let alive: Vec<u64> = crate::host::ALIVE.iter().map(|a| a.load(Relaxed)).collect();
    let window = crate::shadow::window_use();
    let views = crate::descriptor::views_kept();
    let own: Vec<u64> = OWN.iter().map(|o| o.load(Relaxed)).collect();
    tracing::debug!(
        "memory, what holds it: {} host lists alive; their scratch memory: {} chunks {:.0} MB, of them {} chunks {:.0} MB spare ({} taken from the spare ones so far); their other upload buffers: {} alive {:.0} MB; windows outside buffers: {:.0} MB of their pages ever copied, {} shown by descriptor slots {:.0} MB, {} held by lists or the pass over the heap {:.0} MB, {} asked for without a length {:.0} MB; buffer views of the heap whose slot showed another copy than the one brought up to date: {}; distinct views kept: {} ({} free) {:.0} MB; our own allocations: {:.0} MB in {} blocks (under 4 KiB {:.0} MB in {}, to 64 KiB {:.0} MB in {}, to 1 MiB {:.0} MB in {}, larger {:.0} MB in {})",
        alive[0],
        alive[1],
        mb(alive[2]),
        alive[3],
        mb(alive[4]),
        alive[5],
        alive[6],
        mb(alive[7]),
        mb(window[0]),
        window[1],
        mb(window[2]),
        window[3],
        mb(window[4]),
        window[5],
        mb(window[6]),
        crate::draw::HEAP_VIEWS_ELSEWHERE.load(Relaxed),
        views[0],
        views[1],
        mb(views[2]),
        mb(own[..4].iter().sum()),
        own[4..].iter().sum::<u64>(),
        mb(own[0]),
        own[4],
        mb(own[1]),
        own[5],
        mb(own[2]),
        own[6],
        mb(own[3]),
        own[7],
    );
    // Round 2: what the view table still holds and what goes around it,
    // what host lists cost, the card's share that is the layer's own or
    // the title's no more, and which big blocks are ours.
    let lists: Vec<u64> = crate::host::LISTS.iter().map(|l| l.load(Relaxed)).collect();
    tracing::debug!(
        "memory, more: views named whole in their records since the start: {} constant buffer \
         views, {} views of placed memory; of the view table's entries {} are constant buffer \
         views and {} views of placed memory; shapes of placed views kept: {}; host lists: {} \
         made by the host, {} preludes made for them, private bytes grew {:.0} MB while \
         lists were made; twins of depth textures: {:.0} MB; host copies of \
         placed textures whose title memory is not mapped any more (estimate): {:.0} MB, of \
         them still shown by a descriptor slot {:.0} MB; our own blocks of 32 MB and more, in MB: {}",
        views[6],
        views[7],
        views[3],
        views[4],
        views[5],
        lists[0],
        lists[1],
        lists[2] as i64 as f64 / (1 << 20) as f64,
        mb(census[7]),
        mb(census[8]),
        mb(census[9]),
        big_blocks(),
    );
    // Round 3: whether windows hold the same memory more than once (they
    // can, once they are cut finer than 4 MiB), and how many host lists
    // the title made and never used.
    tracing::debug!(
        "memory, windows: the {:.0} MB of windows lie over {:.0} MB of title memory (the rest is \
         memory that is in more than one window, and is copied once for each); host lists never \
         reset since they were made: {}",
        mb(copies[3]),
        mb(crate::shadow::window_cover()),
        lists[3],
    );
}

/// Logs what the title textures' host copies are ([`crate::resource::Census`]):
/// by where the title's object lies, its kind and the host copy's size; the
/// largest; and the depth textures' twins, made with their texture, set
/// against those ever asked for.
fn log_texture_kinds(c: &crate::resource::Census) {
    use crate::resource::{KINDS, SIZES};
    let mib = |v: u64| v as f64 / (1 << 20) as f64;
    let place = |by: &[[[u64; 2]; SIZES.len()]; KINDS.len()]| {
        let sum = |cells: &[[u64; 2]]| cells.iter().fold([0u64; 2], |a, c| [a[0] + c[0], a[1] + c[1]]);
        let all = sum(by.iter().map(|k| sum(&k[..])).collect::<Vec<_>>().as_slice());
        let kinds: Vec<String> = KINDS
            .iter()
            .zip(by)
            .filter(|(_, k)| k.iter().any(|c| c[0] > 0))
            .map(|(name, k)| {
                let [n, bytes] = sum(&k[..]);
                let sizes: Vec<String> = SIZES
                    .iter()
                    .zip(k)
                    .filter(|(_, c)| c[0] > 0)
                    .map(|(size, c)| format!("{size} {} {:.1} MiB", c[0], mib(c[1])))
                    .collect();
                format!("{name} {n} {:.1} MiB ({})", mib(bytes), sizes.join(", "))
            })
            .collect();
        format!("{} {:.1} MiB: {}", all[0], mib(all[1]), if kinds.is_empty() { "none".to_owned() } else { kinds.join(", ") })
    };
    tracing::debug!(
        "memory of textures, host copies by place, kind and size: in the alias pool {}; outside the alias pool {}; \
         no host copy yet: in the alias pool {} ({:.1} MiB of title memory), outside it {} ({:.1} MiB)",
        place(&c.by[0]),
        place(&c.by[1]),
        c.unmade[0][0],
        mib(c.unmade[0][1]),
        c.unmade[1][0],
        mib(c.unmade[1][1]),
    );
    tracing::debug!(
        "memory of textures, the {} largest host copies: {}",
        c.largest.len(),
        c.largest.iter().map(|(_, what)| what.as_str()).collect::<Vec<_>>().join("; "),
    );
    let t = &c.twins;
    tracing::debug!(
        "memory of textures, depth twins: {} colour twins {:.1} MiB, {} depth plane twins {:.1} MiB, {} through \
         buffers {:.1} MiB; asked for an unordered access view or barrier since made: {} colour twins {:.1} MiB, {} \
         depth plane twins {:.1} MiB; depth textures none of whose twins was ever asked for: {}, their twins and \
         through buffers {:.1} MiB",
        t[0],
        mib(t[1]),
        t[2],
        mib(t[3]),
        t[4],
        mib(t[5]),
        t[6],
        mib(t[7]),
        t[8],
        mib(t[9]),
        t[10],
        mib(t[11]),
    );
}

mod report;
#[allow(unused_imports)]
pub use report::*;

mod timing;
#[allow(unused_imports)]
pub use timing::*;
