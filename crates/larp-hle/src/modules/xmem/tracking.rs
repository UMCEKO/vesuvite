use super::*;

pub(super) const MIB: usize = 1 << 20;

/// Standard memory the title has handed to the system.
pub(super) static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// The title's own memory, for `XMemGetWorkingSetStatistics`: what it got
// from this module, counted apart from the rest of the process (the
// layer's own memory and the card's copies of title memory).
// shortcut: memory the title gets from the host directly (its imports of
// `VirtualAlloc` and the heap functions) is not in it.

/// A reservation of the title's: its size, and a number of its own
/// ([`NEXT_RESERVATION`]), so the one at a base can be told from one made
/// there later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Reservation {
    pub(super) size: usize,
    id: u64,
}

/// Reservations made by `XMemVirtualAlloc` (not placeholders), by base.
/// Their committed private pages are the title's. Recorded only while the
/// title is told its own memory ([`tracking`]).
pub(super) static RESERVATIONS: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());
pub(super) static NEXT_RESERVATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn reservations() -> MutexGuard<'static, BTreeMap<usize, Reservation>> {
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Records a reservation of the title's at `base`.
pub(super) fn record_reservation(base: usize, size: usize) {
    let id = NEXT_RESERVATION.fetch_add(1, Ordering::Relaxed);
    reservations().insert(base, Reservation { size, id });
}

/// Whether reservations are recorded and their releases watched: only when
/// the title is told its own memory (`LARP_TITLE_MEMORY=title`), so the
/// default path takes no lock and no hook. Always in this crate's tests.
pub(super) fn tracking() -> bool {
    cfg!(test) || report_title_memory()
}

/// Whether an `XMemVirtualAlloc` of `kind` (as made on the host) makes a
/// reservation to record: a new one, not a placeholder (a commit inside a
/// reservation is in it).
pub(super) fn records(kind: u32) -> bool {
    kind & MEM_RESERVE != 0 && kind & MEM_RESERVE_PLACEHOLDER == 0
}
/// Bytes of `XMemAllocDefault` blocks not freed yet (outside 32-bit
/// memory, which is a reservation above).
pub(super) static HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Bytes of physical pages allocated and not freed yet.
pub(super) static PHYSICAL_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Serializes the tests that allocate or free physical pages, which share [`PHYSICAL_BYTES`] and the alias pool setting.
#[cfg(test)]
pub(super) static PHYSICAL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// The committed private bytes of `reservations`; a reservation found
/// released is forgotten and counts nothing.
///
/// A live reservation is one allocation: every region in its span is
/// reserved or committed and has its base as `AllocationBase`. So a region
/// anywhere in the span that is free or belongs to another allocation means
/// it was released (and the span perhaps reused, in part, by memory that
/// is not the title's), checked on every region, not only the first.
///
/// `None` when a query failed partway (the host answered nothing, or a region
/// of no size): a partial total would under-count, so none is given; the
/// reservation is kept, to be walked again.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RegionInfo {
    pub(super) base_address: usize,
    pub(super) allocation_base: usize,
    pub(super) region_size: usize,
    pub(super) state: u32,
    pub(super) mem_type: u32,
}

pub(super) fn query_region(at: usize) -> Option<RegionInfo> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::VirtualQuery;
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries our own address space into `info`.
        let known = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        } != 0;
        known.then_some(RegionInfo {
            base_address: info.BaseAddress as usize,
            allocation_base: info.AllocationBase as usize,
            region_size: info.RegionSize,
            state: info.State,
            mem_type: info.Type,
        })
    }
    #[cfg(target_os = "linux")]
    {
        let mbi = larp_win32_linux::kernel_mem::virtual_query(at);
        (mbi.region_size != 0).then_some(RegionInfo {
            base_address: mbi.base_address,
            allocation_base: mbi.allocation_base,
            region_size: mbi.region_size,
            state: mbi.state,
            mem_type: mbi.mem_type,
        })
    }
}

pub(super) fn committed_private(reservations: &mut BTreeMap<usize, usize>) -> Option<usize> {
    committed_private_with(reservations, query_region)
}

/// [`committed_private`] with the region at an address told by `query`.
pub(super) fn committed_private_with(
    reservations: &mut BTreeMap<usize, usize>,
    mut query: impl FnMut(usize) -> Option<RegionInfo>,
) -> Option<usize> {
    let mut total = 0;
    let mut complete = true;
    reservations.retain(|&base, &mut size| {
        let end = base.saturating_add(size);
        let mut at = base;
        let mut committed = 0;
        while at < end {
            let Some(info) = query(at).filter(|info| info.region_size != 0) else {
                complete = false;
                break;
            };
            if info.state == MEM_FREE || info.allocation_base != base {
                return false;
            }
            let next = info.base_address.saturating_add(info.region_size).min(end);
            if info.state == MEM_COMMIT && info.mem_type == MEM_PRIVATE {
                committed += next - at;
            }
            at = next;
        }
        total += committed;
        true
    });
    complete.then_some(total)
}

/// Releases the reservation at `base` with `free`, and if it succeeded
/// forgets it: from then on its addresses are not the title's, even if a
/// later allocation of the same base and size takes them, which the walk
/// could not tell apart. Only the entry read before the release is
/// forgotten: another thread can be given the same base between the
/// release and the forgetting, and its new reservation stays.
pub(super) fn release_reservation(base: usize, free: impl FnOnce() -> bool) -> bool {
    let before = reservations().get(&base).copied();
    let freed = free();
    if freed && let Some(entry) = before {
        let mut map = reservations();
        if map.get(&base) == Some(&entry) {
            map.remove(&base);
        }
    }
    freed
}

/// The title's `VirtualFree` (kernel32 and the memory API set, listed only
/// while [`tracking`]): the host's, and a released reservation of the
/// title's is forgotten ([`release_reservation`]).
pub(super) extern "win64" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    // SAFETY: the title's own arguments, to the host function of the same name.
    let free = || unsafe { crate::os::mem::virtual_free(address, size, kind) };
    if kind & MEM_RELEASE == 0 {
        return BOOL::from(free());
    }
    BOOL::from(release_reservation(address as usize, free))
}

/// Forgets the reservations of `recorded` (a copy) that the walk dropped
/// from `walked`, each only if it is still the one copied: one recorded
/// since at the same base has another number and stays.
pub(super) fn forget_walked_out(recorded: &[(usize, Reservation)], walked: &BTreeMap<usize, usize>) {
    let mut live = reservations();
    for (base, entry) in recorded {
        if !walked.contains_key(base) && live.get(base) == Some(entry) {
            live.remove(base);
        }
    }
}

/// The title's own memory in use: what it committed of its `XMemVirtualAlloc`
/// reservations, its `XMemAllocDefault` blocks and its physical pages. Walked
/// again at most every 250 ms (the title asks often). When a walk is not
/// complete ([`committed_private`]) the last complete figure stands, and is
/// walked for again at the next asking; `None` before there is one.
pub(super) fn title_used() -> Option<usize> {
    use std::time::{Duration, Instant};
    static LAST: Mutex<Option<(Instant, usize)>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((at, used)) = *last
        && at.elapsed() < Duration::from_millis(250)
    {
        return Some(used);
    }
    // A copy is walked, so recording a reservation (`XMemVirtualAlloc`)
    // never waits for the walk; the lock is taken again only to forget the
    // reservations found released.
    let recorded: Vec<(usize, Reservation)> = reservations().iter().map(|(&base, &entry)| (base, entry)).collect();
    let mut walked: BTreeMap<usize, usize> = recorded.iter().map(|&(base, entry)| (base, entry.size)).collect();
    let private = committed_private(&mut walked);
    // Those found released are released, complete walk or not.
    if walked.len() < recorded.len() {
        forget_walked_out(&recorded, &walked);
    }
    let Some(private) = private else {
        return last.map(|(_, used)| used);
    };
    // `PHYSICAL_BYTES` counts every physical page the title holds, those of
    // its alias pool too, which commit no memory of the process: so this
    // can exceed the process' own committed figure.
    let used = private + HEAP_BYTES.load(Ordering::Relaxed) + PHYSICAL_BYTES.load(Ordering::Relaxed);
    *last = Some((Instant::now(), used));
    Some(used)
}

/// `LARP_TITLE_MEMORY=title`: tell the title its own memory as what it uses
/// ([`title_used`]). Otherwise (`process`, the default) all the process has
/// committed, as before.
pub(crate) fn report_title_memory() -> bool {
    static TITLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TITLE.get_or_init(|| {
        let value = std::env::var("LARP_TITLE_MEMORY").ok();
        let title = title_mode(value.as_deref()).unwrap_or_else(|| {
            tracing::warn!(value = ?value, "LARP_TITLE_MEMORY is neither `title` nor `process`: taken as `process`");
            false
        });
        tracing::info!(title, "title memory: what the title is told it uses (LARP_TITLE_MEMORY=title|process)");
        title
    })
}

/// What a value of `LARP_TITLE_MEMORY` asks: `Some(true)` for `title`,
/// `Some(false)` for `process` or none, `None` for anything else.
pub(super) fn title_mode(value: Option<&str>) -> Option<bool> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "process") => Some(false),
        Some("title") => Some(true),
        Some(_) => None,
    }
}

/// What the title is told it uses: its own memory (`own`) when it is told
/// that and there is a figure, otherwise what the process has committed.
pub(super) fn told(own: Option<usize>, process: usize, title: bool) -> usize {
    own.filter(|_| title).unwrap_or(process)
}
