use super::*;

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

pub(super) const PAGE: usize = 64 << 10;

/// A section, and which of its pages are committed (a bit each, in order;
/// `commit`; all of them from the start in a section committed whole): once
/// committed through any view, a page is committed for all.
/// Then its bytes, which of its places hold a page, and whether it is the
/// alias pool's ([`alias_pool_pages`]): a view of such a section is not
/// committed when it is mapped.
#[cfg(windows)]
pub(super) type SectionHandle = HANDLE;
#[cfg(target_os = "linux")]
pub(super) type SectionHandle = libc::c_int;

#[cfg_attr(not(windows), allow(dead_code))]
pub(super) struct Section(
    pub(super) SectionHandle,
    pub(super) Box<[std::sync::atomic::AtomicU64]>,
    pub(super) usize,
    pub(super) Mutex<Places>,
    pub(super) bool,
    pub(super) Option<Arc<super::window::PhysicalWindow>>,
);

/// The count of pages the title asks for its alias pool, 0 when not known
/// ([`alias_pool_pages`]).
pub(super) static ALIAS_POOL_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Pages of the alias pool committed for an access of title memory there.
pub(super) static ALIAS_POOL_TOUCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The alias pool's mapped views by address, and their length: mapped with no access, a page made read-write when the title touches it.
#[cfg(target_os = "linux")]
pub(super) static POOL_VIEWS: std::sync::RwLock<BTreeMap<usize, usize>> = std::sync::RwLock::new(BTreeMap::new());

/// Locks [`POOL_VIEWS`] to change it; taken after [`PHYSICAL`], held only across a view's `mmap` and its entry's update.
#[cfg(target_os = "linux")]
pub(super) fn pool_views_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, usize>> {
    POOL_VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// Whether one of the views in `m` holds `page`.
#[cfg(target_os = "linux")]
fn pool_view_holds(m: &BTreeMap<usize, usize>, page: usize) -> bool {
    m.range(..=page).next_back().is_some_and(|(&base, &len)| page < base + len)
}

/// The title's alias pool is the allocation of `count` physical pages (the
/// count the build's hooks gave the title in place of the console's). The
/// pool's targets and buffers live on the card only and neither the title
/// nor the layer reads or writes their bytes in title memory
/// (`larp_gpu::regions`), so its pages are a reserved section whose
/// views stay uncommitted: addresses for the title to place resources at,
/// and no memory. An access there all the same commits its page, with a
/// warning that counts them. Call before the title runs.
pub fn alias_pool_pages(count: usize) {
    ALIAS_POOL_PAGES.store(count, std::sync::atomic::Ordering::Relaxed);
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
        use windows_sys::Win32::System::Diagnostics::Debug::{
            AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
            EXCEPTION_POINTERS,
        };
        unsafe extern "system" fn touched(info: *mut EXCEPTION_POINTERS) -> i32 {
            let r = unsafe { &*(*info).ExceptionRecord };
            if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                || r.NumberParameters < 2
                || r.ExceptionInformation[0] > 1
            {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let at = r.ExceptionInformation[1];
            use windows_sys::Win32::System::Memory::{MEM_MAPPED, VirtualQuery};
            let page = at & !0xFFF;
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let known = unsafe {
                VirtualQuery(
                    page as *const c_void,
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            } != 0;
            if !known || info.Type != MEM_MAPPED || info.State != MEM_RESERVE {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            if unsafe { VirtualAlloc(page as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE) }
                .is_null()
            {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let n = ALIAS_POOL_TOUCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    n,
                    at = format_args!("{at:#x}"),
                    code = format_args!("{:#x}", r.ExceptionAddress as usize),
                    write = r.ExceptionInformation[0] == 1,
                    "alias pool: the title accessed its memory, the page committed"
                );
            }
            EXCEPTION_CONTINUE_EXECUTION
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| unsafe {
            AddVectoredExceptionHandler(1, Some(touched));
        });
    }
    #[cfg(target_os = "linux")]
    {
        use larp_loader::linux::seh::ExceptionPointers;
        use larp_loader::linux::signal::{
            EXCEPTION_ACCESS_VIOLATION, add_vectored_exception_handler,
        };
        const VEH_CONTINUE_EXECUTION: i32 = -1;
        const VEH_CONTINUE_SEARCH: i32 = 0;
        unsafe extern "win64" fn touched(info: *mut ExceptionPointers) -> i32 {
            let r = unsafe { &*(*info).exception_record };
            if r.exception_code != EXCEPTION_ACCESS_VIOLATION
                || r.number_parameters < 2
                || r.exception_information[0] > 1
            {
                return VEH_CONTINUE_SEARCH;
            }
            let at = r.exception_information[1];
            let page = at & !0xFFF;
            // Never `PHYSICAL`: a mapping call holds it while it waits for title readers, which may be faulting here.
            let views = POOL_VIEWS.read().unwrap_or_else(|e| e.into_inner());
            if !pool_view_holds(&views, page) {
                return VEH_CONTINUE_SEARCH;
            }
            if unsafe { libc::mprotect(page as *mut c_void, 0x1000, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
                return VEH_CONTINUE_SEARCH;
            }
            drop(views);
            let n = ALIAS_POOL_TOUCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::warn!(
                    n,
                    at = format_args!("{at:#x}"),
                    code = format_args!("{:#x}", r.exception_address as usize),
                    write = r.exception_information[0] == 1,
                    "alias pool: the title accessed its memory, the page committed"
                );
            }
            VEH_CONTINUE_EXECUTION
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            add_vectored_exception_handler(1, touched);
        });
    }
}


/// Which places of a section (64 KiB each, in order) hold a page, a bit
/// each, and where the search for a free one starts.
#[derive(Default)]
pub(super) struct Places {
    taken: Vec<u64>,
    next: usize,
    /// Places whose page the title freed, a bit each: their bytes go back to the host once no view shows them ([`punch`]).
    #[cfg(target_os = "linux")]
    freed: Vec<u64>,
}

impl Section {
    fn places(&self) -> MutexGuard<'_, Places> {
        self.3.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Marks `places` as holding freed pages.
    #[cfg(target_os = "linux")]
    fn free_places(&self, places: &[usize]) {
        let mut p = self.places();
        if p.freed.is_empty() {
            p.freed = vec![0; (self.2 / PAGE).div_ceil(64)];
        }
        for &i in places {
            p.freed[i / 64] |= 1 << (i % 64);
        }
    }

    /// The places of `range` that hold freed pages.
    #[cfg(target_os = "linux")]
    pub(super) fn freed_in(&self, range: std::ops::Range<usize>) -> Vec<usize> {
        let p = self.places();
        range.filter(|&i| p.freed.get(i / 64).is_some_and(|w| w >> (i % 64) & 1 != 0)).collect()
    }

    /// Takes a place for a page: `wanted` if it is in the section and
    /// free, else the first free one. There is one for every page of the
    /// allocation, and none is given back.
    fn take(&self, wanted: Option<usize>) -> usize {
        let n = self.2 / PAGE;
        let mut places = self.places();
        if places.taken.is_empty() {
            places.taken = vec![0; n.div_ceil(64)];
        }
        let free = |places: &Places, i: usize| places.taken[i / 64] >> (i % 64) & 1 == 0;
        let at = match wanted.filter(|&i| i < n && free(&places, i)) {
            Some(i) => i,
            None => {
                while places.next < n && !free(&places, places.next) {
                    places.next += 1;
                }
                places.next.min(n.saturating_sub(1))
            }
        };
        places.taken[at / 64] |= 1 << (at % 64);
        at
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        if let Some(window) = &self.5 {
            super::window::destroy(window);
        }
        #[cfg(windows)]
        unsafe {
            CloseHandle(self.0);
        }
        #[cfg(target_os = "linux")]
        unsafe {
            libc::close(self.0);
        }
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
pub(super) struct Slice {
    pub(super) section: Arc<Section>,
    pub(super) index: usize,
}

/// A page the title holds: its section, and its place in it once it has
/// one ([`Physical::slice`]).
pub(super) struct Page {
    pub(super) section: Arc<Section>,
    place: Option<usize>,
}

#[derive(Default)]
pub(super) struct Physical {
    next_page: usize,
    pages: HashMap<usize, Page>,
    /// The title's reservations that take physical pages, by base: their
    /// length ([`Physical::wanted`]).
    pub(super) reservations: BTreeMap<usize, usize>,
    /// Mapped views by address: their length and what they show.
    pub(super) views: BTreeMap<usize, (usize, Slice)>,
    /// The placeholders known to cover exactly a range (`map` needs no
    /// split there).
    pub(super) placeholders: Placeholders,
}

/// Placeholders known to cover exactly `[start, start + len)`, by start:
/// what our own calls left behind. A view taken away with its placeholder
/// kept leaves one of exactly its range, and a split one of exactly the
/// range split out (and, if the placeholder split was known, one of exactly
/// each part left over on either side). The system never joins
/// placeholders on its own, and we never ask it to. A mapping, or anything
/// that makes a belief doubtful, forgets every placeholder it touches.
/// Belief is never trusted: a view mapped where a placeholder is believed
/// to be, and failing, is mapped again after the split the belief spared.
#[derive(Default)]
pub(super) struct Placeholders(BTreeMap<usize, usize>);

#[cfg_attr(not(windows), allow(dead_code))]
impl Placeholders {
    /// Whether `[base, base + len)` is known to be exactly one placeholder.
    pub(super) fn exact(&self, base: usize, len: usize) -> bool {
        self.0.get(&base) == Some(&len)
    }

    /// Forgets the placeholders known to meet `[base, base + len)`.
    pub(super) fn forget(&mut self, base: usize, len: usize) {
        let end = base + len;
        if let Some((&at, &size)) = self.0.range(..base).next_back()
            && at + size > base
        {
            self.0.remove(&at);
        }
        let inside: Vec<usize> = self.0.range(base..end).map(|(&at, _)| at).collect();
        for at in inside {
            self.0.remove(&at);
        }
    }

    /// `[base, base + len)` is now exactly one placeholder: a view of it
    /// taken away with its placeholder kept.
    pub(super) fn one(&mut self, base: usize, len: usize) {
        self.forget(base, len);
        self.0.insert(base, len);
    }

    /// `[base, base + len)` was split out of the placeholder holding it.
    pub(super) fn split(&mut self, base: usize, len: usize) {
        let end = base + len;
        let holder = self
            .0
            .range(..=base)
            .next_back()
            .map(|(&at, &size)| (at, at + size))
            .filter(|&(_, past)| past >= end);
        self.one(base, len);
        if let Some((at, past)) = holder {
            if at < base {
                self.0.insert(at, base - at);
            }
            if past > end {
                self.0.insert(end, past - end);
            }
        }
    }
}

impl Physical {
    /// Where `page` lives. A page gets its place in its section the first
    /// time it is asked for: `wanted` if that place is free, else the
    /// first free one. The title chooses which of an allocation's pages go
    /// where, and maps one allocation over a whole reservation in an order
    /// of its own (its graphics heap: the fourth region first); with the
    /// place taken from the address ([`Physical::wanted`]) the section
    /// follows the addresses, and memory that is consecutive for the
    /// title is consecutive in the section.
    pub(super) fn slice(&mut self, page: usize, wanted: Option<usize>) -> Option<Slice> {
        let p = self.pages.get_mut(&page)?;
        let index = match p.place {
            Some(index) => index,
            None => {
                let index = p.section.take(wanted);
                p.place = Some(index);
                index
            }
        };
        Some(Slice { section: p.section.clone(), index })
    }

    /// Where `page` lives, if it has a place yet.
    pub(super) fn placed(&self, page: usize) -> Option<Slice> {
        let p = self.pages.get(&page)?;
        Some(Slice { section: p.section.clone(), index: p.place? })
    }

    /// The place that keeps a page mapped at `address` in the order of
    /// the addresses: its distance in pages from the start of the
    /// reservation it is mapped into.
    pub(super) fn wanted(&self, address: usize) -> Option<usize> {
        let (&base, &len) = self.reservations.range(..=address).next_back()?;
        (address < base + len).then(|| (address - base) / PAGE)
    }
}

pub(super) static PHYSICAL: LazyLock<Mutex<Physical>> = LazyLock::new(|| {
    Mutex::new(Physical {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

pub(super) fn physical() -> MutexGuard<'static, Physical> {
    PHYSICAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "win64" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    let pool = n == ALIAS_POOL_PAGES.load(std::sync::atomic::Ordering::Relaxed);
    #[cfg(windows)]
    let (handle, whole) = {
        let make = |kind| unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | kind,
                (size as u64 >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        };
        let mut handle = if pool { make(SEC_RESERVE) } else { make(SEC_COMMIT) };
        let whole = !pool && !handle.is_null();
        if !whole && !pool {
            let error = std::io::Error::last_os_error();
            tracing::warn!(
                n,
                %error,
                "physical pages: a section could not be committed whole, made reserved with its pages committed as they are mapped"
            );
            handle = make(SEC_RESERVE);
        }
        if handle.is_null() {
            let error = std::io::Error::last_os_error();
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages: failed");
            unsafe { count.write(0) };
            return 0;
        }
        (handle, whole)
    };
    #[cfg(target_os = "linux")]
    let (handle, whole) = {
        let fd = unsafe { libc::memfd_create(c"xmem-phys".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 || unsafe { libc::ftruncate(fd, size as libc::off_t) } != 0 {
            let error = std::io::Error::last_os_error();
            if fd >= 0 {
                unsafe { libc::close(fd) };
            }
            tracing::warn!(n, %error, "XMemAllocatePhysicalPages: failed");
            unsafe { count.write(0) };
            return 0;
        }
        (fd, true)
    };
    tracing::debug!(
        n,
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages: allocated"
    );
    // Every page of a section committed whole is committed.
    let committed = (0..n.div_ceil(64)).map(|_| std::sync::atomic::AtomicU64::new(if whole { u64::MAX } else { 0 })).collect();
    #[cfg(target_os = "linux")]
    let window = super::window::create(handle, size, pool);
    #[cfg(not(target_os = "linux"))]
    let window = None;
    let section = Arc::new(Section(handle, committed, size, Mutex::default(), pool, window));
    PHYSICAL_BYTES.fetch_add(size, Ordering::Relaxed);
    let mut physical = physical();
    let first = physical.next_page;
    physical.next_page += n * FRAMES;
    for index in 0..n {
        let number = first + index * FRAMES;
        physical.pages.insert(number, Page { section: section.clone(), place: None });
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(number) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
pub(super) const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "win64" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if pages.is_null() {
        return 0;
    }
    let mut physical = physical();
    #[cfg(target_os = "linux")]
    let mut freed: Vec<(Arc<Section>, Vec<usize>)> = Vec::new();
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
        let Some(page) = physical.pages.remove(&unsafe { *pages.add(i) }) else {
            continue;
        };
        PHYSICAL_BYTES.fetch_sub(PAGE, Ordering::Relaxed);
        #[cfg(target_os = "linux")]
        if let Some(place) = page.place {
            match freed.iter_mut().find(|(s, _)| Arc::ptr_eq(s, &page.section)) {
                Some((_, places)) => places.push(place),
                None => freed.push((page.section, vec![place])),
            }
        }
    }
    #[cfg(target_os = "linux")]
    for (section, places) in freed {
        section.free_places(&places);
        punch(&physical, &section, places.into_iter());
    }
    1
}

/// Whether a section's freed pages may go back to the host: not while the GPU side may have imported its window.
#[cfg(target_os = "linux")]
fn may_punch(has_window: bool, zero_copy_enabled: bool) -> bool {
    !has_window || !zero_copy_enabled
}

/// Bytes of freed pages given back to the host ([`punch`]).
#[cfg(target_os = "linux")]
pub(super) static PUNCHED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Hole punches the host refused.
#[cfg(target_os = "linux")]
pub(super) static PUNCH_ERRORS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Gives the bytes of `section`'s places `indices` back to the host, but for those a view still shows; reads after that see zeros.
#[cfg(target_os = "linux")]
pub(super) fn punch(physical: &Physical, section: &Arc<Section>, indices: impl Iterator<Item = usize>) {
    if !may_punch(section.5.is_some(), larp_gpu::titleslab::enabled()) {
        return;
    }
    let mut indices: Vec<usize> = indices.collect();
    indices.sort_unstable();
    indices.dedup();
    for (len, slice) in physical.views.values() {
        if indices.is_empty() {
            return;
        }
        if Arc::ptr_eq(&slice.section, section) {
            let from = indices.partition_point(|&i| i < slice.index);
            let to = indices.partition_point(|&i| i < slice.index + len / PAGE);
            indices.drain(from..to);
        }
    }
    let mut k = 0;
    while k < indices.len() {
        let start = indices[k];
        let run = 1 + indices[k + 1..].iter().zip(1..).take_while(|&(&i, d)| i == start + d).count();
        punch_range(section.0, start * PAGE, run * PAGE);
        k += run;
    }
}

#[cfg(target_os = "linux")]
fn punch_range(fd: libc::c_int, offset: usize, len: usize) {
    let mode = libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE;
    // SAFETY: a plain syscall; a bad descriptor or range only fails it.
    if unsafe { libc::fallocate(fd, mode, offset as libc::off_t, len as libc::off_t) } == 0 {
        PUNCHED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        return;
    }
    PUNCH_ERRORS.fetch_add(1, Ordering::Relaxed);
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        let error = std::io::Error::last_os_error();
        tracing::warn!(len, %error, "physical pages: freed pages could not be given back to the host, they stay resident");
    });
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::sync::atomic::Ordering::Relaxed;

    use super::*;

    fn serial() -> MutexGuard<'static, ()> {
        PHYSICAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn reserve(size: usize) -> usize {
        // SAFETY: a fresh reservation of our own.
        let base = unsafe { crate::os::mem::virtual_alloc(std::ptr::null(), size, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        base
    }

    fn release(base: usize) {
        // SAFETY: our reservation, released whole.
        assert!(unsafe { crate::os::mem::virtual_free(base as *mut c_void, 0, MEM_RELEASE) });
    }

    fn allocate(n: usize) -> Vec<usize> {
        let mut count = n;
        let mut pages = vec![0usize; n];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        pages
    }

    /// Spare pages in each test pool, so no other test's allocation matches its count while [`ALIAS_POOL_PAGES`] is set.
    const SPARE: usize = 37;

    /// `n` pages of an alias pool section (its [`SPARE`] pages freed at once), with the touch handler and signal handlers installed.
    fn pool(n: usize) -> Vec<usize> {
        static SIGNALS: std::sync::Once = std::sync::Once::new();
        SIGNALS.call_once(|| std::thread::spawn(larp_loader::linux::signal::install_signal_handlers).join().unwrap());
        alias_pool_pages(n + SPARE);
        let mut pages = allocate(n + SPARE);
        ALIAS_POOL_PAGES.store(0, Relaxed);
        free(&pages.split_off(n));
        pages
    }

    fn map(at: usize, pages: &[usize]) {
        assert!(!XMemMapPhysicalPages(at as *mut c_void, pages.len(), pages.as_ptr()).is_null());
    }

    fn unmap(at: usize, n: usize) {
        assert!(!XMemMapPhysicalPages(at as *mut c_void, n, std::ptr::null()).is_null());
    }

    fn free(pages: &[usize]) {
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
    }

    /// A descriptor of its own for the section of `pages`, its first `pages.len()` places filled with `0xab` so they are data.
    fn filled_fd(pages: &[usize]) -> libc::c_int {
        let section = physical().placed(pages[0]).expect("placed").section;
        // SAFETY: plain syscalls on the section's memfd.
        let fd = unsafe { libc::dup(section.0) };
        assert!(fd >= 0);
        let bytes = vec![0xabu8; pages.len() * PAGE];
        assert_eq!(unsafe { libc::pwrite(fd, bytes.as_ptr().cast(), bytes.len(), 0) }, bytes.len() as isize);
        fd
    }

    /// Where the first data at or after `offset` is, `None` when only a hole follows.
    fn data_from(fd: libc::c_int, offset: usize) -> Option<usize> {
        // SAFETY: a plain syscall.
        let at = unsafe { libc::lseek(fd, offset as libc::off_t, libc::SEEK_DATA) };
        (at >= 0).then_some(at as usize)
    }

    fn close(fd: libc::c_int) {
        // SAFETY: our own descriptor.
        unsafe { libc::close(fd) };
    }

    /// The permissions `/proc/self/maps` shows for the mapping holding `addr`.
    fn perms(addr: usize) -> String {
        let maps = std::fs::read_to_string("/proc/self/maps").expect("maps");
        for line in maps.lines() {
            let mut fields = line.split_whitespace();
            let (range, perms) = (fields.next().expect("range"), fields.next().expect("perms"));
            let (lo, hi) = range.split_once('-').expect("a range");
            let (lo, hi) = (usize::from_str_radix(lo, 16).unwrap(), usize::from_str_radix(hi, 16).unwrap());
            if lo <= addr && addr < hi {
                return perms.to_owned();
            }
        }
        panic!("{addr:#x} is not mapped");
    }

    fn holds(addr: usize) -> bool {
        pool_view_holds(&POOL_VIEWS.read().unwrap(), addr)
    }

    /// Runs `f` on a fresh thread with the loader's alternate stack: the handlers overflow the standard library's in a debug build.
    fn in_thread<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::spawn(|| {
            larp_loader::linux::signal::install_thread_altstack();
            f()
        })
        .join()
        .expect("the thread ran")
    }

    #[test]
    fn pool_views_are_prot_none_and_registered() {
        let _serial = serial();
        let base = reserve(4 * PAGE);
        let pages = pool(2);
        map(base, &pages);
        assert_eq!(perms(base), "---s");
        assert!(holds(base) && holds(base + 2 * PAGE - 0x1000));
        assert!(!holds(base + 2 * PAGE));
        unmap(base, 2);
        assert!(!holds(base));
        assert_eq!(perms(base), "---p");
        free(&pages);
        release(base);
    }

    #[test]
    fn joined_pool_views_stay_registered_across_lift() {
        let _serial = serial();
        let base = reserve(4 * PAGE);
        let pages = pool(3);
        for (k, page) in pages.iter().enumerate() {
            map(base + k * PAGE, std::slice::from_ref(page));
        }
        let views: Vec<(usize, usize)> =
            POOL_VIEWS.read().unwrap().range(base..base + 4 * PAGE).map(|(&b, &l)| (b, l)).collect();
        assert_eq!(views, [(base, 3 * PAGE)]);
        assert!((0..3 * PAGE).step_by(0x1000).all(|off| holds(base + off)));
        assert_eq!(perms(base + 2 * PAGE), "---s");
        unmap(base, 3);
        assert_eq!(POOL_VIEWS.read().unwrap().range(base..base + 4 * PAGE).count(), 0);
        free(&pages);
        release(base);
    }

    #[test]
    fn a_touch_commits_one_page_and_counts() {
        let _serial = serial();
        let base = reserve(2 * PAGE);
        let pages = pool(2);
        map(base, &pages);
        let before = ALIAS_POOL_TOUCHED.load(Relaxed);
        in_thread(move || unsafe { ((base + 0x10) as *mut u8).write_volatile(7) });
        assert_eq!(ALIAS_POOL_TOUCHED.load(Relaxed), before + 1);
        assert_eq!(perms(base), "rw-s");
        assert_eq!(perms(base + 0x1000), "---s");
        assert_eq!(in_thread(move || unsafe { ((base + 0x10) as *const u8).read_volatile() }), 7);
        assert_eq!(ALIAS_POOL_TOUCHED.load(Relaxed), before + 1, "a committed page faults no more");
        unmap(base, 2);
        free(&pages);
        release(base);
    }

    #[test]
    fn an_alias_sees_the_touched_byte_after_its_own_fault() {
        let _serial = serial();
        let (a, b) = (reserve(PAGE), reserve(PAGE));
        let pages = pool(1);
        map(a, &pages);
        map(b, &pages);
        let before = ALIAS_POOL_TOUCHED.load(Relaxed);
        in_thread(move || unsafe { ((a + 0x20) as *mut u8).write_volatile(0x5a) });
        assert_eq!(perms(b), "---s");
        assert_eq!(in_thread(move || unsafe { ((b + 0x20) as *const u8).read_volatile() }), 0x5a);
        assert_eq!(ALIAS_POOL_TOUCHED.load(Relaxed), before + 2);
        unmap(a, 1);
        unmap(b, 1);
        free(&pages);
        release(a);
        release(b);
    }

    #[test]
    fn non_pool_views_stay_rw() {
        let _serial = serial();
        let base = reserve(2 * PAGE);
        let pages = allocate(2);
        map(base, &pages);
        assert_eq!(perms(base), "rw-s");
        assert!(!holds(base));
        unmap(base, 2);
        free(&pages);
        release(base);
    }

    #[test]
    fn a_fault_outside_any_pool_view_is_not_handled() {
        let views = BTreeMap::from([(0x10_0000, 2 * PAGE), (0x40_0000, PAGE)]);
        assert!(!pool_view_holds(&BTreeMap::new(), 0x10_0000));
        assert!(!pool_view_holds(&views, 0x0f_f000));
        assert!(pool_view_holds(&views, 0x10_0000));
        assert!(pool_view_holds(&views, 0x10_0000 + 2 * PAGE - 0x1000));
        assert!(!pool_view_holds(&views, 0x10_0000 + 2 * PAGE));
        assert!(pool_view_holds(&views, 0x40_0000 + 0x1000));
        assert!(!pool_view_holds(&views, 0x40_0000 + PAGE));
    }

    #[test]
    fn freed_unmapped_pages_are_punched() {
        let _serial = serial();
        let base = reserve(4 * PAGE);
        let pages = pool(4);
        map(base, &pages);
        let fd = filled_fd(&pages);
        unmap(base + PAGE, 2);
        assert_eq!(data_from(fd, PAGE), Some(PAGE), "unmapped but held: still data");
        let punched = PUNCHED_BYTES.load(Relaxed);
        free(&pages[1..3]);
        assert!(PUNCHED_BYTES.load(Relaxed) >= punched + 2 * PAGE as u64);
        assert_eq!(data_from(fd, 0), Some(0));
        assert_eq!(data_from(fd, PAGE), Some(3 * PAGE), "pages 1 and 2 are holes");
        unmap(base, 4);
        free(&[pages[0], pages[3]]);
        close(fd);
        release(base);
    }

    #[test]
    fn freed_but_mapped_stays_readable_until_unmap() {
        let _serial = serial();
        let base = reserve(4 * PAGE);
        let pages = pool(4);
        map(base, &pages);
        let fd = filled_fd(&pages);
        free(&pages[1..3]);
        assert_eq!(data_from(fd, PAGE), Some(PAGE), "still mapped: not punched");
        assert_eq!(in_thread(move || unsafe { ((base + PAGE + 5) as *const u8).read_volatile() }), 0xab);
        unmap(base, 4);
        assert_eq!(data_from(fd, 0), Some(0));
        assert_eq!(data_from(fd, PAGE), Some(3 * PAGE), "unmapped: pages 1 and 2 are holes");
        free(&[pages[0], pages[3]]);
        close(fd);
        release(base);
    }

    #[test]
    fn an_aliased_page_is_punched_with_its_last_view() {
        let _serial = serial();
        let (a, b) = (reserve(2 * PAGE), reserve(PAGE));
        let pages = pool(2);
        map(a, &pages);
        map(b, &pages[1..]);
        let fd = filled_fd(&pages);
        free(&pages);
        unmap(a, 2);
        assert_eq!(data_from(fd, 0), Some(PAGE), "page 0 is a hole, page 1 still shown at b");
        unmap(b, 1);
        assert_eq!(data_from(fd, 0), None, "both are holes");
        close(fd);
        release(a);
        release(b);
    }

    #[test]
    fn may_punch_decision_table() {
        assert!(may_punch(false, false));
        assert!(may_punch(false, true));
        assert!(may_punch(true, false));
        assert!(!may_punch(true, true));
    }

    #[test]
    fn punch_errors_are_ignored() {
        let mut ends = [0; 2];
        // SAFETY: a fresh pipe of our own.
        assert_eq!(unsafe { libc::pipe(ends.as_mut_ptr()) }, 0);
        let physical = Physical::default();
        let before = PUNCH_ERRORS.load(Relaxed);
        for fd in [-1, ends[0]] {
            let section = Arc::new(Section(fd, Box::new([]), 2 * PAGE, Mutex::default(), true, None));
            punch(&physical, &section, [1, 0, 1].into_iter());
        }
        assert!(PUNCH_ERRORS.load(Relaxed) >= before + 2);
        close(ends[1]);
    }
}
