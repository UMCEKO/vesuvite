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
        use larp_win32_linux::kernel_mem::MEM_MAPPED;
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
            let mbi = larp_win32_linux::kernel_mem::virtual_query(page);
            if mbi.region_size == 0 || mbi.mem_type != MEM_MAPPED || mbi.state != MEM_RESERVE {
                return VEH_CONTINUE_SEARCH;
            }
            if unsafe {
                crate::os::mem::virtual_alloc(
                    page as *const c_void,
                    0x1000,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .is_null()
            {
                return VEH_CONTINUE_SEARCH;
            }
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
}

impl Section {
    /// Takes a place for a page: `wanted` if it is in the section and
    /// free, else the first free one. There is one for every page of the
    /// allocation, and none is given back.
    fn take(&self, wanted: Option<usize>) -> usize {
        let n = self.2 / PAGE;
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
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
    for i in 0..n {
        // SAFETY: the title passes `n` page numbers.
        if physical.pages.remove(&unsafe { *pages.add(i) }).is_some() {
            PHYSICAL_BYTES.fetch_sub(PAGE, Ordering::Relaxed);
        }
    }
    1
}
