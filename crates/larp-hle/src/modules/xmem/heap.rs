use super::*;

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "win64" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    #[cfg(windows)]
    {
        let size = size_of::<MEMORY_BASIC_INFORMATION>();
        unsafe {
            if VirtualQueryEx(process, address, out.cast(), size) == 0 {
                return 0;
            }
            let info = &mut *out;
            info.flags = if info.host.State == MEM_COMMIT {
                GRAPHICS
            } else {
                0
            };
            info.tag_code = 0;
            info.tag = [0; 4];
        }
        1
    }
    #[cfg(target_os = "linux")]
    {
        let _ = process;
        if out.is_null() {
            return 0;
        }
        let mbi = larp_win32_linux::kernel_mem::virtual_query(address as usize);
        if mbi.region_size == 0 {
            return 0;
        }
        unsafe {
            let info = &mut *out;
            info.host = mbi;
            info.flags = if mbi.state == MEM_COMMIT {
                GRAPHICS
            } else {
                0
            };
            info.tag_code = 0;
            info.tag = [0; 4];
        }
        1
    }
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
pub(super) const ALIGNMENT_SHIFT: u64 = 24;
pub(super) const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
pub(super) const HEADER: usize = 2 * size_of::<usize>();

pub(super) fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

pub(super) type AllocRoutine = extern "win64" fn(usize, u64) -> *mut c_void;
pub(super) type FreeRoutine = extern "win64" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
pub(super) fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                #[cfg(windows)]
                let at = {
                    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                    unsafe {
                        GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast())
                    }
                    .map_or(0, |f| f as usize)
                };
                #[cfg(target_os = "linux")]
                let at = {
                    let exe_base = match larp_loader::linux::mmap::main_exe_base() {
                        0 => base,
                        b => b,
                    };
                    let sym = larp_pe::ImportSymbol::Name {
                        hint: 0,
                        name: "__XMemAllocationHooks__".into(),
                    };
                    larp_loader::linux::mmap::find_loaded_image_containing(exe_base)
                        .and_then(|(_, _, name)| {
                            larp_loader::linux::mmap::find_loaded_image_by_name(&name)
                        })
                        .and_then(|(img_base, info)| {
                            larp_loader::linux::mmap::lookup_export(img_base, &info, &sym)
                        })
                        .unwrap_or(0)
                };
                tracing::debug!(found = at != 0, "xmem allocation hooks: looked up");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    unsafe { (at as *const [usize; 2]).read() }
}

pub extern "win64" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            #[cfg(target_os = "linux")]
            larp_loader::linux::teb::ensure_current_thread_teb();
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

pub extern "win64" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            #[cfg(target_os = "linux")]
            larp_loader::linux::teb::ensure_current_thread_teb();
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "win64" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
        );
    }
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // shortcut: the host heap's addresses lie above 2^40, unlike the
    // console's; nothing seen builds ray-tracing structures in this memory
    // (the title uses its GPU heap). Sub-allocate from a
    // reservation below 2^40 if one does.
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    HEAP_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
    // SAFETY: the block holds the alignment (at least the header) and then
    // `size` bytes.
    unsafe {
        let user = block.add(layout.align());
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
        user.cast()
    }
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "win64" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    if attributes & ALLOC_32BIT != 0 {
        // SAFETY: `address` came from `XMemVirtualAlloc` for this 32-bit block.
        let free = || unsafe { crate::os::mem::virtual_free(address, 0, MEM_RELEASE) };
        if tracking() {
            release_reservation(address as usize, free);
        } else {
            free();
        }
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // header-prefixed block.
    unsafe {
        let user = address.cast::<u8>();
        let [size, align] = user.sub(HEADER).cast::<[usize; 2]>().read();
        HEAP_BYTES.fetch_sub(size, Ordering::Relaxed);
        dealloc(
            user.sub(align),
            Layout::from_size_align_unchecked(size, align),
        );
    }
}

/// A retail console has no tools memory.
pub extern "win64" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}
