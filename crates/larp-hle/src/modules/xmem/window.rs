#[cfg(target_os = "linux")]
pub(crate) use linux::*;
#[cfg(not(target_os = "linux"))]
pub(crate) use stub::*;

#[cfg(not(target_os = "linux"))]
mod stub {
    pub(crate) struct PhysicalWindow;

    impl PhysicalWindow {
        pub(crate) fn id(&self) -> u64 {
            0
        }
    }

    pub(crate) fn destroy(_win: &PhysicalWindow) {}
}

#[cfg(target_os = "linux")]
mod linux {
    use std::any::Any;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    // Never reused, so a recycled memfd number cannot alias a freed section.
    static NEXT_SECTION_ID: AtomicU64 = AtomicU64::new(1);

    /// A private read-write mapping of a whole section's memfd, which the GPU side imports.
    pub(crate) struct PhysicalWindow {
        id: u64,
        ptr: *mut u8,
        len: usize,
    }

    // SAFETY: the window is a plain shared mapping, used from any thread.
    unsafe impl Send for PhysicalWindow {}
    // SAFETY: as above.
    unsafe impl Sync for PhysicalWindow {}

    impl Drop for PhysicalWindow {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                // SAFETY: `ptr` and `len` are the mapping `create` made.
                unsafe {
                    libc::munmap(self.ptr.cast(), self.len);
                }
            }
        }
    }

    impl PhysicalWindow {
        pub(crate) fn id(&self) -> u64 {
            self.id
        }

        #[cfg(test)]
        pub(crate) fn ptr(&self) -> *mut u8 {
            self.ptr
        }

        #[cfg(test)]
        pub(crate) fn len(&self) -> usize {
            self.len
        }
    }

    /// Maps the section's memfd read-write for import; the alias pool and empty sections get none.
    pub(crate) fn create(fd: libc::c_int, size: usize, is_alias_pool: bool) -> Option<Arc<PhysicalWindow>> {
        if is_alias_pool || size == 0 {
            return None;
        }
        // SAFETY: a fresh shared mapping of the caller's memfd.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                let error = std::io::Error::last_os_error();
                tracing::warn!(size, %error, "physical pages: a section window could not be mapped, its buffers use shadow copies");
            });
            return None;
        }
        let id = NEXT_SECTION_ID.fetch_add(1, Ordering::Relaxed);
        let win = Arc::new(PhysicalWindow { id, ptr: ptr.cast(), len: size });
        larp_gpu::titleslab::register_section(id, win.ptr, size, Arc::clone(&win) as Arc<dyn Any + Send + Sync>);
        Some(win)
    }

    /// Unregisters the section; the GPU side's clone of the window keeps the mapping until its import is released.
    pub(crate) fn destroy(win: &PhysicalWindow) {
        larp_gpu::titleslab::unregister_section(win.id);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::ffi::c_void;

    use super::super::*;
    use super::*;

    fn memfd(size: usize) -> libc::c_int {
        // SAFETY: plain syscalls on a descriptor of our own.
        let fd = unsafe { libc::memfd_create(c"xmem-window-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        assert_eq!(unsafe { libc::ftruncate(fd, size as libc::off_t) }, 0);
        fd
    }

    fn alias(fd: libc::c_int, size: usize) -> *mut u8 {
        // SAFETY: a fresh shared mapping of our own memfd.
        let p = unsafe {
            libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0)
        };
        assert_ne!(p, libc::MAP_FAILED);
        p.cast()
    }

    #[test]
    fn a_window_shares_its_memfd_with_every_alias() {
        let size = 4 * PAGE;
        let fd = memfd(size);
        let win = create(fd, size, false).expect("a window");
        assert_eq!((win.len(), win.ptr().is_null()), (size, false));
        let other = alias(fd, size);
        let bytes = [0xa5u8, 1, 2, 3, 4, 5, 6, 7];
        // SAFETY: both mappings cover `size` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), other.add(PAGE + 8), bytes.len());
            assert_eq!(std::slice::from_raw_parts(win.ptr().add(PAGE + 8), bytes.len()), bytes);
            win.ptr().add(3 * PAGE).write(0x5a);
            assert_eq!(other.add(3 * PAGE).read(), 0x5a);
            libc::munmap(other.cast(), size);
            libc::close(fd);
        }
        destroy(&win);
    }

    #[test]
    fn alias_pools_and_empty_sections_get_no_window() {
        let fd = memfd(PAGE);
        assert!(create(fd, PAGE, true).is_none());
        assert!(create(fd, 0, false).is_none());
        // SAFETY: our own descriptor.
        unsafe { libc::close(fd) };
    }

    #[test]
    fn ids_are_never_reused_and_destroy_unregisters_the_section() {
        let fd = memfd(PAGE);
        let first = create(fd, PAGE, false).expect("a window");
        let second = create(fd, PAGE, false).expect("a window");
        assert_ne!(first.id(), second.id());
        let va = 0x5a00_0000_0000usize;
        larp_gpu::titleslab::view_mapped(va, PAGE, first.id(), 0x40);
        assert_eq!(larp_gpu::titleslab::backing_of(va as u64 + 8), Some((first.id(), 0x48, PAGE as u64 - 8)));
        destroy(&first);
        assert_eq!(larp_gpu::titleslab::backing_of(va as u64), None);
        destroy(&second);
        // SAFETY: our own descriptor.
        unsafe { libc::close(fd) };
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

    fn backing(va: usize) -> Option<(u64, u64)> {
        let ours = backing_of(va);
        let theirs = larp_gpu::titleslab::backing_of(va as u64).map(|(id, offset, _)| (id, offset));
        assert_eq!(ours, theirs, "the GPU side's table agrees at {va:#x}");
        ours
    }

    #[test]
    fn backing_of_follows_map_alias_partial_unmap_remap_and_free() {
        let _guard = PHYSICAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (first, second) = (reserve(8 * PAGE), reserve(8 * PAGE));
        let mut count = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert!(!XMemMapPhysicalPages(first as *mut c_void, 4, pages.as_ptr()).is_null());
        let id = physical().placed(pages[0]).expect("placed").section.5.as_ref().expect("a window").id();
        assert_eq!(backing(first + 0x10), Some((id, 0x10)));
        assert_eq!(backing(first + 2 * PAGE + 5), Some((id, (2 * PAGE + 5) as u64)));
        assert_eq!(backing(first + 4 * PAGE), None);

        assert!(!XMemMapPhysicalPages(second as *mut c_void, 2, pages.as_ptr()).is_null());
        assert_eq!(backing(second + 0x20), Some((id, 0x20)));
        assert_eq!(backing(second + PAGE + 1), Some((id, PAGE as u64 + 1)));
        assert_eq!(backing(second + 2 * PAGE), None);

        assert!(!XMemMapPhysicalPages((first + PAGE) as *mut c_void, 1, std::ptr::null()).is_null());
        assert_eq!(backing(first), Some((id, 0)));
        assert_eq!(backing(first + PAGE), None);
        assert_eq!(backing(first + 2 * PAGE + 5), Some((id, (2 * PAGE + 5) as u64)));
        assert_eq!(backing(second + PAGE + 1), Some((id, PAGE as u64 + 1)));

        let last = [pages[3]];
        assert!(!XMemMapPhysicalPages((first + PAGE) as *mut c_void, 1, last.as_ptr()).is_null());
        assert_eq!(backing(first + PAGE + 7), Some((id, 3 * PAGE as u64 + 7)));
        assert_eq!(backing(first + 2 * PAGE), Some((id, 2 * PAGE as u64)));

        assert!(!XMemMapPhysicalPages(first as *mut c_void, 4, std::ptr::null()).is_null());
        assert!(!XMemMapPhysicalPages(second as *mut c_void, 2, std::ptr::null()).is_null());
        for va in [first, first + PAGE, first + 3 * PAGE, second, second + PAGE] {
            assert_eq!(backing(va), None);
        }
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        release(first);
        release(second);
    }

    #[test]
    fn a_partial_unmap_drops_only_the_cut_pages_and_keeps_both_remainders() {
        let _guard = PHYSICAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let base = reserve(8 * PAGE);
        let mut count = 6usize;
        let mut pages = [0usize; 6];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert!(!XMemMapPhysicalPages(base as *mut c_void, 6, pages.as_ptr()).is_null());
        let id = physical().placed(pages[0]).expect("placed").section.5.as_ref().expect("a window").id();
        let view = |k: usize| backing(base + k * PAGE + 0x30).map(|(id, offset)| (id, offset - 0x30));
        let before: Vec<_> = (0..6).map(view).collect();
        assert!(before.iter().all(|b| matches!(b, Some((i, _)) if *i == id)));

        assert!(!XMemMapPhysicalPages((base + 2 * PAGE) as *mut c_void, 2, std::ptr::null()).is_null());
        for k in [0, 1, 4, 5] {
            assert_eq!(view(k), before[k], "page {k} keeps its section and offset");
        }
        for k in [2, 3] {
            assert_eq!(view(k), None, "page {k} is gone");
        }

        assert!(!XMemMapPhysicalPages(base as *mut c_void, 6, std::ptr::null()).is_null());
        assert_eq!(XMemFreePhysicalPages(6, pages.as_ptr()), 1);
        release(base);
    }
}
