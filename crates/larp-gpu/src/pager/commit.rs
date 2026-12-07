#[allow(unused_imports)]
use super::*;

impl State {
    /// Commits `pages` pages from `page`, which a hand-out takes from the
    /// free ones (none of them committed); false if the host refused.
    pub(super) fn commit(&self, page: u32, pages: u32) -> bool {
        let _zone = larp_tracy::zone_fine!("streamed: arena pages committed");
        let started = std::time::Instant::now();
        let (at, len) = (self.address(page), pages as usize * PAGE);
        #[cfg(windows)]
        let ok = {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
            // SAFETY: inside the arena's reservation, which is ours.
            !unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) }.is_null()
        };
        #[cfg(target_os = "linux")]
        let ok = unsafe { crate::os::commit(at as *mut std::ffi::c_void, len) };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !ok {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        true
    }

    /// The `pages` committed pages from `page`, of a block that goes back
    /// to the free ones, go back to the system. Refused (said): they stay
    /// committed and counted, a later hand-out's commit finds them so, and
    /// the count of committed bytes runs high by them from then on.
    pub(super) fn decommit(&self, page: u32, pages: u32) {
        Self::decommit_at(self.base, page, pages);
    }

    pub(super) fn decommit_at(base: usize, page: u32, pages: u32) {
        let _zone = larp_tracy::zone_fine!("streamed: arena pages decommitted");
        let started = std::time::Instant::now();
        let (at, len) = (base + page as usize * PAGE, pages as usize * PAGE);
        #[cfg(windows)]
        let done = {
            use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
            // SAFETY: pages of the arena's reservation that nothing is handed
            // out in and no storage read writes (`give`, `settle`).
            (unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) }) != 0
        };
        #[cfg(target_os = "linux")]
        let done = unsafe { crate::os::decommit(at as *mut std::ffi::c_void, len) };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return;
        }
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(len as u64, Relaxed);
    }
}
