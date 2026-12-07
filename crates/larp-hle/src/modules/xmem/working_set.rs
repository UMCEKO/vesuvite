use super::*;

/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// The title's budget and what it uses (see below). No tools memory: a
/// retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "win64" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    let (gpu_optimal, standard) = larp_gpu::console::current().title_memory();
    // "Used" was all the process has committed, the layer's own memory and
    // the card's included (27 GB in one run's gameplay against a limit of
    // 13.5 GB): a title that budgets its streaming from these two figures
    // believes it is far over its limit. The title's own memory
    // ([`title_used`]) is told with `LARP_TITLE_MEMORY=title`, and then
    // both are logged, to compare.
    // What the title is told, logged at the first asking and at every 1,024th.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    let logged = asked.is_multiple_of(1024);
    // The title's own figure only when it is told it: nothing of it is
    // recorded otherwise ([`tracking`]).
    let title = report_title_memory();
    let own = title.then(title_used).flatten();
    let process = crate::os::mem::process_commit_bytes();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        title_used: told(own, process, title),
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    if logged {
        tracing::info!(
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            told_mb = stats.title_used >> 20,
            title_mb = ?own.map(|own| own >> 20),
            process_mb = process >> 20,
            "title memory: the title asked how much it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "win64" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::debug!(kind, size, "XMemTransferMemory: called");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = larp_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}
