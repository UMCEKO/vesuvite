#[allow(unused_imports)]
use super::*;

pub(super) static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_EXEC_PREP_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_EXEC_SUBMIT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_SYNC_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_BACKS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_MAPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_CAP: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_SYNC_OTHER: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_LATE_MET_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_RESET_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_IDLE_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_IDLE_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_PRESENT_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_REAP_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_EXEC_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_WAIT_HAZARD_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_HAZARD_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static PROF_LATE_SIGNALS: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_COPY_SEND_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_COPY_SEND_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_SMALL_SEND_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_SMALL_SEND_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_SYNC_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_SYNC_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_FETCH_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_CARD_FETCH_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_READBACK_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_READBACK_CNT: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_DEDUPED: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_COALESCED: AtomicU64 = AtomicU64::new(0);
pub(super) static COPY_STAT_WAW_BARRIERS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn vk_stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_VK_STATS").ok().is_some_and(|v| {
            let t = v.trim();
            t == "1" || t.eq_ignore_ascii_case("true")
        })
    })
}

pub(crate) fn breadcrumbs_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_VK_BREADCRUMBS").is_ok_and(|v| v == "1"))
}

pub(super) fn footprint_bytes(fp: &PlacedSubresourceFootprint) -> u64 {
    u64::from(fp.footprint.row_pitch)
        .saturating_mul(u64::from(fp.footprint.height))
        .saturating_mul(u64::from(fp.footprint.depth.max(1)))
}

pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

#[derive(Debug)]
pub(super) struct BufferGuard(pub(super) BufferId);

impl Drop for BufferGuard {
    fn drop(&mut self) {
        if let Some(h) = host() {
            h.retire_buffer(self.0);
        } else if let Some(b) = crate::backend::backend() {
            b.destroy_buffer(self.0);
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct OwnedBuffer(pub(super) Arc<BufferGuard>);

impl PartialEq for OwnedBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for OwnedBuffer {}

impl OwnedBuffer {
    pub(crate) fn new(id: BufferId) -> Self {
        Self(Arc::new(BufferGuard(id)))
    }

    pub(crate) fn id(&self) -> BufferId {
        self.0.0
    }

    pub(crate) fn strong_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }
}

pub(super) static BUFFER_REFS: OnceLock<Mutex<FastMap<BufferId, u32>>> = OnceLock::new();

pub(crate) fn ref_buffer(id: BufferId) {
    let mut map = BUFFER_REFS.get_or_init(|| Mutex::new(FastMap::default())).lock().unwrap_or_else(|e| e.into_inner());
    *map.entry(id).or_insert(0) += 1;
}

pub(crate) fn unref_buffer(id: BufferId) {
    let Some(m) = BUFFER_REFS.get() else { return };
    let mut map = m.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = map.get_mut(&id) {
        *c = c.saturating_sub(1);
        if *c == 0 {
            map.remove(&id);
        }
    }
}

pub(crate) fn references(buffer: &BufferId) -> u32 {
    let extra = BUFFER_REFS
        .get()
        .and_then(|m| m.lock().unwrap_or_else(|e| e.into_inner()).get(buffer).copied())
        .unwrap_or(0);
    1 + extra
}

pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

pub(crate) const STAMPS: u32 = 4096;
pub(crate) const KEEP_BYTES: usize = 256 << 10;
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;
pub(super) const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

pub(super) fn read_rss_mb() -> f64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/statm") else {
        return 0.0;
    };
    let pages = s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    (pages as f64) * 4096.0 / (1024.0 * 1024.0)
}
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

pub(crate) static PREPARING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) static MADE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
pub(crate) static ALIVE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) static LISTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) static SCRATCH_ON_CARD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) static STARTED: AtomicU64 = AtomicU64::new(0);
pub(super) static FINISHED: AtomicU64 = AtomicU64::new(0);
pub(super) static NEXT_ID: AtomicU64 = AtomicU64::new(1);
pub(super) static TICK: AtomicU64 = AtomicU64::new(0);
pub(super) static START_TIME: OnceLock<Instant> = OnceLock::new();
pub(super) static FAILURE_HOOK: OnceLock<fn(&str) -> !> = OnceLock::new();
pub(super) static REPORT_HOOK: OnceLock<fn()> = OnceLock::new();
pub(super) static EVERY_REPORT_HOOK: OnceLock<fn()> = OnceLock::new();
pub(super) static FRAME_THREAD_HOOK: OnceLock<fn()> = OnceLock::new();
pub(super) static TRAIL: Mutex<VecDeque<(u64, u32, String)>> = Mutex::new(VecDeque::new());

const MEMORY_LINES_EVERY_MS: u64 = 10_000;
pub(super) static MEMORY_LINES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn memory_lines() {
    MEMORY_LINES[1].fetch_add(1, Ordering::Relaxed);
    let now = crate::host::now_ms();
    let due = MEMORY_LINES[0].load(Ordering::Relaxed);
    if now < due {
        return;
    }
    if MEMORY_LINES[0]
        .compare_exchange(due, now + MEMORY_LINES_EVERY_MS, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
        || due == 0
    {
        return;
    }
    let frames = MEMORY_LINES[1].swap(0, Ordering::Relaxed).max(1) as f64;
    crate::hostmem::second();
    crate::pager::line(frames);
    crate::mips::line(frames);
    crate::shadow::memory_line();
    #[cfg(feature = "diagnostics")]
    crate::copystat::log(frames);
}
