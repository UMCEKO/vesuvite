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

const SMAPS_EVERY_MS: u64 = 30_000;
static SMAPS_DUE: AtomicU64 = AtomicU64::new(0);
static SMAPS_WALKING: AtomicBool = AtomicBool::new(false);
static LAST_MAP: Mutex<Option<MemoryMap>> = Mutex::new(None);

/// Takes the slot's tick when `now` has reached it, moving it `every` on; the previous due time (0 before the first tick).
fn claim(slot: &AtomicU64, now: u64, every: u64) -> Option<u64> {
    let due = slot.load(Ordering::Relaxed);
    if now < due {
        return None;
    }
    slot.compare_exchange(due, now + every, Ordering::Relaxed, Ordering::Relaxed).ok()
}

pub(super) fn memory_lines() {
    MEMORY_LINES[1].fetch_add(1, Ordering::Relaxed);
    let now = crate::host::now_ms();
    if !claim(&MEMORY_LINES[0], now, MEMORY_LINES_EVERY_MS).is_some_and(|due| due != 0) {
        return;
    }
    let frames = MEMORY_LINES[1].swap(0, Ordering::Relaxed).max(1) as f64;
    crate::hostmem::second();
    crate::pager::line(frames);
    crate::mips::line(frames);
    crate::shadow::memory_line();
    #[cfg(feature = "diagnostics")]
    crate::copystat::log(frames);
    l0_memory(now);
}

/// Process and subsystem memory at info level, so release logs say where the resident set lies.
fn l0_memory(now: u64) {
    if claim(&SMAPS_DUE, now, SMAPS_EVERY_MS).is_some() {
        spawn_smaps_scan();
    }
    let status = read_status_rss();
    let map = *LAST_MAP.lock().unwrap_or_else(|e| e.into_inner());
    tracing::info!("{}", format_summary(&status, map.as_ref(), &read_counters()));
}

/// The scan holds the address space's lock and reads megabytes, so it runs off the present thread.
fn spawn_smaps_scan() {
    if SMAPS_WALKING.swap(true, Ordering::Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-l0-smaps".into()).spawn(|| {
        if let Some(map) = read_memory_map() {
            *LAST_MAP.lock().unwrap_or_else(|e| e.into_inner()) = Some(map);
            tracing::info!("{}", format_smaps(&map));
        }
        SMAPS_WALKING.store(false, Ordering::Relaxed);
    });
    if spawned.is_err() {
        SMAPS_WALKING.store(false, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MapKind {
    XmemPhys,
    TitleVa,
    GpuDriver,
    AnonHeap,
    Other,
}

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

fn is_nvidia(path: &str) -> bool {
    path.as_bytes().windows(6).any(|w| w.eq_ignore_ascii_case(b"nvidia"))
}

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

fn kb_field(line: &str, key: &str) -> Option<u64> {
    let value = line.strip_prefix(key)?.trim_start().strip_suffix("kB")?.trim();
    value.parse::<u64>().ok().map(|kb| kb.saturating_mul(1024))
}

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

/// The kernel's resident-set account from `/proc/self/status`, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StatusRss {
    rss: u64,
    anon: u64,
    file: u64,
    shmem: u64,
    swap: u64,
}

/// From `/proc/self/status` alone, so the present thread never walks page tables under `mmap_lock`.
fn parse_status_rss(status: &str) -> StatusRss {
    let [rss, anon, file, shmem, swap] = parse_keys(status, ["VmRSS:", "RssAnon:", "RssFile:", "RssShmem:", "VmSwap:"]);
    StatusRss { rss, anon, file, shmem, swap }
}

fn read_status_rss() -> StatusRss {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    parse_status_rss(&status)
}

/// Resident and proportional bytes of the mappings by kind; `nvidia` overlaps the kind buckets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SmapsTotals {
    pss: u64,
    xmem_phys: u64,
    title_va: u64,
    gpu_driver: u64,
    nvidia: u64,
    anon_heap: u64,
    other: u64,
    mappings: u64,
}

fn parse_smaps(text: &str) -> SmapsTotals {
    let mut totals = SmapsTotals::default();
    let mut current: Option<(MapKind, bool)> = None;
    for line in text.lines() {
        if let Some((start, path)) = smaps_header(line) {
            totals.mappings += 1;
            current = Some((map_kind(start, path), is_nvidia(path)));
        } else if let Some((kind, nvidia)) = current {
            if let Some(rss) = kb_field(line, "Rss:") {
                let slot = match kind {
                    MapKind::XmemPhys => &mut totals.xmem_phys,
                    MapKind::TitleVa => &mut totals.title_va,
                    MapKind::GpuDriver => &mut totals.gpu_driver,
                    MapKind::AnonHeap => &mut totals.anon_heap,
                    MapKind::Other => &mut totals.other,
                };
                *slot = slot.saturating_add(rss);
                if nvidia {
                    totals.nvidia = totals.nvidia.saturating_add(rss);
                }
            } else if let Some(pss) = kb_field(line, "Pss:") {
                totals.pss = totals.pss.saturating_add(pss);
            }
        }
    }
    totals
}

/// The full scan: the process's account and its mappings' resident bytes by kind.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MemoryMap {
    process: StatusRss,
    smaps: SmapsTotals,
    elapsed_ms: f64,
}

fn read_memory_map() -> Option<MemoryMap> {
    let started = Instant::now();
    let text = std::fs::read_to_string("/proc/self/smaps").ok()?;
    let smaps = parse_smaps(&text);
    drop(text);
    Some(MemoryMap { process: read_status_rss(), smaps, elapsed_ms: started.elapsed().as_secs_f64() * 1000.0 })
}

/// What the subsystems' always-built counters say, in bytes unless a count.
#[derive(Clone, Copy, Debug, Default)]
struct Counters {
    card: u64,
    pc: u64,
    streamed_card: u64,
    streamed_pc: u64,
    streamed_free: u64,
    vram: Option<[u64; 3]>,
    mips: [u64; 2],
    owned: [u64; 3],
    taken: [u64; 2],
    uploaded: [u64; 2],
    held: [u64; 6],
    placed_textures: u64,
    kept: [u64; 4],
}

fn read_counters() -> Counters {
    use crate::hostmem::{Place, Pool};
    let account = crate::hostmem::now();
    let streamed = &account.pools[Pool::Streamed as usize];
    Counters {
        card: account.total(Place::Card),
        pc: account.total(Place::Pc),
        streamed_card: streamed[Place::Card as usize],
        streamed_pc: streamed[Place::Pc as usize],
        streamed_free: account.streamed_free,
        vram: crate::backend::backend()
            .and_then(|b| b.video_memory_info())
            .map(|v| [v.local_usage, v.local_budget, v.non_local_usage]),
        mips: [crate::mips::kept_bytes(), crate::mips::given_up_bytes()],
        owned: crate::shadow::owned_copies(),
        taken: crate::shadow::taken_copies(),
        uploaded: crate::shadow::uploaded_copies(),
        held: crate::memory::held(),
        placed_textures: crate::resource::placed_textures(),
        kept: crate::pipeline::kept(),
    }
}

fn mb(bytes: u64) -> u64 {
    bytes >> 20
}

fn format_summary(p: &StatusRss, map: Option<&MemoryMap>, c: &Counters) -> String {
    let scanned = |pick: fn(&SmapsTotals) -> u64| map.map_or_else(|| "pending".to_owned(), |m| mb(pick(&m.smaps)).to_string());
    let vram = c.vram.map_or_else(
        || "vram_mb=n/a".to_owned(),
        |[usage, budget, non_local]| format!("vram_mb={} vram_budget_mb={} non_local_mb={}", mb(usage), mb(budget), mb(non_local)),
    );
    format!(
        "l0_memory: rss_mb={} pss_mb={} anon_mb={} shmem_mb={} file_mb={} swap_mb={} nvidia_mb={} \
         hostmem[card_mb={} pc_mb={} streamed_card_mb={} streamed_pc_mb={} streamed_free_mb={} {}] \
         pager[streamed_card_mb={} streamed_pc_mb={} streamed_free_mb={} xmem_phys_mb={} title_va_mb={}] \
         mips[kept_mb={} given_up_mb={}] \
         shadow[owned={}/{}mb windows={} taken={}/{}mb uploaded={}/{}mb numbered={}/{}mb idle={}/{}mb orphans={}/{}mb placed_tex={}] \
         pipelines[containers={}/{}mb translations={}/{}mb]",
        mb(p.rss),
        scanned(|s| s.pss),
        mb(p.anon),
        mb(p.shmem),
        mb(p.file),
        mb(p.swap),
        scanned(|s| s.nvidia),
        mb(c.card),
        mb(c.pc),
        mb(c.streamed_card),
        mb(c.streamed_pc),
        mb(c.streamed_free),
        vram,
        mb(c.streamed_card),
        mb(c.streamed_pc),
        mb(c.streamed_free),
        scanned(|s| s.xmem_phys),
        scanned(|s| s.title_va),
        mb(c.mips[0]),
        mb(c.mips[1]),
        c.owned[0],
        mb(c.owned[1]),
        c.owned[2],
        c.taken[0],
        mb(c.taken[1]),
        c.uploaded[0],
        mb(c.uploaded[1]),
        c.held[0],
        mb(c.held[1]),
        c.held[2],
        mb(c.held[3]),
        c.held[4],
        mb(c.held[5]),
        c.placed_textures,
        c.kept[0],
        mb(c.kept[1]),
        c.kept[2],
        mb(c.kept[3]),
    )
}

fn format_smaps(m: &MemoryMap) -> String {
    let s = &m.smaps;
    format!(
        "l0_smaps: {} mappings in {:.0} ms: rss_mb={} pss_mb={} anon_mb={} shmem_mb={} file_mb={} swap_mb={} \
         xmem_phys_mb={} title_va_mb={} gpu_driver_mb={} nvidia_mb={} anon_heap_mb={} other_mb={}",
        s.mappings,
        m.elapsed_ms,
        mb(m.process.rss),
        mb(s.pss),
        mb(m.process.anon),
        mb(m.process.shmem),
        mb(m.process.file),
        mb(m.process.swap),
        mb(s.xmem_phys),
        mb(s.title_va),
        mb(s.gpu_driver),
        mb(s.nvidia),
        mb(s.anon_heap),
        mb(s.other),
    )
}

#[cfg(test)]
mod l0_tests {
    use super::*;

    #[test]
    fn claim_arms_the_first_memory_tick_then_fires_every_period() {
        let slot = AtomicU64::new(0);
        let fires = |now: u64| claim(&slot, now, MEMORY_LINES_EVERY_MS).is_some_and(|due| due != 0);
        assert!(!fires(500), "the first call only arms the timer");
        assert!(!fires(10_499));
        assert!(fires(10_500));
        assert!(!fires(10_501));
        assert!(fires(20_500));
    }

    #[test]
    fn smaps_claim_fires_on_the_first_tick_then_every_thirty_seconds() {
        let slot = AtomicU64::new(0);
        assert_eq!(claim(&slot, 10_000, SMAPS_EVERY_MS), Some(0));
        assert_eq!(claim(&slot, 20_000, SMAPS_EVERY_MS), None);
        assert_eq!(claim(&slot, 39_999, SMAPS_EVERY_MS), None);
        assert_eq!(claim(&slot, 40_000, SMAPS_EVERY_MS), Some(40_000));
        assert_eq!(claim(&slot, 50_000, SMAPS_EVERY_MS), None);
    }

    #[test]
    fn map_kind_orders_memfd_and_devices_before_title_addresses() {
        assert_eq!(map_kind(0x1000_0000, "/memfd:xmem-phys (deleted)"), MapKind::XmemPhys);
        assert_eq!(map_kind(0x1000_0000, "/memfd:larp_xmem (deleted)"), MapKind::XmemPhys);
        assert_eq!(map_kind(0x1000_0000, "/dev/nvidia0"), MapKind::GpuDriver);
        assert_eq!(map_kind(0x7f00_0000_0000, "/dev/dri/renderD128"), MapKind::GpuDriver);
        assert_eq!(map_kind(0x1000_0000, ""), MapKind::TitleVa);
        assert_eq!(map_kind(1 << 40, ""), MapKind::AnonHeap);
        assert_eq!(map_kind(1 << 40, "[heap]"), MapKind::AnonHeap);
        assert_eq!(map_kind(1 << 40, "/usr/lib/libc.so.6"), MapKind::Other);
    }

    #[test]
    fn is_nvidia_matches_paths_in_any_case() {
        assert!(is_nvidia("/dev/nvidiactl"));
        assert!(is_nvidia("/usr/lib/x86_64-linux-gnu/libnvidia-glcore.so.570"));
        assert!(is_nvidia("/usr/lib/libNVIDIA-ml.so"));
        assert!(is_nvidia("/dev/nvidia-uvm"));
        assert!(!is_nvidia("/usr/lib/libc.so.6"));
        assert!(!is_nvidia(""));
    }

    #[test]
    fn parse_smaps_sums_resident_bytes_by_kind_and_nvidia() {
        let text = "\
7f0000000000-7f0000100000 rw-s 00000000 00:01 123 /memfd:xmem-phys (deleted)
Size:               1024 kB
Rss:                 512 kB
Pss:                 500 kB
7f0000200000-7f0000300000 rw-s 00000000 00:01 124 /memfd:xmem-phys (deleted)
Size:               1024 kB
Rss:                 256 kB
Pss:                 200 kB
10000000-10100000 rw-p 00000000 00:00 0
Size:               1024 kB
Rss:                 100 kB
Pss:                 100 kB
7f1000000000-7f1000001000 rw-p 00000000 00:00 0 [heap]
Size:                  4 kB
Rss:                   4 kB
Pss:                   4 kB
7f2000000000-7f2000001000 r--p 00000000 08:01 9 /usr/lib/libc.so.6
Rss:                   4 kB
Pss:                   2 kB
7f2100000000-7f2100002000 r-xp 00000000 08:01 10 /usr/lib/libnvidia-glcore.so.570
Rss:                  16 kB
Pss:                   8 kB
7f3000000000-7f3000001000 rw-s 00000000 00:05 9 /dev/nvidiactl
Rss:                   8 kB
Pss:                   8 kB
VmFlags: rd wr
";
        assert_eq!(
            parse_smaps(text),
            SmapsTotals {
                pss: 822 << 10,
                xmem_phys: 768 << 10,
                title_va: 100 << 10,
                gpu_driver: 8 << 10,
                nvidia: 24 << 10,
                anon_heap: 4 << 10,
                other: 20 << 10,
                mappings: 7,
            }
        );
        assert_eq!(parse_smaps(""), SmapsTotals::default());
        assert_eq!(parse_smaps("Rss: 100 kB\nPss: 50 kB\nnonsense\n"), SmapsTotals::default());
    }

    #[test]
    fn parse_status_rss_reads_proc_status() {
        let status = "Name:\tlarp\nVmRSS:\t   900 kB\nRssAnon:\t    1832 kB\nRssFile:\t     100 kB\nRssShmem:\t       8 kB\nVmSwap:\t       5 kB\n";
        assert_eq!(
            parse_status_rss(status),
            StatusRss { rss: 900 << 10, anon: 1832 << 10, file: 100 << 10, shmem: 8 << 10, swap: 5 << 10 }
        );
        assert_eq!(parse_status_rss(""), StatusRss::default());
    }

    #[test]
    fn summary_line_names_every_attribution_group() {
        let process = StatusRss { rss: 13_700 << 20, anon: 6_000 << 20, file: 500 << 20, shmem: 7_000 << 20, swap: 0 };
        let map = MemoryMap {
            process,
            smaps: SmapsTotals { pss: 13_600 << 20, nvidia: 900 << 20, xmem_phys: 6_200 << 20, title_va: 100 << 20, ..SmapsTotals::default() },
            elapsed_ms: 12.0,
        };
        let counters = Counters { card: 4_000 << 20, vram: Some([5_000 << 20, 8_000 << 20, 300 << 20]), ..Counters::default() };
        let line = format_summary(&process, Some(&map), &counters);
        for key in [
            "l0_memory:", "rss_mb=13700", "pss_mb=13600", "anon_mb=6000", "shmem_mb=7000", "file_mb=500", "nvidia_mb=900",
            "hostmem[card_mb=4000", "vram_mb=5000", "vram_budget_mb=8000", "non_local_mb=300", "pager[", "xmem_phys_mb=6200",
            "title_va_mb=100", "mips[", "shadow[", "pipelines[",
        ] {
            assert!(line.contains(key), "{key} missing from {line}");
        }
        let pending = format_summary(&process, None, &Counters::default());
        assert!(
            pending.contains("pss_mb=pending") && pending.contains("nvidia_mb=pending") && pending.contains("vram_mb=n/a"),
            "{pending}"
        );
        let smaps = format_smaps(&map);
        assert!(
            smaps.starts_with("l0_smaps:") && smaps.contains("pss_mb=13600") && smaps.contains("nvidia_mb=900") && smaps.contains("gpu_driver_mb=0"),
            "{smaps}"
        );
    }
}
