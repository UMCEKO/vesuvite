use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_gpu_abi::{
    BdaBuffer, BufferId, DxgiFormat, GlobalBuffers, INLINE_USER_DATA_CS, INLINE_USER_DATA_GFX,
    IndexBufferView, IndirectKind, MemoryKind, MemoryPool, PipelineId, Rect,
    StageRootTableHeader, VertexBufferView, Viewport,
};
use larp_shader::RootType;
use larp_shader::emit_spirv::RootDescKind;

use super::{IndexView, VertexView};
use crate::askwhy::{Ask, Who};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, Stage};

const BDA_CHUNK_BYTES: usize = 4 << 20;
const BDA_LOCAL_BYTES: usize = 64 << 10;
const ZERO_BUF_BYTES: u32 = 65536;
const EMPTY_ROOT_DESCS: usize = 64;
const DISPATCH_PART: u32 = 65535;
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

struct BdaChunk {
    buf: crate::host::OwnedBuffer,
    ptr: *mut u8,
    gpu: u64,
    len: usize,
    used: usize,
}

unsafe impl Send for BdaChunk {}

struct BdaChunks {
    current: Option<BdaChunk>,
    retired: std::collections::VecDeque<(u64, BdaChunk)>,
}

struct BdaArena {
    chunks: std::sync::Mutex<BdaChunks>,
    _zero_buf_id: BufferId,
    zero_buf: BdaBuffer,
    _sink_buf_id: BufferId,
    sink_va: u64,
    _empty_root_id: BufferId,
    empty_root_va: u64,
}

unsafe impl Send for BdaArena {}
unsafe impl Sync for BdaArena {}

static BDA_ARENA: OnceLock<Option<BdaArena>> = OnceLock::new();
static CMD_SIGS: OnceLock<std::sync::RwLock<crate::host::FastMap<(u32, u32), larp_gpu_abi::CmdSigHandle>>> =
    OnceLock::new();

impl BdaArena {
    fn get() -> Option<&'static Self> {
        BDA_ARENA.get_or_init(Self::create).as_ref()
    }

    fn make_chunk(len: usize) -> Option<BdaChunk> {
        let backend = crate::backend::backend()?;
        let raw = backend
            .create_buffer(MemoryKind::Upload, MemoryPool::Bind, len as u64, true, false)
            .ok()?;
        let Some(ptr) = backend.buffer_mapped_ptr(raw) else {
            backend.destroy_buffer(raw);
            return None;
        };
        let gpu = backend.buffer_gpu_address(raw);
        backend.set_buffer_debug_name(raw, "bda root/globals upload chunk");
        Some(BdaChunk { buf: crate::host::OwnedBuffer::new(raw), ptr, gpu, len, used: 0 })
    }

    fn create() -> Option<Self> {
        let backend = crate::backend::backend()?;
        let first = Self::make_chunk(BDA_CHUNK_BYTES)?;

        let zero_buf_id = backend
            .create_buffer(MemoryKind::Upload, MemoryPool::Bind, u64::from(ZERO_BUF_BYTES), true, false)
            .ok()?;
        let Some(zero_ptr) = backend.buffer_mapped_ptr(zero_buf_id) else {
            backend.destroy_buffer(zero_buf_id);
            return None;
        };
        unsafe { std::ptr::write_bytes(zero_ptr, 0, ZERO_BUF_BYTES as usize) };
        let zero_va = backend.buffer_gpu_address(zero_buf_id);
        backend.set_buffer_debug_name(zero_buf_id, "bda zero fallback buffer");
        let zero_buf = BdaBuffer { addr: zero_va, size_bytes: ZERO_BUF_BYTES, _pad: 0 };

        let sink_buf_id = match backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 64, true, false) {
            Ok(id) => id,
            Err(_) => {
                backend.destroy_buffer(zero_buf_id);
                return None;
            }
        };
        let Some(sink_ptr) = backend.buffer_mapped_ptr(sink_buf_id) else {
            backend.destroy_buffer(sink_buf_id);
            backend.destroy_buffer(zero_buf_id);
            return None;
        };
        unsafe { std::ptr::write_bytes(sink_ptr, 0, 64) };
        let sink_va = backend.buffer_gpu_address(sink_buf_id);
        backend.set_buffer_debug_name(sink_buf_id, "bda sink fallback buffer");

        let empty_bytes = size_of::<StageRootTableHeader>() + EMPTY_ROOT_DESCS * size_of::<BdaBuffer>();
        let empty_root_id = backend
            .create_buffer(MemoryKind::Upload, MemoryPool::Bind, empty_bytes as u64, true, false)
            .ok()?;
        let Some(empty_ptr) = backend.buffer_mapped_ptr(empty_root_id) else {
            backend.destroy_buffer(empty_root_id);
            return None;
        };
        let header = StageRootTableHeader {
            rtas_slots: [0; 4],
            instances: [zero_buf; 4],
            user_data: zero_buf,
        };
        unsafe {
            empty_ptr.cast::<StageRootTableHeader>().write(header);
            let descs = empty_ptr.add(size_of::<StageRootTableHeader>()).cast::<BdaBuffer>();
            for i in 0..EMPTY_ROOT_DESCS {
                descs.add(i).write(zero_buf);
            }
        }
        let empty_root_va = backend.buffer_gpu_address(empty_root_id);
        backend.set_buffer_debug_name(empty_root_id, "bda empty stage root table");

        Some(Self {
            chunks: std::sync::Mutex::new(BdaChunks {
                current: Some(first),
                retired: std::collections::VecDeque::new(),
            }),
            _zero_buf_id: zero_buf_id,
            zero_buf,
            _sink_buf_id: sink_buf_id,
            sink_va,
            _empty_root_id: empty_root_id,
            empty_root_va,
        })
    }

    fn alloc_bytes(&self, list: &HostList, len: usize) -> Option<(*mut u8, u64)> {
        let aligned = len.max(16).next_multiple_of(16);
        let mut guard = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        let need_new = guard.current.as_ref().is_none_or(|c| c.used + aligned > c.len);
        if need_new {
            if let Some(old) = guard.current.take() {
                let retire_at = crate::host::started().saturating_add(1);
                guard.retired.push_back((retire_at, old));
            }
            let done = crate::host::finished();
            let mut recycled = None;
            let n = guard.retired.len();
            for _ in 0..n {
                let Some((v, mut c)) = guard.retired.pop_front() else { break };
                if v <= done && c.buf.strong_count() == 1 && c.len >= aligned {
                    c.used = 0;
                    recycled = Some(c);
                    break;
                }
                guard.retired.push_back((v, c));
            }
            guard.current = match recycled {
                Some(c) => Some(c),
                None => Self::make_chunk(aligned.max(BDA_CHUNK_BYTES)),
            };
        }
        let chunk = guard.current.as_mut()?;
        let off = chunk.used;
        chunk.used += aligned;
        let ptr = unsafe { chunk.ptr.add(off) };
        let gpu = chunk.gpu + off as u64;
        let buf_key = chunk.buf.id().0.get() as usize;
        let buf_clone = if list.first_use(buf_key) { Some(chunk.buf.clone()) } else { None };
        drop(guard);
        if let Some(b) = buf_clone {
            list.hold(Box::new(b));
        }
        Some((ptr, gpu))
    }
}

struct BdaLocal {
    list_id: u64,
    ptr: *mut u8,
    gpu: u64,
    used: usize,
    cap: usize,
}

unsafe impl Send for BdaLocal {}

impl Default for BdaLocal {
    fn default() -> Self {
        Self { list_id: 0, ptr: std::ptr::null_mut(), gpu: 0, used: 0, cap: 0 }
    }
}

impl BdaLocal {
    fn clear(&mut self) {
        self.list_id = 0;
        self.ptr = std::ptr::null_mut();
        self.gpu = 0;
        self.used = 0;
        self.cap = 0;
    }

    fn alloc_bytes(&mut self, arena: &BdaArena, list: &HostList, len: usize) -> Option<(*mut u8, u64)> {
        let aligned = len.max(16).next_multiple_of(16);
        let list_id = list.id();
        if self.list_id == list_id && self.used.checked_add(aligned).is_some_and(|end| end <= self.cap) {
            let off = self.used;
            self.used += aligned;
            return Some((unsafe { self.ptr.add(off) }, self.gpu + off as u64));
        }
        if aligned > BDA_LOCAL_BYTES / 2 {
            return arena.alloc_bytes(list, aligned);
        }
        let (ptr, gpu) = arena.alloc_bytes(list, BDA_LOCAL_BYTES)?;
        self.list_id = list_id;
        self.ptr = ptr;
        self.gpu = gpu;
        self.used = aligned;
        self.cap = BDA_LOCAL_BYTES;
        Some((ptr, gpu))
    }

    fn write_val<T: Copy>(&mut self, arena: &BdaArena, list: &HostList, val: &T) -> Option<u64> {
        let _t = DumpTimer::start(&DUMP_BDA_WRITE_NS);
        let (ptr, gpu) = self.alloc_bytes(arena, list, size_of::<T>())?;
        unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(val).cast::<u8>(), ptr, size_of::<T>()) };
        Some(gpu)
    }

    fn write_u32_slice(&mut self, arena: &BdaArena, list: &HostList, words: &[u32]) -> Option<BdaBuffer> {
        let bytes = words.len() * 4;
        if bytes == 0 {
            return Some(arena.zero_buf);
        }
        let _t = DumpTimer::start(&DUMP_BDA_WRITE_NS);
        let (ptr, gpu) = self.alloc_bytes(arena, list, bytes)?;
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), ptr, bytes) };
        Some(BdaBuffer { addr: gpu, size_bytes: bytes as u32, _pad: 0 })
    }

    fn write_root_table(
        &mut self,
        arena: &BdaArena,
        list: &HostList,
        header: &StageRootTableHeader,
        descs: &[BdaBuffer],
    ) -> Option<u64> {
        let _t = DumpTimer::start(&DUMP_BDA_WRITE_NS);
        let hdr_bytes = size_of::<StageRootTableHeader>();
        let desc_bytes = descs.len() * size_of::<BdaBuffer>();
        let (ptr, gpu) = self.alloc_bytes(arena, list, hdr_bytes + desc_bytes)?;
        unsafe {
            std::ptr::copy_nonoverlapping(std::ptr::from_ref(header).cast::<u8>(), ptr, hdr_bytes);
            if desc_bytes > 0 {
                std::ptr::copy_nonoverlapping(
                    descs.as_ptr().cast::<u8>(),
                    ptr.add(hdr_bytes),
                    desc_bytes,
                );
            }
        }
        Some(gpu)
    }
}

static DUMP_BIND_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_BUILD_STAGE_TABLES_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_RESOLVE_CBV_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_CBV_PATH_A: AtomicU64 = AtomicU64::new(0);
static DUMP_CBV_PATH_B: AtomicU64 = AtomicU64::new(0);
static DUMP_CBV_PATH_C: AtomicU64 = AtomicU64::new(0);
static DUMP_MIRROR_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_MIRROR_CALLS: AtomicU64 = AtomicU64::new(0);
static DUMP_REFRESH_VIEW_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_REFRESH_CALLS: AtomicU64 = AtomicU64::new(0);
static DUMP_BDA_WRITE_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_HEAP_STRUCTURES_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_REFRESH_HEAP_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_MEMORY_READY_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_ROOT_DESCS_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_BACKEND_SETTERS_NS: AtomicU64 = AtomicU64::new(0);
static DUMP_TABLE_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static DUMP_TABLE_CACHE_MISSES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
#[repr(usize)]
enum DumpCount {
    MissNoKey,
    MissCold,
    MissShort,
    MissStale,
    ResolvedSlots,
    FastSlots,
    DynMakes,
    RefreshBuffer,
    RefreshTexture,
    RefreshPlaced,
    RefreshConstant,
}

static DUMP_COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

#[inline]
fn dump_count(dumping: bool, c: DumpCount, n: u64) {
    if dumping {
        DUMP_COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
    }
}

struct DumpTimer(Option<(std::time::Instant, &'static AtomicU64)>);

impl DumpTimer {
    #[inline]
    fn start(slot: &'static AtomicU64) -> Self {
        Self(crate::capture::is_dumping_now().then(|| (std::time::Instant::now(), slot)))
    }
}

impl Drop for DumpTimer {
    #[inline]
    fn drop(&mut self) {
        if let Some((t0, slot)) = self.0 {
            slot.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
}

#[inline]
fn mirror_timed(host: &crate::descriptor::host::HostHeap, slot: u32, h: u64) -> Option<crate::descriptor::View> {
    let _t = DumpTimer::start(&DUMP_MIRROR_NS);
    if _t.0.is_some() {
        DUMP_MIRROR_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    host.mirror_if_needed(slot, h)
}

pub(crate) fn reset_dump_cpu_stats() {
    DUMP_BIND_TOTAL_NS.store(0, Ordering::Relaxed);
    DUMP_BUILD_STAGE_TABLES_NS.store(0, Ordering::Relaxed);
    DUMP_RESOLVE_CBV_NS.store(0, Ordering::Relaxed);
    DUMP_CBV_PATH_A.store(0, Ordering::Relaxed);
    DUMP_CBV_PATH_B.store(0, Ordering::Relaxed);
    DUMP_CBV_PATH_C.store(0, Ordering::Relaxed);
    DUMP_MIRROR_NS.store(0, Ordering::Relaxed);
    DUMP_MIRROR_CALLS.store(0, Ordering::Relaxed);
    DUMP_REFRESH_VIEW_NS.store(0, Ordering::Relaxed);
    DUMP_REFRESH_CALLS.store(0, Ordering::Relaxed);
    DUMP_BDA_WRITE_NS.store(0, Ordering::Relaxed);
    DUMP_HEAP_STRUCTURES_NS.store(0, Ordering::Relaxed);
    DUMP_REFRESH_HEAP_NS.store(0, Ordering::Relaxed);
    DUMP_MEMORY_READY_NS.store(0, Ordering::Relaxed);
    DUMP_ROOT_DESCS_NS.store(0, Ordering::Relaxed);
    DUMP_BACKEND_SETTERS_NS.store(0, Ordering::Relaxed);
    DUMP_TABLE_CACHE_HITS.store(0, Ordering::Relaxed);
    DUMP_TABLE_CACHE_MISSES.store(0, Ordering::Relaxed);
    for c in &DUMP_COUNTS {
        c.store(0, Ordering::Relaxed);
    }
}

pub(crate) fn log_dump_cpu_stats(frame: u64) {
    let bind_ns = DUMP_BIND_TOTAL_NS.load(Ordering::Relaxed);
    let tables_ns = DUMP_BUILD_STAGE_TABLES_NS.load(Ordering::Relaxed);
    let cbv_ns = DUMP_RESOLVE_CBV_NS.load(Ordering::Relaxed);
    let cbv_path_a = DUMP_CBV_PATH_A.load(Ordering::Relaxed);
    let cbv_path_b = DUMP_CBV_PATH_B.load(Ordering::Relaxed);
    let cbv_path_c = DUMP_CBV_PATH_C.load(Ordering::Relaxed);
    let mirror_ns = DUMP_MIRROR_NS.load(Ordering::Relaxed);
    let mirror_calls = DUMP_MIRROR_CALLS.load(Ordering::Relaxed);
    let refresh_ns = DUMP_REFRESH_VIEW_NS.load(Ordering::Relaxed);
    let refresh_calls = DUMP_REFRESH_CALLS.load(Ordering::Relaxed);
    let bda_ns = DUMP_BDA_WRITE_NS.load(Ordering::Relaxed);
    let heap_struct_ns = DUMP_HEAP_STRUCTURES_NS.load(Ordering::Relaxed);
    let refresh_heap_ns = DUMP_REFRESH_HEAP_NS.load(Ordering::Relaxed);
    let memory_ready_ns = DUMP_MEMORY_READY_NS.load(Ordering::Relaxed);
    let root_descs_ns = DUMP_ROOT_DESCS_NS.load(Ordering::Relaxed);
    let backend_setters_ns = DUMP_BACKEND_SETTERS_NS.load(Ordering::Relaxed);
    let table_cache_hits = DUMP_TABLE_CACHE_HITS.load(Ordering::Relaxed);
    let table_cache_misses = DUMP_TABLE_CACHE_MISSES.load(Ordering::Relaxed);
    let n = |c: DumpCount| DUMP_COUNTS[c as usize].load(Ordering::Relaxed);
    tracing::info!(
        frame,
        bind_total_ms = format_args!("{:.3}", bind_ns as f64 / 1e6),
        build_stage_tables_ms = format_args!("{:.3}", tables_ns as f64 / 1e6),
        resolve_cbv_ms = format_args!("{:.3}", cbv_ns as f64 / 1e6),
        cbv_path_a,
        cbv_path_b,
        cbv_path_c,
        mirror_ms = format_args!("{:.3}", mirror_ns as f64 / 1e6),
        mirror_calls,
        refresh_view_ms = format_args!("{:.3}", refresh_ns as f64 / 1e6),
        refresh_calls,
        bda_write_ms = format_args!("{:.3}", bda_ns as f64 / 1e6),
        heap_structures_ms = format_args!("{:.3}", heap_struct_ns as f64 / 1e6),
        refresh_heap_ms = format_args!("{:.3}", refresh_heap_ns as f64 / 1e6),
        memory_ready_ms = format_args!("{:.3}", memory_ready_ns as f64 / 1e6),
        root_descs_ms = format_args!("{:.3}", root_descs_ns as f64 / 1e6),
        backend_setters_ms = format_args!("{:.3}", backend_setters_ns as f64 / 1e6),
        table_cache_hits,
        table_cache_misses,
        miss_no_key = n(DumpCount::MissNoKey),
        miss_cold = n(DumpCount::MissCold),
        miss_short = n(DumpCount::MissShort),
        miss_stale = n(DumpCount::MissStale),
        resolved_slots = n(DumpCount::ResolvedSlots),
        fast_slots = n(DumpCount::FastSlots),
        dyn_makes = n(DumpCount::DynMakes),
        refresh_buffer = n(DumpCount::RefreshBuffer),
        refresh_texture = n(DumpCount::RefreshTexture),
        refresh_placed = n(DumpCount::RefreshPlaced),
        refresh_constant = n(DumpCount::RefreshConstant),
        "draw: dumped frame CPU breakdown"
    );
}

static DRAWN: AtomicU64 = AtomicU64::new(0);
static DISPATCHED: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);

pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

pub(crate) fn take_frame() -> Vec<String> {
    Vec::new()
}

pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

pub(crate) fn quad_variant_translated(_first: bool, _stores: bool) {}
pub(crate) fn quad_variant_made(_stage: bool) {}
pub(crate) fn forget_heap(_host: &crate::descriptor::host::HostHeap) {}

#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(_frames: f64) {}

#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(_frames: f64) {}

struct RetireBuf(BufferId);

impl Drop for RetireBuf {
    fn drop(&mut self) {
        if let Some(h) = crate::host::host() {
            h.retire_buffer(self.0);
        }
    }
}

struct UploadBlock {
    start: u64,
    len: u64,
    copy: Option<(BufferId, u64)>,
}

#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    Table(u64),
    Constants(Vec<u32>),
    View(u64, u64),
}

const LINUX_MEMO_SLOTS: usize = 64;

#[derive(Default)]
struct LinuxMemo {
    slots: Vec<Option<(u64, u64, std::sync::Arc<crate::shadow::Shadow>)>>,
    filled: usize,
    seq: u64,
    frame: u64,
}

impl LinuxMemo {
    fn clear(&mut self) {
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
    }

    fn find(&mut self, address: u64, len: u64) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            return Some(fed);
        }
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        if seq != self.seq || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.frame = frame;
        }
        if self.slots.is_empty() {
            self.slots.resize_with(LINUX_MEMO_SLOTS, || None);
        }
        let h = (address ^ (address >> 17) ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let i = ((h >> 58) as usize) % LINUX_MEMO_SLOTS;
        if !matches!(&self.slots[i], Some((a, l, _)) if *a == address && *l == len) {
            let found = crate::shadow::find(address, len)?;
            if self.slots[i].is_none() {
                self.filled += 1;
            }
            self.slots[i] = Some((address, len, found));
        } else if let Some((_, _, shadow)) = &self.slots[i] {
            shadow.used_again();
        }
        self.slots[i].as_ref().map(|(_, _, shadow)| shadow)
    }
}

const SLOT_CHECK_HOST: u8 = 1 << 0;
const SLOT_KEEPS: u8 = 1 << 1;
const SLOT_RESOURCE_VIEW: u8 = 1 << 2;
const SLOT_BUFFER: u8 = 1 << 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedSlot {
    dst_slot: u32,
    record_key: u64,
    made_key: u64,
    addr_start: u64,
    addr_end: u64,
    flags: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ViewFacts {
    flags: u8,
    structure: bool,
    constant: bool,
    trivial_refresh: bool,
    addr_start: u64,
    addr_end: u64,
}

fn view_facts(view: &crate::descriptor::View) -> ViewFacts {
    use crate::descriptor::View;
    let mut flags = 0;
    if is_resource_view(view) {
        flags |= SLOT_RESOURCE_VIEW;
    }
    if view.is_buffer() {
        flags |= SLOT_BUFFER;
    }
    let trivial_refresh = matches!(
        view,
        View::Sampler(_)
            | View::ConsoleSampler(_)
            | View::Constant(0, _)
            | View::Constant(_, 0)
            | View::Shader(0, _)
            | View::Unordered(0, _, _)
    );
    let (addr_start, addr_end) = view_span(view);
    ViewFacts {
        flags,
        structure: crate::descriptor::structure_address(view).is_some(),
        constant: matches!(view, View::Constant(..)),
        trivial_refresh,
        addr_start,
        addr_end,
    }
}

fn cached_slot_from(f: &ViewFacts, dst_slot: u32, record_key: u64, made_key: u64, keeps: bool, check_host: bool) -> CachedSlot {
    let host = if check_host { SLOT_CHECK_HOST | if keeps { SLOT_KEEPS } else { 0 } } else { 0 };
    CachedSlot { dst_slot, record_key, made_key, addr_start: f.addr_start, addr_end: f.addr_end, flags: f.flags | host }
}

#[derive(Clone, Copy, Debug)]
struct BuiltTable {
    version: u64,
    words_start: u32,
    words_len: u32,
    slots_start: u32,
    slots_len: u32,
    built_seq: u64,
    built_ended: u64,
    built_opened: u64,
    has_resource_views: bool,
    has_addr_deps: bool,
    has_buffers: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CachedSamplerSlot {
    heap_ptr: usize,
    dst_slot: u32,
    record_key: u64,
    made_key: u64,
}

#[derive(Default)]
struct LastBind {
    valid: bool,
    list_id: u64,
    pipeline_id: Option<PipelineId>,
    heaps: [usize; 2],
    quad_bits: u32,
    group_base: u32,
    frame: u64,
    seq: u64,
    ended: u64,
    opened: u64,
    has_root_descs: bool,
    has_direct_buffers: bool,
    has_direct_resource_views: bool,
    has_direct_addr_deps: bool,
    table_keys: Vec<(TableCacheKey, u64)>,
    direct_view_slots: Vec<CachedSlot>,
    sampler_slots: Vec<CachedSamplerSlot>,
}

impl LastBind {
    fn invalidate(&mut self) {
        self.valid = false;
    }

    fn clear(&mut self) {
        self.valid = false;
        self.list_id = 0;
        self.pipeline_id = None;
        self.table_keys.clear();
        self.direct_view_slots.clear();
        self.sampler_slots.clear();
    }
}

#[inline]
fn record_key(handle: u64) -> u64 {
    if handle == 0 {
        return 0;
    }
    let [tag, i, generation] = crate::descriptor::read_record::<3>(handle);
    if tag == crate::descriptor::VIEW_TAG {
        (u64::from(generation) << 32) | u64::from(i)
    } else {
        0
    }
}

fn view_span(view: &crate::descriptor::View) -> (u64, u64) {
    use crate::descriptor::View;
    match view {
        View::Constant(addr, size) if *addr >= 0x10000 && *size > 0 => {
            (*addr, addr.saturating_add(u64::from(*size)))
        }
        View::Placed(_, resource, desc) if resource[0] != 1 => {
            let addr = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
            if addr != 0 { (addr, addr.saturating_add(1)) } else { (0, 0) }
        }
        _ => match crate::descriptor::host::buffer_range(view) {
            Some((addr, len)) if addr != 0 => (addr, addr.saturating_add(len.max(1))),
            _ => (0, 0),
        },
    }
}

fn is_resource_view(view: &crate::descriptor::View) -> bool {
    use crate::descriptor::View;
    matches!(view, View::Shader(r, _) if *r != 0)
        || matches!(view, View::Unordered(r, c, _) if *r != 0 || *c != 0)
}

fn validate_cached_slot(
    cs: &CachedSlot,
    built_seq: u64,
    check_ended: bool,
    check_seq: bool,
    handle_of: &mut impl FnMut(u32) -> Option<u64>,
    host_slot: &mut impl FnMut(u32) -> Option<(u64, bool)>,
) -> bool {
    let Some(h) = handle_of(cs.dst_slot) else {
        return false;
    };
    if record_key(h) != cs.record_key
        || (check_ended && (cs.flags & SLOT_RESOURCE_VIEW) != 0 && !crate::descriptor::key_alive(cs.record_key))
    {
        return false;
    }
    if (cs.flags & SLOT_CHECK_HOST) != 0 {
        let expected_keeps = (cs.flags & SLOT_KEEPS) != 0;
        let Some((cur_made, cur_keeps)) = host_slot(cs.dst_slot) else {
            return false;
        };
        if cur_made != cs.made_key || cur_keeps != expected_keeps {
            return false;
        }
    }
    if check_seq
        && cs.addr_end > cs.addr_start
        && crate::descriptor::stage::met_since(built_seq, (cs.addr_start, cs.addr_end))
    {
        return false;
    }
    true
}

fn validate_slots(
    slots: &[CachedSlot],
    built_seq: u64,
    check_ended: bool,
    check_seq: bool,
    mut handle_of: impl FnMut(u32) -> Option<u64>,
    mut host_slot: impl FnMut(u32) -> Option<(u64, bool)>,
) -> bool {
    // One change-log lookup over the hull; a miss there is a miss for every slot's span (the log's overflow answer does not depend on the range).
    let check_seq = check_seq && span_hull(slots).is_some_and(|hull| crate::descriptor::stage::met_since(built_seq, hull));
    slots.iter().all(|cs| validate_cached_slot(cs, built_seq, check_ended, check_seq, &mut handle_of, &mut host_slot))
}

fn span_hull(slots: &[CachedSlot]) -> Option<(u64, u64)> {
    slots
        .iter()
        .filter(|cs| cs.addr_end > cs.addr_start)
        .fold(None, |hull, cs| match hull {
            None => Some((cs.addr_start, cs.addr_end)),
            Some((lo, hi)) => Some((lo.min(cs.addr_start), hi.max(cs.addr_end))),
        })
}

fn validate_built_table_with(
    slots: &[CachedSlot],
    entry: &mut BuiltTable,
    seq: u64,
    ended: u64,
    opened: u64,
    handle_of: impl FnMut(u32) -> Option<u64>,
    host_slot: impl FnMut(u32) -> Option<(u64, bool)>,
) -> bool {
    if opened != entry.built_opened && entry.has_buffers {
        return false;
    }
    let check_ended = ended != entry.built_ended && entry.has_resource_views;
    let check_seq = seq != entry.built_seq && entry.has_addr_deps;
    let start = entry.slots_start as usize;
    let end = start + entry.slots_len as usize;
    let Some(slice) = slots.get(start..end) else {
        return false;
    };
    if !validate_slots(slice, entry.built_seq, check_ended, check_seq, handle_of, host_slot) {
        return false;
    }
    entry.built_seq = seq;
    entry.built_ended = ended;
    entry.built_opened = opened;
    true
}

#[inline]
fn probe_pbr_enabled() -> bool {
    static PROBE_PBR_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROBE_PBR_ENABLED.get_or_init(|| std::env::var("LARP_PROBE_PBR").is_ok_and(|v| v == "1"))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TableCacheKey {
    heap_key: usize,
    first: u32,
    stores: bool,
    allow_heap_inline: bool,
    described_key: u64,
    write_seq: u64,
}

#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    heaps: [usize; 2],
    graphics_roots: Vec<Root>,
    compute_roots: Vec<Root>,
    vertex_buffers: Vec<Option<VertexView>>,
    index_buffer: Option<IndexView>,
    targets: Vec<u64>,
    depth: u64,
    target_views: Vec<(larp_gpu_abi::ImageId, larp_gpu_abi::RtvDesc)>,
    depth_view: Option<(larp_gpu_abi::ImageId, larp_gpu_abi::DsvDesc)>,
    target_resources: Vec<usize>,
    depth_resource: usize,
    depth_state: u32,
    targets_noted: bool,
    topology: u32,
    quad_mask: Option<u64>,
    viewports: Vec<Viewport>,
    scissors: Vec<Rect>,
    blend_factor: Option<[f32; 4]>,
    stencil_ref: Option<u32>,
    depth_bounds: Option<(f32, f32)>,
    bound_pipeline: [Option<PipelineId>; 2],
    bound_heaps: bool,
    overflow_slots: crate::host::FastMap<(usize, u32, u64), u32>,
    half_twin_slots: crate::host::FastMap<(usize, u32, u64), u32>,
    cbv_slots: crate::host::FastMap<(usize, u64, u32), u32>,
    tlas_slots: crate::host::FastMap<(usize, u64), u32>,
    seen_refresh_ro: crate::host::FastSet<u64>,
    seen_refresh_rw: crate::host::FastSet<u64>,
    seen_refresh_list_id: u64,
    seen_refresh_seq: u64,
    built_tables: crate::host::FastMap<TableCacheKey, BuiltTable>,
    view_facts: crate::host::FastMap<u64, ViewFacts>,
    next_table_version: u64,
    built_table_words: Vec<u32>,
    built_table_slots: Vec<CachedSlot>,
    fill_gen: u64,
    table_fill_gens: crate::host::FastMap<u64, u64>,
    failed_mirrors: crate::host::FastSet<(usize, u32, u64)>,
    bda_local: BdaLocal,
    table_described: [Vec<(u64, crate::tablefill::Described)>; 2],
    memo: LinuxMemo,
    last_bind: [LastBind; 2],
    vb_bound: Option<(u64, u64, u64, u64)>,
    ib_bound: Option<(u64, u64, u64, u64)>,
    vb_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    ib_shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    cmd_sigs: Vec<((u32, u32), larp_gpu_abi::CmdSigHandle)>,
    scratch_table_words: Vec<u32>,
    scratch_tf_entries: Vec<u32>,
    scratch_cached_slots: Vec<CachedSlot>,
    scratch_seen_k: Vec<u32>,
    scratch_addresses: Vec<u64>,
    scratch_constants: Vec<u32>,
    scratch_ud: Vec<u32>,
    scratch_descs: Vec<BdaBuffer>,
    scratch_vb_views: Vec<VertexBufferView>,
    scratch_stage_made: Vec<Vec<(u8, u32)>>,
    scratch_heap_shadows: Vec<(std::sync::Arc<crate::shadow::Shadow>, bool)>,
    upload_blocks: Vec<UploadBlock>,
    group_base: u32,
}

impl Drop for State {
    fn drop(&mut self) {
        self.tables_done();
    }
}

impl State {
    pub(crate) fn current_pipeline(&self) -> usize {
        self.pipeline
    }

}

mod state;
#[allow(unused_imports)]
pub use state::*;

mod words;
#[allow(unused_imports)]
pub use words::*;

mod refresh;
#[allow(unused_imports)]
pub use refresh::*;

mod tables;
#[allow(unused_imports)]
pub use tables::*;

mod bind;
#[allow(unused_imports)]
pub use bind::*;

mod prepare;
#[allow(unused_imports)]
pub use prepare::*;

mod draw;
#[allow(unused_imports)]
pub use draw::*;

mod depth;
#[allow(unused_imports)]
pub use depth::*;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod validate_tests;
