use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use larp_gpu_abi::{
    AccelStructBuild, AccelStructBuildFlags, AccelStructCopyMode, AccelStructHandle, AccelStructInputs, AccelStructLevel,
    BarrierAccess, BarrierSync, BufferId, CmdListHandle, DescHeapHandle, DxgiFormat, GlobalBarrier, MemoryKind,
    MemoryPool, QueueKind, RtInstancesPassDesc, RtTriangleGeometry, RtTrianglesPassDesc,
};

use super::POSITION_COUNTS_AT;
use crate::askwhy::{Ask, Who};
use crate::host::{HostList, OwnedBuffer};

const POOL_MB: u64 = 512;
const POSITION_COUNTS: u32 = 16;
const COUNTS_DWORDS: u32 = POSITION_COUNTS_AT + POSITION_COUNTS;
const MOST_GEOMETRIES: u32 = 4096;
const ALLOW_UPDATE: u32 = AccelStructBuildFlags::ALLOW_UPDATE.0;
const ALLOW_COMPACTION: u32 = AccelStructBuildFlags::ALLOW_COMPACTION.0;
const PERFORM_UPDATE: u32 = AccelStructBuildFlags::PERFORM_UPDATE.0;

fn trace_ops() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_TRACE_OPS").is_ok_and(|v| v == "1"))
}

fn emit_barrier(
    backend: &dyn larp_gpu_abi::HostBackend,
    list: CmdListHandle,
    src_sync: u32,
    src_access: u32,
    dst_sync: u32,
    dst_access: u32,
) {
    let barrier = GlobalBarrier { sync: [src_sync, dst_sync], access: [src_access, dst_access] };
    backend.cmd_barrier(list, &[barrier], &[], &[]);
}

fn pool_bytes() -> u64 {
    let mb = std::env::var("LARP_RT_POSITIONS_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(POOL_MB);
    mb << 20
}

struct Ready {
    empty: AccelStructHandle,
    empty_buf: BufferId,
    empty_gpu: u64,
    counts_buf: BufferId,
    counts_gpu: u64,
    pool_buf: BufferId,
    pool_gpu: u64,
    pool_size: u64,
}

static READY: OnceLock<Option<Ready>> = OnceLock::new();

fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_none() {
                tracing::warn!("host ray tracing: off on HostBackend");
            }
            r
        })
        .as_ref()
}

fn made() -> Option<&'static Ready> {
    READY.get().and_then(Option::as_ref)
}

fn make_ready() -> Option<Ready> {
    let backend = crate::backend::backend()?;
    let caps = backend.capabilities();
    if caps.raytracing_tier < 11 {
        tracing::warn!(tier = caps.raytracing_tier, "host ray tracing: needs tier 1.1");
        return None;
    }
    let pool_size = pool_bytes();
    let pool_buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::RayTracing, pool_size, true, false)
        .ok()?;
    let pool_gpu = backend.buffer_gpu_address(pool_buf);
    backend.set_buffer_debug_name(pool_buf, "host ray tracing: the positions' pool");
    *ranges() = Some(Pool::new(pool_size));

    let counts_bytes = u64::from(COUNTS_DWORDS) * 4;
    let counts_buf = backend
        .create_buffer(MemoryKind::Shared, MemoryPool::RayTracing, counts_bytes, true, false)
        .ok()?;
    let counts_gpu = backend.buffer_gpu_address(counts_buf);
    if let Some(ptr) = backend.buffer_mapped_ptr(counts_buf) {
        unsafe { std::ptr::write_bytes(ptr, 0, counts_bytes as usize) };
    }
    backend.set_buffer_debug_name(counts_buf, "host ray tracing counts");

    let empty_inputs = AccelStructInputs::TopLevel { num_instances: 0, instance_descs_va: 0 };
    let info = backend.rt_prebuild_info(&empty_inputs, 0).ok()?;
    let empty_size = info.result_data_max_size.max(256).next_multiple_of(256);
    let scratch_size = info.scratch_data_size.max(256).next_multiple_of(256);
    let empty_buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::RayTracing, empty_size, true, true)
        .ok()?;
    let empty = backend
        .create_accel_struct(AccelStructLevel::TopLevel, empty_buf, 0, empty_size)
        .ok()?;
    let empty_gpu = backend.accel_struct_gpu_address(empty);
    let scratch_buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::RayTracing, scratch_size + 256, true, false)
        .ok()?;
    let scratch_va = backend.buffer_gpu_address(scratch_buf).next_multiple_of(256);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).ok()?;
    backend.cmd_build_accel_struct(cmd, empty, None, &empty_inputs, 0, scratch_va, None);
    let _ = backend.close_cmd_list(cmd);
    let fence = backend.create_fence(0).ok()?;
    if backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).is_ok()
        && !matches!(backend.fence_wait_cpu(fence, 1, 2_000_000_000), Ok(true))
    {
        tracing::warn!("host ray tracing: bootstrap fence wait did not finish in 2s; waiting for device idle");
        backend.wait_idle();
    }
    backend.destroy_fence(fence);
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(scratch_buf);

    Some(Ready { empty, empty_buf, empty_gpu, counts_buf, counts_gpu, pool_buf, pool_gpu, pool_size })
}

pub(crate) struct Range {
    at: u64,
    len: u64,
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            let retire_at = crate::host::started().saturating_add(1);
            p.retired.push_back((retire_at, self.at, self.len));
        }
    }
}

struct Runs(BTreeMap<u64, u64>);

impl Runs {
    fn new(len: u64) -> Self {
        Self(BTreeMap::from([(0, len)]))
    }

    fn take(&mut self, len: u64) -> Option<u64> {
        let (&at, &free) = self.0.iter().find(|e| *e.1 >= len)?;
        self.0.remove(&at);
        if free > len {
            self.0.insert(at + len, free - len);
        }
        Some(at)
    }

    fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.0.range(..at).next_back()
            && before + l == at
        {
            self.0.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.0.remove(&(at + len)) {
            n += l;
        }
        self.0.insert(from, n);
    }
}

struct Pool {
    free: Runs,
    retired: std::collections::VecDeque<(u64, u64, u64)>,
    used: u64,
}

impl Pool {
    fn new(size: u64) -> Self {
        Self { free: Runs::new(size), retired: std::collections::VecDeque::new(), used: 0 }
    }

    fn sweep(&mut self) {
        let done = crate::host::finished();
        while self.retired.front().is_some_and(|&(v, _, _)| v <= done) {
            if let Some((_, at, len)) = self.retired.pop_front() {
                self.free.give(at, len);
                self.used = self.used.saturating_sub(len);
            }
        }
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

fn allocate_range(len: u64) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let mut p = ranges();
    let p = p.as_mut()?;
    p.sweep();
    let at = p.free.take(len)?;
    p.used += len;
    Some(Arc::new(Range { at, len }))
}

struct PostBuild {
    buf: BufferId,
    data: *const u64,
}

unsafe impl Send for PostBuild {}
unsafe impl Sync for PostBuild {}

impl PostBuild {
    fn zeroed(backend: &dyn larp_gpu_abi::HostBackend, slots: u64) -> Option<Arc<Self>> {
        let buf = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::RayTracing, 8 * slots, false, false).ok()?;
        let Some(ptr) = backend.buffer_mapped_ptr(buf) else {
            backend.destroy_buffer(buf);
            return None;
        };
        unsafe { std::ptr::write_bytes(ptr, 0, (8 * slots) as usize) };
        Some(Arc::new(Self { buf, data: ptr.cast() }))
    }
}

impl Drop for PostBuild {
    fn drop(&mut self) {
        if let Some(h) = crate::host::host() {
            h.retire_buffer(self.buf);
        } else if let Some(backend) = crate::backend::backend() {
            backend.destroy_buffer(self.buf);
        }
    }
}

struct Block {
    buf: OwnedBuffer,
    gpu: u64,
    len: u64,
}

#[derive(Default)]
struct Blocks {
    by_gpu: BTreeMap<u64, Block>,
    title: BTreeSet<u64>,
}

static BLOCKS: Mutex<Blocks> = Mutex::new(Blocks { by_gpu: BTreeMap::new(), title: BTreeSet::new() });

fn blocks() -> std::sync::MutexGuard<'static, Blocks> {
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

struct AccelOwned {
    handle: AccelStructHandle,
    backing: OwnedBuffer,
}

impl Drop for AccelOwned {
    fn drop(&mut self) {
        if let Some(h) = crate::host::host() {
            h.retire_accel_struct(self.handle);
        } else if let Some(backend) = crate::backend::backend() {
            backend.destroy_accel_struct(self.handle);
        }
    }
}

struct Structure {
    owned: Arc<AccelOwned>,
    gpu: u64,
    top: bool,
    flags: u32,
    size: u64,
    range: Option<Arc<Range>>,
    post: Option<(Arc<PostBuild>, u32)>,
    holds: Vec<Arc<Structure>>,
}

impl Structure {
    fn compacted_size(&self) -> Option<u64> {
        let (pb, slot) = self.post.as_ref()?;
        let n = unsafe { pb.data.add(*slot as usize).read_volatile() };
        (n > 0).then(|| n.max(256).next_multiple_of(256))
    }
}

const CARD_CHUNK_MIN: u64 = 2 << 20;
const CARD_POOL_MAX_BYTES: u64 = 64 << 20;
const UPLOAD_CHUNK_MIN: u64 = 64 << 10;
const UPLOAD_POOL_MAX_BYTES: u64 = 8 << 20;
const TEMP_POOL_MAX_COUNT: usize = 32;

struct PooledBuffer {
    id: BufferId,
    gpu: u64,
    ptr: usize,
    cap: u64,
    upload: bool,
}

struct TempSubPool {
    free: Vec<PooledBuffer>,
    pending: VecDeque<(u64, PooledBuffer)>,
    cached_bytes: u64,
    max_bytes: u64,
    max_count: usize,
}

impl TempSubPool {
    const fn new(max_bytes: u64, max_count: usize) -> Self {
        Self {
            free: Vec::new(),
            pending: VecDeque::new(),
            cached_bytes: 0,
            max_bytes,
            max_count,
        }
    }

    fn push_free_or_retire(&mut self, buf: PooledBuffer, retire: &mut Vec<BufferId>) {
        if self.free.len() + self.pending.len() < self.max_count
            && self.cached_bytes.saturating_add(buf.cap) <= self.max_bytes
        {
            self.cached_bytes += buf.cap;
            self.free.push(buf);
        } else {
            retire.push(buf.id);
        }
    }

    fn sweep(&mut self, done: u64, retire: &mut Vec<BufferId>) {
        while self.pending.front().is_some_and(|&(v, _)| v <= done) {
            if let Some((_, buf)) = self.pending.pop_front() {
                self.cached_bytes = self.cached_bytes.saturating_sub(buf.cap);
                self.push_free_or_retire(buf, retire);
            }
        }
    }

    fn take_free(&mut self, need: u64) -> Option<PooledBuffer> {
        let best = self
            .free
            .iter()
            .enumerate()
            .filter(|(_, b)| b.cap >= need)
            .min_by_key(|(_, b)| b.cap)
            .map(|(i, _)| i)?;
        let buf = self.free.swap_remove(best);
        self.cached_bytes = self.cached_bytes.saturating_sub(buf.cap);
        Some(buf)
    }

    fn release(&mut self, buf: PooledBuffer, tag: u64, done: u64, retire: &mut Vec<BufferId>) {
        if tag <= done {
            self.push_free_or_retire(buf, retire);
        } else if self.free.len() + self.pending.len() < self.max_count
            && self.cached_bytes.saturating_add(buf.cap) <= self.max_bytes
        {
            self.cached_bytes += buf.cap;
            self.pending.push_back((tag, buf));
        } else {
            retire.push(buf.id);
        }
    }
}

struct TempPool {
    card: TempSubPool,
    upload: TempSubPool,
}

static TEMP_POOL: Mutex<TempPool> = Mutex::new(TempPool {
    card: TempSubPool::new(CARD_POOL_MAX_BYTES, TEMP_POOL_MAX_COUNT),
    upload: TempSubPool::new(UPLOAD_POOL_MAX_BYTES, TEMP_POOL_MAX_COUNT),
});

fn retire_buffers(ids: Vec<BufferId>) {
    if ids.is_empty() {
        return;
    }
    if let Some(h) = crate::host::host() {
        for id in ids {
            h.retire_buffer(id);
        }
    } else if let Some(b) = crate::backend::backend() {
        for id in ids {
            b.destroy_buffer(id);
        }
    }
}

fn take_temp_buf(
    backend: &dyn larp_gpu_abi::HostBackend,
    need: u64,
    upload: bool,
) -> Option<PooledBuffer> {
    let mut retire = Vec::new();
    let cached = {
        let mut pool = TEMP_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let done = crate::host::finished();
        let sub = if upload { &mut pool.upload } else { &mut pool.card };
        sub.sweep(done, &mut retire);
        sub.take_free(need)
    };
    retire_buffers(retire);
    if let Some(buf) = cached {
        return Some(buf);
    }
    let min_chunk = if upload { UPLOAD_CHUNK_MIN } else { CARD_CHUNK_MIN };
    let alloc_size = if need <= min_chunk {
        min_chunk
    } else {
        need.checked_next_power_of_two().unwrap_or_else(|| need.next_multiple_of(4096))
    };
    let kind = if upload { MemoryKind::Upload } else { MemoryKind::Card };
    let id = backend.create_buffer(kind, MemoryPool::RayTracing, alloc_size, !upload, false).ok()?;
    let ptr = if upload {
        let Some(p) = backend.buffer_mapped_ptr(id) else {
            backend.destroy_buffer(id);
            return None;
        };
        p as usize
    } else {
        0
    };
    let gpu = backend.buffer_gpu_address(id);
    Some(PooledBuffer { id, gpu, ptr, cap: alloc_size, upload })
}

fn return_temp_bufs(bufs: Vec<PooledBuffer>) {
    if bufs.is_empty() {
        return;
    }
    let mut retire = Vec::new();
    {
        let mut pool = TEMP_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let tag = crate::host::started();
        let done = crate::host::finished();
        pool.card.sweep(done, &mut retire);
        pool.upload.sweep(done, &mut retire);
        for buf in bufs {
            let sub = if buf.upload { &mut pool.upload } else { &mut pool.card };
            sub.release(buf, tag, done, &mut retire);
        }
    }
    retire_buffers(retire);
}

struct PooledBufferGuard(Option<PooledBuffer>);

impl PooledBufferGuard {
    fn new(buf: PooledBuffer) -> Self {
        Self(Some(buf))
    }
}

impl Drop for PooledBufferGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.0.take() {
            return_temp_bufs(vec![buf]);
        }
    }
}

struct PooledTempBufs(Vec<PooledBuffer>);

impl Drop for PooledTempBufs {
    fn drop(&mut self) {
        return_temp_bufs(std::mem::take(&mut self.0));
    }
}

struct BatchArena {
    upload: bool,
    active: Option<(PooledBuffer, u64)>,
    used: Vec<PooledBuffer>,
}

impl BatchArena {
    fn new(upload: bool) -> Self {
        Self { upload, active: None, used: Vec::new() }
    }

    fn alloc(
        &mut self,
        backend: &dyn larp_gpu_abi::HostBackend,
        size: u64,
        align: u64,
    ) -> Option<(u64, *mut u8)> {
        let size = size.max(1);
        let align = align.max(1);
        if let Some((ref buf, ref mut cursor)) = self.active {
            let aligned_va = (buf.gpu + *cursor).next_multiple_of(align);
            let off = aligned_va - buf.gpu;
            if off.checked_add(size).is_some_and(|end| end <= buf.cap) {
                *cursor = off + size;
                let ptr = if self.upload {
                    (buf.ptr as *mut u8).wrapping_add(off as usize)
                } else {
                    std::ptr::null_mut()
                };
                return Some((aligned_va, ptr));
            }
        }
        let need = size.checked_add(align)?;
        let buf = take_temp_buf(backend, need, self.upload)?;
        let aligned_va = buf.gpu.next_multiple_of(align);
        let off = aligned_va - buf.gpu;
        if off.checked_add(size).is_none_or(|end| end > buf.cap) {
            return_temp_bufs(vec![buf]);
            return None;
        }
        let ptr = if self.upload {
            (buf.ptr as *mut u8).wrapping_add(off as usize)
        } else {
            std::ptr::null_mut()
        };
        if let Some((prev, _)) = self.active.replace((buf, off + size)) {
            self.used.push(prev);
        }
        Some((aligned_va, ptr))
    }

    fn drain_into(&mut self, out: &mut Vec<PooledBuffer>) {
        if let Some((buf, _)) = self.active.take() {
            out.push(buf);
        }
        out.append(&mut self.used);
    }
}

impl Drop for BatchArena {
    fn drop(&mut self) {
        let mut bufs = Vec::new();
        self.drain_into(&mut bufs);
        return_temp_bufs(bufs);
    }
}

struct BlasTableCache {
    generation: u64,
    entries: u32,
    tbl_buf: Arc<PooledBufferGuard>,
    cpy_buf: Arc<PooledBufferGuard>,
    tbl_va: u64,
    cpy_va: u64,
    holds: Vec<Arc<Structure>>,
}

static MAP: Mutex<BTreeMap<u64, Arc<Structure>>> = Mutex::new(BTreeMap::new());
static POST_MAP: Mutex<BTreeMap<usize, (Arc<PostBuild>, u32)>> = Mutex::new(BTreeMap::new());
static SHOWN: Mutex<BTreeMap<u64, (u64, Option<AccelStructHandle>)>> = Mutex::new(BTreeMap::new());
static BLAS_GEN: AtomicU64 = AtomicU64::new(1);
static BLAS_TABLE: Mutex<Option<BlasTableCache>> = Mutex::new(None);
static BUILDS: AtomicU64 = AtomicU64::new(0);
static BLAS_BUILDS: AtomicU64 = AtomicU64::new(0);
static TLAS_BUILDS: AtomicU64 = AtomicU64::new(0);
static LIVE_TLAS_BINDS: AtomicU64 = AtomicU64::new(0);
static COPIES: AtomicU64 = AtomicU64::new(0);
static AS_FALLBACK_BUFFERS: AtomicU64 = AtomicU64::new(0);
static TLAS_FALLBACK_BUFFERS: AtomicU64 = AtomicU64::new(0);
static AS_BUILD_SKIPS: AtomicU64 = AtomicU64::new(0);

pub(super) fn note_as_fallback(top: bool) -> u64 {
    if top {
        TLAS_FALLBACK_BUFFERS.fetch_add(1, Ordering::Relaxed);
    }
    AS_FALLBACK_BUFFERS.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) fn note_as_build_skip() -> u64 {
    AS_BUILD_SKIPS.fetch_add(1, Ordering::Relaxed) + 1
}

// Restores displaced entries only while dest still points at the failed structure.
pub(super) fn restore_replaced_entries<T>(map: &mut BTreeMap<u64, Arc<T>>, replaced: Vec<(u64, Arc<T>, Arc<T>)>) -> usize {
    let mut restored = 0;
    for (dest, old, failed) in replaced.into_iter().rev() {
        if map.get(&dest).is_some_and(|cur| Arc::ptr_eq(cur, &failed)) {
            map.insert(dest, old);
            restored += 1;
        }
    }
    restored
}

// Removes newly created batch entries only when dest still points at the exact failed Arc.
pub(super) fn rollback_created_entries<T>(
    map: &mut BTreeMap<u64, Arc<T>>,
    created: impl DoubleEndedIterator<Item = (u64, Arc<T>, bool)>,
) -> bool {
    let mut removed_blas = false;
    for (dest, failed, top) in created.rev() {
        if map.get(&dest).is_some_and(|cur| Arc::ptr_eq(cur, &failed)) {
            map.remove(&dest);
            if !top {
                removed_blas = true;
            }
        }
    }
    removed_blas
}

fn bump_blas_gen() {
    BLAS_GEN.fetch_add(1, Ordering::Release);
    *BLAS_TABLE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn blas_table(
    backend: &'static dyn larp_gpu_abi::HostBackend,
) -> Option<(u32, u64, u64, Arc<PooledBufferGuard>, Arc<PooledBufferGuard>, Vec<Arc<Structure>>)> {
    let generation = BLAS_GEN.load(Ordering::Acquire);
    {
        let guard = BLAS_TABLE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = guard.as_ref()
            && c.generation == generation
        {
            return Some((c.entries, c.tbl_va, c.cpy_va, c.tbl_buf.clone(), c.cpy_buf.clone(), c.holds.clone()));
        }
    }
    let (table, holds): (Vec<(u64, u64, u32)>, Vec<Arc<Structure>>) = {
        let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        let mut tbl = Vec::new();
        let mut h = Vec::new();
        for (&k, s) in m.iter().filter(|(_, s)| !s.top) {
            tbl.push((k, s.gpu, s.range.as_ref().map_or(u32::MAX, |r| r.at as u32)));
            h.push(s.clone());
        }
        (tbl, h)
    };
    let entries = table.len() as u32;
    let table_bytes = (table.len().max(1) * 16) as u64;
    let copies_bytes = (table.len().max(1) * 4) as u64;
    let tbl_pooled = take_temp_buf(backend, table_bytes, true)?;
    let cpy_pooled = match take_temp_buf(backend, copies_bytes, true) {
        Some(b) => b,
        None => {
            return_temp_bufs(vec![tbl_pooled]);
            return None;
        }
    };
    let tbl_ptr = tbl_pooled.ptr as *mut u8;
    for (idx, &(k, gpu, _)) in table.iter().enumerate() {
        unsafe {
            tbl_ptr.add(idx * 16).cast::<u64>().write(k);
            tbl_ptr.add(idx * 16 + 8).cast::<u64>().write(gpu);
        }
    }
    let cpy_ptr = cpy_pooled.ptr as *mut u8;
    for (idx, &(_, _, off)) in table.iter().enumerate() {
        unsafe { cpy_ptr.add(idx * 4).cast::<u32>().write(off) };
    }
    let tbl_va = tbl_pooled.gpu;
    let cpy_va = cpy_pooled.gpu;
    let tbl_buf = Arc::new(PooledBufferGuard::new(tbl_pooled));
    let cpy_buf = Arc::new(PooledBufferGuard::new(cpy_pooled));
    let mut guard = BLAS_TABLE.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(BlasTableCache {
        generation,
        entries,
        tbl_buf: tbl_buf.clone(),
        cpy_buf: cpy_buf.clone(),
        tbl_va,
        cpy_va,
        holds: holds.clone(),
    });
    Some((entries, tbl_va, cpy_va, tbl_buf, cpy_buf, holds))
}

fn post_asks(d: u64) -> Vec<u64> {
    let (Some(n), Some(at)) = (read::<u32>(d + 0x30), read::<u64>(d + 0x38)) else { return Vec::new() };
    let mut asks = Vec::new();
    for p in 0..u64::from(n.min(16)) {
        let (Some(dest), Some(kind)) = (read::<u64>(at + p * 16), read::<u32>(at + p * 16 + 8)) else { continue };
        if dest != 0 && kind == 0 {
            asks.push(dest);
        }
    }
    asks
}

fn remake_shown(title: u64) {
    let empty_handle = made().map(|r| r.empty);
    let live_handle = MAP
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&title)
        .filter(|s| s.top)
        .map(|s| s.owned.handle)
        .or(empty_handle);
    let handles: Vec<u64> = {
        let shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        shown
            .iter()
            .filter(|(_, (t, last_handle))| *t == title && (last_handle.is_none() || *last_handle != live_handle))
            .map(|(&h, _)| h)
            .collect()
    };
    let (valid, stale): (Vec<u64>, Vec<u64>) =
        handles.into_iter().partition(|&h| crate::descriptor::structure_view_at(h) == Some(title));
    if !stale.is_empty() {
        let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        for h in stale {
            shown.remove(&h);
        }
    }
    for handle in valid {
        crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
    }
}

fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

fn component(format: u32) -> Option<u64> {
    match format {
        2 | 6 | 16 | 24 => Some(4),
        10 | 11 | 13 | 34 | 35 | 37 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

fn vertex_bytes(format: u32) -> u64 {
    match format {
        2 => 16,
        6 => 12,
        16 | 10 | 11 | 13 => 8,
        24 | 28 | 31 | 34 | 35 | 37 => 4,
        _ => 2,
    }
}

struct Header {
    top: bool,
    flags: u32,
    count: u32,
    descs: u64,
}

fn header(at: u64) -> Option<Header> {
    let kind: u32 = read(at)?;
    let flags: u32 = read(at + 4)?;
    let count: u32 = read(at + 8)?;
    let layout: u32 = read(at + 12)?;
    let descs: u64 = read(at + 16)?;
    if layout != 0 || kind > 1 {
        return None;
    }
    Some(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

fn describe_geometry(g: u64, stand_in: u64) -> Option<RtTriangleGeometry> {
    let kind: u32 = read(g)?;
    if kind != 0 {
        return None;
    }
    let flags: u32 = read(g + 4)?;
    let transform: u64 = read(g + 8)?;
    let index_format: u32 = read(g + 16)?;
    let vertex_format: u32 = read(g + 20)?;
    let indices: u32 = read(g + 24)?;
    let vertices: u32 = read(g + 28)?;
    let ib: u64 = read(g + 32)?;
    let vb: u64 = read(g + 40)?;
    let stride_word: u64 = read(g + 48)?;
    let stride = stride_word & 0x7FFF;
    let align = component(vertex_format)?;
    if vertices > 0 && !stride.is_multiple_of(align) {
        return None;
    }
    let (vf, vs) = if vertex_format == 16 { (DxgiFormat::R32G32B32_FLOAT, 12) } else { (DxgiFormat(vertex_format), stride) };
    let (ifmt, icount) = match index_format {
        0 => (DxgiFormat::UNKNOWN, indices),
        57 | 42 => (DxgiFormat(index_format), indices),
        53 => (DxgiFormat::R16_UINT, indices / 3 * 3),
        _ => return None,
    };
    Some(RtTriangleGeometry {
        transform_va: if transform != 0 { stand_in } else { 0 },
        index_format: ifmt,
        vertex_format: vf,
        index_count: icount,
        vertex_count: vertices,
        index_buffer_va: if ib != 0 { stand_in } else { 0 },
        vertex_buffer_va: if vertices > 0 { stand_in } else { 0 },
        vertex_stride: vs,
        flags: flags & 3,
    })
}

pub(crate) fn prebuild(inputs: u64, _stream: u64) -> Option<[u64; 3]> {
    let ready = ready()?;
    let backend = crate::backend::backend()?;
    let Some(h) = header(inputs) else {
        return Some([0; 3]);
    };
    let accel_inputs = if h.top {
        AccelStructInputs::TopLevel {
            num_instances: h.count,
            instance_descs_va: if h.count > 0 { ready.empty_gpu } else { 0 },
        }
    } else {
        let mut geometries = Vec::new();
        for i in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
            let Some(geo) = describe_geometry(h.descs + i * 56, ready.empty_gpu) else {
                return Some([0; 3]);
            };
            geometries.push(geo);
        }
        AccelStructInputs::BottomLevel { geometries }
    };
    let Ok(info) = backend.rt_prebuild_info(&accel_inputs, h.flags) else {
        return Some([0; 3]);
    };
    let result = info.result_data_max_size;
    let scratch = if result > 0 { info.scratch_data_size.max(256) } else { info.scratch_data_size };
    Some([result, scratch, info.update_scratch_data_size])
}

pub(crate) fn block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    if ready().is_none() {
        return title(size);
    }
    let Some(backend) = crate::backend::backend() else {
        return title(size);
    };
    let alloc_size = size.max(256).next_multiple_of(256);
    let Ok(buf) = backend.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, alloc_size, true, true) else {
        let at = title(size);
        if at != 0 {
            blocks().title.insert(at);
        }
        return at;
    };
    let gpu = backend.buffer_gpu_address(buf);
    blocks().by_gpu.insert(gpu, Block { buf: OwnedBuffer::new(buf), gpu, len: size });
    gpu
}

pub(crate) fn freed(at: u64) -> bool {
    if at == 0 || made().is_none() {
        return true;
    }
    if crate::bvh::in_arena(at) && crate::bvh::handed_out(at) != 0 {
        let removed_s = MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
        POST_MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&(at as usize));
        if let Some(s) = removed_s {
            if s.top {
                remake_shown(at);
            } else {
                bump_blas_gen();
            }
        }
        return true;
    }
    let removed = {
        let mut b = blocks();
        match b.by_gpu.remove(&at) {
            Some(block) => Some(block),
            None => {
                b.title.remove(&at);
                None
            }
        }
    };
    if let Some(block) = removed {
        let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u64> = m.range(at..at + block.len).map(|(&k, _)| k).collect();
        let mut removed_blas = false;
        let mut removed_top = Vec::new();
        for k in keys {
            if let Some(s) = m.remove(&k) {
                if s.top {
                    removed_top.push(k);
                } else {
                    removed_blas = true;
                }
            }
        }
        drop(m);
        if removed_blas {
            bump_blas_gen();
        }
        let mut pm = POST_MAP.lock().unwrap_or_else(|e| e.into_inner());
        let pkeys: Vec<usize> = pm.range(at as usize..(at.saturating_add(block.len)) as usize).map(|(&k, _)| k).collect();
        for k in pkeys {
            pm.remove(&k);
        }
        drop(pm);
        for k in removed_top {
            remake_shown(k);
        }
        return false;
    }
    let removed_s = MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&at);
    POST_MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&(at as usize));
    if let Some(s) = removed_s {
        if s.top {
            remake_shown(at);
        } else {
            bump_blas_gen();
        }
    }
    true
}

mod batch;
#[allow(unused_imports)]
pub use batch::*;

mod hooks;
#[allow(unused_imports)]
pub use hooks::*;

#[cfg(test)]
mod tests;
