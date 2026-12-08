use std::collections::VecDeque;
use std::ops::Range;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use ash::vk;
use larp_gpu_abi::{BackendError, BackendResult, FenceHandle, QueueKind};

use super::chunks::{ChunkBits, DEFAULT_GAP_CHUNKS};
use super::helpers::vk_err;
use super::staging::{StagingAlloc, StagingRing};
use crate::device::VkDevice;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Set0UploadStats {
    pub uploads: u64,
    pub bytes: u64,
    pub regions: u64,
    pub blocks: u64,
    pub grows: u64,
    pub stripe_hold_ns_max: u64,
}

pub(crate) fn set0_upload_barriers(buffer: vk::Buffer) -> [vk::BufferMemoryBarrier2<'static>; 2] {
    let base = vk::BufferMemoryBarrier2::default()
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE);
    [
        base.src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE),
        base.src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT),
    ]
}

pub(crate) fn build_buffer_copies(
    alloc_offset: u64,
    runs: &[Range<usize>],
    out: &mut Vec<vk::BufferCopy>,
) -> u64 {
    out.clear();
    let mut cursor = 0u64;
    for r in runs {
        let size = (r.end - r.start) as u64;
        out.push(vk::BufferCopy {
            src_offset: alloc_offset + cursor,
            dst_offset: r.start as u64,
            size,
        });
        cursor += size;
    }
    cursor
}

pub(crate) trait StagingLedger {
    fn commit(&mut self, alloc: StagingAlloc, seq: u64);
    fn rollback(&mut self, alloc: StagingAlloc);
}

impl StagingLedger for StagingRing {
    fn commit(&mut self, alloc: StagingAlloc, seq: u64) {
        StagingRing::commit(self, alloc, seq);
    }

    fn rollback(&mut self, alloc: StagingAlloc) {
        StagingRing::rollback(self, alloc);
    }
}

pub(crate) struct CbRing<C> {
    free: Vec<C>,
    pending: VecDeque<(u64, C)>,
    next_seq: u64,
}

impl<C: Copy> CbRing<C> {
    pub(crate) fn new() -> Self {
        Self {
            free: Vec::new(),
            pending: VecDeque::new(),
            next_seq: 1,
        }
    }

    pub(crate) fn next_seq(&self) -> u64 {
        self.next_seq
    }

    #[cfg(test)]
    pub(crate) fn free(&self) -> &[C] {
        &self.free
    }

    #[cfg(test)]
    pub(crate) fn pending(&self) -> &VecDeque<(u64, C)> {
        &self.pending
    }

    pub(crate) fn recycle(&mut self, completed_seq: u64) {
        while let Some(&(seq, cb)) = self.pending.front() {
            if seq > completed_seq {
                break;
            }
            self.pending.pop_front();
            self.free.push(cb);
        }
    }

    pub(crate) fn pop_free(&mut self) -> Option<C> {
        self.free.pop()
    }

    pub(crate) fn release(&mut self, cb: C) {
        self.free.push(cb);
    }

    pub(crate) fn submitted(&mut self, seq: u64, cb: C) {
        debug_assert_eq!(seq, self.next_seq);
        self.pending.push_back((seq, cb));
        self.next_seq = seq + 1;
    }

    pub(crate) fn clear(&mut self) {
        self.free.clear();
        self.pending.clear();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct UploadTicket<C> {
    pub seq: u64,
    pub cb: C,
    pub alloc: StagingAlloc,
}

pub(crate) fn settle_upload<S: StagingLedger, C: Copy>(
    ok: bool,
    ticket: UploadTicket<C>,
    runs: &[Range<usize>],
    dirty: &ChunkBits,
    staging: &mut S,
    cbs: &mut CbRing<C>,
) {
    if ok {
        staging.commit(ticket.alloc, ticket.seq);
        cbs.submitted(ticket.seq, ticket.cb);
    } else {
        dirty.remark(runs);
        staging.rollback(ticket.alloc);
        cbs.release(ticket.cb);
    }
}

#[derive(Default)]
struct UploadCounters {
    uploads: AtomicU64,
    bytes: AtomicU64,
    regions: AtomicU64,
    blocks: AtomicU64,
    grows: AtomicU64,
    stripe_hold_ns_max: AtomicU64,
}

enum StripePass {
    Empty,
    Staged(StagingAlloc, vk::Buffer, u64),
    Grow(u64),
}

struct UploaderInner {
    cmd_pool: vk::CommandPool,
    cbs: CbRing<vk::CommandBuffer>,
    staging: StagingRing,
    scratch_runs: Vec<Range<usize>>,
    scratch_copies: Vec<vk::BufferCopy>,
    destroyed: bool,
}

pub(crate) struct Set0Uploader {
    inner: Mutex<UploaderInner>,
    timeline: FenceHandle,
    stats: UploadCounters,
}

impl Set0Uploader {
    pub(crate) fn new(device: &VkDevice) -> BackendResult<Self> {
        let timeline = device.create_fence(0)?;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(device.queue(QueueKind::Graphics).family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = match unsafe { device.raw.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(e) => {
                device.destroy_fence(timeline);
                return Err(vk_err("create_command_pool(set0 upload)", e));
            }
        };
        Ok(Self {
            inner: Mutex::new(UploaderInner {
                cmd_pool,
                cbs: CbRing::new(),
                staging: StagingRing::new(),
                scratch_runs: Vec::new(),
                scratch_copies: Vec::new(),
                destroyed: false,
            }),
            timeline,
            stats: UploadCounters::default(),
        })
    }

    pub(crate) fn stats(&self) -> Set0UploadStats {
        let s = &self.stats;
        Set0UploadStats {
            uploads: s.uploads.load(Ordering::Relaxed),
            bytes: s.bytes.load(Ordering::Relaxed),
            regions: s.regions.load(Ordering::Relaxed),
            blocks: s.blocks.load(Ordering::Relaxed),
            grows: s.grows.load(Ordering::Relaxed),
            stripe_hold_ns_max: s.stripe_hold_ns_max.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn begin<'a, F, Stage>(
        &'a self,
        device: &VkDevice,
        set0_buf: vk::Buffer,
        dirty: &'a ChunkBits,
        mut with_stripes: F,
        mut stage_runs: Stage,
    ) -> BackendResult<Option<Set0Upload<'a>>>
    where
        F: FnMut(&mut dyn FnMut()),
        Stage: FnMut(&[Range<usize>], *mut u8) -> usize,
    {
        if !dirty.any() {
            return Ok(None);
        }
        let mut guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let inner = &mut *guard;
        if inner.destroyed {
            return Err(BackendError::InvalidHandle("set0 uploader"));
        }
        let completed = device
            .fence_value_raw(self.timeline)
            .ok_or(BackendError::InvalidHandle("set0 upload timeline"))?;
        inner.cbs.recycle(completed);
        inner.staging.retire_and_trim(device, completed);
        let est = dirty.approx_dirty_bytes() as u64;
        if est > 0 {
            inner.staging.ensure_capacity(device, est, completed)?;
        }
        let (alloc, staging_buf, total) = loop {
            let mut pass = None;
            let t0 = Instant::now();
            with_stripes(&mut || {
                let total = dirty.peek_runs(DEFAULT_GAP_CHUNKS, &mut inner.scratch_runs) as u64;
                if total == 0 {
                    pass = Some(StripePass::Empty);
                    return;
                }
                pass = Some(match inner.staging.try_alloc_existing(total, completed) {
                    Some((alloc, buf, ptr)) => {
                        dirty.clear_all();
                        let copied = stage_runs(&inner.scratch_runs, ptr);
                        debug_assert_eq!(copied as u64, total);
                        StripePass::Staged(alloc, buf, total)
                    }
                    None => StripePass::Grow(total),
                });
            });
            self.stats
                .stripe_hold_ns_max
                .fetch_max(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            match pass {
                Some(StripePass::Empty) => return Ok(None),
                Some(StripePass::Staged(alloc, buf, total)) => break (alloc, buf, total),
                Some(StripePass::Grow(need)) => inner.staging.grow_for(device, need)?,
                None => {
                    return Err(BackendError::Other(
                        "set0 upload: with_stripes never ran the staging pass".into(),
                    ));
                }
            }
        };
        let cb = match inner.cbs.pop_free() {
            Some(cb) => cb,
            None => match alloc_command_buffer(device, inner.cmd_pool) {
                Ok(cb) => cb,
                Err(e) => {
                    dirty.remark(&inner.scratch_runs);
                    inner.staging.rollback(alloc);
                    return Err(e);
                }
            },
        };
        let copied =
            build_buffer_copies(alloc.offset, &inner.scratch_runs, &mut inner.scratch_copies);
        debug_assert_eq!(copied, total);
        let regions = inner.scratch_copies.len() as u64;
        let seq = inner.cbs.next_seq();
        let upload = Set0Upload {
            guard,
            timeline: self.timeline,
            ticket: UploadTicket { seq, cb, alloc },
            bytes: total,
            regions,
            dirty,
            stats: &self.stats,
            finished: false,
        };
        unsafe {
            record_upload(
                device,
                cb,
                staging_buf,
                set0_buf,
                &upload.guard.scratch_copies,
            )?
        };
        Ok(Some(upload))
    }

    pub(crate) fn destroy(&mut self, device: &VkDevice) {
        let inner = self.inner.get_mut().unwrap_or_else(PoisonError::into_inner);
        if inner.destroyed {
            return;
        }
        inner.destroyed = true;
        let last_seq = inner.cbs.next_seq().saturating_sub(1);
        if last_seq > 0
            && !device.diag.is_device_lost()
            && device
                .fence_value_raw(self.timeline)
                .is_none_or(|c| c < last_seq)
        {
            device.wait_idle();
        }
        inner.staging.destroy(device);
        unsafe { device.raw.destroy_command_pool(inner.cmd_pool, None) };
        inner.cmd_pool = vk::CommandPool::null();
        inner.cbs.clear();
        device.destroy_fence(self.timeline);
    }
}

fn alloc_command_buffer(
    device: &VkDevice,
    pool: vk::CommandPool,
) -> BackendResult<vk::CommandBuffer> {
    let info = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let bufs = unsafe { device.raw.allocate_command_buffers(&info) }
        .map_err(|e| vk_err("allocate_command_buffers(set0 upload)", e))?;
    Ok(bufs[0])
}

unsafe fn record_upload(
    device: &VkDevice,
    cb: vk::CommandBuffer,
    staging_buf: vk::Buffer,
    set0_buf: vk::Buffer,
    copies: &[vk::BufferCopy],
) -> BackendResult<()> {
    let raw = &device.raw;
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe { raw.begin_command_buffer(cb, &begin) }
        .map_err(|e| vk_err("begin_command_buffer(set0 upload)", e))?;
    let barriers = set0_upload_barriers(set0_buf);
    let pre = vk::DependencyInfo::default().buffer_memory_barriers(slice::from_ref(&barriers[0]));
    let post = vk::DependencyInfo::default().buffer_memory_barriers(slice::from_ref(&barriers[1]));
    unsafe {
        raw.cmd_pipeline_barrier2(cb, &pre);
        raw.cmd_copy_buffer(cb, staging_buf, set0_buf, copies);
        raw.cmd_pipeline_barrier2(cb, &post);
        raw.end_command_buffer(cb)
    }
    .map_err(|e| vk_err("end_command_buffer(set0 upload)", e))
}

pub(crate) struct Set0Upload<'a> {
    guard: MutexGuard<'a, UploaderInner>,
    timeline: FenceHandle,
    ticket: UploadTicket<vk::CommandBuffer>,
    bytes: u64,
    regions: u64,
    dirty: &'a ChunkBits,
    stats: &'a UploadCounters,
    finished: bool,
}

impl Set0Upload<'_> {
    pub(crate) fn cmd(&self) -> vk::CommandBuffer {
        self.ticket.cb
    }

    pub(crate) fn signal(&self) -> (FenceHandle, u64) {
        (self.timeline, self.ticket.seq)
    }

    pub(crate) fn finish(mut self, ok: bool) {
        self.complete(ok);
    }

    fn complete(&mut self, ok: bool) {
        if self.finished {
            return;
        }
        self.finished = true;
        let inner = &mut *self.guard;
        settle_upload(
            ok,
            self.ticket,
            &inner.scratch_runs,
            self.dirty,
            &mut inner.staging,
            &mut inner.cbs,
        );
        if ok {
            let s = self.stats;
            s.uploads.fetch_add(1, Ordering::Relaxed);
            s.bytes.fetch_add(self.bytes, Ordering::Relaxed);
            s.regions.fetch_add(self.regions, Ordering::Relaxed);
            s.blocks
                .store(inner.staging.block_count(), Ordering::Relaxed);
            s.grows.store(inner.staging.grows(), Ordering::Relaxed);
        }
    }
}

impl Drop for Set0Upload<'_> {
    fn drop(&mut self) {
        self.complete(false);
    }
}
