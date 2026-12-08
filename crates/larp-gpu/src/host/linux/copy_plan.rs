#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CopyClass {
    Heap = 0,
    Object = 1,
    Taken = 2,
    Pieces = 3,
}

pub(crate) struct CopyUp {
    pub(crate) class: CopyClass,
    pub(crate) to: BufferId,
    pub(crate) from: OwnedBuffer,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

#[derive(Default)]
pub(super) struct CopySpans(pub(super) std::collections::BTreeMap<u64, u64>);

impl CopySpans {
    pub(super) fn covers(&self, from: u64, to: u64) -> bool {
        self.0.range(..=from).next_back().is_some_and(|(_, &end)| end >= to)
    }

    pub(super) fn meets(&self, from: u64, to: u64) -> bool {
        self.0.range(..to).next_back().is_some_and(|(_, &end)| end > from)
    }

    pub(super) fn add(&mut self, mut from: u64, mut to: u64) {
        if let Some((&a, &b)) = self.0.range(..=from).next_back()
            && b >= from
        {
            from = a;
            to = to.max(b);
        }
        loop {
            let Some(a) = self.0.range(from..=to).next().map(|(&a, _)| a) else {
                break;
            };
            if let Some(b) = self.0.remove(&a) {
                to = to.max(b);
            }
        }
        self.0.insert(from, to);
    }

    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
}

pub(crate) struct CopyRegionBatcher {
    pub(super) pair: Option<(BufferId, BufferId)>,
    pub(super) regions: Vec<CopyBufferRegion>,
}

impl CopyRegionBatcher {
    pub(crate) fn new() -> Self {
        Self { pair: None, regions: Vec::new() }
    }

    pub(crate) fn push<F>(&mut self, dst: BufferId, src: BufferId, region: CopyBufferRegion, emit: &mut F)
    where
        F: FnMut(BufferId, BufferId, &[CopyBufferRegion]),
    {
        if region.size == 0 {
            return;
        }
        if self.pair != Some((dst, src)) {
            self.flush(emit);
            self.pair = Some((dst, src));
        }
        self.regions.push(region);
    }

    pub(crate) fn flush<F>(&mut self, emit: &mut F)
    where
        F: FnMut(BufferId, BufferId, &[CopyBufferRegion]),
    {
        if let Some((dst, src)) = self.pair.take()
            && !self.regions.is_empty()
        {
            emit(dst, src, &self.regions);
        }
        self.regions.clear();
    }
}

#[inline]
pub(super) fn can_sweep_retired(v: u64, copy_v: u64, done: u64, copy_done: u64) -> bool {
    v <= done && copy_v <= copy_done
}

#[inline]
pub(super) fn sparse_needs_copy_bridge(pending_copy: u64, waited_copy: u64) -> bool {
    pending_copy > waited_copy
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopySyncInput {
    pub(super) phase_count: usize,
    pub(super) sparse_sent: u64,
    pub(super) sparse_waited: u64,
    pub(super) prior_gfx_value: u64,
    pub(super) has_unwaited_copy: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopySyncPlan {
    pub(super) submit_copy: bool,
    pub(super) wait_sparse: Option<u64>,
    pub(super) wait_prior_gfx: Option<u64>,
    pub(super) leading_waw_barrier: bool,
    pub(super) inter_phase_barrier: bool,
    pub(super) gfx_wait_copy: bool,
}

impl CopySyncPlan {
    pub(super) fn combined_gfx_wait(self) -> Option<u64> {
        match (self.wait_sparse, self.wait_prior_gfx) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }
}

pub(super) fn plan_copy_sync(input: CopySyncInput) -> CopySyncPlan {
    if input.phase_count == 0 {
        return CopySyncPlan {
            submit_copy: false,
            wait_sparse: None,
            wait_prior_gfx: None,
            leading_waw_barrier: false,
            inter_phase_barrier: false,
            gfx_wait_copy: false,
        };
    }
    CopySyncPlan {
        submit_copy: true,
        wait_sparse: (input.sparse_sent > input.sparse_waited).then_some(input.sparse_sent),
        wait_prior_gfx: (input.prior_gfx_value > 0).then_some(input.prior_gfx_value),
        leading_waw_barrier: input.has_unwaited_copy,
        inter_phase_barrier: input.phase_count > 1,
        gfx_wait_copy: true,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GfxSubmitInput {
    pub(super) queue: QueueKind,
    pub(super) cur: u64,
    pub(super) after: u64,
    pub(super) pending_copy: u64,
    pub(super) waited_copy: u64,
    pub(super) wait_copy: bool,
    pub(super) track_gfx_work: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GfxSubmitPlan {
    pub(super) next: u64,
    pub(super) wait_timeline: Option<u64>,
    pub(super) wait_copy_value: Option<u64>,
    pub(super) new_gfx_submitted: Option<u64>,
    pub(super) new_waited_copy: Option<u64>,
    pub(super) after_clamped: bool,
}

pub(super) fn plan_gfx_submit(input: GfxSubmitInput) -> GfxSubmitPlan {
    let after_clamped = input.after > input.cur;
    let eff_after = input.after.min(input.cur);
    let wait = input.cur.max(eff_after);
    let next = input.cur + 1;
    let on_graphics = input.queue == QueueKind::Graphics;
    let copy_wait = (input.wait_copy && on_graphics && input.pending_copy > input.waited_copy).then_some(input.pending_copy);
    GfxSubmitPlan {
        next,
        wait_timeline: (wait > 0).then_some(wait),
        wait_copy_value: copy_wait,
        new_gfx_submitted: (on_graphics && input.track_gfx_work).then_some(next),
        new_waited_copy: copy_wait,
        after_clamped,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreBatch {
    Empty,
    Merge,
    Separate,
}

pub(super) fn plan_pre_batch(staged: usize, copy_wait_pending: bool, per_list: bool) -> PreBatch {
    if staged == 0 {
        PreBatch::Empty
    } else if per_list || copy_wait_pending {
        PreBatch::Separate
    } else {
        PreBatch::Merge
    }
}

pub(super) fn compose_gfx_batch(
    pre: &[CmdListHandle],
    side: Option<CmdListHandle>,
    lists: impl IntoIterator<Item = CmdListHandle>,
    behind: Option<CmdListHandle>,
    fetch: Option<CmdListHandle>,
) -> Vec<CmdListHandle> {
    let mut batch = Vec::with_capacity(pre.len() + 3);
    batch.extend_from_slice(pre);
    batch.extend(side);
    batch.extend(lists);
    batch.extend(behind);
    batch.extend(fetch);
    batch
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    pub(crate) syncs: bool,
    pub(crate) again: bool,
    pub(crate) worked: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StepFrom {
    CopyRegion,
    CopyResource,
    FillTable,
    FillRoot,
    FillUpload,
    FillFootprint,
}

impl StepFrom {
    pub(crate) const N: usize = 6;
    pub(crate) const ALL: [StepFrom; Self::N] = [
        Self::CopyRegion,
        Self::CopyResource,
        Self::FillTable,
        Self::FillRoot,
        Self::FillUpload,
        Self::FillFootprint,
    ];
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CopyRegion => "title buffer-region copies",
            Self::CopyResource => "title whole-buffer copies",
            Self::FillTable => "fills for table constant views",
            Self::FillRoot => "fills for root constant views not on 256 bytes",
            Self::FillUpload => "fills of upload blocks",
            Self::FillFootprint => "fills of texture copy footprints",
        }
    }
}
