use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::SET0_BINDING_COUNT;

pub(super) struct BindingBits {
    len: u32,
    words: Box<[AtomicU64]>,
    summary: Box<[AtomicU64]>,
}

impl BindingBits {
    fn new(len: u32) -> Self {
        let word_count = (len as usize).div_ceil(64);
        let summary_count = word_count.div_ceil(64);
        Self {
            len,
            words: (0..word_count).map(|_| AtomicU64::new(0)).collect(),
            summary: (0..summary_count).map(|_| AtomicU64::new(0)).collect(),
        }
    }
}

pub(super) struct DirtyBits {
    bindings: [BindingBits; SET0_BINDING_COUNT],
    any: AtomicBool,
}

fn range_mask(lo: u32, hi: u32) -> u64 {
    let width = hi - lo;
    if width >= 64 {
        !0u64
    } else {
        ((1u64 << width) - 1) << lo
    }
}

impl DirtyBits {
    pub(super) fn new(counts: [u32; SET0_BINDING_COUNT]) -> Self {
        Self {
            bindings: counts.map(BindingBits::new),
            any: AtomicBool::new(false),
        }
    }

    pub(super) fn mark(&self, binding: u32, start: u32, count: u32) {
        if binding as usize >= SET0_BINDING_COUNT || count == 0 {
            return;
        }
        let bb = &self.bindings[binding as usize];
        if start >= bb.len {
            return;
        }
        let end = start.saturating_add(count).min(bb.len);
        let first = (start >> 6) as usize;
        let last = ((end - 1) >> 6) as usize;
        for w in first..=last {
            let lo = if w == first { start & 63 } else { 0 };
            let hi = if w == last { ((end - 1) & 63) + 1 } else { 64 };
            bb.words[w].fetch_or(range_mask(lo, hi), Ordering::Release);
            bb.summary[w >> 6].fetch_or(1u64 << (w & 63), Ordering::Release);
        }
        self.any.store(true, Ordering::Release);
    }

    pub(super) fn is_empty(&self) -> bool {
        !self.any.load(Ordering::Acquire)
    }

    pub(super) fn drain_runs(&mut self, out: &mut Vec<(u32, u32, u32)>) -> u64 {
        out.clear();
        if !*self.any.get_mut() {
            return 0;
        }
        *self.any.get_mut() = false;
        let mut total = 0u64;
        for (b, bb) in self.bindings.iter_mut().enumerate() {
            let mut cur_start: Option<u32> = None;
            let mut cur_end = 0u32;
            let mut flush = |start: u32, end: u32, out: &mut Vec<(u32, u32, u32)>| {
                out.push((b as u32, start, end - start));
                total += u64::from(end - start);
            };
            for (sum_idx, sw) in bb.summary.iter_mut().enumerate() {
                let mut s = std::mem::take(sw.get_mut());
                while s != 0 {
                    let sb = s.trailing_zeros() as usize;
                    s &= s - 1;
                    let w_idx = sum_idx * 64 + sb;
                    let mut w = std::mem::take(bb.words[w_idx].get_mut());
                    while w != 0 {
                        let tz = w.trailing_zeros();
                        let ones = (w >> tz).trailing_ones();
                        let run_start = (w_idx as u32) * 64 + tz;
                        let run_end = run_start + ones;
                        w &= !range_mask(tz, tz + ones);
                        match cur_start {
                            Some(_) if run_start == cur_end => cur_end = run_end,
                            Some(prev) => {
                                flush(prev, cur_end, out);
                                cur_start = Some(run_start);
                                cur_end = run_end;
                            }
                            None => {
                                cur_start = Some(run_start);
                                cur_end = run_end;
                            }
                        }
                    }
                }
            }
            if let Some(prev) = cur_start {
                flush(prev, cur_end, out);
            }
        }
        total
    }
}
