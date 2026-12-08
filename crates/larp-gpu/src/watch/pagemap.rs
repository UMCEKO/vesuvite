use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};

use super::pagemap_sys::*;
use super::*;

static BACKEND: OnceLock<Option<PagemapWatch>> = OnceLock::new();
pub(super) static PENDING_PAGEMAP: AtomicBool = AtomicBool::new(false);

pub(super) struct PagemapWatch {
    uffd: libc::c_int,
    pagemap_fd: libc::c_int,
    #[cfg(test)]
    has_shmem: bool,
    state: RwLock<PagemapState>,
    scans: Mutex<ActiveScans>,
    scans_cv: Condvar,
}

struct PagemapState {
    registered: Vec<(usize, usize)>,
    alias_registered: BTreeSet<usize>,
    fallback: BTreeSet<usize>,
    alias: BTreeMap<usize, BTreeSet<usize>>,
    alias_of: BTreeMap<usize, BTreeSet<usize>>,
    force_dirty: BTreeSet<usize>,
    recheck_aliases: BTreeSet<usize>,
    remapped_once: Vec<(usize, usize)>,
    remap_gen: u64,
}

struct ActiveScans {
    next_id: u64,
    active: Vec<(u64, usize, usize)>,
    waiting: usize,
    pending_journal: Vec<usize>,
}

pub(super) struct ScanGuard<'a> {
    watch: &'a PagemapWatch,
    id: u64,
    done: bool,
}

impl Drop for ScanGuard<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.watch.release_scan(self.id, Vec::new());
        }
    }
}

impl ScanGuard<'_> {
    fn finish_to_pending(mut self, dirty: Vec<usize>) {
        self.done = true;
        self.watch.release_scan(self.id, dirty);
    }

    fn finish(mut self) {
        self.done = true;
        self.watch.release_scan(self.id, Vec::new());
    }
}

pub(super) fn backend() -> Option<&'static PagemapWatch> {
    BACKEND.get_or_init(init_backend).as_ref()
}

#[cfg(test)]
pub(super) fn is_active() -> bool {
    backend().is_some()
}

fn init_backend() -> Option<PagemapWatch> {
    let probed = probe_fds()?;
    Some(PagemapWatch {
        uffd: probed.uffd,
        pagemap_fd: probed.pagemap_fd,
        #[cfg(test)]
        has_shmem: probed.has_shmem,
        state: RwLock::new(PagemapState {
            registered: Vec::new(),
            alias_registered: BTreeSet::new(),
            fallback: BTreeSet::new(),
            alias: BTreeMap::new(),
            alias_of: BTreeMap::new(),
            force_dirty: BTreeSet::new(),
            recheck_aliases: BTreeSet::new(),
            remapped_once: Vec::new(),
            remap_gen: 0,
        }),
        scans: Mutex::new(ActiveScans {
            next_id: 0,
            active: Vec::new(),
            waiting: 0,
            pending_journal: Vec::new(),
        }),
        scans_cv: Condvar::new(),
    })
}

struct PreparedRange {
    reg_runs: Vec<(usize, usize)>,
    alias_runs: Vec<(usize, usize)>,
    fb_runs: Vec<(usize, usize)>,
    fallback_dirty: bool,
}

impl PagemapWatch {
    #[cfg(test)]
    pub(super) fn has_shmem(&self) -> bool {
        self.has_shmem
    }

    #[cfg(test)]
    pub(super) fn raw_scan_blocks(&self, start: usize, end: usize, out: &mut Vec<usize>) -> Result<(), libc::c_int> {
        raw_pagemap_scan(self.pagemap_fd, start, end, out)
    }

    pub(super) fn claim_range(&self, first: usize, last: usize) -> ScanGuard<'_> {
        let mut s = self.scans.lock().unwrap_or_else(|e| e.into_inner());
        while s.active.iter().any(|&(_, a, b)| a < last && first < b) {
            s.waiting += 1;
            s = self.scans_cv.wait(s).unwrap_or_else(|e| e.into_inner());
            s.waiting -= 1;
        }
        s.next_id = s.next_id.wrapping_add(1);
        let id = s.next_id;
        if first < last {
            s.active.push((id, first, last));
        }
        ScanGuard { watch: self, id, done: false }
    }

    fn claim_many(&self, spans: &[(usize, usize)]) -> ScanGuard<'_> {
        let mut s = self.scans.lock().unwrap_or_else(|e| e.into_inner());
        while spans
            .iter()
            .any(|&(f, l)| f < l && s.active.iter().any(|&(_, a, b)| a < l && f < b))
        {
            s.waiting += 1;
            s = self.scans_cv.wait(s).unwrap_or_else(|e| e.into_inner());
            s.waiting -= 1;
        }
        s.next_id = s.next_id.wrapping_add(1);
        let id = s.next_id;
        for &(f, l) in spans {
            if f < l {
                s.active.push((id, f, l));
            }
        }
        ScanGuard { watch: self, id, done: false }
    }

    fn release_scan(&self, id: u64, dirty: Vec<usize>) {
        let mut s = self.scans.lock().unwrap_or_else(|e| e.into_inner());
        if !dirty.is_empty() {
            if s.pending_journal.is_empty() {
                s.pending_journal = dirty;
            } else {
                s.pending_journal.extend(dirty);
            }
            PENDING_PAGEMAP.store(true, Ordering::Release);
        }
        s.active.retain(|c| c.0 != id);
        if s.waiting > 0 {
            self.scans_cv.notify_all();
        }
    }

    pub(super) fn drain_pending(&self) -> Vec<usize> {
        let mut s = self.scans.lock().unwrap_or_else(|e| e.into_inner());
        PENDING_PAGEMAP.store(false, Ordering::Release);
        std::mem::take(&mut s.pending_journal)
    }

    fn fast_path_ready(&self, first: usize, last: usize) -> Option<bool> {
        let s = self.state.read().unwrap_or_else(|e| e.into_inner());
        let clean_meta = runs_covers(&s.registered, first, last)
            && (s.fallback.is_empty() || s.fallback.range(first..last).next().is_none())
            && (s.alias_of.is_empty() || s.alias_of.range(first..last).next().is_none())
            && (s.force_dirty.is_empty() || s.force_dirty.range(first..last).next().is_none())
            && (s.recheck_aliases.is_empty() || s.recheck_aliases.range(first..last).next().is_none())
            && (s.remapped_once.is_empty() || runs_intersect(&s.remapped_once, first, last).is_empty());
        clean_meta.then_some(!s.alias.is_empty())
    }

    fn register_run_bisect(
        &self,
        first: usize,
        last: usize,
        ok: &mut Vec<(usize, usize)>,
        fail: &mut Vec<usize>,
    ) {
        if first >= last {
            return;
        }
        let start = first * BLOCK;
        let len = (last - first) * BLOCK;
        if raw_register_wp(self.uffd, start, len).is_ok() {
            ok.push((first, last));
            return;
        }
        if last - first == 1 {
            fail.push(first);
            return;
        }
        let mid = first + (last - first) / 2;
        self.register_run_bisect(first, mid, ok, fail);
        self.register_run_bisect(mid, last, ok, fail);
    }

    fn scan_run(&self, first: usize, last: usize, out: &mut Vec<usize>) -> Result<(), libc::c_int> {
        let start_addr = first * BLOCK;
        let end_addr = last * BLOCK;
        crate::vmcalls::timed(
            || raw_pagemap_scan(self.pagemap_fd, start_addr, end_addr, out),
            |r| if r.is_ok() { crate::vmcalls::Vm::Watch } else { crate::vmcalls::Vm::WatchFailed },
        )
    }

    fn recover_scan_error(
        &self,
        first: usize,
        last: usize,
        errno: libc::c_int,
        dirty: &mut Vec<usize>,
        extra_fallback: &mut Vec<(usize, usize)>,
    ) {
        // Conservatively mark the full run dirty because a partial PM_SCAN_WP_MATCHING walk may have cleared earlier PTEs before failing.
        dirty.extend(first..last);
        let gen_before = {
            let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
            runs_remove(&mut s.registered, first, last);
            s.remap_gen
        };
        if errno != libc::EPERM {
            let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
            s.fallback.extend(first..last);
            extra_fallback.push((first, last));
            return;
        }
        let mut reg_ok = Vec::new();
        let mut reg_fail = Vec::new();
        self.register_run_bisect(first, last, &mut reg_ok, &mut reg_fail);
        let mut arm_ok = Vec::new();
        let mut scratch = Vec::new();
        for &(r0, r1) in &reg_ok {
            scratch.clear();
            if self.scan_run(r0, r1, &mut scratch).is_ok() {
                arm_ok.push((r0, r1));
            } else {
                reg_fail.extend(r0..r1);
            }
        }
        let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
        if s.remap_gen == gen_before {
            for &(r0, r1) in &arm_ok {
                runs_insert(&mut s.registered, r0, r1);
            }
            for &b in &reg_fail {
                s.fallback.insert(b);
            }
        }
        drop(s);
        let fb_runs = merge_blocks_to_runs(&mut reg_fail);
        extra_fallback.extend(fb_runs);
    }

    fn discover_and_arm_aliases(&self, blocks: &[usize]) -> (Vec<(usize, Vec<usize>)>, BTreeSet<usize>) {
        let already_alias_of: BTreeSet<usize> = {
            let s = self.state.read().unwrap_or_else(|e| e.into_inner());
            blocks.iter().copied().filter(|b| s.alias_of.contains_key(b)).collect()
        };
        let mut edges = Vec::new();
        let mut to_arm = Vec::new();
        for &block in blocks {
            let aliases = crate::titleviews::aliases_of_block(block * BLOCK);
            if aliases.len() >= MANY_VIEWS {
                ALIASES[2].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if aliases.is_empty() {
                continue;
            }
            if !already_alias_of.contains(&block) {
                ALIASES[0].fetch_add(1, Ordering::Relaxed);
            }
            let alias_blocks: Vec<usize> = aliases.into_iter().map(|a| a / BLOCK).collect();
            to_arm.extend(alias_blocks.iter().copied());
            edges.push((block, alias_blocks));
        }
        if to_arm.is_empty() {
            return (edges, BTreeSet::new());
        }
        to_arm.sort_unstable();
        to_arm.dedup();
        let mut need_reg = Vec::new();
        {
            let s = self.state.read().unwrap_or_else(|e| e.into_inner());
            for &a in &to_arm {
                if !runs_contains(&s.registered, a) && !s.alias_registered.contains(&a) {
                    need_reg.push(a);
                }
            }
        }
        let mut armed = BTreeSet::new();
        for (a0, a1) in merge_blocks_to_runs(&mut need_reg) {
            let mut reg_ok = Vec::new();
            let mut reg_fail = Vec::new();
            self.register_run_bisect(a0, a1, &mut reg_ok, &mut reg_fail);
            for (r0, r1) in reg_ok {
                let start = r0 * BLOCK;
                let len = (r1 - r0) * BLOCK;
                if raw_writeprotect(self.uffd, start, len, true).is_ok() {
                    armed.extend(r0..r1);
                }
            }
        }
        (edges, armed)
    }

    fn expand_reverse_aliases(&self, dirty: &mut Vec<usize>) {
        if dirty.is_empty() {
            return;
        }
        let s = self.state.read().unwrap_or_else(|e| e.into_inner());
        if s.alias.is_empty() {
            return;
        }
        let mut extra = Vec::new();
        for &b in dirty.iter() {
            if let Some(shown) = s.alias.get(&b) {
                extra.extend(shown.iter().copied());
            }
        }
        dirty.extend(extra);
    }

    fn prepare_range(&self, first: usize, last: usize) -> PreparedRange {
        for _ in 0..3 {
            let (unknown, need_recheck, gen_before) = {
                let s = self.state.read().unwrap_or_else(|e| e.into_inner());
                let mut missing = runs_missing(&s.registered, first, last);
                if !s.fallback.is_empty() {
                    let mut filtered = Vec::new();
                    for (m0, m1) in missing {
                        let mut cur = m0;
                        for &fb in s.fallback.range(m0..m1) {
                            if fb > cur {
                                filtered.push((cur, fb));
                            }
                            cur = fb + 1;
                        }
                        if cur < m1 {
                            filtered.push((cur, m1));
                        }
                    }
                    missing = filtered;
                }
                let recheck: Vec<usize> = s.recheck_aliases.range(first..last).copied().collect();
                (missing, recheck, s.remap_gen)
            };
            let mut reg_ok = Vec::new();
            let mut reg_fail = Vec::new();
            for &(u0, u1) in &unknown {
                self.register_run_bisect(u0, u1, &mut reg_ok, &mut reg_fail);
            }
            let mut check_alias_blocks = need_recheck.clone();
            for &(r0, r1) in &reg_ok {
                check_alias_blocks.extend(r0..r1);
            }
            check_alias_blocks.sort_unstable();
            check_alias_blocks.dedup();
            let (new_edges, armed_aliases) = if check_alias_blocks.is_empty() {
                (Vec::new(), BTreeSet::new())
            } else {
                self.discover_and_arm_aliases(&check_alias_blocks)
            };
            let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
            if s.remap_gen != gen_before {
                continue;
            }
            for &a in &armed_aliases {
                if !runs_contains(&s.registered, a) {
                    s.alias_registered.insert(a);
                }
            }
            for &(r0, r1) in &reg_ok {
                for b in r0..r1 {
                    // Promoted alias-only blocks were already WP-armed; force dirty once so the first direct watch reports them.
                    if s.alias_registered.remove(&b) {
                        s.force_dirty.insert(b);
                    }
                }
                runs_insert(&mut s.registered, r0, r1);
            }
            for &b in &reg_fail {
                s.fallback.insert(b);
            }
            for (block, alias_blocks) in new_edges {
                if !runs_contains(&s.registered, block) {
                    continue;
                }
                for a in alias_blocks {
                    if runs_contains(&s.registered, a) || s.alias_registered.contains(&a) {
                        s.alias.entry(a).or_default().insert(block);
                        s.alias_of.entry(block).or_default().insert(a);
                    }
                }
            }
            for b in need_recheck {
                s.recheck_aliases.remove(&b);
            }
            let reg_runs = runs_intersect(&s.registered, first, last);
            let mut fb_blocks: Vec<usize> = s.fallback.range(first..last).copied().collect();
            let fb_runs = merge_blocks_to_runs(&mut fb_blocks);
            let mut alias_blocks = Vec::new();
            for (_, set) in s.alias_of.range(first..last) {
                alias_blocks.extend(set.iter().copied());
            }
            let alias_runs = merge_blocks_to_runs(&mut alias_blocks);
            return PreparedRange { reg_runs, alias_runs, fb_runs, fallback_dirty: false };
        }
        PreparedRange {
            reg_runs: Vec::new(),
            alias_runs: Vec::new(),
            fb_runs: Vec::new(),
            fallback_dirty: true,
        }
    }

    fn drain_marked_dirty(&self, first: usize, last: usize, dirty: &mut Vec<usize>) {
        let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
        if !s.force_dirty.is_empty() {
            let forced: Vec<usize> = s.force_dirty.range(first..last).copied().collect();
            for b in forced {
                s.force_dirty.remove(&b);
                dirty.push(b);
            }
        }
        if !s.remapped_once.is_empty() {
            let remapped = runs_remove(&mut s.remapped_once, first, last);
            for (m0, m1) in remapped {
                for (c0, c1) in runs_intersect(&s.registered, m0, m1) {
                    dirty.extend(c0..c1);
                }
            }
        }
    }

    fn scan_aliases(&self, alias_runs: &[(usize, usize)], dirty: &mut Vec<usize>) {
        if alias_runs.is_empty() {
            return;
        }
        let mut alias_dirty = Vec::new();
        for &(a0, a1) in alias_runs {
            if self.scan_run(a0, a1, &mut alias_dirty).is_err() {
                alias_dirty.extend(a0..a1);
                let mut reg_ok = Vec::new();
                let mut reg_fail = Vec::new();
                self.register_run_bisect(a0, a1, &mut reg_ok, &mut reg_fail);
                for (r0, r1) in reg_ok {
                    let _ = raw_writeprotect(self.uffd, r0 * BLOCK, (r1 - r0) * BLOCK, true);
                }
            }
        }
        dirty.extend(alias_dirty);
    }

    pub(super) fn scan_range_to_pending(&self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        if let Some(has_rev_aliases) = self.fast_path_ready(first, last) {
            let guard = self.claim_range(first, last);
            let mut dirty = Vec::new();
            match self.scan_run(first, last, &mut dirty) {
                Ok(()) => {
                    if has_rev_aliases && !dirty.is_empty() {
                        self.expand_reverse_aliases(&mut dirty);
                    }
                    guard.finish_to_pending(dirty);
                    return;
                }
                Err(errno) => {
                    let mut extra_fb = Vec::new();
                    self.recover_scan_error(first, last, errno, &mut dirty, &mut extra_fb);
                    for (f0, f1) in extra_fb {
                        dirty.extend(guard_blocks_fallback(f0, f1));
                    }
                    self.expand_reverse_aliases(&mut dirty);
                    guard.finish_to_pending(dirty);
                    return;
                }
            }
        }
        let mut prep = self.prepare_range(first, last);
        if prep.fallback_dirty {
            let guard = self.claim_range(first, last);
            guard.finish_to_pending((first..last).collect());
            return;
        }
        let mut claim_spans = Vec::with_capacity(1 + prep.alias_runs.len());
        claim_spans.push((first, last));
        claim_spans.extend(prep.alias_runs.iter().copied());
        let guard = self.claim_many(&claim_spans);
        let mut dirty = Vec::new();
        self.drain_marked_dirty(first, last, &mut dirty);
        let mut extra_fb = Vec::new();
        for (r0, r1) in prep.reg_runs {
            if let Err(errno) = self.scan_run(r0, r1, &mut dirty) {
                self.recover_scan_error(r0, r1, errno, &mut dirty, &mut extra_fb);
            }
        }
        self.scan_aliases(&prep.alias_runs, &mut dirty);
        self.expand_reverse_aliases(&mut dirty);
        prep.fb_runs.extend(extra_fb);
        for (f0, f1) in prep.fb_runs {
            dirty.extend(guard_blocks_fallback(f0, f1));
        }
        guard.finish_to_pending(dirty);
    }

    pub(super) fn scan_for_ask_kernel(&self, first: usize, last: usize) -> Result<Vec<usize>, Vec<usize>> {
        if first >= last {
            return Ok(Vec::new());
        }
        if let Some(has_rev_aliases) = self.fast_path_ready(first, last) {
            let guard = self.claim_range(first, last);
            let mut dirty = Vec::new();
            match self.scan_run(first, last, &mut dirty) {
                Ok(()) => {
                    if has_rev_aliases && !dirty.is_empty() {
                        self.expand_reverse_aliases(&mut dirty);
                    }
                    guard.finish();
                    return Ok(dirty);
                }
                Err(errno) => {
                    let mut extra_fb = Vec::new();
                    self.recover_scan_error(first, last, errno, &mut dirty, &mut extra_fb);
                    for (f0, f1) in extra_fb {
                        dirty.extend(guard_blocks_fallback(f0, f1));
                    }
                    self.expand_reverse_aliases(&mut dirty);
                    guard.finish();
                    return Err(dirty);
                }
            }
        }
        let prep = self.prepare_range(first, last);
        if prep.fallback_dirty || !prep.fb_runs.is_empty() || !runs_covers(&prep.reg_runs, first, last) {
            return Err(Vec::new());
        }
        let mut claim_spans = Vec::with_capacity(1 + prep.alias_runs.len());
        claim_spans.push((first, last));
        claim_spans.extend(prep.alias_runs.iter().copied());
        let guard = self.claim_many(&claim_spans);
        let mut dirty = Vec::new();
        self.drain_marked_dirty(first, last, &mut dirty);
        let mut ok = true;
        let mut extra_fb = Vec::new();
        for (r0, r1) in prep.reg_runs {
            if let Err(errno) = self.scan_run(r0, r1, &mut dirty) {
                self.recover_scan_error(r0, r1, errno, &mut dirty, &mut extra_fb);
                ok = false;
            }
        }
        self.scan_aliases(&prep.alias_runs, &mut dirty);
        self.expand_reverse_aliases(&mut dirty);
        for (f0, f1) in extra_fb {
            dirty.extend(guard_blocks_fallback(f0, f1));
        }
        guard.finish();
        if ok { Ok(dirty) } else { Err(dirty) }
    }

    pub(super) fn views_mapped(&self, others: &[usize]) {
        let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
        for &block in others {
            if runs_contains(&s.registered, block) {
                if s.force_dirty.insert(block) {
                    ALIASES[1].fetch_add(1, Ordering::Relaxed);
                }
                s.recheck_aliases.insert(block);
            }
        }
    }

    pub(super) fn unguarded(&self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        let range = first..last;
        let mut s = self.state.write().unwrap_or_else(|e| e.into_inner());
        s.remap_gen = s.remap_gen.wrapping_add(1);
        let removed = runs_remove(&mut s.registered, first, last);
        for (r0, r1) in removed {
            runs_insert(&mut s.remapped_once, r0, r1);
        }
        if !s.alias_registered.is_empty() {
            let gone: Vec<usize> = s.alias_registered.range(range.clone()).copied().collect();
            for b in gone {
                s.alias_registered.remove(&b);
            }
        }
        if !s.fallback.is_empty() {
            let gone: Vec<usize> = s.fallback.range(range.clone()).copied().collect();
            for b in gone {
                s.fallback.remove(&b);
            }
        }
        if !s.force_dirty.is_empty() {
            let gone: Vec<usize> = s.force_dirty.range(range.clone()).copied().collect();
            for b in gone {
                s.force_dirty.remove(&b);
            }
        }
        if !s.recheck_aliases.is_empty() {
            let gone: Vec<usize> = s.recheck_aliases.range(range.clone()).copied().collect();
            for b in gone {
                s.recheck_aliases.remove(&b);
            }
        }
        if !s.alias_of.is_empty() {
            let keys: Vec<usize> = s.alias_of.range(range.clone()).map(|(&b, _)| b).collect();
            for b in keys {
                for a in s.alias_of.remove(&b).unwrap_or_default() {
                    if let Some(shown) = s.alias.get_mut(&a) {
                        shown.remove(&b);
                        if shown.is_empty() {
                            s.alias.remove(&a);
                        }
                    }
                }
            }
        }
        if !s.alias.is_empty() {
            let keys: Vec<usize> = s.alias.range(range).map(|(&a, _)| a).collect();
            for a in keys {
                for b in s.alias.remove(&a).unwrap_or_default() {
                    if let Some(set) = s.alias_of.get_mut(&b) {
                        set.remove(&a);
                        if set.is_empty() {
                            s.alias_of.remove(&b);
                        }
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn is_block_registered(&self, block: usize) -> bool {
        runs_contains(&self.state.read().unwrap_or_else(|e| e.into_inner()).registered, block)
    }

    #[cfg(test)]
    pub(super) fn is_block_fallback(&self, block: usize) -> bool {
        self.state.read().unwrap_or_else(|e| e.into_inner()).fallback.contains(&block)
    }
}
