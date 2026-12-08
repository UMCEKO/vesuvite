#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SyncConfig {
    pub(super) frame_latency: u32,
    pub(super) no_late_signal: bool,
    pub(super) sync_backs: bool,
    pub(super) sync_mapped: bool,
}

impl SyncConfig {
    pub(super) fn settles_backs(self) -> bool {
        self.sync_backs
    }
}

pub(super) fn backs_span(row: usize, rows: usize, pitch: usize) -> usize {
    if row == 0 || rows == 0 {
        return 0;
    }
    rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SettleMode {
    Async,
    Reaped,
    Inline,
    PerList,
}

pub(super) fn needs_readback_settle(cfg: SyncConfig, has_backs: bool, has_mapped: bool) -> bool {
    (cfg.settles_backs() && has_backs) || (cfg.sync_mapped && has_mapped)
}

pub(super) fn plan_settle(per_list: bool, sync_submit: bool, has_dump: bool, readback: bool) -> SettleMode {
    if per_list {
        SettleMode::PerList
    } else if sync_submit || has_dump {
        SettleMode::Inline
    } else if readback {
        SettleMode::Reaped
    } else {
        SettleMode::Async
    }
}

pub(super) fn resolve_sync_config(
    frame_latency_env: Option<&str>,
    sync_mode_env: Option<&str>,
    slot_count: u32,
    capture_world: bool,
    sync_submit: bool,
) -> SyncConfig {
    let mut no_late_signal = false;
    let mut sync_backs = false;
    let mut sync_mapped = false;
    if let Some(raw) = sync_mode_env {
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if tok.eq_ignore_ascii_case("nolatesig") {
                no_late_signal = true;
                sync_backs = true;
                sync_mapped = true;
            } else if tok.eq_ignore_ascii_case("both") {
                sync_backs = true;
                sync_mapped = true;
            } else if tok.eq_ignore_ascii_case("backs") {
                sync_backs = true;
            } else if tok.eq_ignore_ascii_case("mapped") {
                sync_mapped = true;
            }
        }
    }
    let requested = larp_gpu_abi::requested_frame_latency(frame_latency_env, sync_mode_env);
    let frame_latency = if capture_world || sync_submit {
        0
    } else {
        requested.min(slot_count.saturating_sub(1))
    };
    SyncConfig { frame_latency, no_late_signal, sync_backs, sync_mapped }
}

pub(super) fn retire_present_lag(slot_count: u32) -> u64 {
    u64::from(slot_count).max(2)
}

pub(super) fn sync_submit_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_SYNC_SUBMIT").is_ok_and(|v| v == "1"))
}

pub(super) fn capture_world_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_CAPTURE_WORLD").is_some())
}

pub(super) fn frame_latency_env() -> Option<&'static str> {
    static VAL: OnceLock<Option<String>> = OnceLock::new();
    VAL.get_or_init(|| std::env::var("LARP_FRAME_LATENCY").ok()).as_deref()
}

pub(super) fn sync_mode() -> &'static str {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("LARP_SYNC_MODE").unwrap_or_default())
}

pub(crate) fn late() -> bool {
    !sync_submit_on()
}

pub(crate) fn settle_for_fence() {
    if let Some(h) = host() {
        h.wait_idle();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FenceSettleTarget {
    None,
    WaitReaped(u64),
    WaitReaping,
    WaitIdle,
}

pub(super) fn find_fence_settle_target(
    q: &InFlightQueue,
    fence: usize,
    value: u64,
    fence_addr: usize,
) -> FenceSettleTarget {
    let mut write_fence = 0u64;
    for entry in &q.entries {
        if entry.signals.iter().any(|&(f, v)| f == fence && v >= value) {
            return FenceSettleTarget::WaitReaped(entry.fence_val);
        }
        if fence_addr != 0
            && entry.writes.iter().any(|&(at, _, n)| at < fence_addr.saturating_add(8) && fence_addr < at.saturating_add(n))
        {
            write_fence = write_fence.max(entry.fence_val);
        }
    }
    if q.reaping {
        FenceSettleTarget::WaitReaping
    } else if write_fence > 0 {
        FenceSettleTarget::WaitReaped(write_fence)
    } else if !q.entries.is_empty() {
        FenceSettleTarget::WaitIdle
    } else {
        FenceSettleTarget::None
    }
}

pub(super) fn fence_after_in_queue(q: &InFlightQueue, fence: usize, value: u64) -> [u64; 2] {
    match find_fence_settle_target(q, fence, value, 0) {
        FenceSettleTarget::WaitReaped(v) => [v, 0],
        FenceSettleTarget::None | FenceSettleTarget::WaitReaping | FenceSettleTarget::WaitIdle => [0; 2],
    }
}

pub(crate) fn fence_after(fence: usize, value: u64) -> [u64; 2] {
    let Some(h) = host() else {
        return [0; 2];
    };
    let q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    fence_after_in_queue(&q, fence, value)
}

pub(crate) fn value_force_after() -> [u64; 2] {
    host().map_or([0; 2], |h| [h.fence_value.load(Ordering::Acquire), 0])
}

pub(crate) fn reap_completed() {
    if let Some(h) = host() {
        h.reap_in_flight();
    }
}

pub(crate) fn settle_for_fence_value(fence: usize, value: u64, fence_addr: usize) {
    let Some(h) = host() else {
        return;
    };
    for _ in 0..4 {
        if crate::fence::value(fence as crate::object::This) >= value {
            return;
        }
        let target = {
            let q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            find_fence_settle_target(&q, fence, value, fence_addr)
        };
        match target {
            FenceSettleTarget::None => return,
            FenceSettleTarget::WaitReaped(v) => {
                h.wait_reaped(v);
                return;
            }
            FenceSettleTarget::WaitIdle => {
                h.wait_idle();
                return;
            }
            FenceSettleTarget::WaitReaping => drop(h.reap_lock.lock().unwrap_or_else(|e| e.into_inner())),
        }
    }
    if crate::fence::value(fence as crate::object::This) < value {
        h.wait_idle();
    }
}

pub(crate) fn settle_for_suspend() {
    settle_for_fence();
}

#[cfg(test)]
pub(crate) fn set_line_landing(_landing: bool) {}

pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let Some(h) = host() else {
        return false;
    };
    if h.sync_config.no_late_signal {
        return false;
    }
    let mut q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    let routed = route_late_signal(&mut q, fence, value);
    if routed {
        PROF_LATE_SIGNALS.fetch_add(1, Ordering::Relaxed);
    }
    routed
}

pub(super) fn route_late_signal(q: &mut InFlightQueue, fence: usize, value: u64) -> bool {
    if let Some(last) = q.entries.back_mut() {
        last.signals.push((fence, value));
        true
    } else if q.reaping {
        q.reaping_signals.push((fence, value));
        true
    } else {
        false
    }
}

static LATE_MET_EXACT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_late_met_exact() -> u64 {
    LATE_MET_EXACT.swap(0, Ordering::Relaxed)
}

fn overlaps(at: usize, n: usize, address: usize, end: usize) -> bool {
    at < end && address < at.saturating_add(n)
}

fn exact_value(what: crate::queue::Written, at: usize, n: usize, address: usize, bytes: usize) -> Option<u64> {
    match what {
        crate::queue::Written::Value(v) if at == address && n >= bytes => Some(v),
        _ => None,
    }
}

pub(super) fn match_exact_in_flight(q: &InFlightQueue, wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let (address, bytes) = wait.place();
    match_exact_in_flight_at(q, address, bytes, |v| wait.holds_for(v))
}

pub(super) fn match_exact_in_flight_at(
    q: &InFlightQueue,
    address: usize,
    bytes: usize,
    holds_for: impl Fn(u64) -> bool,
) -> Option<[u64; 2]> {
    let holds = |&(at, what, n): &(usize, crate::queue::Written, usize)| {
        exact_value(what, at, n, address, bytes).is_some_and(&holds_for)
    };
    if q.reaping_writes.iter().any(holds) {
        return Some([0; 2]);
    }
    let entry = q.entries.iter().find(|entry| entry.writes.iter().any(holds))?;
    LATE_MET_EXACT.fetch_add(1, Ordering::Relaxed);
    Some([entry.fence_val, 0])
}

pub(crate) fn late_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let h = host()?;
    let (address, bytes) = wait.place();
    let end = address.saturating_add(bytes);
    let (settle_fence, wait_reaping) = {
        let q = h.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(after) = match_exact_in_flight(&q, wait) {
            return Some(after);
        }
        let mut unsure_fence = 0u64;
        let mut unsure_reaping = false;
        for &(at, what, n) in &q.reaping_writes {
            if overlaps(at, n, address, end) && exact_value(what, at, n, address, bytes).is_none() {
                unsure_reaping = true;
            }
        }
        for &(_, a, e) in &q.reaping_ranges {
            if a < end && e > address {
                unsure_reaping = true;
            }
        }
        for entry in q.entries.iter() {
            for &(at, what, n) in &entry.writes {
                if overlaps(at, n, address, end) && exact_value(what, at, n, address, bytes).is_none() {
                    unsure_fence = unsure_fence.max(entry.fence_val);
                }
            }
            for &(_, a, len) in &entry.gpu_writes {
                if a < end && a.saturating_add(len) > address {
                    unsure_fence = unsure_fence.max(entry.fence_val);
                }
            }
            for &(_, dst, [row, rows, pitch]) in &entry.backs {
                let len = backs_span(row, rows, pitch);
                if dst < end && dst.saturating_add(len) > address {
                    unsure_fence = unsure_fence.max(entry.fence_val);
                }
            }
        }
        (unsure_fence, unsure_reaping || q.reaping)
    };
    if settle_fence > 0 {
        let wt = Instant::now();
        h.wait_reaped(settle_fence);
        PROF_WAIT_LATE_MET_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        return wait.met().then_some([0; 2]);
    }
    if wait_reaping {
        let wt = Instant::now();
        drop(h.reap_lock.lock().unwrap_or_else(|e| e.into_inner()));
        PROF_WAIT_LATE_MET_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        return wait.met().then_some([0; 2]);
    }
    None
}

pub(crate) fn copy_line(_frames: f64) {}

pub(crate) fn watch_shown(_object: usize, _shape: String) {}

pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, _title_dst: bool) {
    if len == 0 || (dst as usize) < 0x10000 || (src as usize) < 0x10000 {
        return;
    }
    if !crate::safecopy::copy_known(src, dst, len) {
        tracing::debug!(src = src as usize, dst = dst as usize, len, "copy_mapped: faulted");
    }
}

pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    copy_mapped(dst, src, len, false);
}

pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    if dst.is_empty() {
        return true;
    }
    if (src as usize) < 0x10000 {
        return false;
    }
    crate::safecopy::copy_known(src, dst.as_mut_ptr(), dst.len())
}

pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    read_into(src, dst)
}
