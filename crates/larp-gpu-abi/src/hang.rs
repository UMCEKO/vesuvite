use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::FenceHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HangReason {
    DeviceLost,
    Stall { fence: FenceHandle, value: u64 },
    Error,
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HangGate {
    Dump,
    Notice { suppressed: u64 },
    Silent,
}

pub const HANG_STALL_DUMP_CAP: u32 = 8;

const STALL_SLOTS: usize = 8;

pub struct HangLatch {
    lost_dumped: AtomicBool,
    lost_repeats: AtomicU64,
    error_dumped: AtomicBool,
    stall_dumps: AtomicU32,
    stall_notice: AtomicBool,
    stalls: Mutex<[Option<(FenceHandle, u64)>; STALL_SLOTS]>,
}

impl HangLatch {
    pub const fn new() -> Self {
        Self {
            lost_dumped: AtomicBool::new(false),
            lost_repeats: AtomicU64::new(0),
            error_dumped: AtomicBool::new(false),
            stall_dumps: AtomicU32::new(0),
            stall_notice: AtomicBool::new(false),
            stalls: Mutex::new([None; STALL_SLOTS]),
        }
    }

    pub fn lost_latched(&self) -> bool {
        self.lost_dumped.load(Ordering::Acquire)
    }

    pub fn gate(&self, reason: HangReason) -> HangGate {
        match reason {
            HangReason::DeviceLost => {
                if self
                    .lost_dumped
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return HangGate::Dump;
                }
                self.lost_repeat()
            }
            _ if self.lost_latched() => self.lost_repeat(),
            HangReason::Stall { fence, value } => self.gate_stall(fence, value),
            HangReason::Error => {
                if self
                    .error_dumped
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    HangGate::Dump
                } else {
                    HangGate::Silent
                }
            }
            HangReason::Manual => HangGate::Dump,
        }
    }

    fn lost_repeat(&self) -> HangGate {
        if self.lost_repeats.fetch_add(1, Ordering::AcqRel) == 0 {
            HangGate::Notice { suppressed: 1 }
        } else {
            HangGate::Silent
        }
    }

    fn gate_stall(&self, fence: FenceHandle, value: u64) -> HangGate {
        let mut slots = self.stalls.lock().unwrap_or_else(|e| e.into_inner());
        let found = slots
            .iter()
            .position(|s| matches!(s, Some((f, _)) if *f == fence));
        if let Some(i) = found
            && let Some((_, prev)) = slots[i]
            && value <= prev
        {
            return HangGate::Silent;
        }
        let dumps = self.stall_dumps.load(Ordering::Acquire);
        if dumps >= HANG_STALL_DUMP_CAP {
            return if self
                .stall_notice
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                HangGate::Notice { suppressed: 1 }
            } else {
                HangGate::Silent
            };
        }
        let slot = found
            .or_else(|| slots.iter().position(Option::is_none))
            .unwrap_or(dumps as usize % STALL_SLOTS);
        slots[slot] = Some((fence, value));
        self.stall_dumps.store(dumps + 1, Ordering::Release);
        HangGate::Dump
    }
}

impl Default for HangLatch {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fence(n: u32) -> FenceHandle {
        FenceHandle::from_parts(n, 1)
    }

    fn stall(n: u32, value: u64) -> HangReason {
        HangReason::Stall {
            fence: fence(n),
            value,
        }
    }

    #[test]
    fn device_lost_dumps_once_then_notice_then_silent() {
        let latch = HangLatch::new();
        assert!(!latch.lost_latched());
        assert_eq!(latch.gate(HangReason::DeviceLost), HangGate::Dump);
        assert!(latch.lost_latched());
        assert_eq!(
            latch.gate(HangReason::DeviceLost),
            HangGate::Notice { suppressed: 1 }
        );
        for _ in 0..100 {
            assert_eq!(latch.gate(HangReason::DeviceLost), HangGate::Silent);
        }
    }

    #[test]
    fn stall_dedupes_same_and_lower_values() {
        let latch = HangLatch::new();
        assert_eq!(latch.gate(stall(1, 10)), HangGate::Dump);
        assert_eq!(latch.gate(stall(1, 10)), HangGate::Silent);
        assert_eq!(latch.gate(stall(1, 9)), HangGate::Silent);
        assert_eq!(latch.gate(stall(1, 11)), HangGate::Dump);
        assert_eq!(latch.gate(stall(2, 1)), HangGate::Dump);
        assert_eq!(latch.gate(stall(2, 1)), HangGate::Silent);
    }

    #[test]
    fn stall_cap_gives_one_notice_then_silent() {
        let latch = HangLatch::new();
        for i in 0..HANG_STALL_DUMP_CAP {
            assert_eq!(latch.gate(stall(i + 1, 5)), HangGate::Dump);
        }
        assert_eq!(
            latch.gate(stall(100, 5)),
            HangGate::Notice { suppressed: 1 }
        );
        assert_eq!(latch.gate(stall(101, 5)), HangGate::Silent);
        assert_eq!(latch.gate(stall(1, 6)), HangGate::Silent);
    }

    #[test]
    fn stall_distinct_from_handle_zero_index() {
        let latch = HangLatch::new();
        assert_eq!(latch.gate(stall(0, 1)), HangGate::Dump);
        assert_eq!(latch.gate(stall(0, 1)), HangGate::Silent);
        assert_eq!(latch.gate(stall(1, 1)), HangGate::Dump);
    }

    #[test]
    fn manual_after_device_lost_is_suppressed() {
        let latch = HangLatch::new();
        assert_eq!(latch.gate(HangReason::DeviceLost), HangGate::Dump);
        assert_eq!(
            latch.gate(HangReason::Manual),
            HangGate::Notice { suppressed: 1 }
        );
        assert_eq!(latch.gate(HangReason::Manual), HangGate::Silent);
        assert_eq!(latch.gate(stall(1, 1)), HangGate::Silent);
        assert_eq!(latch.gate(HangReason::Error), HangGate::Silent);
    }

    #[test]
    fn manual_before_device_lost_dumps_repeatedly() {
        let latch = HangLatch::new();
        for _ in 0..5 {
            assert_eq!(latch.gate(HangReason::Manual), HangGate::Dump);
        }
        assert_eq!(latch.gate(HangReason::DeviceLost), HangGate::Dump);
        assert_eq!(latch.gate(HangReason::Manual), HangGate::Notice { suppressed: 1 });
    }

    #[test]
    fn error_dumps_once_then_silent() {
        let latch = HangLatch::new();
        assert_eq!(latch.gate(HangReason::Error), HangGate::Dump);
        for _ in 0..10 {
            assert_eq!(latch.gate(HangReason::Error), HangGate::Silent);
        }
    }

    #[test]
    fn independent_latches_do_not_interfere() {
        let a = HangLatch::new();
        let b = HangLatch::default();
        assert_eq!(a.gate(HangReason::DeviceLost), HangGate::Dump);
        assert!(!b.lost_latched());
        assert_eq!(b.gate(HangReason::DeviceLost), HangGate::Dump);
        assert_eq!(
            a.gate(HangReason::Error),
            HangGate::Notice { suppressed: 1 }
        );
        assert_eq!(
            b.gate(HangReason::Error),
            HangGate::Notice { suppressed: 1 }
        );
        let c = HangLatch::new();
        assert_eq!(c.gate(HangReason::Error), HangGate::Dump);
    }
}
