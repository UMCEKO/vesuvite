use std::fmt;
use std::sync::Mutex;

pub const VA_TOMBSTONES: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VaKind {
    #[default]
    Buffer,
    BufferRtPooled,
    UploadCard,
    DescriptorBuffer,
    Blas,
    Tlas,
    Imported,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tombstone {
    pub kind: VaKind,
    pub handle: u64,
    pub va_start: u64,
    pub va_end: u64,
    pub label: &'static str,
    pub destroyed_at_submit_seq: u64,
}

pub struct VaTombstones {
    enabled: bool,
    ring: Mutex<([Tombstone; VA_TOMBSTONES], u64)>,
}

impl VaTombstones {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ring: Mutex::new(([Tombstone::default(); VA_TOMBSTONES], 0)),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn record(&self, t: Tombstone) {
        if !self.enabled {
            return;
        }
        let mut g = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let idx = (g.1 % VA_TOMBSTONES as u64) as usize;
        g.0[idx] = t;
        g.1 += 1;
    }

    pub fn snapshot(&self) -> Vec<Tombstone> {
        let g = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let written = g.1;
        let count = written.min(VA_TOMBSTONES as u64);
        (0..count)
            .map(|back| {
                let idx = ((written - 1 - back) % VA_TOMBSTONES as u64) as usize;
                g.0[idx]
            })
            .filter(|t| !(t.va_end == 0 && t.handle == 0))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveHit {
    pub kind: VaKind,
    pub handle: u64,
    pub base: u64,
    pub size: u64,
    pub label: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveNeighbors {
    pub hit: Option<LiveHit>,
    pub below: Option<LiveHit>,
    pub above: Option<LiveHit>,
    pub busy: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaVerdict {
    Alive {
        hit: LiveHit,
        delta: u64,
    },
    Destroyed {
        tomb: Tombstone,
        delta: u64,
        newer_live: bool,
    },
    Unmapped {
        nearest_live: Option<(LiveHit, i64)>,
        nearest_dead: Option<(Tombstone, i64)>,
    },
    Unknown,
}

struct SignedHex(i64);

impl fmt::Display for SignedHex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sign = if self.0 < 0 { '-' } else { '+' };
        write!(f, "{sign}{:#x}", self.0.unsigned_abs())
    }
}

impl fmt::Display for VaVerdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Alive { hit, delta } => write!(
                f,
                "ALIVE kind={:?} label={} handle={:#x} base={:#x} size={:#x} delta=+{:#x}",
                hit.kind, hit.label, hit.handle, hit.base, hit.size, delta
            ),
            Self::Destroyed {
                tomb,
                delta,
                newer_live,
            } => {
                write!(
                    f,
                    "DESTROYED(submit_seq={}) kind={:?} label={} handle={:#x} range={:#x}..{:#x} delta=+{:#x}",
                    tomb.destroyed_at_submit_seq,
                    tomb.kind,
                    tomb.label,
                    tomb.handle,
                    tomb.va_start,
                    tomb.va_end,
                    delta
                )?;
                if *newer_live {
                    f.write_str(" [reused_live]")?;
                }
                Ok(())
            }
            Self::Unmapped {
                nearest_live,
                nearest_dead,
            } => {
                f.write_str("UNMAPPED (nearest_live=")?;
                match nearest_live {
                    Some((hit, d)) => write!(
                        f,
                        "{:?}:{}@{:#x}+{:#x} delta={}",
                        hit.kind,
                        hit.label,
                        hit.base,
                        hit.size,
                        SignedHex(*d)
                    )?,
                    None => f.write_str("none")?,
                }
                f.write_str(" nearest_dead=")?;
                match nearest_dead {
                    Some((t, d)) => write!(
                        f,
                        "{:?}:{}@{:#x}..{:#x}(submit_seq={}) delta={}",
                        t.kind,
                        t.label,
                        t.va_start,
                        t.va_end,
                        t.destroyed_at_submit_seq,
                        SignedHex(*d)
                    )?,
                    None => f.write_str("none")?,
                }
                f.write_str(")")
            }
            Self::Unknown => f.write_str("UNKNOWN"),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FaultAddrSummary {
    pub ip_unknown_count: u32,
    pub ip_unknown_sample: [u64; 4],
    pub ip_unknown_sample_len: u8,
    pub others: Vec<(i32, u64, u64, u32)>,
}

fn signed_dist(unsigned: u64, negative: bool) -> i64 {
    let mag = i64::try_from(unsigned).unwrap_or(i64::MAX);
    if negative { -mag } else { mag }
}

fn live_overlaps(hit: &LiveHit, start: u64, end: u64) -> bool {
    hit.base < end && hit.base.saturating_add(hit.size) > start
}

fn nearest_live_hit(va: u64, live: &LiveNeighbors) -> Option<(LiveHit, i64)> {
    let below = live
        .below
        .map(|h| (h, signed_dist(va.saturating_sub(h.base.saturating_add(h.size)), false)));
    let above = live
        .above
        .map(|h| (h, signed_dist(h.base.saturating_sub(va), true)));
    match (below, above) {
        (Some(b), Some(a)) => Some(if a.1.unsigned_abs() < b.1.unsigned_abs() { a } else { b }),
        (b, a) => b.or(a),
    }
}

fn nearest_tombstone(va: u64, tombs: &[Tombstone]) -> Option<(Tombstone, i64)> {
    let mut best: Option<(Tombstone, i64)> = None;
    for t in tombs {
        let d = if va < t.va_start {
            signed_dist(t.va_start - va, true)
        } else {
            signed_dist(va.saturating_sub(t.va_end), false)
        };
        if best.is_none_or(|(_, bd)| d.unsigned_abs() < bd.unsigned_abs()) {
            best = Some((*t, d));
        }
    }
    best
}

pub fn resolve_va(va: u64, live: &LiveNeighbors, tombs: &[Tombstone]) -> VaVerdict {
    if let Some(hit) = live.hit {
        return VaVerdict::Alive {
            hit,
            delta: va.saturating_sub(hit.base),
        };
    }
    if let Some(t) = tombs.iter().find(|t| va >= t.va_start && va < t.va_end) {
        let newer_live = [live.below, live.above]
            .into_iter()
            .flatten()
            .any(|h| live_overlaps(&h, t.va_start, t.va_end));
        return VaVerdict::Destroyed {
            tomb: *t,
            delta: va - t.va_start,
            newer_live,
        };
    }
    let nearest_live = nearest_live_hit(va, live);
    let nearest_dead = nearest_tombstone(va, tombs);
    if live.busy && nearest_live.is_none() && nearest_dead.is_none() {
        return VaVerdict::Unknown;
    }
    VaVerdict::Unmapped {
        nearest_live,
        nearest_dead,
    }
}

pub fn summarize_fault_addresses(addrs: &[(i32, u64, u64)]) -> FaultAddrSummary {
    let ip_unknown_raw = ash::vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_UNKNOWN.as_raw();
    let mut out = FaultAddrSummary::default();
    let mut index: std::collections::HashMap<(i32, u64, u64), usize> =
        std::collections::HashMap::new();
    for &(ty, addr, precision) in addrs {
        if ty == ip_unknown_raw {
            out.ip_unknown_count = out.ip_unknown_count.saturating_add(1);
            let len = usize::from(out.ip_unknown_sample_len);
            if len < out.ip_unknown_sample.len() && !out.ip_unknown_sample[..len].contains(&addr) {
                out.ip_unknown_sample[len] = addr;
                out.ip_unknown_sample_len += 1;
            }
            continue;
        }
        let masked = if precision.is_power_of_two() && precision > 1 {
            addr & !(precision - 1)
        } else {
            addr
        };
        match index.get(&(ty, masked, precision)) {
            Some(&i) => out.others[i].3 = out.others[i].3.saturating_add(1),
            None => {
                index.insert((ty, masked, precision), out.others.len());
                out.others.push((ty, masked, precision, 1));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tomb(n: u64) -> Tombstone {
        Tombstone {
            handle: n,
            va_start: n * 0x1000,
            va_end: n * 0x1000 + 0x1000,
            ..Default::default()
        }
    }

    #[test]
    fn disabled_records_nothing() {
        let t = VaTombstones::new(false);
        assert!(!t.is_enabled());
        t.record(tomb(1));
        assert!(t.snapshot().is_empty());
    }

    #[test]
    fn snapshot_is_newest_first_and_wraps() {
        let t = VaTombstones::new(true);
        assert!(t.snapshot().is_empty());
        for n in 1..=(VA_TOMBSTONES as u64 + 3) {
            t.record(tomb(n));
        }
        let s = t.snapshot();
        assert_eq!(s.len(), VA_TOMBSTONES);
        assert_eq!(s[0].handle, VA_TOMBSTONES as u64 + 3);
        assert_eq!(s[VA_TOMBSTONES - 1].handle, 4);
    }

    fn live_hit(base: u64, size: u64) -> LiveHit {
        LiveHit {
            kind: VaKind::Buffer,
            handle: 0xB0,
            base,
            size,
            label: "live",
        }
    }

    fn dead(start: u64, end: u64, seq: u64) -> Tombstone {
        Tombstone {
            kind: VaKind::Blas,
            handle: 0xD0 + seq,
            va_start: start,
            va_end: end,
            label: "dead",
            destroyed_at_submit_seq: seq,
        }
    }

    fn no_live() -> LiveNeighbors {
        LiveNeighbors {
            hit: None,
            below: None,
            above: None,
            busy: false,
        }
    }

    #[test]
    fn resolve_alive_reports_exact_delta() {
        let hit = live_hit(0x10_000, 0x1000);
        let live = LiveNeighbors {
            hit: Some(hit),
            ..no_live()
        };
        assert_eq!(
            resolve_va(0x10_0a0, &live, &[]),
            VaVerdict::Alive { hit, delta: 0xa0 }
        );
    }

    #[test]
    fn resolve_destroyed_reports_submit_seq_and_delta() {
        let t = dead(0x20_000, 0x21_000, 77);
        match resolve_va(0x20_123, &no_live(), &[t]) {
            VaVerdict::Destroyed {
                tomb,
                delta,
                newer_live,
            } => {
                assert_eq!(tomb.destroyed_at_submit_seq, 77);
                assert_eq!(delta, 0x123);
                assert!(!newer_live);
            }
            other => panic!("unexpected verdict {other:?}"),
        }
        assert!(matches!(
            resolve_va(0x21_000, &no_live(), &[t]),
            VaVerdict::Unmapped { .. }
        ));
    }

    #[test]
    fn resolve_destroyed_flags_reused_live_range() {
        let t = dead(0x20_000, 0x21_000, 5);
        let live = LiveNeighbors {
            above: Some(live_hit(0x20_800, 0x1000)),
            ..no_live()
        };
        assert!(matches!(
            resolve_va(0x20_100, &live, &[t]),
            VaVerdict::Destroyed {
                newer_live: true,
                ..
            }
        ));
    }

    #[test]
    fn resolve_unmapped_reports_nearest_live_and_dead() {
        let below = live_hit(0x1000, 0x1000);
        let above = live_hit(0x9000, 0x1000);
        let live = LiveNeighbors {
            below: Some(below),
            above: Some(above),
            ..no_live()
        };
        let near = dead(0x4000, 0x4100, 3);
        let far = dead(0x100, 0x200, 2);
        match resolve_va(0x5000, &live, &[far, near]) {
            VaVerdict::Unmapped {
                nearest_live,
                nearest_dead,
            } => {
                assert_eq!(nearest_live, Some((below, 0x5000 - 0x2000)));
                assert_eq!(nearest_dead, Some((near, 0x5000 - 0x4100)));
            }
            other => panic!("unexpected verdict {other:?}"),
        }
        match resolve_va(0x8f00, &live, &[]) {
            VaVerdict::Unmapped {
                nearest_live,
                nearest_dead,
            } => {
                assert_eq!(nearest_live, Some((above, -0x100)));
                assert_eq!(nearest_dead, None);
            }
            other => panic!("unexpected verdict {other:?}"),
        }
    }

    #[test]
    fn resolve_unknown_only_when_busy_and_nothing_known() {
        let busy = LiveNeighbors {
            busy: true,
            ..no_live()
        };
        assert_eq!(resolve_va(0x1234, &busy, &[]), VaVerdict::Unknown);
        assert!(matches!(
            resolve_va(0x1234, &no_live(), &[]),
            VaVerdict::Unmapped {
                nearest_live: None,
                nearest_dead: None
            }
        ));
    }

    #[test]
    fn live_allocation_beats_overlapping_tombstone() {
        let hit = live_hit(0x30_000, 0x2000);
        let live = LiveNeighbors {
            hit: Some(hit),
            ..no_live()
        };
        let t = dead(0x30_000, 0x32_000, 9);
        assert_eq!(
            resolve_va(0x30_010, &live, &[t]),
            VaVerdict::Alive { hit, delta: 0x10 }
        );
    }

    #[test]
    fn newer_tombstone_beats_older_overlapping_tombstone() {
        let ring = VaTombstones::new(true);
        ring.record(dead(0x40_000, 0x42_000, 1));
        ring.record(dead(0x40_000, 0x41_000, 2));
        let tombs = ring.snapshot();
        match resolve_va(0x40_800, &no_live(), &tombs) {
            VaVerdict::Destroyed { tomb, .. } => assert_eq!(tomb.destroyed_at_submit_seq, 2),
            other => panic!("unexpected verdict {other:?}"),
        }
    }

    #[test]
    fn verdict_display_is_stable() {
        let hit = live_hit(0x1000, 0x100);
        assert_eq!(
            VaVerdict::Alive { hit, delta: 0x10 }.to_string(),
            "ALIVE kind=Buffer label=live handle=0xb0 base=0x1000 size=0x100 delta=+0x10"
        );
        let t = dead(0x2000, 0x3000, 4);
        let s = VaVerdict::Destroyed {
            tomb: t,
            delta: 0x20,
            newer_live: true,
        }
        .to_string();
        assert_eq!(
            s,
            "DESTROYED(submit_seq=4) kind=Blas label=dead handle=0xd4 range=0x2000..0x3000 delta=+0x20 [reused_live]"
        );
        assert_eq!(VaVerdict::Unknown.to_string(), "UNKNOWN");
        let u = VaVerdict::Unmapped {
            nearest_live: Some((hit, -0x10)),
            nearest_dead: None,
        }
        .to_string();
        assert!(u.starts_with("UNMAPPED (nearest_live=Buffer:live@0x1000+0x100 delta=-0x10"));
        assert!(u.ends_with("nearest_dead=none)"));
    }

    #[test]
    fn summarize_collapses_ip_unknown_flood() {
        let ip = ash::vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_UNKNOWN.as_raw();
        let addrs: Vec<(i32, u64, u64)> = (0..829u64)
            .map(|i| (ip, 0x7000_0000 + (i % 6) * 0x40, 0))
            .collect();
        let s = summarize_fault_addresses(&addrs);
        assert_eq!(s.ip_unknown_count, 829);
        assert!(s.others.is_empty());
        let unique: std::collections::HashSet<u64> = s.ip_unknown_sample.iter().copied().collect();
        assert_eq!(unique.len(), 4);
        assert!(s.ip_unknown_sample.iter().all(|a| (0x7000_0000..=0x7000_0140).contains(a)));
    }

    #[test]
    fn summarize_keeps_zero_ip_unknown_sample() {
        let ip = ash::vk::DeviceFaultAddressTypeEXT::INSTRUCTION_POINTER_UNKNOWN.as_raw();
        let s = summarize_fault_addresses(&[(ip, 0, 0), (ip, 0, 0), (ip, 0x40, 0)]);
        assert_eq!(s.ip_unknown_count, 3);
        assert_eq!(s.ip_unknown_sample_len, 2);
        assert!(s.ip_unknown_sample[..usize::from(s.ip_unknown_sample_len)].contains(&0));
    }

    #[test]
    fn summarize_masks_and_dedups_non_ip_addresses() {
        let read = ash::vk::DeviceFaultAddressTypeEXT::READ_INVALID.as_raw();
        let write = ash::vk::DeviceFaultAddressTypeEXT::WRITE_INVALID.as_raw();
        let addrs = [
            (read, 0x1234_5678, 0x1000),
            (read, 0x1234_5fff, 0x1000),
            (read, 0x1234_6000, 0x1000),
            (write, 0x1234_5678, 0x1000),
            (read, 0x1234_5678, 3),
            (read, 0x1234_5678, 1),
        ];
        let s = summarize_fault_addresses(&addrs);
        assert_eq!(s.ip_unknown_count, 0);
        assert_eq!(
            s.others,
            vec![
                (read, 0x1234_5000, 0x1000, 2),
                (read, 0x1234_6000, 0x1000, 1),
                (write, 0x1234_5000, 0x1000, 1),
                (read, 0x1234_5678, 3, 1),
                (read, 0x1234_5678, 1, 1),
            ]
        );
    }
}
