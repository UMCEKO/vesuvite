#[allow(unused_imports)]
use super::*;

/// A GPU wait for a memory value: the list's commands after it run when
/// the value at `address` compares as asked with `reference`. Only
/// 32-bit waits mask the observed word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    pub(super) address: u64,
    pub(super) comparison: u32,
    pub(super) reference: u64,
    pub(super) mask: Option<u32>,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (several
    /// runs: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in one run found it in this question).
    pub(crate) fn met(&self) -> bool {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    pub(super) fn holds(&self) -> bool {
        let (address, bytes) = self.place();
        if address == 0 {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// The raw value at the address now, if the memory is there: for the
    /// stall report.
    pub(crate) fn now(&self) -> Option<u64> {
        let (address, bytes) = self.place();
        let mut raw = [0u8; 8];
        (address != 0 && crate::host::read_into(address as *const u8, &mut raw[..bytes]))
            .then(|| u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.mask.is_some() { 4 } else { 8 })
    }

    /// Whether the wait is met with `value` at its address.
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let value = self.mask.map_or(value, |mask| u64::from(value as u32 & mask));
        let reference = self.reference;
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

pub(super) fn wait_for(this: This, address: u64, comparison: u32, reference: u64, mask: Option<u32>) {
    let _zone = larp_tracy::zone_fine!("list: wait for a memory value");
    let wait = ValueWait {
        address,
        comparison,
        reference,
        mask,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::debug!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            ?mask,
            met = wait.met(),
            "command lists: a list waits for a memory value"
        );
    }
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} mask {mask:#x?} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    cut(this, wait);
}
pub(super) extern "win64" fn wait_value(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    wait_for(this, address, comparison, u64::from(reference), Some(mask));
}
pub(super) extern "win64" fn wait_value64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    _flags: u32,
) {
    wait_for(this, address, comparison, reference, None);
}

/// The enhanced barriers `(group count, groups)`: the title's barrier
/// groups, PC `D3D12_BARRIER_GROUP`s of buffer and texture barriers,
/// passed to the host: the buffer barriers as global barriers with their
/// syncs and accesses, the texture barriers on the textures' host copies,
/// which are in the layouts the title states (`crate::barriers`).
pub(super) extern "win64" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _zone = larp_tracy::zone_fine!("list: barrier groups");
    // Diagnostics: counted.
    #[cfg(feature = "diagnostics")]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
    }
    if count > 0
        && let Some(list) = host_list(this)
    {
        let _orders = crate::barriers::title_groups(list, count, groups);
        #[cfg(feature = "diagnostics")]
        if _orders {
            crate::barriers::title_ordered_indirect(list);
        }
    }
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: made when the work recorded before them has run. Flag 1 writes
/// the GPU timestamp instead (64-bit form), flag 2 the system timestamp.
///
/// A value write into memory a value wait has named ends its host list
/// there ([`end_at_write`]): a queue waiting for it goes on when the work
/// recorded before it has run. Every write is stored in title memory when
/// its flight has run, later than its place and never earlier; for the
/// others that is all there is, which none of their readers can tell: no
/// queue waits for them, and the title's CPU reads them without a fence
/// (the clocks a few frames later for its frame statistics, the
/// watchdog's location markers at a crash).
pub(super) extern "win64" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    crate::queues::write(crate::queues::WRITE_VALUE32);
    value_written(this, address, u64::from(value));
    write_value(this, address, Written::Value(u64::from(value)), 4);
}
pub(super) extern "win64" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    crate::queues::write(match what {
        Written::GpuTimestamp => crate::queues::WRITE_GPU_CLOCK,
        Written::SystemTimestamp => crate::queues::WRITE_SYSTEM_CLOCK,
        _ => crate::queues::WRITE_VALUE64,
    });
    if let Written::Value(value) = what {
        value_written(this, address, value);
        write_value(this, address, what, 8);
    } else {
        defer_write(this, address, what, 8);
    }
}

/// A bottom-of-pipe value write: at its place if a value wait has named
/// its memory ([`end_at_write`]), else when its flight has run. Only where
/// submissions are sent ahead (`crate::host::late`): a submission that
/// runs at once has nothing in the air for a queue to wait behind.
pub(super) fn write_value(this: This, address: u64, what: Written, bytes: usize) {
    if address != 0 && crate::host::late() && host_list(this).is_some() && waited(address, bytes) {
        crate::queues::write(crate::queues::WRITE_WAITED);
        end_at_write(this, address, what, bytes);
        return;
    }
    defer_write(this, address, what, bytes);
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics).
pub(super) fn value_written(this: This, address: u64, value: u64) {
    let _zone = larp_tracy::zone_fine!("list: write a value");
    if address == 0 || this.is_null() {
        return;
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = value;
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!("WRITE VALUE at {address:#x} value {value:#x}")
        });
    }
}

pub(super) fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    if let Some(list) = host_list(this) {
        defer_write_on(list, address, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// [`defer_write`] into host list `list`.
pub(super) fn defer_write_on(list: &crate::host::HostList, address: u64, what: Written, bytes: usize) {
    // At a piece's address (`crate::pieces`): not memory; refused (counted).
    if crate::pieces::holds(address, bytes as u64) {
        crate::pieces::refused(crate::pieces::Refused::ListWrite, address, bytes as u64);
        return;
    }
    // Into a buffer object of `crate::bufobj`'s class: it leaves the
    // class (the write lands in title memory).
    crate::bufobj::destination(address as usize, bytes);
    // Into memory the GPU owns: its host copy does not see it (said
    // once, counted).
    if crate::regions::touches_owned(address as usize, bytes) {
        crate::regions::refused(crate::regions::Refused::Write, address as usize, bytes);
    }
    list.defer_write(address as *mut u8, what, bytes);
}
