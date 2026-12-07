use super::*;

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
pub(super) const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
pub(super) const PAGES_64K_BIT: u32 = 0x40_0000;
pub(super) const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
pub(super) const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
pub(super) const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
pub(super) const ADDRESS_32BIT: u64 = 4;
#[cfg(windows)]
pub(super) const MEM_WRITE_WATCH: u32 = 0x20_0000;
#[cfg(windows)]
pub(super) const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// Virtual address space reserved below 4 GiB before `D3D12CreateDevice` runs,
/// so AMD's `amdxc64.dll` cannot exhaust the low 4 GiB before the title's
/// `ADDRESS_32BIT` `XMemVirtualAlloc` (185 MiB descriptor heap) runs.
pub(super) static LOW4G_CUSHION: Mutex<Option<usize>> = Mutex::new(None);

/// Reserves a 512 MiB virtual-only (`MEM_RESERVE`, zero commit) cushion below
/// 4 GiB before the host D3D12 device is created. Released automatically if a
/// 32-bit `XMemVirtualAlloc` needs the space.
pub fn reserve_low4g_cushion() {
    let mut slot = LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_some() {
        return;
    }
    #[cfg(windows)]
    {
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut(),
            HighestEndingAddress: u32::MAX as usize as *mut c_void,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        for mb in [512usize, 384, 256] {
            // SAFETY: reserves virtual address space only (no commit).
            let at = unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    mb * MIB,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                    &mut parameter,
                    1,
                )
            };
            if !at.is_null() {
                *slot = Some(at as usize);
                tracing::info!(
                    at = format_args!("{at:p}"),
                    size_mb = mb,
                    "xmem: reserved low-4GiB cushion for 32-bit title allocations"
                );
                return;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        for mb in [512usize, 384, 256] {
            let at = larp_win32_linux::kernel_mem::virtual_alloc2(
                0,
                mb * MIB,
                MEM_RESERVE,
                0,
                u32::MAX as usize,
                0,
                PAGE_NOACCESS,
            );
            if at != 0 {
                *slot = Some(at);
                tracing::info!(
                    at = format_args!("{at:#x}"),
                    size_mb = mb,
                    "xmem: reserved low-4GiB cushion for 32-bit title allocations"
                );
                return;
            }
        }
    }
}

pub(super) fn release_low4g_cushion() -> bool {
    let mut slot = LOW4G_CUSHION.lock().unwrap_or_else(|e| e.into_inner());
    let Some(at) = slot.take() else {
        return false;
    };
    // SAFETY: address returned by `reserve_low4g_cushion` above.
    unsafe { crate::os::mem::virtual_free(at as *mut c_void, 0, MEM_RELEASE) };
    tracing::info!(
        at = format_args!("{at:#x}"),
        "xmem: released low-4GiB cushion for 32-bit title allocation"
    );
    true
}

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
pub(super) fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "win64" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    let (asked_kind, asked_protect) = (kind, protect);
    let (lowest, highest) = address_range(flags);
    let alignment = if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
        2 * MIB
    } else {
        0
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            larp_gpu::regions::reserved(base as usize, size, asked_kind, flags, asked_protect, true);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    let on_demand = base.is_null() && larp_gpu::wcdemand::on_demand(asked_kind, flags, asked_protect);
    if on_demand {
        kind &= !MEM_COMMIT;
    }
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let constrained = base.is_null();
    #[cfg(windows)]
    let at = {
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: lowest as *mut c_void,
            HighestEndingAddress: highest as *mut c_void,
            Alignment: alignment,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        if constrained {
            kind |= MEM_RESERVE;
            if kind & MEM_RESERVE_PLACEHOLDER == 0 {
                kind |= MEM_WRITE_WATCH;
            }
        }
        // SAFETY: the title's own arguments, cleaned of console bits; the
        // parameter points at `requirements`, which outlives the call.
        let mut at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                base,
                size,
                kind,
                protect,
                if constrained {
                    &mut parameter
                } else {
                    std::ptr::null_mut()
                },
                constrained.into(),
            )
        };
        if at.is_null() && constrained && flags & ADDRESS_32BIT != 0 && release_low4g_cushion() {
            // SAFETY: same arguments, retrying into the freshly freed low-4GiB cushion.
            at = unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    base,
                    size,
                    kind,
                    protect,
                    &mut parameter,
                    1,
                )
            };
        }
        at
    };
    #[cfg(target_os = "linux")]
    let at = {
        if constrained {
            kind |= MEM_RESERVE;
        }
        let mut at = larp_win32_linux::kernel_mem::virtual_alloc2(
            base as usize,
            size,
            kind,
            if constrained { lowest } else { 0 },
            if constrained { highest } else { 0 },
            if constrained { alignment } else { 0 },
            protect,
        ) as *mut c_void;
        if at.is_null() && constrained && flags & ADDRESS_32BIT != 0 && release_low4g_cushion() {
            at = larp_win32_linux::kernel_mem::virtual_alloc2(
                base as usize,
                size,
                kind,
                lowest,
                highest,
                alignment,
                protect,
            ) as *mut c_void;
        }
        at
    };
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(
            base = format_args!("{base:p}"),
            size,
            size_mb = size / MIB,
            asked_kind = format_args!("{asked_kind:#x}"),
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            lowest = format_args!("{lowest:#x}"),
            highest = format_args!("{highest:#x}"),
            %error,
            "XMemVirtualAlloc: failed"
        );
        if base.is_null() && flags & ADDRESS_32BIT != 0 {
            log_low4g_map();
        }
    } else if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc: placed by the host"
        );
    }
    if !at.is_null() {
        larp_gpu::regions::reserved(at as usize, size, asked_kind, flags, asked_protect, !base.is_null());
        if tracking() && records(kind) {
            record_reservation(at as usize, size);
        }
    }
    if on_demand && !at.is_null() {
        larp_gpu::wcdemand::reserved(at as usize, size, protect);
    }
    // What physical pages are mapped into, for their places
    // (`Physical::wanted`).
    if kind & MEM_RESERVE_PLACEHOLDER != 0 && !at.is_null() {
        physical().reservations.insert(at as usize, size);
    }
    at
}

/// Logs the largest free gap and large occupied regions (>= 32 MiB) below 4 GiB
/// when a 32-bit `XMemVirtualAlloc` fails.
pub(super) fn log_low4g_map() {
    let mut addr: usize = 0;
    let limit: usize = 1usize << 32;
    let mut max_free: usize = 0;
    let mut total_free: usize = 0;
    let mut busy = Vec::new();
    while addr < limit {
        let Some(info) = query_region(addr).filter(|info| info.region_size != 0) else {
            break;
        };
        let end = addr.saturating_add(info.region_size).min(limit);
        let span = end.saturating_sub(addr);
        if info.state == MEM_FREE {
            max_free = max_free.max(span);
            total_free += span;
        } else if span >= 32 * MIB {
            busy.push(format!(
                "{addr:#x}..{end:#x} ({} MiB, state={:#x}, type={:#x})",
                span / MIB,
                info.state,
                info.mem_type
            ));
        }
        addr = end;
    }
    tracing::warn!(
        max_free_mb = max_free / MIB,
        total_free_mb = total_free / MIB,
        large_regions = ?busy,
        "XMemVirtualAlloc: low 4 GiB address space map"
    );
}
