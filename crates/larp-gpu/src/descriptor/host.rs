//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

#[cfg(windows)]
pub(crate) use win::*;
#[cfg(windows)]
pub(super) use win::{
    Kept, NotFed, fed_bytes, make, null_for, null_view, title_end, write_shift,
};
#[cfg(all(windows, feature = "diagnostics"))]
pub(super) use win::shifts_line;

#[cfg(target_os = "linux")]
pub(crate) use linux::*;
#[cfg(target_os = "linux")]
pub(super) use linux::{
    Kept, NotFed, fed_bytes, make, null_for, null_view, title_end, write_shift,
};
#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(super) use linux::shifts_line;

#[cfg(windows)]
mod win {
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::descriptor::{VIEW_TAG, View, view_at};
use crate::host::host;

pub(crate) struct HostHeap {
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's.
    count: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    sampler: bool,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Its lock is held by every making from the
    /// read of the record to the end of its judgement.
    made: Mutex<Vec<u64>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Vec<Mutex<Option<ID3D12Resource>>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset).
    next: Mutex<(u32, Vec<bool>)>,
    /// How many dynamic slots are free (changed under `next`'s lock): with
    /// fewer than a taker needs, the search is not made.
    free: std::sync::atomic::AtomicU32,
    /// The shortest run that found no free slots since slots were last
    /// given back (changed under `next`'s lock; `u32::MAX`: none). Until
    /// something is given back the free runs only shrink, so a run of that
    /// length or longer is refused without the search, which walks the
    /// whole ring under the lock every taker needs. (A free run that lies
    /// across the place the search starts from is seen by neither.)
    too_long: std::sync::atomic::AtomicU32,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`larp_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address and its mapping.
    strides: Option<(ID3D12Resource, u64, usize)>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`larp_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// mapping ([`Shifts`]). Every slot of the heap lies below that count.
    shifts: Option<(ID3D12Resource, u64, std::sync::Arc<Shifts>)>,
    /// Title slots holding buffer views. Such a view gets its host slot
    /// (and its memory a host copy) only when something reads it: a draw
    /// through a table, or [`HostHeap::buffer_slots`] for shaders that pick
    /// buffers from the whole heap.
    buffers: Mutex<std::collections::BTreeSet<u32>>,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them.
    changed: Mutex<std::collections::HashSet<u32>>,
    /// Diagnostics: per slot (the title's, then the dynamic ones), why the
    /// placed texture view it was last made from reads nothing
    /// (`crate::nullviews`; 0: it reads its texture, or is no such view).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<std::sync::atomic::AtomicU8>,
}

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table, or a pass for one.
    Draw,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots of a view heap the title gave back to its pool
/// ([`HostHeap::buffer_slot_freed`]), and those of them that held a buffer
/// view, since the last frame-rate line.
pub(crate) static FREED_SLOTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
fn view_stride(view: &View) -> Option<u32> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    };
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format.0 as u32).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`] (AMD): the title's heap (a little over 1,000,000
/// views in the retail game) plus the lists' slots ([`SINGLES`],
/// [`STAGED`]) fits, and the last slot is the null slot every view index at
/// or past it reads.
const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps. A host that caps view heaps at [`PORTABLE_VIEWS`]
/// (NVIDIA) hung on a view index past the heap; one that does not (AMD
/// RDNA3, RX 7900 XT) took a page fault and removed the device on entering
/// the world: a compute program read view slot 16,777,088 (0xffff80) of a
/// heap of 1,507,328, past its end. Unclamped, that index is undefined on
/// any host.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps: hold {views} views, view indices are clamped to the null slot at the end from the first \
             shader on"
        );
        larp_shader::emit::set_view_heap_limit(views - 1);
        let end = title_end(views);
        tracing::debug!(
            title_slots = end,
            "descriptor tables as lists of view slots: the title's slots end at {end}, a null slot; {SINGLES} single \
             slots and {STAGED} staged views follow"
        );
        larp_shader::emit::set_view_title_limit(end);
    });
}

/// The dynamic slots of a view heap: single slots a list takes for a constant view or a view that is not
/// staged, the views of the scratch chunks that hold lists, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
const SINGLES: u32 = 1 << 17;

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
const STAGED: u32 = 1 << 18;

/// Where the title's slots end in a host view heap of
/// `size` slots whose last one is null. The slot there is null too, what
/// an index a shader computes into the heap past the title's reads
/// (`larp_shader::emit::set_view_title_limit`); the single slots and
/// the staged views follow it.
pub(in crate::descriptor) fn title_end(size: u32) -> u32 {
    size.saturating_sub(2 + SINGLES + STAGED)
}

/// Diagnostics: the highest title slot a device call wrote (plus one; 0:
/// none), and the writes at or past the host's title slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
const SAMPLERS: u32 = 2048;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // (A view heap's memory is in no pool of the account: the
            // system's figures around its making say what it takes.)
            if !sampler {
                host.log_video_memory(&format!("right before a view heap of {count} is made"));
            }
            // SAFETY: plain heap creation.
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if !sampler {
                host.log_video_memory("right after that view heap is made");
            }
            heap
        };
        // A view heap: a null slot, the single slots and the staged views
        // past the title's.
        let extra = if sampler { 0 } else { 1 + SINGLES + STAGED };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            larp_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`larp_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it. Under vkd3d-proton that stopped the card (an MMU fault in
            // the draw of PS_DecorationBlend, whose title heap has 128
            // samplers; its breadcrumbs named the draw). The slots past the
            // title's hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => {
                    // SAFETY: a live heap; slots inside it.
                    unsafe {
                        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
                        let step = host.device.GetDescriptorHandleIncrementSize(kind) as usize;
                        let plain = D3D12_SAMPLER_DESC {
                            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                            MaxLOD: f32::MAX,
                            MaxAnisotropy: 1,
                            ..Default::default()
                        };
                        for i in count..size {
                            host.device.CreateSampler(
                                &plain,
                                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i as usize * step },
                            );
                        }
                    }
                    (heap, count, size)
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // The title's slots end where the translator was told.
            let end = title_end(size);
            if count > end {
                tracing::warn!(count, end, "host view heap: title slots past {end} read a null slot");
            }
            let fitted = count.min(end);
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap: made");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let table = |what: &'static str| {
            (!sampler)
                .then(|| {
                    let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                    // Read by shaders, only written by the CPU: in the card's
                    // memory, as the lists' scratch memory.
                    let made = host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes);
                    let (buffer, data) = match made {
                        Some(made) => made,
                        None => host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    crate::host::name(&buffer, || what.to_owned());
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let strides = table("element strides by view heap slot");
        let shifts = table("raw view shifts by view heap slot")
            .map(|(buffer, gpu, data)| (buffer, gpu, std::sync::Arc::new(Shifts::new(data as *mut u32))));
        // A view heap: [0, count) the title's, `title_null` null, the single
        // slots, the staged views, null to the end.
        let (dynamic, dynamic_base) = if sampler {
            (0, count)
        } else {
            let end = if null == 0 { count } else { title_end(size) };
            (SINGLES, end + 1)
        };
        let slots_end = if sampler { count } else { dynamic_base + SINGLES + STAGED };
        // The dynamic slots that are never handed out.
        let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
        let h = HostHeap {
            heap,
            cpu,
            gpu,
            step,
            count,
            dynamic,
            dynamic_base,
            sampler,
            heap_view: Default::default(),
            made: Mutex::new(vec![0; count as usize]),
            kept: (0..slots_end).map(|_| Mutex::new(None)).collect(),
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            next: Mutex::new((0, (0..dynamic).map(|at| at < fixed).collect())),
            free: std::sync::atomic::AtomicU32::new(dynamic.saturating_sub(fixed)),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            shifts,
            buffers: Mutex::default(),
            changed: Mutex::default(),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { slots_end })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap: its slots not made null");
        }
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap: its slots made null");
        if !sampler {
            let shifts = h.shifts.as_ref().map(|s| s.2.clone());
            crate::descriptor::stage::use_region(&h.heap, h.cpu, h.step, dynamic_base + SINGLES, STAGED, shifts);
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(h.cpu, h.step, [dynamic_base, dynamic_base + SINGLES, slots_end]);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&h, dynamic_base);
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: BLOCK,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < BLOCK {
                let n = filled.min(BLOCK - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            let mut done = 0;
            while done < total {
                let n = BLOCK.min(total - done);
                host.device.CopyDescriptorsSimple(n, self.cpu(done), start, kind);
                done += n;
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    };
    // SAFETY: a slot of a sampler heap of ours.
    unsafe { host.device.CreateSampler(&desc, at) };
}

/// Diagnostics: what recording a draw's table entries costs, per frame
/// ([`drawstat::line`]). Counted on the recording thread with no shared
/// write (a thread's counts join the totals every 256 binds,
/// [`drawstat::flush`]: a list's tables are given back on another thread);
/// times are processor ticks, two reads a span, so that the counting does
/// not show in the frame time.
#[cfg(feature = "diagnostics")]
pub(crate) mod drawstat {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// Binds of a stage's tables (one per stage of a draw or dispatch),
    /// and ticks in them.
    pub(crate) const TABLES: usize = 0;
    pub(crate) const TABLES_T: usize = 1;
    /// Entries looked at in the title's own slots (`HostHeap::mirror` for
    /// a draw), those made anew, buffer views among them, ticks making.
    pub(crate) const LOOKED: usize = 2;
    pub(crate) const MADE: usize = 3;
    pub(crate) const MADE_BUFFERS: usize = 4;
    pub(crate) const MADE_T: usize = 5;
    /// Times the heap's lock was held by another thread, ticks blocked.
    pub(crate) const LOCK_WAITS: usize = 6;
    pub(crate) const LOCK_T: usize = 7;
    /// Asks that a view's memory be readable (`crate::draw`, `readable`),
    /// ticks.
    pub(crate) const READABLE: usize = 8;
    pub(crate) const READABLE_T: usize = 9;
    /// The asks by what they found: a buffer view of a copy whose card
    /// buffer is the layer's (its copy held, nothing else), a buffer view
    /// with a refresh step recorded, a buffer view with no host copy, a
    /// texture view, an unordered texture view, none of these (14 unused).
    pub(crate) const BUFFER_OWNED: usize = 10;
    pub(crate) const BUFFER_REFRESH: usize = 11;
    pub(crate) const BUFFER_NONE: usize = 12;
    pub(crate) const TEXTURE: usize = 13;
    pub(crate) const TEXTURE_UNORDERED: usize = 15;
    pub(crate) const OTHER: usize = 16;
    /// Finds made for root shader resource views (with [`FINDS`]).
    pub(crate) const FIND_ROOT_SRV: usize = 17;
    /// Dynamic slots taken by the one-view tables of root UAVs.
    pub(crate) const SLOTS_ROOT_UAVS: usize = 18;
    /// Stage binds through lists (`crate::draw`, `table_lists`) and their
    /// ticks; binds of stages that name table entries and read none through
    /// lists; binds dropped (a table nothing described, no scratch memory,
    /// no single slot).
    pub(crate) const LIST_BINDS: usize = 19;
    pub(crate) const LIST_T: usize = 20;
    pub(crate) const LIST_NONE: usize = 21;
    pub(crate) const LIST_DROPPED: usize = 22;
    /// View tables bound at those binds.
    pub(crate) const LIST_TABLES: usize = 23;
    /// Entries built or walked again: a staged view's slot, a constant
    /// view's place, another single slot, the null slot; and the staged
    /// views of a view heap without the staged region (made at a single
    /// slot).
    pub(crate) const LIST_STAGED: usize = 24;
    pub(crate) const LIST_CONSTANT: usize = 25;
    pub(crate) const LIST_SINGLE: usize = 26;
    pub(crate) const LIST_NULL: usize = 27;
    pub(crate) const LIST_ELSEWHERE: usize = 28;
    /// Single slots taken.
    pub(crate) const LIST_SINGLES: usize = 29;
    /// Host copies the bind path asked for by address (`crate::draw`'s
    /// `Asker`): finds made, [`FIND_KINDS`] kinds from
    /// here (a vertex buffer, an index buffer, a root constant view, a root
    /// view's bias, a table's constant view, indirect arguments or count, a
    /// table's buffer view resolved again: one or two finds; a buffer view
    /// staged: its making's find).
    pub(crate) const FINDS: usize = 30;
    pub(crate) const FIND_KINDS: usize = 8;
    /// Answers taken from a staged view's resolved copy, and from a draw
    /// state's memo, in place of a find; and asks for bytes of the fed
    /// heap, answered with its one copy ([`RESOLVED_FED`]).
    pub(crate) const RESOLVED_STAGED: usize = 38;
    pub(crate) const RESOLVED_MEMO: usize = 39;
    /// The check: those answers compared with a find,
    /// and those different: with no change told since the answer's stamp
    /// that could account for it (a staged view's: none met its range; a
    /// memo's: none at all), and after one.
    pub(crate) const CHECK_COMPARED: usize = 40;
    pub(crate) const CHECK_DIFFERENT: usize = 41;
    pub(crate) const CHECK_DIFFERENT_TOLD: usize = 42;
    /// Texture reads (`crate::draw`'s `readable`) whose host side was found
    /// (asked once, or kept by their staged view); the check:
    /// staged views' kept textures (`super::TextureUse`) compared with what
    /// a use finds now, and those different; draws whose targets were noted
    /// as used, and those that skipped the note (the list's last uses
    /// unchanged); the check: textures of skipped notes
    /// looked up in the list's last uses, and those last used otherwise.
    /// Asks of `readable` answered by a staged view's kept texture, of any
    /// kind ([`TEXTURE_KEPT`]).
    pub(crate) const TEXTURE_RESOLVED: usize = 43;
    pub(crate) const TEXTURE_CHECK_COMPARED: usize = 44;
    pub(crate) const TEXTURE_CHECK_DIFFERENT: usize = 45;
    pub(crate) const TARGETS_NOTED: usize = 46;
    pub(crate) const TARGETS_SKIPPED: usize = 47;
    pub(crate) const TARGETS_COMPARED: usize = 48;
    pub(crate) const TARGETS_DIFFERENT: usize = 49;
    /// Views at a bind (`crate::draw`'s `list_entry`, `Seen`; 50 to 52
    /// unused): refresh steps asked by `readable`; host copies held by a
    /// list (`HostList::hold_copy`,
    /// every asker), first and again; the check: entries
    /// named with no more work checked, and those whose refresh, copy hold
    /// or open-lock note the list does not have.
    pub(crate) const REFRESHES: usize = 53;
    pub(crate) const COPIES_HELD: usize = 54;
    pub(crate) const COPIES_HELD_AGAIN: usize = 55;
    pub(crate) const REPEAT_COMPARED: usize = 56;
    pub(crate) const REPEAT_DIFFERENT: usize = 57;
    /// Staged entries by `crate::draw`'s `Sight`: answered by the kept
    /// views' table, by a carried slot, by the fallback, made now; first
    /// and later sights in a list.
    pub(crate) const SIGHTS: usize = 58;
    /// Tables' constant views (`crate::draw`'s `table_constants`): of those
    /// read in the heap view by offset, the ones not on 256 bytes; those in
    /// the fed heap that the heap view does not show (or off 16 bytes) and
    /// that are not bound in its card buffer; filled into
    /// the list's scratch memory at submission; raw views made at a single
    /// slot (every one not read in the heap view).
    pub(crate) const CONSTANTS_OFF_256: usize = 64;
    pub(crate) const CONSTANTS_NOT_VIEWED: usize = 65;
    pub(crate) const CONSTANTS_FILLED: usize = 66;
    pub(crate) const CONSTANTS_MADE: usize = 67;
    /// Tables' entries built whose record and the kind the layout names them
    /// as do not agree on constants: named as constants with another view's
    /// record (the stage reads that view's slot as a raw view of constants);
    /// a constant view's record in the heap view named as another kind (the
    /// stage reads the null slot).
    pub(crate) const CONSTANTS_OTHER_RECORD: usize = 68;
    pub(crate) const CONSTANTS_OTHER_KIND: usize = 69;
    /// Tables' constant views with no address or no bytes (the title's
    /// null constant view), read through a raw view that reads zeros.
    pub(crate) const CONSTANTS_NULL: usize = 70;
    /// `crate::draw`'s `readable` asked for a buffer view of a copy whose
    /// card buffer is the layer's (a table's entry once per list and view,
    /// standing while the list does; an unordered view whose writes are
    /// declared, and a view outside a list, at every use): with the list's
    /// hold of the copy new, and held already; of them, reads of a buffer
    /// object's copy (a table's entry asked again after a write lock on an
    /// object opens). Unordered views through a copy whose shader writes do
    /// not stay (asked at every use), of any copy.
    pub(crate) const OWNED_FIRST: usize = 71;
    pub(crate) const OWNED_AGAIN: usize = 72;
    pub(crate) const OWNED_OBJECT: usize = 73;
    pub(crate) const UNORDERED_DECLARED: usize = 74;
    pub(crate) const RESOLVED_FED: usize = 75;
    pub(crate) const TEXTURE_KEPT: usize = 76;
    const N: usize = 77;

    static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The fewest dynamic slots free after some were taken (`u64::MAX`:
    /// none taken), since the last report.
    static FEWEST_FREE: AtomicU64 = AtomicU64::new(u64::MAX);
    thread_local! {
        static LOCAL: [Cell<u64>; N] = const { [const { Cell::new(0) }; N] };
    }
    /// A moment to measure ticks against.
    static BASE: std::sync::OnceLock<(std::time::Instant, u64)> = std::sync::OnceLock::new();

    /// The processor's tick count.
    pub(crate) fn ticks() -> u64 {
        // SAFETY: reads the time stamp counter.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::_rdtsc()
        }
    }

    pub(crate) fn add(what: usize, n: u64) {
        LOCAL.with(|l| l[what].set(l[what].get() + n));
    }

    /// `free` dynamic slots are left after some were taken.
    pub(crate) fn free_left(free: u32) {
        FEWEST_FREE.fetch_min(u64::from(free), Relaxed);
    }

    /// A span of the thread's time: counted once and its ticks added when
    /// dropped.
    pub(crate) struct Span(usize, usize, u64);

    pub(crate) fn span(count: usize, time: usize) -> Span {
        Span(count, time, ticks())
    }

    impl Drop for Span {
        fn drop(&mut self) {
            let t = ticks().wrapping_sub(self.2);
            add(self.0, 1);
            add(self.1, t);
            if self.0 == TABLES && LOCAL.with(|l| l[TABLES].get()) >= 256 {
                flush();
            }
        }
    }

    /// The thread's counts into the totals.
    fn flush() {
        BASE.get_or_init(|| (std::time::Instant::now(), ticks()));
        LOCAL.with(|l| {
            for (cell, total) in l.iter().zip(&TOTAL) {
                let n = cell.replace(0);
                if n != 0 {
                    total.fetch_add(n, Relaxed);
                }
            }
        });
    }

    /// The lines, per frame.
    pub(crate) fn line(frames: f64) {
        let v: Vec<f64> = TOTAL.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
        // Milliseconds per tick, from the ticks since the first flush.
        let per_tick = BASE.get().map_or(0.0, |(at, t)| {
            let ticks = ticks().wrapping_sub(*t).max(1) as f64;
            at.elapsed().as_secs_f64() * 1e3 / ticks
        });
        let ms = |i: usize| v[i] * per_tick;
        tracing::debug!(
            "  views for draws per frame, all recording threads: {:.0} binds' tables {:.1} ms; {:.0} entries looked at in the title's slots, {:.0} of them made anew ({:.0} buffer views, {:.1} ms), {:.0} waits for the heap's lock {:.1} ms; {:.0} asks that a view's memory be readable {:.1} ms: buffer views of memory the layer owns {:.0}, with a refresh step {:.0}, with no host copy {:.0}, texture views {:.0}, unordered texture views {:.0}, others {:.0}",
            v[TABLES],
            ms(TABLES_T),
            v[LOOKED],
            v[MADE],
            v[MADE_BUFFERS],
            ms(MADE_T),
            v[LOCK_WAITS],
            ms(LOCK_T),
            v[READABLE],
            ms(READABLE_T),
            v[BUFFER_OWNED],
            v[BUFFER_REFRESH],
            v[BUFFER_NONE],
            v[TEXTURE],
            v[TEXTURE_UNORDERED],
            v[OTHER],
        );
        tracing::debug!(
            "  texture reads on the bind path per frame: {:.0} with their host side found; {:.0} asks answered by a \
             staged view's kept texture; check: {:.0} kept textures \
             compared with what a use finds now, {:.1} different; targets noted as used at {:.0} draws, not at {:.0} \
             (their list's last uses unchanged); check: {:.0} compared, {:.1} different",
            v[TEXTURE_RESOLVED],
            v[TEXTURE_KEPT],
            v[TEXTURE_CHECK_COMPARED],
            v[TEXTURE_CHECK_DIFFERENT],
            v[TARGETS_NOTED],
            v[TARGETS_SKIPPED],
            v[TARGETS_COMPARED],
            v[TARGETS_DIFFERENT],
        );
        let fewest = match FEWEST_FREE.swap(u64::MAX, Relaxed) {
            u64::MAX => "none were taken".to_owned(),
            free => format!("the fewest free were {free}"),
        };
        tracing::debug!(
            "  dynamic slots taken per frame: {:.0} by the one-view tables of root UAVs; since the last report {fewest}",
            v[SLOTS_ROOT_UAVS],
        );
        tracing::debug!(
            "  descriptor tables as lists of view slots per frame: {:.0} stage binds through lists {:.1} ms, {:.0} binds of \
             stages that name table entries and read none through lists, {:.0} binds dropped (a table nothing described, \
             no scratch memory or single slot); {:.0} view tables bound at them; entries built or walked again: {:.0} \
             staged views, {:.0} constant views, {:.0} other single slots, {:.0} null ({:.0} staged views of a view heap \
             without the staged region); {:.0} single slots taken",
            v[LIST_BINDS],
            ms(LIST_T),
            v[LIST_NONE],
            v[LIST_DROPPED],
            v[LIST_TABLES],
            v[LIST_STAGED],
            v[LIST_CONSTANT],
            v[LIST_SINGLE],
            v[LIST_NULL],
            v[LIST_ELSEWHERE],
            v[LIST_SINGLES],
        );
        crate::tablefill::line(frames);
        tracing::debug!(
            "  tables' constant views per frame: {:.0} entries built or walked again; {:.0} with no address or no bytes, read as zeros; \
             {:.0} read by a raw view made at a single slot ({:.0} of them filled into scratch memory at submission, the \
             rest read in a copy on the card), the others in the heap view by offset, {:.0} of those not on 256 bytes; \
             {:.0} in the fed heap that the heap view does not show or off 16 bytes; entries named as constants with \
             another view's record {:.1}, constant views in the heap view named as another kind {:.1}",
            v[LIST_CONSTANT],
            v[CONSTANTS_NULL],
            v[CONSTANTS_MADE],
            v[CONSTANTS_FILLED],
            v[CONSTANTS_OFF_256],
            v[CONSTANTS_NOT_VIEWED],
            v[CONSTANTS_OTHER_RECORD],
            v[CONSTANTS_OTHER_KIND],
        );
        let finds = &v[FINDS..FINDS + FIND_KINDS];
        tracing::debug!(
            "  host copies by address on the bind path per frame: {:.0} answered by a staged view's resolved copy, {:.0} by \
             a draw state's memo, {:.0} by the fed heap's one copy; {:.0} asked of the copies' table (vertex buffers {:.0}, index \
             buffers {:.0}, root constant views {:.0}, root shader resource views {:.0}, root view biases {:.0}, tables' \
             constant views {:.0}, indirect \
             arguments and counts {:.0}, tables' buffer views resolved again {:.0} and buffer views staged {:.0}, one to \
             three finds each); check: {:.0} compared, {:.1} different with no change told \
             since the answer's stamp that meets it, {:.1} different after such a change",
            v[RESOLVED_STAGED],
            v[RESOLVED_MEMO],
            v[RESOLVED_FED],
            finds.iter().sum::<f64>() + v[FIND_ROOT_SRV],
            finds[0],
            finds[1],
            finds[2],
            v[FIND_ROOT_SRV],
            finds[3],
            finds[4],
            finds[5],
            finds[6],
            finds[7],
            v[CHECK_COMPARED],
            v[CHECK_DIFFERENT],
            v[CHECK_DIFFERENT_TOLD],
        );
        let sights = &v[SIGHTS..SIGHTS + 6];
        tracing::debug!(
            "  views at a bind per frame (staged entries of tables' lists): {:.0} answered by the kept views' table, {:.0} \
             by the slot their record carried, {:.0} by the fallback (the thread's views of per-frame memory made at a \
             bind, views of placed memory kept by address), {:.0} made now; {:.0} first sights in their list, {:.0} \
             repeat sights; refresh steps asked {:.0} (asked again after the list's refreshes are emptied); asks for a \
             buffer view of \
             memory the layer owns (a table's entry once per list and view) {:.0} with the list's hold of their copy \
             new, {:.0} with it held already, {:.0} of them reads of a buffer object's copy (a table's entry again \
             after a write lock on an object opens); {:.0} unordered views through a copy whose writes do not stay \
             (asked at every use); host copies held by lists (every asker) {:.0} first, \
             {:.0} again; check: {:.0} entries named with no more work compared, {:.1} \
             whose refresh, copy hold or open-lock note the list did not have",
            sights[0],
            sights[1],
            sights[2],
            sights[3],
            sights[4],
            sights[5],
            v[REFRESHES],
            v[OWNED_FIRST],
            v[OWNED_AGAIN],
            v[OWNED_OBJECT],
            v[UNORDERED_DECLARED],
            v[COPIES_HELD],
            v[COPIES_HELD_AGAIN],
            v[REPEAT_COMPARED],
            v[REPEAT_DIFFERENT],
        );
        let [highest, past] = super::DEVICE_WRITES.each_ref().map(|c| c.load(Relaxed));
        tracing::debug!(
            "  title slots device calls wrote, since the start: the highest {} (the host's title slots end at {}), {past} writes at or past that end",
            highest.saturating_sub(1),
            larp_shader::emit::view_title_limit(),
        );
    }
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        let _zone = larp_tracy::zone_fine!("tables: take dynamic slots");
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let n = n as usize;
        // Search from `next` on, then from the start.
        let starts = (*next as usize..self.dynamic as usize).chain(0..*next as usize);
        let mut run = 0;
        let mut found = None;
        let mut last = usize::MAX;
        for at in starts.take(if enough { self.dynamic as usize } else { 0 }) {
            // A run cannot wrap past the end.
            if at != last.wrapping_add(1) {
                run = 0;
            }
            last = at;
            run = if taken[at] { 0 } else { run + 1 };
            if run == n {
                found = Some(at + 1 - n);
                break;
            }
        }
        let Some(first) = found else {
            if enough {
                self.too_long.fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(n, "dynamic descriptor slots: no free run, what asked for it is not made"));
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        taken[first..first + n].fill(true);
        self.free.fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        drawstat::free_left(self.free.load(std::sync::atomic::Ordering::Relaxed));
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.dynamic_base + first as u32)
    }

    /// Where the `size` bytes at title address `address` (a table's
    /// constant view's constants, a buffer view's bytes) lie in the heap
    /// view, in units of 16 bytes, if they lie in it on 16 bytes: what a
    /// list's dword names with `larp_shader::emit::CONSTANTS_IN_HEAP`
    /// or `BYTES_IN_HEAP`.
    ///
    /// The heap view is a raw view of the title's graphics heap fed in the
    /// card's memory (`crate::heapfeed`: its card buffer, from the heap's
    /// title buffer's start), at the first dynamic slot of a view heap
    /// (`larp_shader::emit::heap_view_slot`, the same number in every
    /// translated shader). It is made once, at the first ask after the card
    /// buffer is made, and never made again or let go: an offset a list
    /// names stands for the run. Memory outside it has no offset (none),
    /// nor has any memory before the card buffer is made, when the heap is
    /// not fed, or when the slot is not the one shaders know.
    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let (range, tried) = &self.heap_view;
        let within = |start: u64, end: u64| {
            (address >= start && address + u64::from(size) <= end && (address - start).is_multiple_of(16))
                .then(|| ((address - start) / 16) as u32)
        };
        // (The end is stored last: with it, the start is there.)
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end != 0 {
            return within(start, end);
        }
        // (Tried and not made.)
        if start == u64::MAX {
            return None;
        }
        if self.sampler || self.dynamic == 0 {
            return None;
        }
        if self.dynamic_base != larp_shader::emit::heap_view_slot() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "heap view: none in a view heap whose first dynamic slot {} is not the slot shaders read it at ({}), \
                     its tables' constants are read through views made at each bind",
                    self.dynamic_base,
                    larp_shader::emit::heap_view_slot()
                );
            });
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
            return if end != 0 { within(start, end) } else { None };
        }
        // The heap fed in the card's memory (`crate::heapfeed`): a raw view
        // of its card buffer, from the heap's title buffer's start. Its
        // callers ask only for bytes of a fed copy, so the card buffer is
        // made; none if it is not (a later ask makes the view).
        let Some((buffer, from, len)) = crate::heapfeed::card_buffer() else {
            return None;
        };
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.dynamic_base, &buffer, 0, len);
        tracing::debug!(
            "heap view: a raw view of {from:#x}+{len:#x} of the title's graphics heap fed in the card's memory at \
             view heap slot {}; tables' constants there are read through it by offset",
            self.dynamic_base
        );
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    /// The null slot that ends the title's slots in a view heap, what a
    /// list's entry of no view names.
    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base - 1
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    /// The GPU address of the table of raw view shifts by host slot (view
    /// heaps; see the field).
    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.1)
    }

    /// The table of raw view shifts by host slot (see the field).
    pub(crate) fn shifts_buffer(&self) -> Option<&ID3D12Resource> {
        self.shifts.as_ref().map(|s| &s.0)
    }

    /// Host slot `index` now holds a view that begins `shift` bytes before
    /// the console's view it was made from (0: any view but a raw buffer
    /// view made so; see the field). Written with the slot's descriptor,
    /// before any list that reads it is submitted.
    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        write_shift(self.shifts.as_ref().map(|s| &*s.2), index, shift);
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }

    /// Makes host slot `index` (title slot `handle`) null again if it shows
    /// `texture` (a texture of `crate::texevents` whose memory the title
    /// released), at the end of its linger. True if it did.
    ///
    /// The linger's end is decided without this lock
    /// (`crate::texevents::lingered`), and a making on a recording thread
    /// may come between that and this: one that begins a hold of the slot
    /// on the released texture it shows, or makes the slot again of that
    /// texture. Made null after it, the slot would read null to every bind
    /// until the hold ends. Every making holds this lock from its read of
    /// the record to the end of its judgement, so the registry is asked
    /// again under it whether the linger is still over
    /// (`crate::texevents::linger_over`), and the slot is made null only
    /// then: the decision and the null are one step to every making.
    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, texture: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        let shows = self.kept.get(index as usize).is_some_and(|k| {
            k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|kept| kept.as_raw() == texture.as_raw())
        });
        if !shows {
            return false;
        }
        if !crate::texevents::linger_over(handle) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::RECORDS[crate::descriptor::LINGER_REFUSED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let [tag, i, generation] = crate::descriptor::read_record::<3>(handle);
            crate::texevents::nulled_naming((tag == VIEW_TAG).then(|| view_at(i, generation)).flatten().as_ref());
        }
        self.unmake(&mut made, index);
        true
    }

    /// Whether title slot `index` holds a host resource for what it shows.
    pub(crate) fn keeps(&self, index: u32) -> bool {
        self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// Runs `f`, a write of a slot's record, under the lock every making
    /// holds over its read of the record and its judgement
    /// (`super::event_record`).
    pub(crate) fn apart<R>(&self, f: impl FnOnce() -> R) -> R {
        let _made = match self.made.try_lock() {
            Ok(made) => made,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                #[cfg(feature = "diagnostics")]
                crate::descriptor::RECORDS[crate::descriptor::EVENT_WRITES_WAITED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.made.lock().unwrap_or_else(|e| e.into_inner())
            }
        };
        f()
    }

    /// Makes host slot `index` null again, as it is before its view is
    /// made: a null view of the kind it held.
    fn unmake(&self, made: &mut [u64], index: u32) {
        let Some(key) = made.get_mut(index as usize).map(std::mem::take) else {
            return;
        };
        if key == 0 {
            return;
        }
        match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => null_for(&view, self.cpu(index)),
            None => null_view(self.cpu(index)),
        }
        self.keep(index, None);
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.iter().copied().collect()
    }

    /// Up to `most` of the title slots that hold buffer views, from slot
    /// `from` up, in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        let buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        buffers.range(from..).take(most).copied().collect()
    }

    /// How many title slots hold buffer views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slot_count(&self) -> usize {
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut changed = self.changed.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *changed).into_iter().collect()
    }

    /// Whether title slot `index` is among those the next
    /// [`HostHeap::buffer_changes`] gives.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, index: u32) -> bool {
        self.changed.lock().unwrap_or_else(|e| e.into_inner()).contains(&index)
    }

    /// The title gave title slot `index` back to its view pool
    /// (`super::view_slot_freed`): if the slot is among those holding
    /// buffer views, the next [`HostHeap::buffer_changes`] gives it, as it
    /// does a slot written, and whatever looks at it then finds no view
    /// there. Counted.
    pub(crate) fn buffer_slot_freed(&self, index: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        FREED_SLOTS[0].fetch_add(1, Relaxed);
        if self.buffers.lock().unwrap_or_else(|e| e.into_inner()).contains(&index) {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
            self.changed.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    fn note_buffer(&self, index: u32, view: Option<&View>) {
        if self.sampler {
            return;
        }
        // Counted: slots written with a placed texture view, and with a
        // view of a texture object.
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {}
        }
        let stride = view.and_then(view_stride);
        if let Some((_, _, data)) = &self.strides
            && index < larp_shader::emit::SLOT_STRIDES_COUNT
        {
            // SAFETY: inside the mapping; shaders read it while we write (a
            // dword, either value is one the slot had).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride.unwrap_or(0)) };
        }
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        let was = if stride.is_some() {
            buffers.insert(index);
            true
        } else {
            buffers.remove(&index)
        };
        if was {
            self.changed
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(index);
        }
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        if let Some(slots) = guard.1.get_mut(at as usize..end) {
            let given = slots.iter().filter(|taken| **taken).count() as u32;
            self.free.fetch_add(given, std::sync::atomic::Ordering::Relaxed);
            self.too_long.store(u32::MAX, std::sync::atomic::Ordering::Relaxed);
            slots.fill(false);
        }
        drop(guard);
        // A list's slots keep nothing (the list holds what they show): what
        // another user of the slots kept goes here, not when the slot is
        // next written.
        let from = (self.dynamic_base + at) as usize;
        let to = from + end.saturating_sub(at as usize);
        for slot in self.kept.get(from..to).into_iter().flatten() {
            let old = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(old) = old {
                crate::host::retire(old);
            }
        }
    }

    /// Why slot `index` reads nothing although made from a placed texture
    /// view or a buffer view, or that its buffer view is structured and
    /// read raw (`crate::nullviews`; 0: it does not, or holds no such view).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, index: u32) -> u8 {
        self.null_why.get(index as usize).map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, index: u32, why: u8) {
        if let Some(w) = self.null_why.get(index as usize) {
            w.store(why, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    fn held_by_lists(&self, index: u32) -> bool {
        index >= self.count
    }

    /// Makes slot `index` (a single slot of a list) from `view`, a null view if the host cannot: the host resource it
    /// shows, for the list to hold.
    pub(crate) fn make_held(&self, index: u32, view: &View) -> Option<ID3D12Resource> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let kept = make(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        let kept = kept.map(|k| k.0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, crate::nullviews::last());
        #[cfg(feature = "diagnostics")]
        if let Some(Some(resource)) = &kept {
            crate::host::shown_after_let_go(resource, index, "held by a list");
        }
        kept.flatten()
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        null_for(view, self.cpu(index));
        self.set_shift(index, 0);
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Option<ID3D12Resource>) {
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, index, "kept by the slot");
        }
        if let Some(slot) = self.kept.get(index as usize) {
            let old = std::mem::replace(&mut *slot.lock().unwrap_or_else(|e| e.into_inner()), resource);
            // A running submission may still read the old resource through
            // this slot.
            if let Some(old) = old {
                crate::host::retire(old);
            }
        }
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        use windows::core::Interface;
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot");
        if let Some(slot) = self.kept.get(index as usize) {
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            if kept.as_ref().is_some_and(|k| k.as_raw() == resource.as_raw()) {
                return;
            }
            let old = kept.replace(resource.clone());
            drop(kept);
            // As in `keep`.
            if let Some(old) = old {
                crate::host::retire(old);
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        crate::byteviews::srv(&host.device, buffer, &desc, 4, self.cpu(index));
        self.set_shift(index, 0);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.cpu(index));
        self.set_shift(index, 0);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            );
            crate::shows::wrote(self.cpu(index), Some(buffer), "as a root view's raw buffer view")
        };
        self.set_shift(index, 0);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        let Some(host) = host() else { return };
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.cpu(index),
            )
        };
        crate::shows::wrote(self.cpu(index), None, "null");
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    pub(crate) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// again, changed or not (`super::remake`), as `by` makes it: as
    /// [`HostHeap::mirror_by`], with the record taken for changed
    /// ([`HostHeap::make_from`]'s `again`).
    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        #[cfg(feature = "diagnostics")]
        crate::descriptor::RECORDS[crate::descriptor::REMADE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.make_from(index, handle, by, true);
    }

    /// [`HostHeap::mirror_by`] for a draw (`for_draw`), else as at the
    /// title's write of the record.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws ([`By::Draw`]), which also copy their
    /// data: a host copy of a buffer is made on first use.
    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from(index, handle, by, false)
    }

    /// [`HostHeap::mirror_by`]; `again`: the record is taken for changed
    /// whether it is or not ([`HostHeap::remake`]).
    ///
    /// The record is read under the lock over `made` and judged under it
    /// to the end: a making that read it before the lock could make the
    /// slot from a record older than the one a making on another thread
    /// made it from meanwhile, and the layer's writes of a record the
    /// slot's own (`super::event_record`) are made under it.
    ///
    /// `made` keeps the key of the record each slot was last made from: 0
    /// for a slot null or left for later, [`REMADE_AWAY`] for one that
    /// shows a view made from its record although that record names
    /// another texture now (kept on it by a hold, `crate::texevents::hold`):
    /// any making of the record makes the slot, and a record of no view
    /// makes it null.
    fn make_from(&self, index: u32, handle: u64, by: By, again: bool) -> Option<View> {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        let for_draw = by == By::Draw;
        // Diagnostics: the title slots device calls write (they must lie
        // below the host's own regions).
        #[cfg(feature = "diagnostics")]
        if !for_draw {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "host view heap: a title slot past its end, not made"
                );
            }
            return None;
        }
        #[cfg(not(feature = "diagnostics"))]
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        // For a draw, the wait is timed only when another thread holds
        // the lock.
        #[cfg(feature = "diagnostics")]
        let mut made = {
            let free = if for_draw {
                drawstat::add(drawstat::LOOKED, 1);
                self.made.try_lock().ok()
            } else {
                None
            };
            free.unwrap_or_else(|| {
                let _blocked = for_draw.then(|| drawstat::span(drawstat::LOCK_WAITS, drawstat::LOCK_T));
                self.made.lock().unwrap_or_else(|e| e.into_inner())
            })
        };
        let [tag, i, generation] = crate::descriptor::read_record::<3>(handle);
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        // A slot the title freed while it showed a texture of
        // `crate::texevents`' registry keeps showing it until the title's
        // pool has it back, for the lists that may pick it by an index from
        // before the free (`crate::texevents::freed_held`; made null then
        // by `crate::slotfree`). Asked only of a making that would change
        // the slot.
        let current = if view.is_some() { key } else { 0 };
        if (again || made[index as usize] != current) && crate::texevents::freed_held(handle, view.as_ref(), for_draw) {
            return view;
        }
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if made[index as usize] != 0 {
                #[cfg(feature = "diagnostics")]
                {
                    let buffer = self.buffers.lock().unwrap_or_else(|e| e.into_inner()).contains(&index);
                    let was = made[index as usize];
                    let what = || match view_at(was as u32, (was >> 32) as u32) {
                        _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                        // The title makes views of no resource (null views): nothing to describe.
                        Some(View::Shader(0, _)) | Some(View::Unordered(0, _, _)) => {
                            "a view of no resource (a null view of the title's)".to_string()
                        }
                        // (A view in the table is of a resource the title has not released.)
                        Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                            format!("a view of an object, {}", crate::resource::shape(r as crate::object::This))
                        }
                        Some(View::Placed(_, resource, _)) => format!(
                            "a placed view: resource dimension {} {}x{} format {}",
                            resource[0], resource[4], resource[6], resource[8]
                        ),
                        Some(_) => "a view of another kind".to_string(),
                        None => "a view that has ended".to_string(),
                    };
                    let showed = crate::slotfree::nulled(handle, buffer, what, || {
                        let kept =
                            self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some());
                        let from = match view_at(was as u32, (was >> 32) as u32) {
                            _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                            Some(View::Placed(buffer, resource, desc)) => {
                                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                format!(
                                    "a placed view (buffer {buffer}, resource dimension {}, view dimension {}) at {at:#x}, \
                                     a mip handle {}",
                                    resource[0],
                                    desc[1],
                                    crate::mips::is_handle(at)
                                )
                            }
                            Some(View::Shader(_, desc)) => {
                                format!("a view of an object, view dimension {:?}", desc.map(|d| d[1]))
                            }
                            Some(_) => "a view of another kind".to_string(),
                            None => "a view that has ended".to_string(),
                        };
                        format!(
                            "by {by:?}{}, made from {from}; a host resource kept {kept}; its null reason before {}",
                            if again { " (made again)" } else { "" },
                            self.null_why(index)
                        )
                    });
                    // The texture the slot lets go of with this null
                    // (`crate::host::let_go_at_null`).
                    let kept = self
                        .kept
                        .get(index as usize)
                        .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
                    if let (Some(showed), Some(texture)) = (showed, kept) {
                        crate::host::let_go_at_null(&texture, index, handle, &showed, || {
                            use windows::core::Interface;
                            let mut first = Vec::new();
                            let mut n = 0;
                            for (i, k) in self.kept.iter().enumerate() {
                                if i != index as usize
                                    && k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|k| k.as_raw() == texture.as_raw())
                                {
                                    n += 1;
                                    if first.len() < 8 {
                                        first.push(i as u32);
                                    }
                                }
                            }
                            (n, first)
                        });
                    }
                }
                made[index as usize] = 0;
                self.make_null(index);
                self.note_buffer(index, None);
                crate::texevents::not_shown(handle);
            } else if for_draw {
                // Left for later and stale since: out of the sets and the stride table.
                self.note_buffer(index, None);
            } else {
                // (A slot made null meanwhile whose record names no view now:
                // a hold of it is over; the title's write ends it, not a bind.)
                crate::texevents::not_held(handle);
            }
            return None;
        };
        if !again && made[index as usize] == key {
            // The title wrote back the view the slot shows: a hold of the
            // slot for another record is over.
            if !for_draw {
                crate::texevents::record_as_made(handle);
            }
        } else {
            // A record of `crate::texevents` whose texture's copy may not
            // have run before a list that reads this slot: the slot keeps
            // showing the same texture at its old levels until it has
            // (`crate::texevents::hold`; made then by the drain).
            let event = crate::texevents::takes(&view);
            let mut making = None;
            // (What the registry had for the record when that was decided:
            // the slot is made of it.)
            let mut judged = None;
            if event {
                match crate::texevents::hold(handle, key, &view, for_draw) {
                    crate::texevents::Hold::Keep => {
                        // Made again and kept: the slot shows what it was
                        // made of from this record, which names another
                        // texture now; the making that ends the hold makes
                        // it ([`REMADE_AWAY`]).
                        if again && made[index as usize] == key {
                            made[index as usize] = REMADE_AWAY;
                            #[cfg(feature = "diagnostics")]
                            crate::descriptor::RECORDS[crate::descriptor::REMADE_KEPT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        return Some(view);
                    }
                    crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
                }
            } else {
                // A record that is not the registry's (a buffer view, a
                // structure view, another texture's): the slot shows no
                // texture of the registry from here on, and a hold of it
                // is over. (A buffer view in a slot made from nothing, as
                // buffer views written are, showed no texture: the registry
                // is not asked.)
                if view.is_buffer() && made[index as usize] == 0 {
                    crate::texevents::not_held(handle);
                } else {
                    crate::texevents::not_shown(handle);
                }
            }
            self.note_buffer(index, Some(&view));
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture gets its copy (`super::make_waiting`), or
            // here when a draw reads the slot through a table. One the
            // title fills and has stated written does not wait: the copy
            // is made here, and its making queues its fill from the
            // statement ahead of the next submission's lists
            // (`crate::texevents` `object_made`); until then the copy holds
            // the zeros a null slot reads. Not inside a submission's drain,
            // whose lists that fill would be sent behind: there the slot
            // waits and the next submission makes copy and slot
            // (`super::stated_late`).
            let waiting = if for_draw { None } else { view.waiting_texture() };
            let waiting = waiting.filter(|&texture| {
                let object = texture as crate::object::This;
                if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                    return true;
                }
                if by == By::Drain {
                    crate::descriptor::stated_late(texture);
                }
                #[cfg(feature = "diagnostics")]
                crate::descriptor::MAKINGS[if by == By::Drain { crate::descriptor::COPY_LEFT_BY_DRAIN } else { crate::descriptor::COPY_AT_WRITE }]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                by == By::Drain
            });
            if let Some(texture) = waiting {
                crate::descriptor::wait_for(texture, handle);
                // A statement recorded between the question above and the
                // slot's waiting found no slot to make the copy for
                // (`crate::texevents` `feed`): asked again now that the
                // slot waits, and the next submission makes the copy.
                let object = texture as crate::object::This;
                if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                    crate::descriptor::stated_late(texture);
                }
            }
            let later = !for_draw && (view.is_buffer() || waiting.is_some());
            made[index as usize] = if later { 0 } else { key };
            #[cfg(feature = "diagnostics")]
            let _making = for_draw.then(|| {
                drawstat::add(drawstat::MADE_BUFFERS, u64::from(view.is_buffer()));
                drawstat::span(drawstat::MADE, drawstat::MADE_T)
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews as n;
                n::clear();
                n::path(if for_draw { n::PATH_DRAW } else { n::PATH_WRITTEN });
            }
            // With the bytes a raw buffer view begins early by.
            let kept = if later {
                None
            } else if let Some(title) = crate::descriptor::structure_address(&view) {
                // A structure view: the host top level at its address
                // (`crate::rt`, programs that pick it from the heap).
                crate::rt::show(handle, title, self.cpu(index)).map(|k| (Some(k), 0))
            } else if let Some(found) = judged {
                // A placed texture of the registry (every such record was
                // judged above): the texture `crate::texevents::hold` found
                // for it, under which it noted the slot in the same step,
                // so a mip handle's exchange or a release after the
                // judgement finds the slot and acts on it once this making
                // lets the lock go.
                let event = make_event_found(self.cpu(index), found.take());
                match (&event, making) {
                    // No entry for it yet: the slot reads null and is not
                    // counted made, so the record's event, which writes
                    // the same words, makes it. (Or the texture could not
                    // be shown.) It shows nothing of the registry.
                    (None, _) => {
                        made[index as usize] = 0;
                        crate::texevents::unshown(handle);
                    }
                    (Some(_), Some(m)) => crate::texevents::slot_made(m),
                    (Some(_), None) => {}
                }
                event.map(|(kept, _)| (kept, 0))
            } else {
                make(&view, self.cpu(index))
            };
            if kept.is_none() && !self.sampler {
                null_for(&view, self.cpu(index));
            }
            // A shader view the title placed at an object's memory, made
            // at its write.
            #[cfg(feature = "diagnostics")]
            if by == By::Write && !event && matches!(&view, View::Placed(false, resource, _) if resource[0] != 1) {
                use std::sync::atomic::Ordering::Relaxed;
                crate::descriptor::MAKINGS[crate::descriptor::PLACED_AT_WRITE].fetch_add(1, Relaxed);
                if kept.is_none() {
                    crate::descriptor::MAKINGS[crate::descriptor::PLACED_AT_WRITE_NULL].fetch_add(1, Relaxed);
                }
            }
            self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
            let kept = kept.map(|k| k.0);
            // A title slot keeps why it reads nothing for the draws that
            // read it later; a texture not copied yet is copied by then.
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, Some(crate::nullviews::last()).filter(|&w| w != crate::nullviews::NOT_FILLED).unwrap_or(0));
            self.keep(index, kept.flatten());
        }
        Some(view)
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
        let shown = kept.as_ref()?;
        Some(windows::core::Interface::as_raw(shown) == windows::core::Interface::as_raw(buffer))
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = *self.made.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize)?;
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// What a shader that picks title slot `index` of this view heap reads
    /// there, in a line (diagnostics, `LARP_DUMP_DRAW_BYTES` `slot@`):
    /// whether the host slot is null (it holds no resource: a null view,
    /// which reads zeros), else the resource it views (dimension, size,
    /// levels, format); the view it was made from, and whether that is the
    /// one the title's slot (`handle`) holds now; why a placed texture view
    /// reads nothing; and for a texture of `crate::texevents` whether its
    /// first copy has drained. As now, on the
    /// thread that records the draw; slots that wait for a texture's host
    /// copy are made at submission (`crate::descriptor::make_waiting`).
    /// What [`HostHeap::describe_pick`] says of title slot `index`, as
    /// numbers to tell a change by (`crate::pickwatch`): the view the host
    /// slot was made from (0 none), the resource it holds (0 none), the
    /// view the title's slot (`handle`) holds now (0 none of ours), and its
    /// texture's state if the registry's (1 its first copy drained, 2 not,
    /// 3 no entry; 0 not the registry's). All 0 with 4 for a slot past the
    /// title's or a sampler heap.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn pick_key(&self, index: u32, handle: Option<u64>) -> (u64, usize, u64, u8) {
        let end = larp_shader::emit::view_title_limit();
        if self.sampler || index >= self.count || (end != 0 && index >= end) {
            return (0, 0, 0, 4);
        }
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize).copied().unwrap_or(0);
        let kept = self
            .kept
            .get(index as usize)
            .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| windows::core::Interface::as_raw(r) as usize))
            .unwrap_or(0);
        let title = handle.filter(|&h| h != 0).map_or(0, |h| {
            let [tag, i, generation] = crate::descriptor::read_record::<3>(h);
            if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
        });
        let ready = match view_at(title as u32, (title >> 32) as u32).filter(crate::texevents::takes) {
            Some(view) => match crate::texevents::peek_ready(&view) {
                Some(true) => 1,
                Some(false) => 2,
                None => 3,
            },
            None => 0,
        };
        (made, kept, title, ready)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_pick(&self, index: u32, handle: Option<u64>) -> String {
        use std::fmt::Write as _;
        if self.sampler {
            return "a sampler heap".to_owned();
        }
        // A computed index is clamped to the end of the host's title slots
        // (`larp_shader::emit::view_title_limit`), a null slot.
        let end = larp_shader::emit::view_title_limit();
        if end != 0 && index >= end {
            return format!(
                "CLAMPED: past the host's title slots (they end at {end}; the title's heap has {}): the program reads \
                 the null slot, zeros",
                self.count
            );
        }
        if index >= self.count {
            return format!(
                "past the title's {} slots: one of the host's own (the null slot ends the title's)",
                self.count
            );
        }
        let made = self.made.lock().unwrap_or_else(|e| e.into_inner()).get(index as usize).copied().unwrap_or(0);
        let kept = self.kept.get(index as usize).and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
        let mut text = String::new();
        match &kept {
            None => text.push_str("NULL (holds no resource: reads zeros)"),
            Some(resource) => {
                // SAFETY: a live resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let _ = write!(
                    text,
                    "holds {:?} {}x{}x{} levels {} format {}",
                    d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0
                );
            }
        }
        // The view in the title's slot now, and the one the host slot was
        // made from.
        let title = handle.filter(|&h| h != 0).map(|h| {
            let [tag, i, generation] = crate::descriptor::read_record::<3>(h);
            (tag == VIEW_TAG).then_some(u64::from(generation) << 32 | u64::from(i))
        });
        match made {
            0 => text.push_str("; made from nothing (never made, left null, or waiting)"),
            key => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; made from {words}");
            }
        }
        match title {
            None => text.push_str("; no title slot"),
            Some(None) => text.push_str("; the title's slot holds no view of ours"),
            Some(Some(key)) if key == made => text.push_str("; the title's slot holds that view"),
            Some(Some(key)) => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; the title's slot holds ANOTHER view: {words}");
            }
        }
        let why = self.null_why(index);
        if why == crate::nullviews::MISMATCH {
            let _ = write!(text, "; {}", crate::nullviews::name(why));
        } else if why != 0 {
            let _ = write!(text, "; reads nothing: {}", crate::nullviews::name(why));
        }
        // How far its texture is filled.
        let current = title.flatten().and_then(|key| view_at(key as u32, (key >> 32) as u32));
        if let Some(view) = current.as_ref().filter(|v| crate::texevents::takes(v)) {
            let _ = write!(
                text,
                "; registry texture: {}",
                match crate::texevents::peek_ready(view) {
                    Some(true) => "first copy drained",
                    Some(false) => "first copy NOT drained",
                    None => "NO entry of that description at its address",
                }
            );
        }
        text
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        // The resource description's width, cut to the buffer it pads
        // (`crate::shadow::view_extent`).
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = buffer_range(view).map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len));
            Some((base, crate::shadow::view_extent(base, width, read_end)))
        }
        _ => None,
    }
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn buffer_copy(view: &View) -> Option<(crate::shadow::Found, u64, u64)> {
    buffer_copy_by(view).map(|(copy, _)| copy)
}

/// [`buffer_copy`], with the title range (address, bytes) the copy was
/// found by: the whole buffer, or the range the view reads.
pub(crate) fn buffer_copy_by(view: &View) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
    buffer_copy_watched(view)?.0
}

/// The host copy as [`buffer_copy_by`] gives it, if the view's memory has
/// one, with the title memory `[start, end)` whose host copies decide the
/// answer: the range the view reads together with the whole buffer it is
/// of. While no change of the copies there is told
/// (`super::stage::changed`), the answer stands. `None` for other views and
/// empty ranges.
#[allow(clippy::type_complexity)]
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
    let (address, len) = buffer_range(view)?;
    if len == 0 {
        return None;
    }
    let extent = buffer_extent(view);
    let end = address.saturating_add(len);
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    if let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = crate::shadow::found(base, width)
    {
        return Some((Some(((shadow, address, len), (base, width))), watch));
    }
    let found = crate::shadow::found(address, len).map(|shadow| ((shadow, address, len), (address, len)));
    Some((found, watch))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(in crate::descriptor) type Kept = Option<ID3D12Resource>;

/// An untyped buffer view (`first`, `count` elements of `element` bytes,
/// `offset` bytes into its host copy: a structured view and its stride, or
/// the title's raw view and 4) as a raw view: its first dword, its dwords,
/// and the bytes (0, 4, 8 or 12) by which it begins before the view's own.
/// Translated shaders read every untyped buffer through raw handles, at
/// `element * stride + offset` for a structured access (the stride from
/// the used-resource entry, or from the table by heap slot for a buffer
/// picked by index), and D3D12 leaves a raw read through a structured view
/// undefined. A raw view must begin on 16 bytes of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`); the console's untyped views begin
/// on any dword (the instance culling's index lists begin on 4). So the raw
/// view begins
/// on the 16 bytes at or below the view's start, with as many more dwords,
/// and the shader adds that shift to every byte offset through the slot and
/// takes it from the sizes it reports (`larp_shader::emit::SLOT_SHIFTS`,
/// [`HostHeap::set_shift`]): it reads the view's own bytes, and the ones
/// before them are outside it. `None` where the bytes do not start on 4 or
/// are not whole dwords. A view of no elements has no dwords (and is
/// refused: left null, as the console's descriptor of no records reads
/// nothing).
fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, mapped, and what each of them holds, in memory of
/// ours.
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
pub(crate) struct Shifts {
    card: *mut u32,
    /// The shift each dword holds (0, 4, 8 or 12: `raw_window`).
    held: Box<[std::sync::atomic::AtomicU8]>,
}
// SAFETY: the mapping stands for the run; a slot's dword has one writer at a
// time ([`write_shift`]).
unsafe impl Send for Shifts {}
// SAFETY: as above.
unsafe impl Sync for Shifts {}

/// Shifts stored to a table, and those its slot held already (diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
static SHIFTS_SET: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Shifts {
    /// Over the table mapped at `card`: `SLOT_STRIDES_COUNT` dwords of zero.
    fn new(card: *mut u32) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self { card, held }
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
pub(in crate::descriptor) fn write_shift(shifts: Option<&Shifts>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let same = u32::from(held.load(Relaxed)) == shift;
    #[cfg(feature = "diagnostics")]
    SHIFTS_SET[usize::from(same)].fetch_add(1, Relaxed);
    if same {
        return;
    }
    held.store(shift as u8, Relaxed);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
}

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(in crate::descriptor) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, same] = [0, 1].map(|i| SHIFTS_SET[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} stored to the heap's table, {same:.0} left as the slot's shift was already"
    );
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
fn buffer_view_ok(format: DXGI_FORMAT, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (and the slot was left null: every read of it zero). A
/// view with no element inside keeps its count (and is refused).
fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null, and why (one of [`buffer_null`],
/// named as `crate::nullviews` names it). Told at each doubling of the
/// distinct views of a kind.
fn left_null(_why: u8, _unordered: bool, _address: u64, _len: u64, _element: u64, _first: u64) {
    #[cfg(feature = "diagnostics")]
    {
        type Seen = std::collections::BTreeMap<(u8, bool, u64), std::collections::HashSet<(u64, u64)>>;
        static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let views = seen.entry((_why, _unordered, _element)).or_default();
        if views.insert((_address, _len)) && views.len().is_power_of_two() {
            tracing::warn!(
                views = views.len(),
                unordered = _unordered,
                element = _element,
                first = _first,
                len = _len,
                address = format_args!("{_address:#x}"),
                "buffer views left null: {}",
                crate::nullviews::name(_why)
            );
        }
    }
}

/// Why a buffer view's host slot reads nothing, as `crate::nullviews`
/// counts it (its names there): no host copy of its memory; a typed view
/// not on an element of its copy, the copy a buffer of its own; the same
/// in the fed heap, with no buffer of those bytes on the
/// element's grid (`crate::shadow::Shadow::on_element`); a typeless typed view of channels under
/// 32 bits; no element; no element inside the copy; a raw view the host
/// refuses; another view the host refuses (format, stride); unordered
/// access to a copy shaders cannot write. Then two that are not made by
/// [`make`]: a structured view made structured as its bytes do not start
/// on 16 of its copy, which is not null but read through raw handles
/// (`crate::nullviews::MISMATCH`); a root view not on 16 bytes whose
/// program adds no bias to its offsets (`crate::draw`, root SRVs).
pub(crate) mod buffer_null {
    pub(crate) const NO_COPY: u8 = 10;
    pub(crate) const OFF_ELEMENT: u8 = 11;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
    pub(crate) const TYPELESS: u8 = 13;
    pub(crate) const NO_ELEMENTS: u8 = 14;
    pub(crate) const PAST_END: u8 = 15;
    pub(crate) const RAW_REFUSED: u8 = 16;
    pub(crate) const REFUSED: u8 = 17;
    pub(crate) const NOT_WRITABLE: u8 = 18;
    #[cfg(feature = "diagnostics")]
    pub(crate) const STRUCTURED_OFF_16: u8 = 19;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ROOT_OFF_16: u8 = 20;
}

/// Diagnostics: why the buffer view being made reads nothing
/// (`crate::nullviews`, one of [`buffer_null`]), counted for the path
/// making it.
fn null_buffer(_why: u8) {
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made_null(_why);
}

/// Whether a structured view (`first`, `count` elements of `stride` bytes,
/// `offset` bytes into its host copy) is left structured by
/// [`raw_window`] for its start alone: whole dwords, but not starting on
/// 16 bytes.
#[cfg(feature = "diagnostics")]
fn structured_off_16(offset: u64, first: u64, count: u32, stride: u32) -> bool {
    let bytes = u64::from(count) * u64::from(stride);
    stride != 0
        && bytes.is_multiple_of(4)
        && u32::try_from(bytes / 4).is_ok()
        && first
            .checked_mul(u64::from(stride))
            .and_then(|b| b.checked_add(offset))
            .is_some_and(|start| !start.is_multiple_of(16))
}

/// Diagnostics: a buffer view made (`crate::nullviews::BUFFER_HOW`), from
/// the title's description `title` with `format`: as a raw view from the
/// 16 bytes at or below an untyped view's bytes, by the bytes it begins
/// early (`shift`, see `raw_window`), a structured view's and the title's
/// raw view's apart; else by the description. A structured view left
/// structured for its start alone (none is: `raw_window` takes any start on
/// 4) is noted as read through raw handles (`crate::nullviews::MISMATCH`)
/// for the stage that reads it.
#[cfg(feature = "diagnostics")]
fn made_how(unordered: bool, format: DXGI_FORMAT, title: (u64, u32, u32, bool), shift: Option<u32>, offset: u64) {
    use crate::nullviews as n;
    let (first, count, stride, title_raw) = title;
    let how = if let Some(shift) = shift {
        let by = (shift / 4) as usize;
        if title_raw { n::HOW_RAW + by } else { n::HOW_STRUCTURED_RAW + by }
    } else if format == DXGI_FORMAT_UNKNOWN && stride > 0 {
        if structured_off_16(offset, first, count, stride) {
            n::made(n::MISMATCH);
            n::HOW_STRUCTURED_OFF_16
        } else {
            n::HOW_STRUCTURED_OTHER
        }
    } else {
        n::HOW_TYPED
    };
    n::BUFFER_HOW[usize::from(unordered)][how].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Diagnostics: which refusal of [`buffer_view_ok`] a view met.
fn refusal(format: DXGI_FORMAT, first: u64, count: u32, raw: bool, unit: u64, width: u64) -> u8 {
    use buffer_null as w;
    let f = format.0 as u32;
    if count == 0 {
        w::NO_ELEMENTS
    } else if first.saturating_mul(unit.max(1)) >= width {
        w::PAST_END
    } else if raw {
        w::RAW_REFUSED
    } else if f != 0 && crate::resource::family(f) == f && crate::resource::family(f + 1) == f {
        w::TYPELESS
    } else {
        w::REFUSED
    }
}

/// The typed format a typed shader view of a typeless format is made in,
/// for the typeless formats of 32-bit channels (R32G32B32A32, R32G32B32,
/// R32G32, R32): its float one. The host takes no typeless typed view;
/// translated shaders declare every typed buffer they read with float
/// channels (`larp-shader` `emit/lower.rs`, `buffer_load_format_*`),
/// and a load of 32-bit channels converts nothing whatever the number
/// format, so the float format gives the shader the title's bits as any
/// of the family would. Narrower typeless formats (whose number format
/// changes the values) are left refused.
fn typeless_as_float(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS => DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R32G32B32_TYPELESS => DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R32G32_TYPELESS => DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        _ => return None,
    })
}

fn buffer_srv(
    address: u64,
    len: u64,
    desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, u32)> {
    let Some(shadow) = crate::shadow::found(address, len) else {
        null_buffer(buffer_null::NO_COPY);
        return None;
    };
    let (on_grid, shift) = buffer_srv_on(&shadow, address, len, desc, at)?;
    Some((Some(on_grid.unwrap_or_else(|| shadow.buffer.clone())), shift))
}

/// Why a placed shader view of a buffer has no [`fed_bytes`].
pub(in crate::descriptor) enum NotFed {
    /// Typed: the title gave it a format.
    Typed,
    /// The buffer it is of, or the bytes it reads, not wholly in the fed
    /// heap (or no heap fed, or before its card buffer is made);
    /// or it reads no bytes.
    Outside,
}

/// The bytes the view `resource`, `desc` reads (a placed shader view of a
/// buffer), their address and length, if the title describes it as raw or
/// structured and its buffer and they lie in the graphics heap fed in the
/// card's memory (`crate::heapfeed`).
///
/// Every title buffer that lies in the fed heap answers with the fed heap's
/// one copy (`crate::shadow`'s lookup: a buffer of the heap shares it,
/// `crate::heapfeed::holding`), made once and kept for the run. The other
/// classes a lookup answers first lie in other reservations of the title's
/// (buffer objects and taken buffers in the write-combined and coherent
/// heaps, the alias pool, the pager's window), and the heap's own title
/// buffer, registered over all of it, holds the view's buffer. So the bytes
/// such a view reads are that copy's, at their place in it, whatever the
/// title registers or releases meanwhile: a list names them by their place
/// in the heap view (`larp_shader::emit::BYTES_IN_HEAP`, `crate::draw`)
/// with no view made and no lookup, and no change can meet them.
///
/// Typed views are left to [`make`]: a shader reads them through a typed
/// handle. The views the title makes at every draw are the raw ones of a
/// table's fill; its
/// address binders' are raw, structured or typed as their caller says.
pub(in crate::descriptor) fn fed_bytes(resource: &[u32; 14], desc: &[u32; 16]) -> Result<(u64, u32), NotFed> {
    let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
    let desc_host = srv_desc(words);
    // SAFETY: a buffer view's union member.
    let b = unsafe { desc_host.Anonymous.Buffer };
    // As `buffer_srv_on` tells the untyped views it makes raw (`raw_window`).
    let raw = desc_host.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let structured = desc_host.Format == DXGI_FORMAT_UNKNOWN && b.StructureByteStride > 0;
    if !raw && !structured {
        return Err(NotFed::Typed);
    }
    let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let element = element_size(&desc_host);
    let read = base.checked_add(b.FirstElement.saturating_mul(element)).unwrap_or(u64::MAX);
    let bytes = u64::from(b.NumElements) * element;
    match u32::try_from(bytes) {
        Ok(len)
            if len > 0
                && crate::heapfeed::copy_holding(base, width.max(1)).is_some()
                && crate::heapfeed::holds(read, bytes) =>
        {
            Ok((read, len))
        }
        _ => Err(NotFed::Outside),
    }
}

/// [`buffer_srv`] on `shadow`, the copy of the title buffer `[address,
/// address + len)`: the buffer of the host's on the element grid it was
/// made on instead of the copy's own (a typed view off the copy's elements,
/// `crate::shadow::Shadow::on_element`), and the bytes its raw view begins
/// early by.
fn buffer_srv_on(
    shadow: &crate::shadow::Shadow,
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Option<ID3D12Resource>, u32)> {
    use buffer_null as w;
    let offset = shadow.offset(address);
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    // SAFETY: a buffer view's union member.
    let structured = unsafe { desc.Anonymous.Buffer };
    let title_raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && structured.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    let element = match () {
        () if title_raw => 4,
        () if desc.Format == DXGI_FORMAT_UNKNOWN => structured.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, structured.FirstElement, structured.NumElements, element);
    if let Some((first, count, _)) = window {
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: first,
            NumElements: count,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    }
    let shift = window.map_or(0, |w| w.2);
    // A typed view of a typeless format: in its float format, if it has one
    // for shaders (`typeless_as_float`).
    // SAFETY: a buffer view's union member.
    let typed = window.is_none() && {
        let b = unsafe { desc.Anonymous.Buffer };
        b.StructureByteStride == 0 && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 == 0
    };
    if typed && let Some(float) = typeless_as_float(desc.Format) {
        desc.Format = float;
        #[cfg(feature = "diagnostics")]
        crate::nullviews::BUFFER_MADE[crate::nullviews::MADE_AS_FLOAT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    // The host buffer the view is made on: the copy, or for a typed view
    // not on an element of it, a buffer of the same bytes on the element's
    // grid where the copy has one (`Shadow::on_element`: title memory in
    // place, the fed heap), with its bytes.
    let mut on_grid: Option<(ID3D12Resource, u64)> = None;
    if window.is_none() {
        let mut start = offset;
        if element == 0 || offset % element != 0 {
            let grid = (element > 0).then(|| shadow.on_element(address, element)).flatten();
            let Some((grid, at, bytes)) = grid else {
                once!(
                    offset,
                    element,
                    "buffer view: not on an element of its host copy, left null"
                );
                let why = match () {
                    () if element == 0 => w::REFUSED,
                    () if shadow.has_grids() => w::OFF_ELEMENT_NO_ALIAS,
                    () => w::OFF_ELEMENT,
                };
                left_null(why, false, address, len, element, buffer.FirstElement);
                null_buffer(why);
                return None;
            };
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews::{BUFFER_MADE, MADE_ON_GRID, MADE_ON_GRID_12};
                BUFFER_MADE[MADE_ON_GRID].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                BUFFER_MADE[MADE_ON_GRID_12].fetch_add(u64::from(element == 12), std::sync::atomic::Ordering::Relaxed);
            }
            start = at;
            on_grid = Some((grid, bytes));
        }
        buffer.FirstElement += start / element;
    }
    let width = on_grid.as_ref().map_or_else(|| shadow.host_shape().0, |g| g.1);
    let unit = if window.is_some() { 4 } else { element };
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, false, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "buffer view: the host would refuse it, left null"
        );
        return None;
    }
    // The console has no component mapping; one the host does not know is the default's.
    if desc.Shader4ComponentMapping != D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING {
        desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    }
    let host = host()?;
    let on_grid = on_grid.map(|g| g.0);
    // The bytes of an element, as `buffer_view_ok` took them.
    let bytes = match () {
        () if raw => 4,
        () if stride > 0 => u64::from(stride),
        () => crate::resource::element(desc.Format.0 as u32).map_or(0, |e| e.0),
    };
    crate::byteviews::srv(&host.device, on_grid.as_ref().unwrap_or(&shadow.buffer), &desc, bytes, at);
    #[cfg(feature = "diagnostics")]
    made_how(
        false,
        title_format,
        (structured.FirstElement, structured.NumElements, structured.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    Some((on_grid, shift))
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, u32)> {
    use buffer_null as w;
    let Some(shadow) = crate::shadow::found(address, len) else {
        null_buffer(w::NO_COPY);
        return None;
    };
    let flags = shadow.host_shape().1;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered buffer view: shaders cannot write its host copy, left null");
        null_buffer(w::NOT_WRITABLE);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let title_format = desc.Format;
    // SAFETY: a buffer view's union member.
    #[cfg(feature = "diagnostics")]
    let title = unsafe { desc.Anonymous.Buffer };
    let format = desc.Format;
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let title_raw = format == DXGI_FORMAT_R32_TYPELESS && buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    };
    let offset = shadow.offset(address);
    // A structured view, or the title's raw view, as a raw view from the
    // 16 bytes at or below its bytes (see `raw_window`).
    let untyped = match () {
        () if title_raw => 4,
        () if format == DXGI_FORMAT_UNKNOWN => buffer.StructureByteStride,
        () => 0,
    };
    let window = raw_window(offset, buffer.FirstElement, buffer.NumElements, untyped);
    let shift = window.map_or(0, |w| w.2);
    if let Some((first, count, _)) = window {
        buffer.FirstElement = first;
        buffer.NumElements = count;
        buffer.StructureByteStride = 0;
        buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
    } else {
        if element == 0 || offset % element != 0 {
            once!(offset, element, "unordered buffer view: not on an element of its host copy, left null");
            left_null(w::OFF_ELEMENT, true, address, len, element, buffer.FirstElement);
            null_buffer(w::OFF_ELEMENT);
            return None;
        }
        buffer.FirstElement += offset / element;
    }
    buffer.CounterOffsetInBytes = 0;
    let width = shadow.host_shape().0;
    let unit = if window.is_some() { 4 } else { element };
    buffer.NumElements = elements_inside(buffer.FirstElement, buffer.NumElements, unit, width);
    let (first, count, stride) = (buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride);
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    if window.is_some() {
        // (Left out at first: every structured unordered access view was then
        // refused by `buffer_view_ok` and left null.)
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
    }
    if !buffer_view_ok(desc.Format, first, count, stride, raw, width) {
        REFUSED_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let why = refusal(desc.Format, first, count, raw, unit, width);
        left_null(why, true, address, len, element, first);
        null_buffer(why);
        once!(
            format = desc.Format.0,
            first,
            count,
            stride,
            raw,
            width,
            "unordered buffer view: the host would refuse it, left null"
        );
        return None;
    }
    let host = host()?;
    // SAFETY: a live buffer and a slot of our heap.
    unsafe {
        host.device
            .CreateUnorderedAccessView(&shadow.buffer, None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, Some(&shadow.buffer), "as an unordered buffer view");
    #[cfg(feature = "diagnostics")]
    made_how(
        true,
        title_format,
        (title.FirstElement, title.NumElements, title.StructureByteStride, title_raw),
        window.map(|w| w.2),
        offset,
    );
    Some((Some(shadow.buffer.clone()), shift))
}

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (under vkd3d-proton an MMU fault and a submission that
/// never ends; breadcrumbs named a dispatch of CS_MinMaxDilate5x5 with
/// seven unordered access views of two 128x512 textures).
pub(crate) fn in_texture(texture: &ID3D12Resource, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    let dimension = words[1];
    let ok = if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            _ => true,
        }
    } else {
        match dimension {
            // Texture1D, Texture2D, Texture3D, a cube.
            2 | 4 | 8 | 9 => within(words[at], words[at + 1], mips),
            // Texture1D and Texture2D arrays.
            3 | 5 => within(words[at], words[at + 1], mips) && within(words[at + 2], words[at + 3], depth),
            _ => true,
        }
    };
    if !ok {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                view = ?words,
                width = d.Width,
                height = d.Height,
                depth_or_array = d.DepthOrArraySize,
                mips = d.MipLevels,
                format = d.Format.0,
                "texture view: of a mip or slice its host texture does not have, left null"
            );
        }
    }
    ok
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), words.as_mut_ptr().cast::<u8>(), n) };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong
/// (counted by pair in the format views' line).
fn fits(texture: &ID3D12Resource, mut format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "texture view: the host does not allow it for its texture, not made"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(view, own, "texture view: its format is of another family than its texture's, not made");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        #[cfg(feature = "diagnostics")]
        if view != own {
            crate::formatviews::same_family(own, view);
        }
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

/// Whether the host supports typed unordered access views in `format`.
fn typed_store(format: u32) -> bool {
    static KNOWN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
        return ok;
    }
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let ok = host().is_some_and(|h| {
        // SAFETY: a plain query into a struct of its size.
        unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    });
    known.push((format, ok));
    ok
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
fn stores(format: u32, unordered: bool) -> bool {
    if !unordered || typed_store(format) {
        return true;
    }
    once!(format, "unordered texture view: in a format the host cannot store, its writes are dropped");
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, and for a raw buffer view the bytes by which it begins before
/// the title's view (`raw_window`; 0 for any other view), which the slot's
/// entry in its heap's table of shifts must say ([`HostHeap::set_shift`]);
/// or `None` if it cannot.
pub(in crate::descriptor) fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<(Kept, u32)> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant view: not on 256 bytes on the host, not made"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, Some(&shadow.buffer), "as a constant view");
            Some((Some(shadow.buffer.clone()), 0))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::debug!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view: of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false, copy.casts()) {
                    return None;
                }
                if let Some(d) = &desc
                    && !in_texture(texture, &view_words(d), 4, false)
                {
                    return None;
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                crate::shows::wrote(at, Some(texture), "as a shader view of an object");
                Some((Some(texture.clone()), 0))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::debug!(
                        ?resource,
                        view = ?desc,
                        "unordered texture view: of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
                return None;
            }
            if let Some(d) = &desc
                && !in_texture(texture, &view_words(d), 2, true)
            {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            crate::shows::wrote(at, Some(texture), "as an unordered view of an object");
            Some((Some(texture.clone()), 0))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0))
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some((None, 0))
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                return make_event(view, at).map(|(kept, _)| (kept, 0));
            }
            if let Some(view) = placed_texture_with(view, true) {
                let made = make(&view, at);
                #[cfg(feature = "diagnostics")]
                if made.is_none()
                    && let View::Shader(r, _) = view
                {
                    crate::nullviews::made(if crate::resource::host_resource(r as crate::object::This).is_none() {
                        crate::nullviews::OLD_NO_HOST
                    } else {
                        crate::nullviews::OLD_REFUSED
                    });
                }
                return made;
            }
            const BUFFER: u32 = 1;
            #[cfg(feature = "diagnostics")]
            if !*unordered && resource[0] != BUFFER {
                crate::nullviews::made(crate::nullviews::OLD_NO_RESOURCE);
            }
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "unordered texture view: of a texture the title placed, not mirrored, not made");
                return None;
            }
            // The resource description's width, after the alignment, cut
            // to the buffer it pads ([`buffer_extent`]).
            let (address, len) = buffer_extent(view)?;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

/// The host view of a placed texture of `crate::texevents`: of its entry's
/// texture, with the view's levels moved to those it holds; with the entry's
/// texture. `None` (a null view): no entry of the view's description at its
/// address, or a view the host refuses.
fn make_event(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>)> {
    make_event_found(at, crate::texevents::lookup(view))
}

/// [`make_event`] of what the registry had for the view when it was read
/// (`crate::texevents` `lookup`; a title slot's making: what
/// `crate::texevents::hold` judged).
fn make_event_found(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>)> {
    let host = host()?;
    let (hosted, words) = match found {
        Ok(found) => found,
        Err(_miss) => {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(match _miss {
                crate::texevents::Miss::NoEntry => crate::nullviews::NO_ENTRY,
                crate::texevents::Miss::Other => crate::nullviews::OTHER_DESC,
                crate::texevents::Miss::NoMemory => crate::nullviews::NO_MEMORY,
                crate::texevents::Miss::Creation => crate::nullviews::CREATION,
            });
            return None;
        }
    };
    // (Made here if neither the texture thread nor a drain needed it yet;
    // none: the host had no memory for it.)
    let Some(texture) = hosted.texture(crate::texevents::Maker::Slot) else {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    };
    let mut desc = srv_desc(&words);
    if !fits(texture, Some(&mut desc.Format), false, &[]) || !in_texture(texture, &view_words(&desc), 4, false) {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made(if hosted.ready() { 0 } else { crate::nullviews::NOT_FILLED });
    // SAFETY: a live texture and a slot of our heap.
    unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), at) };
    crate::shows::wrote(at, Some(texture), "as a view of a placed texture");
    Some((Some(texture.clone()), hosted))
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use); one in another
/// format, of the memory of a texture the host writes, that the pair table
/// casts (`crate::formatviews`), as a view of that texture.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

/// [`placed_texture`]; `making`: for the making of a slot, counted.
fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    use crate::formatviews::{N, add};
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if resource[0] == BUFFER || crate::texevents::takes(view) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    match crate::resource::cast_at(address, resource, format) {
        Some(Ok((written, copy))) => {
            if making {
                add(N::Views, 1);
                copy.note_cast_view();
            }
            return Some(View::Shader(written as usize, words));
        }
        Some(Err(why)) if making => add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        ),
        _ => {}
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, words))
}

/// What a use of a texture view finds the view to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture on
/// the host. A staged view of a texture keeps it from its making
/// (`super::stage`'s `Kept`), and a use of it does only what belongs to the
/// list. It is a property of the view while the staged view answers:
/// - a placed view's answer, a cast, an alias and whether the title's
///   events take the view are found by what lies at the view's address (a
///   texture the host writes, a texture object), and each change there is
///   told (`crate::resource`'s `object_changed`), which makes the staged
///   views of that address again (`super::stage::changed`);
/// - a host copy is made once, with its twin, before the staged view's own
///   host view is made of it, and is kept until the title releases the
///   texture, which ends the views of it (`super::stage::forgot`; the
///   textures made for placed views are kept for the run).
pub(crate) struct TextureUse {
    /// A view the title placed, as a view of the texture made for its
    /// memory or cast over it ([`placed_texture`]); none for any other view.
    pub(crate) placed: Option<View>,
    /// The host side of the view (as placed).
    pub(crate) side: TextureSide,
}

/// A texture view's host side, as a use asks for it ([`TextureUse`]).
#[derive(Default)]
pub(crate) struct TextureSide {
    /// A view the title placed in another format that is a view of the
    /// texture the host writes there (`crate::formatviews`).
    pub(crate) cast: bool,
    /// The texture's host copy.
    pub(crate) copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which the
    /// writes go to (`crate::resource::Twin`).
    pub(crate) twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// Of a shader view of a texture made for a placed view: the texture the
    /// host writes in the same memory, whose texels it shows
    /// (`crate::resource::alias_of`).
    pub(crate) alias: Option<usize>,
}

impl TextureSide {
    /// Of `view`, a view as [`placed_texture`] leaves it (`placed`: one it
    /// gave), found as a use finds it: the host copy is made if it is not
    /// yet. Empty for a view of neither kind.
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(resource, _) => {
                let this = *resource as crate::object::This;
                TextureSide {
                    cast: placed && !crate::resource::made_for_views(this),
                    copy: crate::resource::host_side(this).map(|(copy, _)| copy),
                    twin: None,
                    alias: crate::resource::alias_of(this).map(|source| source as usize),
                }
            }
            View::Unordered(resource, ..) => match crate::resource::host_side(*resource as crate::object::This) {
                Some((copy, twin)) => TextureSide { copy: Some(copy), twin, ..TextureSide::default() },
                None => TextureSide::default(),
            },
            _ => TextureSide::default(),
        }
    }

    /// Whether `other` is the same host side.
    #[cfg(feature = "diagnostics")]
    fn same(&self, other: &TextureSide) -> bool {
        fn same<T>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        self.cast == other.cast
            && same(&self.copy, &other.copy)
            && same(&self.twin, &other.twin)
            && self.alias == other.alias
    }
}

/// What a use of `view` finds it to be ([`TextureUse`]), asked as a use asks,
/// if it is a view of a texture: a shader or unordered view of one, or a
/// view the title placed in a texture's memory. None for a view of a buffer
/// and of nothing.
pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
    const BUFFER: u32 = 1;
    let placed = placed_texture(view);
    let shown = placed.as_ref().unwrap_or(view);
    let texture = match shown {
        View::Shader(r, _) | View::Unordered(r, ..) => {
            *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
        }
        View::Placed(false, resource, _) => resource[0] != BUFFER,
        _ => false,
    };
    if !texture {
        return None;
    }
    let side = TextureSide::of(shown, placed.is_some());
    Some(TextureUse { placed, side })
}

/// Diagnostics builds: at every use of a
/// staged view's kept [`TextureUse`], it is compared with the one a use
/// finds now ([`texture_use`]); differences counted (`drawstat`), the first
/// few said. What a use finds now is asked as a use asks: the host copy of
/// a texture the kept one does not name is made if it is not yet, as the
/// use would have made it without the kept one.
#[cfg(feature = "diagnostics")]
pub(crate) mod texture_check {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::{TextureUse, View, drawstat};

    /// `kept`, a staged view's of `view`, against what a use finds now.
    pub(crate) fn compare(view: &View, kept: &TextureUse) {
        drawstat::add(drawstat::TEXTURE_CHECK_COMPARED, 1);
        let fresh = super::texture_use(view);
        if fresh.as_ref().is_some_and(|f| f.placed == kept.placed && f.side.same(&kept.side)) {
            return;
        }
        drawstat::add(drawstat::TEXTURE_CHECK_DIFFERENT, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let describe = |t: Option<&TextureUse>| match t {
                Some(t) => format!(
                    "placed {:?}, cast {}, copy {:?}, twin {}, alias {:x?}",
                    t.placed,
                    t.side.cast,
                    t.side.copy.as_ref().map(std::sync::Arc::as_ptr),
                    t.side.twin.is_some(),
                    t.side.alias,
                ),
                None => "no texture".into(),
            };
            tracing::warn!(
                ?view,
                "bind path check: a staged view kept another texture than a use finds now: kept {}, found {} \
                 (the first 16 are said)",
                describe(Some(kept)),
                describe(fresh.as_ref()),
            );
        }
    }
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(in crate::descriptor) fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
            return crate::shows::wrote(at, None, "null");
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
    crate::shows::wrote(at, None, "null");
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(in crate::descriptor) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}
} // mod win

#[cfg(target_os = "linux")]
mod linux {
    use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};
    use std::sync::{Arc, Mutex, RwLock};

    use larp_gpu_abi::{
        BufferId, BufferSrvDesc, BufferUavDesc, CbvDesc, ComponentMapping, DescHeapHandle,
        DescHeapKind, DxgiFormat, ImageId, ImageSrvDesc, ImageUavDesc, MemoryPool, SamplerDesc,
    };

    use crate::descriptor::{VIEW_TAG, View, view_at};
    use crate::host::host;

    const PORTABLE_VIEWS: u32 = larp_gpu_abi::MAX_VIEW_SLOTS_PORTABLE;
    const SINGLES: u32 = 1 << 17;
    const STAGED: u32 = 1 << 18;
    const SAMPLERS: u32 = larp_gpu_abi::MAX_SAMPLER_SLOTS;
    const REMADE_AWAY: u64 = u32::MAX as u64;

    macro_rules! once {
        ($($arg:tt)*) => {{
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!($($arg)*));
        }};
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum By {
        Write,
        Draw,
        Drain,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) struct KeptBuffer(BufferId);

    impl KeptBuffer {
        pub(crate) fn new(id: BufferId) -> Self {
            crate::host::ref_buffer(id);
            Self(id)
        }
    }

    impl Clone for KeptBuffer {
        fn clone(&self) -> Self {
            Self::new(self.0)
        }
    }

    impl Drop for KeptBuffer {
        fn drop(&mut self) {
            crate::host::unref_buffer(self.0);
        }
    }

    #[derive(Clone)]
    pub(crate) enum KeptResource {
        Buffer(KeptBuffer),
        Owned(crate::host::OwnedBuffer),
        Image(ImageId),
    }

    impl PartialEq for KeptResource {
        fn eq(&self, other: &Self) -> bool {
            match (self, other) {
                (Self::Buffer(a), Self::Buffer(b)) => a == b,
                (Self::Owned(a), Self::Owned(b)) => a.id() == b.id(),
                (Self::Image(a), Self::Image(b)) => a == b,
                _ => false,
            }
        }
    }

    impl Eq for KeptResource {}

    pub(in crate::descriptor) type Kept = Option<KeptResource>;

    pub(crate) static REFUSED_VIEWS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static PLACED_TEXTURE_SLOTS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static OBJECT_TEXTURE_SLOTS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static FREED_SLOTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    #[cfg(feature = "diagnostics")]
    pub(crate) static DEVICE_WRITES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

    pub(crate) fn is_texture_view(view: &View) -> bool {
        match view {
            View::Placed(false, resource, _) => resource[0] != 1,
            View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
            _ => false,
        }
    }

    pub(crate) fn device_removed() -> Option<String> {
        crate::backend::backend()?.device_removed_reason()
    }

    pub(crate) fn near_heaps(va: u64) -> String {
        let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        let mut text = String::new();
        for &(start, bytes, step, sampler) in ranges.iter() {
            let kind = if sampler { "sampler" } else { "view" };
            let step = step.max(1);
            let place = if va < start {
                format!("{:#x} below", start - va)
            } else if va < start + bytes {
                format!("inside, slot {}", (va - start) / step)
            } else {
                format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
            };
            text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
        }
        text
    }

    fn region_sizes(size: u32) -> (u32, u32) {
        if size >= 1_000_000 {
            (SINGLES, STAGED)
        } else {
            let singles = (size / 4).clamp(16_384, SINGLES);
            let staged = (size / 16).min(4_096);
            (singles, staged)
        }
    }

    pub(in crate::descriptor) fn title_end(size: u32) -> u32 {
        let (singles, staged) = region_sizes(size);
        size.saturating_sub(2 + singles + staged)
    }

    pub(crate) fn probe_view_limit() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let views = crate::backend::backend()
                .map(|b| {
                    let cap = b.capabilities().view_heap_limit;
                    let req = if cap > 32_768 { cap } else { PORTABLE_VIEWS };
                    match b.create_descriptor_heap(DescHeapKind::View, req) {
                        Ok((handle, info)) => {
                            b.destroy_descriptor_heap(handle);
                            info.count
                        }
                        Err(_) => req.min(PORTABLE_VIEWS),
                    }
                })
                .filter(|&v| v > 32_768)
                .unwrap_or(PORTABLE_VIEWS);
            larp_shader::emit::set_view_heap_limit(views - 1);
            let end = title_end(views);
            larp_shader::emit::set_view_title_limit(end);
            tracing::info!(views, title_slots = end, "host view heaps: limit configured from HostBackend");
        });
    }

    pub(crate) struct Shifts {
        ptr: *mut u32,
        held: Box<[AtomicU8]>,
    }
    unsafe impl Send for Shifts {}
    unsafe impl Sync for Shifts {}

    impl Shifts {
        fn new(ptr: *mut u32) -> Self {
            let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT)
                .map(|_| AtomicU8::new(0))
                .collect();
            Shifts { ptr, held }
        }
    }

    pub(in crate::descriptor) fn write_shift(shifts: Option<&Shifts>, index: u32, shift: u32) {
        let Some((s, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
            return;
        };
        if s.ptr.is_null() || u32::from(held.load(Relaxed)) == shift {
            return;
        }
        held.store(shift as u8, Relaxed);
        unsafe { s.ptr.add(index as usize).write_volatile(shift) };
    }

    #[cfg(feature = "diagnostics")]
    pub(in crate::descriptor) fn shifts_line(_frames: f64) {}

    pub(crate) mod buffer_null {
        pub(crate) const NO_COPY: u8 = 10;
        pub(crate) const OFF_ELEMENT: u8 = 11;
        pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
        pub(crate) const TYPELESS: u8 = 13;
        pub(crate) const NO_ELEMENTS: u8 = 14;
        pub(crate) const PAST_END: u8 = 15;
        pub(crate) const RAW_REFUSED: u8 = 16;
        pub(crate) const REFUSED: u8 = 17;
        pub(crate) const NOT_WRITABLE: u8 = 18;
        pub(crate) const STRUCTURED_OFF_16: u8 = 19;
        pub(crate) const ROOT_OFF_16: u8 = 20;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(in crate::descriptor) enum NotFed {
        Typed,
        Outside,
    }

    fn srv_buffer_fields(words: &[u32; 10]) -> (u32, u64, u32, u32, u32) {
        let format = crate::resource::pc_format(words[0]);
        let first = u64::from(words[4]) | (u64::from(words[5]) << 32);
        (format, first, words[6], words[7], words[8])
    }

    fn uav_buffer_fields(words: &[u32; 10]) -> (u32, u64, u32, u32, u64, u32) {
        let format = crate::resource::pc_format(words[0]);
        let first = u64::from(words[2]) | (u64::from(words[3]) << 32);
        let counter = u64::from(words[6]) | (u64::from(words[7]) << 32);
        (format, first, words[4], words[5], counter, words[8])
    }

    fn buffer_element_size(format: u32, stride: u32, raw: bool) -> u64 {
        if stride > 0 {
            u64::from(stride)
        } else if raw {
            4
        } else {
            crate::resource::element(format).map_or(0, |(bytes, _)| bytes)
        }
    }

    fn view_stride(view: &View) -> Option<u32> {
        const BUFFER: u32 = 1;
        let (words, unordered): (&[u32; 10], bool) = match view {
            View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
            View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
            View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
                (d[..10].try_into().ok()?, *unordered)
            }
            _ => return None,
        };
        let (format, stride, raw) = if unordered {
            let (f, _, _, s, _, flags) = uav_buffer_fields(words);
            (f, s, (flags & 1) != 0)
        } else {
            let (f, _, _, s, flags) = srv_buffer_fields(words);
            (f, s, (flags & 1) != 0)
        };
        Some(if stride > 0 {
            stride
        } else if raw {
            1
        } else {
            crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
        })
    }

    pub(in crate::descriptor) fn fed_bytes(resource: &[u32; 14], desc: &[u32; 16]) -> Result<(u64, u32), NotFed> {
        let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
        let (format, first, count, stride, flags) = srv_buffer_fields(words);
        let raw = format == 39 && (flags & 1) != 0;
        let structured = format == 0 && stride > 0;
        if !raw && !structured {
            return Err(NotFed::Typed);
        }
        let base = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
        let width = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
        let element = buffer_element_size(format, stride, raw);
        let read = base.checked_add(first.saturating_mul(element)).unwrap_or(u64::MAX);
        let bytes = u64::from(count) * element;
        match u32::try_from(bytes) {
            Ok(len)
                if len > 0
                    && crate::heapfeed::copy_holding(base, width.max(1)).is_some()
                    && crate::heapfeed::holds(read, bytes) =>
            {
                Ok((read, len))
            }
            _ => Err(NotFed::Outside),
        }
    }

    #[derive(Clone)]
    pub(crate) struct TextureUse {
        pub(crate) placed: Option<View>,
        pub(crate) side: TextureSide,
    }

    #[derive(Clone, Default)]
    pub(crate) struct TextureSide {
        pub(crate) cast: bool,
        pub(crate) image: Option<ImageId>,
        pub(crate) copy: Option<Arc<crate::resource::HostTexture>>,
        pub(crate) twin: Option<Arc<crate::resource::Twin>>,
        pub(crate) alias: Option<usize>,
    }

    impl TextureSide {
        pub(crate) fn of(view: &View, placed: bool) -> Self {
            match view {
                View::Shader(r, _) => {
                    let this = *r as crate::object::This;
                    let copy = crate::resource::host_side(this).map(|(c, _)| c);
                    let image = copy.as_ref().map(|c| c.image);
                    TextureSide {
                        cast: placed && !crate::resource::made_for_views(this),
                        image,
                        copy,
                        twin: None,
                        alias: crate::resource::alias_of(this).map(|source| source as usize),
                    }
                }
                View::Unordered(r, _, _) => match crate::resource::host_side(*r as crate::object::This) {
                    Some((copy, twin)) => TextureSide {
                        image: Some(copy.image),
                        copy: Some(copy),
                        twin,
                        ..TextureSide::default()
                    },
                    None => TextureSide::default(),
                },
                _ => TextureSide::default(),
            }
        }
    }

    pub(crate) fn texture_use(view: &View) -> Option<TextureUse> {
        const BUFFER: u32 = 1;
        let placed = placed_texture(view);
        let shown = placed.as_ref().unwrap_or(view);
        let texture = match shown {
            View::Shader(r, _) | View::Unordered(r, ..) => {
                *r != 0 && crate::resource::buffer_bytes(*r as crate::object::This).is_none()
            }
            View::Placed(false, resource, _) => resource[0] != BUFFER,
            _ => false,
        };
        if !texture {
            return None;
        }
        let side = TextureSide::of(shown, placed.is_some());
        Some(TextureUse { placed, side })
    }

    pub(crate) fn placed_texture(view: &View) -> Option<View> {
        placed_texture_with(view, false)
    }

    fn placed_texture_with(view: &View, making: bool) -> Option<View> {
        const BUFFER: u32 = 1;
        use crate::formatviews::{N, add};
        let View::Placed(unordered, resource, desc) = view else {
            return None;
        };
        if resource[0] == BUFFER || crate::texevents::takes(view) {
            return None;
        }
        let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
        let words: Option<[u32; 10]> = desc[..10].try_into().ok();
        if *unordered {
            let tex = crate::resource::target_at(address)
                .or_else(|| crate::resource::texture_at(address, resource))?;
            return Some(View::Unordered(tex as usize, 0, words));
        }
        let format = if desc[0] != 0 { desc[0] } else { resource[8] };
        match crate::resource::cast_at(address, resource, format) {
            Some(Ok((written, copy))) => {
                if making {
                    add(N::Views, 1);
                    copy.note_cast_view();
                }
                return Some(View::Shader(written as usize, words));
            }
            Some(Err(why)) if making => add(
                match why {
                    crate::resource::Left::Shape => N::LeftShape,
                    crate::resource::Left::NotCastable => N::LeftNotCastable,
                },
                1,
            ),
            _ => {}
        }
        let texture = crate::resource::texture_at(address, resource)?;
        Some(View::Shader(texture as usize, words))
    }

    pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
        let (base, words, unordered): (u64, &[u32; 10], bool) = match view {
            View::Shader(r, Some(desc)) => (
                crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
                desc,
                false,
            ),
            View::Placed(false, resource, desc) if resource[0] == 1 => (
                u64::from(desc[10]) | (u64::from(desc[11]) << 32),
                desc[..10].try_into().ok()?,
                false,
            ),
            View::Unordered(r, _, Some(desc)) => (
                crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
                desc,
                true,
            ),
            View::Placed(true, resource, desc) if resource[0] == 1 => (
                u64::from(desc[10]) | (u64::from(desc[11]) << 32),
                desc[..10].try_into().ok()?,
                true,
            ),
            _ => return None,
        };
        let (first, count, element) = if unordered {
            let (format, first, count, stride, _, flags) = uav_buffer_fields(words);
            let element = buffer_element_size(format, stride, (flags & 1) != 0);
            if element == 0 {
                return None;
            }
            (first, count, element)
        } else {
            let (format, first, count, stride, flags) = srv_buffer_fields(words);
            (first, count, buffer_element_size(format, stride, (flags & 1) != 0))
        };
        Some((base + first * element, u64::from(count) * element))
    }

    pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
        match view {
            View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
                let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
                Some((data as u64, len))
            }
            View::Placed(_, resource, desc) if resource[0] == 1 => {
                let base = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                let width = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                let read_end = buffer_range(view).map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len));
                Some((base, crate::shadow::view_extent(base, width, read_end)))
            }
            _ => None,
        }
    }

    pub(crate) fn buffer_copy(view: &View) -> Option<(crate::shadow::Found, u64, u64)> {
        buffer_copy_by(view).map(|(copy, _)| copy)
    }

    pub(crate) fn buffer_copy_by(view: &View) -> Option<((crate::shadow::Found, u64, u64), (u64, u64))> {
        buffer_copy_watched(view)?.0
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn buffer_copy_watched(
        view: &View,
    ) -> Option<(Option<((crate::shadow::Found, u64, u64), (u64, u64))>, (u64, u64))> {
        let (address, len) = buffer_range(view)?;
        if len == 0 {
            return None;
        }
        let extent = buffer_extent(view);
        let end = address.saturating_add(len);
        let watch = extent.map_or((address, end), |(base, width)| {
            (base.min(address), base.saturating_add(width.max(1)).max(end))
        });
        if let Some((base, width)) = extent
            && address >= base
            && address - base < width.max(1)
            && let Some(shadow) = crate::shadow::found(base, width)
        {
            return Some((Some(((shadow, address, len), (base, width))), watch));
        }
        let found = crate::shadow::found(address, len).map(|shadow| ((shadow, address, len), (address, len)));
        Some((found, watch))
    }

    pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
        let mut out = [0u32; 10];
        let bytes = size_of::<T>().min(size_of::<[u32; 10]>());
        unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), out.as_mut_ptr().cast::<u8>(), bytes) };
        out
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) mod drawstat {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

        pub(crate) const TABLES: usize = 0;
        pub(crate) const TABLES_T: usize = 1;
        pub(crate) const LOOKED: usize = 2;
        pub(crate) const MADE: usize = 3;
        pub(crate) const MADE_BUFFERS: usize = 4;
        pub(crate) const MADE_T: usize = 5;
        pub(crate) const LOCK_WAITS: usize = 6;
        pub(crate) const LOCK_T: usize = 7;
        pub(crate) const READABLE: usize = 8;
        pub(crate) const READABLE_T: usize = 9;
        pub(crate) const BUFFER_OWNED: usize = 10;
        pub(crate) const BUFFER_REFRESH: usize = 11;
        pub(crate) const BUFFER_NONE: usize = 12;
        pub(crate) const TEXTURE: usize = 13;
        pub(crate) const TEXTURE_UNORDERED: usize = 15;
        pub(crate) const OTHER: usize = 16;
        pub(crate) const FIND_ROOT_SRV: usize = 17;
        pub(crate) const SLOTS_ROOT_UAVS: usize = 18;
        pub(crate) const LIST_BINDS: usize = 19;
        pub(crate) const LIST_T: usize = 20;
        pub(crate) const LIST_NONE: usize = 21;
        pub(crate) const LIST_DROPPED: usize = 22;
        pub(crate) const LIST_TABLES: usize = 23;
        pub(crate) const LIST_STAGED: usize = 24;
        pub(crate) const LIST_CONSTANT: usize = 25;
        pub(crate) const LIST_SINGLE: usize = 26;
        pub(crate) const LIST_NULL: usize = 27;
        pub(crate) const LIST_ELSEWHERE: usize = 28;
        pub(crate) const LIST_SINGLES: usize = 29;
        pub(crate) const FINDS: usize = 30;
        pub(crate) const FIND_KINDS: usize = 8;
        pub(crate) const RESOLVED_STAGED: usize = 38;
        pub(crate) const RESOLVED_MEMO: usize = 39;
        pub(crate) const CHECK_COMPARED: usize = 40;
        pub(crate) const CHECK_DIFFERENT: usize = 41;
        pub(crate) const CHECK_DIFFERENT_TOLD: usize = 42;
        pub(crate) const TEXTURE_RESOLVED: usize = 43;
        pub(crate) const TEXTURE_CHECK_COMPARED: usize = 44;
        pub(crate) const TEXTURE_CHECK_DIFFERENT: usize = 45;
        pub(crate) const TARGETS_NOTED: usize = 46;
        pub(crate) const TARGETS_SKIPPED: usize = 47;
        pub(crate) const TARGETS_COMPARED: usize = 48;
        pub(crate) const TARGETS_DIFFERENT: usize = 49;
        pub(crate) const REFRESHES: usize = 53;
        pub(crate) const COPIES_HELD: usize = 54;
        pub(crate) const COPIES_HELD_AGAIN: usize = 55;
        pub(crate) const REPEAT_COMPARED: usize = 56;
        pub(crate) const REPEAT_DIFFERENT: usize = 57;
        pub(crate) const SIGHTS: usize = 58;
        pub(crate) const CONSTANTS_OFF_256: usize = 64;
        pub(crate) const CONSTANTS_NOT_VIEWED: usize = 65;
        pub(crate) const CONSTANTS_FILLED: usize = 66;
        pub(crate) const CONSTANTS_MADE: usize = 67;
        pub(crate) const CONSTANTS_OTHER_RECORD: usize = 68;
        pub(crate) const CONSTANTS_OTHER_KIND: usize = 69;
        pub(crate) const CONSTANTS_NULL: usize = 70;
        pub(crate) const OWNED_FIRST: usize = 71;
        pub(crate) const OWNED_AGAIN: usize = 72;
        pub(crate) const OWNED_OBJECT: usize = 73;
        pub(crate) const UNORDERED_DECLARED: usize = 74;
        pub(crate) const RESOLVED_FED: usize = 75;
        pub(crate) const TEXTURE_KEPT: usize = 76;

        static TOTAL: [AtomicU64; 77] = [const { AtomicU64::new(0) }; 77];

        pub(crate) fn ticks() -> u64 {
            crate::host::now_us()
        }
        pub(crate) fn add(what: usize, n: u64) {
            if let Some(c) = TOTAL.get(what) {
                c.fetch_add(n, Relaxed);
            }
        }
        pub(crate) fn free_left(_free: u32) {}
        pub(crate) struct Span(usize, usize, u64);
        pub(crate) fn span(count: usize, time: usize) -> Span {
            Span(count, time, ticks())
        }
        impl Drop for Span {
            fn drop(&mut self) {
                add(self.0, 1);
                add(self.1, ticks().saturating_sub(self.2));
            }
        }
        pub(crate) fn line(_frames: f64) {}
    }

    const SLOT_LOCK_STRIPES: usize = 64;

    #[inline]
    fn fail_frame_stamp() -> u32 {
        let f = (crate::frame::current() as u32).wrapping_add(1);
        if f == 0 { 1 } else { f }
    }

    #[derive(Default)]
    struct BufferShadows {
        slot_shadow: crate::host::FastMap<u32, (u64, bool)>,
        unique_shadows: crate::host::FastMap<u64, (Arc<crate::shadow::Shadow>, u32, u32)>,
    }

    pub(crate) struct HostHeap {
        pub(crate) handle: DescHeapHandle,
        gpu: u64,
        step: u32,
        count: u32,
        dynamic: u32,
        dynamic_base: u32,
        sampler: bool,
        heap_view: ([AtomicU64; 2], Mutex<bool>),
        made: Vec<AtomicU64>,
        failed_key: Box<[AtomicU64]>,
        failed_frame: Box<[AtomicU32]>,
        written: Box<[AtomicU64]>,
        kept_bits: Box<[AtomicU64]>,
        buf_bits: Box<[AtomicU64]>,
        shadow_bits: Box<[AtomicU64]>,
        buf_count: AtomicU32,
        #[cfg(test)]
        null_writes: AtomicU32,
        write_lock: RwLock<()>,
        slot_locks: Box<[Mutex<()>; SLOT_LOCK_STRIPES]>,
        kept: Vec<Mutex<Kept>>,
        next: Mutex<(u32, Vec<bool>)>,
        free: AtomicU32,
        too_long: AtomicU32,
        strides: Option<(BufferId, u64, usize)>,
        shifts: Option<(BufferId, u64, Arc<Shifts>)>,
        buffers: Mutex<std::collections::BTreeSet<u32>>,
        changed: Mutex<std::collections::HashSet<u32>>,
        has_changes: std::sync::atomic::AtomicBool,
        buffer_shadows: Mutex<BufferShadows>,
        inval_seq: AtomicU64,
        refresh_frame_ro: AtomicU64,
        refresh_frame_rw: AtomicU64,
    }

    impl HostHeap {
        pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
            let host = host()?;
            let backend = host.backend();
            if !sampler {
                probe_view_limit();
            }
            let kind = if sampler { DescHeapKind::Sampler } else { DescHeapKind::View };
            let null = if sampler { 0 } else { larp_shader::emit::view_heap_limit() };
            let (fitted, size, singles, staged) = if sampler {
                (count, count.max(SAMPLERS), 0, 0)
            } else if null == 0 {
                (count, count + 1 + SINGLES + STAGED, SINGLES, STAGED)
            } else {
                let size = null + 1;
                let (singles, staged) = region_sizes(size);
                let end = title_end(size);
                (count.min(end), size, singles, staged)
            };
            let (handle, info) = match backend.create_descriptor_heap(kind, size) {
                Ok(made) => made,
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            };
            GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
                info.gpu_base,
                u64::from(size) * u64::from(info.descriptor_stride),
                u64::from(info.descriptor_stride),
                sampler,
            ));
            let table = |what: &'static str| -> Option<(BufferId, u64, usize)> {
                if sampler {
                    return None;
                }
                let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                let (buf, ptr) = host
                    .card_mapped_buffer(MemoryPool::Bind, bytes)
                    .or_else(|| host.upload_buffer(MemoryPool::Bind, bytes))?;
                unsafe { std::ptr::write_bytes(ptr, 0, bytes as usize) };
                let gpu = backend.buffer_gpu_address(buf);
                backend.set_buffer_debug_name(buf, what);
                Some((buf, gpu, ptr as usize))
            };
            let strides = table("element strides by view heap slot");
            let shifts = table("raw view shifts by view heap slot")
                .map(|(buf, gpu, ptr)| (buf, gpu, Arc::new(Shifts::new(ptr as *mut u32))));
            let (dynamic, dynamic_base) = if sampler {
                (0, fitted)
            } else {
                let end = if null == 0 { fitted } else { title_end(size) };
                (singles, end + 1)
            };
            let slots_end = if sampler { fitted } else { dynamic_base + singles + staged };
            let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
            let h = HostHeap {
                handle,
                gpu: info.gpu_base,
                step: info.descriptor_stride,
                count: fitted,
                dynamic,
                dynamic_base,
                sampler,
                heap_view: Default::default(),
                made: (0..fitted).map(|_| AtomicU64::new(0)).collect(),
                failed_key: (0..fitted).map(|_| AtomicU64::new(0)).collect(),
                failed_frame: (0..fitted).map(|_| AtomicU32::new(0)).collect(),
                written: (0..(size as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                kept_bits: (0..(slots_end as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                buf_bits: (0..(fitted as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                shadow_bits: (0..(fitted as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                buf_count: AtomicU32::new(0),
                #[cfg(test)]
                null_writes: AtomicU32::new(0),
                write_lock: RwLock::new(()),
                slot_locks: Box::new(std::array::from_fn(|_| Mutex::new(()))),
                kept: (0..slots_end).map(|_| Mutex::new(None)).collect(),
                next: Mutex::new((0, (0..dynamic).map(|at| at < fixed).collect())),
                free: AtomicU32::new(dynamic.saturating_sub(fixed)),
                too_long: AtomicU32::new(u32::MAX),
                strides,
                shifts,
                buffers: Mutex::default(),
                changed: Mutex::default(),
                has_changes: std::sync::atomic::AtomicBool::new(false),
                buffer_shadows: Mutex::default(),
                inval_seq: AtomicU64::new(0),
                refresh_frame_ro: AtomicU64::new(0),
                refresh_frame_rw: AtomicU64::new(0),
            };
            if !sampler {
                let shifts = h.shifts.as_ref().map(|s| s.2.clone());
                crate::descriptor::stage::use_region(handle, dynamic_base + singles, staged, shifts);
                #[cfg(feature = "diagnostics")]
                crate::loopreport::show(handle, dynamic_base);
                let title_null = h.title_null();
                let limit = size.saturating_sub(1);
                for slot in [0u32, title_null, limit] {
                    if slot < size {
                        init_null_slot(backend, handle, slot);
                        h.mark_written(slot);
                    }
                }
            }
            Some(h)
        }

        pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
            if n == 0 || n > self.dynamic || self.free.load(Relaxed) < n || n >= self.too_long.load(Relaxed) {
                return None;
            }
            let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let (cursor, taken) = &mut *next;
            let len = taken.len() as u32;
            let mut run = 0u32;
            let mut start = *cursor;
            for step in 0..len {
                let i = (*cursor + step) % len;
                if i == 0 {
                    run = 0;
                    start = 0;
                }
                if taken[i as usize] {
                    run = 0;
                    start = (i + 1) % len;
                } else {
                    if run == 0 {
                        start = i;
                    }
                    run += 1;
                    if run == n {
                        for k in 0..n {
                            taken[(start + k) as usize] = true;
                        }
                        *cursor = (start + n) % len;
                        self.free.fetch_sub(n, Relaxed);
                        return Some(self.dynamic_base + start);
                    }
                }
            }
            self.too_long.fetch_min(n, Relaxed);
            None
        }

        pub(crate) fn release(&self, first: u32, n: u32) {
            if n == 0 || first < self.dynamic_base {
                return;
            }
            let start = first - self.dynamic_base;
            if start >= self.dynamic {
                return;
            }
            let end = start.saturating_add(n).min(self.dynamic);
            for k in start..end {
                let slot = self.dynamic_base + k;
                if (slot as usize) < self.kept.len() {
                    self.keep(slot, None);
                }
                self.set_shift(slot, 0);
                self.set_buffer_shadow(slot, None);
            }
            let mut freed = 0u32;
            {
                let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
                let (_, taken) = &mut *next;
                for k in start..end {
                    if let Some(slot) = taken.get_mut(k as usize)
                        && *slot
                    {
                        *slot = false;
                        freed += 1;
                    }
                }
            }
            if freed != 0 {
                self.free.fetch_add(freed, Relaxed);
                self.too_long.store(u32::MAX, Relaxed);
            }
        }

        pub(crate) fn apart<R>(&self, f: impl FnOnce() -> R) -> R {
            let _held = self.write_lock.write().unwrap_or_else(|e| e.into_inner());
            f()
        }

        #[inline]
        pub(crate) fn keeps(&self, index: u32) -> bool {
            self.kept_bits
                .get(index as usize / 64)
                .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
        }

        #[inline]
        fn is_buf(&self, index: u32) -> bool {
            self.buf_bits
                .get(index as usize / 64)
                .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
        }

        #[inline]
        fn has_buffer_shadow(&self, index: u32) -> bool {
            self.shadow_bits
                .get(index as usize / 64)
                .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
        }

        fn set_buffer_shadow(&self, index: u32, next: Option<(Arc<crate::shadow::Shadow>, bool)>) {
            if index >= self.count {
                return;
            }
            if next.is_none() && !self.has_buffer_shadow(index) {
                return;
            }
            let mut guard = self.buffer_shadows.lock().unwrap_or_else(|e| e.into_inner());
            let shadows = &mut *guard;
            let idx = index as usize;
            let bit = 1u64 << (index % 64);
            match next {
                Some((shadow, is_uav)) => {
                    let new_id = shadow.id();
                    if shadows.slot_shadow.get(&index) == Some(&(new_id, is_uav)) {
                        return;
                    }
                    if let Some((old_id, old_uav)) = shadows.slot_shadow.insert(index, (new_id, is_uav))
                        && let Some(entry) = shadows.unique_shadows.get_mut(&old_id)
                    {
                        entry.1 = entry.1.saturating_sub(1);
                        if old_uav {
                            entry.2 = entry.2.saturating_sub(1);
                        }
                        if entry.1 == 0 {
                            shadows.unique_shadows.remove(&old_id);
                        }
                    }
                    match shadows.unique_shadows.get_mut(&new_id) {
                        Some(entry) => {
                            entry.1 = entry.1.saturating_add(1);
                            if is_uav {
                                entry.2 = entry.2.saturating_add(1);
                            }
                        }
                        None => {
                            shadows.unique_shadows.insert(new_id, (shadow, 1, u32::from(is_uav)));
                        }
                    }
                    if let Some(w) = self.shadow_bits.get(idx / 64) {
                        w.fetch_or(bit, Release);
                    }
                }
                None => {
                    if let Some((old_id, old_uav)) = shadows.slot_shadow.remove(&index)
                        && let Some(entry) = shadows.unique_shadows.get_mut(&old_id)
                    {
                        entry.1 = entry.1.saturating_sub(1);
                        if old_uav {
                            entry.2 = entry.2.saturating_sub(1);
                        }
                        if entry.1 == 0 {
                            shadows.unique_shadows.remove(&old_id);
                        }
                    }
                    if let Some(w) = self.shadow_bits.get(idx / 64) {
                        w.fetch_and(!bit, Release);
                    }
                }
            }
        }

        #[allow(dead_code)]
        pub(crate) fn active_buffer_shadows(&self, out: &mut Vec<Arc<crate::shadow::Shadow>>) {
            out.clear();
            let shadows = self.buffer_shadows.lock().unwrap_or_else(|e| e.into_inner());
            out.reserve(shadows.unique_shadows.len());
            for (shadow, _, _) in shadows.unique_shadows.values() {
                out.push(Arc::clone(shadow));
            }
        }

        pub(crate) fn active_buffer_shadows_access(&self, out: &mut Vec<(Arc<crate::shadow::Shadow>, bool)>) {
            out.clear();
            let shadows = self.buffer_shadows.lock().unwrap_or_else(|e| e.into_inner());
            out.reserve(shadows.unique_shadows.len());
            for (shadow, _, uav_refs) in shadows.unique_shadows.values() {
                out.push((Arc::clone(shadow), *uav_refs > 0));
            }
        }

        #[inline]
        pub(crate) fn inval_seq(&self) -> u64 {
            self.inval_seq.load(Acquire)
        }

        #[inline]
        pub(crate) fn claim_frame_refresh(&self, frame: u64, stores: bool) -> bool {
            let gate = if stores { &self.refresh_frame_rw } else { &self.refresh_frame_ro };
            gate.swap(frame, AcqRel) != frame
        }

        #[inline]
        fn is_failed_this_frame(&self, idx: usize, key: u64) -> bool {
            let frame = fail_frame_stamp();
            self.failed_frame[idx].load(Acquire) == frame
                && self.failed_key[idx].load(Acquire) == key
                && self.failed_frame[idx].load(Acquire) == frame
        }

        #[inline]
        fn note_failed(&self, idx: usize, key: u64) {
            let frame = fail_frame_stamp();
            self.failed_frame[idx].store(0, Release);
            self.failed_key[idx].store(key, Release);
            self.failed_frame[idx].store(frame, Release);
        }

        #[inline]
        fn clear_failed(&self, idx: usize) {
            if self.failed_frame[idx].load(Relaxed) != 0 {
                self.failed_frame[idx].store(0, Release);
                self.failed_key[idx].store(0, Release);
            }
        }

        pub(crate) fn buffer_slots(&self) -> Vec<u32> {
            if self.buf_count.load(Acquire) == 0 {
                return Vec::new();
            }
            self.buffers.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect()
        }

        pub(crate) fn has_buffer_changes(&self) -> bool {
            self.has_changes.load(Acquire)
        }

        pub(crate) fn buffer_changes(&self) -> Vec<u32> {
            let mut changed = self.changed.lock().unwrap_or_else(|e| e.into_inner());
            self.has_changes.store(false, Release);
            std::mem::take(&mut *changed).into_iter().collect()
        }

        pub(crate) fn buffer_slot_freed(&self, index: u32) {
            FREED_SLOTS[0].fetch_add(1, Relaxed);
            self.set_buffer_shadow(index, None);
            if !self.is_buf(index) {
                return;
            }
            if self.buffers.lock().unwrap_or_else(|e| e.into_inner()).contains(&index) {
                FREED_SLOTS[1].fetch_add(1, Relaxed);
                self.changed.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
                self.has_changes.store(true, Release);
            }
        }

        fn is_written(&self, index: u32) -> bool {
            self.written
                .get(index as usize / 64)
                .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
        }

        fn mark_written(&self, index: u32) {
            if let Some(w) = self.written.get(index as usize / 64) {
                w.fetch_or(1u64 << (index % 64), Release);
            }
        }

        fn note_buffer(&self, index: u32, view: Option<&View>, mark_changed: bool) {
            if self.sampler {
                return;
            }
            match view {
                Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                    PLACED_TEXTURE_SLOTS.fetch_add(1, Relaxed);
                }
                Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                    OBJECT_TEXTURE_SLOTS.fetch_add(1, Relaxed);
                }
                _ => {}
            }
            let stride = view.and_then(view_stride);
            if let Some(stride_val) = stride {
                if let Some((_, _, data)) = &self.strides
                    && index < larp_shader::emit::SLOT_STRIDES_COUNT
                {
                    unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride_val) };
                }
                if !self.is_buf(index) {
                    let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
                    if buffers.insert(index) {
                        self.buf_count.fetch_add(1, Release);
                    }
                    if let Some(w) = self.buf_bits.get(index as usize / 64) {
                        w.fetch_or(1u64 << (index % 64), Release);
                    }
                }
                if mark_changed {
                    self.changed.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
                    self.has_changes.store(true, Release);
                }
            } else if self.is_buf(index) {
                if let Some((_, _, data)) = &self.strides
                    && index < larp_shader::emit::SLOT_STRIDES_COUNT
                {
                    unsafe { (*data as *mut u32).add(index as usize).write_volatile(0) };
                }
                let was = {
                    let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
                    let removed = buffers.remove(&index);
                    if removed {
                        self.buf_count.fetch_sub(1, Release);
                    }
                    if let Some(w) = self.buf_bits.get(index as usize / 64) {
                        w.fetch_and(!(1u64 << (index % 64)), Release);
                    }
                    removed
                };
                if was && mark_changed {
                    self.changed.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
                    self.has_changes.store(true, Release);
                }
            }
        }

        pub(crate) fn title_null(&self) -> u32 {
            self.dynamic_base.saturating_sub(1)
        }

        pub(crate) fn count(&self) -> u32 {
            self.count
        }

        pub(crate) fn strides_gpu(&self) -> Option<u64> {
            self.strides.as_ref().map(|s| s.1)
        }

        pub(crate) fn shifts_gpu(&self) -> Option<u64> {
            self.shifts.as_ref().map(|s| s.1)
        }

        pub(crate) fn strides_bda(&self) -> Option<(u64, u32)> {
            self.strides.as_ref().map(|s| (s.1, larp_shader::emit::SLOT_STRIDES_COUNT * 4))
        }

        pub(crate) fn shifts_bda(&self) -> Option<(u64, u32)> {
            self.shifts.as_ref().map(|s| (s.1, larp_shader::emit::SLOT_STRIDES_COUNT * 4))
        }

        pub(crate) fn set_shift(&self, index: u32, shift: u32) {
            write_shift(self.shifts.as_ref().map(|s| &*s.2), index, shift);
        }

        fn keep(&self, index: u32, resource: Kept) {
            let idx = index as usize;
            let Some(slot) = self.kept.get(idx) else {
                return;
            };
            let has = resource.is_some();
            if !has && !self.keeps(index) {
                return;
            }
            let prev = {
                let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
                let prev = std::mem::replace(&mut *guard, resource);
                if let Some(w) = self.kept_bits.get(idx / 64) {
                    let bit = 1u64 << (index % 64);
                    if has {
                        w.fetch_or(bit, Release);
                    } else {
                        w.fetch_and(!bit, Release);
                    }
                }
                prev
            };
            drop(prev);
        }

        pub(crate) fn make_null(&self, index: u32) {
            if !self.sampler {
                null_view(self.handle, index);
                self.mark_written(index);
            }
            self.set_shift(index, 0);
            if index < self.count {
                self.clear_failed(index as usize);
                self.keep(index, None);
                self.set_buffer_shadow(index, None);
            }
        }

        pub(crate) fn make_dynamic(&self, index: u32, view: &View) {
            let kept = make(view, self.handle, index);
            if kept.is_none() && !self.sampler {
                null_for(view, self.handle, index);
            }
            if !self.sampler || kept.is_some() {
                self.mark_written(index);
            }
            if let Some((_, _, data)) = &self.strides
                && index < larp_shader::emit::SLOT_STRIDES_COUNT
            {
                let stride = view_stride(view).unwrap_or(0);
                unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride) };
            }
            self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
            self.keep(index, kept.and_then(|k| k.0));
        }

        pub(crate) fn make_dynamic_on(
            &self,
            list: &crate::host::HostList,
            index: u32,
            handle: u64,
            key: u64,
            view: &View,
        ) -> bool {
            let mut reusable = true;
            let kept = match view {
                View::Constant(addr, size) => {
                    let bytes = constant_bytes(*size);
                    if let Some(shadow) = crate::shadow::find(*addr, u64::from(*size))
                        && shadow.gpu(*addr).is_multiple_of(16)
                    {
                        let gpu = shadow.gpu(*addr);
                        if let Some(b) = crate::backend::backend() {
                            b.write_cbv(self.handle, index, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
                            Some((Some(KeptResource::Buffer(KeptBuffer::new(shadow.buffer))), 0))
                        } else {
                            None
                        }
                    } else {
                        reusable = false;
                        crate::backend::backend().and_then(|backend| {
                            let raw = backend
                                .create_buffer(larp_gpu_abi::MemoryKind::Upload, MemoryPool::Upload, u64::from(bytes), false, false)
                                .ok()?;
                            let Some(ptr) = backend.buffer_mapped_ptr(raw) else {
                                backend.destroy_buffer(raw);
                                return None;
                            };
                            let copy_len = usize::min(*size as usize, bytes as usize);
                            let ok = unsafe {
                                std::ptr::write_bytes(ptr, 0, bytes as usize);
                                let dst = std::slice::from_raw_parts_mut(ptr, copy_len);
                                crate::host::read_into(*addr as *const u8, dst)
                            };
                            if !ok {
                                backend.destroy_buffer(raw);
                                return None;
                            }
                            list.defer_fill(ptr, *addr as *const u8, copy_len, crate::host::StepFrom::FillTable);
                            let gpu = backend.buffer_gpu_address(raw);
                            backend.write_cbv(self.handle, index, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
                            Some((Some(KeptResource::Owned(crate::host::OwnedBuffer::new(raw))), 0))
                        })
                    }
                }
                _ if crate::descriptor::structure_address(view).is_some() => {
                    reusable = false;
                    crate::descriptor::structure_address(view)
                        .and_then(|va| crate::rt::show_on(list, va, self.handle, index))
                        .map(|b| (Some(KeptResource::Buffer(KeptBuffer::new(b))), 0))
                }
                _ if crate::texevents::takes(view) => {
                    match crate::texevents::hold(handle, key, view, true) {
                        crate::texevents::Hold::Keep => make_event(view, self.handle, index).map(|(k, _)| (k, 0)),
                        crate::texevents::Hold::Make(m, found) => {
                            let event = make_event_found(self.handle, index, found.take());
                            match (&event, m) {
                                (None, _) => crate::texevents::unshown(handle),
                                (Some(_), Some(m)) => crate::texevents::slot_made(m),
                                (Some(_), None) => {}
                            }
                            event.map(|(k, _)| (k, 0))
                        }
                    }
                }
                _ => make(view, self.handle, index),
            };
            if kept.is_none() && !self.sampler {
                null_for(view, self.handle, index);
            }
            if !self.sampler || kept.is_some() {
                self.mark_written(index);
            }
            if let Some((_, _, data)) = &self.strides
                && index < larp_shader::emit::SLOT_STRIDES_COUNT
            {
                let stride = view_stride(view).unwrap_or(0);
                unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride) };
            }
            self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
            self.keep(index, kept.and_then(|k| k.0));
            reusable
        }

        pub(crate) fn write_cbv_at(&self, index: u32, gpu: u64, size_in_bytes: u32) {
            if let Some(b) = crate::backend::backend() {
                b.write_cbv(self.handle, index, &CbvDesc { buffer_location: gpu, size_in_bytes });
            }
            self.mark_written(index);
            self.set_shift(index, 0);
            self.keep(index, None);
        }

        pub(crate) fn raw_at(&self, index: u32, buffer: &BufferId, offset: u64, len: u64) {
            if let Some(b) = crate::backend::backend() {
                let desc = BufferSrvDesc {
                    format: DxgiFormat(39),
                    first_element: offset / 4,
                    num_elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
                    structure_byte_stride: 0,
                    flags: 1,
                    byte_offset: 0,
                };
                b.write_srv_buffer(self.handle, index, *buffer, &desc);
            }
            self.mark_written(index);
            self.set_shift(index, 0);
            self.keep(index, Some(KeptResource::Buffer(KeptBuffer::new(*buffer))));
        }

        pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
            use std::sync::atomic::Ordering::{Acquire, Release};
            let (range, tried) = &self.heap_view;
            let within = |start: u64, end: u64| {
                (address >= start && address + u64::from(size) <= end && (address - start).is_multiple_of(16))
                    .then(|| ((address - start) / 16) as u32)
            };
            let end = range[1].load(Acquire);
            let start = range[0].load(Acquire);
            if end != 0 {
                return within(start, end);
            }
            if start == u64::MAX || self.sampler || self.dynamic == 0 {
                return None;
            }
            if self.dynamic_base != larp_shader::emit::heap_view_slot() {
                return None;
            }
            let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
            if *tried {
                let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
                return if end != 0 { within(start, end) } else { None };
            }
            let (buffer, from, len) = crate::heapfeed::card_buffer()?;
            *tried = true;
            let len = len.min(larp_shader::emit::CONSTANTS_REACH);
            self.raw_at(self.dynamic_base, &buffer, 0, len);
            range[0].store(from, Release);
            range[1].store(from + len, Release);
            within(from, from + len)
        }

        pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
            self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
        }

        pub(crate) fn made_key(&self, index: u32) -> u64 {
            self.made.get(index as usize).map_or(0, |s| s.load(Acquire))
        }

        pub(crate) fn mirror_if_needed(&self, index: u32, handle: u64) -> Option<View> {
            if index >= self.count {
                return None;
            }
            let idx = index as usize;
            let [tag, i, generation] = crate::descriptor::read_record::<3>(handle);
            let made = self.made[idx].load(Acquire);
            if tag == VIEW_TAG {
                let key = (u64::from(generation) << 32) | u64::from(i);
                if made == key && key != 0 {
                    if self.sampler {
                        return None;
                    }
                    if let Some(view) = view_at(i, generation) {
                        return Some(view);
                    }
                } else if made == 0 && key != 0 && self.is_failed_this_frame(idx, key) {
                    return None;
                }
            } else if made == 0 {
                if !self.sampler && self.is_buf(index) {
                    return self.mirror_by(index, handle, By::Draw);
                }
                return None;
            }
            self.mirror_by(index, handle, By::Draw)
        }

        pub(crate) fn raw_uav_at(&self, index: u32, buffer: &BufferId, offset: u64, len: u64) {
            if let Some(b) = crate::backend::backend() {
                let desc = BufferUavDesc {
                    format: DxgiFormat(39),
                    first_element: offset / 4,
                    num_elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
                    structure_byte_stride: 0,
                    counter_offset_in_bytes: 0,
                    flags: 1,
                    counter_buffer: None,
                };
                b.write_uav_buffer(self.handle, index, *buffer, &desc);
            }
            self.mark_written(index);
            self.set_shift(index, 0);
            self.keep(index, Some(KeptResource::Buffer(KeptBuffer::new(*buffer))));
        }

        pub(crate) fn null_raw_uav_at(&self, index: u32) {
            self.keep(index, None);
            self.set_shift(index, 0);
            if let Some(b) = crate::backend::backend() {
                b.write_null_uav(self.handle, index, 1, DxgiFormat::UNKNOWN);
            }
            self.mark_written(index);
        }

        pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
            self.make_from(index, handle, by, false)
        }

        fn make_from(&self, index: u32, handle: u64, by: By, again: bool) -> Option<View> {
            let for_draw = by == By::Draw;
            #[cfg(feature = "diagnostics")]
            if !for_draw {
                DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
                if index >= self.count {
                    DEVICE_WRITES[1].fetch_add(1, Relaxed);
                }
            }
            if index >= self.count {
                return None;
            }
            let idx = index as usize;
            let _shared = self.write_lock.read().unwrap_or_else(|e| e.into_inner());
            let _slot_lock = self.slot_locks[idx & (SLOT_LOCK_STRIPES - 1)]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let slot = &self.made[idx];
            let [tag, i, generation] = crate::descriptor::read_record::<3>(handle);
            let key = (u64::from(generation) << 32) | u64::from(i);
            if !again
                && for_draw
                && tag == VIEW_TAG
                && key != 0
                && slot.load(Relaxed) == 0
                && self.is_failed_this_frame(idx, key)
            {
                return None;
            }
            let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
            let current = if view.is_some() { key } else { 0 };
            if !self.sampler
                && (again || slot.load(Relaxed) != current)
                && crate::texevents::freed_held(handle, view.as_ref(), for_draw)
            {
                return view;
            }
            let Some(view) = view else {
                if slot.load(Relaxed) != 0 {
                    slot.store(0, Release);
                    self.make_null(index);
                    self.note_buffer(index, None, !for_draw);
                    if !self.sampler {
                        crate::texevents::not_shown(handle);
                    }
                    self.inval_seq.fetch_add(1, Release);
                } else if for_draw {
                    self.note_buffer(index, None, false);
                    self.set_buffer_shadow(index, None);
                } else if !self.sampler {
                    crate::texevents::not_held(handle);
                }
                if for_draw && tag == VIEW_TAG && key != 0 {
                    self.note_failed(idx, key);
                } else {
                    self.clear_failed(idx);
                }
                return None;
            };
            if !again && slot.load(Relaxed) == key {
                self.clear_failed(idx);
                if !for_draw && !self.sampler {
                    crate::texevents::record_as_made(handle);
                }
            } else {
                let event = !self.sampler && crate::texevents::takes(&view);
                let mut making = None;
                let mut judged = None;
                if event {
                    match crate::texevents::hold(handle, key, &view, for_draw) {
                        crate::texevents::Hold::Keep => {
                            self.clear_failed(idx);
                            if again && slot.load(Relaxed) == key {
                                slot.store(REMADE_AWAY, Release);
                            }
                            return Some(view);
                        }
                        crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
                    }
                } else if !self.sampler {
                    if view.is_buffer() && slot.load(Relaxed) == 0 {
                        crate::texevents::not_held(handle);
                    } else {
                        crate::texevents::not_shown(handle);
                    }
                }
                self.note_buffer(index, Some(&view), !for_draw);
                let waiting = if for_draw || self.sampler { None } else { view.waiting_texture() };
                let waiting = waiting.filter(|&texture| {
                    let object = texture as crate::object::This;
                    if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                        return true;
                    }
                    if by == By::Drain {
                        crate::descriptor::stated_late(texture);
                    }
                    by == By::Drain
                });
                if let Some(texture) = waiting {
                    crate::descriptor::wait_for(texture, handle);
                    let object = texture as crate::object::This;
                    if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                        crate::descriptor::stated_late(texture);
                    }
                }
                let prev = slot.load(Relaxed);
                let had_kept = self.keeps(index);
                let later = !for_draw && (view.is_buffer() || waiting.is_some());
                let mut tracked_shadow: Option<(Arc<crate::shadow::Shadow>, bool)> = None;
                let kept = if later {
                    None
                } else if let Some(title) = crate::descriptor::structure_address(&view) {
                    crate::rt::show(handle, title, self.handle, index)
                        .map(|b| (Some(KeptResource::Buffer(KeptBuffer::new(b))), 0))
                } else if let Some(found) = judged {
                    let event = make_event_found(self.handle, index, found.take());
                    match (&event, making) {
                        (None, _) => {
                            crate::texevents::unshown(handle);
                        }
                        (Some(_), Some(m)) => crate::texevents::slot_made(m),
                        (Some(_), None) => {}
                    }
                    event.map(|(kept, _)| (kept, 0))
                } else {
                    make_inner(&view, self.handle, index, Some(&mut tracked_shadow))
                };
                if kept.is_some() {
                    self.mark_written(index);
                } else if !self.sampler && (!self.is_written(index) || prev != 0 || had_kept || !later) {
                    null_for(&view, self.handle, index);
                    self.mark_written(index);
                    #[cfg(test)]
                    self.null_writes.fetch_add(1, Relaxed);
                }
                self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
                self.keep(index, kept.as_ref().and_then(|k| k.0.clone()));
                self.set_buffer_shadow(index, tracked_shadow);
                let uncached_cbv = matches!(view, View::Constant(..))
                    && matches!(kept.as_ref().and_then(|k| k.0.as_ref()), Some(KeptResource::Owned(_)));
                let failed = kept.is_none() && !later;
                if for_draw && failed && key != 0 {
                    self.note_failed(idx, key);
                } else {
                    self.clear_failed(idx);
                }
                let new_key = if kept.is_none() || later || uncached_cbv { 0 } else { key };
                slot.store(new_key, Release);
                if (prev != 0 && prev != new_key) || (had_kept && prev != new_key) || by == By::Drain || again {
                    self.inval_seq.fetch_add(1, Release);
                }
                if for_draw && failed {
                    return None;
                }
            }
            Some(view)
        }

        pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
            let _ = self.make_from(index, handle, by, true);
        }

        pub(crate) fn unmake_shown(&self, index: u32, handle: u64, image: ImageId) -> bool {
            if index >= self.count {
                return false;
            }
            let idx = index as usize;
            let _shared = self.write_lock.read().unwrap_or_else(|e| e.into_inner());
            let _slot_lock = self.slot_locks[idx & (SLOT_LOCK_STRIPES - 1)]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let shows = self.keeps(index)
                && self.kept.get(idx).is_some_and(|k| {
                    *k.lock().unwrap_or_else(|e| e.into_inner()) == Some(KeptResource::Image(image))
                });
            if !shows || !crate::texevents::linger_over(handle) {
                return false;
            }
            self.clear_failed(idx);
            if let Some(slot) = self.made.get(idx) {
                let key = slot.swap(0, AcqRel);
                if key != 0 {
                    match view_at(key as u32, (key >> 32) as u32) {
                        Some(view) => null_for(&view, self.handle, index),
                        None => null_view(self.handle, index),
                    }
                    self.mark_written(index);
                }
            }
            self.keep(index, None);
            self.set_buffer_shadow(index, None);
            self.set_shift(index, 0);
            self.inval_seq.fetch_add(1, Release);
            true
        }

        pub(crate) fn copy_simple(&self, dst_slot: u32, src_heap: &HostHeap, src_slot: u32, count: u32) {
            if let Some(b) = crate::backend::backend() {
                b.copy_descriptors_simple(self.handle, dst_slot, src_heap.handle, src_slot, count);
            }
            for i in 0..count {
                self.mark_written(dst_slot + i);
            }
        }
    }

    pub(crate) fn bound_heaps(heaps: &[usize; 2]) -> (Option<DescHeapHandle>, Option<DescHeapHandle>) {
        let mut views = None;
        let mut samplers = None;
        for &h in heaps {
            if h == 0 {
                continue;
            }
            let heap = crate::descriptor::heap(h as crate::object::This);
            if let Some(host_heap) = heap.host() {
                if heap.samplers() {
                    samplers = Some(host_heap.handle);
                } else {
                    views = Some(host_heap.handle);
                }
            }
        }
        (views, samplers)
    }

    pub(crate) fn table_slot(handle: u64) -> Option<(DescHeapHandle, u32)> {
        let (heap, index) = crate::descriptor::shader_slot(handle)?;
        Some((heap.host()?.handle, index))
    }

    impl Drop for HostHeap {
        fn drop(&mut self) {
            if let Some(b) = crate::backend::backend() {
                b.destroy_descriptor_heap(self.handle);
            }
            if let Some(host) = host() {
                if let Some((buf, _, _)) = self.strides.take() {
                    host.retire_buffer(buf);
                }
                if let Some((buf, _, _)) = self.shifts.take() {
                    host.retire_buffer(buf);
                }
            }
        }
    }

    fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
        if element == 0 {
            return None;
        }
        let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
        let bytes = u64::from(count) * u64::from(element);
        if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
            return None;
        }
        let shift = start % 16;
        let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
        Some(((start - shift) / 4, dwords, shift as u32))
    }

    fn typeless_as_float(format: u32) -> Option<u32> {
        Some(match format {
            1 => 2,
            5 => 6,
            15 => 16,
            39 => 41,
            _ => return None,
        })
    }

    fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
        let room = (width / element.max(1)).saturating_sub(first);
        match u32::try_from(room) {
            Ok(0) | Err(_) => count,
            Ok(room) => count.min(room),
        }
    }

    fn buffer_view_ok(format: u32, first: u64, count: u32, stride: u32, raw: bool, width: u64) -> bool {
        use crate::resource::family;
        let element = if raw {
            if format != 39 || stride != 0 || !first.is_multiple_of(4) {
                return false;
            }
            4
        } else if stride > 0 {
            if format != 0 || stride > 2048 || !stride.is_multiple_of(4) {
                return false;
            }
            u64::from(stride)
        } else {
            let typeless = family(format) == format && family(format + 1) == format;
            match crate::resource::element(format) {
                Some((bytes, 1)) if format != 0 && !typeless && bytes > 0 => bytes,
                _ => return false,
            }
        };
        count > 0
            && first
                .checked_add(u64::from(count))
                .and_then(|end| end.checked_mul(element))
                .is_some_and(|end| end <= width)
    }

    fn buffer_srv(
        address: u64,
        len: u64,
        words: &[u32; 10],
        heap: DescHeapHandle,
        slot: u32,
        out_shadow: Option<&mut Option<(Arc<crate::shadow::Shadow>, bool)>>,
    ) -> Option<(Kept, u32)> {
        let shadow = crate::shadow::found(address, len)?;
        let offset = shadow.offset(address);
        let (mut format, mut first, mut count, mut stride, mut flags) = srv_buffer_fields(words);
        let title_raw = format == 39 && (flags & 1) != 0;
        let untyped = if title_raw {
            4
        } else if format == 0 {
            stride
        } else {
            0
        };
        let window = raw_window(offset, first, count, untyped);
        if let Some((f, c, _)) = window {
            format = 39;
            first = f;
            count = c;
            stride = 0;
            flags = 1;
        }
        let typed = window.is_none() && stride == 0 && (flags & 1) == 0;
        if typed && let Some(float) = typeless_as_float(format) {
            format = float;
        }
        let raw = (flags & 1) != 0;
        let element = buffer_element_size(format, stride, raw);
        let mut on_grid: Option<(BufferId, u64)> = None;
        if window.is_none() {
            let mut start = offset;
            if element == 0 || offset % element != 0 {
                let (grid, at, bytes) = (element > 0).then(|| shadow.on_element(address, element)).flatten()?;
                start = at;
                on_grid = Some((grid, bytes));
            }
            first += start / element;
        }
        let shift = window.map_or_else(|| (first.saturating_mul(element) % 16) as u32, |w| w.2);
        let width = on_grid.map_or_else(|| shadow.host_shape().0, |g| g.1);
        let unit = if window.is_some() { 4 } else { element };
        count = elements_inside(first, count, unit, width);
        if !buffer_view_ok(format, first, count, stride, raw, width) {
            REFUSED_VIEWS.fetch_add(1, Relaxed);
            return None;
        }
        let buf = on_grid.map_or(shadow.buffer, |g| g.0);
        let desc = BufferSrvDesc {
            format: DxgiFormat(format),
            first_element: first,
            num_elements: count,
            structure_byte_stride: stride,
            flags,
            byte_offset: 0,
        };
        crate::backend::backend()?.write_srv_buffer(heap, slot, buf, &desc);
        if let Some(out) = out_shadow {
            *out = Some((shadow.shared(), false));
        }
        Some((Some(KeptResource::Buffer(KeptBuffer::new(buf))), shift))
    }

    fn buffer_uav(
        address: u64,
        len: u64,
        words: &[u32; 10],
        heap: DescHeapHandle,
        slot: u32,
        out_shadow: Option<&mut Option<(Arc<crate::shadow::Shadow>, bool)>>,
    ) -> Option<(Kept, u32)> {
        let shadow = crate::shadow::found(address, len)?;
        if shadow.host_shape().1 & 0x4 == 0 {
            once!("unordered buffer view: shaders cannot write its host copy, left null");
            return None;
        }
        let (mut format, mut first, mut count, mut stride, _, mut flags) = uav_buffer_fields(words);
        let title_raw = format == 39 && (flags & 1) != 0;
        let element = buffer_element_size(format, stride, (flags & 1) != 0);
        let offset = shadow.offset(address);
        let untyped = if title_raw {
            4
        } else if format == 0 {
            stride
        } else {
            0
        };
        let window = raw_window(offset, first, count, untyped);
        if let Some((f, c, _)) = window {
            format = 39;
            first = f;
            count = c;
            stride = 0;
            flags = 1;
        } else {
            if element == 0 || offset % element != 0 {
                return None;
            }
            first += offset / element;
        }
        let shift = window.map_or_else(|| (first.saturating_mul(element) % 16) as u32, |w| w.2);
        let width = shadow.host_shape().0;
        let unit = if window.is_some() { 4 } else { element };
        count = elements_inside(first, count, unit, width);
        let raw = (flags & 1) != 0;
        if !buffer_view_ok(format, first, count, stride, raw, width) {
            REFUSED_VIEWS.fetch_add(1, Relaxed);
            return None;
        }
        let desc = BufferUavDesc {
            format: DxgiFormat(format),
            first_element: first,
            num_elements: count,
            structure_byte_stride: stride,
            counter_offset_in_bytes: 0,
            flags,
            counter_buffer: None,
        };
        let buf = shadow.buffer;
        crate::backend::backend()?.write_uav_buffer(heap, slot, buf, &desc);
        if let Some(out) = out_shadow {
            *out = Some((shadow.shared(), true));
        }
        Some((Some(KeptResource::Buffer(KeptBuffer::new(buf))), shift))
    }

    fn constant_bytes(size: u32) -> u32 {
        const LARGEST: u32 = 64 << 10;
        size.min(LARGEST).next_multiple_of(256)
    }

    fn fits(image: ImageId, format: &mut DxgiFormat, unordered: bool, casts: &[u32]) -> bool {
        use crate::resource::{DEPTH_FORMATS, family};
        let Some(b) = crate::backend::backend() else {
            return false;
        };
        let d = b.image_desc(image);
        let allowed = if unordered { d.flags & 0x4 != 0 } else { d.flags & 0x8 == 0 };
        let own = d.format.0;
        if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
            return false;
        }
        let typeless = family(own) == own && family(own + 1) == own;
        if unordered
            && let Some(&(_, linear)) = crate::resource::SRGB.iter().find(|&&(s, _)| s == format.0)
        {
            format.0 = linear;
        }
        let view = format.0;
        if view == 0 {
            return !typeless;
        }
        if view != own && casts.contains(&view) {
            return true;
        }
        if view != own && crate::resource::target_format(view) == own {
            *format = d.format;
            return true;
        }
        if family(view) != family(own) {
            return false;
        }
        true
    }

    fn in_texture_srv(image: ImageId, desc: &ImageSrvDesc) -> bool {
        let Some(b) = crate::backend::backend() else {
            return false;
        };
        let d = b.image_desc(image);
        let mips = u32::from(d.mip_levels).max(1);
        let depth = u32::from(d.depth_or_array_size).max(1);
        let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
        match desc.dimension {
            2 | 4 | 8 | 9 => within(desc.most_detailed_mip, desc.mip_levels, mips),
            3 | 5 => {
                within(desc.most_detailed_mip, desc.mip_levels, mips)
                    && within(desc.first_array_slice, desc.array_size, depth)
            }
            _ => true,
        }
    }

    fn in_texture_uav(image: ImageId, desc: &ImageUavDesc) -> bool {
        let Some(b) = crate::backend::backend() else {
            return false;
        };
        let d = b.image_desc(image);
        let mips = u32::from(d.mip_levels).max(1);
        let depth = u32::from(d.depth_or_array_size).max(1);
        let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
        match desc.dimension {
            2 | 4 => desc.mip_slice < mips,
            3 | 5 => desc.mip_slice < mips && within(desc.first_array_slice, desc.array_size, depth),
            8 => desc.mip_slice < mips && within(desc.first_array_slice, desc.array_size, (depth >> desc.mip_slice.min(31)).max(1)),
            _ => true,
        }
    }

    pub(crate) fn mark_twin_uav_written(twin: &crate::resource::Twin, words: Option<&[u32; 10]>) {
        if twin_uav(twin.colour.image, words).is_some() {
            twin.colour_written.store(true, Release);
        } else if twin.plane.is_some() {
            twin.plane_written.store(true, Release);
        }
    }

    fn twin_uav(twin: ImageId, words: Option<&[u32; 10]>) -> Option<ImageUavDesc> {
        let d = crate::backend::backend()?.image_desc(twin);
        let mut desc = image_uav_desc(twin, words);
        if d.format.0 == 60 {
            let plane = std::mem::take(&mut desc.plane_slice);
            if plane != 1 && !matches!(desc.format.0, 22 | 47) {
                return None;
            }
            desc.format = DxgiFormat(62);
            return Some(desc);
        }
        desc.format.0 = match (desc.format.0, d.format.0) {
            (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
            (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
            (other, _) => other,
        };
        Some(desc)
    }

    fn make_event(
        view: &View,
        heap: DescHeapHandle,
        slot: u32,
    ) -> Option<(Kept, Arc<crate::texevents::Hosted>)> {
        make_event_found(heap, slot, crate::texevents::lookup(view))
    }

    fn make_event_found(
        heap: DescHeapHandle,
        slot: u32,
        found: Result<(Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
    ) -> Option<(Kept, Arc<crate::texevents::Hosted>)> {
        let backend = crate::backend::backend()?;
        let (hosted, words) = found.ok()?;
        let image = *hosted.texture(crate::texevents::Maker::Slot)?;
        let mut desc = image_srv_desc(image, Some(&words));
        if !fits(image, &mut desc.format, false, &[]) || !in_texture_srv(image, &desc) {
            return None;
        }
        backend.write_srv_image(heap, slot, image, &desc);
        crate::shows::wrote_image(slot as usize, Some(image), "placed");
        Some((Some(KeptResource::Image(image)), hosted))
    }

    pub(in crate::descriptor) fn make(view: &View, heap: DescHeapHandle, slot: u32) -> Option<(Kept, u32)> {
        make_inner(view, heap, slot, None)
    }

    fn make_inner(
        view: &View,
        heap: DescHeapHandle,
        slot: u32,
        out_shadow: Option<&mut Option<(Arc<crate::shadow::Shadow>, bool)>>,
    ) -> Option<(Kept, u32)> {
        let backend = crate::backend::backend()?;
        match view {
            View::Constant(addr, size) => {
                let bytes = constant_bytes(*size);
                if let Some(shadow) = crate::shadow::find(*addr, u64::from(*size)) {
                    let gpu = shadow.gpu(*addr);
                    if gpu.is_multiple_of(16) {
                        backend.write_cbv(heap, slot, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
                        return Some((Some(KeptResource::Buffer(KeptBuffer::new(shadow.buffer))), 0));
                    }
                }
                let raw = backend
                    .create_buffer(larp_gpu_abi::MemoryKind::Upload, MemoryPool::Upload, u64::from(bytes), false, false)
                    .ok()?;
                let Some(ptr) = backend.buffer_mapped_ptr(raw) else {
                    backend.destroy_buffer(raw);
                    return None;
                };
                let copy_len = usize::min(*size as usize, bytes as usize);
                let ok = unsafe {
                    std::ptr::write_bytes(ptr, 0, bytes as usize);
                    let dst = std::slice::from_raw_parts_mut(ptr, copy_len);
                    crate::host::read_into(*addr as *const u8, dst)
                };
                if !ok {
                    backend.destroy_buffer(raw);
                    return None;
                }
                let gpu = backend.buffer_gpu_address(raw);
                backend.write_cbv(heap, slot, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
                Some((Some(KeptResource::Owned(crate::host::OwnedBuffer::new(raw))), 0))
            }
            View::Sampler(words) => {
                let desc = SamplerDesc {
                    filter: words[0],
                    address_u: words[1],
                    address_v: words[2],
                    address_w: words[3],
                    mip_lod_bias: f32::from_bits(words[4]),
                    max_anisotropy: words[5],
                    comparison_func: words[6],
                    border_color: [
                        f32::from_bits(words[7]),
                        f32::from_bits(words[8]),
                        f32::from_bits(words[9]),
                        f32::from_bits(words[10]),
                    ],
                    min_lod: f32::from_bits(words[11]),
                    max_lod: f32::from_bits(words[12]),
                };
                backend.write_sampler(heap, slot, &desc);
                Some((None, 0))
            }
            View::ConsoleSampler(words) => {
                let desc = crate::sampler::console(words);
                backend.write_sampler(heap, slot, &desc);
                Some((None, 0))
            }
            View::Shader(r, desc_words) => {
                if let Some(va) = crate::descriptor::structure_address(view) {
                    return crate::rt::show(0, va, heap, slot)
                        .map(|b| (Some(KeptResource::Buffer(KeptBuffer::new(b))), 0));
                }
                let resource = *r as crate::object::This;
                if let Some(copy) = crate::resource::host_copy(resource) {
                    let image = copy.image;
                    let mut img_desc = image_srv_desc(image, desc_words.as_ref());
                    if !fits(image, &mut img_desc.format, false, copy.casts()) || !in_texture_srv(image, &img_desc) {
                        return None;
                    }
                    backend.write_srv_image(heap, slot, image, &img_desc);
                    crate::shows::wrote_image(slot as usize, Some(image), "srv");
                    Some((Some(KeptResource::Image(image)), 0))
                } else if let (Some((data, len)), Some(words)) = (crate::resource::buffer_bytes(resource), desc_words) {
                    buffer_srv(data as u64, len, words, heap, slot, out_shadow)
                } else {
                    None
                }
            }
            View::Unordered(r, _, desc_words) => {
                let resource = *r as crate::object::This;
                let Some(texture) = crate::resource::host_resource(resource) else {
                    return match (crate::resource::buffer_bytes(resource), desc_words) {
                        (Some((data, len)), Some(words)) => buffer_uav(data as u64, len, words, heap, slot, out_shadow),
                        _ => None,
                    };
                };
                let mut twin_plane: Option<bool> = None;
                let twin = crate::resource::twin_resource(resource)
                    .and_then(|t| {
                        let d = twin_uav(t, desc_words.as_ref())?;
                        twin_plane = Some(false);
                        Some((t, d))
                    })
                    .or_else(|| {
                        let t = crate::resource::twin_plane_resource(resource)?;
                        let d = twin_uav(t, desc_words.as_ref())?;
                        twin_plane = Some(true);
                        Some((t, d))
                    });
                let (image, mut img_desc) = match twin {
                    Some((t, d)) => (t, d),
                    None => (texture, image_uav_desc(texture, desc_words.as_ref())),
                };
                if !fits(image, &mut img_desc.format, true, &[]) || !in_texture_uav(image, &img_desc) {
                    return None;
                }
                if let Some(is_plane) = twin_plane {
                    crate::resource::mark_twin_written(resource, is_plane);
                }
                backend.write_uav_image(heap, slot, image, &img_desc);
                crate::shows::wrote_image(slot as usize, Some(image), "uav");
                Some((Some(KeptResource::Image(image)), 0))
            }
            View::Placed(unordered, resource, desc) => {
                if crate::texevents::takes(view) {
                    return make_event(view, heap, slot).map(|(kept, _)| (kept, 0));
                }
                if let Some(resolved) = placed_texture_with(view, true) {
                    return make_inner(&resolved, heap, slot, out_shadow);
                }
                const BUFFER: u32 = 1;
                if resource[0] != BUFFER {
                    if *unordered {
                        let address = u64::from(desc[10]) | (u64::from(desc[11]) << 32);
                        let words: Option<[u32; 10]> = desc[..10].try_into().ok();
                        let tex = crate::resource::target_at(address)
                            .or_else(|| crate::resource::texture_at(address, resource))?;
                        return make_inner(&View::Unordered(tex as usize, 0, words), heap, slot, out_shadow);
                    }
                    return None;
                }
                let (address, len) = buffer_extent(view)?;
                let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                if *unordered {
                    buffer_uav(address, len, words, heap, slot, out_shadow)
                } else {
                    buffer_srv(address, len, words, heap, slot, out_shadow)
                }
            }
        }
    }

    fn image_srv_desc(image: ImageId, words: Option<&[u32; 10]>) -> ImageSrvDesc {
        let base = crate::backend::backend().map(|b| b.image_desc(image)).unwrap_or_default();
        if let Some(w) = words {
            let format = DxgiFormat(crate::resource::pc_format(w[0]));
            let dimension = w[1];
            let component_mapping = if w[2] == 0 { ComponentMapping::DEFAULT } else { ComponentMapping(w[2]) };
            // D3D12_SHADER_RESOURCE_VIEW_DESC union starts at w[4] after 4-byte padding at w[3].
            let (most_detailed_mip, mip_levels, first_array_slice, array_size, plane_slice, min_lod) = match dimension {
                2 | 8 => (w[4], w[5], 0, 1, 0, f32::from_bits(w[6])),
                9 => (w[4], w[5], 0, 6, 0, f32::from_bits(w[6])),
                3 | 10 => (w[4], w[5], w[6], w[7], 0, f32::from_bits(w[8])),
                4 => (w[4], w[5], 0, 1, w[6], f32::from_bits(w[7])),
                5 => (w[4], w[5], w[6], w[7], w[8], f32::from_bits(w[9])),
                6 => (0, 1, 0, 1, 0, 0.0),
                7 => (0, 1, w[4], w[5], 0, 0.0),
                _ => (w[4], w[5], w[6], w[7], w[8], f32::from_bits(w[9])),
            };
            ImageSrvDesc {
                format,
                dimension,
                component_mapping,
                most_detailed_mip,
                mip_levels,
                first_array_slice,
                array_size: if array_size == u32::MAX { u32::MAX } else { array_size.max(1) },
                plane_slice,
                resource_min_lod_clamp: min_lod,
            }
        } else {
            let dimension = match base.dimension {
                2 => if base.depth_or_array_size > 1 { 3 } else { 2 },
                4 => 8,
                _ => if base.sample_desc.count > 1 {
                    if base.depth_or_array_size > 1 { 7 } else { 6 }
                } else if base.depth_or_array_size > 1 {
                    5
                } else {
                    4
                },
            };
            ImageSrvDesc {
                format: base.format,
                dimension,
                component_mapping: ComponentMapping::DEFAULT,
                most_detailed_mip: 0,
                mip_levels: u32::from(base.mip_levels).max(1),
                first_array_slice: 0,
                array_size: u32::from(base.depth_or_array_size).max(1),
                plane_slice: 0,
                resource_min_lod_clamp: 0.0,
            }
        }
    }

    fn image_uav_desc(image: ImageId, words: Option<&[u32; 10]>) -> ImageUavDesc {
        let base = crate::backend::backend().map(|b| b.image_desc(image)).unwrap_or_default();
        if let Some(w) = words {
            let format = DxgiFormat(crate::resource::pc_format(w[0]));
            let dimension = w[1];
            // D3D12_UNORDERED_ACCESS_VIEW_DESC union starts at w[2].
            let (mip_slice, first_array_slice, array_size, plane_slice) = match dimension {
                2 => (w[2], 0, 1, 0),
                3 | 8 => (w[2], w[3], w[4], 0),
                4 => (w[2], 0, 1, w[3]),
                5 => (w[2], w[3], w[4], w[5]),
                6 => (0, 0, 1, 0),
                7 => (0, w[2], w[3], 0),
                _ => (w[2], w[3], w[4], w[5]),
            };
            ImageUavDesc {
                format,
                dimension,
                mip_slice,
                first_array_slice,
                array_size: if array_size == u32::MAX { u32::MAX } else { array_size.max(1) },
                plane_slice,
            }
        } else {
            let dimension = match base.dimension {
                2 => if base.depth_or_array_size > 1 { 3 } else { 2 },
                4 => 8,
                _ => if base.depth_or_array_size > 1 { 5 } else { 4 },
            };
            ImageUavDesc {
                format: base.format,
                dimension,
                mip_slice: 0,
                first_array_slice: 0,
                array_size: u32::from(base.depth_or_array_size).max(1),
                plane_slice: 0,
            }
        }
    }

    pub(super) fn write_buffer_srv(heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferSrvDesc) {
        if let Some(b) = crate::backend::backend() {
            b.write_srv_buffer(heap, slot, buffer, desc);
        }
    }

    pub(super) fn write_buffer_uav(heap: DescHeapHandle, slot: u32, buffer: BufferId, desc: &BufferUavDesc) {
        if let Some(b) = crate::backend::backend() {
            b.write_uav_buffer(heap, slot, buffer, desc);
        }
    }

    pub(in crate::descriptor) fn null_for(view: &View, heap: DescHeapHandle, slot: u32) {
        let Some(b) = crate::backend::backend() else { return };
        let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
        match view {
            View::Constant(..) => b.write_null_srv(heap, slot, 1, DxgiFormat::UNKNOWN),
            View::Unordered(r, _, d) if is_buffer(r) || d.is_some_and(|w| w[1] == 1) => {
                let fmt = d.map_or(DxgiFormat::UNKNOWN, |w| {
                    let (f, _, _, stride, _, flags) = uav_buffer_fields(&w);
                    if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) }
                });
                b.write_null_uav(heap, slot, 1, fmt);
            }
            View::Placed(true, resource, d) if resource[0] == 1 => {
                let words: &[u32; 10] = d[..10].try_into().unwrap_or(&[0; 10]);
                let (f, _, _, stride, _, flags) = uav_buffer_fields(words);
                let fmt = if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) };
                b.write_null_uav(heap, slot, 1, fmt);
            }
            View::Unordered(_, _, d) => {
                let (fmt, dim) = d.map_or((DxgiFormat(28), 4), |w| (DxgiFormat(crate::resource::pc_format(w[0])), w[1]));
                b.write_null_uav(heap, slot, dim, fmt);
            }
            View::Placed(true, _, d) => {
                b.write_null_uav(heap, slot, d[1], DxgiFormat(crate::resource::pc_format(d[0])));
            }
            View::Shader(r, d) if is_buffer(r) || d.is_some_and(|w| w[1] == 1) => {
                let fmt = d.map_or(DxgiFormat::UNKNOWN, |w| {
                    let (f, _, _, stride, flags) = srv_buffer_fields(&w);
                    if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) }
                });
                b.write_null_srv(heap, slot, 1, fmt);
            }
            View::Placed(false, resource, d) if resource[0] == 1 => {
                let words: &[u32; 10] = d[..10].try_into().unwrap_or(&[0; 10]);
                let (f, _, _, stride, flags) = srv_buffer_fields(words);
                let fmt = if (flags & 1) != 0 || stride > 0 { DxgiFormat::UNKNOWN } else { DxgiFormat(f) };
                b.write_null_srv(heap, slot, 1, fmt);
            }
            View::Shader(_, d) => {
                let (fmt, dim) = d.map_or((DxgiFormat(28), 4), |w| (DxgiFormat(crate::resource::pc_format(w[0])), w[1]));
                b.write_null_srv(heap, slot, dim, fmt);
            }
            View::Placed(false, _, d) => {
                b.write_null_srv(heap, slot, d[1], DxgiFormat(crate::resource::pc_format(d[0])));
            }
            _ => null_view(heap, slot),
        }
    }

    fn init_null_slot(backend: &dyn larp_gpu_abi::HostBackend, heap: DescHeapHandle, slot: u32) {
        backend.write_null_srv(heap, slot, 4, DxgiFormat(28));
        backend.write_null_srv(heap, slot, 1, DxgiFormat(28));
        backend.write_null_uav(heap, slot, 4, DxgiFormat(28));
        backend.write_null_uav(heap, slot, 1, DxgiFormat(28));
        backend.write_cbv(heap, slot, &CbvDesc { buffer_location: 0, size_in_bytes: 0 });
    }

    pub(in crate::descriptor) fn null_view(heap: DescHeapHandle, slot: u32) {
        if let Some(b) = crate::backend::backend() {
            init_null_slot(b, heap, slot);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn test_heap(count: u32) -> HostHeap {
            let mut heap = HostHeap {
                handle: DescHeapHandle(std::num::NonZeroU64::new(1).unwrap()),
                gpu: 0,
                step: 32,
                count,
                dynamic: 0,
                dynamic_base: count,
                sampler: false,
                heap_view: Default::default(),
                made: (0..count).map(|_| AtomicU64::new(0)).collect(),
                failed_key: (0..count).map(|_| AtomicU64::new(0)).collect(),
                failed_frame: (0..count).map(|_| AtomicU32::new(0)).collect(),
                written: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                kept_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                buf_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                shadow_bits: (0..(count as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
                buf_count: AtomicU32::new(0),
                null_writes: AtomicU32::new(0),
                write_lock: RwLock::new(()),
                slot_locks: Box::new(std::array::from_fn(|_| Mutex::new(()))),
                kept: (0..count).map(|_| Mutex::new(None)).collect(),
                next: Mutex::new((0, Vec::new())),
                free: AtomicU32::new(0),
                too_long: AtomicU32::new(u32::MAX),
                strides: None,
                shifts: None,
                buffers: Mutex::default(),
                changed: Mutex::default(),
                has_changes: std::sync::atomic::AtomicBool::new(false),
                buffer_shadows: Mutex::default(),
                inval_seq: AtomicU64::new(0),
                refresh_frame_ro: AtomicU64::new(0),
                refresh_frame_rw: AtomicU64::new(0),
            };
            let title_null = heap.title_null();
            heap.mark_written(0);
            if title_null < count {
                heap.mark_written(title_null);
            }
            let _ = &mut heap;
            heap
        }

        #[test]
        fn mirror_if_needed_empty_slot_is_lock_free() {
            let heap = test_heap(4);
            let empty_record = [0u32; 8];
            let _held = heap.write_lock.write().unwrap();
            let _bufs = heap.buffers.lock().unwrap();
            assert!(heap.mirror_if_needed(0, empty_record.as_ptr() as u64).is_none());
        }

        #[test]
        fn note_buffer_ignores_cbv_and_draw_re_enqueue() {
            let heap = test_heap(8);
            let cbv = View::Constant(0x20000, 256);
            heap.note_buffer(1, Some(&cbv), true);
            assert!(!heap.has_buffer_changes());
            assert!(heap.buffer_slots().is_empty());

            let buf_srv = View::Shader(0, Some([0, 1, 0, 0, 16, 0, 0, 0, 0, 0]));
            heap.note_buffer(2, Some(&buf_srv), true);
            assert!(heap.has_buffer_changes());
            assert_eq!(heap.buffer_changes(), vec![2]);
            assert!(!heap.has_buffer_changes());

            heap.note_buffer(2, Some(&buf_srv), false);
            assert!(!heap.has_buffer_changes());
            assert!(heap.buffer_changes().is_empty());
        }

        #[test]
        fn make_from_initializes_unwritten_slot_once_on_failure() {
            let heap = test_heap(8);
            let mut record = [0u32; 8];
            let handle = record.as_mut_ptr() as u64;
            assert!(crate::descriptor::write_record(handle, View::Constant(0x20000, 256)));
            assert!(!heap.is_written(1));

            let _ = heap.make_from(1, handle, By::Write, false);
            assert!(heap.is_written(1));
            assert_eq!(heap.null_writes.load(Relaxed), 1);
            assert_eq!(heap.made_key(1), 0);

            let _ = heap.make_from(1, handle, By::Write, false);
            assert_eq!(heap.null_writes.load(Relaxed), 1);
        }

        #[test]
        fn draw_failure_is_cached_lock_free_for_current_frame() {
            let heap = test_heap(8);
            let mut record = [0u32; 8];
            let handle = record.as_mut_ptr() as u64;
            assert!(crate::descriptor::write_record(handle, View::Constant(0x20000, 256)));

            assert!(heap.mirror_if_needed(2, handle).is_none());
            assert_eq!(heap.made_key(2), 0);
            assert!(!heap.keeps(2));
            let writes_after_first = heap.null_writes.load(Relaxed);

            let _held = heap.write_lock.write().unwrap();
            assert!(heap.mirror_if_needed(2, handle).is_none());
            assert_eq!(heap.null_writes.load(Relaxed), writes_after_first);
            drop(_held);

            heap.remake(2, handle, By::Write);
            assert_eq!(heap.failed_frame[2].load(Relaxed), 0);
        }

        #[test]
        fn freed_unmade_buffer_slot_is_removed_from_buffer_slots() {
            let heap = test_heap(8);
            let buf_srv = View::Shader(0, Some([0, 1, 0, 0, 16, 0, 0, 0, 0, 0]));
            heap.note_buffer(3, Some(&buf_srv), true);
            assert_eq!(heap.buffer_slots(), vec![3]);

            let empty_record = [0u32; 8];
            assert!(heap.mirror_if_needed(3, empty_record.as_ptr() as u64).is_none());
            assert!(heap.buffer_slots().is_empty());
        }
    }
} // mod linux
