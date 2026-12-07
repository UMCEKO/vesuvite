use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::stripes::Stripes;
use super::{copy_memo, find_in_list};
#[cfg(test)]
use super::{CopyMemo, MEMO_LIST, memo_scope_with, parse_copy_memo};
use crate::descriptor::{VIEW_TAG, View, view_at};
use crate::host::host;

#[repr(align(64))]
struct MadeStripe(Mutex<()>);

/// Compact tag for the null descriptor kind currently resident in a title slot
/// (`0` = non-null or texture-specific null, `1` = null CBV, `2` = null buffer
/// SRV, `3` = null typed buffer UAV of unsigned channels, `4` = default null
/// 2D SRV, `5` = null raw buffer UAV, `6` = null typed buffer UAV of float
/// channels).
const NULL_KIND_OTHER: u8 = 0;
const NULL_KIND_CBV: u8 = 1;
const NULL_KIND_BUF_SRV: u8 = 2;
const NULL_KIND_BUF_UAV: u8 = 3;
const NULL_KIND_DEFAULT_SRV: u8 = 4;
const NULL_KIND_BUF_UAV_RAW: u8 = 5;
const NULL_KIND_BUF_UAV_FLOAT: u8 = 6;

fn null_kind_for(view: &View) -> u8 {
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => NULL_KIND_BUF_SRV,
        View::Placed(true, resource, _) if resource[0] == 1 => null_kind_buf_uav(view),
        View::Unordered(r, _, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => null_kind_buf_uav(view),
        _ => NULL_KIND_OTHER,
    }
}

/// The null kind of a null unordered buffer view: a raw one, a typed one of
/// float channels and a typed one of unsigned channels are different nulls
/// (`null_uav_buffer_desc`).
fn null_kind_buf_uav(view: &View) -> u8 {
    if null_uav_buffer_raw(view) {
        NULL_KIND_BUF_UAV_RAW
    } else if null_uav_format(unordered_format(view)) == DXGI_FORMAT_R32_FLOAT {
        NULL_KIND_BUF_UAV_FLOAT
    } else {
        NULL_KIND_BUF_UAV
    }
}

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
    /// ([`HostHeap::make_from`]). Protected per slot by the heap's fixed stripe mapping
    /// so all 8 recording threads do not serialize on one global mutex.
    stripes: Stripes,
    made_locks: Box<[MadeStripe]>,
    made: Box<[std::sync::atomic::AtomicU64]>,
    /// Per-slot null descriptor kind (protected by the same stripe)
    /// so repeated `By::Write` buffer views skip redundant `null_for` driver calls.
    null_kind: Box<[std::sync::atomic::AtomicU8]>,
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
    /// Shadow copy of `strides` in normal RAM so no-op writes skip touching
    /// write-combined GPU memory (avoiding PCIe WC buffer flushes on subsequent locks).
    strides_held: Box<[std::sync::atomic::AtomicU32]>,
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
    /// Lock-free 1-bit-per-slot shadow of `buffers` membership so non-buffer
    /// views skip locking `buffers` and `changed`.
    is_buffer: Box<[std::sync::atomic::AtomicU64]>,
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
    let (stride, raw, format) = view_elements(view)?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

/// What else the table of strides says of a typed buffer view of an integer
/// format (`larp_shader::emit::VIEW_INTEGER`, `VIEW_SIGNED`), OR'ed into
/// the stride; 0 for any other view. (VIctory 4243a96a, by cool_fox
/// 9a6c829d6.)
fn view_kind(view: &View) -> u32 {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match view_elements(view) {
        // R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R10G10B10A2,
        // R8G8B8A8, R16G16, R32, R8G8, R16, R8: UINT, then SINT.
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

/// A buffer view's structure stride, whether it is raw, and its format;
/// `None` if `view` is not a buffer view.
fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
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
    Some(unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format.0 as u32)
        }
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
        let missing_wide_variants = crate::shader_replace::missing_wide_variants();
        let views = if missing_wide_variants == 0 && fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            missing_wide_variants,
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
        let mode = std::env::var("LARP_DESCRIPTOR_STRIPES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let stripes = Stripes::new(count as usize, mode);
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
            made_locks: (0..stripes.len()).map(|_| MadeStripe(Mutex::new(()))).collect(),
            stripes,
            made: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            null_kind: (0..count as usize)
                .map(|_| std::sync::atomic::AtomicU8::new(if sampler { NULL_KIND_OTHER } else { NULL_KIND_DEFAULT_SRV }))
                .collect(),
            kept: (0..slots_end).map(|_| Mutex::new(None)).collect(),
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            next: Mutex::new((0, (0..dynamic).map(|at| at < fixed).collect())),
            free: std::sync::atomic::AtomicU32::new(dynamic.saturating_sub(fixed)),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides_held: if strides.is_some() && crate::perf_flags::opt_view_mirror() {
                let len = (count as usize).min(larp_shader::emit::SLOT_STRIDES_COUNT as usize);
                (0..len).map(|_| std::sync::atomic::AtomicU32::new(0)).collect()
            } else {
                Box::new([])
            },
            strides,
            shifts,
            buffers: Mutex::default(),
            is_buffer: (0..(count as usize).div_ceil(64))
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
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
pub(crate) mod drawstat;

mod heap_slots;
#[allow(unused_imports)]
pub use heap_slots::*;

mod slot_pick;
#[allow(unused_imports)]
pub use slot_pick::*;

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

mod buffer_view;
#[allow(unused_imports)]
pub use buffer_view::*;

mod buffer_check;
#[allow(unused_imports)]
pub use buffer_check::*;

mod make_view;
#[allow(unused_imports)]
pub use make_view::*;

mod texture_null;
#[allow(unused_imports)]
pub use texture_null::*;

#[cfg(test)]
mod tests;
