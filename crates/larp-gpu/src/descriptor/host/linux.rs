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
const COMPACT_SINGLES: u32 = 1 << 15;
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
        let singles = (size / 4).clamp(16_384, COMPACT_SINGLES);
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
        let (singles, staged) = region_sizes(views);
        let end = title_end(views);
        larp_shader::emit::set_view_title_limit(end);
        tracing::info!(
            views,
            title_slots = end,
            singles,
            staged,
            "host view heaps: limit configured from HostBackend"
        );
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
pub(crate) mod drawstat;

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

mod heap_slots;
#[allow(unused_imports)]
pub use heap_slots::*;

mod slot_make;
#[allow(unused_imports)]
pub use slot_make::*;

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

mod buffer_views;
#[allow(unused_imports)]
pub use buffer_views::*;

mod make_view;
#[allow(unused_imports)]
pub use make_view::*;

#[cfg(test)]
mod tests;
