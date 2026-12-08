use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::sync::{PoisonError, RwLock};

use ash::vk;
use larp_gpu_abi::{BackendError, BackendResult, ImageId, MemoryKind};

use super::DescBufferBinding;
use super::geometry::{Set0Geometry, set0_descriptor_type};
use super::helpers::vk_err;
use super::raw::{Set0Copy, Set0Src, Set0Write, WRITE_CHUNK};
use crate::device::VkDevice;
use crate::memory::select_memory_type_from_props;

// Host copy of one set0 region; all access goes through raw pointers under the DescBufSet0 lock invariant.
pub(super) struct Shadow(Box<[UnsafeCell<u8>]>);

impl Shadow {
    pub(super) fn zeroed(len: usize) -> Self {
        let bytes = vec![0u8; len].into_boxed_slice();
        // SAFETY: UnsafeCell<u8> is repr(transparent) over u8.
        Self(unsafe { Box::from_raw(Box::into_raw(bytes) as *mut [UnsafeCell<u8>]) })
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    fn ptr(&self) -> *mut u8 {
        UnsafeCell::raw_get(self.0.as_ptr())
    }

    #[cfg(test)]
    pub(super) fn to_vec(&self) -> Vec<u8> {
        // SAFETY: tests own the shadow exclusively.
        unsafe { std::slice::from_raw_parts(self.ptr(), self.len()) }.to_vec()
    }
}

// SAFETY: the caller holds the lock covering (binding, elem) and `producer` never touches `shadow`.
#[cfg(test)]
pub(super) unsafe fn encode_into(
    shadow: &Shadow,
    geom: &Set0Geometry,
    binding: u32,
    elem: u32,
    producer: impl FnOnce(&mut [u8]),
) -> Option<Range<usize>> {
    let range = geom.slot_range(binding, elem, 1)?;
    assert!(
        range.end <= shadow.len(),
        "set0 slot {range:?} outside shadow"
    );
    producer(unsafe { std::slice::from_raw_parts_mut(shadow.ptr().add(range.start), range.len()) });
    Some(range)
}

// SAFETY: the caller holds the locks covering the source and destination slots of `copy`.
#[cfg(test)]
pub(super) unsafe fn copy_into(
    shadow: &Shadow,
    geom: &Set0Geometry,
    copy: &Set0Copy,
) -> Option<Range<usize>> {
    let src = geom.slot_range(copy.binding, copy.src_elem, copy.count)?;
    let dst = geom.slot_range(copy.binding, copy.dst_elem, copy.count)?;
    assert!(
        src.end.max(dst.end) <= shadow.len(),
        "set0 copy {copy:?} outside shadow"
    );
    // memmove matches classic copy_descriptors_simple, which walks backwards when dst > src.
    unsafe {
        ptr::copy(
            shadow.ptr().add(src.start),
            shadow.ptr().add(dst.start),
            src.len(),
        )
    };
    Some(dst)
}

fn image_info(view: vk::ImageView, null_desc: bool) -> vk::DescriptorImageInfo {
    debug_assert!(
        view != vk::ImageView::null() || null_desc,
        "null image view without nullDescriptor"
    );
    vk::DescriptorImageInfo::default()
        .image_view(view)
        .image_layout(vk::ImageLayout::GENERAL)
}

fn address_info(
    addr: u64,
    range: u64,
    format: vk::Format,
    null_desc: bool,
) -> vk::DescriptorAddressInfoEXT<'static> {
    if addr == 0 {
        debug_assert!(
            null_desc,
            "zero descriptor address without nullDescriptor (08938)"
        );
        return vk::DescriptorAddressInfoEXT::default()
            .range(vk::WHOLE_SIZE)
            .format(format);
    }
    debug_assert!(
        range != vk::WHOLE_SIZE,
        "WHOLE_SIZE with a non-zero address (08939)"
    );
    vk::DescriptorAddressInfoEXT::default()
        .address(addr)
        .range(range)
        .format(format)
}

// SAFETY: `out` is exactly one descriptor of `ty` and every handle in `src` is alive.
unsafe fn get_descriptor(
    ext: &ash::ext::descriptor_buffer::Device,
    ty: vk::DescriptorType,
    src: &Set0Src,
    null_desc: bool,
    ssbo_align: u64,
    out: &mut [u8],
) {
    use vk::DescriptorType as T;
    let image;
    let sampler;
    let address;
    let data = match (ty, *src) {
        (T::SAMPLED_IMAGE, Set0Src::Image { view, .. }) => {
            image = image_info(view, null_desc);
            vk::DescriptorDataEXT {
                p_sampled_image: &image,
            }
        }
        (T::STORAGE_IMAGE, Set0Src::Image { view, .. }) => {
            image = image_info(view, null_desc);
            vk::DescriptorDataEXT {
                p_storage_image: &image,
            }
        }
        (T::SAMPLER, Set0Src::Sampler(s)) => {
            debug_assert!(s != vk::Sampler::null(), "null sampler descriptor");
            sampler = s;
            vk::DescriptorDataEXT {
                p_sampler: &sampler,
            }
        }
        (
            T::STORAGE_BUFFER,
            Set0Src::Buffer {
                addr, range, avail, ..
            },
        ) => {
            debug_assert!(
                addr.is_multiple_of(ssbo_align.max(1)),
                "SSBO descriptor address 0x{addr:x} not aligned to {ssbo_align} (12266)"
            );
            let range = if range == vk::WHOLE_SIZE {
                avail
            } else {
                range
            };
            address = address_info(addr, range, vk::Format::UNDEFINED, null_desc);
            vk::DescriptorDataEXT {
                p_storage_buffer: &address,
            }
        }
        (
            T::UNIFORM_TEXEL_BUFFER,
            Set0Src::Texel {
                addr,
                range,
                format,
                ..
            },
        ) => {
            debug_assert!(
                format != vk::Format::UNDEFINED,
                "texel descriptor without format (09508)"
            );
            address = address_info(addr, range, format, null_desc);
            vk::DescriptorDataEXT {
                p_uniform_texel_buffer: &address,
            }
        }
        (
            T::STORAGE_TEXEL_BUFFER,
            Set0Src::Texel {
                addr,
                range,
                format,
                ..
            },
        ) => {
            debug_assert!(
                format != vk::Format::UNDEFINED,
                "texel descriptor without format (09508)"
            );
            address = address_info(addr, range, format, null_desc);
            vk::DescriptorDataEXT {
                p_storage_texel_buffer: &address,
            }
        }
        (T::ACCELERATION_STRUCTURE_KHR, Set0Src::Accel { addr, .. }) => {
            debug_assert!(
                addr != 0 || null_desc,
                "null TLAS descriptor without nullDescriptor"
            );
            vk::DescriptorDataEXT {
                acceleration_structure: addr,
            }
        }
        (ty, src) => panic!("set0 {ty:?} binding cannot encode {src:?}"),
    };
    let info = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
    unsafe { ext.get_descriptor(&info, out) };
}

pub(super) const DESC_BYTES_MAX: usize = 256;
pub(super) const IMAGE_CACHE_MAX_BYTES: usize = 64;
const IMAGE_CACHE_ENTRIES: usize = 4096;
const IMAGE_CACHE_WORDS: usize = IMAGE_CACHE_MAX_BYTES / 8;
pub(super) const COALESCE_GAP_BYTES: usize = 128;

#[derive(Clone, Copy)]
pub(super) struct DescBytes {
    len: u16,
    bytes: [u8; DESC_BYTES_MAX],
}

impl DescBytes {
    fn zeroed(len: usize) -> Self {
        assert!(
            len <= DESC_BYTES_MAX,
            "descriptor of {len} B exceeds {DESC_BYTES_MAX}"
        );
        Self {
            len: len as u16,
            bytes: [0; DESC_BYTES_MAX],
        }
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    #[cfg(test)]
    pub(super) fn from_slice(src: &[u8]) -> Self {
        let mut out = Self::zeroed(src.len());
        out.bytes[..src.len()].copy_from_slice(src);
        out
    }

    fn encode(desc_size: usize, encode: impl FnOnce(&mut [u8])) -> Self {
        let mut out = Self::zeroed(desc_size);
        encode(&mut out.bytes[..desc_size]);
        out
    }
}

pub(super) struct EncodedWrite {
    pub binding: u32,
    pub elem: u32,
    pub bytes: DescBytes,
}

// Stack buffer of encoded writes, filled before any set0 lock is taken.
pub(super) struct EncodedBatch {
    len: usize,
    items: [MaybeUninit<EncodedWrite>; WRITE_CHUNK],
}

impl EncodedBatch {
    pub(super) fn new() -> Self {
        Self {
            len: 0,
            items: [const { MaybeUninit::uninit() }; WRITE_CHUNK],
        }
    }

    pub(super) fn push(&mut self, w: EncodedWrite) {
        assert!(self.len < WRITE_CHUNK, "EncodedBatch holds {WRITE_CHUNK} writes");
        self.items[self.len].write(w);
        self.len += 1;
    }

    pub(super) fn as_slice(&self) -> &[EncodedWrite] {
        // SAFETY: items[..len] were initialized by push; EncodedWrite is plain data with no Drop.
        unsafe { std::slice::from_raw_parts(self.items.as_ptr().cast(), self.len) }
    }
}

pub(super) fn validate_desc_sizes(geom: &Set0Geometry) -> BackendResult<()> {
    match geom
        .desc_size
        .iter()
        .enumerate()
        .find(|&(_, &size)| size > DESC_BYTES_MAX as u64)
    {
        Some((binding, size)) => Err(BackendError::Unsupported(format!(
            "set0 binding {binding} descriptor is {size} B, above the {DESC_BYTES_MAX} B host encode limit"
        ))),
        None => Ok(()),
    }
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[repr(align(64))]
struct ImageCacheEntry {
    seq: AtomicU64,
    image_raw: AtomicU64,
    view_raw: AtomicU64,
    binding_and_len: AtomicU64,
    words: [AtomicU64; IMAGE_CACHE_WORDS],
}

impl ImageCacheEntry {
    fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            image_raw: AtomicU64::new(0),
            view_raw: AtomicU64::new(0),
            binding_and_len: AtomicU64::new(0),
            words: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

// Lock-free seqlock cache of image-view descriptor bytes keyed by (ImageId raw, view, binding); every payload field is atomic.
pub(super) struct ImageDescCache {
    entries: Box<[ImageCacheEntry]>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl ImageDescCache {
    pub(super) fn new() -> Self {
        Self {
            entries: (0..IMAGE_CACHE_ENTRIES)
                .map(|_| ImageCacheEntry::empty())
                .collect(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    pub(super) fn slot_index(image_raw: u64, view_raw: u64, binding: u32) -> usize {
        let h =
            mix64(image_raw ^ mix64(view_raw ^ mix64(u64::from(binding) ^ 0x9e37_79b9_7f4a_7c15)));
        (h as usize) & (IMAGE_CACHE_ENTRIES - 1)
    }

    pub(super) fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    fn read(
        entry: &ImageCacheEntry,
        image_raw: u64,
        view_raw: u64,
        binding_and_len: u64,
        desc_size: usize,
    ) -> Option<DescBytes> {
        let s1 = entry.seq.load(Ordering::Acquire);
        if s1 == 0 || s1 & 1 != 0 {
            return None;
        }
        if entry.image_raw.load(Ordering::Relaxed) != image_raw
            || entry.view_raw.load(Ordering::Relaxed) != view_raw
            || entry.binding_and_len.load(Ordering::Relaxed) != binding_and_len
        {
            return None;
        }
        let mut words = [0u64; IMAGE_CACHE_WORDS];
        let word_count = desc_size.div_ceil(8);
        for (dst, src) in words.iter_mut().zip(&entry.words).take(word_count) {
            *dst = src.load(Ordering::Relaxed);
        }
        fence(Ordering::Acquire);
        if entry.seq.load(Ordering::Relaxed) != s1 {
            return None;
        }
        let mut out = DescBytes::zeroed(desc_size);
        for (chunk, word) in out.bytes.chunks_mut(8).zip(&words).take(word_count) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Some(out)
    }

    fn write(
        entry: &ImageCacheEntry,
        image_raw: u64,
        view_raw: u64,
        binding_and_len: u64,
        bytes: &DescBytes,
    ) {
        let s = entry.seq.load(Ordering::Relaxed);
        if s & 1 != 0
            || entry
                .seq
                .compare_exchange(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        fence(Ordering::Release);
        entry.image_raw.store(image_raw, Ordering::Relaxed);
        entry.view_raw.store(view_raw, Ordering::Relaxed);
        entry
            .binding_and_len
            .store(binding_and_len, Ordering::Relaxed);
        for (dst, chunk) in entry.words.iter().zip(bytes.as_slice().chunks(8)) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            dst.store(u64::from_le_bytes(word), Ordering::Relaxed);
        }
        let next = match s.wrapping_add(2) {
            0 => 2,
            n => n,
        };
        entry.seq.store(next, Ordering::Release);
    }

    pub(super) fn lookup_or_encode(
        &self,
        image_raw: u64,
        view_raw: u64,
        binding: u32,
        desc_size: usize,
        encode: impl FnOnce(&mut [u8]),
    ) -> DescBytes {
        if desc_size > IMAGE_CACHE_MAX_BYTES {
            return DescBytes::encode(desc_size, encode);
        }
        let entry = &self.entries[Self::slot_index(image_raw, view_raw, binding)];
        let binding_and_len = (u64::from(binding) << 32) | desc_size as u64;
        if let Some(bytes) = Self::read(entry, image_raw, view_raw, binding_and_len, desc_size) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return bytes;
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let bytes = DescBytes::encode(desc_size, encode);
        Self::write(entry, image_raw, view_raw, binding_and_len, &bytes);
        bytes
    }
}

// Merges set0 runs into sorted byte ranges, bridging gaps up to `max_gap` bytes.
pub(super) fn coalesce_byte_ranges(
    geom: &Set0Geometry,
    runs: &[(u32, u32, u32)],
    max_gap: usize,
    out: &mut Vec<Range<usize>>,
) {
    out.clear();
    out.extend(
        runs.iter()
            .filter_map(|&(binding, start, count)| geom.slot_range(binding, start, count))
            .filter(|r| !r.is_empty()),
    );
    out.sort_unstable_by_key(|r| r.start);
    let mut last = 0;
    for i in 1..out.len() {
        let next = out[i].clone();
        if next.start <= out[last].end.saturating_add(max_gap) {
            out[last].end = out[last].end.max(next.end);
        } else {
            last += 1;
            out[last] = next;
        }
    }
    out.truncate(if out.is_empty() { 0 } else { last + 1 });
}

pub(super) struct DescBufSet0 {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    address: vk::DeviceAddress,
    usage: vk::BufferUsageFlags,
    geom: Set0Geometry,
    regions: u32,
    shadow: Shadow,
    tlas_is_accel: bool,
    null_desc: bool,
    sampler_bytes: RwLock<HashMap<u64, DescBytes>>,
    sampler_hits: AtomicU64,
    sampler_misses: AtomicU64,
    image_cache: ImageDescCache,
}

// SAFETY: lock invariant: commit/copy_checked hold the stripes of every touched slot (plus ring read in ring mode); replay_runs holds ring write; fill runs before sharing.
unsafe impl Send for DescBufSet0 {}
unsafe impl Sync for DescBufSet0 {}

fn device_local_type_bits(props: &vk::PhysicalDeviceMemoryProperties) -> u32 {
    (0..props.memory_type_count)
        .filter(|&i| {
            props.memory_types[i as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .fold(0, |bits, i| bits | (1 << i))
}

// HOST_VISIBLE|HOST_COHERENT type, ReBAR first (O2a); `host_only` excludes every DEVICE_LOCAL type.
pub(super) fn descbuf_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    host_only: bool,
) -> BackendResult<u32> {
    let bits = if host_only {
        type_bits & !device_local_type_bits(props)
    } else {
        type_bits
    };
    let (type_index, _) = select_memory_type_from_props(props, None, bits, MemoryKind::CardMapped)?;
    let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    if !props.memory_types[type_index as usize]
        .property_flags
        .contains(coherent)
    {
        return Err(BackendError::Unsupported(format!(
            "set0 descriptor buffer needs a HOST_VISIBLE|HOST_COHERENT memory type (bits 0x{bits:x})"
        )));
    }
    Ok(type_index)
}

fn allocate_device_address_memory(
    raw: &ash::Device,
    size: u64,
    type_index: u32,
) -> Result<vk::DeviceMemory, vk::Result> {
    let mut flags =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(size)
        .memory_type_index(type_index)
        .push_next(&mut flags);
    unsafe { raw.allocate_memory(&alloc, None) }
}

fn bind_mapped_memory(
    device: &VkDevice,
    buffer: vk::Buffer,
) -> BackendResult<(vk::DeviceMemory, *mut u8, u32, vk::MemoryPropertyFlags)> {
    let raw = &device.raw;
    let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
    let inst = &device.instance;
    let props = unsafe {
        inst.instance
            .get_physical_device_memory_properties(inst.physical_device)
    };
    let flags_of = |idx: u32| props.memory_types[idx as usize].property_flags;
    let alloc_err = |e| vk_err("vkAllocateMemory(set0 descriptor buffer)", e);
    let primary = descbuf_memory_type(&props, req.memory_type_bits, false)?;
    let (memory, type_index) = match allocate_device_address_memory(raw, req.size, primary) {
        Ok(memory) => (memory, primary),
        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
            if flags_of(primary).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) =>
        {
            // Without ReBAR the DEVICE_LOCAL|HOST_VISIBLE heap is ~256 MiB, so retry once in host memory.
            let host = descbuf_memory_type(&props, req.memory_type_bits, true)
                .map_err(|_| alloc_err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))?;
            tracing::warn!(
                target: "larp_gpu_vk::descriptors",
                size = req.size,
                device_local_type = primary,
                host_type = host,
                "set0 descriptor buffer does not fit DEVICE_LOCAL|HOST_VISIBLE memory; retrying in host memory"
            );
            let memory = allocate_device_address_memory(raw, req.size, host).map_err(alloc_err)?;
            (memory, host)
        }
        Err(e) => return Err(alloc_err(e)),
    };
    let mapped = unsafe {
        raw.bind_buffer_memory(buffer, memory, 0)
            .and_then(|()| raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))
    };
    match mapped {
        Ok(p) => Ok((memory, p.cast(), type_index, flags_of(type_index))),
        Err(e) => {
            unsafe { raw.free_memory(memory, None) };
            Err(vk_err("bind/map set0 descriptor buffer", e))
        }
    }
}

impl DescBufSet0 {
    pub fn new(device: &VkDevice, geom: Set0Geometry, regions: u32) -> BackendResult<Self> {
        let caps = device.desc_buffer.as_ref().ok_or_else(|| {
            BackendError::Unsupported(
                "set0 descriptor buffer needs VK_EXT_descriptor_buffer".into(),
            )
        })?;
        validate_desc_sizes(&geom)?;
        let too_big = || {
            BackendError::InvalidArgument(format!(
                "set0 descriptor buffer: {regions} regions of {} B",
                geom.stride
            ))
        };
        let size = geom
            .stride
            .checked_mul(u64::from(regions))
            .filter(|&s| s > 0)
            .ok_or_else(too_big)?;
        let map_len = usize::try_from(size).map_err(|_| too_big())?;
        let shadow_len = usize::try_from(geom.stride).map_err(|_| too_big())?;
        let usage = vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
            | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let families = device.buffer_sharing_families();
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        let info = match families.as_ref() {
            Some(f) => info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(f),
            None => info.sharing_mode(vk::SharingMode::EXCLUSIVE),
        };
        let raw = &device.raw;
        let buffer = unsafe { raw.create_buffer(&info, None) }
            .map_err(|e| vk_err("vkCreateBuffer(set0 descriptor buffer)", e))?;
        let (memory, mapped, type_index, memory_flags) = match bind_mapped_memory(device, buffer) {
            Ok(v) => v,
            Err(e) => {
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        // SAFETY: the mapping covers the whole allocation, which holds at least `size` bytes.
        unsafe { ptr::write_bytes(mapped, 0, map_len) };
        let address = unsafe {
            raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        debug_assert!(
            address.is_multiple_of(caps.offset_alignment.max(1)),
            "descriptor buffer address 0x{address:x} not aligned to {} (08057)",
            caps.offset_alignment
        );
        tracing::info!(
            target: "larp_gpu_vk::descriptors",
            regions,
            stride = geom.stride,
            layout_size = geom.layout_size,
            memory_type = type_index,
            memory_flags = ?memory_flags,
            "set0 descriptor buffer: {size} B mapped + {shadow_len} B host shadow"
        );
        Ok(Self {
            buffer,
            memory,
            mapped,
            address,
            usage,
            geom,
            regions,
            shadow: Shadow::zeroed(shadow_len),
            tlas_is_accel: device.has_ray_query,
            null_desc: device.has_robustness2,
            sampler_bytes: RwLock::new(HashMap::new()),
            sampler_hits: AtomicU64::new(0),
            sampler_misses: AtomicU64::new(0),
            image_cache: ImageDescCache::new(),
        })
    }

    // SAFETY: `mapped` must stay valid for `geom.stride * regions` bytes for the life of the returned value.
    #[cfg(test)]
    pub(super) unsafe fn for_test(geom: Set0Geometry, regions: u32, mapped: *mut u8) -> Self {
        Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped,
            address: 0,
            usage: vk::BufferUsageFlags::empty(),
            shadow: Shadow::zeroed(geom.stride as usize),
            geom,
            regions,
            tlas_is_accel: true,
            null_desc: true,
            sampler_bytes: RwLock::new(HashMap::new()),
            sampler_hits: AtomicU64::new(0),
            sampler_misses: AtomicU64::new(0),
            image_cache: ImageDescCache::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn shadow_bytes(&self) -> Vec<u8> {
        self.shadow.to_vec()
    }

    // SAFETY: the GPU no longer reads the buffer.
    pub unsafe fn destroy(&mut self, device: &VkDevice) {
        if self.address != 0 {
            device.va_tombs.record(crate::diag::Tombstone {
                kind: crate::diag::VaKind::DescriptorBuffer,
                handle: ash::vk::Handle::as_raw(self.buffer),
                va_start: self.address,
                va_end: self
                    .address
                    .saturating_add(self.geom.stride.saturating_mul(u64::from(self.regions))),
                label: "desc_buf_set0",
                destroyed_at_submit_seq: device.diag.last_submit_seq(),
            });
        }
        let raw = &device.raw;
        unsafe {
            if !self.mapped.is_null() {
                raw.unmap_memory(self.memory);
            }
            raw.destroy_buffer(self.buffer, None);
            raw.free_memory(self.memory, None);
        }
        self.mapped = ptr::null_mut();
        self.buffer = vk::Buffer::null();
        self.memory = vk::DeviceMemory::null();
    }

    pub fn binding(&self) -> DescBufferBinding {
        DescBufferBinding {
            address: self.address,
            usage: self.usage,
        }
    }

    pub fn geom(&self) -> &Set0Geometry {
        &self.geom
    }

    pub(super) fn va_span(&self) -> Option<(u64, u64, u64)> {
        (self.address != 0).then(|| {
            (
                ash::vk::Handle::as_raw(self.buffer),
                self.address,
                self.geom.stride.saturating_mul(u64::from(self.regions)),
            )
        })
    }

    pub fn regions(&self) -> u32 {
        self.regions
    }

    fn write_region(&self, region: u32, range: Range<usize>) {
        assert!(
            region < self.regions,
            "set0 region {region} >= {}",
            self.regions
        );
        assert!(
            range.end <= self.shadow.len(),
            "set0 range {range:?} outside region"
        );
        let base = self.geom.region_offset(region) as usize;
        // SAFETY: bounds checked above; the lock invariant makes these bytes ours.
        unsafe {
            ptr::copy_nonoverlapping(
                self.shadow.ptr().add(range.start),
                self.mapped.add(base + range.start),
                range.len(),
            );
        }
    }

    pub(super) fn cache_stats(&self) -> (u64, u64, u64, u64) {
        let (image_hits, image_misses) = self.image_cache.stats();
        (
            self.sampler_hits.load(Ordering::Relaxed),
            self.sampler_misses.load(Ordering::Relaxed),
            image_hits,
            image_misses,
        )
    }

    // Published vk::Sampler handles live until DescriptorManager::drop, so the raw handle is ABA-safe.
    pub(super) fn lookup_or_encode_sampler(
        &self,
        sampler_raw: u64,
        desc_size: usize,
        encode: impl FnOnce(&mut [u8]),
    ) -> DescBytes {
        let cached = self
            .sampler_bytes
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&sampler_raw)
            .copied();
        if let Some(bytes) = cached {
            self.sampler_hits.fetch_add(1, Ordering::Relaxed);
            return bytes;
        }
        self.sampler_misses.fetch_add(1, Ordering::Relaxed);
        let bytes = DescBytes::encode(desc_size, encode);
        *self
            .sampler_bytes
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(sampler_raw)
            .or_insert(bytes)
    }

    // Encodes one write without touching the shadow; call it before taking any set0 lock.
    pub(super) fn prepare(&self, device: &VkDevice, w: &Set0Write) -> EncodedWrite {
        let caps = device
            .desc_buffer
            .as_ref()
            .expect("DescBufSet0 exists only with VK_EXT_descriptor_buffer");
        let ty = set0_descriptor_type(w.binding, self.tlas_is_accel)
            .unwrap_or_else(|| panic!("set0 write to unknown binding {}", w.binding));
        let desc_size = self.geom.desc_size[w.binding as usize] as usize;
        let ssbo_align = device.min_storage_buffer_offset_alignment;
        let null_desc = self.null_desc;
        let producer = |out: &mut [u8]| unsafe {
            get_descriptor(&caps.ext, ty, &w.src, null_desc, ssbo_align, out)
        };
        let bytes = match w.src {
            Set0Src::Sampler(sampler) => {
                self.lookup_or_encode_sampler(ash::vk::Handle::as_raw(sampler), desc_size, producer)
            }
            Set0Src::Image { view, image_id } => self.image_cache.lookup_or_encode(
                image_id.map_or(0, ImageId::raw),
                ash::vk::Handle::as_raw(view),
                w.binding,
                desc_size,
                producer,
            ),
            _ => DescBytes::encode(desc_size, producer),
        };
        EncodedWrite {
            binding: w.binding,
            elem: w.elem,
            bytes,
        }
    }

    // Returns whether the shadow changed and the region was written; never reads `mapped`.
    pub(super) fn commit(&self, w: &EncodedWrite, region: u32) -> bool {
        let Some(range) = self.geom.slot_range(w.binding, w.elem, 1) else {
            return false;
        };
        let bytes = w.bytes.as_slice();
        assert!(
            range.end <= self.shadow.len(),
            "set0 slot {range:?} outside shadow"
        );
        assert_eq!(range.len(), bytes.len(), "set0 descriptor size mismatch");
        // SAFETY: the caller holds the lock covering this slot, so nobody else touches these shadow bytes.
        let slot = unsafe {
            std::slice::from_raw_parts_mut(self.shadow.ptr().add(range.start), range.len())
        };
        if slot == bytes {
            return false;
        }
        slot.copy_from_slice(bytes);
        self.write_region(region, range);
        true
    }

    // Returns whether any byte moved; identical or self copies skip the ReBAR write.
    pub(super) fn copy_checked(&self, c: &Set0Copy, region: u32) -> bool {
        if c.count == 0 || c.src_elem == c.dst_elem {
            return false;
        }
        let (Some(src), Some(dst)) = (
            self.geom.slot_range(c.binding, c.src_elem, c.count),
            self.geom.slot_range(c.binding, c.dst_elem, c.count),
        ) else {
            return false;
        };
        assert!(
            src.end.max(dst.end) <= self.shadow.len(),
            "set0 copy {c:?} outside shadow"
        );
        // SAFETY: the caller holds the locks covering both slot ranges; shared slices may overlap.
        let same = unsafe {
            std::slice::from_raw_parts(self.shadow.ptr().add(src.start), src.len())
                == std::slice::from_raw_parts(self.shadow.ptr().add(dst.start), dst.len())
        };
        if same {
            return false;
        }
        // SAFETY: bounds asserted above; memmove handles overlap like classic copies.
        unsafe {
            ptr::copy(
                self.shadow.ptr().add(src.start),
                self.shadow.ptr().add(dst.start),
                src.len(),
            )
        };
        self.write_region(region, dst);
        true
    }

    // Replays runs as gap-coalesced bursts; returns (bytes written, burst count).
    pub(super) fn replay_runs(
        &self,
        target: u32,
        runs: &[(u32, u32, u32)],
        scratch: &mut Vec<Range<usize>>,
    ) -> (u64, u64) {
        coalesce_byte_ranges(&self.geom, runs, COALESCE_GAP_BYTES, scratch);
        let mut total = 0u64;
        for range in scratch.iter() {
            self.write_region(target, range.clone());
            total += range.len() as u64;
        }
        (total, scratch.len() as u64)
    }

    pub fn fill_regions_from_shadow(&self) {
        let len = self.geom.layout_size as usize;
        for region in 0..self.regions {
            self.write_region(region, 0..len);
        }
    }
}
