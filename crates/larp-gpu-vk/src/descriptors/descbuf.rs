use std::cell::UnsafeCell;
use std::ops::Range;
use std::ptr;

use ash::vk;
use larp_gpu_abi::{BackendError, BackendResult, MemoryKind};

use super::DescBufferBinding;
use super::geometry::{Set0Geometry, set0_descriptor_type};
use super::helpers::vk_err;
use super::raw::{Set0Copy, Set0Src, Set0Write};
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
        (T::SAMPLED_IMAGE, Set0Src::Image { view }) => {
            image = image_info(view, null_desc);
            vk::DescriptorDataEXT {
                p_sampled_image: &image,
            }
        }
        (T::STORAGE_IMAGE, Set0Src::Image { view }) => {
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
}

// SAFETY: lock invariant: encode/copy/replay_run/fill_regions_from_shadow callers hold the set0 stripe locks covering every touched slot (direct mode) or the frame-sets mutex (ring mode).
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
        })
    }

    // SAFETY: the GPU no longer reads the buffer.
    pub unsafe fn destroy(&mut self, device: &VkDevice) {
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

    pub fn encode(&self, device: &VkDevice, write: &Set0Write, region: u32) {
        let caps = device
            .desc_buffer
            .as_ref()
            .expect("DescBufSet0 exists only with VK_EXT_descriptor_buffer");
        let ty = set0_descriptor_type(write.binding, self.tlas_is_accel)
            .unwrap_or_else(|| panic!("set0 write to unknown binding {}", write.binding));
        let ssbo_align = device.min_storage_buffer_offset_alignment;
        let null_desc = self.null_desc;
        let producer = |out: &mut [u8]| unsafe {
            get_descriptor(&caps.ext, ty, &write.src, null_desc, ssbo_align, out)
        };
        let range = unsafe {
            encode_into(
                &self.shadow,
                &self.geom,
                write.binding,
                write.elem,
                producer,
            )
        }
        .unwrap_or_else(|| panic!("set0 write {}[{}] out of range", write.binding, write.elem));
        self.write_region(region, range);
    }

    pub fn copy(&self, copy: &Set0Copy, region: u32) {
        let dst = unsafe { copy_into(&self.shadow, &self.geom, copy) }
            .unwrap_or_else(|| panic!("set0 copy {copy:?} out of range"));
        self.write_region(region, dst);
    }

    pub fn replay_run(&self, target: u32, binding: u32, start: u32, len: u32) {
        let range = self
            .geom
            .slot_range(binding, start, len)
            .unwrap_or_else(|| panic!("set0 replay {binding}[{start}..+{len}] out of range"));
        self.write_region(target, range);
    }

    pub fn fill_regions_from_shadow(&self) {
        let len = self.geom.layout_size as usize;
        for region in 0..self.regions {
            self.write_region(region, 0..len);
        }
    }
}
