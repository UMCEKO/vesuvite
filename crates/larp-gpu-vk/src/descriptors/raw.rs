use ash::vk;
use larp_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_STORAGE_IMAGE, BIND_STORAGE_TEXEL, BIND_UNIFORM_TEXEL, BackendResult,
    BufferId, ImageId,
};

use super::{DescriptorManager, VkDevice};
use crate::resource::{resolve_texel_buffer_view_range, vk_format_texel_block_size};

#[derive(Clone, Copy, Debug)]
pub(super) enum Set0Src {
    Image {
        view: vk::ImageView,
        image_id: Option<ImageId>,
    },
    Sampler(vk::Sampler),
    Buffer {
        buffer: vk::Buffer,
        offset: u64,
        range: u64,
        avail: u64,
        addr: u64,
    },
    Texel {
        view: vk::BufferView,
        addr: u64,
        range: u64,
        format: vk::Format,
    },
    Accel {
        handle: vk::AccelerationStructureKHR,
        addr: u64,
    },
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Set0Write {
    pub binding: u32,
    pub elem: u32,
    pub src: Set0Src,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Set0Copy {
    pub binding: u32,
    pub src_elem: u32,
    pub dst_elem: u32,
    pub count: u32,
}

pub(super) const WRITE_CHUNK: usize = 8;
const STACK_COPIES: usize = 16;

// Raw vk structs for one chunk of writes; the arrays outlive the borrowed WriteDescriptorSets.
pub(super) struct ClassicChunk {
    images: [vk::DescriptorImageInfo; WRITE_CHUNK],
    buffers: [vk::DescriptorBufferInfo; WRITE_CHUNK],
    views: [vk::BufferView; WRITE_CHUNK],
    accels: [vk::AccelerationStructureKHR; WRITE_CHUNK],
    accel_writes: [vk::WriteDescriptorSetAccelerationStructureKHR<'static>; WRITE_CHUNK],
}

impl ClassicChunk {
    pub(super) fn new() -> Self {
        Self {
            images: [vk::DescriptorImageInfo::default(); WRITE_CHUNK],
            buffers: [vk::DescriptorBufferInfo::default(); WRITE_CHUNK],
            views: [vk::BufferView::null(); WRITE_CHUNK],
            accels: [vk::AccelerationStructureKHR::null(); WRITE_CHUNK],
            accel_writes: [vk::WriteDescriptorSetAccelerationStructureKHR::default(); WRITE_CHUNK],
        }
    }

    pub(super) fn build<'a>(
        &'a mut self,
        set: vk::DescriptorSet,
        writes: &[Set0Write],
    ) -> ([vk::WriteDescriptorSet<'a>; WRITE_CHUNK], usize) {
        debug_assert!(writes.len() <= WRITE_CHUNK);
        for (i, w) in writes.iter().enumerate() {
            match w.src {
                Set0Src::Image { view, .. } => {
                    self.images[i] = vk::DescriptorImageInfo::default()
                        .image_view(view)
                        .image_layout(vk::ImageLayout::GENERAL);
                }
                Set0Src::Sampler(sampler) => {
                    self.images[i] = vk::DescriptorImageInfo::default().sampler(sampler);
                }
                Set0Src::Buffer {
                    buffer,
                    offset,
                    range,
                    ..
                } => {
                    self.buffers[i] = vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range);
                }
                Set0Src::Texel { view, .. } => self.views[i] = view,
                Set0Src::Accel { handle, .. } => self.accels[i] = handle,
            }
        }
        let Self {
            images,
            buffers,
            views,
            accels,
            accel_writes,
        } = self;
        let mut out = [vk::WriteDescriptorSet::default(); WRITE_CHUNK];
        for (i, (w, aw)) in writes.iter().zip(accel_writes.iter_mut()).enumerate() {
            let base = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(w.binding)
                .dst_array_element(w.elem);
            out[i] = match w.src {
                Set0Src::Image { .. } => base
                    .descriptor_type(image_descriptor_type(w.binding))
                    .image_info(std::slice::from_ref(&images[i])),
                Set0Src::Sampler(_) => base
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&images[i])),
                Set0Src::Buffer { .. } => base
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buffers[i])),
                Set0Src::Texel { .. } => base
                    .descriptor_type(texel_descriptor_type(w.binding))
                    .texel_buffer_view(std::slice::from_ref(&views[i])),
                Set0Src::Accel { .. } => {
                    // Raw fields: the 'static array element cannot hold the builder's borrow of `accels`.
                    aw.acceleration_structure_count = 1;
                    aw.p_acceleration_structures = &accels[i];
                    base.descriptor_count(1)
                        .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                        .push_next(aw)
                }
            };
        }
        (out, writes.len())
    }
}

fn image_descriptor_type(binding: u32) -> vk::DescriptorType {
    if binding == BIND_STORAGE_IMAGE {
        vk::DescriptorType::STORAGE_IMAGE
    } else {
        debug_assert_eq!(binding, BIND_SAMPLED_IMAGE);
        vk::DescriptorType::SAMPLED_IMAGE
    }
}

fn texel_descriptor_type(binding: u32) -> vk::DescriptorType {
    if binding == BIND_STORAGE_TEXEL {
        vk::DescriptorType::STORAGE_TEXEL_BUFFER
    } else {
        debug_assert_eq!(binding, BIND_UNIFORM_TEXEL);
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
    }
}

pub(super) fn classic_copy(set: vk::DescriptorSet, c: &Set0Copy) -> vk::CopyDescriptorSet<'static> {
    vk::CopyDescriptorSet::default()
        .src_set(set)
        .src_binding(c.binding)
        .src_array_element(c.src_elem)
        .dst_set(set)
        .dst_binding(c.binding)
        .dst_array_element(c.dst_elem)
        .descriptor_count(c.count)
}

fn submit_classic(
    device: &VkDevice,
    set: vk::DescriptorSet,
    writes: &[Set0Write],
    copies: &[Set0Copy],
) {
    if writes.is_empty() && copies.is_empty() {
        return;
    }
    let mut chunk = ClassicChunk::new();
    let (built, len) = chunk.build(set, writes);
    if copies.len() <= STACK_COPIES {
        let mut raw = [vk::CopyDescriptorSet::default(); STACK_COPIES];
        for (slot, c) in raw.iter_mut().zip(copies) {
            *slot = classic_copy(set, c);
        }
        unsafe {
            device
                .raw
                .update_descriptor_sets(&built[..len], &raw[..copies.len()]);
        }
    } else {
        let raw: Vec<vk::CopyDescriptorSet<'static>> =
            copies.iter().map(|c| classic_copy(set, c)).collect();
        unsafe {
            device.raw.update_descriptor_sets(&built[..len], &raw);
        }
    }
}

// Rebuilds the vk::WriteDescriptorSet / vk::CopyDescriptorSet calls of the pre-IR classic path.
pub(super) fn apply_classic(
    device: &VkDevice,
    set: vk::DescriptorSet,
    writes: &[Set0Write],
    copies: &[Set0Copy],
) {
    let last_start = writes.len().saturating_sub(1) / WRITE_CHUNK * WRITE_CHUNK;
    let (head, last) = writes.split_at(last_start);
    for chunk in head.chunks(WRITE_CHUNK) {
        submit_classic(device, set, chunk, &[]);
    }
    submit_classic(device, set, last, copies);
}

// Descriptor-buffer range for a storage buffer: never WHOLE_SIZE (VUID 08939), basis is vk_size.
pub(super) fn descbuf_buffer_range(
    range: u64,
    vk_size: u64,
    offset: u64,
    max_storage_range: u64,
) -> u64 {
    let avail = vk_size.saturating_sub(offset);
    let explicit = if range == vk::WHOLE_SIZE || range == 0 {
        avail
    } else {
        range.min(avail)
    };
    if max_storage_range == 0 {
        explicit
    } else {
        explicit.min(max_storage_range)
    }
}

pub(super) fn remap_texel_format(format: vk::Format, has_maintenance5: bool) -> vk::Format {
    if format == vk::Format::A8_UNORM_KHR && !has_maintenance5 {
        vk::Format::R8_UNORM
    } else {
        format
    }
}

// Aligned offset, explicit range (WHOLE_SIZE replaced) and remapped format of a descbuf texel descriptor.
pub(super) fn descbuf_texel_parts(
    format: vk::Format,
    offset: u64,
    range: u64,
    vk_size: u64,
    min_align: u64,
    max_texel_elements: u32,
    has_maintenance5: bool,
) -> (u64, u64, vk::Format) {
    let format = remap_texel_format(format, has_maintenance5);
    let block = vk_format_texel_block_size(format).max(1);
    let (aligned_offset, resolved) =
        resolve_texel_buffer_view_range(offset, range, vk_size, min_align, block);
    let explicit = if resolved == vk::WHOLE_SIZE {
        let rest = vk_size.saturating_sub(aligned_offset);
        rest - rest % block
    } else {
        resolved
    };
    let capped = if max_texel_elements == 0 {
        explicit
    } else {
        explicit.min(u64::from(max_texel_elements) * block)
    };
    (aligned_offset, capped, format)
}

impl DescriptorManager {
    // `vk_size` is the buffer's allocation size; classic keeps the caller's range (incl. WHOLE_SIZE).
    pub(super) fn buffer_src(
        &self,
        buffer: vk::Buffer,
        base_va: u64,
        vk_size: u64,
        offset: u64,
        range: u64,
    ) -> Set0Src {
        let avail = vk_size.saturating_sub(offset);
        let range = if self.uses_descriptor_buffer() {
            descbuf_buffer_range(range, vk_size, offset, self.device.max_storage_buffer_range)
        } else {
            range
        };
        Set0Src::Buffer {
            buffer,
            offset,
            range,
            avail,
            addr: base_va.wrapping_add(offset),
        }
    }

    // Classic creates the VkBufferView; descbuf carries only address, explicit range and format.
    pub(super) fn texel_src(
        &self,
        id: BufferId,
        base_va: u64,
        vk_size: u64,
        format: vk::Format,
        offset: u64,
        range: u64,
    ) -> BackendResult<Set0Src> {
        let (aligned_offset, resolved_range, format) = if self.uses_descriptor_buffer() {
            descbuf_texel_parts(
                format,
                offset,
                range,
                vk_size,
                self.device.min_texel_buffer_offset_alignment,
                self.device.max_texel_buffer_elements,
                self.device.has_maintenance5,
            )
        } else {
            let format = remap_texel_format(format, self.device.has_maintenance5);
            let (aligned_offset, resolved) = resolve_texel_buffer_view_range(
                offset,
                range,
                vk_size,
                self.device.min_texel_buffer_offset_alignment,
                vk_format_texel_block_size(format),
            );
            (aligned_offset, resolved, format)
        };
        let view = if self.uses_descriptor_buffer() {
            vk::BufferView::null()
        } else {
            self.resources
                .get_or_create_buffer_view(id, format, offset, range)?
        };
        Ok(Set0Src::Texel {
            view,
            addr: base_va.wrapping_add(aligned_offset),
            range: resolved_range,
            format,
        })
    }

    pub(super) fn accel_src(&self, tlas_gpu_va: u64) -> Set0Src {
        let (handle, addr) = self
            .tlas_lookup(tlas_gpu_va)
            .unwrap_or((vk::AccelerationStructureKHR::null(), 0));
        Set0Src::Accel { handle, addr }
    }

    pub(super) fn null_buffer_src(&self) -> Set0Src {
        self.buffer_src(
            self.null_res.buffer,
            self.null_res.buffer_va,
            super::NULL_BUFFER_SIZE,
            0,
            super::NULL_BUFFER_SIZE,
        )
    }

    pub(super) fn null_texel_src(&self) -> Set0Src {
        let view = if self.uses_descriptor_buffer() {
            vk::BufferView::null()
        } else {
            self.null_res.buffer_view
        };
        Set0Src::Texel {
            view,
            addr: self.null_res.buffer_va,
            range: super::NULL_BUFFER_SIZE,
            format: vk::Format::R32_UINT,
        }
    }
}
