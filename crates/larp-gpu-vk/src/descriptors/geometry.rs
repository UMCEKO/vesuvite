use std::ops::Range;

use ash::vk;
use larp_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL,
};

use crate::device::{DescBufferCaps, DescSizes};
use crate::memory::align_up;

pub(super) const SET0_BINDINGS: usize = 7;

// Mirrors the classic set0 layout types in setup.rs; TLAS falls back to SSBO without ray query.
pub(super) fn set0_descriptor_type(
    binding: u32,
    tlas_is_accel: bool,
) -> Option<vk::DescriptorType> {
    Some(match binding {
        BIND_SAMPLED_IMAGE => vk::DescriptorType::SAMPLED_IMAGE,
        BIND_STORAGE_IMAGE => vk::DescriptorType::STORAGE_IMAGE,
        BIND_STORAGE_BUFFER => vk::DescriptorType::STORAGE_BUFFER,
        BIND_UNIFORM_TEXEL => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        BIND_SAMPLER_HEAP => vk::DescriptorType::SAMPLER,
        BIND_TLAS if tlas_is_accel => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
        BIND_TLAS => vk::DescriptorType::STORAGE_BUFFER,
        BIND_STORAGE_TEXEL => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        _ => return None,
    })
}

pub(super) fn set0_desc_sizes(sizes: &DescSizes, tlas_is_accel: bool) -> [u64; SET0_BINDINGS] {
    let mut out = [0u64; SET0_BINDINGS];
    for (binding, slot) in out.iter_mut().enumerate() {
        let size = match set0_descriptor_type(binding as u32, tlas_is_accel) {
            Some(vk::DescriptorType::SAMPLED_IMAGE) => sizes.sampled_image,
            Some(vk::DescriptorType::STORAGE_IMAGE) => sizes.storage_image,
            Some(vk::DescriptorType::STORAGE_BUFFER) => sizes.storage_buffer,
            Some(vk::DescriptorType::UNIFORM_TEXEL_BUFFER) => sizes.uniform_texel,
            Some(vk::DescriptorType::STORAGE_TEXEL_BUFFER) => sizes.storage_texel,
            Some(vk::DescriptorType::SAMPLER) => sizes.sampler,
            Some(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => sizes.accel,
            _ => unreachable!("set0 binding {binding} has no descriptor type"),
        };
        *slot = size as u64;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Set0Geometry {
    pub binding_offset: [u64; SET0_BINDINGS],
    pub desc_size: [u64; SET0_BINDINGS],
    pub count: [u32; SET0_BINDINGS],
    pub layout_size: u64,
    pub stride: u64,
}

impl Set0Geometry {
    pub fn new(
        binding_offset: [u64; SET0_BINDINGS],
        desc_size: [u64; SET0_BINDINGS],
        count: [u32; SET0_BINDINGS],
        layout_size: u64,
        offset_alignment: u64,
    ) -> Self {
        for b in 0..SET0_BINDINGS {
            let end = desc_size[b]
                .checked_mul(u64::from(count[b]))
                .and_then(|bytes| bytes.checked_add(binding_offset[b]));
            assert!(
                end.is_some_and(|end| end <= layout_size),
                "set0 binding {b}: offset {} + {} x {} B exceeds layout size {layout_size}",
                binding_offset[b],
                count[b],
                desc_size[b]
            );
        }
        Self {
            binding_offset,
            desc_size,
            count,
            layout_size,
            stride: align_up(layout_size, offset_alignment),
        }
    }

    pub fn slot_range(&self, binding: u32, elem: u32, n: u32) -> Option<Range<usize>> {
        let b = binding as usize;
        if b >= SET0_BINDINGS || elem.checked_add(n)? > self.count[b] {
            return None;
        }
        let size = self.desc_size[b];
        let start = self.binding_offset[b] + u64::from(elem) * size;
        let end = start + u64::from(n) * size;
        Some(usize::try_from(start).ok()?..usize::try_from(end).ok()?)
    }

    pub fn region_offset(&self, i: u32) -> u64 {
        u64::from(i) * self.stride
    }

    fn binding_end(&self, b: usize) -> u64 {
        self.binding_offset[b] + u64::from(self.count[b]) * self.desc_size[b]
    }

    fn sampler_end(&self) -> u64 {
        self.binding_end(BIND_SAMPLER_HEAP as usize)
    }

    fn resource_end(&self) -> u64 {
        (0..SET0_BINDINGS)
            .filter(|&b| b != BIND_SAMPLER_HEAP as usize)
            .map(|b| self.binding_end(b))
            .max()
            .unwrap_or(0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RegionLimits {
    pub offset_alignment: u64,
    pub max_resource_range: u64,
    pub max_sampler_range: u64,
    pub resource_space: u64,
    pub sampler_space: u64,
    pub combined_space: u64,
}

impl RegionLimits {
    pub fn of(caps: &DescBufferCaps) -> Self {
        Self {
            offset_alignment: caps.offset_alignment,
            max_resource_range: caps.max_resource_range,
            max_sampler_range: caps.max_sampler_range,
            resource_space: caps.resource_space,
            sampler_space: caps.sampler_space,
            combined_space: caps.combined_space,
        }
    }
}

// Regions that fit when the last region's descriptor bytes, measured from the buffer start, end at `end`.
fn regions_within(range: u64, end: u64, stride: u64) -> u64 {
    if end > range {
        return 0;
    }
    (range - end)
        .checked_div(stride)
        .map_or(u64::MAX, |r| r.saturating_add(1))
}

pub(super) fn plan_region_count(
    geom: &Set0Geometry,
    requested: u32,
    lim: &RegionLimits,
) -> Result<u32, String> {
    debug_assert!(
        geom.stride.is_multiple_of(lim.offset_alignment.max(1)),
        "set0 stride {} not aligned to {}",
        geom.stride,
        lim.offset_alignment
    );
    let space = lim
        .resource_space
        .min(lim.sampler_space)
        .min(lim.combined_space);
    let by_space = space.checked_div(geom.stride).unwrap_or(u64::MAX);
    let by_sampler = regions_within(lim.max_sampler_range, geom.sampler_end(), geom.stride);
    let by_resource = regions_within(lim.max_resource_range, geom.resource_end(), geom.stride);
    let r = u64::from(requested)
        .min(by_space)
        .min(by_sampler)
        .min(by_resource);
    if r == 0 {
        return Err(format!(
            "set0 descriptor buffer region does not fit: stride {} B vs address space {space} B, \
             sampler bytes end at {} B vs max range {} B, resource bytes end at {} B vs max range {} B",
            geom.stride,
            geom.sampler_end(),
            lim.max_sampler_range,
            geom.resource_end(),
            lim.max_resource_range
        ));
    }
    Ok(r as u32)
}
