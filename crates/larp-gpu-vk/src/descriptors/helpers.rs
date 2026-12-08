use super::*;

pub(super) fn create_null_resources(resources: &ResourceStore) -> BackendResult<NullResources> {
    let buffer_id = resources.create_buffer(
        MemoryKind::Upload,
        MemoryPool::Upload,
        NULL_BUFFER_SIZE,
        true,
        false,
    )?;
    if let Some(ptr) = resources.buffer_mapped_ptr(buffer_id) {
        unsafe {
            std::ptr::write_bytes(ptr, 0, NULL_BUFFER_SIZE as usize);
        }
    }
    let buffer_entry = resources
        .get_buffer(buffer_id)
        .ok_or(BackendError::InvalidHandle("buffer"))?;
    let buffer = buffer_entry.buffer;
    let buffer_va = buffer_entry.gpu_va;
    let buffer_view = match resources.get_or_create_buffer_view(
        buffer_id,
        vk::Format::R32_UINT,
        0,
        NULL_BUFFER_SIZE,
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let img_desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 1,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: 0x4,
    };
    let image_id = match resources.create_image(MemoryPool::Textures, &img_desc, 0, &[], None) {
        Ok(id) => id,
        Err(e) => {
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    let image_view = match resources.get_or_create_image_view(
        image_id,
        vk::ImageViewType::TYPE_2D,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageAspectFlags::COLOR,
        0,
        1,
        0,
        1,
        vk::ComponentMapping::default(),
    ) {
        Ok(v) => v,
        Err(e) => {
            resources.destroy_image(image_id);
            resources.destroy_buffer(buffer_id);
            return Err(e);
        }
    };
    Ok(NullResources {
        buffer_id,
        buffer,
        buffer_va,
        buffer_view,
        image_id,
        image_view,
    })
}

pub(super) fn vk_err(op: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: err.as_raw() as i64,
        message: format!("{op}: {err:?}"),
    }
}

pub(super) fn decode_d3d12_filter(
    filter: u32,
) -> (
    vk::Filter,
    vk::Filter,
    vk::SamplerMipmapMode,
    bool,
    bool,
    vk::SamplerReductionMode,
) {
    let reduction_bits = (filter >> 7) & 3;
    let (compare_enable, reduction) = match reduction_bits {
        1 => (true, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
        2 => (false, vk::SamplerReductionMode::MIN),
        3 => (false, vk::SamplerReductionMode::MAX),
        _ => (false, vk::SamplerReductionMode::WEIGHTED_AVERAGE),
    };
    let aniso = (filter & 0x40) != 0;
    let min_linear = aniso || (filter & 0x10) != 0;
    let mag_linear = aniso || (filter & 0x04) != 0;
    let mip_linear = aniso || (filter & 0x01) != 0;
    (
        if mag_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if min_linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        },
        if mip_linear {
            vk::SamplerMipmapMode::LINEAR
        } else {
            vk::SamplerMipmapMode::NEAREST
        },
        aniso,
        compare_enable,
        reduction,
    )
}

pub(super) fn d3d12_address_mode(mode: u32) -> vk::SamplerAddressMode {
    match mode {
        1 => vk::SamplerAddressMode::REPEAT,
        2 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        3 => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        4 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        5 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

pub(super) fn d3d12_compare_op(func: u32) -> vk::CompareOp {
    match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::NEVER,
    }
}

pub(super) fn classify_border_color(rgba: [f32; 4]) -> (vk::BorderColor, bool) {
    if rgba == [0.0, 0.0, 0.0, 0.0] {
        (vk::BorderColor::FLOAT_TRANSPARENT_BLACK, false)
    } else if rgba == [0.0, 0.0, 0.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_BLACK, false)
    } else if rgba == [1.0, 1.0, 1.0, 1.0] {
        (vk::BorderColor::FLOAT_OPAQUE_WHITE, false)
    } else {
        (vk::BorderColor::FLOAT_CUSTOM_EXT, true)
    }
}

pub(super) fn fallback_standard_border_color(rgba: [f32; 4]) -> vk::BorderColor {
    if rgba[3] < 0.5 {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    } else if rgba[0] + rgba[1] + rgba[2] > 1.5 {
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    } else {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    }
}

pub(super) fn static_to_sampler_desc(s: &StaticSamplerDesc) -> SamplerDesc {
    let border_color = match s.border_color {
        1 => [0.0, 0.0, 0.0, 1.0],
        2 => [1.0, 1.0, 1.0, 1.0],
        _ => [0.0, 0.0, 0.0, 0.0],
    };
    SamplerDesc {
        filter: s.filter,
        address_u: s.address_u,
        address_v: s.address_v,
        address_w: s.address_w,
        mip_lod_bias: s.mip_lod_bias,
        max_anisotropy: s.max_anisotropy,
        comparison_func: s.comparison_func,
        border_color,
        min_lod: s.min_lod,
        max_lod: s.max_lod,
    }
}

pub(super) fn srv_dimension_to_vk(dim: u32) -> vk::ImageViewType {
    match dim {
        2 => vk::ImageViewType::TYPE_1D,
        3 => vk::ImageViewType::TYPE_1D_ARRAY,
        4 | 6 => vk::ImageViewType::TYPE_2D,
        5 | 7 => vk::ImageViewType::TYPE_2D_ARRAY,
        8 => vk::ImageViewType::TYPE_3D,
        9 => vk::ImageViewType::CUBE,
        10 => vk::ImageViewType::CUBE_ARRAY,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

pub(super) fn uav_dimension_to_vk(dim: u32) -> vk::ImageViewType {
    match dim {
        2 => vk::ImageViewType::TYPE_1D,
        3 => vk::ImageViewType::TYPE_1D_ARRAY,
        4 | 6 => vk::ImageViewType::TYPE_2D,
        5 | 7 => vk::ImageViewType::TYPE_2D_ARRAY,
        8 => vk::ImageViewType::TYPE_3D,
        _ => vk::ImageViewType::TYPE_2D,
    }
}

pub(super) fn resolve_uav_view_layers(
    view_type: vk::ImageViewType,
    first_array_slice: u32,
    array_size: u32,
) -> (vk::ImageViewType, u32, u32) {
    if view_type == vk::ImageViewType::TYPE_3D {
        if first_array_slice > 0 {
            let count = if array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size.max(1)
            };
            return (vk::ImageViewType::TYPE_2D_ARRAY, first_array_slice, count);
        }
        return (vk::ImageViewType::TYPE_3D, 0, 1);
    }
    let layer_count = match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D => 1,
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    };
    (view_type, first_array_slice, layer_count)
}

pub(super) fn resolve_image_aspect(
    img_aspect: vk::ImageAspectFlags,
    vk_fmt: vk::Format,
    dxgi_fmt: DxgiFormat,
    plane_slice: u32,
) -> vk::ImageAspectFlags {
    if is_depth_dxgi(dxgi_fmt) || img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
        let is_stencil_fmt = matches!(dxgi_fmt.0, 22 | 47);
        if (plane_slice == 1 || is_stencil_fmt) && img_aspect.contains(vk::ImageAspectFlags::STENCIL)
        {
            return vk::ImageAspectFlags::STENCIL;
        }
        if img_aspect.contains(vk::ImageAspectFlags::DEPTH) {
            return vk::ImageAspectFlags::DEPTH;
        }
    }
    let fmt_aspect = vk_format_aspect(vk_fmt);
    if fmt_aspect.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        if plane_slice == 1 {
            vk::ImageAspectFlags::STENCIL
        } else {
            vk::ImageAspectFlags::DEPTH
        }
    } else {
        fmt_aspect
    }
}

pub(super) fn resolve_srv_layer_count(
    view_type: vk::ImageViewType,
    first_slice: u32,
    array_size: u32,
    img_layers: u32,
) -> u32 {
    match view_type {
        vk::ImageViewType::TYPE_1D | vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_3D => 1,
        vk::ImageViewType::CUBE => 6,
        vk::ImageViewType::CUBE_ARRAY => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else if first_slice.saturating_add(array_size.saturating_mul(6)) <= img_layers {
                array_size * 6
            } else {
                array_size
            }
        }
        _ => {
            if array_size == 0 || array_size == u32::MAX {
                vk::REMAINING_ARRAY_LAYERS
            } else {
                array_size
            }
        }
    }
}

pub(super) fn decode_component_mapping(
    mapping: ComponentMapping,
    aspect: vk::ImageAspectFlags,
) -> vk::ComponentMapping {
    let is_stencil = aspect == vk::ImageAspectFlags::STENCIL;
    if mapping.0 == 0 {
        return if is_stencil {
            vk::ComponentMapping {
                r: vk::ComponentSwizzle::ZERO,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            }
        } else {
            vk::ComponentMapping::default()
        };
    }
    let swz = |shift: u32| {
        let ch = (mapping.0 >> shift) & 7;
        if is_stencil {
            match ch {
                0 | 2 | 4 => vk::ComponentSwizzle::ZERO,
                1 => vk::ComponentSwizzle::R,
                3 | 5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        } else {
            match ch {
                0 => vk::ComponentSwizzle::R,
                1 => vk::ComponentSwizzle::G,
                2 => vk::ComponentSwizzle::B,
                3 => vk::ComponentSwizzle::A,
                4 => vk::ComponentSwizzle::ZERO,
                5 => vk::ComponentSwizzle::ONE,
                _ => vk::ComponentSwizzle::IDENTITY,
            }
        }
    };
    vk::ComponentMapping {
        r: swz(0),
        g: swz(3),
        b: swz(6),
        a: swz(9),
    }
}

pub(super) fn dxgi_format_bytes(fmt: DxgiFormat) -> u32 {
    match fmt.0 {
        1..=4 => 16,
        5..=8 => 12,
        9..=18 => 8,
        19..=22 => 8,
        23..=47 => 4,
        48..=59 => 2,
        60..=65 => 1,
        67..=69 => 4,
        85..=86 => 2,
        87..=93 => 4,
        115 => 2,
        116..=117 => 4,
        189 => 4,
        190 => 1,
        191 => 4,
        _ => 4,
    }
}

pub(super) fn clamp_storage_buffer_range(range: u64, avail: u64, max_range: u64) -> u64 {
    if max_range == 0 {
        return range;
    }
    if range == vk::WHOLE_SIZE {
        if avail <= max_range {
            vk::WHOLE_SIZE
        } else {
            max_range
        }
    } else {
        range.min(max_range)
    }
}

pub(super) fn requested_frame_set_count(
    frame_latency_env: Option<&str>,
    sync_mode_env: Option<&str>,
) -> u32 {
    larp_gpu_abi::requested_frame_latency(frame_latency_env, sync_mode_env)
        .saturating_add(1)
        .min(3)
}

pub(super) fn total_bindings_per_set(view_slots: u32, sampler_slots: u32, accel_count: u32) -> u64 {
    4 * u64::from(view_slots)
        + u64::from(sampler_slots)
        + u64::from(accel_count)
        + u64::from(view_slots)
}

pub(super) fn clamp_frame_set_count(
    requested: u32,
    bindings_per_set: u64,
    max_uab_in_all_pools: u32,
) -> u32 {
    let req = requested.max(1);
    if req == 1 || bindings_per_set == 0 {
        return 1;
    }
    let budget_sets = (u64::from(max_uab_in_all_pools) / bindings_per_set) as u32;
    req.min(budget_sets.max(1))
}

// Per-binding descriptor counts of set0, indexed by binding number.
pub(super) fn set0_binding_counts(
    view_slots: u32,
    sampler_slots: u32,
    tlas_count: u32,
) -> [u32; SET0_BINDING_COUNT] {
    let mut counts = [view_slots; SET0_BINDING_COUNT];
    counts[BIND_SAMPLER_HEAP as usize] = sampler_slots;
    counts[BIND_TLAS as usize] = tlas_count;
    counts
}

pub(super) fn region_binds(regions: u32) -> Box<[Set0Bind]> {
    (0..regions)
        .map(|r| Set0Bind::Region(u8::try_from(r).expect("set0 region index fits u8")))
        .collect()
}

pub(super) fn run_copy(
    src_set: vk::DescriptorSet,
    dst_set: vk::DescriptorSet,
    (binding, start, len): (u32, u32, u32),
) -> vk::CopyDescriptorSet<'static> {
    vk::CopyDescriptorSet::default()
        .src_set(src_set)
        .src_binding(binding)
        .src_array_element(start)
        .dst_set(dst_set)
        .dst_binding(binding)
        .dst_array_element(start)
        .descriptor_count(len)
}

// Drains the dirty list into merged `(binding, start, len)` runs and returns the descriptor total.
pub(super) fn collect_dirty_runs(
    dirty: &mut Vec<u32>,
    dirty_mask: &mut [u8],
    out: &mut Vec<(u32, u32, u32)>,
) -> u64 {
    out.clear();
    if dirty.is_empty() {
        return 0;
    }
    dirty.sort_unstable();
    dirty.dedup();
    let mut run_start = [0u32; SET0_BINDING_COUNT];
    let mut run_len = [0u32; SET0_BINDING_COUNT];
    let mut open_mask = 0u8;
    let mut total_descs = 0u64;
    let push_run =
        |out: &mut Vec<(u32, u32, u32)>, total: &mut u64, binding: usize, start: u32, len: u32| {
            out.push((binding as u32, start, len));
            *total += u64::from(len);
        };
    for &elem in dirty.iter() {
        let idx = elem as usize;
        let Some(cell) = dirty_mask.get_mut(idx) else {
            continue;
        };
        let mask = *cell & ((1u8 << SET0_BINDING_COUNT) - 1);
        *cell = 0;
        let mut active = open_mask | mask;
        while active != 0 {
            let b = active.trailing_zeros() as usize;
            active &= active - 1;
            let bit = 1u8 << b;
            let has_cur = (mask & bit) != 0;
            let is_open = (open_mask & bit) != 0;
            if is_open && has_cur && run_start[b].checked_add(run_len[b]) == Some(elem) {
                run_len[b] += 1;
            } else {
                if is_open {
                    push_run(out, &mut total_descs, b, run_start[b], run_len[b]);
                    open_mask &= !bit;
                }
                if has_cur {
                    run_start[b] = elem;
                    run_len[b] = 1;
                    open_mask |= bit;
                }
            }
        }
    }
    while open_mask != 0 {
        let b = open_mask.trailing_zeros() as usize;
        open_mask &= open_mask - 1;
        push_run(out, &mut total_descs, b, run_start[b], run_len[b]);
    }
    dirty.clear();
    total_descs
}

pub fn resolve_cbv_range(
    offset: u64,
    max_range: u64,
    size_in_bytes: u32,
    min_align: u64,
) -> (u64, u64) {
    let align = min_align.max(1);
    let aligned_offset = (offset / align) * align;
    let delta = offset - aligned_offset;
    let avail = max_range.saturating_add(delta);
    let range = (size_in_bytes as u64).saturating_add(delta).min(avail);
    (aligned_offset, range)
}
