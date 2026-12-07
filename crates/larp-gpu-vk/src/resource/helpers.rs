use super::*;

pub(super) fn alloc_dummy_zero(
    device: &VkDevice,
    memory: &MemoryManager,
) -> Option<(vk::Buffer, AllocToken, u64)> {
    let usage = vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST;
    let create_info = vk::BufferCreateInfo::default()
        .size(DUMMY_ZERO_BUFFER_SIZE)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = unsafe { device.raw.create_buffer(&create_info, None).ok()? };
    let req = unsafe { device.raw.get_buffer_memory_requirements(buffer) };
    let token = match memory.allocate(MemoryKind::Upload, MemoryPool::Upload, req, false) {
        Ok(t) => t,
        Err(_) => {
            unsafe {
                device.raw.destroy_buffer(buffer, None);
            }
            return None;
        }
    };
    if unsafe {
        device
            .raw
            .bind_buffer_memory(buffer, token.memory, token.offset)
    }
    .is_err()
    {
        memory.free(token);
        unsafe {
            device.raw.destroy_buffer(buffer, None);
        }
        return None;
    }
    if let Some(ptr) = token.mapped {
        unsafe {
            std::ptr::write_bytes(ptr, 0, DUMMY_ZERO_BUFFER_SIZE as usize);
        }
    }
    Some((buffer, token, DUMMY_ZERO_BUFFER_SIZE))
}

pub(super) fn buffer_uses_rt_pool(
    kind: MemoryKind,
    pool: MemoryPool,
    raytracing_tier: u32,
    vk_size: u64,
) -> bool {
    kind == MemoryKind::Card
        && pool == MemoryPool::RayTracing
        && raytracing_tier > 0
        && vk_size <= RT_POOL_MAX_BUFFER_BYTES
}

pub(super) fn buffer_needs_gpu_zero_init(
    kind: MemoryKind,
    zero_init: bool,
    size: u64,
    accel_struct: bool,
    pool: MemoryPool,
) -> bool {
    zero_init
        && kind == MemoryKind::Card
        && size > 0
        && !accel_struct
        && pool != MemoryPool::RayTracing
}

pub(super) fn buffer_resource_desc(size: u64, uav: bool) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_BUFFER,
        alignment: 64 << 10,
        width: size,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::UNKNOWN,
        sample_desc: SampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1,
        flags: if uav { FLAG_ALLOW_UNORDERED_ACCESS } else { 0 },
    }
}

pub(super) fn sample_count_flags(count: u32) -> vk::SampleCountFlags {
    match count {
        0 | 1 => vk::SampleCountFlags::TYPE_1,
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

pub(super) fn effective_mip_levels(desc: &ResourceDesc) -> u32 {
    if desc.mip_levels > 0 {
        return u32::from(desc.mip_levels);
    }
    let max_dim = (desc.width as u32)
        .max(desc.height)
        .max(if desc.dimension == DIM_TEXTURE3D {
            u32::from(desc.depth_or_array_size)
        } else {
            1
        })
        .max(1);
    u32::BITS - max_dim.leading_zeros()
}

pub(super) fn total_subresources(desc: &ResourceDesc) -> u32 {
    let mips = effective_mip_levels(desc);
    let layers = if desc.dimension == DIM_TEXTURE3D {
        1
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    mips.saturating_mul(layers).max(1)
}

pub(super) fn dxgi_element_layout(fmt: DxgiFormat) -> (u64, u32) {
    match fmt.0 {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=18 => (8, 1),
        19..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (4, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => (4, 1),
    }
}

pub(super) fn build_format_list(
    desc: &ResourceDesc,
    vk_format: vk::Format,
    is_depth: bool,
    castable_formats: &[DxgiFormat],
    has_maintenance5: bool,
) -> Vec<vk::Format> {
    let mut list = Vec::with_capacity(8);
    push_unique(&mut list, vk_format);

    let family: &[vk::Format] = match desc.format.0 {
        1..=4 => &[
            vk::Format::R32G32B32A32_SFLOAT,
            vk::Format::R32G32B32A32_UINT,
            vk::Format::R32G32B32A32_SINT,
        ],
        5..=8 => &[
            vk::Format::R32G32B32_SFLOAT,
            vk::Format::R32G32B32_UINT,
            vk::Format::R32G32B32_SINT,
        ],
        9..=14 => &[
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R16G16B16A16_UNORM,
            vk::Format::R16G16B16A16_UINT,
            vk::Format::R16G16B16A16_SNORM,
            vk::Format::R16G16B16A16_SINT,
        ],
        15..=18 => &[
            vk::Format::R32G32_SFLOAT,
            vk::Format::R32G32_UINT,
            vk::Format::R32G32_SINT,
        ],
        23..=25 => &[
            vk::Format::A2B10G10R10_UNORM_PACK32,
            vk::Format::A2B10G10R10_UINT_PACK32,
        ],
        27..=32 => &[
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::R8G8B8A8_SRGB,
            vk::Format::R8G8B8A8_UINT,
            vk::Format::R8G8B8A8_SNORM,
            vk::Format::R8G8B8A8_SINT,
        ],
        33..=38 => &[
            vk::Format::R16G16_SFLOAT,
            vk::Format::R16G16_UNORM,
            vk::Format::R16G16_UINT,
            vk::Format::R16G16_SNORM,
            vk::Format::R16G16_SINT,
        ],
        39..=43 => {
            if is_depth {
                &[vk::Format::D32_SFLOAT]
            } else {
                &[
                    vk::Format::R32_SFLOAT,
                    vk::Format::R32_UINT,
                    vk::Format::R32_SINT,
                ]
            }
        }
        48..=52 => &[
            vk::Format::R8G8_UNORM,
            vk::Format::R8G8_UINT,
            vk::Format::R8G8_SNORM,
            vk::Format::R8G8_SINT,
        ],
        53..=59 => {
            if is_depth {
                &[vk::Format::D16_UNORM]
            } else {
                &[
                    vk::Format::R16_SFLOAT,
                    vk::Format::R16_UNORM,
                    vk::Format::R16_UINT,
                    vk::Format::R16_SNORM,
                    vk::Format::R16_SINT,
                ]
            }
        }
        60..=64 => &[
            vk::Format::R8_UNORM,
            vk::Format::R8_UINT,
            vk::Format::R8_SNORM,
            vk::Format::R8_SINT,
        ],
        70..=72 => &[
            vk::Format::BC1_RGBA_UNORM_BLOCK,
            vk::Format::BC1_RGBA_SRGB_BLOCK,
        ],
        73..=75 => &[vk::Format::BC2_UNORM_BLOCK, vk::Format::BC2_SRGB_BLOCK],
        76..=78 => &[vk::Format::BC3_UNORM_BLOCK, vk::Format::BC3_SRGB_BLOCK],
        79..=81 => &[vk::Format::BC4_UNORM_BLOCK, vk::Format::BC4_SNORM_BLOCK],
        82..=84 => &[vk::Format::BC5_UNORM_BLOCK, vk::Format::BC5_SNORM_BLOCK],
        87 | 88 | 90..=93 => &[vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB],
        94..=96 => &[vk::Format::BC6H_UFLOAT_BLOCK, vk::Format::BC6H_SFLOAT_BLOCK],
        97..=99 => &[vk::Format::BC7_UNORM_BLOCK, vk::Format::BC7_SRGB_BLOCK],
        _ => &[],
    };
    for &f in family {
        push_unique(&mut list, f);
    }

    if !is_depth && desc.sample_desc.count <= 1 {
        if vk_format == vk::Format::R32_UINT && (desc.flags & FLAG_ALLOW_UNORDERED_ACCESS) != 0 {
            push_unique(&mut list, vk::Format::E5B9G9R9_UFLOAT_PACK32);
        } else if vk_format == vk::Format::E5B9G9R9_UFLOAT_PACK32 {
            push_unique(&mut list, vk::Format::R32_UINT);
        }
    }

    for &cf in castable_formats {
        let mut vk_cf = dxgi_to_vk_format(cf, is_depth);
        if vk_cf == vk::Format::A8_UNORM_KHR && !has_maintenance5 {
            vk_cf = vk::Format::R8_UNORM;
        }
        if vk_cf != vk::Format::UNDEFINED {
            push_unique(&mut list, vk_cf);
        }
    }
    list
}

pub(super) fn push_unique(list: &mut Vec<vk::Format>, fmt: vk::Format) {
    if !list.contains(&fmt) {
        list.push(fmt);
    }
}

pub fn vk_format_texel_block_size(fmt: vk::Format) -> u64 {
    match fmt {
        vk::Format::R32G32B32A32_SFLOAT
        | vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32A32_SINT => 16,
        vk::Format::R32G32B32_SFLOAT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R32G32B32_SINT => 12,
        vk::Format::R16G16B16A16_SFLOAT
        | vk::Format::R16G16B16A16_UNORM
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R16G16B16A16_SNORM
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SFLOAT
        | vk::Format::R32G32_UINT
        | vk::Format::R32G32_SINT => 8,
        vk::Format::R8G8_UNORM
        | vk::Format::R8G8_UINT
        | vk::Format::R8G8_SNORM
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SFLOAT
        | vk::Format::R16_UNORM
        | vk::Format::R16_UINT
        | vk::Format::R16_SNORM
        | vk::Format::R16_SINT
        | vk::Format::R5G6B5_UNORM_PACK16
        | vk::Format::A1R5G5B5_UNORM_PACK16
        | vk::Format::A4R4G4B4_UNORM_PACK16 => 2,
        vk::Format::R8_UNORM
        | vk::Format::R8_UINT
        | vk::Format::R8_SNORM
        | vk::Format::R8_SINT
        | vk::Format::A8_UNORM_KHR
        | vk::Format::R4G4_UNORM_PACK8 => 1,
        _ => 4,
    }
}

pub fn resolve_texel_buffer_view_range(
    offset: u64,
    range: u64,
    vk_size: u64,
    min_align: u64,
    texel_block_size: u64,
) -> (u64, u64) {
    let align = min_align.max(1);
    let bpe = texel_block_size.max(1);
    let clamped_offset = offset.min(vk_size);
    let aligned_offset = if align.is_power_of_two() {
        clamped_offset & !(align - 1)
    } else {
        (clamped_offset / align) * align
    };
    let delta = clamped_offset - aligned_offset;
    let avail = vk_size.saturating_sub(aligned_offset);
    if range == vk::WHOLE_SIZE {
        return (aligned_offset, vk::WHOLE_SIZE);
    }
    let expanded = range.saturating_add(delta).min(avail);
    if expanded == 0 || expanded >= avail {
        return (aligned_offset, vk::WHOLE_SIZE);
    }
    let aligned_range = align_up(expanded, bpe);
    if aligned_range >= avail {
        (aligned_offset, vk::WHOLE_SIZE)
    } else {
        (aligned_offset, aligned_range)
    }
}
