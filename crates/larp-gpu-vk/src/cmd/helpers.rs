use super::*;

pub(super) fn clamp_clear_rects(rects: &[Rect], extent: vk::Extent2D, layer_count: u32) -> Vec<vk::ClearRect> {
    let max_w = extent.width as i32;
    let max_h = extent.height as i32;
    rects
        .iter()
        .filter_map(|r| {
            let x0 = r.left.clamp(0, max_w);
            let y0 = r.top.clamp(0, max_h);
            let x1 = r.right.clamp(x0, max_w);
            let y1 = r.bottom.clamp(y0, max_h);
            let w = (x1 - x0) as u32;
            let h = (y1 - y0) as u32;
            if w == 0 || h == 0 {
                return None;
            }
            Some(vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                },
                base_array_layer: 0,
                layer_count,
            })
        })
        .collect()
}

pub(super) fn is_strip_topology(topology: u32) -> bool {
    matches!(
        PrimitiveTopology(topology),
        PrimitiveTopology::LINESTRIP
            | PrimitiveTopology::TRIANGLESTRIP
            | PrimitiveTopology::LINESTRIP_ADJ
            | PrimitiveTopology::TRIANGLESTRIP_ADJ
    )
}

pub(super) fn mip_extent(width: u32, height: u32, mip: u32) -> vk::Extent2D {
    vk::Extent2D {
        width: (width >> mip).max(1),
        height: (height >> mip).max(1),
    }
}

pub(super) fn resolve_layer_count(array_size: u32, first_slice: u32, total_layers: u32) -> u32 {
    let avail = total_layers.saturating_sub(first_slice).max(1);
    if array_size == 0 || array_size == u32::MAX {
        avail
    } else {
        array_size.min(avail).max(1)
    }
}

pub(super) fn rtv_view_type(
    dim: u32,
    array_size: u32,
    first_slice: u32,
    total_layers: u32,
) -> (vk::ImageViewType, u32) {
    let layers = resolve_layer_count(array_size, first_slice, total_layers);
    match dim {
        2 => (vk::ImageViewType::TYPE_1D, 1),
        3 => (vk::ImageViewType::TYPE_1D_ARRAY, layers),
        5 | 7 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        8 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        _ => (vk::ImageViewType::TYPE_2D, 1),
    }
}

pub(super) fn dsv_view_type(
    dim: u32,
    array_size: u32,
    first_slice: u32,
    total_layers: u32,
) -> (vk::ImageViewType, u32) {
    let layers = resolve_layer_count(array_size, first_slice, total_layers);
    match dim {
        1 => (vk::ImageViewType::TYPE_1D, 1),
        2 => (vk::ImageViewType::TYPE_1D_ARRAY, layers),
        4 | 6 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        _ => (vk::ImageViewType::TYPE_2D, 1),
    }
}

pub(super) fn map_topology(topology: u32) -> vk::PrimitiveTopology {
    match PrimitiveTopology(topology) {
        PrimitiveTopology::POINTLIST => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::LINELIST => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LINESTRIP => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::TRIANGLESTRIP => vk::PrimitiveTopology::TRIANGLE_STRIP,
        PrimitiveTopology::LINELIST_ADJ => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::LINESTRIP_ADJ => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        PrimitiveTopology::TRIANGLELIST_ADJ => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::TRIANGLESTRIP_ADJ => {
            vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
        }
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

pub(super) fn map_sync(sync: u32, has_mesh: bool, has_accel: bool) -> vk::PipelineStageFlags2 {
    if sync == 0 {
        return vk::PipelineStageFlags2::NONE;
    }
    let mut out = vk::PipelineStageFlags2::empty();
    if (sync & BarrierSync::ALL.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    if (sync & BarrierSync::DRAW.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS;
    }
    if (sync & BarrierSync::INDEX_INPUT.0) != 0 {
        out |= vk::PipelineStageFlags2::INDEX_INPUT;
    }
    if (sync & BarrierSync::VERTEX_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
            | vk::PipelineStageFlags2::GEOMETRY_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & BarrierSync::PIXEL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
    }
    if (sync & BarrierSync::DEPTH_STENCIL.0) != 0 {
        out |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    }
    if (sync & BarrierSync::RENDER_TARGET.0) != 0 {
        out |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if (sync & BarrierSync::COMPUTE_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::RAYTRACING.0) != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & BarrierSync::COPY.0) != 0 {
        out |= vk::PipelineStageFlags2::COPY;
    }
    if (sync & BarrierSync::RESOLVE.0) != 0 {
        out |= vk::PipelineStageFlags2::RESOLVE;
    }
    if (sync & BarrierSync::EXECUTE_INDIRECT.0) != 0 {
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::ALL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::NON_PIXEL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
            | vk::PipelineStageFlags2::GEOMETRY_SHADER
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & (BarrierSync::BUILD_RTAS.0 | BarrierSync::EMIT_RTAS_POSTBUILD_INFO.0)) != 0 {
        out |= if has_accel {
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        } else {
            vk::PipelineStageFlags2::COMPUTE_SHADER
        };
    }
    if (sync & BarrierSync::COPY_RTAS.0) != 0 {
        out |= if has_accel {
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        } else {
            vk::PipelineStageFlags2::COPY
        };
    }
    if (sync & BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0) != 0 {
        out |= vk::PipelineStageFlags2::CLEAR | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if out.is_empty() {
        vk::PipelineStageFlags2::ALL_COMMANDS
    } else {
        out
    }
}

pub(super) fn map_access(access: u32, sync: u32, has_accel: bool) -> vk::AccessFlags2 {
    if (access & BarrierAccess::NO_ACCESS.0) != 0 || sync == 0 {
        return vk::AccessFlags2::NONE;
    }
    if access == BarrierAccess::COMMON.0 {
        return vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    }
    let mut out = vk::AccessFlags2::empty();
    if (access & BarrierAccess::VERTEX_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ;
    }
    if (access & BarrierAccess::CONSTANT_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::UNIFORM_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::INDEX_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::INDEX_READ;
    }
    if (access & BarrierAccess::RENDER_TARGET.0) != 0 {
        out |= vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if (access & BarrierAccess::UNORDERED_ACCESS.0) != 0 {
        out |= vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
    }
    if (access & BarrierAccess::DEPTH_STENCIL_WRITE.0) != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if (access & BarrierAccess::DEPTH_STENCIL_READ.0) != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if (access & BarrierAccess::SHADER_RESOURCE.0) != 0 {
        out |= vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::INDIRECT_ARGUMENT.0) != 0 {
        out |= vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::COPY_DEST.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (access & BarrierAccess::COPY_SOURCE.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (access & BarrierAccess::RESOLVE_DEST.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (access & BarrierAccess::RESOLVE_SOURCE.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if has_accel && (access & BarrierAccess::RTAS_READ.0) != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
    }
    if has_accel && (access & BarrierAccess::RTAS_WRITE.0) != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    out
}

pub(super) fn map_layout(layout: u32, is_swapchain: bool, is_new: bool) -> vk::ImageLayout {
    let mapped = match BarrierLayout(layout) {
        BarrierLayout::UNDEFINED if is_swapchain => vk::ImageLayout::UNDEFINED,
        BarrierLayout::DISPLAYED if is_swapchain => vk::ImageLayout::PRESENT_SRC_KHR,
        BarrierLayout::PRESENT if is_swapchain => vk::ImageLayout::PRESENT_SRC_KHR,
        _ => vk::ImageLayout::GENERAL,
    };
    if is_new && mapped == vk::ImageLayout::UNDEFINED {
        vk::ImageLayout::GENERAL
    } else {
        mapped
    }
}

pub(super) fn mask_for_queue(
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
    is_copy: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    if !is_copy {
        return (stage, access);
    }
    let allowed_stages = vk::PipelineStageFlags2::TRANSFER
        | vk::PipelineStageFlags2::COPY
        | vk::PipelineStageFlags2::ALL_COMMANDS;
    let allowed_access = vk::AccessFlags2::TRANSFER_READ
        | vk::AccessFlags2::TRANSFER_WRITE
        | vk::AccessFlags2::MEMORY_READ
        | vk::AccessFlags2::MEMORY_WRITE;
    let s = stage & allowed_stages;
    let a = access & allowed_access;
    let out_stage = if stage != vk::PipelineStageFlags2::NONE && s.is_empty() {
        vk::PipelineStageFlags2::TRANSFER
    } else {
        s
    };
    let out_access = if out_stage == vk::PipelineStageFlags2::NONE {
        vk::AccessFlags2::NONE
    } else {
        a
    };
    (out_stage, out_access)
}

pub(super) fn legacy_uav_masks(
    has_accel: bool,
) -> (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
) {
    let mut src_stage = vk::PipelineStageFlags2::ALL_GRAPHICS
        | vk::PipelineStageFlags2::COMPUTE_SHADER
        | vk::PipelineStageFlags2::TRANSFER;
    let mut src_access = vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE;
    let mut dst_stage = src_stage | vk::PipelineStageFlags2::DRAW_INDIRECT;
    let mut dst_access = vk::AccessFlags2::SHADER_READ
        | vk::AccessFlags2::SHADER_WRITE
        | vk::AccessFlags2::TRANSFER_READ
        | vk::AccessFlags2::TRANSFER_WRITE
        | vk::AccessFlags2::INDIRECT_COMMAND_READ
        | vk::AccessFlags2::INDEX_READ
        | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ;
    if has_accel {
        src_stage |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        src_access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
        dst_stage |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        dst_access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    (src_stage, src_access, dst_stage, dst_access)
}

pub(super) fn legacy_state_to_vk(
    state: u32,
    is_swapchain: bool,
    has_mesh: bool,
    has_accel: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    if state == ResourceState::COMMON.0 {
        return (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            if is_swapchain {
                vk::ImageLayout::PRESENT_SRC_KHR
            } else {
                vk::ImageLayout::GENERAL
            },
        );
    }
    let mut stage = vk::PipelineStageFlags2::empty();
    let mut access = vk::AccessFlags2::empty();
    if (state & ResourceState::RENDER_TARGET.0) != 0 {
        stage |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
        access |=
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if (state & ResourceState::UNORDERED_ACCESS.0) != 0 {
        stage |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
    }
    if (state & ResourceState::DEPTH_WRITE.0) != 0 {
        stage |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if (state & ResourceState::DEPTH_READ.0) != 0 {
        stage |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if (state & ResourceState::COPY_DEST.0) != 0 {
        stage |= vk::PipelineStageFlags2::COPY;
        access |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (state & ResourceState::COPY_SOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::COPY;
        access |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (state & ResourceState::RESOLVE_DEST.0) != 0 {
        stage |= vk::PipelineStageFlags2::RESOLVE;
        access |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (state & ResourceState::RESOLVE_SOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::RESOLVE;
        access |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (state & ResourceState::PIXEL_SHADER_RESOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::NON_PIXEL_SHADER_RESOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            stage |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::INDIRECT_ARGUMENT.0) != 0 {
        stage |= vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::VERTEX_AND_CONSTANT_BUFFER.0) != 0 {
        stage |= vk::PipelineStageFlags2::VERTEX_INPUT
            | vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
            | vk::AccessFlags2::UNIFORM_READ
            | vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::INDEX_BUFFER.0) != 0 {
        stage |= vk::PipelineStageFlags2::INDEX_INPUT;
        access |= vk::AccessFlags2::INDEX_READ;
    }
    if (state & ResourceState::RAYTRACING_ACCELERATION_STRUCTURE.0) != 0 {
        stage |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        if has_accel {
            stage |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
            access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
        }
    }
    if stage.is_empty() {
        stage = vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    (stage, access, vk::ImageLayout::GENERAL)
}

pub(super) fn subresource_range_from_barrier(
    sub: [u32; 6],
    aspect: vk::ImageAspectFlags,
    mips: u32,
    layers: u32,
) -> vk::ImageSubresourceRange {
    if sub[1] == 0 {
        let idx = sub[0];
        if idx == u32::MAX {
            return vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: mips,
                base_array_layer: 0,
                layer_count: layers,
            };
        }
        let plane = idx / (mips * layers).max(1);
        let rem = idx % (mips * layers).max(1);
        let layer = rem / mips.max(1);
        let mip = rem % mips.max(1);
        let plane_aspect = select_plane_aspect(aspect, plane, 1);
        return vk::ImageSubresourceRange {
            aspect_mask: plane_aspect,
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: layer,
            layer_count: 1,
        };
    }
    let level_count = if sub[1] == u32::MAX {
        mips.saturating_sub(sub[0]).max(1)
    } else {
        sub[1].min(mips.saturating_sub(sub[0])).max(1)
    };
    let layer_count = if sub[3] == 0 || sub[3] == u32::MAX {
        layers.saturating_sub(sub[2]).max(1)
    } else {
        sub[3].min(layers.saturating_sub(sub[2])).max(1)
    };
    let plane_aspect = select_plane_aspect(aspect, sub[4], sub[5]);
    vk::ImageSubresourceRange {
        aspect_mask: plane_aspect,
        base_mip_level: sub[0].min(mips.saturating_sub(1)),
        level_count,
        base_array_layer: sub[2].min(layers.saturating_sub(1)),
        layer_count,
    }
}

pub(super) fn select_plane_aspect(
    aspect: vk::ImageAspectFlags,
    first_plane: u32,
    num_planes: u32,
) -> vk::ImageAspectFlags {
    let has_ds = aspect.contains(vk::ImageAspectFlags::DEPTH)
        && aspect.contains(vk::ImageAspectFlags::STENCIL);
    if !has_ds || num_planes == 0 || num_planes >= 2 {
        return aspect;
    }
    if first_plane == 0 {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::STENCIL
    }
}

pub(super) fn decode_subresource(entry: &VkImageEntry, sub: u32) -> (u32, u32, vk::ImageAspectFlags) {
    let mips = entry.mip_levels.max(1);
    let layers = entry.array_layers.max(1);
    let plane = sub / (mips * layers).max(1);
    let rem = sub % (mips * layers).max(1);
    let layer = rem / mips;
    let mip = rem % mips;
    (mip, layer, select_plane_aspect(entry.aspect, plane, 1))
}

pub(super) fn format_block_info(fmt: DxgiFormat) -> (u32, u32) {
    match fmt {
        DxgiFormat::BC1_TYPELESS
        | DxgiFormat::BC1_UNORM
        | DxgiFormat::BC1_UNORM_SRGB
        | DxgiFormat::BC4_TYPELESS
        | DxgiFormat::BC4_UNORM
        | DxgiFormat::BC4_SNORM => (4, 8),
        DxgiFormat::BC2_TYPELESS
        | DxgiFormat::BC2_UNORM
        | DxgiFormat::BC2_UNORM_SRGB
        | DxgiFormat::BC3_TYPELESS
        | DxgiFormat::BC3_UNORM
        | DxgiFormat::BC3_UNORM_SRGB
        | DxgiFormat::BC5_TYPELESS
        | DxgiFormat::BC5_UNORM
        | DxgiFormat::BC5_SNORM
        | DxgiFormat::BC6H_TYPELESS
        | DxgiFormat::BC6H_UF16
        | DxgiFormat::BC6H_SF16
        | DxgiFormat::BC7_TYPELESS
        | DxgiFormat::BC7_UNORM
        | DxgiFormat::BC7_UNORM_SRGB => (4, 16),
        DxgiFormat::R32G32B32A32_TYPELESS
        | DxgiFormat::R32G32B32A32_FLOAT
        | DxgiFormat::R32G32B32A32_UINT
        | DxgiFormat::R32G32B32A32_SINT => (1, 16),
        DxgiFormat::R32G32B32_TYPELESS
        | DxgiFormat::R32G32B32_FLOAT
        | DxgiFormat::R32G32B32_UINT
        | DxgiFormat::R32G32B32_SINT => (1, 12),
        DxgiFormat::R16G16B16A16_TYPELESS
        | DxgiFormat::R16G16B16A16_FLOAT
        | DxgiFormat::R16G16B16A16_UNORM
        | DxgiFormat::R16G16B16A16_UINT
        | DxgiFormat::R16G16B16A16_SNORM
        | DxgiFormat::R16G16B16A16_SINT
        | DxgiFormat::R32G32_TYPELESS
        | DxgiFormat::R32G32_FLOAT
        | DxgiFormat::R32G32_UINT
        | DxgiFormat::R32G32_SINT => (1, 8),
        DxgiFormat::R8G8_TYPELESS
        | DxgiFormat::R8G8_UNORM
        | DxgiFormat::R8G8_UINT
        | DxgiFormat::R8G8_SNORM
        | DxgiFormat::R8G8_SINT
        | DxgiFormat::R16_TYPELESS
        | DxgiFormat::R16_FLOAT
        | DxgiFormat::D16_UNORM
        | DxgiFormat::R16_UNORM
        | DxgiFormat::R16_UINT
        | DxgiFormat::R16_SNORM
        | DxgiFormat::R16_SINT
        | DxgiFormat::B5G6R5_UNORM
        | DxgiFormat::B5G5R5A1_UNORM
        | DxgiFormat::B4G4R4A4_UNORM => (1, 2),
        DxgiFormat::R8_TYPELESS
        | DxgiFormat::R8_UNORM
        | DxgiFormat::R8_UINT
        | DxgiFormat::R8_SNORM
        | DxgiFormat::R8_SINT
        | DxgiFormat::A8_UNORM => (1, 1),
        _ => (1, 4),
    }
}

pub(super) fn footprint_copy_params(
    placed: &larp_gpu_abi::PlacedSubresourceFootprint,
    buf_src_box: Option<Box3d>,
    readback: Option<(Option<Box3d>, [u32; 3])>,
) -> (u32, u32, vk::Extent3D, u64) {
    let fp = &placed.footprint;
    let (block_dim, block_bytes) = format_block_info(fp.format);
    let row_blocks = fp.row_pitch / block_bytes.max(1);
    let row_len = row_blocks * block_dim;
    let img_height = fp.height.max(1).next_multiple_of(block_dim);
    let slice_rows = img_height / block_dim;
    let (extent, extra_off) = if let Some((img_box, dst_xyz)) = readback {
        let extent = match img_box {
            Some(b) => vk::Extent3D {
                width: b.right.saturating_sub(b.left).max(1),
                height: b.bottom.saturating_sub(b.top).max(1),
                depth: b.back.saturating_sub(b.front).max(1),
            },
            None => vk::Extent3D {
                width: fp.width.max(1),
                height: fp.height.max(1),
                depth: fp.depth.max(1),
            },
        };
        let bx = dst_xyz[0] / block_dim;
        let by = dst_xyz[1] / block_dim;
        let off = u64::from(dst_xyz[2]) * u64::from(slice_rows) * u64::from(fp.row_pitch)
            + u64::from(by) * u64::from(fp.row_pitch)
            + u64::from(bx) * u64::from(block_bytes);
        (extent, off)
    } else {
        match buf_src_box {
            Some(b) => {
                let w = b.right.saturating_sub(b.left).max(1);
                let h = b.bottom.saturating_sub(b.top).max(1);
                let d = b.back.saturating_sub(b.front).max(1);
                let bx = b.left / block_dim;
                let by = b.top / block_dim;
                let off = u64::from(b.front) * u64::from(slice_rows) * u64::from(fp.row_pitch)
                    + u64::from(by) * u64::from(fp.row_pitch)
                    + u64::from(bx) * u64::from(block_bytes);
                (
                    vk::Extent3D {
                        width: w,
                        height: h,
                        depth: d,
                    },
                    off,
                )
            }
            None => (
                vk::Extent3D {
                    width: fp.width.max(1),
                    height: fp.height.max(1),
                    depth: fp.depth.max(1),
                },
                0,
            ),
        }
    };
    (row_len, img_height, extent, placed.offset + extra_off)
}

pub(super) fn is_maintenance8_depth_color_compatible(
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
) -> bool {
    let pair = |ds_fmt: vk::Format,
                color_fmt: vk::Format,
                ds_aspect: vk::ImageAspectFlags,
                color_aspect: vk::ImageAspectFlags|
     -> bool {
        if color_aspect != vk::ImageAspectFlags::COLOR {
            return false;
        }
        let depth_32 = matches!(
            color_fmt,
            vk::Format::R32_UINT | vk::Format::R32_SINT | vk::Format::R32_SFLOAT
        );
        let depth_16 = matches!(
            color_fmt,
            vk::Format::R16_UINT
                | vk::Format::R16_SINT
                | vk::Format::R16_UNORM
                | vk::Format::R16_SNORM
                | vk::Format::R16_SFLOAT
        );
        let stencil_8 = matches!(
            color_fmt,
            vk::Format::R8_UINT | vk::Format::R8_SINT | vk::Format::R8_UNORM | vk::Format::R8_SNORM
        );
        let is_depth = ds_aspect == vk::ImageAspectFlags::DEPTH;
        let is_stencil = ds_aspect == vk::ImageAspectFlags::STENCIL;
        match ds_fmt {
            vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => is_depth && depth_32,
            vk::Format::D16_UNORM => is_depth && depth_16,
            vk::Format::S8_UINT => is_stencil && stencil_8,
            vk::Format::D16_UNORM_S8_UINT => (is_depth && depth_16) || (is_stencil && stencil_8),
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
                (is_depth && depth_32) || (is_stencil && stencil_8)
            }
            _ => false,
        }
    };
    pair(src_fmt, dst_fmt, src_aspect, dst_aspect)
        || pair(dst_fmt, src_fmt, dst_aspect, src_aspect)
}

pub(super) struct StagedCopySig {
    pub src_fmt: vk::Format,
    pub dst_fmt: vk::Format,
    pub src_aspect: vk::ImageAspectFlags,
    pub dst_aspect: vk::ImageAspectFlags,
    pub width: u32,
    pub height: u32,
    pub sample_count: u32,
    pub queue: QueueKind,
    pub dims_valid: bool,
}

const STAGED_COPY_SIG_LOG_CAP: usize = 8;

pub(super) fn log_staged_image_copy_once(sig: &StagedCopySig) {
    if !crate::prof::stats_enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    let key = format!(
        "{:?}->{:?} {:?}->{:?} {}x{} samples={} {:?} dims_valid={}",
        sig.src_fmt,
        sig.dst_fmt,
        sig.src_aspect,
        sig.dst_aspect,
        sig.width,
        sig.height,
        sig.sample_count,
        sig.queue,
        sig.dims_valid
    );
    let Ok(mut seen) = SEEN.get_or_init(|| Mutex::new(Vec::new())).lock() else {
        return;
    };
    if seen.len() >= STAGED_COPY_SIG_LOG_CAP || seen.contains(&key) {
        return;
    }
    tracing::info!(target: "larp_gpu_vk::cmd", "staged image copy (maintenance8 direct path not taken): {key}");
    seen.push(key);
}

pub(super) fn depth_color_copy_bpp(
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
) -> u64 {
    if src_aspect == vk::ImageAspectFlags::STENCIL || dst_aspect == vk::ImageAspectFlags::STENCIL {
        return 1;
    }
    let is_16 = |f| {
        matches!(
            f,
            vk::Format::D16_UNORM
                | vk::Format::R16_UNORM
                | vk::Format::R16_UINT
                | vk::Format::R16_SFLOAT
                | vk::Format::R16_SINT
                | vk::Format::R16_SNORM
        )
    };
    if is_16(src_fmt) || is_16(dst_fmt) {
        2
    } else {
        4
    }
}

pub(super) fn post_image_copy_barrier(
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
    copy_queue: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    let (dst_stage, dst_access) = mask_for_queue(
        vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::COLOR_ATTACHMENT_READ
            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
            | vk::AccessFlags2::TRANSFER_READ
            | vk::AccessFlags2::TRANSFER_WRITE,
        copy_queue,
    );
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource_range)
}

pub(super) fn should_enable_primitive_restart(slot: &CmdListSlot, strip_cut: IndexStripCut) -> bool {
    let ib_fmt = slot.index_buffer.map_or(DxgiFormat::UNKNOWN, |ib| ib.format);
    is_strip_topology(slot.topology)
        && matches!(
            (strip_cut, ib_fmt),
            (IndexStripCut::Ffff, DxgiFormat::R16_UINT)
                | (IndexStripCut::Ffffffff, DxgiFormat::R32_UINT)
        )
}

pub(super) fn clear_color_for_format(fmt: vk::Format, rgba: [f32; 4]) -> vk::ClearColorValue {
    match fmt {
        vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R16_UINT
        | vk::Format::R8_UINT => vk::ClearColorValue {
            uint32: [
                rgba[0] as u32,
                rgba[1] as u32,
                rgba[2] as u32,
                rgba[3] as u32,
            ],
        },
        vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R8_SINT => vk::ClearColorValue {
            int32: [
                rgba[0] as i32,
                rgba[1] as i32,
                rgba[2] as i32,
                rgba[3] as i32,
            ],
        },
        _ => vk::ClearColorValue { float32: rgba },
    }
}
