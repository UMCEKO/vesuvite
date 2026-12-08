use std::sync::atomic::AtomicU64;

use super::*;
use crate::resource::VkImageEntry;

static DEPTH_EXTRACT_DISPATCHES: AtomicU64 = AtomicU64::new(0);
static STAGED_DEPTH_EXTRACT_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static DEPTH_EXTRACT_ERRORS: AtomicU64 = AtomicU64::new(0);

const MAX_EXTRACT_SLICES: usize = (RING_SETS as usize) / 4;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct DepthExtractPush {
    delta: [i32; 2],
}

const _: () = assert!(size_of::<DepthExtractPush>() == 8);

#[derive(Clone, Copy, Debug)]
pub(crate) struct DepthExtractRegion {
    pub src_mip: u32,
    pub src_layer: u32,
    pub src_offset: [u32; 2],
    pub dst_mip: u32,
    pub dst_layer: u32,
    pub dst_offset: [u32; 2],
    pub extent: [u32; 2],
    pub layer_count: u32,
}

impl DepthExtractRegion {
    pub(crate) fn whole_mips(width: u64, height: u32, mips: u32, layers: u32) -> Vec<Self> {
        (0..mips)
            .map(|mip| Self {
                src_mip: mip,
                src_layer: 0,
                src_offset: [0, 0],
                dst_mip: mip,
                dst_layer: 0,
                dst_offset: [0, 0],
                extent: [
                    u32::try_from(width.checked_shr(mip).unwrap_or(0).max(1)).unwrap_or(u32::MAX),
                    height.checked_shr(mip).unwrap_or(0).max(1),
                ],
                layer_count: layers,
            })
            .collect()
    }
}

struct PlannedRegion {
    region: DepthExtractRegion,
    views: Vec<(vk::ImageView, vk::ImageView)>,
}

pub(crate) struct DepthExtractPlan {
    pipeline: vk::Pipeline,
    dst_fmt: vk::Format,
    src_image: vk::Image,
    dst_image: vk::Image,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
    regions: Vec<PlannedRegion>,
}

pub fn depth_extract_dispatches() -> u64 {
    DEPTH_EXTRACT_DISPATCHES.load(Ordering::Relaxed)
}

pub fn staged_depth_extract_fallbacks() -> u64 {
    STAGED_DEPTH_EXTRACT_FALLBACKS.load(Ordering::Relaxed)
}

pub(crate) fn inc_staged_depth_extract_fallbacks() {
    STAGED_DEPTH_EXTRACT_FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn is_depth_extract_pair(src_fmt: vk::Format, dst_fmt: vk::Format) -> bool {
    matches!(
        (src_fmt, dst_fmt),
        (vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D32_SFLOAT)
            | (vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT)
    )
}

fn total_slices_within_cap(regions: &[DepthExtractRegion]) -> bool {
    regions
        .iter()
        .try_fold(0usize, |acc, r| acc.checked_add(r.layer_count as usize))
        .is_some_and(|total| total <= MAX_EXTRACT_SLICES)
}

fn warn_limited(stage: &str, detail: &str) {
    let errs = DEPTH_EXTRACT_ERRORS.fetch_add(1, Ordering::Relaxed) + 1;
    if errs <= 8 || errs.is_power_of_two() {
        tracing::warn!(errs, stage, detail, "depth_extract: prepare failed");
    }
}

fn mip_extent(entry: &VkImageEntry, mip: u32) -> [u32; 2] {
    let width = entry.desc.width.checked_shr(mip).unwrap_or(0).max(1);
    let height = entry.desc.height.checked_shr(mip).unwrap_or(0).max(1);
    [u32::try_from(width).unwrap_or(u32::MAX), height]
}

fn rect_fits(offset: [u32; 2], extent: [u32; 2], bound: [u32; 2]) -> bool {
    (0..2).all(|i| {
        offset[i]
            .checked_add(extent[i])
            .is_some_and(|end| end <= bound[i])
    })
}

fn layers_fit(first: u32, count: u32, total: u32) -> bool {
    first.checked_add(count).is_some_and(|end| end <= total)
}

fn region_fits(
    src: &VkImageEntry,
    dst: &VkImageEntry,
    max_fb: [u32; 2],
    r: &DepthExtractRegion,
) -> bool {
    let offsets_fit_i32 = r
        .src_offset
        .iter()
        .chain(&r.dst_offset)
        .all(|&o| o <= i32::MAX as u32);
    offsets_fit_i32
        && r.extent[0] > 0
        && r.extent[1] > 0
        && r.layer_count > 0
        && r.src_mip < src.mip_levels.max(1)
        && r.dst_mip < dst.mip_levels.max(1)
        && layers_fit(r.src_layer, r.layer_count, src.array_layers.max(1))
        && layers_fit(r.dst_layer, r.layer_count, dst.array_layers.max(1))
        && rect_fits(r.src_offset, r.extent, mip_extent(src, r.src_mip))
        && rect_fits(r.dst_offset, r.extent, mip_extent(dst, r.dst_mip))
        && rect_fits(r.dst_offset, r.extent, max_fb)
}

pub(crate) fn depth_extract_eligible(
    src: &VkImageEntry,
    dst: &VkImageEntry,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
    graphics_queue: bool,
    max_fb: [u32; 2],
    regions: &[DepthExtractRegion],
) -> bool {
    graphics_queue
        && src_aspect == vk::ImageAspectFlags::DEPTH
        && dst_aspect == vk::ImageAspectFlags::DEPTH
        && is_depth_extract_pair(src.vk_format, dst.vk_format)
        && src.desc.dimension == 3
        && dst.desc.dimension == 3
        && src.desc.sample_desc.count == 1
        && dst.desc.sample_desc.count == 1
        && src.usage.contains(vk::ImageUsageFlags::SAMPLED)
        && dst
            .usage
            .contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        && !regions.is_empty()
        && total_slices_within_cap(regions)
        && regions.iter().all(|r| region_fits(src, dst, max_fb, r))
}

pub(super) fn build_extract_pipeline(
    device: &VkDevice,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    layout: vk::PipelineLayout,
    format: vk::Format,
) -> Option<vk::Pipeline> {
    let props = unsafe {
        device
            .instance
            .instance
            .get_physical_device_format_properties(device.instance.physical_device, format)
    };
    if !props
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    {
        tracing::warn!(
            ?format,
            "depth_extract: format is not a depth attachment, extract disabled"
        );
        return None;
    }
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(ENTRY_MAIN),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(ENTRY_MAIN),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let dss = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .depth_bounds_test_enable(false)
        .stencil_test_enable(false);
    let cb = vk::PipelineColorBlendStateCreateInfo::default();
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let has_stencil = format == vk::Format::D32_SFLOAT_S8_UINT;
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .depth_attachment_format(format)
        .stencil_attachment_format(if has_stencil {
            format
        } else {
            vk::Format::UNDEFINED
        });
    let info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering)
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&dss)
        .color_blend_state(&cb)
        .dynamic_state(&ds)
        .layout(layout);
    let result = unsafe {
        device.raw.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&info),
            None,
        )
    };
    match result {
        Ok(pipes) => Some(pipes[0]),
        Err((_, err)) => {
            tracing::warn!(?format, error = ?err, "depth_extract: pipeline creation failed, extract disabled");
            None
        }
    }
}

pub(super) fn create_extract_frag(raw: &ash::Device) -> BackendResult<vk::ShaderModule> {
    create_shader_module(raw, SPV_DEPTH_EXTRACT_FRAG)
}

fn subresource(
    aspect: vk::ImageAspectFlags,
    mip: u32,
    layer: u32,
    layers: u32,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: mip,
        level_count: 1,
        base_array_layer: layer,
        layer_count: layers,
    }
}

fn general_barrier<'a>(
    image: vk::Image,
    range: vk::ImageSubresourceRange,
) -> vk::ImageMemoryBarrier2<'a> {
    vk::ImageMemoryBarrier2::default()
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
}

impl InternalShaders {
    pub(crate) fn has_depth_extract_pipeline(&self, dst_fmt: vk::Format) -> bool {
        match dst_fmt {
            vk::Format::D32_SFLOAT => self.extract_d32.is_some(),
            vk::Format::D32_SFLOAT_S8_UINT => self.extract_d32s8.is_some(),
            _ => false,
        }
    }

    pub(crate) fn prepare_depth_extract(
        &self,
        resources: &ResourceStore,
        src: ImageId,
        dst: ImageId,
        regions: &[DepthExtractRegion],
    ) -> Option<DepthExtractPlan> {
        let Some(src_entry) = resources.get_image(src) else {
            warn_limited("missing source image", &format!("{src:?}"));
            return None;
        };
        let Some(dst_entry) = resources.get_image(dst) else {
            warn_limited("missing destination image", &format!("{dst:?}"));
            return None;
        };
        let pipeline = match dst_entry.vk_format {
            vk::Format::D32_SFLOAT => self.extract_d32,
            vk::Format::D32_SFLOAT_S8_UINT => self.extract_d32s8,
            _ => None,
        };
        let Some(pipeline) = pipeline else {
            warn_limited("no pipeline", &format!("{:?}", dst_entry.vk_format));
            return None;
        };
        let mut planned = Vec::with_capacity(regions.len());
        for r in regions {
            let mut views = Vec::with_capacity(r.layer_count as usize);
            for slice in 0..r.layer_count {
                let src_view = resources.get_or_create_image_view(
                    src,
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    src_entry.vk_format,
                    vk::ImageAspectFlags::DEPTH,
                    r.src_mip,
                    1,
                    r.src_layer + slice,
                    1,
                    vk::ComponentMapping::default(),
                );
                let dst_view = resources.get_or_create_image_view(
                    dst,
                    vk::ImageViewType::TYPE_2D,
                    dst_entry.vk_format,
                    dst_entry.aspect,
                    r.dst_mip,
                    1,
                    r.dst_layer + slice,
                    1,
                    vk::ComponentMapping::default(),
                );
                match (src_view, dst_view) {
                    (Ok(s), Ok(d)) => views.push((s, d)),
                    (Err(e), _) => {
                        warn_limited("source view", &e.to_string());
                        return None;
                    }
                    (_, Err(e)) => {
                        warn_limited("destination view", &e.to_string());
                        return None;
                    }
                }
            }
            planned.push(PlannedRegion { region: *r, views });
        }
        Some(DepthExtractPlan {
            pipeline,
            dst_fmt: dst_entry.vk_format,
            src_image: src_entry.image,
            dst_image: dst_entry.image,
            src_aspect: src_entry.aspect,
            dst_aspect: dst_entry.aspect,
            regions: planned,
        })
    }

    pub(crate) fn record_depth_extract(&self, cmd: vk::CommandBuffer, plan: &DepthExtractPlan) {
        let raw = &self.device.raw;
        let mut pre = Vec::with_capacity(plan.regions.len() * 2);
        for p in &plan.regions {
            let r = &p.region;
            pre.push(
                general_barrier(
                    plan.src_image,
                    subresource(plan.src_aspect, r.src_mip, r.src_layer, r.layer_count),
                )
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ),
            );
            pre.push(
                general_barrier(
                    plan.dst_image,
                    subresource(plan.dst_aspect, r.dst_mip, r.dst_layer, r.layer_count),
                )
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            );
        }
        let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre);
        unsafe { raw.cmd_pipeline_barrier2(cmd, &pre_dep) };

        let has_stencil = plan.dst_fmt == vk::Format::D32_SFLOAT_S8_UINT;
        for p in &plan.regions {
            let r = &p.region;
            let area = vk::Rect2D {
                offset: vk::Offset2D {
                    x: r.dst_offset[0] as i32,
                    y: r.dst_offset[1] as i32,
                },
                extent: vk::Extent2D {
                    width: r.extent[0],
                    height: r.extent[1],
                },
            };
            let vp = vk::Viewport {
                x: r.dst_offset[0] as f32,
                y: r.dst_offset[1] as f32,
                width: r.extent[0] as f32,
                height: r.extent[1] as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let push = DepthExtractPush {
                delta: [
                    r.src_offset[0] as i32 - r.dst_offset[0] as i32,
                    r.src_offset[1] as i32 - r.dst_offset[1] as i32,
                ],
            };
            for &(src_view, dst_view) in &p.views {
                let set = self.extract_ring.next_set();
                let img_info = vk::DescriptorImageInfo::default()
                    .image_view(src_view)
                    .image_layout(vk::ImageLayout::GENERAL);
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&img_info));
                let depth_att = vk::RenderingAttachmentInfo::default()
                    .image_view(dst_view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let stencil_att = vk::RenderingAttachmentInfo::default()
                    .image_view(dst_view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let mut render_info = vk::RenderingInfo::default()
                    .render_area(area)
                    .layer_count(1)
                    .depth_attachment(&depth_att);
                if has_stencil {
                    render_info = render_info.stencil_attachment(&stencil_att);
                }
                unsafe {
                    raw.update_descriptor_sets(std::slice::from_ref(&write), &[]);
                    raw.cmd_begin_rendering(cmd, &render_info);
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, plan.pipeline);
                    raw.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.extract_layout,
                        0,
                        std::slice::from_ref(&set),
                        &[],
                    );
                    raw.cmd_set_viewport(cmd, 0, std::slice::from_ref(&vp));
                    raw.cmd_set_scissor(cmd, 0, std::slice::from_ref(&area));
                    raw.cmd_push_constants(
                        cmd,
                        self.extract_layout,
                        vk::ShaderStageFlags::FRAGMENT,
                        0,
                        as_bytes(&push),
                    );
                    raw.cmd_draw(cmd, 3, 1, 0, 0);
                    raw.cmd_end_rendering(cmd);
                }
            }
        }

        let mut post = Vec::with_capacity(plan.regions.len() * 2);
        for p in &plan.regions {
            let r = &p.region;
            post.push(
                general_barrier(
                    plan.dst_image,
                    subresource(plan.dst_aspect, r.dst_mip, r.dst_layer, r.layer_count),
                )
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::ALL_GRAPHICS
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::SHADER_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::TRANSFER_READ
                        | vk::AccessFlags2::TRANSFER_WRITE,
                ),
            );
            post.push(
                general_barrier(
                    plan.src_image,
                    subresource(plan.src_aspect, r.src_mip, r.src_layer, r.layer_count),
                )
                .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            );
        }
        let post_dep = vk::DependencyInfo::default().image_memory_barriers(&post);
        unsafe { raw.cmd_pipeline_barrier2(cmd, &post_dep) };
        DEPTH_EXTRACT_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use larp_gpu_abi::{ResourceDesc, SampleDesc};

    use super::*;

    const D32: vk::Format = vk::Format::D32_SFLOAT;
    const D32S8: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
    const FB: [u32; 2] = [16384, 16384];

    fn entry(format: vk::Format, usage: vk::ImageUsageFlags) -> VkImageEntry {
        VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc: ResourceDesc {
                dimension: 3,
                width: 256,
                height: 128,
                depth_or_array_size: 4,
                mip_levels: 3,
                sample_desc: SampleDesc {
                    count: 1,
                    quality: 0,
                },
                ..ResourceDesc::default()
            },
            vk_format: format,
            aspect: vk_format_aspect(format),
            usage,
            mip_levels: 3,
            array_layers: 4,
            swapchain_owned: false,
            can_clear: false,
        }
    }

    fn src_entry(format: vk::Format) -> VkImageEntry {
        entry(
            format,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        )
    }

    fn dst_entry(format: vk::Format) -> VkImageEntry {
        entry(format, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
    }

    fn full() -> DepthExtractRegion {
        DepthExtractRegion {
            src_mip: 0,
            src_layer: 0,
            src_offset: [0, 0],
            dst_mip: 0,
            dst_layer: 0,
            dst_offset: [0, 0],
            extent: [256, 128],
            layer_count: 1,
        }
    }

    fn check(src: &VkImageEntry, dst: &VkImageEntry, regions: &[DepthExtractRegion]) -> bool {
        depth_extract_eligible(
            src,
            dst,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageAspectFlags::DEPTH,
            true,
            FB,
            regions,
        )
    }

    fn ok(regions: &[DepthExtractRegion]) -> bool {
        check(&src_entry(D32S8), &dst_entry(D32), regions)
    }

    #[test]
    fn accepts_both_directions_full_image() {
        assert!(check(&src_entry(D32S8), &dst_entry(D32), &[full()]));
        assert!(check(&src_entry(D32), &dst_entry(D32S8), &[full()]));
    }

    #[test]
    fn accepts_sub_rect_mip_and_layers() {
        let r = DepthExtractRegion {
            src_mip: 1,
            src_layer: 1,
            src_offset: [8, 4],
            dst_mip: 2,
            dst_layer: 2,
            dst_offset: [16, 8],
            extent: [32, 16],
            layer_count: 2,
        };
        assert!(ok(&[r]));
        assert!(ok(&[full(), r]));
    }

    #[test]
    fn rejects_compute_queue() {
        let (s, d) = (src_entry(D32S8), dst_entry(D32));
        let (a, b) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::DEPTH);
        assert!(!depth_extract_eligible(&s, &d, a, b, false, FB, &[full()]));
    }

    #[test]
    fn rejects_msaa_either_side() {
        let mut s = src_entry(D32S8);
        s.desc.sample_desc.count = 4;
        assert!(!check(&s, &dst_entry(D32), &[full()]));
        let mut d = dst_entry(D32);
        d.desc.sample_desc.count = 4;
        assert!(!check(&src_entry(D32S8), &d, &[full()]));
    }

    #[test]
    fn rejects_missing_usage() {
        let s = entry(D32S8, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        assert!(!check(&s, &dst_entry(D32), &[full()]));
        let d = entry(D32, vk::ImageUsageFlags::SAMPLED);
        assert!(!check(&src_entry(D32S8), &d, &[full()]));
    }

    #[test]
    fn rejects_non_2d_images() {
        let mut s = src_entry(D32S8);
        s.desc.dimension = 4;
        assert!(!check(&s, &dst_entry(D32), &[full()]));
        let mut d = dst_entry(D32);
        d.desc.dimension = 2;
        assert!(!check(&src_entry(D32S8), &d, &[full()]));
    }

    #[test]
    fn rejects_unsupported_format_pairs() {
        let d24 = vk::Format::D24_UNORM_S8_UINT;
        assert!(!check(&src_entry(d24), &dst_entry(D32), &[full()]));
        assert!(!check(&src_entry(D32S8), &dst_entry(d24), &[full()]));
        assert!(!check(&src_entry(D32), &dst_entry(D32), &[full()]));
        assert!(!check(&src_entry(D32S8), &dst_entry(D32S8), &[full()]));
    }

    #[test]
    fn rejects_non_depth_aspects() {
        let (s, d) = (src_entry(D32S8), dst_entry(D32));
        let (depth, stencil) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL);
        assert!(!depth_extract_eligible(
            &s,
            &d,
            stencil,
            depth,
            true,
            FB,
            &[full()]
        ));
        assert!(!depth_extract_eligible(
            &s,
            &d,
            depth,
            stencil,
            true,
            FB,
            &[full()]
        ));
        assert!(!depth_extract_eligible(
            &s,
            &d,
            depth | stencil,
            depth,
            true,
            FB,
            &[full()]
        ));
    }

    #[test]
    fn rejects_empty_and_degenerate_regions() {
        assert!(!ok(&[]));
        let mut r = full();
        r.extent[0] = 0;
        assert!(!ok(&[r]));
        let mut r = full();
        r.extent[1] = 0;
        assert!(!ok(&[r]));
        let mut r = full();
        r.layer_count = 0;
        assert!(!ok(&[r]));
    }

    #[test]
    fn rejects_out_of_range_mip_and_layer() {
        let mut r = full();
        r.src_mip = 3;
        assert!(!ok(&[r]));
        let mut r = full();
        r.dst_mip = 3;
        assert!(!ok(&[r]));
        let mut r = full();
        r.src_layer = 4;
        assert!(!ok(&[r]));
        let mut r = full();
        r.dst_layer = 3;
        r.layer_count = 2;
        assert!(!ok(&[r]));
        let mut r = full();
        r.src_layer = u32::MAX;
        r.layer_count = 2;
        assert!(!ok(&[r]));
    }

    #[test]
    fn rejects_offset_plus_extent_overflow() {
        let mut r = full();
        r.src_offset = [1, 0];
        assert!(!ok(&[r]));
        let mut r = full();
        r.dst_offset = [0, 1];
        assert!(!ok(&[r]));
        let mut r = full();
        r.src_offset = [u32::MAX, 0];
        assert!(!ok(&[r]));
        let mut r = full();
        r.dst_mip = 1;
        assert!(!ok(&[r]));
        assert!(!ok(&[full(), r]));
    }

    #[test]
    fn rejects_destination_beyond_framebuffer_limit() {
        let mut s = src_entry(D32S8);
        let mut d = dst_entry(D32);
        s.desc.width = 8192;
        d.desc.width = 8192;
        let mut r = full();
        r.extent = [8192, 128];
        let (a, b) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::DEPTH);
        assert!(depth_extract_eligible(
            &s,
            &d,
            a,
            b,
            true,
            [8192, 128],
            &[r]
        ));
        assert!(!depth_extract_eligible(
            &s,
            &d,
            a,
            b,
            true,
            [4096, 128],
            &[r]
        ));
        assert!(!depth_extract_eligible(
            &s,
            &d,
            a,
            b,
            true,
            [8192, 64],
            &[r]
        ));
    }

    fn layered(format: vk::Format, usage: vk::ImageUsageFlags) -> VkImageEntry {
        let mut e = entry(format, usage);
        e.array_layers = 4096;
        e.desc.depth_or_array_size = 4096;
        e
    }

    fn slices(layer_count: u32) -> DepthExtractRegion {
        DepthExtractRegion {
            layer_count,
            ..full()
        }
    }

    fn check_layered(regions: &[DepthExtractRegion]) -> bool {
        let s = layered(
            D32S8,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        );
        let d = layered(D32, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        check(&s, &d, regions)
    }

    #[test]
    fn slice_cap_boundaries() {
        let cap = MAX_EXTRACT_SLICES as u32;
        assert_eq!(cap, 1024);
        assert!(check_layered(&[slices(cap)]));
        assert!(!check_layered(&[slices(cap + 1)]));
        assert!(check_layered(&[slices(600), slices(cap - 600)]));
        assert!(!check_layered(&[slices(600), slices(425)]));
    }

    #[test]
    fn slice_cap_sum_cannot_wrap() {
        assert!(!total_slices_within_cap(&[
            slices(u32::MAX),
            slices(u32::MAX),
            slices(u32::MAX)
        ]));
    }

    #[test]
    fn rejects_offsets_beyond_i32_even_when_bounds_allow() {
        let mut s = src_entry(D32S8);
        let mut d = dst_entry(D32);
        s.desc.width = 1 << 33;
        s.desc.height = u32::MAX;
        d.desc.width = 1 << 33;
        d.desc.height = u32::MAX;
        let huge = [u32::MAX, u32::MAX];
        let (a, b) = (vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::DEPTH);
        let at = |src_offset: [u32; 2], dst_offset: [u32; 2]| {
            let r = DepthExtractRegion {
                src_offset,
                dst_offset,
                extent: [1, 1],
                ..full()
            };
            depth_extract_eligible(&s, &d, a, b, true, huge, &[r])
        };
        let max = i32::MAX as u32;
        assert!(at([max, max], [max, max]));
        assert!(!at([max + 1, 0], [0, 0]));
        assert!(!at([0, max + 1], [0, 0]));
        assert!(!at([0, 0], [max + 1, 0]));
        assert!(!at([0, 0], [0, max + 1]));
    }

    #[test]
    fn depth_extract_pair_is_exactly_the_two_orderings() {
        assert!(is_depth_extract_pair(D32S8, D32));
        assert!(is_depth_extract_pair(D32, D32S8));
        assert!(!is_depth_extract_pair(D32, D32));
        assert!(!is_depth_extract_pair(D32S8, D32S8));
        assert!(!is_depth_extract_pair(vk::Format::D24_UNORM_S8_UINT, D32));
    }

    #[test]
    fn whole_mips_covers_every_mip_with_clamped_extent() {
        let regions = DepthExtractRegion::whole_mips(256, 128, 4, 2);
        assert_eq!(regions.len(), 4);
        let extents: Vec<[u32; 2]> = regions.iter().map(|r| r.extent).collect();
        assert_eq!(extents, [[256, 128], [128, 64], [64, 32], [32, 16]]);
        for (mip, r) in regions.iter().enumerate() {
            assert_eq!((r.src_mip, r.dst_mip), (mip as u32, mip as u32));
            assert_eq!((r.src_layer, r.dst_layer, r.layer_count), (0, 0, 2));
            assert_eq!((r.src_offset, r.dst_offset), ([0, 0], [0, 0]));
        }
        let tail = DepthExtractRegion::whole_mips(1, 1, 3, 1);
        assert!(tail.iter().all(|r| r.extent == [1, 1]));
        assert!(DepthExtractRegion::whole_mips(8, 8, 0, 1).is_empty());
    }

    #[test]
    fn whole_mips_are_eligible_for_a_matching_pair() {
        let regions = DepthExtractRegion::whole_mips(256, 128, 3, 4);
        assert!(ok(&regions));
    }

    #[test]
    fn mip_extent_clamps_to_one_texel() {
        let e = src_entry(D32);
        assert_eq!(mip_extent(&e, 1), [128, 64]);
        assert_eq!(mip_extent(&e, 40), [1, 1]);
        assert_eq!(mip_extent(&e, 200), [1, 1]);
    }
}
