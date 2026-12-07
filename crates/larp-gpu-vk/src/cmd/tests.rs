use ash::vk;
use larp_gpu_abi::{BarrierAccess, BarrierSync, ResourceState};

use super::{
    legacy_state_to_vk, map_access, map_sync, mask_for_queue, parse_indirect_direct_env,
    post_image_copy_barrier,
};

#[test]
fn indirect_argument_barriers_cover_draw_indirect_and_compute() {
    let sync = map_sync(BarrierSync::EXECUTE_INDIRECT.0, true, true);
    assert!(sync.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
    assert!(sync.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));

    let access = map_access(
        BarrierAccess::INDIRECT_ARGUMENT.0,
        BarrierSync::EXECUTE_INDIRECT.0,
        true,
    );
    assert!(access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
    assert!(access.contains(vk::AccessFlags2::SHADER_READ));

    let (leg_stage, leg_access, _) =
        legacy_state_to_vk(ResourceState::INDIRECT_ARGUMENT.0, false, true, true);
    assert!(leg_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
    assert!(leg_stage.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
    assert!(leg_access.contains(vk::AccessFlags2::INDIRECT_COMMAND_READ));
    assert!(leg_access.contains(vk::AccessFlags2::SHADER_READ));
}

#[test]
fn mask_for_queue_strips_non_transfer_stages_on_copy_queue() {
    let forbidden = vk::PipelineStageFlags2::ALL_GRAPHICS
        | vk::PipelineStageFlags2::COMPUTE_SHADER
        | vk::PipelineStageFlags2::DRAW_INDIRECT
        | vk::PipelineStageFlags2::VERTEX_SHADER
        | vk::PipelineStageFlags2::FRAGMENT_SHADER
        | vk::PipelineStageFlags2::RESOLVE
        | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
    let forbidden_access = vk::AccessFlags2::SHADER_READ
        | vk::AccessFlags2::SHADER_WRITE
        | vk::AccessFlags2::INDIRECT_COMMAND_READ
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;

    let (s, a) = mask_for_queue(forbidden, forbidden_access, true);
    assert_eq!(s, vk::PipelineStageFlags2::TRANSFER);
    assert_eq!(a, vk::AccessFlags2::NONE);

    let (s2, a2) = mask_for_queue(
        forbidden | vk::PipelineStageFlags2::COPY,
        forbidden_access | vk::AccessFlags2::TRANSFER_WRITE,
        true,
    );
    assert_eq!(s2, vk::PipelineStageFlags2::COPY);
    assert_eq!(a2, vk::AccessFlags2::TRANSFER_WRITE);

    let (s3, a3) = mask_for_queue(
        vk::PipelineStageFlags2::NONE,
        vk::AccessFlags2::TRANSFER_WRITE,
        true,
    );
    assert_eq!(s3, vk::PipelineStageFlags2::NONE);
    assert_eq!(a3, vk::AccessFlags2::NONE);

    let (s4, a4) = mask_for_queue(forbidden, forbidden_access, false);
    assert_eq!(s4, forbidden);
    assert_eq!(a4, forbidden_access);
}

#[test]
fn parse_indirect_direct_env_respects_defaults_and_falsy_values() {
    assert!(parse_indirect_direct_env(None));
    assert!(parse_indirect_direct_env(Some("")));
    assert!(parse_indirect_direct_env(Some("1")));
    assert!(parse_indirect_direct_env(Some("true")));
    assert!(parse_indirect_direct_env(Some("yes")));
    assert!(!parse_indirect_direct_env(Some("0")));
    assert!(!parse_indirect_direct_env(Some(" 0 ")));
    assert!(!parse_indirect_direct_env(Some("false")));
    assert!(!parse_indirect_direct_env(Some("FALSE")));
    assert!(!parse_indirect_direct_env(Some("off")));
    assert!(!parse_indirect_direct_env(Some("Off")));
    assert!(!parse_indirect_direct_env(Some("no")));
    assert!(!parse_indirect_direct_env(Some(" NO ")));
}

#[test]
fn post_image_copy_barrier_exposes_graphics_compute_and_depth_stencil() {
    let range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::DEPTH,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let gfx = post_image_copy_barrier(vk::Image::null(), range, false);
    assert_eq!(gfx.src_stage_mask, vk::PipelineStageFlags2::COPY);
    assert_eq!(gfx.src_access_mask, vk::AccessFlags2::TRANSFER_WRITE);
    assert!(gfx.dst_stage_mask.contains(vk::PipelineStageFlags2::ALL_GRAPHICS));
    assert!(gfx.dst_stage_mask.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
    assert!(gfx.dst_stage_mask.contains(vk::PipelineStageFlags2::TRANSFER));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::SHADER_READ));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::SHADER_WRITE));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ));
    assert!(gfx.dst_access_mask.contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE));

    let copy = post_image_copy_barrier(vk::Image::null(), range, true);
    assert_eq!(copy.dst_stage_mask, vk::PipelineStageFlags2::TRANSFER);
    assert_eq!(
        copy.dst_access_mask,
        vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE
    );
}
