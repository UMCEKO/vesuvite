use ash::vk;
use larp_gpu_abi::{BarrierAccess, BarrierSync, ResourceState};

use super::lifecycle::{UnsubmittedGfxTracker, eds3_updates};
use super::state::{Set0BindPlan, other_bind_point_after_plan, set0_bind_plan};
use crate::device::Eds3Caps;
use crate::pipeline::DynamicGraphicsState;
use super::{
    Set0Bind, is_maintenance8_depth_color_compatible, legacy_state_to_vk, legacy_uav_masks,
    map_access, map_sync, mask_for_queue, parse_indirect_direct_env, post_image_copy_barrier,
};

fn m8_both_ways(
    ds: vk::Format,
    ds_aspect: vk::ImageAspectFlags,
    color: vk::Format,
    expected: bool,
) {
    let c = vk::ImageAspectFlags::COLOR;
    assert_eq!(
        is_maintenance8_depth_color_compatible(ds, color, ds_aspect, c),
        expected,
        "{ds:?}/{ds_aspect:?} -> {color:?}"
    );
    assert_eq!(
        is_maintenance8_depth_color_compatible(color, ds, c, ds_aspect),
        expected,
        "{color:?} -> {ds:?}/{ds_aspect:?}"
    );
}

#[test]
fn legacy_uav_masks_cover_buffer_transition_readers() {
    for has_accel in [false, true] {
        let (src_stage, src_access, dst_stage, dst_access) = legacy_uav_masks(has_accel);
        for bit in [
            vk::AccessFlags2::INDEX_READ,
            vk::AccessFlags2::VERTEX_ATTRIBUTE_READ,
            vk::AccessFlags2::INDIRECT_COMMAND_READ,
            vk::AccessFlags2::TRANSFER_READ,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::AccessFlags2::SHADER_READ,
            vk::AccessFlags2::SHADER_WRITE,
        ] {
            assert!(dst_access.contains(bit), "dst_access missing {bit:?}");
        }
        assert!(src_access.contains(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE));
        assert!(dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT));
        let as_build = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        let as_read = vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
        let as_write = vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
        assert_eq!(src_stage.contains(as_build), has_accel);
        assert_eq!(dst_stage.contains(as_build), has_accel);
        assert_eq!(src_access.contains(as_write), has_accel);
        assert_eq!(dst_access.contains(as_read), has_accel);
        assert_eq!(dst_access.contains(as_write), has_accel);
        assert!(!src_access.contains(as_read));
    }
}

#[test]
fn readback_copy_before_maps_to_all_commands_then_copy() {
    assert_eq!(
        map_sync(BarrierSync::ALL.0, true, true),
        vk::PipelineStageFlags2::ALL_COMMANDS
    );
    assert_eq!(
        map_sync(BarrierSync::COPY.0, true, true),
        vk::PipelineStageFlags2::COPY
    );
    assert_eq!(
        map_access(BarrierAccess::COMMON.0, BarrierSync::ALL.0, true),
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
    );
}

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

#[test]
fn maintenance8_32bit_depth_formats_match_r32_colors() {
    let depth = vk::ImageAspectFlags::DEPTH;
    for ds in [
        vk::Format::D32_SFLOAT,
        vk::Format::X8_D24_UNORM_PACK32,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
    ] {
        for color in [vk::Format::R32_UINT, vk::Format::R32_SINT, vk::Format::R32_SFLOAT] {
            m8_both_ways(ds, depth, color, true);
        }
        m8_both_ways(ds, depth, vk::Format::R16_UINT, false);
        m8_both_ways(ds, depth, vk::Format::R8_UINT, false);
    }
}

#[test]
fn maintenance8_d16_depth_formats_match_r16_colors() {
    let depth = vk::ImageAspectFlags::DEPTH;
    for ds in [vk::Format::D16_UNORM, vk::Format::D16_UNORM_S8_UINT] {
        for color in [
            vk::Format::R16_UNORM,
            vk::Format::R16_SNORM,
            vk::Format::R16_UINT,
            vk::Format::R16_SINT,
            vk::Format::R16_SFLOAT,
        ] {
            m8_both_ways(ds, depth, color, true);
        }
        m8_both_ways(ds, depth, vk::Format::R16_USCALED, false);
        m8_both_ways(ds, depth, vk::Format::R16_SSCALED, false);
        m8_both_ways(ds, depth, vk::Format::R32_SFLOAT, false);
    }
}

#[test]
fn non_pixel_shading_sync_covers_vertex_input_geometry_and_compute() {
    for has_mesh in [false, true] {
        let non_pixel = map_sync(BarrierSync::NON_PIXEL_SHADING.0, has_mesh, true);
        let vertex_and_compute = map_sync(
            BarrierSync::VERTEX_SHADING.0 | BarrierSync::COMPUTE_SHADING.0,
            has_mesh,
            true,
        );
        assert!(non_pixel.contains(vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT));
        assert!(non_pixel.contains(vk::PipelineStageFlags2::GEOMETRY_SHADER));
        assert!(non_pixel.contains(vk::PipelineStageFlags2::VERTEX_SHADER));
        assert!(non_pixel.contains(vk::PipelineStageFlags2::COMPUTE_SHADER));
        assert!(non_pixel.contains(vertex_and_compute));
    }
}

#[test]
fn maintenance8_stencil_aspects_match_r8_colors() {
    let stencil = vk::ImageAspectFlags::STENCIL;
    for ds in [
        vk::Format::S8_UINT,
        vk::Format::D16_UNORM_S8_UINT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D32_SFLOAT_S8_UINT,
    ] {
        for color in [
            vk::Format::R8_UNORM,
            vk::Format::R8_SNORM,
            vk::Format::R8_UINT,
            vk::Format::R8_SINT,
        ] {
            m8_both_ways(ds, stencil, color, true);
        }
        m8_both_ways(ds, stencil, vk::Format::R16_UINT, false);
        m8_both_ways(ds, stencil, vk::Format::R32_UINT, false);
    }
}

#[test]
fn maintenance8_rejects_depth_to_depth_and_wrong_aspects() {
    let depth = vk::ImageAspectFlags::DEPTH;
    let stencil = vk::ImageAspectFlags::STENCIL;
    assert!(!is_maintenance8_depth_color_compatible(
        vk::Format::D32_SFLOAT,
        vk::Format::D32_SFLOAT_S8_UINT,
        depth,
        depth,
    ));
    assert!(!is_maintenance8_depth_color_compatible(
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::Format::D32_SFLOAT,
        depth,
        depth,
    ));
    m8_both_ways(vk::Format::D24_UNORM_S8_UINT, stencil, vk::Format::R32_UINT, false);
    m8_both_ways(vk::Format::D24_UNORM_S8_UINT, depth, vk::Format::R8_UINT, false);
    m8_both_ways(vk::Format::D16_UNORM, stencil, vk::Format::R8_UINT, false);
}

fn plan(bind_buffers: bool, set_offsets_or_sets: bool) -> Set0BindPlan {
    Set0BindPlan {
        bind_buffers,
        set_offsets_or_sets,
    }
}

#[test]
fn set0_bind_plan_table() {
    use ash::vk::{DescriptorSet, Handle as _};
    let set = Set0Bind::Set(DescriptorSet::from_raw(7));
    let other_set = Set0Bind::Set(DescriptorSet::from_raw(8));
    let (r0, r1) = (Set0Bind::Region(0), Set0Bind::Region(1));
    let u = Set0Bind::Unbound;
    // (bound, want, buffers_bound, force, expected)
    let rows = [
        // first descbuf bind binds buffers and sets offsets
        (u, r0, false, false, plan(true, true)),
        // same region with buffers bound is a no-op
        (r0, r0, true, false, plan(false, false)),
        // a different region only sets offsets
        (r0, r1, true, false, plan(false, true)),
        // after an invalidate (Unbound, buffers cleared) everything re-binds
        (u, r0, false, false, plan(true, true)),
        // the other bind point sees Unbound with buffers still bound: offsets only
        (u, r0, true, false, plan(false, true)),
        // force always sets offsets, never re-binds bound buffers
        (r0, r0, true, true, plan(false, true)),
        // classic never binds buffers
        (u, set, false, false, plan(false, true)),
        (set, set, false, false, plan(false, false)),
        (set, other_set, false, false, plan(false, true)),
        (set, set, false, true, plan(false, true)),
        // an Unbound want has nothing to bind
        (u, u, false, true, plan(false, false)),
    ];
    for (bound, want, buffers_bound, force, expected) in rows {
        assert_eq!(
            set0_bind_plan(bound, want, buffers_bound, force),
            expected,
            "bound={bound:?} want={want:?} buffers_bound={buffers_bound} force={force}"
        );
    }
}

#[test]
fn set0_bind_plan_buffer_bind_resets_other_bind_point() {
    let r0 = Set0Bind::Region(0);
    let p = set0_bind_plan(Set0Bind::Unbound, r0, false, false);
    assert!(p.bind_buffers && p.set_offsets_or_sets);
    assert_eq!(other_bind_point_after_plan(p, r0), Set0Bind::Unbound);
    // the other bind point then re-sets its offsets without re-binding buffers
    let q = set0_bind_plan(Set0Bind::Unbound, r0, true, false);
    assert_eq!(q, plan(false, true));
    // without a buffer bind the other bind point keeps its state
    assert_eq!(other_bind_point_after_plan(q, r0), r0);
}

const EDS3_NONE: Eds3Caps = Eds3Caps { depth_clip: false, polygon_mode: false };
const EDS3_BOTH: Eds3Caps = Eds3Caps { depth_clip: true, polygon_mode: true };
const EDS3_POLY_ONLY: Eds3Caps = Eds3Caps { depth_clip: false, polygon_mode: true };

fn dyn_state(depth_clip_enable: bool, polygon_mode: vk::PolygonMode) -> DynamicGraphicsState {
    DynamicGraphicsState { depth_clip_enable, polygon_mode, ..DynamicGraphicsState::default() }
}

#[test]
fn eds3_updates_caps_off_never_emit() {
    let a = dyn_state(true, vk::PolygonMode::FILL);
    let b = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(eds3_updates(None, &b, EDS3_NONE), (None, None));
    assert_eq!(eds3_updates(Some(&a), &b, EDS3_NONE), (None, None));
}

#[test]
fn eds3_updates_first_state_emits_both() {
    let next = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(
        eds3_updates(None, &next, EDS3_BOTH),
        (Some(false), Some(vk::PolygonMode::LINE))
    );
}

#[test]
fn eds3_updates_unchanged_emits_nothing() {
    let s = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(eds3_updates(Some(&s), &s, EDS3_BOTH), (None, None));
}

#[test]
fn eds3_updates_only_depth_clip_changed() {
    let prev = dyn_state(true, vk::PolygonMode::FILL);
    let next = dyn_state(false, vk::PolygonMode::FILL);
    assert_eq!(eds3_updates(Some(&prev), &next, EDS3_BOTH), (Some(false), None));
}

#[test]
fn eds3_updates_only_polygon_mode_changed() {
    let prev = dyn_state(true, vk::PolygonMode::FILL);
    let next = dyn_state(true, vk::PolygonMode::LINE);
    assert_eq!(
        eds3_updates(Some(&prev), &next, EDS3_BOTH),
        (None, Some(vk::PolygonMode::LINE))
    );
}

#[test]
fn eds3_updates_partial_cap_never_emits_depth_clip() {
    let prev = dyn_state(true, vk::PolygonMode::FILL);
    let next = dyn_state(false, vk::PolygonMode::LINE);
    assert_eq!(
        eds3_updates(None, &next, EDS3_POLY_ONLY),
        (None, Some(vk::PolygonMode::LINE))
    );
    assert_eq!(
        eds3_updates(Some(&prev), &next, EDS3_POLY_ONLY),
        (None, Some(vk::PolygonMode::LINE))
    );
    let clip_only_change = dyn_state(false, vk::PolygonMode::FILL);
    assert_eq!(eds3_updates(Some(&prev), &clip_only_change, EDS3_POLY_ONLY), (None, None));
}

#[test]
fn unsubmitted_gfx_tracker_empty_is_max() {
    let t = UnsubmittedGfxTracker::new();
    assert_eq!(t.safe_gen(), u64::MAX);
}

#[test]
fn unsubmitted_gfx_tracker_pre_swap_list_holds_swap_gen() {
    let swap_gen = 2;
    let mut t = UnsubmittedGfxTracker::new();
    t.begin((7, 1), 1);
    t.begin((8, 1), 2);
    assert_eq!(t.safe_gen(), 1);
    assert!(t.safe_gen() < swap_gen);
    t.remove((7, 1));
    assert_eq!(t.safe_gen(), 2);
    assert!(swap_gen <= t.safe_gen());
    t.remove((8, 1));
    assert_eq!(t.safe_gen(), u64::MAX);
}

#[test]
fn unsubmitted_gfx_tracker_rebegin_updates_generation() {
    let mut t = UnsubmittedGfxTracker::new();
    t.begin((3, 1), 1);
    t.begin((4, 1), 5);
    assert_eq!(t.safe_gen(), 1);
    t.begin((3, 1), 6);
    assert_eq!(t.safe_gen(), 5);
    t.remove((99, 1));
    assert_eq!(t.safe_gen(), 5);
}

#[test]
fn unsubmitted_gfx_tracker_stale_generation_cannot_remove_reused_slot() {
    let mut t = UnsubmittedGfxTracker::new();
    t.begin((5, 1), 1);
    t.begin((5, 2), 2);
    t.remove((5, 1));
    assert_eq!(t.safe_gen(), 2);
    t.remove((5, 2));
    assert_eq!(t.safe_gen(), u64::MAX);
}
