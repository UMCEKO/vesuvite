use ash::vk;

use super::{
    DescSizes, Eds3Caps, allow_dedicated_copy_queue, desc_buffer_status, desc_sizes_from_props,
    eds3_caps, gpl_lto_enabled, min_nonzero_limit, non_uab_view_limits, parse_default_on_env,
    parse_desc_buffer_env, parse_maint8_env, pick_copy_queue, smi_enabled,
};

fn eds3_feats(
    depth_clip: bool,
    polygon_mode: bool,
) -> vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static> {
    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
        .extended_dynamic_state3_depth_clip_enable(depth_clip)
        .extended_dynamic_state3_polygon_mode(polygon_mode)
}

#[test]
fn default_on_env_truth_table() {
    for on in [None, Some(""), Some("1"), Some("true"), Some("yes")] {
        assert!(parse_default_on_env(on), "{on:?}");
    }
    for off in [Some("0"), Some("false"), Some("FALSE"), Some(" off "), Some("No")] {
        assert!(!parse_default_on_env(off), "{off:?}");
    }
}

#[test]
fn eds3_caps_truth_table() {
    let both = Eds3Caps { depth_clip: true, polygon_mode: true };
    let poly = Eds3Caps { depth_clip: false, polygon_mode: true };
    assert_eq!(eds3_caps(true, &eds3_feats(true, true), true, true), both);
    assert_eq!(eds3_caps(true, &eds3_feats(false, true), true, true), poly);
    assert_eq!(
        eds3_caps(true, &eds3_feats(true, false), true, true),
        Eds3Caps { depth_clip: true, polygon_mode: false }
    );
    assert_eq!(eds3_caps(true, &eds3_feats(true, true), false, true), poly);
    assert_eq!(
        eds3_caps(false, &eds3_feats(true, true), true, true),
        Eds3Caps::default()
    );
    assert_eq!(
        eds3_caps(true, &eds3_feats(true, true), true, false),
        Eds3Caps::default()
    );
    assert_eq!(
        eds3_caps(true, &eds3_feats(false, false), true, true),
        Eds3Caps::default()
    );
    assert!(both.any() && poly.any() && !Eds3Caps::default().any());
}

#[test]
fn smi_enabled_requires_every_condition() {
    assert!(smi_enabled(true, true, true, true));
    assert!(!smi_enabled(false, true, true, true));
    assert!(!smi_enabled(true, false, true, true));
    assert!(!smi_enabled(true, true, false, true));
    assert!(!smi_enabled(true, true, true, false));
}

#[test]
fn gpl_lto_requires_gpl_feature_and_env() {
    assert!(gpl_lto_enabled(true, true));
    assert!(!gpl_lto_enabled(false, true));
    assert!(!gpl_lto_enabled(true, false));
    assert!(!gpl_lto_enabled(false, false));
}

fn make_family(flags: vk::QueueFlags, queue_count: u32) -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties::default()
        .queue_flags(flags)
        .queue_count(queue_count)
}

#[test]
fn maint8_env_defaults_on_and_honors_opt_out() {
    assert!(parse_maint8_env(None));
    assert!(parse_maint8_env(Some("")));
    assert!(parse_maint8_env(Some("1")));
    assert!(parse_maint8_env(Some(" 1 ")));
    assert!(parse_maint8_env(Some("true")));
    assert!(parse_maint8_env(Some("TRUE")));
    assert!(parse_maint8_env(Some("on")));
    assert!(parse_maint8_env(Some("yes")));
    assert!(!parse_maint8_env(Some("0")));
    assert!(!parse_maint8_env(Some(" 0 ")));
    assert!(!parse_maint8_env(Some("false")));
    assert!(!parse_maint8_env(Some("FALSE")));
    assert!(!parse_maint8_env(Some("off")));
    assert!(!parse_maint8_env(Some("OFF")));
    assert!(!parse_maint8_env(Some("no")));
    assert!(!parse_maint8_env(Some("NO")));
}

#[test]
fn desc_buffer_env_defaults_off_and_requires_opt_in() {
    assert!(!parse_desc_buffer_env(None));
    assert!(!parse_desc_buffer_env(Some("")));
    assert!(!parse_desc_buffer_env(Some("0")));
    assert!(!parse_desc_buffer_env(Some("false")));
    assert!(!parse_desc_buffer_env(Some("off")));
    assert!(!parse_desc_buffer_env(Some("no")));
    assert!(!parse_desc_buffer_env(Some("2")));
    assert!(!parse_desc_buffer_env(Some("enable")));
    assert!(parse_desc_buffer_env(Some("1")));
    assert!(parse_desc_buffer_env(Some(" 1 ")));
    assert!(parse_desc_buffer_env(Some("true")));
    assert!(parse_desc_buffer_env(Some("TRUE")));
    assert!(parse_desc_buffer_env(Some("On")));
    assert!(parse_desc_buffer_env(Some("yes")));
    assert!(parse_desc_buffer_env(Some("YES")));
}

fn distinct_props() -> vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static> {
    vk::PhysicalDeviceDescriptorBufferPropertiesEXT {
        sampler_descriptor_size: 4,
        sampled_image_descriptor_size: 8,
        storage_image_descriptor_size: 12,
        uniform_texel_buffer_descriptor_size: 16,
        robust_uniform_texel_buffer_descriptor_size: 17,
        storage_texel_buffer_descriptor_size: 20,
        robust_storage_texel_buffer_descriptor_size: 21,
        storage_buffer_descriptor_size: 24,
        robust_storage_buffer_descriptor_size: 25,
        acceleration_structure_descriptor_size: 32,
        ..Default::default()
    }
}

#[test]
fn desc_sizes_use_plain_sizes_without_robust_access() {
    let sizes = desc_sizes_from_props(&distinct_props(), false);
    assert_eq!(
        sizes,
        DescSizes {
            sampler: 4,
            sampled_image: 8,
            storage_image: 12,
            uniform_texel: 16,
            storage_texel: 20,
            storage_buffer: 24,
            accel: 32,
        }
    );
}

#[test]
fn desc_sizes_use_robust_sizes_only_with_robust_access() {
    let sizes = desc_sizes_from_props(&distinct_props(), true);
    assert_eq!(
        sizes,
        DescSizes {
            sampler: 4,
            sampled_image: 8,
            storage_image: 12,
            uniform_texel: 17,
            storage_texel: 21,
            storage_buffer: 25,
            accel: 32,
        }
    );
}

#[test]
fn min_nonzero_limit_ignores_unreported_limits() {
    assert_eq!(min_nonzero_limit(100, &[0, 50, 70]), 50);
    assert_eq!(min_nonzero_limit(0, &[40, 0]), 40);
    assert_eq!(min_nonzero_limit(30, &[0, 0]), 30);
    assert_eq!(min_nonzero_limit(0, &[0]), 0);
}

#[test]
fn non_uab_view_limits_take_per_stage_or_per_set_minimum() {
    let limits = vk::PhysicalDeviceLimits {
        max_per_stage_descriptor_sampled_images: 1_000,
        max_descriptor_set_sampled_images: 600,
        max_per_stage_descriptor_storage_images: 400,
        max_descriptor_set_storage_images: 900,
        max_per_stage_descriptor_storage_buffers: 70,
        max_descriptor_set_storage_buffers: 80,
        ..Default::default()
    };
    assert_eq!(non_uab_view_limits(&limits), [300, 200, 70]);
}

#[test]
fn desc_buffer_status_names_the_reason() {
    assert_eq!(desc_buffer_status(true, true, true), "on");
    assert!(desc_buffer_status(false, true, true).starts_with("off("));
    assert!(desc_buffer_status(true, false, false).contains("missing"));
    assert!(desc_buffer_status(true, true, false).contains("feature"));
}

#[test]
fn copy_queue_prefers_pure_transfer_and_gates_off_amd_and_env() {
    let gfx = vk::QueueFlags::GRAPHICS
        | vk::QueueFlags::COMPUTE
        | vk::QueueFlags::TRANSFER
        | vk::QueueFlags::SPARSE_BINDING;
    let compute_xfer = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let pure_xfer = vk::QueueFlags::TRANSFER;
    let pure_xfer_sparse = vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING;

    let nvidia_like = [
        make_family(gfx, 16),
        make_family(compute_xfer, 8),
        make_family(pure_xfer, 1),
        make_family(pure_xfer_sparse, 2),
    ];
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, None), (3, 0));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("1")), (3, 0));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, true, None), (0, 2));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, true, Some("1")), (0, 2));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("0")), (0, 2));
    assert_eq!(
        pick_copy_queue(&nvidia_like, 0, false, Some("false")),
        (0, 2)
    );
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("OFF")), (0, 2));

    let no_sparse_pure = [
        make_family(gfx, 4),
        make_family(compute_xfer, 4),
        make_family(pure_xfer, 2),
    ];
    assert_eq!(pick_copy_queue(&no_sparse_pure, 0, false, None), (2, 0));

    let compute_fallback = [make_family(gfx, 4), make_family(compute_xfer, 4)];
    assert_eq!(pick_copy_queue(&compute_fallback, 0, false, None), (1, 0));

    let single_family = [make_family(gfx, 2)];
    assert_eq!(pick_copy_queue(&single_family, 0, false, None), (0, 1));
    let single_queue = [make_family(gfx, 1)];
    assert_eq!(pick_copy_queue(&single_queue, 0, false, None), (0, 0));

    let optical_and_video = [
        make_family(gfx, 4),
        make_family(pure_xfer_sparse | vk::QueueFlags::OPTICAL_FLOW_NV, 1),
        make_family(pure_xfer | vk::QueueFlags::VIDEO_DECODE_KHR, 1),
        make_family(compute_xfer | vk::QueueFlags::VIDEO_ENCODE_KHR, 1),
        make_family(pure_xfer, 2),
    ];
    assert_eq!(pick_copy_queue(&optical_and_video, 0, false, None), (4, 0));

    let only_special_transfer = [
        make_family(gfx, 4),
        make_family(pure_xfer | vk::QueueFlags::OPTICAL_FLOW_NV, 1),
        make_family(pure_xfer | vk::QueueFlags::VIDEO_DECODE_KHR, 1),
        make_family(pure_xfer | vk::QueueFlags::VIDEO_ENCODE_KHR, 1),
    ];
    assert_eq!(
        pick_copy_queue(&only_special_transfer, 0, false, None),
        (0, 2)
    );

    assert!(allow_dedicated_copy_queue(false, None));
    assert!(!allow_dedicated_copy_queue(true, None));
    assert!(!allow_dedicated_copy_queue(false, Some("no")));
}
