use std::ffi::c_void;

use ash::vk;

use super::pipeline_binary::{
    CAPTURE_DATA_BIT_KHR, KHR_PIPELINE_BINARY_NAME, PfnGetPipelineKeyKHR,
    PhysicalDevicePipelineBinaryPropertiesKHR, PipelineBinaryCaps, PipelineBinaryCreateInfoKHR,
    PipelineBinaryDataInfoKHR, PipelineBinaryDevice, PipelineBinaryFns,
    PipelineBinaryHandlesInfoKHR, PipelineBinaryKHR, PipelineBinaryKeyKHR, PipelineCreateInfoKHR,
    RESULT_ERROR_NOT_ENOUGH_SPACE_KHR, RESULT_PIPELINE_BINARY_MISSING_KHR,
    ReleaseCapturedPipelineDataInfoKHR, describe_result, hex_lower, query_global_key,
};
use super::{
    DescSizes, Eds3Caps, PipelineBinaryPlan, allow_dedicated_copy_queue, desc_buffer_status,
    desc_sizes_from_props, eds3_caps, gpl_lto_enabled, min_nonzero_limit, non_uab_view_limits,
    parse_default_on_env, parse_desc_buffer_env, parse_maint8_env, parse_pipeline_binary_env,
    pick_copy_queue, pipeline_binary_decision, smi_enabled,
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

#[test]
fn pipeline_binary_env_defaults_on() {
    for on in [None, Some(""), Some("1"), Some("on"), Some("TRUE")] {
        assert!(parse_pipeline_binary_env(on), "{on:?}");
    }
    for off in [Some("0"), Some("false"), Some("OFF"), Some(" no ")] {
        assert!(!parse_pipeline_binary_env(off), "{off:?}");
    }
}

fn pb_caps(internal_cache_control: bool, prefers_internal_cache: bool) -> PipelineBinaryCaps {
    PipelineBinaryCaps {
        internal_cache: true,
        internal_cache_control,
        prefers_internal_cache,
        precompiled_internal_cache: false,
        compressed_data: false,
    }
}

#[test]
fn pipeline_binary_decision_truth_table() {
    let ready = pb_caps(true, false);
    let full = PipelineBinaryPlan { enable: true, disable_internal_cache: true };
    let off = PipelineBinaryPlan::default();
    assert_eq!(pipeline_binary_decision(true, true, true, true, ready), full);
    for (env, ext, feature, maint5) in [
        (false, true, true, true),
        (true, false, true, true),
        (true, true, false, true),
        (true, true, true, false),
    ] {
        assert_eq!(
            pipeline_binary_decision(env, ext, feature, maint5, ready),
            off,
            "env={env} ext={ext} feature={feature} maint5={maint5}"
        );
    }
    assert_eq!(pipeline_binary_decision(true, true, true, true, pb_caps(true, true)), off);
    assert_eq!(pipeline_binary_decision(true, true, true, true, pb_caps(false, true)), off);
    assert_eq!(
        pipeline_binary_decision(true, true, true, true, pb_caps(false, false)),
        PipelineBinaryPlan { enable: true, disable_internal_cache: false }
    );
    for bits in 0u8..64 {
        let b = |i: u8| bits & (1 << i) != 0;
        let caps = pb_caps(b(4), b(5));
        let plan = pipeline_binary_decision(b(0), b(1), b(2), b(3), caps);
        assert_eq!(plan.enable, b(0) && b(1) && b(2) && b(3) && !b(5), "bits={bits:#08b}");
        assert!(
            !plan.disable_internal_cache || (plan.enable && caps.internal_cache_control),
            "VUID 09602 violated for bits={bits:#08b}"
        );
    }
}

#[test]
fn pipeline_binary_caps_map_every_property() {
    let mut props = PhysicalDevicePipelineBinaryPropertiesKHR::default();
    assert_eq!(PipelineBinaryCaps::from_props(&props), PipelineBinaryCaps::default());
    props.pipeline_binary_internal_cache = vk::TRUE;
    props.pipeline_binary_internal_cache_control = vk::TRUE;
    props.pipeline_binary_prefers_internal_cache = vk::TRUE;
    props.pipeline_binary_precompiled_internal_cache = vk::TRUE;
    props.pipeline_binary_compressed_data = vk::TRUE;
    assert_eq!(
        PipelineBinaryCaps::from_props(&props),
        PipelineBinaryCaps {
            internal_cache: true,
            internal_cache_control: true,
            prefers_internal_cache: true,
            precompiled_internal_cache: true,
            compressed_data: true,
        }
    );
}

unsafe extern "system" fn stub_create(
    _: vk::Device,
    _: *const PipelineBinaryCreateInfoKHR,
    _: *const c_void,
    _: *mut PipelineBinaryHandlesInfoKHR,
) -> vk::Result {
    vk::Result::ERROR_UNKNOWN
}

unsafe extern "system" fn stub_destroy(_: vk::Device, _: PipelineBinaryKHR, _: *const c_void) {}

unsafe extern "system" fn stub_data(
    _: vk::Device,
    _: *const PipelineBinaryDataInfoKHR,
    _: *mut PipelineBinaryKeyKHR,
    _: *mut usize,
    _: *mut c_void,
) -> vk::Result {
    vk::Result::ERROR_UNKNOWN
}

unsafe extern "system" fn stub_release(
    _: vk::Device,
    _: *const ReleaseCapturedPipelineDataInfoKHR,
    _: *const c_void,
) -> vk::Result {
    vk::Result::SUCCESS
}

unsafe extern "system" fn stub_key_global(
    _: vk::Device,
    info: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    if !info.is_null() {
        return vk::Result::ERROR_UNKNOWN;
    }
    let mut bytes = [0u8; 32];
    bytes[..4].copy_from_slice(&[0xde, 0xad, 0x0b, 0x01]);
    unsafe {
        (*key).key_size = 4;
        (*key).key = bytes;
    }
    vk::Result::SUCCESS
}

unsafe extern "system" fn stub_key_empty(
    _: vk::Device,
    _: *const PipelineCreateInfoKHR,
    _: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    vk::Result::SUCCESS
}

unsafe extern "system" fn stub_key_oversize(
    _: vk::Device,
    _: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    unsafe { (*key).key_size = 33 };
    vk::Result::SUCCESS
}

unsafe extern "system" fn stub_key_fail(
    _: vk::Device,
    _: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    unsafe { (*key).key_size = 8 };
    vk::Result::ERROR_OUT_OF_HOST_MEMORY
}

fn stub_fns(get_pipeline_key: PfnGetPipelineKeyKHR) -> PipelineBinaryFns {
    PipelineBinaryFns {
        create_pipeline_binaries: stub_create,
        destroy_pipeline_binary: stub_destroy,
        get_pipeline_key,
        get_pipeline_binary_data: stub_data,
        release_captured_pipeline_data: stub_release,
    }
}

#[test]
fn global_key_query_validates_size_and_formats_hex() {
    let dev = vk::Device::null();
    let fns = stub_fns(stub_key_global);
    let (global_key, global_key_size) = query_global_key(&fns, dev).expect("global key");
    assert_eq!(global_key_size, 4);
    let pb = PipelineBinaryDevice {
        fns,
        caps: PipelineBinaryCaps::default(),
        global_key,
        global_key_size,
        internal_cache_disabled: true,
    };
    assert_eq!(pb.global_key_bytes(), &[0xde, 0xad, 0x0b, 0x01]);
    assert_eq!(pb.global_key_hex(), "dead0b01");
    assert_eq!(hex_lower(&[0x00, 0x0f, 0xf0, 0xff]), "000ff0ff");
    assert_eq!(hex_lower(&[]), "");
    assert!(query_global_key(&stub_fns(stub_key_empty), dev).is_none());
    assert!(query_global_key(&stub_fns(stub_key_oversize), dev).is_none());
    assert!(query_global_key(&stub_fns(stub_key_fail), dev).is_none());
}

#[test]
fn pipeline_binary_result_codes_and_handles() {
    assert_eq!(RESULT_PIPELINE_BINARY_MISSING_KHR.as_raw(), 1_000_483_000);
    assert_eq!(RESULT_ERROR_NOT_ENOUGH_SPACE_KHR.as_raw(), -1_000_483_000);
    assert_eq!(
        describe_result(RESULT_PIPELINE_BINARY_MISSING_KHR),
        "PIPELINE_BINARY_MISSING_KHR"
    );
    assert_eq!(describe_result(RESULT_ERROR_NOT_ENOUGH_SPACE_KHR), "ERROR_NOT_ENOUGH_SPACE_KHR");
    assert_eq!(describe_result(vk::Result::SUCCESS), "SUCCESS");
    assert_eq!(PipelineBinaryKHR::NULL, PipelineBinaryKHR::default());
    assert_eq!(CAPTURE_DATA_BIT_KHR, 1 << 31);
    assert_eq!(KHR_PIPELINE_BINARY_NAME.to_bytes(), b"VK_KHR_pipeline_binary");
}
