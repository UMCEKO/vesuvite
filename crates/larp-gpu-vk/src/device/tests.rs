use ash::vk;

use super::{allow_dedicated_copy_queue, parse_maint8_env, pick_copy_queue};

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
