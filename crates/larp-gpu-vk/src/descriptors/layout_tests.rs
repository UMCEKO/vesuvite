use super::layouts::{
    check_embedded_sampler_limits, set0_binding_flags, set0_layout_flags,
    static_sampler_layout_flags, unique_sampler_count,
};
use super::*;

fn key(n: u32) -> SamplerKey {
    SamplerKey {
        filter: n,
        address_u: 0,
        address_v: 0,
        address_w: 0,
        mip_lod_bias: 0,
        max_anisotropy: 1,
        comparison_func: 0,
        border_color: [0; 4],
        min_lod: 0,
        max_lod: 0,
    }
}

#[test]
fn static_sampler_layout_flags_embed_only_in_descbuf_mode() {
    assert_eq!(
        static_sampler_layout_flags(false),
        vk::DescriptorSetLayoutCreateFlags::empty()
    );
    let flags = static_sampler_layout_flags(true);
    assert!(flags.contains(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT));
    assert!(flags.contains(vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT));
    assert!(!flags.contains(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL));
}

#[test]
fn set0_layout_flags_never_mix_descbuf_with_update_after_bind_pool() {
    assert_eq!(
        set0_layout_flags(false),
        vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL
    );
    assert_eq!(
        set0_layout_flags(true),
        vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
    );
}

#[test]
fn set0_binding_flags_descbuf_never_has_uab_or_unused_while_pending() {
    for update_unused_ok in [false, true] {
        let flags = set0_binding_flags(true, update_unused_ok);
        assert_eq!(flags, vk::DescriptorBindingFlags::PARTIALLY_BOUND);
        assert!(!flags.contains(vk::DescriptorBindingFlags::UPDATE_AFTER_BIND));
        assert!(!flags.contains(vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING));
    }
}

#[test]
fn set0_binding_flags_classic_matches_historical_layout() {
    assert_eq!(
        set0_binding_flags(false, false),
        vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::PARTIALLY_BOUND
    );
    assert_eq!(
        set0_binding_flags(false, true),
        vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING
    );
}

#[test]
fn unique_sampler_count_dedups_across_cached_keys_and_new_key() {
    let a = vec![(0, key(1)), (1, key(2))];
    let b = vec![(0, key(2)), (3, key(3))];
    let new = vec![(0, key(3)), (1, key(4)), (2, key(1))];
    assert_eq!(unique_sampler_count([], &new), 3);
    assert_eq!(unique_sampler_count([&a, &b], &[]), 3);
    assert_eq!(unique_sampler_count([&a, &b], &new), 4);
}

#[test]
fn embedded_sampler_limits_reject_overflow_and_accept_the_boundary() {
    assert!(check_embedded_sampler_limits(4000, 2, 4000, 32).is_ok());
    assert!(check_embedded_sampler_limits(4001, 2, 4000, 32).is_err());
    assert!(check_embedded_sampler_limits(1, 32, 4000, 32).is_ok());
    assert!(check_embedded_sampler_limits(1, 33, 4000, 32).is_err());
    let err = check_embedded_sampler_limits(5, 1, 4, 32).unwrap_err();
    assert!(err.contains("maxEmbeddedImmutableSamplers"), "{err}");
}
