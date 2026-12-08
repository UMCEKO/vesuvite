use ash::vk;
use larp_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL,
};

use super::descbuf::{Shadow, copy_into, encode_into};
use super::geometry::{
    RegionLimits, SET0_BINDINGS, Set0Geometry, plan_region_count, set0_desc_sizes,
    set0_descriptor_type,
};
use super::raw::Set0Copy;
use crate::device::DescSizes;

const TIB: u64 = 1 << 40;

fn packed(
    desc_size: [u64; SET0_BINDINGS],
    count: [u32; SET0_BINDINGS],
    align: u64,
) -> Set0Geometry {
    let mut offset = [0u64; SET0_BINDINGS];
    let mut end = 0u64;
    for b in 0..SET0_BINDINGS {
        offset[b] = end;
        end += desc_size[b] * u64::from(count[b]);
    }
    Set0Geometry::new(offset, desc_size, count, end, align)
}

fn limits(align: u64, range: u64, space: u64) -> RegionLimits {
    RegionLimits {
        offset_alignment: align,
        max_resource_range: range,
        max_sampler_range: range,
        resource_space: space,
        sampler_space: space,
        combined_space: space,
    }
}

// RTX 4090 / NV 620.85.02: 524,288 view slots, 2048 samplers, sizes from vulkaninfo.
fn geom_4090() -> Set0Geometry {
    let v = 524_288;
    packed([4, 4, 16, 16, 4, 8, 16], [v, v, v, v, 2048, v, v], 0x40)
}

// RADV / Mesa 26.3.1: 2M view slots, 2048 samplers, sizes from vulkaninfo.
fn geom_radv() -> Set0Geometry {
    let v = 1 << 21;
    packed([64, 32, 16, 16, 16, 16, 16], [v, v, v, v, 2048, v, v], 4)
}

// Driver-chosen offsets, deliberately out of binding order and with gaps.
fn scattered() -> Set0Geometry {
    let offset = [128, 0, 192, 320, 400, 256, 64];
    let size = [4, 8, 16, 16, 4, 8, 16];
    Set0Geometry::new(offset, size, [4; SET0_BINDINGS], 420, 0x40)
}

#[test]
fn stride_aligns_layout_size_to_offset_alignment() {
    let g = |layout, align| Set0Geometry::new([0; 7], [4; 7], [1; 7], layout, align).stride;
    assert_eq!(g(100, 0x40), 128);
    assert_eq!(g(128, 0x40), 128);
    assert_eq!(g(129, 0x40), 192);
    assert_eq!(g(100, 4), 100);
    assert_eq!(g(101, 4), 104);
    assert_eq!(geom_4090().layout_size, 33_562_624);
    assert_eq!(geom_4090().stride, 33_562_624);
    assert_eq!(scattered().stride, 448);
}

#[test]
#[should_panic(expected = "exceeds layout size")]
fn geometry_rejects_binding_past_layout_size() {
    let mut offset = [0u64; SET0_BINDINGS];
    offset[BIND_TLAS as usize] = 100;
    Set0Geometry::new(offset, [4; 7], [2; 7], 104, 4);
}

#[test]
fn slot_range_in_and_out_of_bounds() {
    let g = scattered();
    let b = BIND_STORAGE_BUFFER;
    assert_eq!(g.slot_range(b, 0, 1), Some(192..208));
    assert_eq!(g.slot_range(b, 1, 2), Some(208..240));
    assert_eq!(g.slot_range(b, 3, 1), Some(240..256));
    assert_eq!(g.slot_range(b, 4, 0), Some(256..256));
    assert_eq!(g.slot_range(BIND_STORAGE_IMAGE, 0, 4), Some(0..32));
    assert_eq!(g.slot_range(b, 4, 1), None);
    assert_eq!(g.slot_range(b, 2, 3), None);
    assert_eq!(g.slot_range(b, u32::MAX, 2), None);
    assert_eq!(g.slot_range(SET0_BINDINGS as u32, 0, 1), None);
}

#[test]
fn region_offsets_keep_descriptor_buffer_alignment() {
    for (layout, align) in [(420u64, 0x40u64), (101, 4), (33_562_625, 0x40)] {
        let g = Set0Geometry::new([0; 7], [1; 7], [1; 7], layout, align);
        for i in 0..4 {
            assert_eq!(g.region_offset(i), u64::from(i) * g.stride);
            assert_eq!(g.region_offset(i) % align, 0, "08061 at region {i}");
            assert!(g.region_offset(i) + layout <= g.region_offset(i + 1));
        }
    }
}

#[test]
fn plan_region_count_on_real_driver_limits() {
    assert_eq!(
        plan_region_count(&geom_4090(), 3, &limits(0x40, TIB, TIB)),
        Ok(3)
    );
    assert_eq!(
        plan_region_count(&geom_4090(), 1, &limits(0x40, TIB, TIB)),
        Ok(1)
    );
    let radv = limits(4, 0xffff_ffff, 0xffff_fffc);
    assert_eq!(geom_radv().stride, 335_577_088);
    assert_eq!(plan_region_count(&geom_radv(), 3, &radv), Ok(3));
    assert_eq!(plan_region_count(&geom_radv(), 13, &radv), Ok(12));
}

#[test]
fn plan_region_count_clamps_to_small_address_space() {
    let g = geom_4090();
    assert_eq!(
        plan_region_count(&g, 3, &limits(0x40, TIB, 2 * g.stride - 1)),
        Ok(1)
    );
    let mut lim = limits(0x40, TIB, TIB);
    lim.sampler_space = g.stride;
    assert_eq!(plan_region_count(&g, 3, &lim), Ok(1));
}

#[test]
fn plan_region_count_clamps_to_max_ranges_from_buffer_start() {
    let g = scattered();
    let mut lim = limits(0x40, TIB, TIB);
    lim.max_sampler_range = g.stride + 416;
    assert_eq!(plan_region_count(&g, 3, &lim), Ok(2));
    lim.max_sampler_range = g.stride + 415;
    assert_eq!(plan_region_count(&g, 3, &lim), Ok(1));
    let mut lim = limits(0x40, TIB, TIB);
    lim.max_resource_range = 2 * g.stride + 384;
    assert_eq!(plan_region_count(&g, 3, &lim), Ok(3));
    lim.max_resource_range = 2 * g.stride + 383;
    assert_eq!(plan_region_count(&g, 3, &lim), Ok(2));
}

#[test]
fn plan_region_count_errors_when_nothing_fits() {
    let g = geom_4090();
    let err = plan_region_count(&g, 3, &limits(0x40, TIB, g.stride - 1)).unwrap_err();
    assert!(err.contains("address space"), "{err}");
    let mut lim = limits(0x40, TIB, TIB);
    lim.max_resource_range = g.layout_size - 1;
    assert!(plan_region_count(&g, 3, &lim).is_err());
    let mut lim = limits(0x40, TIB, TIB);
    lim.max_sampler_range = 4 * 524_288 * 4;
    assert!(plan_region_count(&g, 3, &lim).is_err());
    assert!(plan_region_count(&g, 0, &limits(0x40, TIB, TIB)).is_err());
}

#[test]
fn set0_types_mirror_classic_layout() {
    let classic = [
        (BIND_SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE),
        (BIND_STORAGE_IMAGE, vk::DescriptorType::STORAGE_IMAGE),
        (BIND_STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER),
        (BIND_UNIFORM_TEXEL, vk::DescriptorType::UNIFORM_TEXEL_BUFFER),
        (BIND_SAMPLER_HEAP, vk::DescriptorType::SAMPLER),
        (BIND_TLAS, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR),
        (BIND_STORAGE_TEXEL, vk::DescriptorType::STORAGE_TEXEL_BUFFER),
    ];
    for (binding, ty) in classic {
        assert_eq!(set0_descriptor_type(binding, true), Some(ty));
    }
    assert_eq!(
        set0_descriptor_type(BIND_TLAS, false),
        Some(vk::DescriptorType::STORAGE_BUFFER)
    );
    assert_eq!(set0_descriptor_type(SET0_BINDINGS as u32, true), None);
}

#[test]
fn set0_desc_sizes_follow_binding_types() {
    let sizes = DescSizes {
        sampler: 1,
        sampled_image: 2,
        storage_image: 3,
        uniform_texel: 4,
        storage_texel: 5,
        storage_buffer: 6,
        accel: 7,
    };
    assert_eq!(set0_desc_sizes(&sizes, true), [2, 3, 6, 4, 1, 7, 5]);
    assert_eq!(set0_desc_sizes(&sizes, false), [2, 3, 6, 4, 1, 6, 5]);
}

#[test]
fn encode_into_lands_bytes_at_queried_offsets() {
    let g = scattered();
    let shadow = Shadow::zeroed(g.stride as usize);
    let mut expected = vec![0u8; g.stride as usize];
    for binding in 0..SET0_BINDINGS as u32 {
        let b = binding as usize;
        let elem = (binding + 1) % 4;
        let tag = 0x10 + binding as u8;
        let mut seen = 0;
        let range = unsafe {
            encode_into(&shadow, &g, binding, elem, |slot| {
                seen = slot.len();
                slot.fill(tag);
            })
        }
        .unwrap();
        let start = (g.binding_offset[b] + u64::from(elem) * g.desc_size[b]) as usize;
        assert_eq!(range, start..start + g.desc_size[b] as usize);
        assert_eq!(seen as u64, g.desc_size[b]);
        expected[range].fill(tag);
    }
    assert_eq!(shadow.to_vec(), expected);
    let mut called = false;
    assert_eq!(
        unsafe { encode_into(&shadow, &g, BIND_SAMPLED_IMAGE, 4, |_| called = true) },
        None
    );
    assert!(!called);
    assert_eq!(shadow.to_vec(), expected);
}

fn fill_elems(shadow: &Shadow, g: &Set0Geometry, binding: u32) -> Vec<Vec<u8>> {
    (0..g.count[binding as usize])
        .map(|e| {
            let tag = 0xA0 + e as u8;
            unsafe { encode_into(shadow, g, binding, e, |s| s.fill(tag)) }.unwrap();
            vec![tag; g.desc_size[binding as usize] as usize]
        })
        .collect()
}

// Reference: classic copy_descriptors_simple issues one copy per element, backwards when dst > src.
fn classic_copy(elems: &mut [Vec<u8>], c: &Set0Copy, backwards: bool) {
    for step in 0..c.count {
        let i = if backwards { c.count - 1 - step } else { step };
        elems[(c.dst_elem + i) as usize] = elems[(c.src_elem + i) as usize].clone();
    }
}

fn elems_of(shadow: &Shadow, g: &Set0Geometry, binding: u32) -> Vec<Vec<u8>> {
    let bytes = shadow.to_vec();
    (0..g.count[binding as usize])
        .map(|e| bytes[g.slot_range(binding, e, 1).unwrap()].to_vec())
        .collect()
}

#[test]
fn copy_into_matches_classic_element_order_on_overlap() {
    let offset = [0, 64, 128, 192, 256, 320, 384];
    let g = Set0Geometry::new(offset, [8; 7], [8; 7], 448, 0x40);
    let b = BIND_STORAGE_BUFFER;
    for (src, dst, count) in [(1, 3, 4), (4, 2, 4), (0, 1, 7), (2, 2, 3), (0, 5, 3)] {
        let shadow = Shadow::zeroed(g.stride as usize);
        let mut model = fill_elems(&shadow, &g, b);
        let before = shadow.to_vec();
        let c = Set0Copy {
            binding: b,
            src_elem: src,
            dst_elem: dst,
            count,
        };
        let range = unsafe { copy_into(&shadow, &g, &c) }.unwrap();
        assert_eq!(range, g.slot_range(b, dst, count).unwrap());
        classic_copy(&mut model, &c, dst > src);
        assert_eq!(
            elems_of(&shadow, &g, b),
            model,
            "copy {src}->{dst} x{count}"
        );
        let after = shadow.to_vec();
        let binding_bytes = g.slot_range(b, 0, 8).unwrap();
        assert_eq!(after[..binding_bytes.start], before[..binding_bytes.start]);
        assert_eq!(after[binding_bytes.end..], before[binding_bytes.end..]);
    }
}

#[test]
fn copy_overlap_case_differs_from_naive_forward_walk() {
    let g = Set0Geometry::new([0, 64, 128, 192, 256, 320, 384], [8; 7], [8; 7], 448, 0x40);
    let shadow = Shadow::zeroed(g.stride as usize);
    let mut naive = fill_elems(&shadow, &g, BIND_STORAGE_TEXEL);
    let c = Set0Copy {
        binding: BIND_STORAGE_TEXEL,
        src_elem: 1,
        dst_elem: 3,
        count: 4,
    };
    unsafe { copy_into(&shadow, &g, &c) }.unwrap();
    classic_copy(&mut naive, &c, false);
    assert_ne!(elems_of(&shadow, &g, BIND_STORAGE_TEXEL), naive);
}

#[test]
fn copy_into_rejects_out_of_range_without_writing() {
    let g = scattered();
    let shadow = Shadow::zeroed(g.stride as usize);
    fill_elems(&shadow, &g, BIND_UNIFORM_TEXEL);
    let before = shadow.to_vec();
    let c = Set0Copy {
        binding: BIND_UNIFORM_TEXEL,
        src_elem: 0,
        dst_elem: 2,
        count: 3,
    };
    assert_eq!(unsafe { copy_into(&shadow, &g, &c) }, None);
    assert_eq!(shadow.to_vec(), before);
}
