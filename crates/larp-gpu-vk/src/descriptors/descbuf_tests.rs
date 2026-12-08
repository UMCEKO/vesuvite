use ash::vk;
use larp_gpu_abi::{
    BIND_SAMPLED_IMAGE, BIND_SAMPLER_HEAP, BIND_STORAGE_BUFFER, BIND_STORAGE_IMAGE,
    BIND_STORAGE_TEXEL, BIND_TLAS, BIND_UNIFORM_TEXEL,
};

use std::ops::Range;
use std::ptr;

use larp_gpu_abi::BackendError;

use super::chunks::CHUNK_BYTES;
use super::descbuf::{
    DESC_BYTES_MAX, DescBufSet0, DescBytes, EncodedWrite, IMAGE_CACHE_MAX_BYTES, ImageDescCache,
    Shadow, copy_into, encode_into, validate_desc_sizes,
};
use super::geometry::{
    RegionLimits, SET0_BINDINGS, Set0Geometry, plan_region_count, set0_desc_sizes,
    set0_descriptor_type,
};
use super::helpers::{Set0Mode, clamp_frame_set_count, requested_frame_set_count};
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

fn plan_set0(
    descriptor_buffer: bool,
    latency: &str,
    physical: impl Fn(u32) -> u32,
) -> (Set0Mode, u32, u32) {
    let mode = Set0Mode::select(descriptor_buffer);
    let logical = requested_frame_set_count(Some(latency), None);
    let regions = physical(mode.physical_request(logical));
    (mode, regions, mode.host_frames(logical, regions))
}

#[test]
fn set0_plan_classic_host_frames_follow_pool_clamp() {
    let roomy = |req| clamp_frame_set_count(req, 400_000, 1_500_000);
    let tight = |req| clamp_frame_set_count(req, 400_000, 1_000_000);
    let single = |req| clamp_frame_set_count(req, 600_000, 1_000_000);
    for (fl, want) in [("0", 1), ("1", 2), ("2", 3)] {
        let plan = plan_set0(false, fl, roomy);
        assert_eq!(plan, (Set0Mode::Classic, want, want), "FL={fl}");
    }
    assert_eq!(plan_set0(false, "2", tight), (Set0Mode::Classic, 2, 2));
    assert_eq!(plan_set0(false, "1", single), (Set0Mode::Classic, 1, 1));
}

#[test]
fn set0_plan_descbuf_is_one_persistent_region() {
    let g = geom_4090();
    let roomy = |req| plan_region_count(&g, req, &limits(0x40, TIB, TIB)).unwrap();
    let one_fits = limits(0x40, TIB, 2 * g.stride - 1);
    let tight = |req| plan_region_count(&g, req, &one_fits).unwrap();
    for (fl, host) in [("0", 1), ("1", 2), ("2", 3)] {
        let want = (Set0Mode::DescBufPersistent, 1, host);
        assert_eq!(plan_set0(true, fl, roomy), want, "FL={fl}");
        assert_eq!(plan_set0(true, fl, tight), want, "FL={fl}");
    }
}

#[test]
fn set0_plan_descbuf_fallback_to_classic_reports_physical_sets() {
    let tight = |req| clamp_frame_set_count(req, 400_000, 1_000_000);
    for (fl, want) in [("0", 1), ("1", 2), ("2", 2)] {
        let plan = plan_set0(false, fl, tight);
        assert_eq!(plan, (Set0Mode::Classic, want, want), "FL={fl}");
    }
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

struct TestDescBuf {
    buf: DescBufSet0,
}

impl TestDescBuf {
    fn new(geom: Set0Geometry) -> Self {
        Self {
            buf: DescBufSet0::for_test(geom),
        }
    }

    fn write(&self, binding: u32, elem: u32, bytes: &[u8]) -> bool {
        let w = EncodedWrite {
            binding,
            elem,
            bytes: DescBytes::from_slice(bytes),
        };
        self.buf.commit(&w)
    }

    fn drain(&self, gap_chunks: usize) -> Vec<Range<usize>> {
        let mut runs = Vec::new();
        self.buf.dirty().drain_runs(gap_chunks, &mut runs);
        runs
    }

    fn stage(&self, runs: &[Range<usize>]) -> Vec<u8> {
        let total: usize = runs.iter().map(|r| r.len()).sum();
        let mut out = vec![0u8; total];
        assert_eq!(self.buf.stage_runs(runs, out.as_mut_ptr()), total);
        out
    }
}

fn uniform_geom() -> Set0Geometry {
    let offset = [0, 64, 128, 192, 256, 320, 384];
    Set0Geometry::new(offset, [8; 7], [8; 7], 448, 0x40)
}

fn chunked_geom() -> Set0Geometry {
    let offset = [0, 4096, 8192, 12288, 16384, 20480, 24576];
    Set0Geometry::new(offset, [256; 7], [16; 7], 28672, 0x40)
}

fn chunk_span(range: &Range<usize>, byte_len: usize) -> Range<usize> {
    let start = range.start / CHUNK_BYTES * CHUNK_BYTES;
    let end = range.end.div_ceil(CHUNK_BYTES) * CHUNK_BYTES;
    start..end.min(byte_len)
}

fn covers(runs: &[Range<usize>], range: &Range<usize>) -> bool {
    runs.iter()
        .any(|r| r.start <= range.start && range.end <= r.end)
}

#[test]
fn commit_identical_returns_false_and_skips_dirty() {
    let t = TestDescBuf::new(uniform_geom());
    assert!(t.write(BIND_STORAGE_BUFFER, 2, &[7; 8]));
    assert_eq!(t.drain(0), vec![0..448]);
    assert!(!t.write(BIND_STORAGE_BUFFER, 2, &[7; 8]));
    assert!(!t.buf.dirty().any());
}

#[test]
fn commit_changed_updates_shadow_and_marks_exact_chunk() {
    let g = chunked_geom();
    let t = TestDescBuf::new(g);
    let slot = g.slot_range(BIND_STORAGE_BUFFER, 3, 1).unwrap();
    assert!(t.write(BIND_STORAGE_BUFFER, 3, &[9; 256]));
    assert_eq!(&t.buf.shadow_bytes()[slot.clone()], &[9; 256]);
    assert_eq!(t.drain(0), vec![chunk_span(&slot, g.stride as usize)]);
    assert!(!t.buf.dirty().any());
}

#[test]
fn commit_spanning_a_chunk_boundary_marks_both_chunks() {
    let offset = [1016, 2048, 3072, 4096, 5120, 6144, 7168];
    let g = Set0Geometry::new(offset, [16; 7], [1; 7], 8192, 0x40);
    let t = TestDescBuf::new(g);
    assert!(t.write(BIND_SAMPLED_IMAGE, 0, &[5; 16]));
    assert_eq!(t.drain(0), vec![0..2048]);
}

#[test]
fn commit_out_of_range_is_a_noop() {
    let t = TestDescBuf::new(uniform_geom());
    assert!(!t.write(BIND_STORAGE_BUFFER, 8, &[1; 8]));
    assert!(!t.buf.dirty().any());
    assert!(t.buf.shadow_bytes().iter().all(|&b| b == 0));
}

#[test]
fn commit_cold_zero_descriptor_is_safe() {
    let t = TestDescBuf::new(uniform_geom());
    assert!(!t.write(BIND_SAMPLED_IMAGE, 1, &[0; 8]));
    assert!(!t.buf.dirty().any());
    assert!(t.write(BIND_SAMPLED_IMAGE, 1, &[3; 8]));
    assert!(t.buf.dirty().any());
    assert!(t.write(BIND_SAMPLED_IMAGE, 1, &[0; 8]));
    assert!(t.buf.shadow_bytes().iter().all(|&b| b == 0));
}

fn copy_of(binding: u32, src_elem: u32, dst_elem: u32, count: u32) -> Set0Copy {
    Set0Copy {
        binding,
        src_elem,
        dst_elem,
        count,
    }
}

fn fill_tagged(t: &TestDescBuf, binding: u32) {
    for e in 0..8u32 {
        assert!(t.write(binding, e, &[0xA0 + e as u8; 8]));
    }
}

#[test]
fn copy_checked_self_and_empty_copies_return_false() {
    let t = TestDescBuf::new(uniform_geom());
    let b = BIND_STORAGE_BUFFER;
    fill_tagged(&t, b);
    t.drain(0);
    assert!(!t.buf.copy_checked(&copy_of(b, 2, 2, 3)));
    assert!(!t.buf.copy_checked(&copy_of(b, 1, 2, 0)));
    assert!(!t.buf.copy_checked(&copy_of(b, 6, 2, 3)));
    assert!(!t.buf.dirty().any());
}

#[test]
fn copy_checked_identical_content_skips_dirty() {
    let t = TestDescBuf::new(uniform_geom());
    let b = BIND_STORAGE_BUFFER;
    assert!(t.write(b, 0, &[4; 8]));
    assert!(t.write(b, 1, &[4; 8]));
    t.drain(0);
    assert!(!t.buf.copy_checked(&copy_of(b, 0, 1, 1)));
    assert!(!t.buf.dirty().any());
}

#[test]
fn copy_checked_differing_matches_classic_overlap_and_marks_destination() {
    let g = uniform_geom();
    let b = BIND_STORAGE_BUFFER;
    for (src, dst, count) in [(1, 3, 4), (4, 2, 4), (0, 1, 7), (0, 5, 3), (5, 0, 3)] {
        let t = TestDescBuf::new(g);
        fill_tagged(&t, b);
        t.drain(0);
        let mut model: Vec<Vec<u8>> = (0..8u8).map(|e| vec![0xA0 + e; 8]).collect();
        let c = copy_of(b, src, dst, count);
        assert!(t.buf.copy_checked(&c), "copy {src}->{dst} x{count}");
        classic_copy(&mut model, &c, dst > src);
        let bytes = t.buf.shadow_bytes();
        let got: Vec<Vec<u8>> = (0..8)
            .map(|e| bytes[g.slot_range(b, e, 1).unwrap()].to_vec())
            .collect();
        assert_eq!(got, model, "copy {src}->{dst} x{count}");
        let dst_range = g.slot_range(b, dst, count).unwrap();
        assert!(
            covers(&t.drain(0), &dst_range),
            "copy {src}->{dst} x{count}"
        );
    }
}

#[test]
fn copy_checked_marks_only_destination_chunks() {
    let g = chunked_geom();
    let b = BIND_STORAGE_BUFFER;
    let t = TestDescBuf::new(g);
    assert!(t.write(b, 0, &[6; 256]));
    t.drain(0);
    assert!(t.buf.copy_checked(&copy_of(b, 0, 9, 1)));
    let dst = g.slot_range(b, 9, 1).unwrap();
    assert_eq!(t.drain(0), vec![chunk_span(&dst, g.stride as usize)]);
}

#[test]
fn mark_all_dirty_and_stage_runs_copies_the_whole_shadow() {
    let g = chunked_geom();
    let t = TestDescBuf::new(g);
    for binding in 0..SET0_BINDINGS as u32 {
        for elem in [0u32, 7, 15] {
            let tag = 0x10 + binding as u8 * 16 + elem as u8;
            assert!(t.write(binding, elem, &[tag; 256]));
        }
    }
    t.drain(0);
    t.buf.mark_all_dirty();
    let runs = t.drain(0);
    assert_eq!(runs, vec![0..g.stride as usize]);
    assert_eq!(t.stage(&runs), t.buf.shadow_bytes());
    assert!(!t.buf.dirty().any());
}

#[test]
fn scattered_writes_drain_and_stage_reproduce_shadow_on_a_simulated_gpu_buffer() {
    let g = chunked_geom();
    let t = TestDescBuf::new(g);
    let mut gpu = vec![0u8; g.stride as usize];
    for (round, bindings) in [[0u32, 2, 5], [1, 2, 6]].into_iter().enumerate() {
        for binding in bindings {
            for elem in [1u32, 14] {
                let tag = 0x40 + round as u8 * 32 + binding as u8;
                assert!(t.write(binding, elem, &[tag; 256]));
            }
        }
        let runs = t.drain(0);
        assert!(runs.len() > 3, "round {round}: {runs:?}");
        let staged = t.stage(&runs);
        let mut at = 0;
        for run in &runs {
            gpu[run.clone()].copy_from_slice(&staged[at..at + run.len()]);
            at += run.len();
        }
        assert_eq!(at, staged.len());
        assert_eq!(gpu, t.buf.shadow_bytes(), "round {round}");
    }
}

#[test]
fn stage_runs_packs_runs_linearly_in_order() {
    let g = chunked_geom();
    let t = TestDescBuf::new(g);
    assert!(t.write(BIND_SAMPLED_IMAGE, 0, &[0xAB; 256]));
    assert!(t.write(BIND_STORAGE_IMAGE, 0, &[0xCD; 256]));
    let shadow = t.buf.shadow_bytes();
    let first = g.slot_range(BIND_SAMPLED_IMAGE, 0, 1).unwrap();
    let second = g.slot_range(BIND_STORAGE_IMAGE, 0, 1).unwrap();
    let runs = [second.clone(), first.clone(), 3..3];
    let staged = t.stage(&runs);
    assert_eq!(&staged[..256], &shadow[second]);
    assert_eq!(&staged[256..], &shadow[first]);
    assert_eq!(t.buf.stage_runs(&[], ptr::null_mut()), 0);
}

#[test]
#[should_panic(expected = "outside shadow")]
fn stage_runs_rejects_out_of_range_run() {
    let t = TestDescBuf::new(uniform_geom());
    let mut out = [0u8; 8];
    t.buf.stage_runs(&[440..456], out.as_mut_ptr());
}

#[test]
fn fresh_for_test_buffer_has_no_dirty_chunks_and_one_region() {
    let t = TestDescBuf::new(chunked_geom());
    assert!(!t.buf.dirty().any());
    assert_eq!(t.buf.dirty().byte_len(), 28672);
    assert_eq!(t.buf.regions(), 1);
    assert_eq!(t.buf.region_offset(3), 0);
    assert_eq!(t.buf.buffer(), vk::Buffer::null());
}

#[test]
fn validate_desc_sizes_enforces_encode_buffer_limit() {
    let mut size = [16u64; SET0_BINDINGS];
    let at_limit = packed(size, [1; SET0_BINDINGS], 4);
    assert!(validate_desc_sizes(&at_limit).is_ok());
    size[BIND_STORAGE_TEXEL as usize] = DESC_BYTES_MAX as u64;
    assert!(validate_desc_sizes(&packed(size, [1; SET0_BINDINGS], 4)).is_ok());
    size[BIND_STORAGE_TEXEL as usize] = DESC_BYTES_MAX as u64 + 1;
    assert!(matches!(
        validate_desc_sizes(&packed(size, [1; SET0_BINDINGS], 4)),
        Err(BackendError::Unsupported(_))
    ));
}

#[test]
fn desc_bytes_round_trips_full_width() {
    let src: Vec<u8> = (0..DESC_BYTES_MAX).map(|i| i as u8).collect();
    let d = DescBytes::from_slice(&src);
    assert_eq!(d.as_slice(), &src[..]);
    assert_eq!(DescBytes::from_slice(&[]).as_slice(), &[] as &[u8]);
}

fn pattern(image_raw: u64, view_raw: u64, binding: u32, len: usize) -> Vec<u8> {
    let seed = image_raw
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(view_raw.rotate_left(17))
        .wrapping_add(u64::from(binding) << 3);
    (0..len)
        .map(|i| (seed >> ((i % 8) * 8)) as u8 ^ i as u8)
        .collect()
}

fn image_id(index: u32, generation: u32) -> u64 {
    (u64::from(generation) << 32) | u64::from(index)
}

#[test]
fn sampler_cache_counts_hits_and_preserves_bytes() {
    let t = TestDescBuf::new(uniform_geom());
    let mut calls = 0;
    let mut get = |raw: u64| {
        t.buf.lookup_or_encode_sampler(raw, 16, |dst| {
            calls += 1;
            dst.copy_from_slice(&pattern(raw, 0, 4, 16));
        })
    };
    let a = get(0x11);
    let b = get(0x22);
    let a2 = get(0x11);
    assert_eq!(a.as_slice(), &pattern(0x11, 0, 4, 16)[..]);
    assert_eq!(b.as_slice(), &pattern(0x22, 0, 4, 16)[..]);
    assert_eq!(a2.as_slice(), a.as_slice());
    assert_eq!(calls, 2);
    assert_eq!(t.buf.cache_stats(), (1, 2, 0, 0));
}

#[test]
fn image_cache_hit_miss_and_fidelity() {
    let cache = ImageDescCache::new();
    let mut calls = 0;
    for _ in 0..3 {
        let got = cache.lookup_or_encode(image_id(7, 1), 0xAB, BIND_SAMPLED_IMAGE, 20, |dst| {
            calls += 1;
            dst.copy_from_slice(&pattern(image_id(7, 1), 0xAB, BIND_SAMPLED_IMAGE, 20));
        });
        assert_eq!(
            got.as_slice(),
            &pattern(image_id(7, 1), 0xAB, BIND_SAMPLED_IMAGE, 20)[..]
        );
    }
    assert_eq!(calls, 1);
    assert_eq!(cache.stats(), (2, 1));
}

#[test]
fn image_cache_is_aba_safe_across_generations() {
    let cache = ImageDescCache::new();
    let view = 0xDEAD;
    let enc = |generation: u32| {
        cache.lookup_or_encode(
            image_id(5, generation),
            view,
            BIND_SAMPLED_IMAGE,
            16,
            |dst| dst.fill(generation as u8),
        )
    };
    assert_eq!(enc(1).as_slice(), &[1; 16]);
    assert_eq!(enc(2).as_slice(), &[2; 16]);
    assert_eq!(enc(1).as_slice(), &[1; 16]);
    assert_eq!(cache.stats(), (1, 2));
}

#[test]
fn image_cache_separates_bindings_for_same_image_and_view() {
    let cache = ImageDescCache::new();
    let sampled = cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 16, |d| d.fill(0x11));
    let storage = cache.lookup_or_encode(1, 2, BIND_STORAGE_IMAGE, 16, |d| d.fill(0x22));
    assert_eq!(sampled.as_slice(), &[0x11; 16]);
    assert_eq!(storage.as_slice(), &[0x22; 16]);
    let again = cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 16, |_| panic!("must hit"));
    assert_eq!(again.as_slice(), &[0x11; 16]);
}

#[test]
fn image_cache_keys_on_descriptor_length() {
    let cache = ImageDescCache::new();
    cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 16, |d| d.fill(0x11));
    let wider = cache.lookup_or_encode(1, 2, BIND_SAMPLED_IMAGE, 24, |d| d.fill(0x33));
    assert_eq!(wider.as_slice(), &[0x33; 24]);
}

#[test]
fn image_cache_bypasses_oversized_descriptors() {
    let cache = ImageDescCache::new();
    let mut calls = 0;
    for len in [
        IMAGE_CACHE_MAX_BYTES,
        IMAGE_CACHE_MAX_BYTES + 1,
        DESC_BYTES_MAX,
    ] {
        for _ in 0..2 {
            let got = cache.lookup_or_encode(3, 4, BIND_STORAGE_IMAGE, len, |d| {
                calls += 1;
                d.fill(len as u8);
            });
            assert_eq!(got.as_slice(), vec![len as u8; len].as_slice());
        }
    }
    assert_eq!(calls, 5);
    assert_eq!(cache.stats(), (1, 1));
}

#[test]
fn image_cache_concurrent_readers_and_writers_never_tear() {
    const THREADS: u64 = 16;
    const ITERS: u64 = 20_000;
    let cache = ImageDescCache::new();
    let stripe = ImageDescCache::slot_index(1, 1, BIND_SAMPLED_IMAGE);
    let mut colliding = Vec::new();
    let mut k = 0u64;
    while colliding.len() < 4 {
        k += 1;
        if ImageDescCache::slot_index(k, k, BIND_SAMPLED_IMAGE) == stripe {
            colliding.push(k);
        }
    }
    std::thread::scope(|s| {
        for tid in 0..THREADS {
            let cache = &cache;
            let colliding = &colliding;
            s.spawn(move || {
                let mut x = tid.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
                for _ in 0..ITERS {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let (image, view) = if x & 1 == 0 {
                        let k = colliding[(x >> 8) as usize % colliding.len()];
                        (k, k)
                    } else {
                        (
                            image_id((x >> 8) as u32 % 512, 1 + (x >> 40) as u32 % 3),
                            x >> 52,
                        )
                    };
                    let binding = if x & 2 == 0 {
                        BIND_SAMPLED_IMAGE
                    } else {
                        BIND_STORAGE_IMAGE
                    };
                    let len = if x & 4 == 0 { 16 } else { 64 };
                    let want = pattern(image, view, binding, len);
                    let got = cache
                        .lookup_or_encode(image, view, binding, len, |d| d.copy_from_slice(&want));
                    assert_eq!(got.as_slice(), &want[..]);
                }
            });
        }
    });
    let (hits, misses) = cache.stats();
    assert_eq!(hits + misses, THREADS * ITERS);
    assert!(hits > 0 && misses > 0);
}
