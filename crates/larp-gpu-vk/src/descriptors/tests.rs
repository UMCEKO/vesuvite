use super::raw::{
    ClassicChunk, classic_copy, descbuf_buffer_range, descbuf_texel_parts, remap_texel_format,
};
use super::*;

#[test]
fn resolve_cbv_range_preserves_16_byte_aligned_offsets() {
    assert_eq!(resolve_cbv_range(16, 512 - 16, 64, 16), (16, 64));
    assert_eq!(resolve_cbv_range(48, 512 - 48, 128, 16), (48, 128));
    assert_eq!(resolve_cbv_range(496, 16, 64, 16), (496, 16));
    assert_eq!(resolve_cbv_range(24, 512 - 24, 32, 16), (16, 40));
    assert_eq!(resolve_cbv_range(48, 512 - 48, 64, 0), (48, 64));
}

#[test]
fn stencil_srv_component_mapping_swizzles_g_from_r() {
    let default_stencil =
        decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::STENCIL);
    assert_eq!(default_stencil.r, vk::ComponentSwizzle::ZERO);
    assert_eq!(default_stencil.g, vk::ComponentSwizzle::R);
    assert_eq!(default_stencil.b, vk::ComponentSwizzle::ZERO);
    assert_eq!(default_stencil.a, vk::ComponentSwizzle::ONE);

    let identity_stencil =
        decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::STENCIL);
    assert_eq!(identity_stencil.r, vk::ComponentSwizzle::ZERO);
    assert_eq!(identity_stencil.g, vk::ComponentSwizzle::R);
    assert_eq!(identity_stencil.b, vk::ComponentSwizzle::ZERO);
    assert_eq!(identity_stencil.a, vk::ComponentSwizzle::ONE);

    let gggg = ComponentMapping(1 | (1 << 3) | (1 << 6) | (1 << 9) | (1 << 12));
    let gggg_stencil = decode_component_mapping(gggg, vk::ImageAspectFlags::STENCIL);
    assert_eq!(gggg_stencil.r, vk::ComponentSwizzle::R);
    assert_eq!(gggg_stencil.g, vk::ComponentSwizzle::R);
    assert_eq!(gggg_stencil.b, vk::ComponentSwizzle::R);
    assert_eq!(gggg_stencil.a, vk::ComponentSwizzle::R);

    let default_color =
        decode_component_mapping(ComponentMapping(0), vk::ImageAspectFlags::COLOR);
    assert_eq!(default_color.r, vk::ComponentSwizzle::IDENTITY);
    assert_eq!(default_color.g, vk::ComponentSwizzle::IDENTITY);
    assert_eq!(default_color.b, vk::ComponentSwizzle::IDENTITY);
    assert_eq!(default_color.a, vk::ComponentSwizzle::IDENTITY);

    let identity_depth =
        decode_component_mapping(ComponentMapping(0x1688), vk::ImageAspectFlags::DEPTH);
    assert_eq!(identity_depth.r, vk::ComponentSwizzle::R);
    assert_eq!(identity_depth.g, vk::ComponentSwizzle::G);
    assert_eq!(identity_depth.b, vk::ComponentSwizzle::B);
    assert_eq!(identity_depth.a, vk::ComponentSwizzle::A);

    let gggg_color = decode_component_mapping(gggg, vk::ImageAspectFlags::COLOR);
    assert_eq!(gggg_color.r, vk::ComponentSwizzle::G);
    assert_eq!(gggg_color.g, vk::ComponentSwizzle::G);
    assert_eq!(gggg_color.b, vk::ComponentSwizzle::G);
    assert_eq!(gggg_color.a, vk::ComponentSwizzle::G);
}

#[test]
fn resolve_uav_view_layers_and_3d_slices_stay_type_3d() {
    assert_eq!(
        resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 0, 4),
        (vk::ImageViewType::TYPE_3D, 0, 1)
    );
    assert_eq!(
        resolve_uav_view_layers(vk::ImageViewType::TYPE_3D, 2, 4),
        (vk::ImageViewType::TYPE_3D, 0, 1)
    );
    assert_eq!(
        resolve_uav_view_layers(vk::ImageViewType::TYPE_2D_ARRAY, 2, 0),
        (vk::ImageViewType::TYPE_2D_ARRAY, 2, vk::REMAINING_ARRAY_LAYERS)
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 0, 4, 4, true),
        None
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 2, 4, 4, true),
        Some((2, 2))
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 1, u32::MAX, 4, true),
        Some((1, vk::REMAINING_3D_SLICES_EXT))
    );
    assert_eq!(
        resolve_uav_3d_slices(vk::ImageViewType::TYPE_3D, 2, 2, 4, false),
        None
    );
}

#[test]
fn gpl_static_sampler_stages_are_disjoint() {
    for has_mesh in [false, true] {
        let pre = layouts::pre_rast_static_sampler_stages(has_mesh);
        let frag = layouts::frag_static_sampler_stages();
        assert!((pre & frag).is_empty());
        assert!(pre.contains(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::COMPUTE));
        assert_eq!(pre.contains(vk::ShaderStageFlags::MESH_EXT), has_mesh);
        assert_eq!(frag, vk::ShaderStageFlags::FRAGMENT);
    }
}

#[test]
fn frame_set_count_respects_env_and_pool_budget() {
    assert_eq!(requested_frame_set_count(None, None), 1);
    assert_eq!(requested_frame_set_count(Some("0"), None), 1);
    assert_eq!(requested_frame_set_count(Some("1"), None), 2);
    assert_eq!(requested_frame_set_count(Some("2"), None), 3);
    assert_eq!(requested_frame_set_count(Some("5"), None), 3);
    assert_eq!(requested_frame_set_count(Some("0"), Some("ring")), 1);
    assert_eq!(requested_frame_set_count(None, Some("present0")), 1);
    assert_eq!(requested_frame_set_count(None, Some("present1")), 2);
    assert_eq!(requested_frame_set_count(None, Some("ring")), 3);
    assert_eq!(requested_frame_set_count(Some(""), Some("present0")), 1);
    assert_eq!(
        requested_frame_set_count(None, None),
        (larp_gpu_abi::DEFAULT_FRAME_LATENCY + 1).min(3)
    );
    assert_eq!(requested_frame_set_count(None, Some("backs,present1")), 2);
    assert_eq!(requested_frame_set_count(None, Some("nolatesig,ring")), 3);
    assert_eq!(requested_frame_set_count(None, Some("backs,mapped,both")), 1);
    assert_eq!(requested_frame_set_count(None, Some(" backs , ring ,, ")), 3);
    assert_eq!(requested_frame_set_count(None, Some("RING")), 3);
    assert_eq!(requested_frame_set_count(None, Some("present0,present1")), 2);
    assert_eq!(requested_frame_set_count(Some("bad"), Some("present1")), 2);
    assert_eq!(requested_frame_set_count(Some("  "), Some("ring")), 3);
    assert_eq!(requested_frame_set_count(Some("bad"), None), 1);
    assert_eq!(requested_frame_set_count(Some("1"), Some("backs,ring")), 2);
    assert_eq!(requested_frame_set_count(Some("9"), Some("present0")), 3);
    for lat in 0..=4 {
        let text = lat.to_string();
        assert_eq!(
            requested_frame_set_count(Some(&text), None),
            (larp_gpu_abi::requested_frame_latency(Some(&text), None) + 1).min(3)
        );
    }

    let per_set_rt = total_bindings_per_set(100_000, 2048, 100_000);
    assert_eq!(per_set_rt, 602_048);
    let per_set_no_rt = total_bindings_per_set(100_000, 2048, 1);
    assert_eq!(per_set_no_rt, 502_049);

    assert_eq!(clamp_frame_set_count(3, 400_000, 1_500_000), 3);
    assert_eq!(clamp_frame_set_count(3, 400_000, 1_000_000), 2);
    assert_eq!(clamp_frame_set_count(3, 600_000, 1_000_000), 1);
    assert_eq!(clamp_frame_set_count(2, 500_000, 1_000_000), 2);
    assert_eq!(clamp_frame_set_count(2, 500_001, 1_000_000), 1);
    assert_eq!(clamp_frame_set_count(2, 1_200_000, 1_000_000), 1);
    assert_eq!(clamp_frame_set_count(1, 500_000, 100), 1);
    assert_eq!(clamp_frame_set_count(3, 500_000, 0), 1);
}

#[test]
fn run_copy_targets_the_same_binding_and_elements_in_both_sets() {
    let src = vk::DescriptorSet::from_raw(0x11);
    let dst = vk::DescriptorSet::from_raw(0x22);
    let c = run_copy(src, dst, (BIND_STORAGE_TEXEL, 40, 7));
    assert_eq!((c.src_set, c.dst_set), (src, dst));
    assert_eq!(
        (c.src_binding, c.dst_binding),
        (BIND_STORAGE_TEXEL, BIND_STORAGE_TEXEL)
    );
    assert_eq!((c.src_array_element, c.dst_array_element), (40, 40));
    assert_eq!(c.descriptor_count, 7);
}

#[test]
fn set0_binding_counts_follow_abi_binding_numbers() {
    let counts = set0_binding_counts(1000, 16, 3);
    for b in [
        BIND_SAMPLED_IMAGE,
        BIND_STORAGE_IMAGE,
        BIND_STORAGE_BUFFER,
        BIND_UNIFORM_TEXEL,
        BIND_STORAGE_TEXEL,
    ] {
        assert_eq!(counts[b as usize], 1000, "binding {b}");
    }
    assert_eq!(counts[BIND_SAMPLER_HEAP as usize], 16);
    assert_eq!(counts[BIND_TLAS as usize], 3);
}

#[test]
fn set0_mode_descbuf_is_one_region_with_full_host_latency() {
    for fl in 1..=3u32 {
        let db = Set0Mode::select(true);
        assert_eq!(db, Set0Mode::DescBufPersistent);
        assert_eq!(db.physical_request(fl), 1);
        assert_eq!(db.host_frames(fl, 1), fl);
        let classic = Set0Mode::select(false);
        assert_eq!(classic, Set0Mode::Classic);
        assert_eq!(classic.physical_request(fl), fl);
        assert_eq!(classic.host_frames(fl, fl.min(2)), fl.min(2));
    }
}

#[test]
fn slot_masks_atomic_load_store_and_concurrent_disjoint_updates() {
    let slots = Arc::new(SlotMasks::new(64));
    assert_eq!(slots.load(0), SlotMask::EMPTY);
    assert_eq!(slots.load(999), SlotMask::EMPTY);
    slots.store(999, SlotMask::SAMPLER);
    assert_eq!(slots.load(999), SlotMask::EMPTY);

    let combo = SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL | SlotMask::TLAS;
    slots.store(7, combo);
    assert_eq!(slots.load(7), combo);
    slots.store(7, SlotMask::EMPTY);
    assert_eq!(slots.load(7), SlotMask::EMPTY);

    let mut threads = Vec::new();
    for t in 0..8usize {
        let slots = Arc::clone(&slots);
        threads.push(std::thread::spawn(move || {
            let mask = match t % 4 {
                0 => SlotMask::SAMPLED_IMAGE,
                1 => SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE,
                2 => SlotMask::STORAGE_BUFFER,
                _ => SlotMask::STORAGE_TEXEL | SlotMask::UNIFORM_TEXEL,
            };
            for iter in 0..200u32 {
                for off in 0..8usize {
                    let idx = t * 8 + off;
                    slots.store(idx, if iter % 2 == 0 { SlotMask::EMPTY } else { mask });
                }
            }
            mask
        }));
    }
    for (t, h) in threads.into_iter().enumerate() {
        let expected = h.join().unwrap();
        for off in 0..8usize {
            assert_eq!(slots.load(t * 8 + off), expected);
        }
    }
}

#[test]
fn stripe_mask_orders_dedups_overlaps_wraps_and_locks_without_deadlock() {
    let collect = |m: StripeMask| {
        let mut out = Vec::new();
        m.for_each_ascending(|i| out.push(i));
        out
    };

    let mut empty = StripeMask::default();
    empty.insert_range(10, 0);
    assert!(empty.is_empty());
    assert_eq!(empty.single_stripe(), None);
    assert!(collect(empty).is_empty());

    let mut single = StripeMask::default();
    single.insert_range(263, 1);
    assert_eq!(single.single_stripe(), Some(7));
    assert_eq!(collect(single), vec![7]);

    let mut unsorted = StripeMask::default();
    unsorted.insert_range(256 + 7, 1);
    unsorted.insert_range(7, 1);
    unsorted.insert_range(3, 1);
    unsorted.insert_range(130, 1);
    unsorted.insert_range(127, 1);
    unsorted.insert_range(0, 1);
    assert_eq!(unsorted.single_stripe(), None);
    assert_eq!(collect(unsorted), vec![0, 2, 3, 7, 127]);

    let mut overlap = StripeMask::default();
    overlap.insert_range(12, 6);
    overlap.insert_range(10, 5);
    assert_eq!(collect(overlap), vec![10, 11, 12, 13, 14, 15, 16, 17]);

    let mut wrapped = StripeMask::default();
    wrapped.insert_range(126, 4);
    assert_eq!(collect(wrapped), vec![0, 1, 126, 127]);

    let mut full = StripeMask::default();
    full.insert_range(50, 128);
    assert_eq!(collect(full), (0..128).collect::<Vec<_>>());

    let stripes = Arc::new(make_slot_stripes());
    let counter = Arc::new(AtomicU32::new(0));
    let mut threads = Vec::new();
    for t in 0..8u32 {
        let stripes = Arc::clone(&stripes);
        let counter = Arc::clone(&counter);
        threads.push(std::thread::spawn(move || {
            for step in 0..250u32 {
                let mut m = StripeMask::default();
                m.insert_range((t * 37 + step * 13) % 512, 3);
                m.insert_range((127u32.wrapping_sub(t * 11 + step * 7)) % 512, 4);
                with_slot_stripes(&stripes, m, || {
                    counter.fetch_add(1, Ordering::Relaxed);
                });
            }
        }));
    }
    for h in threads {
        h.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::Relaxed), 8 * 250);
}

#[test]
fn unified_set0_lock_keeps_descriptor_and_slot_mask_atomic() {
    assert!(!copy_range_has_tlas(false, 8, 0, 1));
    assert!(copy_range_has_tlas(true, 8, 7, 20));
    assert!(copy_range_has_tlas(true, 8, 20, 7));
    assert!(!copy_range_has_tlas(true, 8, 8, 20));

    for tlas_needs_serial in [false, true] {
        let slot_count = 32usize;
        let tlas_slots = 8u32;
        let vk_slots = Arc::new(SlotMasks::new(slot_count));
        let heap_slots = Arc::new(SlotMasks::new(slot_count));
        let stripes = Arc::new(make_slot_stripes());
        let tlas_gate = Arc::new(RwLock::new(()));
        let non_tlas_active = Arc::new(AtomicU32::new(0));
        let tlas_active = Arc::new(AtomicU32::new(0));

        let mut threads = Vec::new();
        for t in 0..4u32 {
            let vk_slots = Arc::clone(&vk_slots);
            let heap_slots = Arc::clone(&heap_slots);
            let stripes = Arc::clone(&stripes);
            let tlas_gate = Arc::clone(&tlas_gate);
            let non_tlas_active = Arc::clone(&non_tlas_active);
            let tlas_active = Arc::clone(&tlas_active);
            threads.push(std::thread::spawn(move || {
                for step in 0..250u32 {
                    let slot = (t * 7 + step * 3) % (slot_count as u32);
                    let (mask, has_tlas) = match (t + step) % 5 {
                        0 => (SlotMask::SAMPLED_IMAGE, false),
                        1 => (SlotMask::STORAGE_BUFFER | SlotMask::UNIFORM_TEXEL, false),
                        2 => (SlotMask::STORAGE_IMAGE | SlotMask::SAMPLED_IMAGE, false),
                        3 if slot < tlas_slots => (SlotMask::TLAS, true),
                        _ => (SlotMask::EMPTY, false),
                    };
                    let mut sm = StripeMask::default();
                    sm.insert_range(slot, 1);
                    with_striped_tlas_lock(
                        tlas_needs_serial,
                        &tlas_gate,
                        &stripes,
                        sm,
                        has_tlas,
                        || {
                            if tlas_needs_serial {
                                if has_tlas {
                                    assert_eq!(non_tlas_active.load(Ordering::Acquire), 0);
                                    assert_eq!(tlas_active.fetch_add(1, Ordering::AcqRel), 0);
                                } else {
                                    assert_eq!(tlas_active.load(Ordering::Acquire), 0);
                                    non_tlas_active.fetch_add(1, Ordering::AcqRel);
                                }
                            }
                            if !mask.is_empty() {
                                vk_slots.store(slot as usize, mask);
                            }
                            heap_slots.store(slot as usize, mask);
                            if tlas_needs_serial {
                                if has_tlas {
                                    tlas_active.fetch_sub(1, Ordering::AcqRel);
                                } else {
                                    non_tlas_active.fetch_sub(1, Ordering::AcqRel);
                                }
                            }
                        },
                    );
                }
            }));
        }
        for t in 0..4u32 {
            let vk_slots = Arc::clone(&vk_slots);
            let heap_slots = Arc::clone(&heap_slots);
            let stripes = Arc::clone(&stripes);
            let tlas_gate = Arc::clone(&tlas_gate);
            let non_tlas_active = Arc::clone(&non_tlas_active);
            let tlas_active = Arc::clone(&tlas_active);
            threads.push(std::thread::spawn(move || {
                for step in 0..250u32 {
                    let count = 1 + (step % 4);
                    let limit = (slot_count as u32) - count;
                    let src = (t * 5 + step * 11) % (limit + 1);
                    let dst = limit - ((t * 3 + step * 7) % (limit + 1));
                    let mut sm = StripeMask::default();
                    sm.insert_range(src, count);
                    sm.insert_range(dst, count);
                    let has_tlas = copy_range_has_tlas(tlas_needs_serial, tlas_slots, src, dst);
                    with_striped_tlas_lock(
                        tlas_needs_serial,
                        &tlas_gate,
                        &stripes,
                        sm,
                        has_tlas,
                        || {
                            if tlas_needs_serial {
                                if has_tlas {
                                    assert_eq!(non_tlas_active.load(Ordering::Acquire), 0);
                                    assert_eq!(tlas_active.fetch_add(1, Ordering::AcqRel), 0);
                                } else {
                                    assert_eq!(tlas_active.load(Ordering::Acquire), 0);
                                    non_tlas_active.fetch_add(1, Ordering::AcqRel);
                                }
                            }
                            let mut snap = [SlotMask::EMPTY; 4];
                            for i in 0..count as usize {
                                let m = heap_slots.load(src as usize + i);
                                let vk_m = vk_slots.load(src as usize + i);
                                assert!(
                                    vk_m.contains(m),
                                    "stale src mask {m:?} not in vk {vk_m:?}"
                                );
                                snap[i] = m;
                            }
                            let reverse = dst > src;
                            for step_i in 0..count as usize {
                                let i = if reverse {
                                    count as usize - 1 - step_i
                                } else {
                                    step_i
                                };
                                let m = snap[i];
                                let s_idx = src as usize + i;
                                let d_idx = dst as usize + i;
                                if !m.is_empty() && s_idx != d_idx {
                                    vk_slots.store(d_idx, m);
                                }
                            }
                            for (i, &m) in snap[..count as usize].iter().enumerate() {
                                heap_slots.store(dst as usize + i, m);
                            }
                            if tlas_needs_serial {
                                if has_tlas {
                                    tlas_active.fetch_sub(1, Ordering::AcqRel);
                                } else {
                                    non_tlas_active.fetch_sub(1, Ordering::AcqRel);
                                }
                            }
                        },
                    );
                }
            }));
        }
        for h in threads {
            h.join().unwrap();
        }
        for i in 0..slot_count {
            let m = heap_slots.load(i);
            let vk_m = vk_slots.load(i);
            assert!(
                vk_m.contains(m),
                "slot {i} heap {m:?} missing from vk {vk_m:?}"
            );
        }
    }
}

fn set0_write(binding: u32, elem: u32, src: Set0Src) -> Set0Write {
    Set0Write { binding, elem, src }
}

#[test]
fn classic_chunk_preserves_whole_size_buffer_range_and_texel_view() {
    let set = vk::DescriptorSet::from_raw(0x10);
    let buffer = vk::Buffer::from_raw(0x20);
    let view = vk::BufferView::from_raw(0x30);
    let writes = [
        set0_write(
            BIND_STORAGE_BUFFER,
            5,
            Set0Src::Buffer {
                buffer,
                offset: 64,
                range: vk::WHOLE_SIZE,
                avail: 960,
                addr: 0xdead_0040,
            },
        ),
        set0_write(
            BIND_UNIFORM_TEXEL,
            6,
            Set0Src::Texel {
                view,
                addr: 0xdead_0000,
                range: 512,
                format: vk::Format::R32_UINT,
            },
        ),
        set0_write(
            BIND_STORAGE_TEXEL,
            7,
            Set0Src::Texel {
                view,
                addr: 0,
                range: 0,
                format: vk::Format::R32_UINT,
            },
        ),
    ];
    let mut chunk = ClassicChunk::new();
    let (built, len) = chunk.build(set, &writes);
    assert_eq!(len, 3);
    for (w, src) in built[..len].iter().zip(&writes) {
        assert_eq!(w.dst_set, set);
        assert_eq!(w.dst_binding, src.binding);
        assert_eq!(w.dst_array_element, src.elem);
        assert_eq!(w.descriptor_count, 1);
    }
    assert_eq!(built[0].descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
    let info = unsafe { *built[0].p_buffer_info };
    assert_eq!(info.buffer, buffer);
    assert_eq!(info.offset, 64);
    assert_eq!(info.range, vk::WHOLE_SIZE);
    assert_eq!(
        built[1].descriptor_type,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER
    );
    assert_eq!(unsafe { *built[1].p_texel_buffer_view }, view);
    assert_eq!(
        built[2].descriptor_type,
        vk::DescriptorType::STORAGE_TEXEL_BUFFER
    );
    assert_eq!(unsafe { *built[2].p_texel_buffer_view }, view);
}

#[test]
fn classic_chunk_images_samplers_and_accel_structs_match_legacy_structs() {
    let set = vk::DescriptorSet::from_raw(0x10);
    let image_view = vk::ImageView::from_raw(0x40);
    let sampler = vk::Sampler::from_raw(0x50);
    let accel = vk::AccelerationStructureKHR::from_raw(0x60);
    let writes = [
        set0_write(
            BIND_SAMPLED_IMAGE,
            1,
            Set0Src::Image {
                view: image_view,
                image_id: None,
            },
        ),
        set0_write(
            BIND_STORAGE_IMAGE,
            2,
            Set0Src::Image {
                view: image_view,
                image_id: None,
            },
        ),
        set0_write(BIND_SAMPLER_HEAP, 3, Set0Src::Sampler(sampler)),
        set0_write(
            BIND_TLAS,
            4,
            Set0Src::Accel {
                handle: accel,
                addr: 0xabc,
            },
        ),
    ];
    let mut chunk = ClassicChunk::new();
    let (built, len) = chunk.build(set, &writes);
    assert_eq!(len, 4);
    assert_eq!(built[0].descriptor_type, vk::DescriptorType::SAMPLED_IMAGE);
    assert_eq!(built[1].descriptor_type, vk::DescriptorType::STORAGE_IMAGE);
    for w in &built[..2] {
        let info = unsafe { *w.p_image_info };
        assert_eq!(info.image_view, image_view);
        assert_eq!(info.image_layout, vk::ImageLayout::GENERAL);
        assert_eq!(info.sampler, vk::Sampler::null());
    }
    assert_eq!(built[2].descriptor_type, vk::DescriptorType::SAMPLER);
    let sampler_info = unsafe { *built[2].p_image_info };
    assert_eq!(sampler_info.sampler, sampler);
    assert_eq!(sampler_info.image_view, vk::ImageView::null());
    assert_eq!(sampler_info.image_layout, vk::ImageLayout::UNDEFINED);
    assert_eq!(
        built[3].descriptor_type,
        vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
    );
    assert_eq!(built[3].descriptor_count, 1);
    let as_write =
        unsafe { *(built[3].p_next as *const vk::WriteDescriptorSetAccelerationStructureKHR) };
    assert_eq!(
        as_write.s_type,
        vk::StructureType::WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR
    );
    assert_eq!(as_write.acceleration_structure_count, 1);
    assert_eq!(unsafe { *as_write.p_acceleration_structures }, accel);
}

#[test]
fn classic_copy_keeps_src_and_dst_in_one_set() {
    let set = vk::DescriptorSet::from_raw(0x10);
    let copy = classic_copy(
        set,
        &Set0Copy {
            binding: BIND_UNIFORM_TEXEL,
            src_elem: 3,
            dst_elem: 9,
            count: 1,
        },
    );
    assert_eq!((copy.src_set, copy.dst_set), (set, set));
    assert_eq!(
        (copy.src_binding, copy.dst_binding),
        (BIND_UNIFORM_TEXEL, BIND_UNIFORM_TEXEL)
    );
    assert_eq!((copy.src_array_element, copy.dst_array_element), (3, 9));
    assert_eq!(copy.descriptor_count, 1);
}

#[test]
fn descbuf_buffer_range_is_explicit_and_uses_vk_size_basis() {
    assert_eq!(descbuf_buffer_range(vk::WHOLE_SIZE, 1000, 64, 0), 936);
    assert_eq!(descbuf_buffer_range(0, 1000, 64, 0), 936);
    assert_eq!(descbuf_buffer_range(256, 1000, 64, 0), 256);
    assert_eq!(descbuf_buffer_range(2000, 1000, 64, 0), 936);
    assert_eq!(descbuf_buffer_range(vk::WHOLE_SIZE, 1000, 64, 128), 128);
    assert_eq!(descbuf_buffer_range(vk::WHOLE_SIZE, 1000, 2000, 0), 0);
    assert_ne!(
        descbuf_buffer_range(vk::WHOLE_SIZE, 1 << 40, 0, 0),
        vk::WHOLE_SIZE
    );
}

#[test]
fn descbuf_texel_remaps_a8_to_r8_without_maintenance5() {
    let (_, _, no_m5) =
        descbuf_texel_parts(vk::Format::A8_UNORM_KHR, 0, 64, 1000, 16, 1 << 20, false);
    assert_eq!(no_m5, vk::Format::R8_UNORM);
    let (_, _, m5) = descbuf_texel_parts(vk::Format::A8_UNORM_KHR, 0, 64, 1000, 16, 1 << 20, true);
    assert_eq!(m5, vk::Format::A8_UNORM_KHR);
    assert_eq!(
        remap_texel_format(vk::Format::R32_UINT, false),
        vk::Format::R32_UINT
    );
}

#[test]
fn descbuf_texel_replaces_whole_size_with_vk_size_basis_range() {
    let (offset, range, fmt) = descbuf_texel_parts(
        vk::Format::R32_UINT,
        70,
        vk::WHOLE_SIZE,
        1002,
        16,
        u32::MAX,
        true,
    );
    assert_eq!((offset, fmt), (64, vk::Format::R32_UINT));
    assert_eq!(range, 936);
    assert_ne!(range, vk::WHOLE_SIZE);
    let (offset, range, _) =
        descbuf_texel_parts(vk::Format::R32_UINT, 0, 64, 1000, 16, u32::MAX, true);
    assert_eq!((offset, range), (0, 64));
    let (offset, range, _) =
        descbuf_texel_parts(vk::Format::R32_UINT, 0, 2000, 1000, 16, u32::MAX, true);
    assert_eq!((offset, range), (0, 1000));
}

#[test]
fn descbuf_texel_range_is_capped_by_max_texel_buffer_elements() {
    let (_, range, _) = descbuf_texel_parts(
        vk::Format::R32_UINT,
        0,
        vk::WHOLE_SIZE,
        1 << 20,
        16,
        100,
        true,
    );
    assert_eq!(range, 400);
    let (_, range, _) = descbuf_texel_parts(vk::Format::R8_UNORM, 0, 64, 1000, 16, 10, true);
    assert_eq!(range, 10);
}

#[test]
fn stripe_counters_stay_consistent_under_concurrent_striped_updates() {
    let stripes = Arc::new(make_slot_stripes());
    let threads: Vec<_> = (0..8u32)
        .map(|t| {
            let stripes = Arc::clone(&stripes);
            std::thread::spawn(move || {
                let (mut req, mut wr) = (0u64, 0u64);
                for step in 0..500u32 {
                    let mut m = StripeMask::default();
                    m.insert_range((t * 41 + step * 17) % 1024, 1 + step % 3);
                    m.insert_range((t * 5 + step * 29) % 1024, 1);
                    let requested = u64::from(1 + (step + t) % 4);
                    let written = requested - u64::from(step % 2).min(requested);
                    with_slot_stripes(&stripes, m, || {
                        stripes[m.lowest().unwrap()].record(requested, written);
                    });
                    req += requested;
                    wr += written;
                }
                (req, wr)
            })
        })
        .collect();
    let (mut want_req, mut want_wr) = (0u64, 0u64);
    for h in threads {
        let (r, w) = h.join().unwrap();
        want_req += r;
        want_wr += w;
    }
    let (requested, written, elided) = stripe_totals(&stripes[..]);
    assert_eq!(requested, want_req);
    assert_eq!(written, want_wr);
    assert_eq!(requested, written + elided);
    assert!(elided > 0 && written > 0);
    let used = stripes
        .iter()
        .filter(|s| s.requested.load(Ordering::Relaxed) != 0)
        .count();
    assert!(used > 1, "counters must spread across stripes, got {used}");
}

#[test]
fn stripe_record_ignores_empty_batches() {
    let s = StripeLock::new();
    s.record(0, 0);
    s.record(3, 3);
    s.record(2, 0);
    assert_eq!(
        stripe_totals(std::slice::from_ref(&s)),
        (5, 3, 2),
        "(requested, written, elided)"
    );
}

#[test]
fn stripe_mask_lowest_is_first_locked_stripe() {
    let mut m = StripeMask::default();
    assert_eq!(m.lowest(), None);
    m.insert_range(130, 1);
    m.insert_range(77, 1);
    assert_eq!(m.lowest(), Some(2));
    let mut first = None;
    m.for_each_ascending(|i| {
        first.get_or_insert(i);
    });
    assert_eq!(m.lowest(), first);
}

mod sink {
    use super::super::chunks::{CHUNK_BYTES, DEFAULT_GAP_CHUNKS};
    use super::super::descbuf::{DescBufSet0, DescBytes, EncodedBatch, EncodedWrite};
    use super::super::geometry::Set0Geometry;
    use super::super::raw::WRITE_CHUNK;
    use super::super::ring::FrameRing;
    use super::*;
    use std::ops::Range;
    use std::sync::atomic::AtomicBool;

    const TEAR_DESC: usize = 32;
    const TEAR_SLOTS: u32 = 256;
    const TEAR_PATTERNS: [u8; 2] = [0xAA, 0x55];

    fn geom() -> Set0Geometry {
        Set0Geometry::new([0, 64, 128, 192, 256, 320, 384], [8; 7], [8; 7], 448, 0x40)
    }

    fn tear_geom() -> Set0Geometry {
        let span = TEAR_DESC as u64 * u64::from(TEAR_SLOTS);
        let offsets = std::array::from_fn(|b| b as u64 * span);
        Set0Geometry::new(
            offsets,
            [TEAR_DESC as u64; SET0_BINDING_COUNT],
            [TEAR_SLOTS; SET0_BINDING_COUNT],
            SET0_BINDING_COUNT as u64 * span,
            0x40,
        )
    }

    fn enc(binding: u32, elem: u32, tag: u8) -> EncodedWrite {
        EncodedWrite {
            binding,
            elem,
            bytes: DescBytes::from_slice(&[tag; 8]),
        }
    }

    fn copy(binding: u32, src_elem: u32, dst_elem: u32, count: u32) -> Set0Copy {
        Set0Copy {
            binding,
            src_elem,
            dst_elem,
            count,
        }
    }

    // Mirrors Set0Uploader: snapshot under all stripes, then apply the staged runs to `gpu` unlocked.
    fn drain(
        db: &DescBufSet0,
        stripes: &[StripeLock; SLOT_STRIPE_COUNT],
        gpu: &mut [u8],
    ) -> (Vec<Range<usize>>, Vec<u8>) {
        let mut runs = Vec::new();
        let mut staged = Vec::new();
        with_all_slot_stripes(stripes, || {
            let total = db.dirty().peek_runs(DEFAULT_GAP_CHUNKS, &mut runs);
            db.dirty().clear_all();
            staged.resize(total, 0);
            assert_eq!(db.stage_runs(&runs, staged.as_mut_ptr()), total);
        });
        let mut off = 0;
        for r in &runs {
            gpu[r.clone()].copy_from_slice(&staged[off..off + r.len()]);
            off += r.len();
        }
        (runs, staged)
    }

    fn assert_untorn(g: &Set0Geometry, base: usize, bytes: &[u8], what: &str) {
        for b in 0..SET0_BINDING_COUNT as u32 {
            for e in 0..TEAR_SLOTS {
                let r = g.slot_range(b, e, 1).unwrap();
                if r.start < base || r.end > base + bytes.len() {
                    continue;
                }
                let d = &bytes[r.start - base..r.end - base];
                assert!(
                    matches!(d[0], 0x00 | 0xAA | 0x55) && d.iter().all(|&x| x == d[0]),
                    "{what}: torn descriptor at binding {b} elem {e}: {d:02x?}"
                );
            }
        }
    }

    struct StopOnDrop<'a>(&'a AtomicBool);

    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    struct Fixture {
        db: DescBufSet0,
        ring: FrameRing,
        stripes: Box<[StripeLock; SLOT_STRIPE_COUNT]>,
        gpu: Vec<u8>,
    }

    impl Fixture {
        fn new() -> Self {
            let g = geom();
            Self {
                gpu: vec![0; g.stride as usize],
                db: DescBufSet0::for_test(g),
                ring: FrameRing::new(1, [0; SET0_BINDING_COUNT]),
                stripes: make_slot_stripes(),
            }
        }

        fn sink(&self) -> Set0Sink<'_> {
            Set0Sink {
                ring: None,
                counters: &self.stripes[0],
            }
        }

        fn drain(&mut self) -> usize {
            drain(&self.db, &self.stripes, &mut self.gpu).1.len()
        }

        fn telemetry(&self) -> Set0Telemetry {
            Set0Telemetry::gather(&self.stripes[..], &self.ring, self.db.cache_stats())
        }
    }

    #[test]
    fn descbuf_sink_elides_identical_writes_and_marks_only_changes() {
        let mut fx = Fixture::new();
        let b = BIND_STORAGE_BUFFER;
        fx.sink()
            .commit_encoded(&fx.db, &[enc(b, 1, 7), enc(b, 2, 9)]);
        assert!(fx.db.dirty().any());
        assert!(fx.drain() > 0);
        assert_eq!(fx.gpu, fx.db.shadow_bytes());

        fx.sink().commit_encoded(&fx.db, &[enc(b, 1, 7), enc(b, 2, 9)]);
        fx.sink().copy_encoded(&fx.db, &[copy(b, 1, 1, 1), copy(b, 1, 3, 0)]);
        assert!(!fx.db.dirty().any(), "elided writes must not dirty set0");
        assert_eq!(fx.drain(), 0);

        fx.sink().commit_encoded(&fx.db, &[enc(b, 1, 7), enc(b, 2, 4)]);
        fx.sink().copy_encoded(&fx.db, &[copy(b, 1, 5, 2)]);
        assert!(fx.db.dirty().any());
        assert!(fx.drain() > 0);
        assert_eq!(fx.gpu, fx.db.shadow_bytes());
        let slot = |e| fx.db.geom().slot_range(b, e, 1).unwrap();
        assert_eq!(&fx.gpu[slot(5)], &[7; 8]);
        assert_eq!(&fx.gpu[slot(6)], &[4; 8]);

        let t = fx.telemetry();
        assert_eq!(t.requested, 2 + 2 + 1 + 2 + 2);
        assert_eq!(t.written, 2 + 1 + 2);
        assert_eq!(t.requested, t.written + t.elided);
        assert_eq!(t.frame_stats(), (t.requested, 0, 0, 0));
    }

    #[test]
    fn concurrent_striped_writers_never_tear_staged_or_uploaded_descriptors() {
        let g = tear_geom();
        assert_eq!(CHUNK_BYTES % TEAR_DESC, 0, "descriptors must not straddle dirty chunks");
        let db = DescBufSet0::for_test(g);
        let stripes = make_slot_stripes();
        let mut gpu = vec![0u8; g.stride as usize];
        db.mark_all_dirty();
        let stop = AtomicBool::new(false);
        let mut staged_bytes = 0usize;
        std::thread::scope(|s| {
            let _stop = StopOnDrop(&stop);
            for t in 0..8u32 {
                let (db, stripes, stop) = (&db, &*stripes, &stop);
                s.spawn(move || {
                    let mut i = 0u32;
                    while i < 256 || !stop.load(Ordering::Acquire) {
                        let binding = (t + i) % SET0_BINDING_COUNT as u32;
                        let elem = (t * 37 + i * 11) % TEAR_SLOTS;
                        let mut m = StripeMask::default();
                        m.insert_range(elem, 1);
                        if i % 5 == 4 {
                            let dst = (elem + 1 + t) % TEAR_SLOTS;
                            m.insert_range(dst, 1);
                            let c = copy(binding, elem, dst, 1);
                            with_slot_stripes(stripes, m, || db.copy_checked(&c));
                        } else {
                            let tag = TEAR_PATTERNS[((i + t) % 2) as usize];
                            let w = EncodedWrite {
                                binding,
                                elem,
                                bytes: DescBytes::from_slice(&[tag; TEAR_DESC]),
                            };
                            with_slot_stripes(stripes, m, || db.commit(&w));
                        }
                        i += 1;
                    }
                });
            }
            for _ in 0..400 {
                let (runs, staged) = drain(&db, &stripes, &mut gpu);
                let mut off = 0;
                for r in &runs {
                    assert_untorn(&g, r.start, &staged[off..off + r.len()], "staged run");
                    off += r.len();
                }
                assert_untorn(&g, 0, &gpu, "simulated GPU buffer");
                staged_bytes += staged.len();
            }
        });
        drain(&db, &stripes, &mut gpu);
        assert!(!db.dirty().any());
        assert_untorn(&g, 0, &gpu, "quiesced GPU buffer");
        assert_eq!(gpu, db.shadow_bytes(), "quiesced drain must match the shadow");
        assert!(staged_bytes > 0);
        assert!(gpu.contains(&0xAA) && gpu.contains(&0x55));
    }

    #[test]
    fn classic_sink_counts_every_descriptor_as_written() {
        let ring = FrameRing::new(3, [8; SET0_BINDING_COUNT]);
        let stripes = make_slot_stripes();
        let sink = Set0Sink {
            ring: Some((&ring, ring.current())),
            counters: &stripes[0],
        };
        let image = Set0Src::Image {
            view: vk::ImageView::null(),
            image_id: None,
        };
        let writes = [set0_write(BIND_SAMPLED_IMAGE, 3, image); 3];
        sink.note_classic(&writes, &[copy(BIND_SAMPLER_HEAP, 0, 4, 3)]);
        let t = Set0Telemetry::gather(&stripes[..], &ring, (0, 0, 0, 0));
        assert_eq!((t.requested, t.written, t.elided), (6, 6, 0));
        assert!(ring.needs_sync(1) && ring.needs_sync(2));
        assert!(!ring.needs_sync(0));
    }

    #[test]
    fn direct_sink_never_touches_a_single_entry_ring() {
        let ring = FrameRing::new(1, [0; SET0_BINDING_COUNT]);
        let stripes = make_slot_stripes();
        let sink = Set0Sink {
            ring: None,
            counters: &stripes[5],
        };
        sink.note_classic(&[], &[copy(BIND_STORAGE_BUFFER, 0, 1, 4)]);
        ring.mark_others(0, BIND_STORAGE_BUFFER, 0, 4);
        assert_eq!(ring.len(), 1);
        assert_eq!(ring.pin(), 0);
        assert!(!ring.needs_sync(0));
        let t = Set0Telemetry::gather(&stripes[..], &ring, (0, 0, 0, 0));
        assert_eq!(t.frame_stats(), (4, 0, 0, 0));
    }

    #[test]
    fn encoded_batch_holds_a_full_write_chunk() {
        let mut batch = EncodedBatch::new();
        assert!(batch.as_slice().is_empty());
        for i in 0..WRITE_CHUNK as u32 {
            batch.push(enc(BIND_STORAGE_BUFFER, i, i as u8));
        }
        let got: Vec<(u32, u8)> = batch
            .as_slice()
            .iter()
            .map(|w| (w.elem, w.bytes.as_slice()[0]))
            .collect();
        let want: Vec<(u32, u8)> = (0..WRITE_CHUNK as u32).map(|i| (i, i as u8)).collect();
        assert_eq!(got, want);
    }
}
