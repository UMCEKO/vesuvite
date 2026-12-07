use super::*;

#[test]
fn vk_upload_card_rebar_alloc_write_copy() {
    let backend = create_backend();
    const WORDS: usize = 256;
    let mut pattern = [0u32; WORDS];
    for (i, w) in pattern.iter_mut().enumerate() {
        *w = 0xA1B2_0000u32 ^ (i as u32).wrapping_mul(0x9E37_79B9);
    }
    let byte_len = size_of_val(&pattern) as u64;

    let upload_card = backend
        .create_buffer(
            MemoryKind::UploadCard,
            MemoryPool::Upload,
            byte_len,
            false,
            false,
        )
        .expect("create UploadCard buffer failed");
    assert_ne!(
        backend.buffer_gpu_address(upload_card),
        0,
        "UploadCard buffer must have non-zero GPU VA"
    );
    let card = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, byte_len, false, false)
        .expect("create Card buffer failed");
    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            byte_len,
            false,
            false,
        )
        .expect("create ReadBack buffer failed");

    let upload_ptr = backend
        .buffer_mapped_ptr(upload_card)
        .expect("UploadCard buffer must be host-mapped");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("ReadBack buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(pattern.as_ptr().cast::<u8>(), upload_ptr, byte_len as usize);
        std::ptr::write_bytes(readback_ptr, 0xEE, byte_len as usize);
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, card, 0, upload_card, 0, byte_len);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: card,
            offset: 0,
            size: byte_len,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, card, 0, byte_len);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let mut got = [0u32; WORDS];
    unsafe {
        std::ptr::copy_nonoverlapping(
            readback_ptr,
            got.as_mut_ptr().cast::<u8>(),
            byte_len as usize,
        );
    }
    assert_eq!(got, pattern, "UploadCard copy readback mismatch");

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(card);
    backend.destroy_buffer(upload_card);
}

#[test]
fn vk_descriptor_manager_concurrent_striped_updates() {
    let backend = Arc::new(create_backend());
    assert!(
        backend.descriptor_frame_count() >= 1,
        "expected at least one descriptor set"
    );

    let (view_heap, view_info) = backend
        .create_descriptor_heap(DescHeapKind::View, 512)
        .expect("create_descriptor_heap failed");
    assert_eq!(view_info.count, 512);

    let mut bufs = Vec::with_capacity(4);
    let mut buf_vas = Vec::with_capacity(4);
    for _ in 0..4 {
        let b = backend
            .create_buffer(MemoryKind::Card, MemoryPool::Bind, 4096, true, false)
            .expect("create descriptor buffer failed");
        let va = backend.buffer_gpu_address(b);
        assert_ne!(va, 0);
        bufs.push(b);
        buf_vas.push(va);
    }
    let img_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 16,
        height: 16,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let img = backend
        .create_image(
            MemoryPool::Textures,
            &img_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create descriptor image failed");

    let srv_desc = BufferSrvDesc {
        format: DxgiFormat::UNKNOWN,
        first_element: 0,
        num_elements: 64,
        structure_byte_stride: 16,
        flags: 0,
        byte_offset: 0,
    };
    let uav_desc = BufferUavDesc {
        format: DxgiFormat::UNKNOWN,
        first_element: 0,
        num_elements: 64,
        structure_byte_stride: 16,
        counter_offset_in_bytes: 0,
        flags: 0,
        counter_buffer: None,
    };
    let img_srv = ImageSrvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        component_mapping: ComponentMapping::DEFAULT,
        most_detailed_mip: 0,
        mip_levels: 1,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
        resource_min_lod_clamp: 0.0,
    };

    for slot in 0..16u32 {
        backend.write_cbv(
            view_heap,
            slot,
            &CbvDesc {
                buffer_location: buf_vas[(slot as usize) % buf_vas.len()],
                size_in_bytes: 256,
            },
        );
    }
    for slot in 256..288u32 {
        backend.write_srv_buffer(
            view_heap,
            slot,
            bufs[(slot as usize) % bufs.len()],
            &srv_desc,
        );
    }

    let (writes_before, _, _, _) = backend.descriptor_frame_stats();
    let num_threads = 6usize;
    let start_barrier = std::sync::Barrier::new(num_threads);

    std::thread::scope(|scope| {
        for tid in 0..num_threads {
            let b = Arc::clone(&backend);
            let bufs_ref = &bufs;
            let vas_ref = &buf_vas;
            let bar = &start_barrier;
            scope.spawn(move || {
                let base = 64 + (tid as u32) * 32;
                let shared_base = 256u32;
                bar.wait();
                for iter in 0..64u32 {
                    let b_idx = (tid + iter as usize) % bufs_ref.len();
                    let cbv_slot = base + (iter % 16);
                    b.write_cbv(
                        view_heap,
                        cbv_slot,
                        &CbvDesc {
                            buffer_location: vas_ref[b_idx] + u64::from((iter % 4) * 64),
                            size_in_bytes: 256,
                        },
                    );
                    b.write_srv_buffer(view_heap, base + 16 + (iter % 8), bufs_ref[b_idx], &srv_desc);
                    b.write_uav_buffer(view_heap, base + 24 + (iter % 8), bufs_ref[b_idx], &uav_desc);

                    let ov_slot = shared_base + ((iter + tid as u32) % 16);
                    match (iter + tid as u32) % 4 {
                        0 => b.write_cbv(
                            view_heap,
                            ov_slot,
                            &CbvDesc {
                                buffer_location: vas_ref[b_idx],
                                size_in_bytes: 256,
                            },
                        ),
                        1 => b.write_srv_buffer(view_heap, ov_slot, bufs_ref[b_idx], &srv_desc),
                        2 => b.write_srv_image(view_heap, ov_slot, img, &img_srv),
                        _ => b.write_null_srv(view_heap, ov_slot, 4, DxgiFormat::R8G8B8A8_UNORM),
                    }

                    b.copy_descriptors_simple(view_heap, shared_base + 16, view_heap, base, 8);
                    if tid % 2 == 0 {
                        b.copy_descriptors_simple(
                            view_heap,
                            shared_base + 8,
                            view_heap,
                            shared_base,
                            8,
                        );
                    } else {
                        b.copy_descriptors_simple(
                            view_heap,
                            shared_base,
                            view_heap,
                            shared_base + 8,
                            8,
                        );
                    }
                }
            });
        }
    });

    let (writes_after, _, _, _) = backend.descriptor_frame_stats();
    assert!(
        writes_after > writes_before,
        "concurrent descriptor writes must advance stats ({writes_before} -> {writes_after})"
    );

    let (writes_pre_copy, _, _, _) = backend.descriptor_frame_stats();
    backend.copy_descriptors_simple(view_heap, 320, view_heap, 0, 16);
    let (writes_mid_copy, _, _, _) = backend.descriptor_frame_stats();
    assert!(
        writes_mid_copy >= writes_pre_copy + 16,
        "copy from preserved source slots must emit descriptor copies ({writes_pre_copy} -> {writes_mid_copy})"
    );
    backend.copy_descriptors_simple(view_heap, 336, view_heap, 320, 16);
    let (writes_post_copy, _, _, _) = backend.descriptor_frame_stats();
    assert!(
        writes_post_copy >= writes_mid_copy + 16,
        "chained slot copy must preserve slot masks ({writes_mid_copy} -> {writes_post_copy})"
    );

    let cs_pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Compute,
                bytes: Arc::from(minimal_comp_spv()),
                hash: 0x7732_3301_0001,
                required_subgroup_size: None,
            },
            schema: StageBindingSchema::default(),
            cache_key: 0x7732_3301_0001,
        })
        .expect("create_compute_pipeline failed");
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_set_descriptor_heaps(cmd, Some(view_heap), None);
    backend.cmd_set_pipeline(cmd, cs_pso);
    backend.cmd_dispatch(cmd, 1, 1, 1);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(cs_pso);
    backend.destroy_image(img);
    for b in bufs {
        backend.destroy_buffer(b);
    }
    backend.destroy_descriptor_heap(view_heap);
}

#[test]
fn vk_transfer_queue_copy_and_graphics_timeline_sync() {
    let backend = create_backend();
    const TOTAL_BYTES: usize = 4096;

    let upload = backend
        .create_buffer(
            MemoryKind::Upload,
            MemoryPool::Upload,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create upload buffer failed");
    let card = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::Copies,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create card buffer failed");
    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create readback buffer failed");

    let mut src_data = vec![0u8; TOTAL_BYTES];
    for (i, b) in src_data.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(53).wrapping_add(17)) & 0xFF) as u8 | 1;
    }
    let upload_ptr = backend
        .buffer_mapped_ptr(upload)
        .expect("upload buffer must be host-mapped");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(src_data.as_ptr(), upload_ptr, TOTAL_BYTES);
        std::ptr::write_bytes(readback_ptr, 0xAA, TOTAL_BYTES);
    }

    let regions = [
        CopyBufferRegion {
            dst_offset: 64,
            src_offset: 0,
            size: 128,
        },
        CopyBufferRegion {
            dst_offset: 384,
            src_offset: 512,
            size: 256,
        },
        CopyBufferRegion {
            dst_offset: 1536,
            src_offset: 2048,
            size: 512,
        },
    ];

    let fence = backend.create_fence(0).expect("create_fence failed");
    let copy_cmd = backend
        .create_cmd_list(QueueKind::Copy, true)
        .expect("create Copy cmd_list failed");
    backend.cmd_copy_buffer_regions(copy_cmd, card, upload, &regions);
    backend.cmd_barrier(
        copy_cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: card,
            offset: 0,
            size: TOTAL_BYTES as u64,
        }],
    );
    backend
        .close_cmd_list(copy_cmd)
        .expect("close Copy cmd_list failed");
    backend
        .queue_submit(QueueKind::Copy, &[copy_cmd], &[], &[(fence, 1)])
        .expect("Copy queue_submit failed");

    let gfx_cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create Graphics cmd_list failed");
    backend.cmd_copy_buffer_region(gfx_cmd, readback, 0, card, 0, TOTAL_BYTES as u64);
    backend
        .close_cmd_list(gfx_cmd)
        .expect("close Graphics cmd_list failed");
    backend
        .queue_submit(QueueKind::Graphics, &[gfx_cmd], &[(fence, 1)], &[(fence, 2)])
        .expect("Graphics queue_submit failed");

    let signaled = backend
        .fence_wait_cpu(fence, 2, FENCE_TIMEOUT_NS)
        .expect("fence_wait_cpu 2 failed");
    assert!(signaled, "transfer->graphics timeline fence timed out");
    assert!(backend.fence_completed_value(fence) >= 2);

    let mut expected = vec![0u8; TOTAL_BYTES];
    for r in &regions {
        let s = r.src_offset as usize;
        let d = r.dst_offset as usize;
        let n = r.size as usize;
        expected[d..d + n].copy_from_slice(&src_data[s..s + n]);
    }
    let got = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(
        got,
        expected.as_slice(),
        "transfer queue copy -> graphics readback payload mismatch"
    );

    for (i, b) in src_data.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(71).wrapping_add(9)) & 0xFF) as u8 | 1;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src_data.as_ptr(), upload_ptr, TOTAL_BYTES);
        std::ptr::write_bytes(readback_ptr, 0x55, TOTAL_BYTES);
    }
    let second_region = [CopyBufferRegion {
        dst_offset: 256,
        src_offset: 128,
        size: 1024,
    }];
    backend
        .open_cmd_list(copy_cmd)
        .expect("reopen Copy cmd_list failed");
    backend.cmd_copy_buffer_regions(copy_cmd, card, upload, &second_region);
    backend
        .close_cmd_list(copy_cmd)
        .expect("re-close Copy cmd_list failed");
    backend
        .queue_submit(QueueKind::Copy, &[copy_cmd], &[(fence, 2)], &[(fence, 3)])
        .expect("Copy queue_submit 2 failed");

    backend
        .open_cmd_list(gfx_cmd)
        .expect("reopen Graphics cmd_list failed");
    backend.cmd_copy_buffer_region(gfx_cmd, readback, 0, card, 0, TOTAL_BYTES as u64);
    backend
        .close_cmd_list(gfx_cmd)
        .expect("re-close Graphics cmd_list failed");
    backend
        .queue_submit(QueueKind::Graphics, &[gfx_cmd], &[(fence, 3)], &[(fence, 4)])
        .expect("Graphics queue_submit 2 failed");

    let signaled2 = backend
        .fence_wait_cpu(fence, 4, FENCE_TIMEOUT_NS)
        .expect("fence_wait_cpu 4 failed");
    assert!(signaled2, "second transfer->graphics timeline fence timed out");
    assert!(backend.fence_completed_value(fence) >= 4);

    expected[256..1280].copy_from_slice(&src_data[128..1152]);
    let got2 = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(
        got2,
        expected.as_slice(),
        "second transfer queue copy -> graphics readback mismatch"
    );

    backend.destroy_cmd_list(gfx_cmd);
    backend.destroy_cmd_list(copy_cmd);
    backend.destroy_fence(fence);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(card);
    backend.destroy_buffer(upload);
}
