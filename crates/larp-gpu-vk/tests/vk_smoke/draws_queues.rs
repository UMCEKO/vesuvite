use super::*;

#[test]
fn vk_rt_perform_update_mismatch_falls_back_to_build() {
    let backend = create_backend();
    if backend.capabilities().raytracing_tier == 0 {
        return;
    }
    let vertices: [[f32; 3]; 6] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let vb_bytes = size_of_val(&vertices) as u64;
    let vb = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, vb_bytes, false, true)
        .expect("create vb failed");
    let vb_ptr = backend.buffer_mapped_ptr(vb).expect("mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(vertices.as_ptr().cast::<u8>(), vb_ptr, vb_bytes as usize);
    }
    let vb_va = backend.buffer_gpu_address(vb);

    let inputs_2tri = AccelStructInputs::BottomLevel {
        geometries: vec![RtTriangleGeometry {
            transform_va: 0,
            index_format: DxgiFormat::UNKNOWN,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 0,
            vertex_count: 6,
            index_buffer_va: 0,
            vertex_buffer_va: vb_va,
            vertex_stride: size_of::<[f32; 3]>() as u64,
            flags: 1,
        }],
    };
    let inputs_1tri = AccelStructInputs::BottomLevel {
        geometries: vec![RtTriangleGeometry {
            transform_va: 0,
            index_format: DxgiFormat::UNKNOWN,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 0,
            vertex_count: 3,
            index_buffer_va: 0,
            vertex_buffer_va: vb_va,
            vertex_stride: size_of::<[f32; 3]>() as u64,
            flags: 1,
        }],
    };
    let build_flags =
        AccelStructBuildFlags::ALLOW_UPDATE.0 | AccelStructBuildFlags::PREFER_FAST_TRACE.0;
    let prebuild = backend
        .rt_prebuild_info(&inputs_2tri, build_flags)
        .expect("rt_prebuild_info failed");
    let as_size = prebuild.result_data_max_size.max(256);
    let as_buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::RayTracing, as_size, true, true)
        .expect("create as_buf failed");
    let scratch_alloc = prebuild
        .scratch_data_size
        .max(prebuild.update_scratch_data_size)
        .saturating_add(256);
    let scratch_buf = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::RayTracing,
            scratch_alloc,
            true,
            true,
        )
        .expect("create scratch_buf failed");
    let scratch_va = (backend.buffer_gpu_address(scratch_buf) + 255) & !255;
    let blas = backend
        .create_accel_struct(AccelStructLevel::BottomLevel, as_buf, 0, as_size)
        .expect("create_accel_struct failed");

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_build_accel_struct(cmd, blas, None, &inputs_1tri, build_flags, scratch_va, None);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let update_flags = build_flags | AccelStructBuildFlags::PERFORM_UPDATE.0;
    backend.open_cmd_list(cmd).expect("open_cmd_list failed");
    backend.cmd_build_accel_struct(
        cmd,
        blas,
        Some(blas),
        &inputs_2tri,
        update_flags,
        scratch_va,
        None,
    );
    submit_and_wait(&backend, QueueKind::Graphics, cmd);
    assert_ne!(backend.accel_struct_gpu_address(blas), 0);

    backend.destroy_cmd_list(cmd);
    backend.destroy_accel_struct(blas);
    backend.destroy_buffer(scratch_buf);
    backend.destroy_buffer(as_buf);
    backend.destroy_buffer(vb);
}

#[test]
fn vk_cross_queue_eager_init_ordered() {
    let backend = create_backend();
    let img_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let image = backend
        .create_image(
            MemoryPool::Textures,
            &img_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create_image failed");
    let buf_size = 256u64;
    let card_buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, buf_size, false, false)
        .expect("create card buffer failed");
    let buf_rb = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            buf_size,
            false,
            false,
        )
        .expect("create buf readback failed");

    let mut footprints = [PlacedSubresourceFootprint::default(); 1];
    let total_bytes = backend.copyable_footprints(&img_desc, 0, 1, 0, &mut footprints);
    let footprint = footprints[0];
    let img_rb_zero = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            total_bytes,
            false,
            false,
        )
        .expect("create img zero readback failed");
    let img_rb_clear = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            total_bytes,
            false,
            false,
        )
        .expect("create img clear readback failed");

    let buf_rb_ptr = backend.buffer_mapped_ptr(buf_rb).expect("mapped");
    unsafe {
        std::ptr::write_bytes(buf_rb_ptr, 0xCC, buf_size as usize);
    }
    let img_zero_ptr = backend.buffer_mapped_ptr(img_rb_zero).expect("mapped");
    unsafe {
        std::ptr::write_bytes(img_zero_ptr, 0xCC, total_bytes as usize);
    }

    let copy_cmd = backend
        .create_cmd_list(QueueKind::Copy, true)
        .expect("create copy cmd list failed");
    backend.cmd_copy_buffer_region(copy_cmd, buf_rb, 0, card_buf, 0, buf_size);
    backend
        .close_cmd_list(copy_cmd)
        .expect("close copy cmd failed");

    let gfx_cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create gfx cmd list failed");
    let src_loc = TextureCopyLocation::SubresourceIndex {
        image,
        subresource: 0,
    };
    let dst_zero_loc = TextureCopyLocation::PlacedFootprint {
        buffer: img_rb_zero,
        footprint,
    };
    backend.cmd_copy_texture_region(gfx_cmd, &dst_zero_loc, [0, 0, 0], &src_loc, None);
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };
    backend.cmd_barrier(
        gfx_cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::RENDER_TARGET.0],
            access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::RENDER_TARGET.0],
            layout: [BarrierLayout::COPY_SOURCE.0, BarrierLayout::RENDER_TARGET.0],
            image,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    backend.cmd_clear_rtv(gfx_cmd, image, &rtv, [0.0, 1.0, 0.0, 1.0], &[]);
    backend.cmd_barrier(
        gfx_cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
            image,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    let dst_clear_loc = TextureCopyLocation::PlacedFootprint {
        buffer: img_rb_clear,
        footprint,
    };
    backend.cmd_copy_texture_region(gfx_cmd, &dst_clear_loc, [0, 0, 0], &src_loc, None);
    backend
        .close_cmd_list(gfx_cmd)
        .expect("close gfx cmd failed");

    let copy_fence = backend.create_fence(0).expect("create copy fence failed");
    let gfx_fence = backend.create_fence(0).expect("create gfx fence failed");
    backend
        .queue_submit(QueueKind::Copy, &[copy_cmd], &[], &[(copy_fence, 1)])
        .expect("copy queue_submit failed");
    backend
        .queue_submit(QueueKind::Graphics, &[gfx_cmd], &[], &[(gfx_fence, 1)])
        .expect("gfx queue_submit failed");

    assert!(
        backend
            .fence_wait_cpu(copy_fence, 1, FENCE_TIMEOUT_NS)
            .expect("wait copy fence failed"),
        "copy fence timed out"
    );
    assert!(
        backend
            .fence_wait_cpu(gfx_fence, 1, FENCE_TIMEOUT_NS)
            .expect("wait gfx fence failed"),
        "gfx fence timed out"
    );

    let got_buf = unsafe { std::slice::from_raw_parts(buf_rb_ptr, buf_size as usize) };
    assert!(
        got_buf.iter().all(|&b| b == 0),
        "card buffer was not zero-initialized before copy queue read"
    );

    let zero_bytes = unsafe { std::slice::from_raw_parts(img_zero_ptr, total_bytes as usize) };
    let clear_ptr = backend.buffer_mapped_ptr(img_rb_clear).expect("mapped");
    let clear_bytes = unsafe { std::slice::from_raw_parts(clear_ptr, total_bytes as usize) };
    let row_pitch = footprint.footprint.row_pitch as usize;
    let base = footprint.offset as usize;
    for y in 0..64usize {
        for x in 0..64usize {
            let off = base + y * row_pitch + x * 4;
            assert_eq!(
                &zero_bytes[off..off + 4],
                &[0, 0, 0, 0],
                "image pixel ({x},{y}) not zero-initialized"
            );
            assert_eq!(
                &clear_bytes[off..off + 4],
                &[0, 255, 0, 255],
                "image pixel ({x},{y}) clear mismatch"
            );
        }
    }

    backend.destroy_fence(copy_fence);
    backend.destroy_fence(gfx_fence);
    backend.destroy_cmd_list(copy_cmd);
    backend.destroy_cmd_list(gfx_cmd);
    backend.destroy_buffer(img_rb_clear);
    backend.destroy_buffer(img_rb_zero);
    backend.destroy_buffer(buf_rb);
    backend.destroy_buffer(card_buf);
    backend.destroy_image(image);
}

#[test]
fn vk_write_cbv_16_byte_aligned_offsets() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let store = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = DescriptorManager::new(Arc::clone(&device), Arc::clone(&store))
        .expect("DescriptorManager::new failed");

    let align = device.min_storage_buffer_offset_alignment;
    assert!(
        align <= 64,
        "unexpected min_storage_buffer_offset_alignment: {align}"
    );

    let size = 512u64;
    let buf_id = store
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, size, false, false)
        .expect("create_buffer failed");
    let entry = store.get_buffer(buf_id).expect("get_buffer failed");
    assert_ne!(entry.gpu_va, 0);

    let (heap, _) = descriptors
        .create_descriptor_heap(DescHeapKind::View, 16)
        .expect("create_descriptor_heap failed");

    for (slot, offset, req_size) in [(0u32, 16u64, 64u32), (1, 48, 128), (2, 496, 64)] {
        let (vk_buf, resolved_off, max_range) = store
            .resolve_buffer_va(entry.gpu_va + offset)
            .expect("resolve_buffer_va failed");
        assert_eq!(vk_buf, entry.buffer);
        assert_eq!(resolved_off, offset);
        assert_eq!(max_range, size - offset);

        let (aligned_off, clamped_range) = resolve_cbv_range(resolved_off, max_range, req_size, align);
        if align <= 16 {
            assert_eq!(aligned_off, offset);
            assert_eq!(clamped_range, (req_size as u64).min(size - offset));
        }
        assert_eq!(aligned_off % align.max(1), 0);
        assert!(aligned_off + clamped_range <= size);

        descriptors.write_cbv(
            heap,
            slot,
            &CbvDesc {
                buffer_location: entry.gpu_va + offset,
                size_in_bytes: req_size,
            },
        );
    }

    descriptors.destroy_descriptor_heap(heap);
    store.destroy_buffer(buf_id);
}

#[test]
fn vk_texel_buffer_view_alignment_and_tex3d_uav_slice() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let store = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = DescriptorManager::new(Arc::clone(&device), Arc::clone(&store))
        .expect("DescriptorManager::new failed");

    let buf_id = store
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, 256, true, false)
        .expect("create_buffer failed");
    let view = store
        .get_or_create_buffer_view(buf_id, ash::vk::Format::R32_UINT, 4, 16)
        .expect("4-byte-offset R32_UINT buffer view must align and succeed");
    assert_ne!(view, ash::vk::BufferView::null());

    let (heap, _) = descriptors
        .create_descriptor_heap(DescHeapKind::View, 16)
        .expect("create_descriptor_heap failed");
    descriptors.write_srv_buffer(
        heap,
        1,
        buf_id,
        &BufferSrvDesc {
            format: DxgiFormat::R32_UINT,
            first_element: 1,
            num_elements: 4,
            structure_byte_stride: 0,
            flags: 0,
            byte_offset: 0,
        },
    );
    descriptors.write_uav_buffer(
        heap,
        2,
        buf_id,
        &BufferUavDesc {
            format: DxgiFormat::R32_UINT,
            first_element: 1,
            num_elements: 4,
            structure_byte_stride: 0,
            counter_offset_in_bytes: 0,
            flags: 0,
            counter_buffer: None,
        },
    );

    let img3d_desc = ResourceDesc {
        dimension: 4,
        alignment: 0,
        width: 8,
        height: 8,
        depth_or_array_size: 4,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let img3d = store
        .create_image(
            MemoryPool::Textures,
            &img3d_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create 3D image failed");
    descriptors.write_uav_image(
        heap,
        3,
        img3d,
        &ImageUavDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 8,
            mip_slice: 0,
            first_array_slice: 2,
            array_size: 2,
            plane_slice: 0,
        },
    );
    descriptors.write_uav_image(
        heap,
        4,
        img3d,
        &ImageUavDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 8,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 4,
            plane_slice: 0,
        },
    );

    descriptors.write_null_srv(heap, 5, 4, DxgiFormat::R8G8B8A8_UNORM);
    descriptors.write_null_uav(heap, 6, 1, DxgiFormat::R32_UINT);
    descriptors.write_cbv(
        heap,
        7,
        &CbvDesc {
            buffer_location: 0,
            size_in_bytes: 0,
        },
    );

    descriptors.destroy_descriptor_heap(heap);
    store.destroy_image(img3d);
    store.destroy_buffer(buf_id);
}

#[test]
fn vk_draw_depth_plane_equal_test_high_material_ids() {
    let backend = create_backend();
    let ids: [u16; 8] = [0, 1, 50, 128, 129, 200, 300, 1000];
    let width = ids.len() as u32;
    let height = 1u32;

    let twin_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat(53),
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let depth_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat(45),
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_DEPTH_STENCIL,
    };
    let rt_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };

    let twin_img = backend
        .create_image(MemoryPool::Textures, &twin_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create R16_TYPELESS twin failed");
    let depth_img = backend
        .create_image(MemoryPool::Textures, &depth_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create D24_UNORM_S8_UINT depth failed");
    let rt_img = backend
        .create_image(MemoryPool::Textures, &rt_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create RT failed");

    let mut twin_fp = [PlacedSubresourceFootprint::default(); 1];
    let twin_bytes = backend.copyable_footprints(&twin_desc, 0, 1, 0, &mut twin_fp);
    let upload = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, twin_bytes, false, false)
        .expect("create upload failed");
    unsafe {
        let ptr = backend.buffer_mapped_ptr(upload).expect("upload mapped ptr");
        let dst = std::slice::from_raw_parts_mut(ptr.cast::<u16>(), ids.len());
        dst.copy_from_slice(&ids);
    }

    let mut rt_fp = [PlacedSubresourceFootprint::default(); 1];
    let rt_bytes = backend.copyable_footprints(&rt_desc, 0, 1, 0, &mut rt_fp);
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, rt_bytes, false, false)
        .expect("create readback failed");

    let vs_spv: Arc<[u8]> = Arc::from(include_bytes!("../../src/shaders/depth_plane.vert.spv").as_slice());
    let ps_spv: Arc<[u8]> = Arc::from(minimal_frag_spv());
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let pso = backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: Some(ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Vertex,
                bytes: vs_spv,
                hash: 0x6465_7074_0001,
                required_subgroup_size: None,
            }),
            ms: None,
            ps: Some(ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Pixel,
                bytes: ps_spv,
                hash: 0x6465_7074_0002,
                required_subgroup_size: None,
            }),
            gs: None,
            stage0_schema: StageBindingSchema::default(),
            ps_schema: StageBindingSchema::default(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc {
                fill_mode: 3,
                cull_mode: 1,
                depth_clip_enable: 1,
                ..RasterizerDesc::default()
            },
            depth_stencil: DepthStencilDesc1 {
                base: DepthStencilDesc {
                    depth_enable: 1,
                    depth_write_mask: 0,
                    depth_func: 3,
                    stencil_enable: 1,
                    stencil_read_mask: 0xFF,
                    stencil_write_mask: 0x00,
                    front_face: DepthStencilOpDesc {
                        stencil_fail_op: 1,
                        stencil_depth_fail_op: 1,
                        stencil_pass_op: 1,
                        stencil_func: 3,
                    },
                    back_face: DepthStencilOpDesc {
                        stencil_fail_op: 1,
                        stencil_depth_fail_op: 1,
                        stencil_pass_op: 1,
                        stencil_func: 3,
                    },
                },
                depth_bounds_test_enable: 0,
            },
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat(45),
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: 0x6465_7074_0003,
        })
        .expect("create EQUAL depth pipeline failed");

    let dsv = DsvDesc {
        format: DxgiFormat(45),
        dimension: 3,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };

    let fence = backend.create_fence(0).expect("create_fence failed");
    let mut fence_val = 0u64;
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");

    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex { image: twin_img, subresource: 0 },
        [0, 0, 0],
        &TextureCopyLocation::PlacedFootprint { buffer: upload, footprint: twin_fp[0] },
        None,
    );
    backend.cmd_clear_dsv(cmd, depth_img, &dsv, 3, 0.0, 0x5A, &[]);
    backend.cmd_draw_depth_plane(cmd, twin_img, depth_img, DxgiFormat(45), true);
    backend.close_cmd_list(cmd).expect("close setup cmd failed");
    fence_val += 1;
    backend
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, fence_val)])
        .expect("submit setup failed");
    assert!(backend.fence_wait_cpu(fence, fence_val, FENCE_TIMEOUT_NS).expect("fence_wait_cpu setup"), "wait setup failed");

    let step = f32::from_bits(0x3780_0080);
    for (expected_x, &mat_id) in ids.iter().enumerate() {
        let z = f32::from(mat_id) * step;
        let draw_cmd = backend
            .create_cmd_list(QueueKind::Graphics, true)
            .expect("create draw cmd failed");
        backend.cmd_clear_rtv(draw_cmd, rt_img, &rtv, [0.0, 0.0, 0.0, 0.0], &[]);
        backend.cmd_set_render_targets(draw_cmd, &[(rt_img, rtv)], Some((depth_img, dsv)));
        backend.cmd_set_pipeline(draw_cmd, pso);
        backend.cmd_set_primitive_topology(draw_cmd, 4);
        backend.cmd_set_stencil_ref(draw_cmd, 0x5A);
        backend.cmd_set_viewports(
            draw_cmd,
            &[Viewport {
                top_left_x: 0.0,
                top_left_y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: z,
                max_depth: z,
            }],
        );
        backend.cmd_set_scissors(
            draw_cmd,
            &[Rect { left: 0, top: 0, right: width as i32, bottom: height as i32 }],
        );
        backend.cmd_draw_instanced(draw_cmd, 3, 1, 0, 0);
        backend.cmd_barrier(
            draw_cmd,
            &[],
            &[TextureBarrier {
                sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
                access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
                layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
                image: rt_img,
                sub: [u32::MAX, 0, 0, 0, 0, 0],
                discard: false,
            }],
            &[],
        );
        backend.cmd_copy_texture_region(
            draw_cmd,
            &TextureCopyLocation::PlacedFootprint { buffer: readback, footprint: rt_fp[0] },
            [0, 0, 0],
            &TextureCopyLocation::SubresourceIndex { image: rt_img, subresource: 0 },
            None,
        );
        backend.close_cmd_list(draw_cmd).expect("close draw cmd failed");
        fence_val += 1;
        backend
            .queue_submit(QueueKind::Graphics, &[draw_cmd], &[], &[(fence, fence_val)])
            .expect("submit draw failed");
        assert!(backend.fence_wait_cpu(fence, fence_val, FENCE_TIMEOUT_NS).expect("fence_wait_cpu draw"), "wait draw failed");
        backend.destroy_cmd_list(draw_cmd);

        let pixels = unsafe {
            let ptr = backend.buffer_mapped_ptr(readback).expect("readback mapped ptr");
            std::slice::from_raw_parts(ptr, (width * 4) as usize)
        };
        for x in 0..ids.len() {
            let r = pixels[x * 4];
            if x == expected_x {
                assert_eq!(r, 255, "material id {mat_id} at x={x} should pass DepthFunc=EQUAL");
            } else {
                assert_eq!(r, 0, "material id {} at x={x} should fail DepthFunc=EQUAL for {mat_id}", ids[x]);
            }
        }
    }

    backend.destroy_cmd_list(cmd);
    backend.destroy_fence(fence);
    backend.destroy_pipeline(pso);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(upload);
    backend.destroy_image(rt_img);
    backend.destroy_image(depth_img);
    backend.destroy_image(twin_img);
}
