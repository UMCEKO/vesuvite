use super::*;

#[test]
fn vk_resolve_buffer_va_and_vb_ib_bind() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let store = ResourceStore::new(Arc::clone(&device), Arc::clone(&memory));

    let (dummy_buf, dummy_size) = store.dummy_zero_buffer();
    assert_ne!(dummy_buf, ash::vk::Buffer::null());
    assert!(dummy_size >= (64 << 10));

    let size = 4096u64;
    let buf_id = store
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, size, false, false)
        .expect("create_buffer failed");
    let entry = store.get_buffer(buf_id).expect("get_buffer failed");
    assert_ne!(entry.gpu_va, 0);

    assert_eq!(store.resolve_buffer_va(0), None);
    assert_eq!(
        store.resolve_buffer_va(entry.gpu_va),
        Some((entry.buffer, 0, size))
    );
    assert_eq!(
        store.resolve_buffer_va(entry.gpu_va + 256),
        Some((entry.buffer, 256, size - 256))
    );
    assert_eq!(
        store.resolve_buffer_va(entry.gpu_va + size - 1),
        Some((entry.buffer, size - 1, 1))
    );
    assert_eq!(store.resolve_buffer_va(entry.gpu_va + size), None);
    assert_eq!(store.resolve_buffer_va(entry.gpu_va - 1), None);

    store.destroy_buffer(buf_id);
    assert_eq!(store.resolve_buffer_va(entry.gpu_va), None);
    assert_eq!(store.resolve_buffer_va(entry.gpu_va + 256), None);
    drop(store);
    drop(memory);
    drop(device);

    let backend = create_backend();
    let vb = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 1024, false, false)
        .expect("create vb failed");
    let ib = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 256, false, false)
        .expect("create ib failed");
    let ib_ptr = backend.buffer_mapped_ptr(ib).expect("ib must be mapped");
    let indices: [u16; 3] = [0, 1, 2];
    unsafe {
        std::ptr::copy_nonoverlapping(
            indices.as_ptr().cast::<u8>(),
            ib_ptr,
            size_of_val(&indices),
        );
    }
    let vb_va = backend.buffer_gpu_address(vb);
    let ib_va = backend.buffer_gpu_address(ib);
    assert_ne!(vb_va, 0);
    assert_ne!(ib_va, 0);

    let rt_desc = ResourceDesc {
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
    let rt = backend
        .create_image(
            MemoryPool::Textures,
            &rt_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create rt failed");
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };

    let vs_spv = include_bytes!("../../src/shaders/depth_plane.vert.spv");
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let pso = backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: Some(ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Vertex,
                bytes: Arc::from(vs_spv.as_slice()),
                hash: 0x5642_4942,
                required_subgroup_size: None,
            }),
            ms: None,
            ps: None,
            gs: None,
            stage0_schema: StageBindingSchema::default(),
            ps_schema: StageBindingSchema::default(),
            blend: BlendDesc::default(),
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc::default(),
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: 0x5642_4942,
        })
        .expect("create_graphics_pipeline failed");

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
            access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
            image: rt,
            sub: [0, 1, 0, 1, 0, 1],
            discard: true,
        }],
        &[],
    );
    backend.cmd_set_render_targets(cmd, &[(rt, rtv)], None);
    backend.cmd_set_viewports(
        cmd,
        &[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 64.0,
            height: 64.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    );
    backend.cmd_set_scissors(
        cmd,
        &[Rect {
            left: 0,
            top: 0,
            right: 64,
            bottom: 64,
        }],
    );
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_set_vertex_buffers(
        cmd,
        0,
        &[
            VertexBufferView {
                buffer_location: vb_va + 64,
                size_in_bytes: 512,
                stride_in_bytes: 16,
            },
            VertexBufferView::default(),
        ],
    );
    backend.cmd_set_index_buffer(
        cmd,
        Some(IndexBufferView {
            buffer_location: ib_va,
            size_in_bytes: 6,
            format: DxgiFormat::R16_UINT,
        }),
    );
    backend.cmd_draw_indexed_instanced(cmd, 3, 1, 0, 0, 0);
    backend.cmd_set_index_buffer(cmd, None);
    backend.cmd_draw_indexed_instanced(cmd, 3, 1, 0, 0, 0);

    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    backend.destroy_image(rt);
    backend.destroy_buffer(ib);
    backend.destroy_buffer(vb);
}

#[test]
fn vk_copy_without_prior_barrier_preserves_texels() {
    let backend = create_backend();
    let desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: 0,
    };
    let img = backend
        .create_image(MemoryPool::Textures, &desc, BarrierLayout::COMMON.0, &[], None)
        .expect("create_image failed");
    let mut fp = [PlacedSubresourceFootprint::default()];
    let total = backend.copyable_footprints(&desc, 0, 1, 0, &mut fp);
    let upload = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, total, false, false)
        .expect("create upload failed");
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, total, false, false)
        .expect("create readback failed");

    let up_ptr = backend.buffer_mapped_ptr(upload).expect("upload mapped");
    let rb_ptr = backend.buffer_mapped_ptr(readback).expect("readback mapped");
    let pitch = fp[0].footprint.row_pitch as usize;
    unsafe {
        std::ptr::write_bytes(rb_ptr, 0, total as usize);
        for y in 0..64usize {
            std::ptr::write_bytes(up_ptr.add(y * pitch), 0xAB, 64);
        }
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex {
            image: img,
            subresource: 0,
        },
        [0, 0, 0],
        &TextureCopyLocation::PlacedFootprint {
            buffer: upload,
            footprint: fp[0],
        },
        None,
    );
    backend.cmd_legacy_barriers(
        cmd,
        &[LegacyBarrier::ImageTransition {
            image: img,
            subresource: u32::MAX,
            before: ResourceState::COPY_DEST.0,
            after: ResourceState::PIXEL_SHADER_RESOURCE.0,
        }],
    );
    backend.cmd_legacy_barriers(
        cmd,
        &[LegacyBarrier::ImageTransition {
            image: img,
            subresource: u32::MAX,
            before: ResourceState::PIXEL_SHADER_RESOURCE.0,
            after: ResourceState::COPY_SOURCE.0,
        }],
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint {
            buffer: readback,
            footprint: fp[0],
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: img,
            subresource: 0,
        },
        None,
    );
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    for y in 0..64usize {
        let row = unsafe { std::slice::from_raw_parts(rb_ptr.add(y * pitch), 64) };
        assert!(row.iter().all(|&b| b == 0xAB), "row {y} was discarded/corrupted");
    }

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(upload);
    backend.destroy_image(img);
}
