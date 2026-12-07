use super::*;

#[test]
fn vk_breadcrumbs_and_busy_percent() {
    let backend = create_backend();
    let _ = backend.gpu_busy_percent_and_reset();

    let rt_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let rt_img = backend
        .create_image(
            MemoryPool::Textures,
            &rt_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create rt_img failed");
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_set_marker(cmd, "p0a_before_clear");
    backend.cmd_clear_rtv(cmd, rt_img, &rtv, [0.25, 0.5, 0.75, 1.0], &[]);
    backend.cmd_set_marker(cmd, "p0a_after_clear");
    backend.close_cmd_list(cmd).expect("close_cmd_list failed");

    let fence = backend.create_fence(0).expect("create_fence failed");
    backend
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    assert!(
        backend
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("fence_wait_cpu failed")
    );

    backend.dump_gpu_hang_diagnostics();

    let busy = backend
        .gpu_busy_percent_and_reset()
        .expect("gpu_busy_percent_and_reset returned None");
    assert!(
        (0.0..=100.0).contains(&busy),
        "gpu_busy_percent out of range: {busy}"
    );

    std::thread::sleep(std::time::Duration::from_millis(5));
    let idle = backend
        .gpu_busy_percent_and_reset()
        .expect("idle gpu_busy_percent_and_reset returned None");
    assert_eq!(idle, 0.0, "expected 0% GPU busy when idle, got {idle}");

    backend.destroy_fence(fence);
    backend.destroy_cmd_list(cmd);
    backend.destroy_image(rt_img);
}

#[test]
fn vk_eager_zero_init_card_buffer_and_image() {
    let backend = create_backend();
    let byte_len = 256u64;

    let poison_upload = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, byte_len, false, false)
        .expect("create poison upload failed");
    let up_ptr = backend.buffer_mapped_ptr(poison_upload).expect("mapped");
    unsafe {
        std::ptr::write_bytes(up_ptr, 0xAA, byte_len as usize);
    }
    let poison_card = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, byte_len, false, false)
        .expect("create poison card failed");
    let cmd0 = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd0, poison_card, 0, poison_upload, 0, byte_len);
    submit_and_wait(&backend, QueueKind::Graphics, cmd0);
    backend.destroy_cmd_list(cmd0);
    backend.destroy_buffer(poison_card);
    backend.destroy_buffer(poison_upload);

    let fresh_card = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, byte_len, false, false)
        .expect("create fresh card failed");
    let rb_buf = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, byte_len, false, false)
        .expect("create readback failed");
    let cmd1 = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd1, rb_buf, 0, fresh_card, 0, byte_len);
    submit_and_wait(&backend, QueueKind::Graphics, cmd1);

    let rb_ptr = backend.buffer_mapped_ptr(rb_buf).expect("mapped");
    let mut got_buf = vec![0xFFu8; byte_len as usize];
    unsafe {
        std::ptr::copy_nonoverlapping(rb_ptr, got_buf.as_mut_ptr(), byte_len as usize);
    }
    assert!(
        got_buf.iter().all(|&b| b == 0),
        "newly created Card buffer must be zero-initialized"
    );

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
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let img = backend
        .create_image(
            MemoryPool::Textures,
            &img_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create_image failed");
    let mut footprints = [PlacedSubresourceFootprint::default(); 1];
    let img_bytes = backend.copyable_footprints(&img_desc, 0, 1, 0, &mut footprints);
    let img_rb = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, img_bytes, false, false)
        .expect("create img_rb failed");
    let cmd2 = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_texture_region(
        cmd2,
        &TextureCopyLocation::PlacedFootprint {
            buffer: img_rb,
            footprint: footprints[0],
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: img,
            subresource: 0,
        },
        None,
    );
    submit_and_wait(&backend, QueueKind::Graphics, cmd2);

    let img_rb_ptr = backend.buffer_mapped_ptr(img_rb).expect("mapped");
    let pitch = footprints[0].footprint.row_pitch as usize;
    for y in 0..16usize {
        let row = unsafe { std::slice::from_raw_parts(img_rb_ptr.add(y * pitch), 16 * 4) };
        assert!(
            row.iter().all(|&b| b == 0),
            "newly created image row {y} must be zero-initialized"
        );
    }

    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };
    let worker_cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create worker_cmd failed");
    backend.cmd_barrier(
        worker_cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::COPY_SOURCE.0],
            image: img,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_texture_region(
        worker_cmd,
        &TextureCopyLocation::PlacedFootprint {
            buffer: img_rb,
            footprint: footprints[0],
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: img,
            subresource: 0,
        },
        None,
    );
    backend.close_cmd_list(worker_cmd).expect("close worker_cmd");

    let init_cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create init_cmd failed");
    backend.cmd_clear_rtv(init_cmd, img, &rtv, [1.0, 0.0, 0.0, 1.0], &[]);
    backend.close_cmd_list(init_cmd).expect("close init_cmd");

    let fence = backend.create_fence(0).expect("create_fence failed");
    backend
        .queue_submit(QueueKind::Graphics, &[init_cmd, worker_cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    assert!(
        backend
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("fence_wait_cpu failed")
    );
    let px = unsafe { std::slice::from_raw_parts(img_rb_ptr, 4) };
    assert_eq!(px, &[255, 0, 0, 255], "out-of-order recorded barrier must not wipe image");

    backend.destroy_fence(fence);
    backend.destroy_cmd_list(init_cmd);
    backend.destroy_cmd_list(worker_cmd);
    backend.destroy_cmd_list(cmd2);
    backend.destroy_cmd_list(cmd1);
    backend.destroy_buffer(img_rb);
    backend.destroy_image(img);
    backend.destroy_buffer(rb_buf);
    backend.destroy_buffer(fresh_card);
}

#[test]
fn vk_depth_color_image_copy_preserves_bits() {
    let backend = create_backend();
    let depth_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::D32_FLOAT,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_DEPTH_STENCIL,
    };
    let color_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 32,
        height: 32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R32_UINT,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_UNORDERED_ACCESS,
    };
    let depth_img = backend
        .create_image(
            MemoryPool::Textures,
            &depth_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create depth_img failed");
    let color_img = backend
        .create_image(
            MemoryPool::Textures,
            &color_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create color_img failed");
    let color_img2 = backend
        .create_image(
            MemoryPool::Textures,
            &color_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create color_img2 failed");

    let mut footprints = [PlacedSubresourceFootprint::default(); 1];
    let total_bytes = backend.copyable_footprints(&color_desc, 0, 1, 0, &mut footprints);
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, total_bytes, false, false)
        .expect("create readback failed");
    let upload = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, total_bytes, false, false)
        .expect("create upload failed");

    let dsv = DsvDesc {
        format: DxgiFormat::D32_FLOAT,
        dimension: 3,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let depth_val = 0.375f32;
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_clear_dsv(cmd, depth_img, &dsv, 1, depth_val, 0, &[]);
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::DEPTH_STENCIL.0, BarrierSync::COPY.0],
            access: [BarrierAccess::DEPTH_STENCIL_WRITE.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::DEPTH_STENCIL_WRITE.0, BarrierLayout::COPY_SOURCE.0],
            image: depth_img,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_image_whole(cmd, color_img, depth_img);
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint {
            buffer: readback,
            footprint: footprints[0],
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: color_img,
            subresource: 0,
        },
        None,
    );
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let rb_ptr = backend.buffer_mapped_ptr(readback).expect("mapped");
    let pitch = footprints[0].footprint.row_pitch as usize;
    let expected_bits = depth_val.to_bits();
    for y in 0..32usize {
        let row = unsafe { std::slice::from_raw_parts(rb_ptr.add(y * pitch).cast::<u32>(), 32) };
        assert!(
            row.iter().all(|&v| v == expected_bits),
            "DEPTH->COLOR copy mismatch at row {y}: got 0x{:08x}, want 0x{:08x}",
            row[0],
            expected_bits
        );
    }

    let rev_bits = 0.625f32.to_bits();
    let up_ptr = backend.buffer_mapped_ptr(upload).expect("mapped");
    for y in 0..32usize {
        let row = unsafe { std::slice::from_raw_parts_mut(up_ptr.add(y * pitch).cast::<u32>(), 32) };
        row.fill(rev_bits);
    }
    backend.open_cmd_list(cmd).expect("open_cmd_list failed");
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex {
            image: color_img,
            subresource: 0,
        },
        [0, 0, 0],
        &TextureCopyLocation::PlacedFootprint {
            buffer: upload,
            footprint: footprints[0],
        },
        None,
    );
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::COPY_DEST.0, BarrierLayout::COPY_SOURCE.0],
            image: color_img,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex {
            image: depth_img,
            subresource: 0,
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: color_img,
            subresource: 0,
        },
        None,
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::SubresourceIndex {
            image: color_img2,
            subresource: 0,
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: depth_img,
            subresource: 0,
        },
        None,
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint {
            buffer: readback,
            footprint: footprints[0],
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: color_img2,
            subresource: 0,
        },
        None,
    );
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    for y in 0..32usize {
        let row = unsafe { std::slice::from_raw_parts(rb_ptr.add(y * pitch).cast::<u32>(), 32) };
        assert!(
            row.iter().all(|&v| v == rev_bits),
            "COLOR->DEPTH->COLOR region copy mismatch at row {y}: got 0x{:08x}, want 0x{:08x}",
            row[0],
            rev_bits
        );
    }

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(upload);
    backend.destroy_buffer(readback);
    backend.destroy_image(color_img2);
    backend.destroy_image(color_img);
    backend.destroy_image(depth_img);
}
