use super::*;
use larp_gpu_abi::{Box3d, BufferId, ImageId};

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

#[test]
fn vk_depth_extract_d32s8_d32_preserves_bits() {
    const N: usize = 32;

    fn submit_with(backend: &VulkanBackend, record: impl FnOnce(CmdListHandle)) {
        let cmd = backend
            .create_cmd_list(QueueKind::Graphics, true)
            .expect("create_cmd_list failed");
        record(cmd);
        submit_and_wait(backend, QueueKind::Graphics, cmd);
        backend.destroy_cmd_list(cmd);
    }

    fn clear_ds(backend: &VulkanBackend, image: ImageId, format: DxgiFormat, flags: u32, depth: f32, stencil: u8) {
        let dsv = DsvDesc {
            format,
            dimension: 3,
            flags: 0,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        };
        submit_with(backend, |cmd| {
            backend.cmd_clear_dsv(cmd, image, &dsv, flags, depth, stencil, &[]);
        });
    }

    fn copy_whole(backend: &VulkanBackend, dst: ImageId, src: ImageId) {
        submit_with(backend, |cmd| backend.cmd_copy_image_whole(cmd, dst, src));
    }

    fn copy_rect(backend: &VulkanBackend, dst: ImageId, dst_xyz: [u32; 3], src: ImageId, src_box: Box3d) {
        submit_with(backend, |cmd| {
            backend.cmd_copy_texture_region(
                cmd,
                &TextureCopyLocation::SubresourceIndex {
                    image: dst,
                    subresource: 0,
                },
                dst_xyz,
                &TextureCopyLocation::SubresourceIndex {
                    image: src,
                    subresource: 0,
                },
                Some(src_box),
            );
        });
    }

    fn read_planes(
        backend: &VulkanBackend,
        readback: BufferId,
        image: ImageId,
        planes: &[(u32, PlacedSubresourceFootprint)],
    ) {
        submit_with(backend, |cmd| {
            for &(subresource, footprint) in planes {
                backend.cmd_copy_texture_region(
                    cmd,
                    &TextureCopyLocation::PlacedFootprint {
                        buffer: readback,
                        footprint,
                    },
                    [0, 0, 0],
                    &TextureCopyLocation::SubresourceIndex { image, subresource },
                    None,
                );
            }
        });
    }

    fn read_depth(backend: &VulkanBackend, readback: BufferId, fp: &PlacedSubresourceFootprint) -> Vec<u32> {
        let base = backend.buffer_mapped_ptr(readback).expect("mapped");
        let pitch = fp.footprint.row_pitch as usize;
        let mut out = Vec::with_capacity(N * N);
        for y in 0..N {
            let row = unsafe {
                std::slice::from_raw_parts(base.add(fp.offset as usize + y * pitch).cast::<u32>(), N)
            };
            out.extend_from_slice(row);
        }
        out
    }

    fn read_stencil(backend: &VulkanBackend, readback: BufferId, fp: &PlacedSubresourceFootprint) -> Vec<u8> {
        let base = backend.buffer_mapped_ptr(readback).expect("mapped");
        let pitch = fp.footprint.row_pitch as usize;
        let mut out = Vec::with_capacity(N * N);
        for y in 0..N {
            let row = unsafe { std::slice::from_raw_parts(base.add(fp.offset as usize + y * pitch), N) };
            out.extend_from_slice(row);
        }
        out
    }

    fn assert_depth(label: &str, got: &[u32], want: impl Fn(usize, usize) -> u32) {
        for y in 0..N {
            for x in 0..N {
                let (g, w) = (got[y * N + x], want(x, y));
                assert!(g == w, "{label} mismatch at ({x},{y}): got 0x{g:08x}, want 0x{w:08x}");
            }
        }
    }

    fn assert_stencil(label: &str, got: &[u8], want: u8) {
        for (i, &g) in got.iter().enumerate() {
            assert!(
                g == want,
                "{label} stencil mismatch at ({},{}): got 0x{g:02x}, want 0x{want:02x}",
                i % N,
                i / N
            );
        }
    }

    let backend = create_backend();
    let make_desc = |format: DxgiFormat| ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: N as u64,
        height: N as u32,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_DEPTH_STENCIL,
    };
    let ds_desc = make_desc(DxgiFormat::D32_FLOAT_S8X24_UINT);
    let d_desc = make_desc(DxgiFormat::D32_FLOAT);
    let create = |desc: &ResourceDesc, what: &str| {
        backend
            .create_image(MemoryPool::Textures, desc, BarrierLayout::UNDEFINED.0, &[], None)
            .unwrap_or_else(|e| panic!("create {what} failed: {e:?}"))
    };
    let ds = create(&ds_desc, "ds");
    let d = create(&d_desc, "d");
    let d2 = create(&d_desc, "d2");

    let mut ds_fp = [PlacedSubresourceFootprint::default(); 2];
    let ds_bytes = backend.copyable_footprints(&ds_desc, 0, 2, 0, &mut ds_fp);
    let mut d_fp = [PlacedSubresourceFootprint::default(); 1];
    let d_bytes = backend.copyable_footprints(&d_desc, 0, 1, 0, &mut d_fp);
    assert_eq!(ds_fp[0].footprint.format, DxgiFormat::D32_FLOAT_S8X24_UINT);
    assert_eq!(ds_fp[1].footprint.format, DxgiFormat::R8_UINT);
    let buf_bytes = ds_bytes.max(d_bytes);
    let upload = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, buf_bytes, false, false)
        .expect("create upload failed");
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, buf_bytes, false, false)
        .expect("create readback failed");

    let mut pattern: Vec<u32> = (0..N * N).map(|i| 0x3E80_0000u32 + (i as u32) * 7).collect();
    let edges = [
        ((5usize, 4usize), 0.0_f32.to_bits()),
        ((6, 5), 1.0_f32.to_bits()),
        ((7, 6), 0x3F7F_FFFF),
        ((8, 7), f32::MIN_POSITIVE.to_bits()),
        ((9, 8), 1e-30_f32.to_bits()),
        ((10, 9), 0.5_f32.to_bits()),
    ];
    for &((x, y), bits) in &edges {
        pattern[y * N + x] = bits;
    }

    let up_ptr = backend.buffer_mapped_ptr(upload).expect("mapped");
    let up_pitch = ds_fp[0].footprint.row_pitch as usize;
    for y in 0..N {
        let row = unsafe { std::slice::from_raw_parts_mut(up_ptr.add(y * up_pitch).cast::<u32>(), N) };
        row.copy_from_slice(&pattern[y * N..(y + 1) * N]);
    }

    clear_ds(&backend, ds, DxgiFormat::D32_FLOAT_S8X24_UINT, 2, 0.0, 0xA5);
    submit_with(&backend, |cmd| {
        backend.cmd_copy_texture_region(
            cmd,
            &TextureCopyLocation::SubresourceIndex {
                image: ds,
                subresource: 0,
            },
            [0, 0, 0],
            &TextureCopyLocation::PlacedFootprint {
                buffer: upload,
                footprint: ds_fp[0],
            },
            None,
        );
    });
    read_planes(&backend, readback, ds, &[(0, ds_fp[0])]);
    assert_depth("ds seed upload", &read_depth(&backend, readback, &ds_fp[0]), |x, y| {
        pattern[y * N + x]
    });

    let extract_before = larp_gpu_vk::shaders::depth_extract_dispatches();
    let staged_before = larp_gpu_vk::shaders::staged_depth_extract_fallbacks();

    clear_ds(&backend, d, DxgiFormat::D32_FLOAT, 1, 0.125, 0);
    copy_whole(&backend, d, ds);
    read_planes(&backend, readback, d, &[(0, d_fp[0])]);
    assert_depth("case A full D32S8->D32", &read_depth(&backend, readback, &d_fp[0]), |x, y| {
        pattern[y * N + x]
    });

    let quarter = 0.25_f32.to_bits();
    clear_ds(&backend, d2, DxgiFormat::D32_FLOAT, 1, 0.25, 0);
    copy_rect(
        &backend,
        d2,
        [5, 7, 0],
        ds,
        Box3d {
            left: 3,
            top: 2,
            front: 0,
            right: 19,
            bottom: 15,
            back: 1,
        },
    );
    read_planes(&backend, readback, d2, &[(0, d_fp[0])]);
    assert_depth("case B sub-rect D32S8->D32", &read_depth(&backend, readback, &d_fp[0]), |x, y| {
        if (5..21).contains(&x) && (7..20).contains(&y) {
            pattern[(y - 7 + 2) * N + (x - 5 + 3)]
        } else {
            quarter
        }
    });

    let three_quarters = 0.75_f32.to_bits();
    clear_ds(&backend, ds, DxgiFormat::D32_FLOAT_S8X24_UINT, 3, 0.75, 0xA5);
    copy_whole(&backend, ds, d);
    read_planes(&backend, readback, ds, &[(0, ds_fp[0]), (1, ds_fp[1])]);
    assert_depth("case C full D32->D32S8 depth", &read_depth(&backend, readback, &ds_fp[0]), |x, y| {
        pattern[y * N + x]
    });
    assert_stencil("case C full D32->D32S8", &read_stencil(&backend, readback, &ds_fp[1]), 0xA5);

    clear_ds(&backend, ds, DxgiFormat::D32_FLOAT_S8X24_UINT, 3, 0.75, 0x5A);
    copy_rect(
        &backend,
        ds,
        [6, 8, 0],
        d,
        Box3d {
            left: 4,
            top: 3,
            front: 0,
            right: 18,
            bottom: 14,
            back: 1,
        },
    );
    read_planes(&backend, readback, ds, &[(0, ds_fp[0]), (1, ds_fp[1])]);
    assert_depth("case D sub-rect D32->D32S8 depth", &read_depth(&backend, readback, &ds_fp[0]), |x, y| {
        if (6..20).contains(&x) && (8..19).contains(&y) {
            pattern[(y - 8 + 3) * N + (x - 6 + 4)]
        } else {
            three_quarters
        }
    });
    assert_stencil("case D sub-rect D32->D32S8", &read_stencil(&backend, readback, &ds_fp[1]), 0x5A);

    let d_dsv = DsvDesc {
        format: DxgiFormat::D32_FLOAT,
        dimension: 3,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let ds_dsv = DsvDesc {
        format: DxgiFormat::D32_FLOAT_S8X24_UINT,
        dimension: 3,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    submit_with(&backend, |cmd| {
        backend.cmd_copy_texture_region(
            cmd,
            &TextureCopyLocation::SubresourceIndex {
                image: ds,
                subresource: 0,
            },
            [0, 0, 0],
            &TextureCopyLocation::PlacedFootprint {
                buffer: upload,
                footprint: ds_fp[0],
            },
            None,
        );
        backend.cmd_clear_dsv(cmd, d, &d_dsv, 1, 0.375, 0, &[]);
        backend.cmd_copy_image_whole(cmd, d, ds);
        backend.cmd_copy_texture_region(
            cmd,
            &TextureCopyLocation::PlacedFootprint {
                buffer: readback,
                footprint: d_fp[0],
            },
            [0, 0, 0],
            &TextureCopyLocation::SubresourceIndex {
                image: d,
                subresource: 0,
            },
            None,
        );
        backend.cmd_clear_dsv(cmd, ds, &ds_dsv, 3, 0.5, 0x33, &[]);
    });
    assert_depth("case E inline single-cmdlist chain", &read_depth(&backend, readback, &d_fp[0]), |x, y| {
        pattern[y * N + x]
    });

    let extract_delta = larp_gpu_vk::shaders::depth_extract_dispatches() - extract_before;
    let staged_delta = larp_gpu_vk::shaders::staged_depth_extract_fallbacks() - staged_before;
    assert!(
        extract_delta >= 5,
        "expected >= 5 depth-extract dispatches for the 5 copies, got {extract_delta}"
    );
    assert_eq!(staged_delta, 0, "depth copies must not fall back to staging");

    backend.destroy_buffer(readback);
    backend.destroy_buffer(upload);
    backend.destroy_image(d2);
    backend.destroy_image(d);
    backend.destroy_image(ds);
}

#[test]
fn vk_depth_extract_preserves_bound_graphics_pipeline() {
    const W: u32 = 16;
    let backend = create_backend();
    let make_desc = |format: DxgiFormat, flags: u32| ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(W),
        height: W,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags,
    };
    let ds_desc = make_desc(DxgiFormat::D32_FLOAT_S8X24_UINT, FLAG_ALLOW_DEPTH_STENCIL);
    let d_desc = make_desc(DxgiFormat::D32_FLOAT, FLAG_ALLOW_DEPTH_STENCIL);
    let rt_desc = make_desc(DxgiFormat::R8G8B8A8_UNORM, FLAG_ALLOW_RENDER_TARGET);
    let create = |desc: &ResourceDesc, what: &str| {
        backend
            .create_image(MemoryPool::Textures, desc, BarrierLayout::UNDEFINED.0, &[], None)
            .unwrap_or_else(|e| panic!("create {what} failed: {e:?}"))
    };
    let ds = create(&ds_desc, "ds");
    let d = create(&d_desc, "d");
    let rt = create(&rt_desc, "rt");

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
                hash: 0x6465_7874_0001,
                required_subgroup_size: None,
            }),
            ms: None,
            ps: Some(ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Pixel,
                bytes: ps_spv,
                hash: 0x6465_7874_0002,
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
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: 0x6465_7874_0003,
        })
        .expect("create graphics pipeline failed");

    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };
    let dsv = |format| DsvDesc {
        format,
        dimension: 3,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let extract_before = larp_gpu_vk::shaders::depth_extract_dispatches();
    let staged_before = larp_gpu_vk::shaders::staged_depth_extract_fallbacks();

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_clear_rtv(cmd, rt, &rtv, [0.0, 0.0, 0.0, 0.0], &[]);
    backend.cmd_clear_dsv(cmd, ds, &dsv(DxgiFormat::D32_FLOAT_S8X24_UINT), 3, 0.5, 0, &[]);
    backend.cmd_clear_dsv(cmd, d, &dsv(DxgiFormat::D32_FLOAT), 1, 0.25, 0, &[]);
    backend.cmd_set_render_targets(cmd, &[(rt, rtv)], None);
    backend.cmd_set_viewports(
        cmd,
        &[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: W as f32,
            height: W as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    );
    backend.cmd_set_scissors(
        cmd,
        &[Rect {
            left: 0,
            top: 0,
            right: W as i32,
            bottom: W as i32,
        }],
    );
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_copy_image_whole(cmd, d, ds);
    backend.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
            image: rt,
            sub: [u32::MAX, 0, 0, 0, 0, 0],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint {
            buffer: readback,
            footprint: rt_fp[0],
        },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex {
            image: rt,
            subresource: 0,
        },
        None,
    );
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let extract_delta = larp_gpu_vk::shaders::depth_extract_dispatches() - extract_before;
    let staged_delta = larp_gpu_vk::shaders::staged_depth_extract_fallbacks() - staged_before;
    assert!(
        extract_delta >= 1,
        "expected >= 1 depth-extract dispatch for the inline copy, got {extract_delta}"
    );
    assert_eq!(staged_delta, 0, "depth copy must not fall back to staging");

    let base = backend.buffer_mapped_ptr(readback).expect("mapped");
    let pitch = rt_fp[0].footprint.row_pitch as usize;
    for y in 0..W as usize {
        let row = unsafe { std::slice::from_raw_parts(base.add(y * pitch), W as usize * 4) };
        for (x, px) in row.chunks_exact(4).enumerate() {
            assert!(
                px[0] == 255 && (127..=128).contains(&px[1]) && (127..=128).contains(&px[2]) && px[3] == 255,
                "draw after depth extract lost bound pipeline state at ({x},{y}): got {px:?}"
            );
        }
    }

    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    backend.destroy_buffer(readback);
    backend.destroy_image(rt);
    backend.destroy_image(d);
    backend.destroy_image(ds);
}
