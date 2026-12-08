use super::*;
use larp_gpu_abi::{AccelStructBuild, AccelStructCopyMode, AccelStructHandle, BufferId};

#[test]
fn vk_device_caps_and_memory_budget() {
    let backend = create_backend();
    let caps = backend.capabilities();

    assert_eq!(caps.shader_target, ShaderTarget::Spirv);
    assert!(
        caps.max_wave_size >= 4,
        "expected max_wave_size >= 4, got {}",
        caps.max_wave_size
    );
    assert!(
        caps.view_heap_limit > 0,
        "expected view_heap_limit > 0, got {}",
        caps.view_heap_limit
    );

    if let Some(mem) = backend.video_memory_info() {
        assert!(
            mem.local_avail_res > 0 || mem.non_local_avail_res > 0,
            "expected non-zero memory heap capacity"
        );
    }

    assert!(
        backend.format_supports_rt_uav(DxgiFormat::R8G8B8A8_UNORM),
        "R8G8B8A8_UNORM must support render target and UAV usage"
    );
}

#[test]
fn vk_buffer_upload_copy_readback() {
    let backend = create_backend();
    let pattern: [u32; 8] = [
        0xDEAD_BEEF,
        0x1234_5678,
        0xCAFE_BABE,
        0x0BAD_F00D,
        0xFEED_FACE,
        0x8BAD_F00D,
        0x1337_C0DE,
        0xA5A5_5A5A,
    ];
    let byte_len = size_of_val(&pattern) as u64;

    let upload = backend
        .create_buffer(
            MemoryKind::Upload,
            MemoryPool::Upload,
            byte_len,
            false,
            false,
        )
        .expect("create upload buffer failed");
    let card = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, byte_len, false, false)
        .expect("create card buffer failed");
    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            byte_len,
            false,
            false,
        )
        .expect("create readback buffer failed");

    let upload_ptr = backend
        .buffer_mapped_ptr(upload)
        .expect("upload buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(pattern.as_ptr().cast::<u8>(), upload_ptr, byte_len as usize);
    }

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, card, 0, upload, 0, byte_len);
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

    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback buffer must be host-mapped");
    let mut got = [0u32; 8];
    unsafe {
        std::ptr::copy_nonoverlapping(
            readback_ptr,
            got.as_mut_ptr().cast::<u8>(),
            byte_len as usize,
        );
    }
    assert_eq!(got, pattern);

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(card);
    backend.destroy_buffer(upload);
}

#[test]
fn vk_image_clear_and_readback() {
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

    let mut footprints = [PlacedSubresourceFootprint::default(); 1];
    let total_bytes = backend.copyable_footprints(&img_desc, 0, 1, 0, &mut footprints);
    assert!(total_bytes >= 64 * 64 * 4);
    let footprint = footprints[0];

    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            total_bytes,
            false,
            false,
        )
        .expect("create readback buffer failed");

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
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
            access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
            image,
            sub: [0, 1, 0, 1, 0, 1],
            discard: true,
        }],
        &[],
    );
    backend.cmd_clear_rtv(cmd, image, &rtv, [1.0, 0.0, 0.5, 1.0], &[]);
    backend.cmd_barrier(
        cmd,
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

    let dst_loc = TextureCopyLocation::PlacedFootprint {
        buffer: readback,
        footprint,
    };
    let src_loc = TextureCopyLocation::SubresourceIndex {
        image,
        subresource: 0,
    };
    backend.cmd_copy_texture_region(cmd, &dst_loc, [0, 0, 0], &src_loc, None);

    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback buffer must be host-mapped");
    let bytes = unsafe { std::slice::from_raw_parts(ptr, total_bytes as usize) };
    let row_pitch = footprint.footprint.row_pitch as usize;
    let base = footprint.offset as usize;
    for y in 0..64usize {
        for x in 0..64usize {
            let off = base + y * row_pitch + x * 4;
            let [r, g, b, a] = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            assert!(r.abs_diff(255) <= 1, "pixel ({x},{y}) r={r}");
            assert!(g.abs_diff(0) <= 1, "pixel ({x},{y}) g={g}");
            assert!(b.abs_diff(128) <= 1, "pixel ({x},{y}) b={b}");
            assert!(a.abs_diff(255) <= 1, "pixel ({x},{y}) a={a}");
        }
    }

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(readback);
    backend.destroy_image(image);
}

#[test]
fn vk_descriptor_heap_and_sparse_bind() {
    let backend = create_backend();

    let (view_heap, view_info) = backend
        .create_descriptor_heap(DescHeapKind::View, 32)
        .expect("create view descriptor heap failed");
    assert_eq!(view_info.kind, DescHeapKind::View);
    assert_eq!(view_info.count, 32);

    let (sampler_heap, sampler_info) = backend
        .create_descriptor_heap(DescHeapKind::Sampler, 16)
        .expect("create sampler descriptor heap failed");
    assert_eq!(sampler_info.kind, DescHeapKind::Sampler);
    assert_eq!(sampler_info.count, 16);

    let buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, 1024, true, false)
        .expect("create descriptor test buffer failed");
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
        .expect("create descriptor test image failed");

    backend.write_null_srv(view_heap, 0, 4, DxgiFormat::R8G8B8A8_UNORM);
    backend.write_null_uav(view_heap, 1, 4, DxgiFormat::R8G8B8A8_UNORM);
    backend.write_srv_buffer(
        view_heap,
        2,
        buf,
        &BufferSrvDesc {
            format: DxgiFormat::UNKNOWN,
            first_element: 0,
            num_elements: 64,
            structure_byte_stride: 16,
            flags: 0,
            byte_offset: 0,
        },
    );
    backend.write_uav_buffer(
        view_heap,
        3,
        buf,
        &BufferUavDesc {
            format: DxgiFormat::UNKNOWN,
            first_element: 0,
            num_elements: 64,
            structure_byte_stride: 16,
            counter_offset_in_bytes: 0,
            flags: 0,
            counter_buffer: None,
        },
    );
    backend.write_srv_image(
        view_heap,
        4,
        img,
        &ImageSrvDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 4,
            component_mapping: ComponentMapping::DEFAULT,
            most_detailed_mip: 0,
            mip_levels: 1,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 0,
            resource_min_lod_clamp: 0.0,
        },
    );
    backend.write_uav_image(
        view_heap,
        5,
        img,
        &ImageUavDesc {
            format: DxgiFormat::R8G8B8A8_UNORM,
            dimension: 4,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
            plane_slice: 0,
        },
    );
    backend.write_sampler(
        sampler_heap,
        0,
        &SamplerDesc {
            filter: 0x15,
            address_u: 3,
            address_v: 3,
            address_w: 3,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: f32::MAX,
        },
    );

    backend.copy_descriptors_simple(view_heap, 8, view_heap, 0, 6);
    backend.copy_descriptors_simple(sampler_heap, 4, sampler_heap, 0, 1);

    if backend.capabilities().tiled_resources_tier > 0 {
        let sparse_bytes = 4 * SPARSE_TILE_BYTES;
        let sparse_buf = backend
            .create_reserved_buffer(sparse_bytes, 0)
            .expect("create_reserved_buffer failed");
        let heap = backend
            .create_heap(
                MemoryKind::Card,
                MemoryPool::RayTracing,
                sparse_bytes,
                false,
            )
            .expect("create_heap for sparse bind failed");
        let fence = backend.create_fence(0).expect("create_fence failed");

        let map_op = SparseBindOp {
            buffer: sparse_buf,
            tile_offset: 0,
            tile_count: 4,
            heap: Some((heap, 0)),
        };
        backend
            .queue_bind_sparse(QueueKind::Graphics, &[map_op], None, Some((fence, 1)))
            .expect("queue_bind_sparse map failed");
        assert!(
            backend
                .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
                .expect("fence_wait_cpu map failed"),
            "sparse map fence timed out"
        );

        let unmap_op = SparseBindOp {
            buffer: sparse_buf,
            tile_offset: 0,
            tile_count: 4,
            heap: None,
        };
        backend
            .queue_bind_sparse(
                QueueKind::Graphics,
                &[unmap_op],
                Some((fence, 1)),
                Some((fence, 2)),
            )
            .expect("queue_bind_sparse unmap failed");
        assert!(
            backend
                .fence_wait_cpu(fence, 2, FENCE_TIMEOUT_NS)
                .expect("fence_wait_cpu unmap failed"),
            "sparse unmap fence timed out"
        );

        backend.destroy_fence(fence);
        backend.destroy_buffer(sparse_buf);
        backend.destroy_heap(heap);
    }

    backend.destroy_image(img);
    backend.destroy_buffer(buf);
    backend.destroy_descriptor_heap(sampler_heap);
    backend.destroy_descriptor_heap(view_heap);
}

#[test]
fn vk_timestamp_query_and_clock() {
    let backend = create_backend();
    let pool = backend
        .create_query_pool(QueryKind::Timestamp, 2)
        .expect("create_query_pool failed");
    let readback = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 16, false, false)
        .expect("create readback buffer failed");

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_write_timestamp(cmd, pool, 0);
    backend.cmd_write_timestamp(cmd, pool, 1);
    backend.cmd_resolve_query_data(cmd, pool, QueryKind::Timestamp, 0, 2, readback, 0);

    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback buffer must be host-mapped");
    let mut timestamps = [0u64; 2];
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, timestamps.as_mut_ptr().cast::<u8>(), 16);
    }
    assert!(
        timestamps[1] >= timestamps[0],
        "expected monotonic timestamps: {:?}",
        timestamps
    );

    let (_gpu_now, hz) = backend
        .queue_clock(QueueKind::Graphics)
        .expect("queue_clock(Graphics) returned None");
    assert!(hz > 0, "expected positive GPU clock frequency, got {hz}");

    backend.destroy_cmd_list(cmd);
    backend.destroy_query_pool(pool);
    backend.destroy_buffer(readback);
}

#[test]
fn vk_rt_prebuild_and_blas() {
    let backend = create_backend();
    if backend.capabilities().raytracing_tier == 0 {
        return;
    }

    let vertices: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let vb_bytes = size_of_val(&vertices) as u64;
    let vb = backend
        .create_buffer(
            MemoryKind::Upload,
            MemoryPool::RayTracing,
            vb_bytes,
            false,
            true,
        )
        .expect("create vertex buffer failed");
    let vb_ptr = backend
        .buffer_mapped_ptr(vb)
        .expect("vertex buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(vertices.as_ptr().cast::<u8>(), vb_ptr, vb_bytes as usize);
    }
    let vb_va = backend.buffer_gpu_address(vb);
    assert_ne!(vb_va, 0, "vertex buffer GPU VA must be non-zero");

    let inputs = AccelStructInputs::BottomLevel {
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
    let flags = AccelStructBuildFlags::PREFER_FAST_TRACE.0;

    let prebuild = backend
        .rt_prebuild_info(&inputs, flags)
        .expect("rt_prebuild_info failed");
    assert!(prebuild.result_data_max_size > 0);
    assert!(prebuild.scratch_data_size > 0);

    let as_size = prebuild.result_data_max_size.max(256);
    let as_buf = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::RayTracing,
            as_size,
            true,
            true,
        )
        .expect("create AS backing buffer failed");
    // Pad by 256 bytes so the aligned scratch device address satisfies Vulkan's alignment requirement.
    let scratch_alloc = prebuild.scratch_data_size.saturating_add(256);
    let scratch_buf = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::RayTracing,
            scratch_alloc,
            true,
            true,
        )
        .expect("create scratch buffer failed");
    let raw_scratch_va = backend.buffer_gpu_address(scratch_buf);
    assert_ne!(raw_scratch_va, 0, "scratch buffer GPU VA must be non-zero");
    let scratch_va = (raw_scratch_va + 255) & !255;

    let blas = backend
        .create_accel_struct(AccelStructLevel::BottomLevel, as_buf, 0, as_size)
        .expect("create_accel_struct failed");

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_build_accel_struct(cmd, blas, None, &inputs, flags, scratch_va, None);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    assert_ne!(
        backend.accel_struct_gpu_address(blas),
        0,
        "BLAS GPU device address must be non-zero"
    );

    backend.destroy_cmd_list(cmd);
    backend.destroy_accel_struct(blas);
    backend.destroy_buffer(scratch_buf);
    backend.destroy_buffer(as_buf);
    backend.destroy_buffer(vb);
}

const BATCH_TRI_COUNTS: [u32; 8] = [1, 3, 7, 16, 33, 64, 129, 200];
const SENTINEL: u64 = 0xA5A5_A5A5_A5A5_A5A5;

fn align256(v: u64) -> u64 {
    (v + 255) & !255
}

fn blas_inputs(vb_va: u64, tris: u32) -> AccelStructInputs {
    AccelStructInputs::BottomLevel {
        geometries: vec![RtTriangleGeometry {
            transform_va: 0,
            index_format: DxgiFormat::UNKNOWN,
            vertex_format: DxgiFormat::R32G32B32_FLOAT,
            index_count: 0,
            vertex_count: tris * 3,
            index_buffer_va: 0,
            vertex_buffer_va: vb_va,
            vertex_stride: size_of::<[f32; 3]>() as u64,
            flags: 1,
        }],
    }
}

fn create_as(backend: &VulkanBackend, size: u64) -> (BufferId, AccelStructHandle) {
    let buf = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::RayTracing,
            align256(size).max(256),
            true,
            true,
        )
        .expect("create AS backing buffer failed");
    let accel = backend
        .create_accel_struct(AccelStructLevel::BottomLevel, buf, 0, size.max(256))
        .expect("create_accel_struct failed");
    (buf, accel)
}

fn create_sentinel_readback(backend: &VulkanBackend, slots: usize) -> BufferId {
    let buf = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            slots as u64 * 8,
            false,
            false,
        )
        .expect("create readback buffer failed");
    let ptr = backend
        .buffer_mapped_ptr(buf)
        .expect("readback buffer must be host-mapped")
        .cast::<u64>();
    for i in 0..slots {
        unsafe { ptr.add(i).write_unaligned(SENTINEL) };
    }
    buf
}

fn read_u64s(backend: &VulkanBackend, buf: BufferId, slots: usize) -> Vec<u64> {
    let ptr = backend
        .buffer_mapped_ptr(buf)
        .expect("readback buffer must be host-mapped")
        .cast::<u64>();
    (0..slots)
        .map(|i| unsafe { ptr.add(i).read_unaligned() })
        .collect()
}

fn record_submit(backend: &VulkanBackend, record: impl FnOnce(CmdListHandle)) {
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    record(cmd);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
}

#[test]
fn vk_rt_batched_blas_builds_match_individual_compacted_sizes() {
    let backend = create_backend();
    if backend.capabilities().raytracing_tier == 0 {
        return;
    }
    let n = BATCH_TRI_COUNTS.len();
    let max_tris = *BATCH_TRI_COUNTS.iter().max().unwrap() as usize;

    let mut vertices: Vec<[f32; 3]> = Vec::with_capacity(max_tris * 3);
    for k in 0..max_tris {
        let x = (k % 20) as f32 * 2.0;
        let y = (k / 20) as f32 * 2.0;
        let z = (k % 7) as f32 * 0.25;
        vertices.push([x, y, z]);
        vertices.push([x + 1.0, y, z + 0.1]);
        vertices.push([x, y + 1.0, z - 0.1]);
    }
    let vb_bytes = size_of_val(vertices.as_slice());
    let vb = backend
        .create_buffer(
            MemoryKind::Upload,
            MemoryPool::RayTracing,
            vb_bytes as u64,
            false,
            true,
        )
        .expect("create vertex buffer failed");
    let vb_ptr = backend
        .buffer_mapped_ptr(vb)
        .expect("vertex buffer must be host-mapped");
    unsafe { std::ptr::copy_nonoverlapping(vertices.as_ptr().cast::<u8>(), vb_ptr, vb_bytes) };
    let vb_va = backend.buffer_gpu_address(vb);
    assert_ne!(vb_va, 0, "vertex buffer GPU VA must be non-zero");

    let flags =
        (AccelStructBuildFlags::PREFER_FAST_TRACE.0) | (AccelStructBuildFlags::ALLOW_COMPACTION.0);
    let inputs: Vec<AccelStructInputs> = BATCH_TRI_COUNTS
        .iter()
        .map(|&t| blas_inputs(vb_va, t))
        .collect();
    let prebuilds: Vec<_> = inputs
        .iter()
        .map(|i| {
            backend
                .rt_prebuild_info(i, flags)
                .expect("rt_prebuild_info failed")
        })
        .collect();
    let scratch_total = 256
        + prebuilds
            .iter()
            .map(|p| align256(p.scratch_data_size))
            .sum::<u64>();
    let scratch_buf = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::RayTracing,
            scratch_total,
            true,
            true,
        )
        .expect("create scratch buffer failed");
    let mut next_va = align256(backend.buffer_gpu_address(scratch_buf));
    assert_ne!(next_va, 0, "scratch buffer GPU VA must be non-zero");
    let scratch_vas: Vec<u64> = prebuilds
        .iter()
        .map(|p| {
            let va = next_va;
            next_va += align256(p.scratch_data_size);
            va
        })
        .collect();

    // Path A: individual builds with per-build postbuild compacted size.
    let readback_a = create_sentinel_readback(&backend, n);
    let a_as: Vec<_> = prebuilds
        .iter()
        .map(|p| create_as(&backend, p.result_data_max_size))
        .collect();
    record_submit(&backend, |cmd| {
        for i in 0..n {
            backend.cmd_build_accel_struct(
                cmd,
                a_as[i].1,
                None,
                &inputs[i],
                flags,
                scratch_vas[i],
                Some((readback_a, 8 * i as u64)),
            );
        }
    });
    let sizes_a = read_u64s(&backend, readback_a, n);

    // Path B: one batched build and one batched compacted-size write.
    let readback_b = create_sentinel_readback(&backend, n);
    let b_as: Vec<_> = prebuilds
        .iter()
        .map(|p| create_as(&backend, p.result_data_max_size))
        .collect();
    let b_handles: Vec<AccelStructHandle> = b_as.iter().map(|a| a.1).collect();
    record_submit(&backend, |cmd| {
        let builds: Vec<AccelStructBuild<'_>> = (0..n)
            .map(|i| AccelStructBuild {
                dst: b_handles[i],
                src: None,
                inputs: &inputs[i],
                flags,
                scratch_va: scratch_vas[i],
            })
            .collect();
        backend.cmd_build_accel_structs(cmd, &builds);
        backend.cmd_write_accel_struct_compacted_sizes(cmd, &b_handles, readback_b, 0);
    });
    let sizes_b = read_u64s(&backend, readback_b, n);

    for (i, p) in prebuilds.iter().enumerate() {
        let max = p.result_data_max_size;
        for (name, s) in [("individual", sizes_a[i]), ("batched", sizes_b[i])] {
            assert!(s > 0 && s <= max, "{name} size[{i}]={s} out of (0, {max}]");
        }
    }
    assert_eq!(
        sizes_a, sizes_b,
        "batched compacted sizes must match individual builds"
    );

    // Compact each batched BLAS into an exactly sized destination.
    let compact_as: Vec<_> = sizes_b.iter().map(|&s| create_as(&backend, s)).collect();
    record_submit(&backend, |cmd| {
        for i in 0..n {
            backend.cmd_copy_accel_struct(
                cmd,
                compact_as[i].1,
                b_handles[i],
                AccelStructCopyMode::Compact,
            );
        }
    });
    for (i, c) in compact_as.iter().enumerate() {
        let va = backend.accel_struct_gpu_address(c.1);
        assert_ne!(va, 0, "compacted BLAS {i} GPU address must be non-zero");
    }

    // Gap semantics: unbuilt, non-compactable and destroyed structures keep the sentinel.
    let (unbuilt_buf, unbuilt) = create_as(&backend, prebuilds[0].result_data_max_size);
    let (dead_buf, dead) = create_as(&backend, 256);
    backend.destroy_accel_struct(dead);
    let plain_flags = AccelStructBuildFlags::PREFER_FAST_TRACE.0;
    let plain_prebuild = backend
        .rt_prebuild_info(&inputs[3], plain_flags)
        .expect("rt_prebuild_info failed");
    let (plain_buf, plain) = create_as(&backend, plain_prebuild.result_data_max_size);
    assert!(plain_prebuild.scratch_data_size <= align256(prebuilds[3].scratch_data_size));
    let gap_handles = [
        b_handles[0],
        unbuilt,
        b_handles[2],
        plain,
        dead,
        b_handles[5],
    ];
    let readback_misc = create_sentinel_readback(&backend, 8);
    record_submit(&backend, |cmd| {
        let (va, ins) = (scratch_vas[3], &inputs[3]);
        backend.cmd_build_accel_struct(cmd, plain, None, ins, plain_flags, va, None);
        backend.cmd_write_accel_struct_compacted_sizes(cmd, &gap_handles, readback_misc, 0);
    });
    let gap = read_u64s(&backend, readback_misc, gap_handles.len());
    assert_eq!(gap[0], sizes_b[0], "slot 0 must hold built0 size");
    assert_eq!(gap[1], SENTINEL, "unbuilt slot must stay untouched");
    assert_eq!(gap[2], sizes_b[2], "slot 2 must hold built2 size");
    assert_eq!(gap[3], SENTINEL, "non-compactable slot must stay untouched");
    assert_eq!(gap[4], SENTINEL, "destroyed slot must stay untouched");
    assert_eq!(gap[5], sizes_b[5], "slot 5 must hold built5 size");

    // Defensive aliasing: two batch elements share one dst; the later element must win.
    let alias_size = prebuilds[2]
        .result_data_max_size
        .max(prebuilds[5].result_data_max_size);
    let (alias_buf, alias) = create_as(&backend, alias_size);
    record_submit(&backend, |cmd| {
        let builds = [2usize, 5].map(|i| AccelStructBuild {
            dst: alias,
            src: None,
            inputs: &inputs[i],
            flags,
            scratch_va: scratch_vas[i],
        });
        backend.cmd_build_accel_structs(cmd, &builds);
        backend.cmd_write_accel_struct_compacted_sizes(cmd, &[alias], readback_misc, 56);
    });
    assert_eq!(
        read_u64s(&backend, readback_misc, 8)[7],
        sizes_a[5],
        "aliased dst must end up as the second element's build"
    );

    let extras = [
        (alias_buf, alias),
        (plain_buf, plain),
        (unbuilt_buf, unbuilt),
    ];
    for (buf, accel) in extras.into_iter().chain(compact_as).chain(b_as).chain(a_as) {
        backend.destroy_accel_struct(accel);
        backend.destroy_buffer(buf);
    }
    for buf in [
        dead_buf,
        readback_misc,
        readback_b,
        readback_a,
        scratch_buf,
        vb,
    ] {
        backend.destroy_buffer(buf);
    }
}

#[test]
fn vk_headless_swapchain_present() {
    let backend = create_backend();
    let sc = backend
        .create_swapchain(128, 128, DxgiFormat::R8G8B8A8_UNORM, false)
        .expect("create_swapchain failed");
    assert_eq!(backend.swapchain_client_size(sc), Some([128, 128]));

    let src_desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let src = backend
        .create_image(
            MemoryPool::Textures,
            &src_desc,
            BarrierLayout::UNDEFINED.0,
            &[],
            None,
        )
        .expect("create src image failed");
    let rtv = RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    };

    let (idx0, back0) = backend
        .swapchain_acquire_next(sc)
        .expect("swapchain_acquire_next 0 failed");
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_barrier(
        cmd,
        &[],
        &[
            TextureBarrier {
                sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
                access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
                layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
                image: src,
                sub: [0, 1, 0, 1, 0, 1],
                discard: true,
            },
            TextureBarrier {
                sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
                access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
                layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
                image: back0,
                sub: [0, 1, 0, 1, 0, 1],
                discard: true,
            },
        ],
        &[],
    );
    backend.cmd_clear_rtv(cmd, src, &rtv, [0.25, 0.5, 0.75, 1.0], &[]);
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::PIXEL_SHADING.0],
            access: [
                BarrierAccess::RENDER_TARGET.0,
                BarrierAccess::SHADER_RESOURCE.0,
            ],
            layout: [
                BarrierLayout::RENDER_TARGET.0,
                BarrierLayout::SHADER_RESOURCE.0,
            ],
            image: src,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    backend.cmd_present_plane(
        cmd,
        back0,
        [128, 128],
        DxgiFormat::R8G8B8A8_UNORM,
        src,
        DxgiFormat::R8G8B8A8_UNORM,
        false,
        1.0,
        200.0,
        0,
    );
    submit_and_wait(&backend, QueueKind::Graphics, cmd);
    let status0 = backend
        .swapchain_present(sc, idx0, false, 1)
        .expect("swapchain_present 0 failed");
    assert_eq!(status0, PresentStatus::Ok);

    let (idx1, back1) = backend
        .swapchain_acquire_next(sc)
        .expect("swapchain_acquire_next 1 failed");
    assert_ne!(idx0, idx1);
    assert_ne!(back0, back1);
    let status1 = backend
        .swapchain_present(sc, idx1, false, 2)
        .expect("swapchain_present 1 failed");
    assert_eq!(status1, PresentStatus::Ok);

    backend
        .resize_swapchain(sc, 256, 256, DxgiFormat::R8G8B8A8_UNORM, false)
        .expect("resize_swapchain failed");
    assert_eq!(backend.swapchain_client_size(sc), Some([256, 256]));

    let (idx2, back2) = backend
        .swapchain_acquire_next(sc)
        .expect("swapchain_acquire_next after resize failed");
    backend
        .open_cmd_list(cmd)
        .expect("open_cmd_list after resize failed");
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
            access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
            layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
            image: back2,
            sub: [0, 1, 0, 1, 0, 1],
            discard: true,
        }],
        &[],
    );
    backend.cmd_clear_rtv(cmd, back2, &rtv, [0.1, 0.2, 0.3, 1.0], &[]);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);
    let status2 = backend
        .swapchain_present(sc, idx2, false, 3)
        .expect("swapchain_present after resize failed");
    assert_eq!(status2, PresentStatus::Ok);

    backend.destroy_cmd_list(cmd);
    backend.destroy_image(src);
    backend.destroy_swapchain(sc);
}
