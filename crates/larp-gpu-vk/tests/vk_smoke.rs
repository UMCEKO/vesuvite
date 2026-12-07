#![cfg(target_os = "linux")]

use std::sync::Arc;

use larp_gpu_abi::{
    AccelStructBuildFlags, AccelStructInputs, AccelStructLevel, BarrierAccess, BarrierLayout,
    BarrierSync, BlendDesc, BufferBarrier, BufferSrvDesc, BufferUavDesc, CbvDesc, CmdListHandle,
    ComponentMapping, ComputePipelineDesc, CopyBufferRegion, DepthStencilDesc, DepthStencilDesc1,
    DepthStencilOpDesc,
    DescHeapKind, DsvDesc, DxgiFormat, GraphicsPipelineDesc, HostBackend, ImageSrvDesc,
    ImageUavDesc, IndexBufferView, IndexStripCut, IndirectKind, LegacyBarrier, MemoryKind,
    MemoryPool,
    PlacedSubresourceFootprint, PresentStatus, PrimitiveTopology, PrimitiveTopologyType, QueryKind,
    QueueKind, RasterizerDesc, Rect, ResourceDesc, ResourceState, RtFormatArray,
    RtTriangleGeometry, RtvDesc, SampleDesc, SamplerDesc, ShaderBytecode, ShaderStage,
    ShaderTarget, SparseBindOp, StageBindingSchema, StaticSamplerDesc, TextureBarrier,
    TextureCopyLocation, VertexBufferView, Viewport,
};
use larp_gpu_vk::VulkanBackend;
use larp_gpu_vk::cmd::CmdManager;
use larp_gpu_vk::descriptors::{DescriptorManager, resolve_cbv_range};
use larp_gpu_vk::device::VkDevice;
use larp_gpu_vk::instance::{VkInstance, WindowSurfaceDesc};
use larp_gpu_vk::memory::MemoryManager;
use larp_gpu_vk::pipeline::PipelineManager;
use larp_gpu_vk::prof::GpuProfiler;
use larp_gpu_vk::resource::ResourceStore;
use larp_gpu_vk::rt::RtManager;
use larp_gpu_vk::shaders::InternalShaders;
use larp_gpu_vk::timing::TimingManager;

const FENCE_TIMEOUT_NS: u64 = 5_000_000_000;
const DIM_TEXTURE2D: u32 = 3;
const FLAG_ALLOW_RENDER_TARGET: u32 = 0x1;
const FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x2;
const FLAG_ALLOW_UNORDERED_ACCESS: u32 = 0x4;
const SPARSE_TILE_BYTES: u64 = 64 << 10;

fn create_backend() -> VulkanBackend {
    VulkanBackend::new(WindowSurfaceDesc::Headless)
        .expect("failed to initialize headless VulkanBackend")
}

fn submit_and_wait(backend: &VulkanBackend, queue: QueueKind, cmd: CmdListHandle) {
    let fence = backend.create_fence(0).expect("create_fence failed");
    backend.close_cmd_list(cmd).expect("close_cmd_list failed");
    backend
        .queue_submit(queue, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    let signaled = backend
        .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
        .expect("fence_wait_cpu failed");
    assert!(signaled, "GPU fence timed out");
    assert!(backend.fence_completed_value(fence) >= 1);
    backend.destroy_fence(fence);
}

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

    let vs_spv = include_bytes!("../src/shaders/depth_plane.vert.spv");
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

#[test]
fn vk_pipeline_cache_save_and_reload() {
    let dir = std::env::temp_dir().join(format!("larp-vk-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cs_spv = include_bytes!("../src/shaders/indirect_clamp.comp.spv");
    let desc = ComputePipelineDesc {
        cs: ShaderBytecode {
            target: ShaderTarget::Spirv,
            stage: ShaderStage::Compute,
            bytes: Arc::from(cs_spv.as_slice()),
            hash: 0xCACE_CAFE_0001,
            required_subgroup_size: None,
        },
        schema: StageBindingSchema::default(),
        cache_key: 0xCACE_CAFE_0001,
    };

    let uuid_hex = {
        let backend = create_backend();
        backend.pipeline_cache_set_dir(&dir);
        let p1 = backend
            .create_compute_pipeline(&desc)
            .expect("create_compute_pipeline 1 failed");
        let p2 = backend
            .create_compute_pipeline(&desc)
            .expect("create_compute_pipeline 2 failed");
        backend.pipeline_cache_flush();
        backend.destroy_pipeline(p1);
        backend.destroy_pipeline(p2);
        backend.pipeline_cache_uuid_hex().expect("uuid hex")
    };

    let cache_file = dir.join(format!("vk-pipeline-cache-{uuid_hex}.bin"));
    let meta = std::fs::metadata(&cache_file).expect("vk-pipeline-cache-<uuid>.bin missing");
    assert!(meta.len() >= 32, "vk-pipeline-cache-<uuid>.bin too small: {}", meta.len());

    {
        let backend = create_backend();
        backend.pipeline_cache_set_dir(&dir);
        let p3 = backend
            .create_compute_pipeline(&desc)
            .expect("create_compute_pipeline reload failed");
        backend.destroy_pipeline(p3);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn vk_pipeline_cache_cross_device_hit_and_no_bloat() {
    use ash::vk;
    use std::time::Instant;

    let dir = std::path::PathBuf::from(format!(
        "/projects/.hz-tmp/larp-vk/cache-hit-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);

    let s0 = StaticSamplerDesc {
        shader_register: 0,
        register_space: 0,
        shader_visibility: 0,
        filter: 0x15,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let s1 = StaticSamplerDesc {
        shader_register: 1,
        filter: 0x0,
        ..s0
    };

    let real_spv_path =
        std::path::Path::new("/projects/gta-larp/target/shader-replace-spv/be1e7049f0bd75d0.compute.spv");
    let (spv_bytes, label) = if let Ok(bytes) = std::fs::read(real_spv_path) {
        (bytes, "real-80kb-compute")
    } else {
        (
            include_bytes!("../src/shaders/indirect_clamp.comp.spv").to_vec(),
            "indirect_clamp",
        )
    };

    let desc_a = ComputePipelineDesc {
        cs: ShaderBytecode {
            target: ShaderTarget::Spirv,
            stage: ShaderStage::Compute,
            bytes: Arc::from(spv_bytes.as_slice()),
            hash: 0xCACE_CAFE_0002,
            required_subgroup_size: None,
        },
        schema: StageBindingSchema {
            static_samplers: vec![s0, s1],
            ..StageBindingSchema::default()
        },
        cache_key: 0xCACE_CAFE_0002,
    };

    let t_cold = Instant::now();
    let uuid_hex = {
        let backend = create_backend();
        backend.pipeline_cache_set_dir(&dir);
        let p = backend
            .create_compute_pipeline(&desc_a)
            .expect("cold create_compute_pipeline failed");
        backend.pipeline_cache_flush();
        backend.destroy_pipeline(p);
        backend.pipeline_cache_uuid_hex().expect("uuid hex")
    };
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let cache_file = dir.join(format!("vk-pipeline-cache-{uuid_hex}.bin"));
    let blob_a = std::fs::read(&cache_file).expect("vk-pipeline-cache-<uuid>.bin missing");
    assert!(blob_a.len() >= 32, "cache blob too small: {}", blob_a.len());

    // Load into a completely fresh VkInstance + VkDevice + VkPipelineCache and verify strict hit.
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))
        .expect("DescriptorManager::new failed");

    let cache_info = vk::PipelineCacheCreateInfo::default().initial_data(&blob_a);
    let cache_b = unsafe { device.raw.create_pipeline_cache(&cache_info, None) }
        .expect("create_pipeline_cache B failed");

    // Pass static samplers in reversed order to verify canonical ordering hits the same cache key.
    let (layout, _, _) = descriptors
        .create_pipeline_layout(&[s1, s0], &[])
        .expect("create_pipeline_layout failed");

    let words: Vec<u32> = spv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mod_info = vk::ShaderModuleCreateInfo::default().code(&words);
    let module = unsafe { device.raw.create_shader_module(&mod_info, None) }
        .expect("create_shader_module failed");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let create_info = [vk::ComputePipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED)
        .stage(stage)
        .layout(layout)];

    let t_warm = Instant::now();
    let warm_res = unsafe { device.raw.create_compute_pipelines(cache_b, &create_info, None) };
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

    unsafe { device.raw.destroy_shader_module(module, None) };
    let pipes = warm_res.expect("expected VkPipelineCache HIT with FAIL_ON_PIPELINE_COMPILE_REQUIRED");
    let pipe = pipes[0];
    assert_ne!(pipe, vk::Pipeline::null());

    let blob_b = unsafe { device.raw.get_pipeline_cache_data(cache_b) }
        .expect("get_pipeline_cache_data B failed");
    eprintln!(
        "vk_pipeline_cache_cross_device_hit ({label}): cold={cold_ms:.1}ms warm={warm_ms:.2}ms blob_a={} blob_b={}",
        blob_a.len(),
        blob_b.len()
    );
    assert_eq!(
        blob_b.len(),
        blob_a.len(),
        "VkPipelineCache grew on cache hit: {} -> {}",
        blob_a.len(),
        blob_b.len()
    );

    unsafe {
        device.raw.destroy_pipeline(pipe, None);
        device.raw.destroy_pipeline_cache(cache_b, None);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

fn minimal_frag_spv() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 14, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (6 << 16) | 15, 4, 4, 0x6E69_616D, 0, 9,
        (3 << 16) | 16, 4, 7,
        (4 << 16) | 71, 9, 30, 0,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (3 << 16) | 22, 6, 32,
        (4 << 16) | 23, 7, 6, 4,
        (4 << 16) | 32, 8, 3, 7,
        (4 << 16) | 59, 8, 9, 3,
        (4 << 16) | 43, 6, 10, 0x3F80_0000,
        (4 << 16) | 43, 6, 11, 0x3F00_0000,
        (7 << 16) | 44, 7, 12, 10, 11, 11, 10,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (3 << 16) | 62, 9, 12,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

#[test]
fn vk_gpl_dynamic_state_and_independent_stage_layouts() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    if !device.has_gpl {
        return;
    }
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(
        DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))
            .expect("DescriptorManager::new failed"),
    );
    let pipelines = Arc::new(
        PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors))
            .expect("PipelineManager::new failed"),
    );
    let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders"));
    let rt = Arc::new(RtManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
    ));
    let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
    let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
    let cmd_mgr = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        rt,
        shaders,
        timing,
        prof,
    )
    .expect("CmdManager::new failed");

    let s0 = StaticSamplerDesc {
        shader_register: 0,
        register_space: 0,
        shader_visibility: 0,
        filter: 0x15,
        address_u: 3,
        address_v: 3,
        address_w: 3,
        mip_lod_bias: 0.0,
        max_anisotropy: 1,
        comparison_func: 1,
        border_color: 0,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let s1 = StaticSamplerDesc {
        shader_register: 1,
        filter: 0x0,
        ..s0
    };

    let vs_spv: Arc<[u8]> = Arc::from(include_bytes!("../src/shaders/depth_plane.vert.spv").as_slice());
    let ps_spv: Arc<[u8]> = Arc::from(minimal_frag_spv());
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;

    let make_desc = |cull_mode: u32,
                     front_ccw: i32,
                     depth_bias: i32,
                     depth_enable: i32,
                     stencil_enable: i32,
                     s0_samplers: Vec<StaticSamplerDesc>,
                     ps_samplers: Vec<StaticSamplerDesc>| GraphicsPipelineDesc {
        vs: Some(ShaderBytecode {
            target: ShaderTarget::Spirv,
            stage: ShaderStage::Vertex,
            bytes: Arc::clone(&vs_spv),
            hash: 0x6770_6C5F_0001,
            required_subgroup_size: None,
        }),
        ms: None,
        ps: Some(ShaderBytecode {
            target: ShaderTarget::Spirv,
            stage: ShaderStage::Pixel,
            bytes: Arc::clone(&ps_spv),
            hash: 0x6770_6C5F_0002,
            required_subgroup_size: None,
        }),
        gs: None,
        stage0_schema: StageBindingSchema {
            static_samplers: s0_samplers,
            ..StageBindingSchema::default()
        },
        ps_schema: StageBindingSchema {
            static_samplers: ps_samplers,
            ..StageBindingSchema::default()
        },
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc {
            fill_mode: 3,
            cull_mode,
            front_counter_clockwise: front_ccw,
            depth_bias,
            depth_bias_clamp: if depth_bias != 0 { 0.01 } else { 0.0 },
            slope_scaled_depth_bias: if depth_bias != 0 { 1.5 } else { 0.0 },
            depth_clip_enable: 1,
            ..RasterizerDesc::default()
        },
        depth_stencil: DepthStencilDesc1 {
            base: DepthStencilDesc {
                depth_enable,
                depth_write_mask: depth_enable as u32,
                depth_func: if depth_enable != 0 { 2 } else { 8 },
                stencil_enable,
                stencil_read_mask: if stencil_enable != 0 { 0x0F } else { 0xFF },
                stencil_write_mask: if stencil_enable != 0 { 0xF0 } else { 0xFF },
                front_face: DepthStencilOpDesc {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 1,
                    stencil_pass_op: if stencil_enable != 0 { 3 } else { 1 },
                    stencil_func: if stencil_enable != 0 { 4 } else { 8 },
                },
                back_face: DepthStencilOpDesc {
                    stencil_fail_op: 1,
                    stencil_depth_fail_op: 2,
                    stencil_pass_op: 1,
                    stencil_func: 8,
                },
            },
            depth_bounds_test_enable: 0,
        },
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: SampleDesc::default(),
        quad_mask: None,
        cache_key: 0x6770_6C5F_0001,
    };

    let p1 = pipelines
        .create_graphics_pipeline(&make_desc(2, 0, 1, 1, 1, vec![s0], vec![s0]))
        .expect("p1 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));

    // Different dynamic raster/DS state + same VS samplers + different PS samplers => pre_rast_libs stays 1.
    let p2 = pipelines
        .create_graphics_pipeline(&make_desc(3, 1, 0, 0, 0, vec![s0], vec![s0, s1]))
        .expect("p2 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 2));

    // Different VS samplers + same PS samplers as p1 + different DS state => frag_libs stays 2.
    let p3 = pipelines
        .create_graphics_pipeline(&make_desc(1, 0, 0, 0, 1, vec![s0, s1], vec![s0]))
        .expect("p3 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (2, 2));

    // Same stage samplers as p1 + all dynamic raster/DS states changed => both library counts stay (2, 2).
    let mut d4 = make_desc(1, 1, 0, 0, 0, vec![s0], vec![s0]);
    d4.sample_mask = 0x1;
    let p4 = pipelines.create_graphics_pipeline(&d4).expect("p4 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (2, 2));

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
    let rt_img = resources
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

    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_clear_rtv(cmd, rt_img, &rtv, [0.0, 0.0, 0.0, 1.0], &[]);
    cmd_mgr.cmd_set_render_targets(cmd, &[(rt_img, rtv)], None);
    cmd_mgr.cmd_set_viewports(
        cmd,
        &[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 32.0,
            height: 32.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }],
    );
    cmd_mgr.cmd_set_scissors(
        cmd,
        &[Rect {
            left: 0,
            top: 0,
            right: 32,
            bottom: 32,
        }],
    );
    for p in [p1, p2, p3, p4] {
        cmd_mgr.cmd_set_pipeline(cmd, p);
        cmd_mgr.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    }
    cmd_mgr.close_cmd_list(cmd).expect("close_cmd_list failed");
    let fence = device.create_fence(0).expect("create_fence failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("fence_wait_cpu failed")
    );

    device.destroy_fence(fence);
    cmd_mgr.destroy_cmd_list(cmd);
    resources.destroy_image(rt_img);
    for p in [p1, p2, p3, p4] {
        pipelines.destroy_pipeline(p);
    }
}

#[test]
fn vk_warm_graphics_pipeline_precompiles_gpl_stages_only() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    if !device.has_gpl {
        return;
    }
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(
        DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))
            .expect("DescriptorManager::new failed"),
    );
    let pipelines = Arc::new(
        PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors))
            .expect("PipelineManager::new failed"),
    );
    let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders"));
    let rt = Arc::new(RtManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
    ));
    let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
    let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
    let cmd_mgr = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        rt,
        shaders,
        timing,
        prof,
    )
    .expect("CmdManager::new failed");

    let vs_spv: Arc<[u8]> = Arc::from(include_bytes!("../src/shaders/depth_plane.vert.spv").as_slice());
    let ps_spv: Arc<[u8]> = Arc::from(minimal_frag_spv());
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;

    let desc = GraphicsPipelineDesc {
        vs: Some(ShaderBytecode {
            target: ShaderTarget::Spirv,
            stage: ShaderStage::Vertex,
            bytes: vs_spv,
            hash: 0x7761_726D_0001,
            required_subgroup_size: None,
        }),
        ms: None,
        ps: Some(ShaderBytecode {
            target: ShaderTarget::Spirv,
            stage: ShaderStage::Pixel,
            bytes: ps_spv,
            hash: 0x7761_726D_0002,
            required_subgroup_size: None,
        }),
        gs: None,
        stage0_schema: StageBindingSchema::default(),
        ps_schema: StageBindingSchema::default(),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc {
            fill_mode: 3,
            cull_mode: 3,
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
        cache_key: 0x7761_726D_0001,
    };

    pipelines
        .warm_graphics_pipeline(&desc)
        .expect("warm_graphics_pipeline 1 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));
    assert_eq!(pipelines.pipeline_count(), 0);

    // Repeat warm with different dynamic cull mode and normalized 1x MSAA sample_mask (0x1 vs u32::MAX).
    let mut desc2 = desc.clone();
    desc2.rasterizer.cull_mode = 2;
    desc2.sample_mask = 0x1;
    pipelines
        .warm_graphics_pipeline(&desc2)
        .expect("warm_graphics_pipeline 2 failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));
    assert_eq!(pipelines.pipeline_count(), 0);

    // Subsequent create_graphics_pipeline reuses warmed stage libraries and draws cleanly.
    let p = pipelines
        .create_graphics_pipeline(&desc2)
        .expect("create_graphics_pipeline after warm failed");
    assert_eq!(pipelines.gpl_lib_counts(), (1, 1));
    assert_eq!(pipelines.pipeline_count(), 1);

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
    let rt_img = resources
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
    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_clear_rtv(cmd, rt_img, &rtv, [0.0, 0.0, 0.0, 1.0], &[]);
    cmd_mgr.cmd_set_render_targets(cmd, &[(rt_img, rtv)], None);
    cmd_mgr.cmd_set_pipeline(cmd, p);
    cmd_mgr.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    cmd_mgr.close_cmd_list(cmd).expect("close_cmd_list failed");
    let fence = device.create_fence(0).expect("create_fence failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("queue_submit failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("fence_wait_cpu failed")
    );

    device.destroy_fence(fence);
    cmd_mgr.destroy_cmd_list(cmd);
    resources.destroy_image(rt_img);
    pipelines.destroy_pipeline(p);
    assert_eq!(pipelines.pipeline_count(), 0);
}

#[test]
fn vk_pipeline_cache_preserves_larger_file_on_shrink() {
    let dir = std::path::PathBuf::from(format!(
        "/projects/.hz-tmp/larp-vk/cache-shrink-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cs_spv = include_bytes!("../src/shaders/indirect_clamp.comp.spv");
    let desc = ComputePipelineDesc {
        cs: ShaderBytecode {
            target: ShaderTarget::Spirv,
            stage: ShaderStage::Compute,
            bytes: Arc::from(cs_spv.as_slice()),
            hash: 0xCACE_CAFE_0099,
            required_subgroup_size: None,
        },
        schema: StageBindingSchema::default(),
        cache_key: 0xCACE_CAFE_0099,
    };

    let uuid_hex = {
        let backend = create_backend();
        backend.pipeline_cache_set_dir(&dir);
        let p = backend
            .create_compute_pipeline(&desc)
            .expect("create_compute_pipeline failed");
        backend.pipeline_cache_flush();
        backend.destroy_pipeline(p);
        backend.pipeline_cache_uuid_hex().expect("uuid hex")
    };

    let cache_file = dir.join(format!("vk-pipeline-cache-{uuid_hex}.bin"));
    let mut blob = std::fs::read(&cache_file).expect("vk-pipeline-cache-<uuid>.bin missing");
    assert!(blob.len() >= 32, "cache blob too small: {}", blob.len());
    blob.resize(blob.len() + 65536, 0);
    let padded_len = blob.len() as u64;
    std::fs::write(&cache_file, &blob).expect("failed to write padded cache");

    {
        let backend = create_backend();
        backend.pipeline_cache_set_dir(&dir);
        backend.pipeline_cache_flush();
        let after_len = std::fs::metadata(&cache_file)
            .expect("vk-pipeline-cache.bin missing after guarded flush")
            .len();
        assert_eq!(after_len, padded_len, "flush shrunk larger pipeline cache on disk");

        std::fs::remove_file(&cache_file).expect("failed to remove cache file");
        backend.pipeline_cache_flush();
        let recreated_len = std::fs::metadata(&cache_file)
            .expect("vk-pipeline-cache.bin not recreated after removal")
            .len();
        assert!(recreated_len >= 32, "recreated cache too small: {recreated_len}");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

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

    let vs_spv: Arc<[u8]> = Arc::from(include_bytes!("../src/shaders/depth_plane.vert.spv").as_slice());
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

fn minimal_comp_spv() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 6, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (5 << 16) | 15, 5, 4, 0x6E69_616D, 0,
        (6 << 16) | 16, 4, 17, 1, 1, 1,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

#[test]
fn vk_descriptor_frame_rollover_and_open_lists_guard() {
    struct LatencyEnvGuard(Option<String>);
    impl Drop for LatencyEnvGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.0 {
                    Some(prev) => std::env::set_var("LARP_FRAME_LATENCY", prev),
                    None => std::env::remove_var("LARP_FRAME_LATENCY"),
                }
            }
        }
    }
    let _env_guard = LatencyEnvGuard(std::env::var("LARP_FRAME_LATENCY").ok());
    unsafe {
        std::env::set_var("LARP_FRAME_LATENCY", "1");
    }
    let backend = create_backend();
    let frame_count = backend.descriptor_frame_count();
    assert!(frame_count >= 1, "expected at least 1 descriptor frame set");
    if frame_count < 2 {
        return;
    }

    let (view_heap, _) = backend
        .create_descriptor_heap(DescHeapKind::View, 32)
        .expect("create_descriptor_heap failed");
    let buf = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, 1024, true, false)
        .expect("create_buffer failed");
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
    let cs_pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Compute,
                bytes: Arc::from(minimal_comp_spv()),
                hash: 0x7732_3264_0001,
                required_subgroup_size: None,
            },
            schema: StageBindingSchema::default(),
            cache_key: 0x7732_3264_0001,
        })
        .expect("create_compute_pipeline failed");

    backend.write_srv_buffer(view_heap, 0, buf, &srv_desc);
    backend.write_uav_buffer(view_heap, 1, buf, &uav_desc);

    let cmd_pin = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create cmd_pin failed");
    backend.cmd_set_descriptor_heaps(cmd_pin, Some(view_heap), None);
    backend.cmd_set_pipeline(cmd_pin, cs_pso);

    for _ in 0..(frame_count - 1) {
        backend.advance_descriptor_frame();
    }

    let (_, _, _, skips_before_open) = backend.descriptor_frame_stats();
    backend.advance_descriptor_frame();
    let (_, _, _, skips_after_open) = backend.descriptor_frame_stats();
    assert_eq!(
        skips_after_open,
        skips_before_open + 1,
        "advance_descriptor_frame must skip while open command list pins target set"
    );

    backend
        .close_cmd_list(cmd_pin)
        .expect("close cmd_pin failed");
    backend.advance_descriptor_frame();
    let (_, _, _, skips_after_close) = backend.descriptor_frame_stats();
    assert_eq!(
        skips_after_close,
        skips_after_open + 1,
        "advance_descriptor_frame must keep skipping across closed-unsubmitted state"
    );

    backend.write_srv_buffer(view_heap, 2, buf, &srv_desc);
    backend.write_uav_buffer(view_heap, 3, buf, &uav_desc);

    let (_, replayed_before_submit, _, _) = backend.descriptor_frame_stats();
    let fence = backend.create_fence(0).expect("create_fence failed");
    let mut fence_val = 1u64;
    backend
        .queue_submit(QueueKind::Graphics, &[cmd_pin], &[], &[(fence, fence_val)])
        .expect("queue_submit cmd_pin failed");
    assert!(
        backend
            .fence_wait_cpu(fence, fence_val, FENCE_TIMEOUT_NS)
            .expect("fence_wait_cpu failed"),
        "cmd_pin fence timed out"
    );
    let (_, replayed_after_submit, _, _) = backend.descriptor_frame_stats();
    assert!(
        replayed_after_submit > replayed_before_submit,
        "submitting closed list pinned to older set must replay dirty descriptors ({replayed_before_submit} -> {replayed_after_submit})"
    );

    backend.write_srv_buffer(view_heap, 4, buf, &srv_desc);
    let (writes_before, replayed_before, _, skips_before_flip) = backend.descriptor_frame_stats();
    assert!(writes_before > 0, "expected non-zero descriptor writes");
    backend.advance_descriptor_frame();
    let (_, replayed_after_flip, _, skips_after_flip) = backend.descriptor_frame_stats();
    assert_eq!(
        skips_after_flip, skips_before_flip,
        "flip must succeed after pinned list is submitted and fence retires"
    );
    assert!(
        replayed_after_flip > replayed_before,
        "dirty descriptors must replay onto flipped set ({replayed_before} -> {replayed_after_flip})"
    );

    let cmd_unsub = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create cmd_unsub failed");
    backend.cmd_set_pipeline(cmd_unsub, cs_pso);
    backend
        .close_cmd_list(cmd_unsub)
        .expect("close cmd_unsub failed");
    backend
        .open_cmd_list(cmd_unsub)
        .expect("reopen unsubmitted cmd_unsub failed");
    backend.cmd_set_pipeline(cmd_unsub, cs_pso);
    backend
        .close_cmd_list(cmd_unsub)
        .expect("re-close cmd_unsub failed");
    backend.destroy_cmd_list(cmd_unsub);

    let (_, replayed_roll_start, _, skips_roll_start) = backend.descriptor_frame_stats();
    for i in 0..(frame_count * 2) {
        let slot = 4 + (i % 8);
        backend.write_srv_buffer(view_heap, slot, buf, &srv_desc);
        backend
            .open_cmd_list(cmd_pin)
            .expect("open cmd_pin in rollover failed");
        backend.cmd_set_pipeline(cmd_pin, cs_pso);
        backend
            .close_cmd_list(cmd_pin)
            .expect("close cmd_pin in rollover failed");
        fence_val += 1;
        backend
            .queue_submit(QueueKind::Graphics, &[cmd_pin], &[], &[(fence, fence_val)])
            .expect("queue_submit in rollover failed");
        assert!(
            backend
                .fence_wait_cpu(fence, fence_val, FENCE_TIMEOUT_NS)
                .expect("fence_wait_cpu in rollover failed"),
            "rollover fence {fence_val} timed out"
        );
        backend.advance_descriptor_frame();
    }
    let (_, replayed_roll_end, _, skips_roll_end) = backend.descriptor_frame_stats();
    assert_eq!(
        skips_roll_end, skips_roll_start,
        "unsubmitted reopen/destroy and N-frame rollover must not leak open_lists"
    );
    assert!(
        replayed_roll_end > replayed_roll_start,
        "expected descriptor replays across rollover frames"
    );

    backend.destroy_cmd_list(cmd_pin);
    backend.destroy_fence(fence);
    backend.destroy_pipeline(cs_pso);
    backend.destroy_buffer(buf);
    backend.destroy_descriptor_heap(view_heap);
}

#[test]
fn vk_swapchain_acquire_semaphore_ordering_and_reuse() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(
        DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))
            .expect("DescriptorManager::new failed"),
    );
    let pipelines = Arc::new(
        PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors))
            .expect("PipelineManager::new failed"),
    );
    let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders"));
    let rt = Arc::new(RtManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
    ));
    let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
    let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
    let cmd_mgr = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        rt,
        shaders,
        timing,
        prof,
    )
    .expect("CmdManager::new failed");

    let sem_info = ash::vk::SemaphoreCreateInfo::default();
    let acquire_sems = [
        unsafe { device.raw.create_semaphore(&sem_info, None) }.expect("create acq sem 0"),
        unsafe { device.raw.create_semaphore(&sem_info, None) }.expect("create acq sem 1"),
    ];
    let acquire_timeline = device.create_fence(0).expect("create acquire_timeline");
    let frame_fence = device.create_fence(0).expect("create frame_fence");

    let bytes = 16u64;
    let uploads = [
        resources
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false)
            .expect("upload 0"),
        resources
            .create_buffer(MemoryKind::Upload, MemoryPool::Upload, bytes, false, false)
            .expect("upload 1"),
    ];
    let stagings = [
        resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, bytes, false, false)
            .expect("staging 0"),
        resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, bytes, false, false)
            .expect("staging 1"),
    ];
    let readbacks = [
        resources
            .create_buffer(
                MemoryKind::ReadBack,
                MemoryPool::ReadBack,
                bytes,
                false,
                false,
            )
            .expect("readback 0"),
        resources
            .create_buffer(
                MemoryKind::ReadBack,
                MemoryPool::ReadBack,
                bytes,
                false,
                false,
            )
            .expect("readback 1"),
    ];
    let signal_cmds = [
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("signal_cmd 0"),
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("signal_cmd 1"),
    ];
    let render_cmds = [
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("render_cmd 0"),
        cmd_mgr
            .create_cmd_list(QueueKind::Graphics, false)
            .expect("render_cmd 1"),
    ];

    let mut slot_vals = [0u64; 2];
    let mut slot_expected = [0u32; 2];
    for frame in 0..6u32 {
        let slot = (frame as usize) % 2;
        if slot_vals[slot] > 0 {
            assert!(
                device
                    .fence_wait_cpu(acquire_timeline, slot_vals[slot], FENCE_TIMEOUT_NS)
                    .expect("wait acquire_timeline failed"),
                "acquire_timeline timed out before semaphore reuse"
            );
            let rb_ptr = resources
                .buffer_mapped_ptr(readbacks[slot])
                .expect("readback ptr");
            let mut got = [0u32; 4];
            unsafe {
                std::ptr::copy_nonoverlapping(rb_ptr, got.as_mut_ptr().cast::<u8>(), bytes as usize);
            }
            assert_eq!(got, [slot_expected[slot]; 4]);
        }

        let marker = 0xBEEF_0000 | frame;
        let pattern = [marker; 4];
        let up_ptr = resources.buffer_mapped_ptr(uploads[slot]).expect("upload ptr");
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr().cast::<u8>(), up_ptr, bytes as usize);
        }

        cmd_mgr
            .open_cmd_list(signal_cmds[slot])
            .expect("open signal_cmd");
        cmd_mgr.cmd_copy_buffer_region(signal_cmds[slot], stagings[slot], 0, uploads[slot], 0, bytes);
        cmd_mgr.cmd_barrier(
            signal_cmds[slot],
            &[],
            &[],
            &[BufferBarrier {
                sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
                access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
                buffer: stagings[slot],
                offset: 0,
                size: bytes,
            }],
        );
        cmd_mgr
            .close_cmd_list(signal_cmds[slot])
            .expect("close signal_cmd");
        let raw_sig = cmd_mgr.raw_cmd_buf(signal_cmds[slot]).expect("raw sig buf");
        device
            .queue_submit_raw(
                QueueKind::Graphics,
                &[raw_sig],
                &[],
                &[],
                &[],
                &[acquire_sems[slot]],
            )
            .expect("submit signal_cmd");

        cmd_mgr
            .open_cmd_list(render_cmds[slot])
            .expect("open render_cmd");
        cmd_mgr.cmd_copy_buffer_region(render_cmds[slot], readbacks[slot], 0, stagings[slot], 0, bytes);
        cmd_mgr
            .close_cmd_list(render_cmds[slot])
            .expect("close render_cmd");
        let seq = u64::from(frame + 1);
        cmd_mgr
            .queue_submit_synced(
                QueueKind::Graphics,
                &[render_cmds[slot]],
                &[],
                &[(frame_fence, seq)],
                &[(acquire_sems[slot], ash::vk::PipelineStageFlags2::ALL_COMMANDS)],
                Some((acquire_timeline, seq)),
            )
            .expect("queue_submit_synced render_cmd");
        slot_vals[slot] = seq;
        slot_expected[slot] = marker;
    }

    for slot in 0..2usize {
        assert!(
            device
                .fence_wait_cpu(acquire_timeline, slot_vals[slot], FENCE_TIMEOUT_NS)
                .expect("final wait acquire_timeline failed"),
            "final acquire_timeline wait timed out"
        );
        let rb_ptr = resources
            .buffer_mapped_ptr(readbacks[slot])
            .expect("readback ptr");
        let mut got = [0u32; 4];
        unsafe {
            std::ptr::copy_nonoverlapping(rb_ptr, got.as_mut_ptr().cast::<u8>(), bytes as usize);
        }
        assert_eq!(got, [slot_expected[slot]; 4]);
    }

    device.wait_idle();
    for slot in 0..2usize {
        cmd_mgr.destroy_cmd_list(signal_cmds[slot]);
        cmd_mgr.destroy_cmd_list(render_cmds[slot]);
        resources.destroy_buffer(readbacks[slot]);
        resources.destroy_buffer(stagings[slot]);
        resources.destroy_buffer(uploads[slot]);
        unsafe {
            device.raw.destroy_semaphore(acquire_sems[slot], None);
        }
    }
    device.destroy_fence(frame_fence);
    device.destroy_fence(acquire_timeline);
}

#[test]
fn vk_pool_bound_dispatch_scratch_reused_across_reopen() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(
        DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))
            .expect("DescriptorManager::new failed"),
    );
    let pipelines = Arc::new(
        PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors))
            .expect("PipelineManager::new failed"),
    );
    let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders"));
    let rt = Arc::new(RtManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
    ));
    let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
    let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
    let cmd_mgr = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        rt,
        shaders,
        timing,
        prof,
    )
    .expect("CmdManager::new failed");

    let cs_pso = pipelines
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Compute,
                bytes: Arc::from(minimal_comp_spv()),
                hash: 0x7732_3263_0001,
                required_subgroup_size: None,
            },
            schema: StageBindingSchema::default(),
            cache_key: 0x7732_3263_0001,
        })
        .expect("create_compute_pipeline failed");
    let sig = pipelines
        .create_command_signature(IndirectKind::Dispatch, 12)
        .expect("create_command_signature failed");
    let arg_buf = resources
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 64, false, false)
        .expect("create arg_buf failed");
    let count_buf = resources
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 16, false, false)
        .expect("create count_buf failed");
    let args: [u32; 3] = [1, 1, 1];
    let count: [u32; 1] = [1];
    unsafe {
        std::ptr::copy_nonoverlapping(
            args.as_ptr().cast::<u8>(),
            resources.buffer_mapped_ptr(arg_buf).expect("arg_buf ptr"),
            size_of_val(&args),
        );
        std::ptr::copy_nonoverlapping(
            count.as_ptr().cast::<u8>(),
            resources.buffer_mapped_ptr(count_buf).expect("count_buf ptr"),
            size_of_val(&count),
        );
    }

    let fence = device.create_fence(0).expect("create_fence failed");
    let blocker = device.create_fence(0).expect("create blocker fence failed");
    let blocker_sem = device
        .fence_semaphore(blocker)
        .expect("blocker semaphore missing");

    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_set_pipeline(cmd, cs_pso);
    cmd_mgr.cmd_execute_indirect(cmd, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    let (scratch_a, budget_a) = cmd_mgr
        .dispatch_scratch_buffers(cmd)
        .expect("cmd slot missing");
    let scratch_a = scratch_a.expect("dispatch_scratch must be allocated");
    let budget_a = budget_a.expect("dispatch_budget must be allocated");

    cmd_mgr.close_cmd_list(cmd).expect("close 1 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("submit 1 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("wait 1 failed"),
        "submit 1 timed out"
    );

    cmd_mgr.open_cmd_list(cmd).expect("reopen after wait failed");
    cmd_mgr.cmd_set_pipeline(cmd, cs_pso);
    cmd_mgr.cmd_execute_indirect(cmd, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    assert_eq!(
        cmd_mgr.dispatch_scratch_buffers(cmd),
        Some((Some(scratch_a), Some(budget_a))),
        "completed reopen must keep same dispatch scratch and budget buffers"
    );

    cmd_mgr.close_cmd_list(cmd).expect("close 2 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[(blocker, 1)], &[(fence, 2)])
        .expect("submit 2 failed");

    cmd_mgr
        .open_cmd_list(cmd)
        .expect("in-flight reopen failed");
    let after_inflight_open = cmd_mgr.dispatch_scratch_buffers(cmd);
    cmd_mgr.cmd_set_pipeline(cmd, cs_pso);
    cmd_mgr.cmd_execute_indirect(cmd, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    let after_inflight_clamp = cmd_mgr.dispatch_scratch_buffers(cmd);
    let scratch_a_alive = resources.get_buffer(scratch_a).is_some();
    let budget_a_alive = resources.get_buffer(budget_a).is_some();

    let sig_info = ash::vk::SemaphoreSignalInfo::default()
        .semaphore(blocker_sem)
        .value(1);
    unsafe { device.raw.signal_semaphore(&sig_info) }.expect("signal blocker failed");
    assert!(
        device
            .fence_wait_cpu(fence, 2, FENCE_TIMEOUT_NS)
            .expect("wait 2 failed"),
        "submit 2 timed out"
    );

    assert_eq!(after_inflight_open, Some((None, None)));
    let (Some(scratch_b), Some(budget_b)) = after_inflight_clamp.expect("slot missing") else {
        panic!("expected new pool to allocate dispatch scratch and budget");
    };
    assert_ne!(scratch_b, scratch_a);
    assert_ne!(budget_b, budget_a);
    assert!(
        scratch_a_alive && budget_a_alive,
        "deferred pool must keep dispatch scratch and budget attached"
    );

    cmd_mgr.close_cmd_list(cmd).expect("close 3 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 3)])
        .expect("submit 3 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 3, FENCE_TIMEOUT_NS)
            .expect("wait 3 failed"),
        "submit 3 timed out"
    );

    let cmd2 = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create cmd2 failed");
    assert_eq!(
        cmd_mgr.dispatch_scratch_buffers(cmd2),
        Some((Some(scratch_a), Some(budget_a))),
        "recycled pool must return original dispatch scratch and budget buffers"
    );
    cmd_mgr.cmd_set_pipeline(cmd2, cs_pso);
    cmd_mgr.cmd_execute_indirect(cmd2, sig, 1, arg_buf, 0, Some((count_buf, 0)));
    assert_eq!(
        cmd_mgr.dispatch_scratch_buffers(cmd2),
        Some((Some(scratch_a), Some(budget_a))),
        "reusing recycled pool must not re-create dispatch scratch or budget buffers"
    );
    cmd_mgr.close_cmd_list(cmd2).expect("close cmd2 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd2], &[], &[(fence, 4)])
        .expect("submit 4 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 4, FENCE_TIMEOUT_NS)
            .expect("wait 4 failed"),
        "submit 4 timed out"
    );

    cmd_mgr.destroy_cmd_list(cmd2);
    cmd_mgr.destroy_cmd_list(cmd);
    device.destroy_fence(blocker);
    device.destroy_fence(fence);
    pipelines.destroy_command_signature(sig);
    pipelines.destroy_pipeline(cs_pso);
    resources.destroy_buffer(count_buf);
    resources.destroy_buffer(arg_buf);
}

#[test]
fn vk_host_query_reset_after_fence_and_inflight_fallback() {
    let instance = VkInstance::new(&[]).expect("VkInstance::new failed");
    let device = VkDevice::new(instance, &[]).expect("VkDevice::new failed");
    if !device.host_query_reset() {
        return;
    }
    let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
    let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
    let descriptors = Arc::new(
        DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources))
            .expect("DescriptorManager::new failed"),
    );
    let pipelines = Arc::new(
        PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors))
            .expect("PipelineManager::new failed"),
    );
    let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("InternalShaders"));
    let rt = Arc::new(RtManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
    ));
    let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
    let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
    let cmd_mgr = CmdManager::new(
        Arc::clone(&device),
        Arc::clone(&resources),
        Arc::clone(&descriptors),
        Arc::clone(&pipelines),
        rt,
        shaders,
        Arc::clone(&timing),
        prof,
    )
    .expect("CmdManager::new failed");

    let pool = timing
        .create_query_pool(QueryKind::Timestamp, 4)
        .expect("create_query_pool failed");
    let readback = resources
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, 32, false, false)
        .expect("create readback failed");
    let fence = device.create_fence(0).expect("create_fence failed");
    let blocker = device.create_fence(0).expect("create blocker failed");
    let blocker_sem = device
        .fence_semaphore(blocker)
        .expect("blocker semaphore missing");

    let cmd = cmd_mgr
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    cmd_mgr.cmd_write_timestamp(cmd, pool, 0);
    cmd_mgr.cmd_write_timestamp(cmd, pool, 1);
    cmd_mgr.cmd_resolve_query_data(cmd, pool, QueryKind::Timestamp, 0, 2, readback, 0);
    cmd_mgr.close_cmd_list(cmd).expect("close 1 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)])
        .expect("submit 1 failed");
    assert!(
        device
            .fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS)
            .expect("wait 1 failed"),
        "query submit 1 timed out"
    );

    let (_, _, needs_reset_0) = timing
        .mark_and_needs_reset(pool, 0)
        .expect("mark_and_needs_reset 0 failed");
    let (_, _, needs_reset_1) = timing
        .mark_and_needs_reset(pool, 1)
        .expect("mark_and_needs_reset 1 failed");
    assert!(
        !needs_reset_0 && !needs_reset_1,
        "retired resolved query range must host-reset without in-list reset"
    );

    cmd_mgr.open_cmd_list(cmd).expect("open 2 failed");
    cmd_mgr.cmd_write_timestamp(cmd, pool, 0);
    cmd_mgr.cmd_write_timestamp(cmd, pool, 1);
    cmd_mgr.cmd_resolve_query_data(cmd, pool, QueryKind::Timestamp, 0, 2, readback, 0);
    cmd_mgr.close_cmd_list(cmd).expect("close 2 failed");
    cmd_mgr
        .queue_submit(QueueKind::Graphics, &[cmd], &[(blocker, 1)], &[(fence, 2)])
        .expect("submit 2 failed");

    let (_, _, inflight_needs_reset) = timing
        .mark_and_needs_reset(pool, 0)
        .expect("in-flight mark_and_needs_reset failed");

    let sig_info = ash::vk::SemaphoreSignalInfo::default()
        .semaphore(blocker_sem)
        .value(1);
    unsafe { device.raw.signal_semaphore(&sig_info) }.expect("signal blocker failed");
    assert!(
        device
            .fence_wait_cpu(fence, 2, FENCE_TIMEOUT_NS)
            .expect("wait 2 failed"),
        "query submit 2 timed out"
    );

    assert!(
        inflight_needs_reset,
        "in-flight query range must fall back to in-list vkCmdResetQueryPool"
    );

    let ptr = resources
        .buffer_mapped_ptr(readback)
        .expect("readback mapped ptr");
    let mut timestamps = [0u64; 2];
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, timestamps.as_mut_ptr().cast::<u8>(), 16);
    }
    assert!(
        timestamps[1] >= timestamps[0],
        "expected monotonic timestamps: {timestamps:?}"
    );

    cmd_mgr.destroy_cmd_list(cmd);
    device.destroy_fence(blocker);
    device.destroy_fence(fence);
    timing.destroy_query_pool(pool);
    resources.destroy_buffer(readback);
}

#[test]
fn vk_copy_buffer_regions_batched() {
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
    let dst = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::Copies,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create dst buffer failed");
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
        *b = ((i.wrapping_mul(37).wrapping_add(0x5A)) & 0xFF) as u8 | 1;
    }
    let upload_ptr = backend
        .buffer_mapped_ptr(upload)
        .expect("upload buffer must be host-mapped");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback buffer must be host-mapped");
    unsafe {
        std::ptr::copy_nonoverlapping(src_data.as_ptr(), upload_ptr, TOTAL_BYTES);
        std::ptr::write_bytes(readback_ptr, 0xCC, TOTAL_BYTES);
    }

    let regions = [
        CopyBufferRegion {
            dst_offset: 128,
            src_offset: 64,
            size: 96,
        },
        CopyBufferRegion {
            dst_offset: 512,
            src_offset: 512,
            size: 256,
        },
        CopyBufferRegion {
            dst_offset: 1024,
            src_offset: 0,
            size: 0,
        },
        CopyBufferRegion {
            dst_offset: 1536,
            src_offset: 1024,
            size: 192,
        },
        CopyBufferRegion {
            dst_offset: 2560,
            src_offset: 3072,
            size: 512,
        },
    ];

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_regions(cmd, dst, upload, &[]);
    backend.cmd_copy_buffer_regions(
        cmd,
        dst,
        upload,
        &[CopyBufferRegion {
            dst_offset: 0,
            src_offset: 0,
            size: 0,
        }],
    );
    backend.cmd_copy_buffer_regions(cmd, dst, upload, &regions);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: dst,
            offset: 0,
            size: TOTAL_BYTES as u64,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, dst, 0, TOTAL_BYTES as u64);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let mut expected = vec![0u8; TOTAL_BYTES];
    for r in &regions {
        if r.size == 0 {
            continue;
        }
        let s = r.src_offset as usize;
        let d = r.dst_offset as usize;
        let n = r.size as usize;
        expected[d..d + n].copy_from_slice(&src_data[s..s + n]);
    }
    let got = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(got, expected.as_slice(), "inline batched regions mismatch");

    let dst_many = backend
        .create_buffer(
            MemoryKind::Card,
            MemoryPool::Copies,
            TOTAL_BYTES as u64,
            false,
            false,
        )
        .expect("create dst_many buffer failed");
    let mut many_regions = Vec::with_capacity(40);
    for i in 0..40u64 {
        many_regions.push(CopyBufferRegion {
            dst_offset: i * 96 + 16,
            src_offset: i * 96,
            size: 48,
        });
    }
    unsafe {
        std::ptr::write_bytes(readback_ptr, 0xCC, TOTAL_BYTES);
    }
    backend.open_cmd_list(cmd).expect("open_cmd_list failed");
    backend.cmd_copy_buffer_regions(cmd, dst_many, upload, &many_regions);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: dst_many,
            offset: 0,
            size: TOTAL_BYTES as u64,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, dst_many, 0, TOTAL_BYTES as u64);
    submit_and_wait(&backend, QueueKind::Graphics, cmd);

    let mut expected_many = vec![0u8; TOTAL_BYTES];
    for r in &many_regions {
        let s = r.src_offset as usize;
        let d = r.dst_offset as usize;
        let n = r.size as usize;
        expected_many[d..d + n].copy_from_slice(&src_data[s..s + n]);
    }
    let got_many = unsafe { std::slice::from_raw_parts(readback_ptr, TOTAL_BYTES) };
    assert_eq!(
        got_many,
        expected_many.as_slice(),
        "heap batched regions mismatch"
    );

    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(dst_many);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(dst);
    backend.destroy_buffer(upload);
}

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
