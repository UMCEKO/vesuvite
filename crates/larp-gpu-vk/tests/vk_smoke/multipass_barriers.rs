use super::*;

use larp_gpu_abi::{ImageId, PipelineId};

const HASH_BASE: u64 = 0xA404_0000;
const N: usize = 4096;
const DEPTH_SLOT: u32 = 48;
const CLEAR_DEPTH: f32 = 0.9;
const IMG_DIM: u32 = 16;
const COLOR_XOR: u32 = 0xC0105;
const WG_X: u32 = 7;
const WG_Y: u32 = 2;
const INDIRECT_GROUPS: usize = (WG_X * WG_Y) as usize;
const INDIRECT_OUT: usize = INDIRECT_GROUPS * 64;

fn hash32(i: u32) -> u32 {
    let mut x = i.wrapping_mul(0x9E37_79B1).wrapping_add(0x7F4A_7C15);
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^ (x >> 13)
}

fn ref_p1() -> Vec<u32> {
    (0..N as u32).map(hash32).collect()
}

fn ref_p2(a: &[u32]) -> Vec<u32> {
    (0..N)
        .map(|i| (a[i] ^ a[(i + 137) % N]).wrapping_add(a[(i + 1021) % N]))
        .collect()
}

fn ref_p3(b: &[u32]) -> Vec<u32> {
    (0..64)
        .map(|k| (0..64).fold(0u32, |s, j| s.wrapping_add(b[k + j * 64])))
        .collect()
}

fn ref_color() -> Vec<u32> {
    (0..IMG_DIM * IMG_DIM).map(|i| hash32(i ^ COLOR_XOR)).collect()
}

fn ref_depth(x: usize, y: usize) -> f32 {
    if x < 8 {
        0.25
    } else if y < 8 {
        0.5
    } else {
        CLEAR_DEPTH
    }
}

fn ref_indirect() -> Vec<u32> {
    (0..INDIRECT_OUT as u32)
        .map(|idx| (3 * (idx / 64) + 5).wrapping_mul(idx % 64 + 1).wrapping_add(idx))
        .collect()
}

fn shader(stage: ShaderStage, words: &[u32], id: u64, label: &str) -> ShaderBytecode {
    let bytes = words_to_bytes(words);
    validate_spirv_bytes(&bytes, label);
    ShaderBytecode {
        target: ShaderTarget::Spirv,
        stage,
        bytes: Arc::from(bytes),
        hash: HASH_BASE + id,
        required_subgroup_size: None,
    }
}

fn compute_pso(backend: &VulkanBackend, words: &[u32], id: u64, label: &str) -> PipelineId {
    backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: shader(ShaderStage::Compute, words, id, label),
            schema: StageBindingSchema::default(),
            cache_key: HASH_BASE + id,
        })
        .unwrap_or_else(|e| panic!("create_compute_pipeline {label} failed: {e:?}"))
}

fn graphics_pso(backend: &VulkanBackend, ps: Option<(&[u32], u64)>, fmt: DxgiFormat) -> PipelineId {
    let (depth, key) = (ps.is_none(), HASH_BASE + 0x100 + ps.map_or(0x11, |p| p.1));
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = fmt;
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let ps = ps.map(|(w, id)| shader(ShaderStage::Pixel, w, id, "ps"));
    let depth_stencil = if depth {
        DepthStencilDesc1 {
            base: DepthStencilDesc {
                depth_enable: 1,
                depth_write_mask: 1,
                depth_func: 8,
                ..DepthStencilDesc::default()
            },
            depth_bounds_test_enable: 0,
        }
    } else {
        DepthStencilDesc1::default()
    };
    backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: Some(shader(ShaderStage::Vertex, VS_FULL, 5, "vs_full")),
            ms: None,
            ps,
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
            depth_stencil,
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: if depth { DxgiFormat::D32_FLOAT } else { DxgiFormat::UNKNOWN },
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: key,
        })
        .expect("create_graphics_pipeline failed")
}

fn card_buffer(backend: &VulkanBackend, size: u64) -> BufferId {
    backend
        .create_buffer(MemoryKind::Card, MemoryPool::Bind, size, true, false)
        .expect("create card buffer failed")
}

fn readback_buffer(backend: &VulkanBackend, size: u64) -> BufferId {
    let rb = backend
        .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, size, false, false)
        .expect("create readback buffer failed");
    let ptr = backend.buffer_mapped_ptr(rb).expect("readback must be mapped");
    unsafe { std::ptr::write_bytes(ptr, 0xAA, size as usize) };
    rb
}

fn buf_barrier(
    buffer: BufferId,
    sync: [BarrierSync; 2],
    access: [BarrierAccess; 2],
) -> BufferBarrier {
    BufferBarrier {
        sync: [sync[0].0, sync[1].0],
        access: [access[0].0, access[1].0],
        buffer,
        offset: 0,
        size: u64::MAX,
    }
}

fn uav_to_srv(buffer: BufferId) -> BufferBarrier {
    buf_barrier(
        buffer,
        [BarrierSync::COMPUTE_SHADING, BarrierSync::COMPUTE_SHADING],
        [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::SHADER_RESOURCE],
    )
}

fn uav_to_copy(buffer: BufferId) -> BufferBarrier {
    buf_barrier(
        buffer,
        [BarrierSync::COMPUTE_SHADING, BarrierSync::COPY],
        [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::COPY_SOURCE],
    )
}

fn srv_to_copy(buffer: BufferId) -> BufferBarrier {
    buf_barrier(
        buffer,
        [BarrierSync::COMPUTE_SHADING, BarrierSync::COPY],
        [BarrierAccess::SHADER_RESOURCE, BarrierAccess::COPY_SOURCE],
    )
}

fn rt_desc() -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: u64::from(IMG_DIM),
        height: IMG_DIM,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    }
}

fn rtv_desc() -> RtvDesc {
    RtvDesc {
        format: DxgiFormat::R8G8B8A8_UNORM,
        dimension: 4,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        plane_slice: 0,
    }
}

fn rt_discard_barrier(image: ImageId) -> TextureBarrier {
    TextureBarrier {
        sync: [BarrierSync::NONE.0, BarrierSync::RENDER_TARGET.0],
        access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::RENDER_TARGET.0],
        layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::RENDER_TARGET.0],
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard: true,
    }
}

fn dsv_discard_barrier(image: ImageId) -> TextureBarrier {
    TextureBarrier {
        sync: [BarrierSync::NONE.0, BarrierSync::DEPTH_STENCIL.0],
        access: [BarrierAccess::NO_ACCESS.0, BarrierAccess::DEPTH_STENCIL_WRITE.0],
        layout: [BarrierLayout::UNDEFINED.0, BarrierLayout::DEPTH_STENCIL_WRITE.0],
        image,
        sub: [0, 1, 0, 1, 0, 1],
        discard: true,
    }
}

fn set_full_viewport(backend: &VulkanBackend, cmd: CmdListHandle, depth: f32, scissor: Rect) {
    backend.cmd_set_viewports(
        cmd,
        &[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: IMG_DIM as f32,
            height: IMG_DIM as f32,
            min_depth: depth,
            max_depth: depth,
        }],
    );
    backend.cmd_set_scissors(cmd, &[scissor]);
}

fn dispatch_cs(
    backend: &VulkanBackend,
    cmd: CmdListHandle,
    pso: PipelineId,
    roots: [u64; 2],
    user_data: &[u32],
) {
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_set_root_cbv(cmd, true, 0, roots[0]);
    backend.cmd_set_root_cbv(cmd, true, 1, roots[1]);
    backend.cmd_set_root_constants(cmd, true, 0, user_data, 0);
}

fn read_words(backend: &VulkanBackend, rb: BufferId, byte_off: usize, n: usize) -> Vec<u32> {
    let ptr = backend.buffer_mapped_ptr(rb).expect("readback must be mapped");
    unsafe { std::slice::from_raw_parts(ptr.add(byte_off).cast::<u32>(), n) }.to_vec()
}

fn assert_words(got: &[u32], want: &[u32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
        panic!(
            "{label}: first mismatch at {i}: got {:#010x}, want {:#010x}",
            got[i], want[i]
        );
    }
}

#[test]
fn vk_multipass_cs_uav_srv_chain_and_ps_srv_in_one_cmdlist() {
    let backend = shared_backend();
    let pso_p1 = compute_pso(backend, CS_P1, 1, "cs_p1");
    let pso_p2 = compute_pso(backend, CS_P2, 2, "cs_p2");
    let pso_p3 = compute_pso(backend, CS_P3, 3, "cs_p3");
    let pso_color = compute_pso(backend, CS_COLOR, 4, "cs_color");
    let pso_gfx = graphics_pso(backend, Some((PS_COLOR, 6)), DxgiFormat::R8G8B8A8_UNORM);

    let buf_a = card_buffer(backend, (N * 4) as u64);
    let buf_b = card_buffer(backend, (N * 4) as u64);
    let buf_acc = card_buffer(backend, 256);
    let buf_col = card_buffer(backend, u64::from(IMG_DIM * IMG_DIM * 4));
    let rb_chain = readback_buffer(backend, (N * 8 + 256) as u64);
    let rt = backend
        .create_image(MemoryPool::Textures, &rt_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create rt failed");
    let mut fp = [PlacedSubresourceFootprint::default(); 1];
    let rt_bytes = backend.copyable_footprints(&rt_desc(), 0, 1, 0, &mut fp);
    let rb_img = readback_buffer(backend, rt_bytes);

    let va = |b| backend.buffer_gpu_address(b);
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");

    dispatch_cs(backend, cmd, pso_p1, [va(buf_a), 0], &[]);
    backend.cmd_dispatch(cmd, 64, 1, 1);
    backend.cmd_barrier(cmd, &[], &[], &[uav_to_srv(buf_a)]);
    dispatch_cs(backend, cmd, pso_p2, [va(buf_a), va(buf_b)], &[]);
    backend.cmd_dispatch(cmd, 64, 1, 1);
    backend.cmd_barrier(cmd, &[], &[], &[uav_to_srv(buf_b)]);
    dispatch_cs(backend, cmd, pso_p3, [va(buf_b), va(buf_acc)], &[]);
    backend.cmd_dispatch(cmd, 1, 1, 1);

    dispatch_cs(backend, cmd, pso_color, [va(buf_col), 0], &[]);
    backend.cmd_dispatch(cmd, 4, 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[rt_discard_barrier(rt)],
        &[buf_barrier(
            buf_col,
            [BarrierSync::COMPUTE_SHADING, BarrierSync::PIXEL_SHADING],
            [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::SHADER_RESOURCE],
        )],
    );
    backend.cmd_set_render_targets(cmd, &[(rt, rtv_desc())], None);
    set_full_viewport(
        backend,
        cmd,
        0.0,
        Rect { left: 0, top: 0, right: IMG_DIM as i32, bottom: IMG_DIM as i32 },
    );
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    backend.cmd_set_pipeline(cmd, pso_gfx);
    backend.cmd_set_root_cbv(cmd, false, 2, va(buf_col));
    backend.cmd_set_root_constants(cmd, false, 1, &[IMG_DIM], 0);
    backend.cmd_draw_instanced(cmd, 3, 1, 0, 0);

    backend.cmd_legacy_barriers(
        cmd,
        &[
            LegacyBarrier::ImageTransition {
                image: rt,
                subresource: u32::MAX,
                before: ResourceState::RENDER_TARGET.0,
                after: ResourceState::COPY_SOURCE.0,
            },
            LegacyBarrier::BufferTransition {
                buffer: buf_a,
                before: ResourceState::NON_PIXEL_SHADER_RESOURCE.0,
                after: ResourceState::COPY_SOURCE.0,
            },
        ],
    );
    backend.cmd_barrier(cmd, &[], &[], &[srv_to_copy(buf_b), uav_to_copy(buf_acc)]);
    backend.cmd_copy_buffer_region(cmd, rb_chain, 0, buf_a, 0, (N * 4) as u64);
    backend.cmd_copy_buffer_region(cmd, rb_chain, (N * 4) as u64, buf_b, 0, (N * 4) as u64);
    backend.cmd_copy_buffer_region(cmd, rb_chain, (N * 8) as u64, buf_acc, 0, 256);
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer: rb_img, footprint: fp[0] },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image: rt, subresource: 0 },
        None,
    );
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let want_a = ref_p1();
    let want_b = ref_p2(&want_a);
    let want_acc = ref_p3(&want_b);
    assert_words(&read_words(backend, rb_chain, 0, N), &want_a, "pass1 A");
    assert_words(&read_words(backend, rb_chain, N * 4, N), &want_b, "pass2 B");
    assert_words(&read_words(backend, rb_chain, N * 8, 64), &want_acc, "pass3 acc");

    let pitch = fp[0].footprint.row_pitch as usize;
    let want_px = ref_color();
    let rb_ptr = backend.buffer_mapped_ptr(rb_img).expect("rb_img mapped");
    for y in 0..IMG_DIM as usize {
        let row = unsafe {
            std::slice::from_raw_parts(rb_ptr.add(y * pitch).cast::<u32>(), IMG_DIM as usize)
        };
        assert_words(row, &want_px[y * 16..y * 16 + 16], &format!("ps row {y}"));
    }

    backend.destroy_cmd_list(cmd);
    for p in [pso_p1, pso_p2, pso_p3, pso_color, pso_gfx] {
        backend.destroy_pipeline(p);
    }
    for b in [buf_a, buf_b, buf_acc, buf_col, rb_chain, rb_img] {
        backend.destroy_buffer(b);
    }
    backend.destroy_image(rt);
}

#[test]
fn vk_multipass_depth_write_barrier_cs_depth_srv_sample() {
    let backend = shared_backend();
    let pso_depth = graphics_pso(backend, None, DxgiFormat::R8G8B8A8_UNORM);
    let pso_cs = compute_pso(backend, CS_DEPTH, 7, "cs_depth");
    let depth_desc = ResourceDesc {
        format: DxgiFormat::D32_FLOAT,
        flags: FLAG_ALLOW_DEPTH_STENCIL,
        ..rt_desc()
    };
    let depth = backend
        .create_image(MemoryPool::Textures, &depth_desc, BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create depth failed");
    let dummy_rt = backend
        .create_image(MemoryPool::Textures, &rt_desc(), BarrierLayout::UNDEFINED.0, &[], None)
        .expect("create dummy rt failed");
    let out = card_buffer(backend, 1024);
    let rb = readback_buffer(backend, 1024);
    let (heap, _) = backend
        .create_descriptor_heap(DescHeapKind::View, 64)
        .expect("create_descriptor_heap failed");
    backend.write_srv_image(
        heap,
        DEPTH_SLOT,
        depth,
        &ImageSrvDesc {
            format: DxgiFormat::R32_FLOAT,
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
    let dsv = DsvDesc {
        format: DxgiFormat::D32_FLOAT,
        dimension: 3,
        flags: 0,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };

    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_barrier(
        cmd,
        &[],
        &[rt_discard_barrier(dummy_rt), dsv_discard_barrier(depth)],
        &[],
    );
    backend.cmd_clear_dsv(cmd, depth, &dsv, 1, CLEAR_DEPTH, 0, &[]);
    backend.cmd_set_render_targets(cmd, &[(dummy_rt, rtv_desc())], Some((depth, dsv)));
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    backend.cmd_set_pipeline(cmd, pso_depth);
    let full = IMG_DIM as i32;
    set_full_viewport(backend, cmd, 0.25, Rect { left: 0, top: 0, right: 8, bottom: full });
    backend.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    set_full_viewport(backend, cmd, 0.5, Rect { left: 8, top: 0, right: full, bottom: 8 });
    backend.cmd_draw_instanced(cmd, 3, 1, 0, 0);

    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::DEPTH_STENCIL.0, BarrierSync::COMPUTE_SHADING.0],
            access: [BarrierAccess::DEPTH_STENCIL_WRITE.0, BarrierAccess::SHADER_RESOURCE.0],
            layout: [BarrierLayout::DEPTH_STENCIL_WRITE.0, BarrierLayout::SHADER_RESOURCE.0],
            image: depth,
            sub: [0, 1, 0, 1, 0, 1],
            discard: false,
        }],
        &[],
    );
    backend.cmd_set_descriptor_heaps(cmd, Some(heap), None);
    dispatch_cs(backend, cmd, pso_cs, [backend.buffer_gpu_address(out), 0], &[DEPTH_SLOT]);
    backend.cmd_dispatch(cmd, 1, 1, 1);
    backend.cmd_barrier(cmd, &[], &[], &[uav_to_copy(out)]);
    backend.cmd_copy_buffer_region(cmd, rb, 0, out, 0, 1024);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let got = read_words(backend, rb, 0, 256);
    for y in 0..IMG_DIM as usize {
        for x in 0..IMG_DIM as usize {
            let d = f32::from_bits(got[y * 16 + x]);
            let want = ref_depth(x, y);
            assert!((d - want).abs() < 1e-6, "depth ({x},{y}): got {d}, want {want}");
        }
    }

    backend.destroy_cmd_list(cmd);
    backend.destroy_descriptor_heap(heap);
    backend.destroy_pipeline(pso_depth);
    backend.destroy_pipeline(pso_cs);
    backend.destroy_buffer(out);
    backend.destroy_buffer(rb);
    backend.destroy_image(dummy_rt);
    backend.destroy_image(depth);
}

#[test]
fn vk_multipass_cs_writes_indirect_args_then_execute_indirect() {
    let backend = shared_backend();
    let pso_args = compute_pso(backend, CS_ARGS, 8, "cs_args");
    let pso_ind = compute_pso(backend, CS_INDIRECT, 9, "cs_indirect");
    let sig = backend
        .create_command_signature(IndirectKind::Dispatch, 12)
        .expect("create_command_signature failed");
    let args = card_buffer(backend, 256);
    let mult = card_buffer(backend, 256);
    let counter = card_buffer(backend, 256);
    let out = card_buffer(backend, (INDIRECT_OUT * 4) as u64);
    let zeros = backend
        .create_buffer(MemoryKind::Upload, MemoryPool::Upload, 256, false, false)
        .expect("create zeros failed");
    unsafe { std::ptr::write_bytes(backend.buffer_mapped_ptr(zeros).expect("zeros mapped"), 0, 256) };
    let out_bytes = INDIRECT_OUT * 4;
    let rb = readback_buffer(backend, (out_bytes + 32) as u64);

    let va = |b| backend.buffer_gpu_address(b);
    let counter_va = va(counter);
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list failed");
    backend.cmd_copy_buffer_region(cmd, counter, 0, zeros, 0, 256);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[buf_barrier(
            counter,
            [BarrierSync::COPY, BarrierSync::COMPUTE_SHADING],
            [BarrierAccess::COPY_DEST, BarrierAccess::UNORDERED_ACCESS],
        )],
    );
    dispatch_cs(backend, cmd, pso_args, [va(args), va(mult)], &[]);
    backend.cmd_dispatch(cmd, 1, 1, 1);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[
            buf_barrier(
                args,
                [BarrierSync::COMPUTE_SHADING, BarrierSync::EXECUTE_INDIRECT],
                [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::INDIRECT_ARGUMENT],
            ),
            buf_barrier(
                mult,
                [BarrierSync::COMPUTE_SHADING, BarrierSync::COMPUTE_SHADING],
                [BarrierAccess::UNORDERED_ACCESS, BarrierAccess::SHADER_RESOURCE],
            ),
        ],
    );
    dispatch_cs(
        backend,
        cmd,
        pso_ind,
        [va(out), va(mult)],
        &[counter_va as u32, (counter_va >> 32) as u32],
    );
    backend.cmd_execute_indirect(cmd, sig, 1, args, 0, None);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[uav_to_copy(out), uav_to_copy(counter), uav_to_copy(args)],
    );
    backend.cmd_copy_buffer_region(cmd, rb, 0, out, 0, out_bytes as u64);
    backend.cmd_copy_buffer_region(cmd, rb, out_bytes as u64, counter, 0, 16);
    backend.cmd_copy_buffer_region(cmd, rb, out_bytes as u64 + 16, args, 0, 16);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    assert_eq!(
        read_words(backend, rb, out_bytes, 1)[0],
        INDIRECT_GROUPS as u32,
        "atomic workgroup counter"
    );
    assert_eq!(read_words(backend, rb, out_bytes + 16, 3), [WG_X, WG_Y, 1], "indirect args");
    assert_words(&read_words(backend, rb, 0, INDIRECT_OUT), &ref_indirect(), "indirect output");

    backend.destroy_cmd_list(cmd);
    backend.destroy_command_signature(sig);
    backend.destroy_pipeline(pso_args);
    backend.destroy_pipeline(pso_ind);
    for b in [args, mult, counter, out, zeros, rb] {
        backend.destroy_buffer(b);
    }
}

const CS_P1: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x00000053, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E,
    0x00000000, 0x0003000E, 0x000014E4, 0x00000001, 0x0007000F, 0x00000005, 0x00000004, 0x6E69616D,
    0x00000000, 0x00000026, 0x00000030, 0x00060010, 0x00000004, 0x00000011, 0x00000040, 0x00000001,
    0x00000001, 0x00040047, 0x00000026, 0x0000000B, 0x0000001C, 0x00040047, 0x0000002D, 0x00000006,
    0x00000004, 0x00030047, 0x0000002E, 0x00000002, 0x00050048, 0x0000002E, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x0000002E, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000002E,
    0x00000002, 0x00000023, 0x00000010, 0x00040047, 0x00000036, 0x00000006, 0x00000004, 0x00030047,
    0x00000037, 0x00000002, 0x00050048, 0x00000037, 0x00000000, 0x00000023, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x0004002B, 0x00000006, 0x0000000E, 0x9E3779B1, 0x0004002B, 0x00000006, 0x00000010, 0x7F4A7C15,
    0x00040015, 0x00000013, 0x00000020, 0x00000001, 0x0004002B, 0x00000013, 0x00000014, 0x0000000F,
    0x0004002B, 0x00000006, 0x00000018, 0x85EBCA6B, 0x0004002B, 0x00000013, 0x0000001C, 0x0000000D,
    0x00040017, 0x00000024, 0x00000006, 0x00000003, 0x00040020, 0x00000025, 0x00000001, 0x00000024,
    0x0004003B, 0x00000025, 0x00000026, 0x00000001, 0x0004002B, 0x00000006, 0x00000027, 0x00000000,
    0x00040020, 0x00000028, 0x00000001, 0x00000006, 0x00040015, 0x0000002B, 0x00000040, 0x00000000,
    0x0004002B, 0x00000006, 0x0000002C, 0x0000001C, 0x0004001C, 0x0000002D, 0x00000006, 0x0000002C,
    0x0005001E, 0x0000002E, 0x0000002B, 0x0000002B, 0x0000002D, 0x00040020, 0x0000002F, 0x00000009,
    0x0000002E, 0x0004003B, 0x0000002F, 0x00000030, 0x00000009, 0x0004002B, 0x00000013, 0x00000031,
    0x00000000, 0x00040020, 0x00000032, 0x00000009, 0x0000002B, 0x00030027, 0x00000035, 0x000014E5,
    0x0003001D, 0x00000036, 0x00000006, 0x0003001E, 0x00000037, 0x00000036, 0x00040020, 0x00000035,
    0x000014E5, 0x00000037, 0x00040020, 0x0000003D, 0x000014E5, 0x00000006, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200F8, 0x00000005, 0x00050041, 0x00000028, 0x00000029,
    0x00000026, 0x00000027, 0x0004003D, 0x00000006, 0x0000002A, 0x00000029, 0x00050041, 0x00000032,
    0x00000033, 0x00000030, 0x00000031, 0x0004003D, 0x0000002B, 0x00000034, 0x00000033, 0x00040078,
    0x00000035, 0x00000038, 0x00000034, 0x00050084, 0x00000006, 0x00000047, 0x0000002A, 0x0000000E,
    0x00050080, 0x00000006, 0x00000048, 0x00000047, 0x00000010, 0x000500C2, 0x00000006, 0x0000004A,
    0x00000048, 0x00000014, 0x000500C6, 0x00000006, 0x0000004C, 0x00000048, 0x0000004A, 0x00050084,
    0x00000006, 0x0000004E, 0x0000004C, 0x00000018, 0x000500C2, 0x00000006, 0x00000050, 0x0000004E,
    0x0000001C, 0x000500C6, 0x00000006, 0x00000052, 0x0000004E, 0x00000050, 0x00060041, 0x0000003D,
    0x0000003E, 0x00000038, 0x00000031, 0x0000002A, 0x0005003E, 0x0000003E, 0x00000052, 0x00000002,
    0x00000004, 0x000100FD, 0x00010038,
];

const CS_P2: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x0000003D, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E,
    0x00000000, 0x0003000E, 0x000014E4, 0x00000001, 0x0007000F, 0x00000005, 0x00000004, 0x6E69616D,
    0x00000000, 0x0000000B, 0x0000001A, 0x00060010, 0x00000004, 0x00000011, 0x00000040, 0x00000001,
    0x00000001, 0x00040047, 0x0000000B, 0x0000000B, 0x0000001C, 0x00040047, 0x00000011, 0x00000006,
    0x00000004, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x00000017, 0x00000006, 0x00000004, 0x00030047, 0x00000018, 0x00000002,
    0x00050048, 0x00000018, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000018, 0x00000001,
    0x00000023, 0x00000008, 0x00050048, 0x00000018, 0x00000002, 0x00000023, 0x00000010, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000A, 0x00000001, 0x00000009,
    0x0004003B, 0x0000000A, 0x0000000B, 0x00000001, 0x0004002B, 0x00000006, 0x0000000C, 0x00000000,
    0x00040020, 0x0000000D, 0x00000001, 0x00000006, 0x00030027, 0x00000010, 0x000014E5, 0x0003001D,
    0x00000011, 0x00000006, 0x0003001E, 0x00000012, 0x00000011, 0x00040020, 0x00000010, 0x000014E5,
    0x00000012, 0x00040015, 0x00000015, 0x00000040, 0x00000000, 0x0004002B, 0x00000006, 0x00000016,
    0x0000001C, 0x0004001C, 0x00000017, 0x00000006, 0x00000016, 0x0005001E, 0x00000018, 0x00000015,
    0x00000015, 0x00000017, 0x00040020, 0x00000019, 0x00000009, 0x00000018, 0x0004003B, 0x00000019,
    0x0000001A, 0x00000009, 0x00040015, 0x0000001B, 0x00000020, 0x00000001, 0x0004002B, 0x0000001B,
    0x0000001C, 0x00000000, 0x00040020, 0x0000001D, 0x00000009, 0x00000015, 0x0004002B, 0x0000001B,
    0x00000021, 0x00000001, 0x00040020, 0x00000028, 0x000014E5, 0x00000006, 0x0004002B, 0x00000006,
    0x0000002D, 0x00000089, 0x0004002B, 0x00000006, 0x0000002F, 0x00001000, 0x0004002B, 0x00000006,
    0x00000036, 0x000003FD, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200F8,
    0x00000005, 0x00050041, 0x0000000D, 0x0000000E, 0x0000000B, 0x0000000C, 0x0004003D, 0x00000006,
    0x0000000F, 0x0000000E, 0x00050041, 0x0000001D, 0x0000001E, 0x0000001A, 0x0000001C, 0x0004003D,
    0x00000015, 0x0000001F, 0x0000001E, 0x00040078, 0x00000010, 0x00000020, 0x0000001F, 0x00050041,
    0x0000001D, 0x00000022, 0x0000001A, 0x00000021, 0x0004003D, 0x00000015, 0x00000023, 0x00000022,
    0x00040078, 0x00000010, 0x00000024, 0x00000023, 0x00060041, 0x00000028, 0x00000029, 0x00000020,
    0x0000001C, 0x0000000F, 0x0006003D, 0x00000006, 0x0000002A, 0x00000029, 0x00000002, 0x00000004,
    0x00050080, 0x00000006, 0x0000002E, 0x0000000F, 0x0000002D, 0x00050089, 0x00000006, 0x00000030,
    0x0000002E, 0x0000002F, 0x00060041, 0x00000028, 0x00000031, 0x00000020, 0x0000001C, 0x00000030,
    0x0006003D, 0x00000006, 0x00000032, 0x00000031, 0x00000002, 0x00000004, 0x000500C6, 0x00000006,
    0x00000033, 0x0000002A, 0x00000032, 0x00050080, 0x00000006, 0x00000037, 0x0000000F, 0x00000036,
    0x00050089, 0x00000006, 0x00000038, 0x00000037, 0x0000002F, 0x00060041, 0x00000028, 0x00000039,
    0x00000020, 0x0000001C, 0x00000038, 0x0006003D, 0x00000006, 0x0000003A, 0x00000039, 0x00000002,
    0x00000004, 0x00050080, 0x00000006, 0x0000003B, 0x00000033, 0x0000003A, 0x00060041, 0x00000028,
    0x0000003C, 0x00000024, 0x0000001C, 0x0000000F, 0x0005003E, 0x0000003C, 0x0000003B, 0x00000002,
    0x00000004, 0x000100FD, 0x00010038,
];

const CS_P3: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x00000044, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E,
    0x00000000, 0x0003000E, 0x000014E4, 0x00000001, 0x0007000F, 0x00000005, 0x00000004, 0x6E69616D,
    0x00000000, 0x0000000B, 0x0000001A, 0x00060010, 0x00000004, 0x00000011, 0x00000040, 0x00000001,
    0x00000001, 0x00040047, 0x0000000B, 0x0000000B, 0x0000001B, 0x00040047, 0x00000011, 0x00000006,
    0x00000004, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x00000017, 0x00000006, 0x00000004, 0x00030047, 0x00000018, 0x00000002,
    0x00050048, 0x00000018, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000018, 0x00000001,
    0x00000023, 0x00000008, 0x00050048, 0x00000018, 0x00000002, 0x00000023, 0x00000010, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000A, 0x00000001, 0x00000009,
    0x0004003B, 0x0000000A, 0x0000000B, 0x00000001, 0x0004002B, 0x00000006, 0x0000000C, 0x00000000,
    0x00040020, 0x0000000D, 0x00000001, 0x00000006, 0x00030027, 0x00000010, 0x000014E5, 0x0003001D,
    0x00000011, 0x00000006, 0x0003001E, 0x00000012, 0x00000011, 0x00040020, 0x00000010, 0x000014E5,
    0x00000012, 0x00040015, 0x00000015, 0x00000040, 0x00000000, 0x0004002B, 0x00000006, 0x00000016,
    0x0000001C, 0x0004001C, 0x00000017, 0x00000006, 0x00000016, 0x0005001E, 0x00000018, 0x00000015,
    0x00000015, 0x00000017, 0x00040020, 0x00000019, 0x00000009, 0x00000018, 0x0004003B, 0x00000019,
    0x0000001A, 0x00000009, 0x00040015, 0x0000001B, 0x00000020, 0x00000001, 0x0004002B, 0x0000001B,
    0x0000001C, 0x00000000, 0x00040020, 0x0000001D, 0x00000009, 0x00000015, 0x0004002B, 0x00000006,
    0x00000029, 0x00000040, 0x00020014, 0x0000002A, 0x00040020, 0x00000031, 0x000014E5, 0x00000006,
    0x0004002B, 0x0000001B, 0x00000037, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200F8, 0x00000005, 0x00050041, 0x0000000D, 0x0000000E, 0x0000000B, 0x0000000C,
    0x0004003D, 0x00000006, 0x0000000F, 0x0000000E, 0x00050041, 0x0000001D, 0x0000001E, 0x0000001A,
    0x0000001C, 0x0004003D, 0x00000015, 0x0000001F, 0x0000001E, 0x00040078, 0x00000010, 0x00000020,
    0x0000001F, 0x000200F9, 0x00000023, 0x000200F8, 0x00000023, 0x000700F5, 0x00000006, 0x00000043,
    0x0000000C, 0x00000005, 0x00000035, 0x00000024, 0x000700F5, 0x00000006, 0x00000042, 0x0000000C,
    0x00000005, 0x00000038, 0x00000024, 0x000500B0, 0x0000002A, 0x0000002B, 0x00000042, 0x00000029,
    0x000400F6, 0x00000025, 0x00000024, 0x00000000, 0x000400FA, 0x0000002B, 0x00000024, 0x00000025,
    0x000200F8, 0x00000024, 0x00050084, 0x00000006, 0x0000002F, 0x00000042, 0x00000029, 0x00050080,
    0x00000006, 0x00000030, 0x0000000F, 0x0000002F, 0x00060041, 0x00000031, 0x00000032, 0x00000020,
    0x0000001C, 0x00000030, 0x0006003D, 0x00000006, 0x00000033, 0x00000032, 0x00000002, 0x00000004,
    0x00050080, 0x00000006, 0x00000035, 0x00000043, 0x00000033, 0x00050080, 0x00000006, 0x00000038,
    0x00000042, 0x00000037, 0x000200F9, 0x00000023, 0x000200F8, 0x00000025, 0x00050041, 0x0000001D,
    0x00000039, 0x0000001A, 0x00000037, 0x0004003D, 0x00000015, 0x0000003A, 0x00000039, 0x00040078,
    0x00000010, 0x0000003B, 0x0000003A, 0x00060041, 0x00000031, 0x0000003E, 0x0000003B, 0x0000001C,
    0x0000000F, 0x0005003E, 0x0000003E, 0x00000043, 0x00000002, 0x00000004, 0x000100FD, 0x00010038,
];

const CS_COLOR: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x00000055, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E,
    0x00000000, 0x0003000E, 0x000014E4, 0x00000001, 0x0007000F, 0x00000005, 0x00000004, 0x6E69616D,
    0x00000000, 0x00000026, 0x00000030, 0x00060010, 0x00000004, 0x00000011, 0x00000040, 0x00000001,
    0x00000001, 0x00040047, 0x00000026, 0x0000000B, 0x0000001C, 0x00040047, 0x0000002D, 0x00000006,
    0x00000004, 0x00030047, 0x0000002E, 0x00000002, 0x00050048, 0x0000002E, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x0000002E, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x0000002E,
    0x00000002, 0x00000023, 0x00000010, 0x00040047, 0x00000036, 0x00000006, 0x00000004, 0x00030047,
    0x00000037, 0x00000002, 0x00050048, 0x00000037, 0x00000000, 0x00000023, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x0004002B, 0x00000006, 0x0000000E, 0x9E3779B1, 0x0004002B, 0x00000006, 0x00000010, 0x7F4A7C15,
    0x00040015, 0x00000013, 0x00000020, 0x00000001, 0x0004002B, 0x00000013, 0x00000014, 0x0000000F,
    0x0004002B, 0x00000006, 0x00000018, 0x85EBCA6B, 0x0004002B, 0x00000013, 0x0000001C, 0x0000000D,
    0x00040017, 0x00000024, 0x00000006, 0x00000003, 0x00040020, 0x00000025, 0x00000001, 0x00000024,
    0x0004003B, 0x00000025, 0x00000026, 0x00000001, 0x0004002B, 0x00000006, 0x00000027, 0x00000000,
    0x00040020, 0x00000028, 0x00000001, 0x00000006, 0x00040015, 0x0000002B, 0x00000040, 0x00000000,
    0x0004002B, 0x00000006, 0x0000002C, 0x0000001C, 0x0004001C, 0x0000002D, 0x00000006, 0x0000002C,
    0x0005001E, 0x0000002E, 0x0000002B, 0x0000002B, 0x0000002D, 0x00040020, 0x0000002F, 0x00000009,
    0x0000002E, 0x0004003B, 0x0000002F, 0x00000030, 0x00000009, 0x0004002B, 0x00000013, 0x00000031,
    0x00000000, 0x00040020, 0x00000032, 0x00000009, 0x0000002B, 0x00030027, 0x00000035, 0x000014E5,
    0x0003001D, 0x00000036, 0x00000006, 0x0003001E, 0x00000037, 0x00000036, 0x00040020, 0x00000035,
    0x000014E5, 0x00000037, 0x0004002B, 0x00000006, 0x0000003B, 0x000C0105, 0x00040020, 0x0000003F,
    0x000014E5, 0x00000006, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200F8,
    0x00000005, 0x00050041, 0x00000028, 0x00000029, 0x00000026, 0x00000027, 0x0004003D, 0x00000006,
    0x0000002A, 0x00000029, 0x00050041, 0x00000032, 0x00000033, 0x00000030, 0x00000031, 0x0004003D,
    0x0000002B, 0x00000034, 0x00000033, 0x00040078, 0x00000035, 0x00000038, 0x00000034, 0x000500C6,
    0x00000006, 0x0000003C, 0x0000002A, 0x0000003B, 0x00050084, 0x00000006, 0x00000049, 0x0000003C,
    0x0000000E, 0x00050080, 0x00000006, 0x0000004A, 0x00000049, 0x00000010, 0x000500C2, 0x00000006,
    0x0000004C, 0x0000004A, 0x00000014, 0x000500C6, 0x00000006, 0x0000004E, 0x0000004A, 0x0000004C,
    0x00050084, 0x00000006, 0x00000050, 0x0000004E, 0x00000018, 0x000500C2, 0x00000006, 0x00000052,
    0x00000050, 0x0000001C, 0x000500C6, 0x00000006, 0x00000054, 0x00000050, 0x00000052, 0x00060041,
    0x0000003F, 0x00000040, 0x00000038, 0x00000031, 0x0000002A, 0x0005003E, 0x00000040, 0x00000054,
    0x00000002, 0x00000004, 0x000100FD, 0x00010038,
];

const VS_FULL: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x0000002C, 0x00000000, 0x00020011, 0x00000001, 0x0006000B,
    0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E, 0x00000000, 0x0003000E, 0x00000000, 0x00000001,
    0x0007000F, 0x00000000, 0x00000004, 0x6E69616D, 0x00000000, 0x0000000C, 0x0000001D, 0x00040047,
    0x0000000C, 0x0000000B, 0x0000002A, 0x00030047, 0x0000001B, 0x00000002, 0x00050048, 0x0000001B,
    0x00000000, 0x0000000B, 0x00000000, 0x00050048, 0x0000001B, 0x00000001, 0x0000000B, 0x00000001,
    0x00050048, 0x0000001B, 0x00000002, 0x0000000B, 0x00000003, 0x00050048, 0x0000001B, 0x00000003,
    0x0000000B, 0x00000004, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x0000000A,
    0x00000020, 0x00000001, 0x00040020, 0x0000000B, 0x00000001, 0x0000000A, 0x0004003B, 0x0000000B,
    0x0000000C, 0x00000001, 0x0004002B, 0x0000000A, 0x0000000E, 0x00000001, 0x0004002B, 0x0000000A,
    0x00000010, 0x00000002, 0x00040017, 0x00000017, 0x00000006, 0x00000004, 0x00040015, 0x00000018,
    0x00000020, 0x00000000, 0x0004002B, 0x00000018, 0x00000019, 0x00000001, 0x0004001C, 0x0000001A,
    0x00000006, 0x00000019, 0x0006001E, 0x0000001B, 0x00000017, 0x00000006, 0x0000001A, 0x0000001A,
    0x00040020, 0x0000001C, 0x00000003, 0x0000001B, 0x0004003B, 0x0000001C, 0x0000001D, 0x00000003,
    0x0004002B, 0x0000000A, 0x0000001E, 0x00000000, 0x0004002B, 0x00000006, 0x00000020, 0x40000000,
    0x0004002B, 0x00000006, 0x00000022, 0x3F800000, 0x0004002B, 0x00000006, 0x00000025, 0x00000000,
    0x00040020, 0x00000029, 0x00000003, 0x00000017, 0x0005002C, 0x00000007, 0x0000002B, 0x00000022,
    0x00000022, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200F8, 0x00000005,
    0x0004003D, 0x0000000A, 0x0000000D, 0x0000000C, 0x000500C4, 0x0000000A, 0x0000000F, 0x0000000D,
    0x0000000E, 0x000500C7, 0x0000000A, 0x00000011, 0x0000000F, 0x00000010, 0x0004006F, 0x00000006,
    0x00000012, 0x00000011, 0x000500C7, 0x0000000A, 0x00000014, 0x0000000D, 0x00000010, 0x0004006F,
    0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007, 0x00000016, 0x00000012, 0x00000015,
    0x0005008E, 0x00000007, 0x00000021, 0x00000016, 0x00000020, 0x00050083, 0x00000007, 0x00000024,
    0x00000021, 0x0000002B, 0x00050051, 0x00000006, 0x00000026, 0x00000024, 0x00000000, 0x00050051,
    0x00000006, 0x00000027, 0x00000024, 0x00000001, 0x00070050, 0x00000017, 0x00000028, 0x00000026,
    0x00000027, 0x00000025, 0x00000022, 0x00050041, 0x00000029, 0x0000002A, 0x0000001D, 0x0000001E,
    0x0003003E, 0x0000002A, 0x00000028, 0x000100FD, 0x00010038,
];

const PS_COLOR: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x00000038, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E,
    0x00000000, 0x0003000E, 0x000014E4, 0x00000001, 0x0008000F, 0x00000004, 0x00000004, 0x6E69616D,
    0x00000000, 0x0000000D, 0x00000013, 0x0000001B, 0x00030010, 0x00000004, 0x00000007, 0x00040047,
    0x0000000D, 0x0000000B, 0x0000000F, 0x00040047, 0x00000013, 0x0000001E, 0x00000000, 0x00040047,
    0x00000017, 0x00000006, 0x00000004, 0x00040047, 0x00000018, 0x00000006, 0x00000004, 0x00030047,
    0x00000019, 0x00000002, 0x00050048, 0x00000019, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
    0x00000019, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x00000019, 0x00000002, 0x00000023,
    0x00000010, 0x00050048, 0x00000019, 0x00000003, 0x00000023, 0x00000018, 0x00050048, 0x00000019,
    0x00000004, 0x00000023, 0x00000020, 0x00050048, 0x00000019, 0x00000005, 0x00000023, 0x00000050,
    0x00040047, 0x00000021, 0x00000006, 0x00000004, 0x00030047, 0x00000022, 0x00000002, 0x00040048,
    0x00000022, 0x00000000, 0x00000018, 0x00050048, 0x00000022, 0x00000000, 0x00000023, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020,
    0x00000001, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00030016, 0x0000000A, 0x00000020,
    0x00040017, 0x0000000B, 0x0000000A, 0x00000004, 0x00040020, 0x0000000C, 0x00000001, 0x0000000B,
    0x0004003B, 0x0000000C, 0x0000000D, 0x00000001, 0x00040017, 0x0000000E, 0x0000000A, 0x00000002,
    0x00040020, 0x00000012, 0x00000003, 0x0000000B, 0x0004003B, 0x00000012, 0x00000013, 0x00000003,
    0x00040015, 0x00000014, 0x00000040, 0x00000000, 0x00040015, 0x00000015, 0x00000020, 0x00000000,
    0x0004002B, 0x00000015, 0x00000016, 0x0000000C, 0x0004001C, 0x00000017, 0x00000015, 0x00000016,
    0x0004001C, 0x00000018, 0x00000015, 0x00000016, 0x0008001E, 0x00000019, 0x00000014, 0x00000014,
    0x00000014, 0x00000014, 0x00000017, 0x00000018, 0x00040020, 0x0000001A, 0x00000009, 0x00000019,
    0x0004003B, 0x0000001A, 0x0000001B, 0x00000009, 0x0004002B, 0x00000006, 0x0000001C, 0x00000002,
    0x00040020, 0x0000001D, 0x00000009, 0x00000014, 0x00030027, 0x00000020, 0x000014E5, 0x0003001D,
    0x00000021, 0x00000015, 0x0003001E, 0x00000022, 0x00000021, 0x00040020, 0x00000020, 0x000014E5,
    0x00000022, 0x0004002B, 0x00000006, 0x00000024, 0x00000000, 0x0004002B, 0x00000006, 0x0000002A,
    0x00000005, 0x00040020, 0x0000002B, 0x00000009, 0x00000015, 0x00040020, 0x00000034, 0x000014E5,
    0x00000015, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200F8, 0x00000005,
    0x0004003D, 0x0000000B, 0x0000000F, 0x0000000D, 0x0007004F, 0x0000000E, 0x00000010, 0x0000000F,
    0x0000000F, 0x00000000, 0x00000001, 0x0004006E, 0x00000007, 0x00000011, 0x00000010, 0x00050041,
    0x0000001D, 0x0000001E, 0x0000001B, 0x0000001C, 0x0004003D, 0x00000014, 0x0000001F, 0x0000001E,
    0x00040078, 0x00000020, 0x00000023, 0x0000001F, 0x00050051, 0x00000006, 0x00000028, 0x00000011,
    0x00000001, 0x0004007C, 0x00000015, 0x00000029, 0x00000028, 0x00060041, 0x0000002B, 0x0000002C,
    0x0000001B, 0x0000002A, 0x00000024, 0x0004003D, 0x00000015, 0x0000002D, 0x0000002C, 0x00050084,
    0x00000015, 0x0000002E, 0x00000029, 0x0000002D, 0x00050051, 0x00000006, 0x00000031, 0x00000011,
    0x00000000, 0x0004007C, 0x00000015, 0x00000032, 0x00000031, 0x00050080, 0x00000015, 0x00000033,
    0x0000002E, 0x00000032, 0x00060041, 0x00000034, 0x00000035, 0x00000023, 0x00000024, 0x00000033,
    0x0006003D, 0x00000015, 0x00000036, 0x00000035, 0x00000002, 0x00000004, 0x0006000C, 0x0000000B,
    0x00000037, 0x00000001, 0x00000040, 0x00000036, 0x0003003E, 0x00000013, 0x00000037, 0x000100FD,
    0x00010038,
];

const CS_DEPTH: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x0000003D, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014B5, 0x00020011, 0x000014B6, 0x00020011, 0x000014BB, 0x00020011,
    0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E, 0x00000000, 0x0003000E,
    0x000014E4, 0x00000001, 0x0008000F, 0x00000005, 0x00000004, 0x6E69616D, 0x00000000, 0x0000000D,
    0x00000017, 0x0000002E, 0x00060010, 0x00000004, 0x00000011, 0x00000010, 0x00000010, 0x00000001,
    0x00040047, 0x0000000D, 0x0000000B, 0x0000001C, 0x00040047, 0x00000014, 0x00000006, 0x00000004,
    0x00030047, 0x00000015, 0x00000002, 0x00050048, 0x00000015, 0x00000000, 0x00000023, 0x00000000,
    0x00050048, 0x00000015, 0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x00000015, 0x00000002,
    0x00000023, 0x00000010, 0x00040047, 0x0000001E, 0x00000006, 0x00000004, 0x00030047, 0x0000001F,
    0x00000002, 0x00050048, 0x0000001F, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000002E,
    0x00000021, 0x00000000, 0x00040047, 0x0000002E, 0x00000022, 0x00000000, 0x00030047, 0x00000033,
    0x000014B4, 0x00030047, 0x00000035, 0x000014B4, 0x00030047, 0x00000036, 0x000014B4, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000001,
    0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x0000000A, 0x00000020, 0x00000000,
    0x00040017, 0x0000000B, 0x0000000A, 0x00000003, 0x00040020, 0x0000000C, 0x00000001, 0x0000000B,
    0x0004003B, 0x0000000C, 0x0000000D, 0x00000001, 0x00040017, 0x0000000E, 0x0000000A, 0x00000002,
    0x00040015, 0x00000012, 0x00000040, 0x00000000, 0x0004002B, 0x0000000A, 0x00000013, 0x0000001C,
    0x0004001C, 0x00000014, 0x0000000A, 0x00000013, 0x0005001E, 0x00000015, 0x00000012, 0x00000012,
    0x00000014, 0x00040020, 0x00000016, 0x00000009, 0x00000015, 0x0004003B, 0x00000016, 0x00000017,
    0x00000009, 0x0004002B, 0x00000006, 0x00000018, 0x00000000, 0x00040020, 0x00000019, 0x00000009,
    0x00000012, 0x00030027, 0x0000001C, 0x000014E5, 0x00030016, 0x0000001D, 0x00000020, 0x0003001D,
    0x0000001E, 0x0000001D, 0x0003001E, 0x0000001F, 0x0000001E, 0x00040020, 0x0000001C, 0x000014E5,
    0x0000001F, 0x0004002B, 0x00000006, 0x00000025, 0x00000010, 0x00090019, 0x0000002B, 0x0000001D,
    0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001D, 0x0000002C,
    0x0000002B, 0x00040020, 0x0000002D, 0x00000000, 0x0000002C, 0x0004003B, 0x0000002D, 0x0000002E,
    0x00000000, 0x0004002B, 0x00000006, 0x0000002F, 0x00000002, 0x00040020, 0x00000030, 0x00000009,
    0x0000000A, 0x00040020, 0x00000034, 0x00000000, 0x0000002B, 0x00040017, 0x00000038, 0x0000001D,
    0x00000004, 0x00040020, 0x0000003B, 0x000014E5, 0x0000001D, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200F8, 0x00000005, 0x0004003D, 0x0000000B, 0x0000000F, 0x0000000D,
    0x0007004F, 0x0000000E, 0x00000010, 0x0000000F, 0x0000000F, 0x00000000, 0x00000001, 0x0004007C,
    0x00000007, 0x00000011, 0x00000010, 0x00050041, 0x00000019, 0x0000001A, 0x00000017, 0x00000018,
    0x0004003D, 0x00000012, 0x0000001B, 0x0000001A, 0x00040078, 0x0000001C, 0x00000020, 0x0000001B,
    0x00050051, 0x00000006, 0x00000024, 0x00000011, 0x00000001, 0x00050084, 0x00000006, 0x00000026,
    0x00000024, 0x00000025, 0x00050051, 0x00000006, 0x00000029, 0x00000011, 0x00000000, 0x00050080,
    0x00000006, 0x0000002A, 0x00000026, 0x00000029, 0x00060041, 0x00000030, 0x00000031, 0x00000017,
    0x0000002F, 0x00000018, 0x0004003D, 0x0000000A, 0x00000032, 0x00000031, 0x00040053, 0x0000000A,
    0x00000033, 0x00000032, 0x00050041, 0x00000034, 0x00000035, 0x0000002E, 0x00000033, 0x0004003D,
    0x0000002B, 0x00000036, 0x00000035, 0x0007005F, 0x00000038, 0x00000039, 0x00000036, 0x00000011,
    0x00000002, 0x00000018, 0x00050051, 0x0000001D, 0x0000003A, 0x00000039, 0x00000000, 0x00060041,
    0x0000003B, 0x0000003C, 0x00000020, 0x00000018, 0x0000002A, 0x0005003E, 0x0000003C, 0x0000003A,
    0x00000002, 0x00000004, 0x000100FD, 0x00010038,
];

const CS_ARGS: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x00000041, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E,
    0x00000000, 0x0003000E, 0x000014E4, 0x00000001, 0x0007000F, 0x00000005, 0x00000004, 0x6E69616D,
    0x00000000, 0x0000000B, 0x0000001F, 0x00060010, 0x00000004, 0x00000011, 0x00000010, 0x00000001,
    0x00000001, 0x00040047, 0x0000000B, 0x0000000B, 0x0000001B, 0x00040047, 0x00000016, 0x00000006,
    0x00000004, 0x00030047, 0x00000017, 0x00000002, 0x00050048, 0x00000017, 0x00000000, 0x00000023,
    0x00000000, 0x00040047, 0x0000001C, 0x00000006, 0x00000004, 0x00030047, 0x0000001D, 0x00000002,
    0x00050048, 0x0000001D, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000001D, 0x00000001,
    0x00000023, 0x00000008, 0x00050048, 0x0000001D, 0x00000002, 0x00000023, 0x00000010, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x00040017, 0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000A, 0x00000001, 0x00000009,
    0x0004003B, 0x0000000A, 0x0000000B, 0x00000001, 0x0004002B, 0x00000006, 0x0000000C, 0x00000000,
    0x00040020, 0x0000000D, 0x00000001, 0x00000006, 0x00020014, 0x00000011, 0x00030027, 0x00000015,
    0x000014E5, 0x0003001D, 0x00000016, 0x00000006, 0x0003001E, 0x00000017, 0x00000016, 0x00040020,
    0x00000015, 0x000014E5, 0x00000017, 0x00040015, 0x0000001A, 0x00000040, 0x00000000, 0x0004002B,
    0x00000006, 0x0000001B, 0x0000001C, 0x0004001C, 0x0000001C, 0x00000006, 0x0000001B, 0x0005001E,
    0x0000001D, 0x0000001A, 0x0000001A, 0x0000001C, 0x00040020, 0x0000001E, 0x00000009, 0x0000001D,
    0x0004003B, 0x0000001E, 0x0000001F, 0x00000009, 0x00040015, 0x00000020, 0x00000020, 0x00000001,
    0x0004002B, 0x00000020, 0x00000021, 0x00000000, 0x00040020, 0x00000022, 0x00000009, 0x0000001A,
    0x0004002B, 0x00000006, 0x00000027, 0x00000007, 0x00040020, 0x00000028, 0x000014E5, 0x00000006,
    0x0004002B, 0x00000020, 0x0000002B, 0x00000001, 0x0004002B, 0x00000006, 0x0000002C, 0x00000002,
    0x0004002B, 0x00000020, 0x0000002F, 0x00000002, 0x0004002B, 0x00000006, 0x00000030, 0x00000001,
    0x0004002B, 0x00000006, 0x00000033, 0x0000000E, 0x0004002B, 0x00000006, 0x0000003B, 0x00000003,
    0x0004002B, 0x00000006, 0x0000003E, 0x00000005, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200F8, 0x00000005, 0x00050041, 0x0000000D, 0x0000000E, 0x0000000B, 0x0000000C,
    0x0004003D, 0x00000006, 0x0000000F, 0x0000000E, 0x000500AA, 0x00000011, 0x00000012, 0x0000000F,
    0x0000000C, 0x000300F7, 0x00000014, 0x00000000, 0x000400FA, 0x00000012, 0x00000013, 0x00000014,
    0x000200F8, 0x00000013, 0x00050041, 0x00000022, 0x00000023, 0x0000001F, 0x00000021, 0x0004003D,
    0x0000001A, 0x00000024, 0x00000023, 0x00040078, 0x00000015, 0x00000025, 0x00000024, 0x00060041,
    0x00000028, 0x00000029, 0x00000025, 0x00000021, 0x00000021, 0x0005003E, 0x00000029, 0x00000027,
    0x00000002, 0x00000004, 0x00060041, 0x00000028, 0x0000002D, 0x00000025, 0x00000021, 0x0000002B,
    0x0005003E, 0x0000002D, 0x0000002C, 0x00000002, 0x00000004, 0x00060041, 0x00000028, 0x00000031,
    0x00000025, 0x00000021, 0x0000002F, 0x0005003E, 0x00000031, 0x00000030, 0x00000002, 0x00000004,
    0x000200F9, 0x00000014, 0x000200F8, 0x00000014, 0x000500B0, 0x00000011, 0x00000034, 0x0000000F,
    0x00000033, 0x000300F7, 0x00000036, 0x00000000, 0x000400FA, 0x00000034, 0x00000035, 0x00000036,
    0x000200F8, 0x00000035, 0x00050041, 0x00000022, 0x00000037, 0x0000001F, 0x0000002B, 0x0004003D,
    0x0000001A, 0x00000038, 0x00000037, 0x00040078, 0x00000015, 0x00000039, 0x00000038, 0x00050084,
    0x00000006, 0x0000003D, 0x0000003B, 0x0000000F, 0x00050080, 0x00000006, 0x0000003F, 0x0000003D,
    0x0000003E, 0x00060041, 0x00000028, 0x00000040, 0x00000039, 0x00000021, 0x0000000F, 0x0005003E,
    0x00000040, 0x0000003F, 0x00000002, 0x00000004, 0x000200F9, 0x00000036, 0x000200F8, 0x00000036,
    0x000100FD, 0x00010038,
];

const CS_INDIRECT: &[u32] = &[
    0x07230203, 0x00010600, 0x000D000B, 0x00000051, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x0000000B, 0x00020011, 0x000014E3, 0x0006000B, 0x00000001, 0x4C534C47, 0x6474732E, 0x3035342E,
    0x00000000, 0x0003000E, 0x000014E4, 0x00000001, 0x0008000F, 0x00000005, 0x00000004, 0x6E69616D,
    0x00000000, 0x0000000B, 0x00000017, 0x00000025, 0x00060010, 0x00000004, 0x00000011, 0x00000040,
    0x00000001, 0x00000001, 0x00040047, 0x0000000B, 0x0000000B, 0x0000001A, 0x00040047, 0x00000017,
    0x0000000B, 0x0000001B, 0x00040047, 0x00000022, 0x00000006, 0x00000004, 0x00030047, 0x00000023,
    0x00000002, 0x00050048, 0x00000023, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000023,
    0x00000001, 0x00000023, 0x00000008, 0x00050048, 0x00000023, 0x00000002, 0x00000023, 0x00000010,
    0x00040047, 0x0000002C, 0x00000006, 0x00000004, 0x00030047, 0x0000002D, 0x00000002, 0x00050048,
    0x0000002D, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000004D, 0x00000002, 0x00050048,
    0x0000004D, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000009, 0x00000006,
    0x00000003, 0x00040020, 0x0000000A, 0x00000001, 0x00000009, 0x0004003B, 0x0000000A, 0x0000000B,
    0x00000001, 0x0004002B, 0x00000006, 0x0000000C, 0x00000001, 0x00040020, 0x0000000D, 0x00000001,
    0x00000006, 0x0004002B, 0x00000006, 0x00000010, 0x00000007, 0x0004002B, 0x00000006, 0x00000012,
    0x00000000, 0x0004003B, 0x0000000A, 0x00000017, 0x00000001, 0x0004002B, 0x00000006, 0x0000001C,
    0x00000040, 0x00040015, 0x00000020, 0x00000040, 0x00000000, 0x0004002B, 0x00000006, 0x00000021,
    0x0000001C, 0x0004001C, 0x00000022, 0x00000006, 0x00000021, 0x0005001E, 0x00000023, 0x00000020,
    0x00000020, 0x00000022, 0x00040020, 0x00000024, 0x00000009, 0x00000023, 0x0004003B, 0x00000024,
    0x00000025, 0x00000009, 0x00040015, 0x00000026, 0x00000020, 0x00000001, 0x0004002B, 0x00000026,
    0x00000027, 0x00000000, 0x00040020, 0x00000028, 0x00000009, 0x00000020, 0x00030027, 0x0000002B,
    0x000014E5, 0x0003001D, 0x0000002C, 0x00000006, 0x0003001E, 0x0000002D, 0x0000002C, 0x00040020,
    0x0000002B, 0x000014E5, 0x0000002D, 0x0004002B, 0x00000026, 0x00000030, 0x00000001, 0x00040020,
    0x00000035, 0x000014E5, 0x00000006, 0x00020014, 0x0000003F, 0x0004002B, 0x00000026, 0x00000043,
    0x00000002, 0x00040020, 0x00000044, 0x00000009, 0x00000006, 0x00040017, 0x00000049, 0x00000006,
    0x00000002, 0x00030027, 0x0000004C, 0x000014E5, 0x0003001E, 0x0000004D, 0x00000006, 0x00040020,
    0x0000004C, 0x000014E5, 0x0000004D, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200F8, 0x00000005, 0x00050041, 0x0000000D, 0x0000000E, 0x0000000B, 0x0000000C, 0x0004003D,
    0x00000006, 0x0000000F, 0x0000000E, 0x00050084, 0x00000006, 0x00000011, 0x0000000F, 0x00000010,
    0x00050041, 0x0000000D, 0x00000013, 0x0000000B, 0x00000012, 0x0004003D, 0x00000006, 0x00000014,
    0x00000013, 0x00050080, 0x00000006, 0x00000015, 0x00000011, 0x00000014, 0x00050041, 0x0000000D,
    0x00000018, 0x00000017, 0x00000012, 0x0004003D, 0x00000006, 0x00000019, 0x00000018, 0x00050084,
    0x00000006, 0x0000001D, 0x00000015, 0x0000001C, 0x00050080, 0x00000006, 0x0000001F, 0x0000001D,
    0x00000019, 0x00050041, 0x00000028, 0x00000029, 0x00000025, 0x00000027, 0x0004003D, 0x00000020,
    0x0000002A, 0x00000029, 0x00040078, 0x0000002B, 0x0000002E, 0x0000002A, 0x00050041, 0x00000028,
    0x00000031, 0x00000025, 0x00000030, 0x0004003D, 0x00000020, 0x00000032, 0x00000031, 0x00040078,
    0x0000002B, 0x00000033, 0x00000032, 0x00060041, 0x00000035, 0x00000036, 0x00000033, 0x00000027,
    0x00000015, 0x0006003D, 0x00000006, 0x00000037, 0x00000036, 0x00000002, 0x00000004, 0x00050080,
    0x00000006, 0x00000039, 0x00000019, 0x0000000C, 0x00050084, 0x00000006, 0x0000003A, 0x00000037,
    0x00000039, 0x00050080, 0x00000006, 0x0000003C, 0x0000003A, 0x0000001F, 0x00060041, 0x00000035,
    0x0000003D, 0x0000002E, 0x00000027, 0x0000001F, 0x0005003E, 0x0000003D, 0x0000003C, 0x00000002,
    0x00000004, 0x000500AA, 0x0000003F, 0x00000040, 0x00000019, 0x00000012, 0x000300F7, 0x00000042,
    0x00000000, 0x000400FA, 0x00000040, 0x00000041, 0x00000042, 0x000200F8, 0x00000041, 0x00060041,
    0x00000044, 0x00000045, 0x00000025, 0x00000043, 0x00000027, 0x0004003D, 0x00000006, 0x00000046,
    0x00000045, 0x00060041, 0x00000044, 0x00000047, 0x00000025, 0x00000043, 0x00000030, 0x0004003D,
    0x00000006, 0x00000048, 0x00000047, 0x00050050, 0x00000049, 0x0000004A, 0x00000046, 0x00000048,
    0x0004007C, 0x00000020, 0x0000004B, 0x0000004A, 0x00040078, 0x0000004C, 0x0000004E, 0x0000004B,
    0x00050041, 0x00000035, 0x0000004F, 0x0000004E, 0x00000027, 0x000700EA, 0x00000006, 0x00000050,
    0x0000004F, 0x0000000C, 0x00000012, 0x0000000C, 0x000200F9, 0x00000042, 0x000200F8, 0x00000042,
    0x000100FD, 0x00010038,
];


fn put(p: &mut [u8], at: usize, v: u64, n: usize) {
    p[at..at + n].copy_from_slice(&v.to_le_bytes()[..n]);
}

// A wave32 pixel-shader container (DXBC > DXIL XDAT > XBCH zlib-stored > FSSM) around `code`, as stall_guard_lds builds for compute.
fn ps_container(code: &[u32]) -> Vec<u8> {
    const REC: usize = 0x80;
    const PATCH_BYTES: usize = 4 + 10 * 10 * 4;
    let code_at = REC + 0x54 + 0x14c + 8 * PATCH_BYTES;
    let bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut p = vec![0u8; code_at + bytes.len()];
    put(&mut p, 0, 6, 8);
    for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x48, 0x60] {
        put(&mut p, off, 0xDEAD_BEEF_DEAD_BEEF, 8);
    }
    for (at, v, n) in [(0x30, REC, 8), (REC, code_at, 8), (REC + 8, bytes.len(), 8), (REC + 0x14, 1 << 5, 4), (REC + 0x50, 4, 4)] {
        put(&mut p, at, v as u64, n);
    }
    for mrt in 0..8 {
        put(&mut p, REC + 0x54 + 0x14c + mrt * PATCH_BYTES, u64::from(u32::MAX), 4);
    }
    p[code_at..].copy_from_slice(&bytes);
    let mut fssm = b"FSSM".to_vec();
    fssm.extend_from_slice(&0x101u32.to_le_bytes());
    fssm.extend_from_slice(&(p.len() as u64).to_le_bytes());
    fssm.extend_from_slice(&p);
    let (mut a, mut b) = (1u32, 0u32);
    for &x in &fssm {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    let n = u16::try_from(fssm.len()).expect("stored deflate block holds at most 64 KiB");
    let mut z = vec![0x78, 0x01, 0x01];
    z.extend_from_slice(&n.to_le_bytes());
    z.extend_from_slice(&(!n).to_le_bytes());
    z.extend_from_slice(&fssm);
    z.extend_from_slice(&((b << 16) | a).to_be_bytes());
    let mut blob = b"XBCH".to_vec();
    for v in [3u32, z.len() as u32, 0, fssm.len() as u32, 0] {
        blob.extend_from_slice(&v.to_le_bytes());
    }
    blob.extend_from_slice(&z);
    let mut dxil = vec![0u8; 0x30];
    dxil[0x18..0x1c].copy_from_slice(b"XDAT");
    for (at, v) in [(0x1c, 1u32), (0x20, 0x24), (0x24, 0x0d), (0x28, 0x30), (0x2c, blob.len() as u32)] {
        dxil[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    dxil.extend_from_slice(&blob);
    // Without this SV_Target row the translator drops every `exp mrt0` and the shader writes nothing.
    let mut osg1 = Vec::new();
    for v in [1u32, 8, 0, 8 + 32, 0, 64, 3, 0, 0x0f | 0x0f << 8, 0] {
        osg1.extend_from_slice(&v.to_le_bytes());
    }
    osg1.extend_from_slice(b"SV_Target\0");
    let dxil_at = 0x28u32;
    let osg1_at = dxil_at + 8 + dxil.len() as u32;
    let mut c = b"DXBC".to_vec();
    c.extend_from_slice(&[0u8; 16]);
    c.extend_from_slice(&1u32.to_le_bytes());
    for v in [osg1_at + 8 + osg1.len() as u32, 2, dxil_at, osg1_at] {
        c.extend_from_slice(&v.to_le_bytes());
    }
    for (tag, part) in [(b"DXIL", &dxil), (b"OSG1", &osg1)] {
        c.extend_from_slice(tag);
        c.extend_from_slice(&(part.len() as u32).to_le_bytes());
        c.extend_from_slice(part);
    }
    c
}

// s0 = 0; v0 = 0; do { v0 += 2^-10; s0 += 1 } while (s0 != 1024); export (v0, 2, 4, 1) so v0 = 1.0 only after all 1024 passes.
fn counted_loop_ps() -> Vec<u32> {
    let vmov = |dst: u32, src: u32| (0x3f << 25) | (dst << 17) | (1 << 9) | src;
    vec![
        0xb000_0000,
        vmov(0, 128),
        vmov(1, 244),
        vmov(2, 246),
        vmov(3, 242),
        (3 << 25) | 255,
        0x3a80_0000,
        0x8100_8100,
        0xb180_0400,
        0xbf84_fffb,
        0xf800_180f,
        0x0302_0100,
        0xbf81_0000,
    ]
}

#[test]
fn vk_ps_1024_iteration_loop_fills_rgba16f_target() {
    const DIM: u32 = 256;
    let backend = shared_backend();
    let fmt = DxgiFormat::R16G16B16A16_FLOAT;
    let desc = ResourceDesc { width: u64::from(DIM), height: DIM, format: fmt, ..rt_desc() };
    let rtv = RtvDesc { format: fmt, ..rtv_desc() };
    larp_shader::emit::set_host_max_wave(backend.capabilities().max_wave_size.max(32));
    let ps = larp_shader::emit_spirv::translate_spirv(&ps_container(&counted_loop_ps())).expect("counted-loop PS translation failed");
    let pso = graphics_pso(backend, Some((&ps.spirv, 13)), fmt);
    let rt = backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("create rt failed");
    let mut fp = [PlacedSubresourceFootprint::default(); 1];
    let rb = readback_buffer(backend, backend.copyable_footprints(&desc, 0, 1, 0, &mut fp));
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create_cmd_list failed");
    backend.cmd_barrier(cmd, &[], &[rt_discard_barrier(rt)], &[]);
    backend.cmd_clear_rtv(cmd, rt, &rtv, [0.5; 4], &[]);
    backend.cmd_set_render_targets(cmd, &[(rt, rtv)], None);
    let (w, h) = (DIM as f32, DIM as i32);
    backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: w, height: w, min_depth: 0.0, max_depth: 1.0 }]);
    backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: h, bottom: h }]);
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    backend.cmd_set_pipeline(cmd, pso);
    backend.cmd_draw_instanced(cmd, 3, 1, 0, 0);
    let to_copy = LegacyBarrier::ImageTransition { image: rt, subresource: u32::MAX, before: ResourceState::RENDER_TARGET.0, after: ResourceState::COPY_SOURCE.0 };
    backend.cmd_legacy_barriers(cmd, &[to_copy]);
    let (dst, src) = (TextureCopyLocation::PlacedFootprint { buffer: rb, footprint: fp[0] }, TextureCopyLocation::SubresourceIndex { image: rt, subresource: 0 });
    backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let base = backend.buffer_mapped_ptr(rb).expect("rb mapped");
    for y in 0..DIM as usize {
        let row = unsafe { std::slice::from_raw_parts(base.add(y * fp[0].footprint.row_pitch as usize).cast::<u16>(), DIM as usize * 4) };
        let bad = row.chunks(4).position(|px| px != [0x3C00, 0x4000, 0x4400, 0x3C00]);
        assert!(bad.is_none(), "row {y} px {bad:?}: want (1,2,4,1) after 1024 passes, not the 0.5 clear or a cut-short 0.125 sum: {:x?}", &row[bad.unwrap_or(0) * 4..][..4]);
    }
    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pso);
    backend.destroy_buffer(rb);
    backend.destroy_image(rt);
}
