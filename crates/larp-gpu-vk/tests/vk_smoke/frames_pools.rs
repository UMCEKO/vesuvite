use super::*;
use super::descbuf::{ChildOutcome, run_set0_child, set0_child_active, set0_child_done};

const ROLLOVER_CHILD: &str = "frames_pools::vk_descriptor_frame_rollover_child";

#[test]
fn vk_descriptor_frame_rollover_and_open_lists_guard() {
    run_set0_child(ROLLOVER_CHILD, &[("LARP_FRAME_LATENCY", "1")], &[]);
}

#[test]
#[ignore]
fn vk_descriptor_frame_rollover_child() {
    if !set0_child_active(ROLLOVER_CHILD) {
        return;
    }
    let backend = create_backend();
    rollover_and_open_lists_guard(&backend);
    set0_child_done(ChildOutcome::Ran);
}

fn rollover_and_open_lists_guard(backend: &VulkanBackend) {
    let host_frames = backend.descriptor_frame_count();
    let frame_count = backend.set0_region_count();
    assert!(frame_count >= 1, "expected at least 1 set0 region");
    assert!(host_frames >= frame_count, "host frames {host_frames} < set0 regions {frame_count}");
    if frame_count < 2 {
        if host_frames >= 2 {
            assert_persistent_set0_never_syncs(backend);
        }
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

pub(super) fn assert_persistent_set0_never_syncs(backend: &VulkanBackend) {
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
    let cs_pso = backend
        .create_compute_pipeline(&ComputePipelineDesc {
            cs: ShaderBytecode {
                target: ShaderTarget::Spirv,
                stage: ShaderStage::Compute,
                bytes: Arc::from(minimal_comp_spv()),
                hash: 0x7732_3264_0002,
                required_subgroup_size: None,
            },
            schema: StageBindingSchema::default(),
            cache_key: 0x7732_3264_0002,
        })
        .expect("create_compute_pipeline failed");
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create cmd failed");
    let fence = backend.create_fence(0).expect("create_fence failed");
    let (_, replayed_before, flip_waits_before, skips_before) = backend.descriptor_frame_stats();
    let (sync_waits_before, _, _) = backend.set0_pinned_sync_stats();

    let rounds = u64::from(backend.descriptor_frame_count()) * 2;
    for fence_val in 1..=rounds {
        backend.write_srv_buffer(view_heap, (fence_val % 8) as u32, buf, &srv_desc);
        if fence_val > 1 {
            backend.open_cmd_list(cmd).expect("reopen cmd failed");
        }
        backend.cmd_set_descriptor_heaps(cmd, Some(view_heap), None);
        backend.cmd_set_pipeline(cmd, cs_pso);
        backend.advance_descriptor_frame();
        backend.write_srv_buffer(view_heap, 8 + (fence_val % 8) as u32, buf, &srv_desc);
        backend.close_cmd_list(cmd).expect("close cmd failed");
        backend
            .queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, fence_val)])
            .expect("queue_submit failed");
        assert!(
            backend
                .fence_wait_cpu(fence, fence_val, FENCE_TIMEOUT_NS)
                .expect("fence_wait_cpu failed"),
            "persistent set0 fence {fence_val} timed out"
        );
        backend.advance_descriptor_frame();
    }

    let (requested, replayed, flip_waits, skips) = backend.descriptor_frame_stats();
    let (sync_waits, _, _) = backend.set0_pinned_sync_stats();
    assert!(requested > 0, "expected non-zero descriptor writes");
    assert_eq!((replayed, replayed_before), (0, 0), "persistent set0 must never replay");
    assert_eq!((flip_waits, flip_waits_before), (0, 0), "persistent set0 must not flip-wait");
    assert_eq!(skips, skips_before, "persistent set0 must not skip flips, even with an open list");
    assert_eq!(sync_waits, sync_waits_before, "persistent set0 must not sync-wait on submit");

    backend.destroy_cmd_list(cmd);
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
