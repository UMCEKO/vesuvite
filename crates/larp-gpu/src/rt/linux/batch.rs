#[allow(unused_imports)]
use super::*;

pub(super) fn find_block_offset(dest: u64) -> Option<(OwnedBuffer, u64, u64)> {
    let in_arena = crate::bvh::in_arena(dest);
    let handed = if in_arena { crate::bvh::handed_out(dest) } else { 0 };
    let b = blocks();
    let (&base, block) = b.by_gpu.range(..=dest).next_back()?;
    let offset = dest.checked_sub(base)?;
    if offset >= block.len {
        return None;
    }
    let avail = if in_arena {
        handed.min(block.len - offset)
    } else if dest == base {
        block.len
    } else {
        0
    };
    (avail > 0).then(|| (block.buf.clone(), offset, avail))
}

pub(crate) fn built(list: usize, count: u32, descs: *const u8) {
    record_batched(list, count, descs, false);
}

pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8, _cpu: *const u64) {
    record_batched(list, count, descs, true);
}

pub(super) fn record_batched(list: usize, count: u32, descs: *const u8, rehydrate: bool) {
    let Some(ready) = ready() else { return };
    let Some(backend) = crate::backend::backend() else { return };
    if count == 0 || descs.is_null() {
        return;
    }
    let base = descs as u64;
    let stride = if rehydrate { 0x30u64 } else { 0x50u64 };
    let mut raw_blas = Vec::new();
    let mut raw_tlas = Vec::new();
    for i in 0..u64::from(count) {
        let d = base + i * stride;
        let Some(dest) = read::<u64>(d) else { continue };
        let Some(mut h) = header(d + 8) else { continue };
        if rehydrate {
            h.flags &= !PERFORM_UPDATE;
        }
        let source = if rehydrate { 0 } else { read::<u64>(d + 32).unwrap_or(0) };
        let posts = if rehydrate { Vec::new() } else { post_asks(d) };
        if h.top {
            raw_tlas.push((dest, h, source, posts));
        } else {
            raw_blas.push((dest, h, source, posts));
        }
    }
    if raw_blas.is_empty() && raw_tlas.is_empty() {
        return;
    }
    struct PendingBuild {
        dest: u64,
        source: u64,
        top: bool,
        count: u32,
        flags: u32,
        handle: AccelStructHandle,
        src_handle: Option<AccelStructHandle>,
        inputs: AccelStructInputs,
        scratch_offset: u64,
        post: Option<(Arc<PostBuild>, u32)>,
        posts: Vec<u64>,
        tri_range: Option<Arc<Range>>,
        structure: Arc<Structure>,
        created_new: bool,
    }
    crate::list::with_recording(list as crate::object::This, |l, state| {
        let mut card_arena = BatchArena::new(false);
        let mut upload_arena = BatchArena::new(true);
        let mut remake_titles: Vec<u64> = Vec::new();
        let mut removed_titles: Vec<u64> = Vec::new();
        let mut displaced_early: Vec<Arc<Structure>> = Vec::new();
        let mut pending: Vec<PendingBuild> = Vec::new();
        let mut replaced: Vec<(u64, Arc<Structure>, Arc<Structure>)> = Vec::new();
        let mut scratch_len = 0u64;
        let mut prep_barrier = false;
        let mut ran_compute = false;
        let mut ensure_prep_barrier = |cmd: CmdListHandle| {
            if !prep_barrier {
                prep_barrier = true;
                emit_barrier(
                    backend,
                    cmd,
                    BarrierSync::ALL.0,
                    BarrierAccess::COMMON.0,
                    BarrierSync::COMPUTE_SHADING.0,
                    BarrierAccess::SHADER_RESOURCE.0 | BarrierAccess::UNORDERED_ACCESS.0,
                );
            }
        };
        // lobomfz/PengVIn #1322 (dawgs0n): one pooled readback buffer, one slot per compaction-posting build.
        let post_slots = raw_blas.iter().chain(raw_tlas.iter()).filter(|(_, h, _, posts)| !posts.is_empty() && (h.flags & ALLOW_COMPACTION) != 0).count() as u64;
        let shared_post = if post_slots > 0 { PostBuild::zeroed(backend, post_slots) } else { None };
        let mut next_slot = 0u32;
        for (dest, mut h, source, posts) in raw_blas.into_iter().chain(raw_tlas.into_iter()) {
            let wants_post = !posts.is_empty() && (h.flags & ALLOW_COMPACTION) != 0;
            let mut geometries = Vec::new();
            let mut instance_va = 0u64;
            let mut tlas_range: Option<Arc<Range>> = None;
            let mut tlas_holds: Vec<Arc<Structure>> = Vec::new();
            if h.top {
                if h.count > 0 {
                    let Some(src_va) = crate::memory::host_address(l, h.descs, u64::from(h.count) * 64, Ask::sized(Who::RtRange, u64::from(h.count) * 64)) else {
                        continue;
                    };
                    let Some(range) = allocate_range(u64::from(h.count) * 4) else {
                        if let Some(old_s) = MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&dest) {
                            removed_titles.push(dest);
                            displaced_early.push(old_s);
                        }
                        continue;
                    };
                    let Some((entries, table_va, copies_va, tbl_buf, cpy_buf, blas_holds)) = blas_table(backend) else {
                        if let Some(old_s) = MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&dest) {
                            removed_titles.push(dest);
                            displaced_early.push(old_s);
                        }
                        continue;
                    };
                    let Some((out_va, _)) = card_arena.alloc(backend, u64::from(h.count) * 64, 256) else {
                        continue;
                    };
                    let array_va = ready.pool_gpu + range.at;
                    l.hold(Box::new(range.clone()));
                    tlas_range = Some(range);
                    let bias = (src_va & 3) as u32;
                    ensure_prep_barrier(l.list);
                    let params = RtInstancesPassDesc {
                        count: h.count,
                        entries,
                        bias,
                        src_va: src_va - u64::from(bias),
                        table_va,
                        copies_va,
                        out_va,
                        misses_va: ready.counts_gpu + u64::from(larp_shader::emit::sites::RT_COUNTS) * 4,
                        array_va,
                    };
                    if crate::host::breadcrumbs_on() {
                        backend.cmd_set_marker(l.list, &format!("rt:instances count={}", h.count));
                    }
                    backend.cmd_rt_build_instances(l.list, &params);
                    ran_compute = true;
                    tlas_holds = blas_holds;
                    l.hold(Box::new((tbl_buf, cpy_buf)));
                    instance_va = out_va;
                }
            } else {
                let mut ok = true;
                let mut transforms: Vec<(usize, [u32; 12])> = Vec::new();
                for gi in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
                    let g = h.descs + gi * 56;
                    let Some(mut geo) = describe_geometry(g, ready.empty_gpu) else {
                        ok = false;
                        break;
                    };
                    let ib_title: u64 = read(g + 32).unwrap_or(0);
                    let vb_title: u64 = read(g + 40).unwrap_or(0);
                    let tf_title: u64 = read(g + 8).unwrap_or(0);
                    let index_format: u32 = read(g + 16).unwrap_or(0);
                    let vertex_format: u32 = read(g + 20).unwrap_or(0);
                    let stride_word: u64 = read(g + 48).unwrap_or(0);
                    let stride = stride_word & 0x7FFF;
                    let swap = (stride_word & 0x8000) != 0;
                    if geo.vertex_count > 0 && vb_title != 0 {
                        let vlen = u64::from(geo.vertex_count - 1) * stride + vertex_bytes(vertex_format);
                        if vertex_format == 16 {
                            if let (Some(hdr_va), Some(src_va)) = (
                                crate::memory::host_address(l, vb_title.saturating_sub(32), 32, Ask::sized(Who::RtRange, 32)),
                                crate::memory::host_address(l, vb_title, vlen, Ask::sized(Who::RtRange, vlen)),
                            ) && let Some((dst_va, _)) = card_arena.alloc(backend, u64::from(geo.vertex_count) * 12, 256)
                            {
                                ensure_prep_barrier(l.list);
                                backend.cmd_rt_decode_positions(l.list, geo.vertex_count, stride as u32, hdr_va, src_va, dst_va);
                                ran_compute = true;
                                geo.vertex_buffer_va = dst_va;
                            } else {
                                ok = false;
                                break;
                            }
                        } else if let Some(va) = crate::memory::host_address(l, vb_title, vlen, Ask::sized(Who::RtRange, vlen)) {
                            geo.vertex_buffer_va = va;
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        geo.vertex_buffer_va = 0;
                    }
                    if ib_title != 0 && geo.index_count > 0 {
                        if index_format == 53 {
                            let tris = geo.index_count / 3;
                            let packed_len = crate::bvh::packed_indices(ib_title).max(16);
                            if let Some(src_va) = crate::memory::host_address(l, ib_title, packed_len, Ask::sized(Who::RtRange, packed_len))
                                && let Some((dst_va, _)) = card_arena.alloc(backend, u64::from(tris).next_multiple_of(2) * 6, 256)
                            {
                                let bias = (src_va & 3) as u32;
                                ensure_prep_barrier(l.list);
                                backend.cmd_rt_decode_indices(l.list, tris, swap, bias, src_va - u64::from(bias), dst_va);
                                ran_compute = true;
                                geo.index_buffer_va = dst_va;
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            let ilen = u64::from(geo.index_count) * if index_format == 42 { 4 } else { 2 };
                            if let Some(va) = crate::memory::host_address(l, ib_title, ilen, Ask::sized(Who::RtRange, ilen)) {
                                geo.index_buffer_va = va;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                    } else {
                        geo.index_buffer_va = 0;
                    }
                    geo.transform_va = 0;
                    if tf_title != 0 {
                        let Some(tf_bytes) = read::<[u32; 12]>(tf_title) else {
                            ok = false;
                            break;
                        };
                        transforms.push((geometries.len(), tf_bytes));
                    }
                    geometries.push(geo);
                }
                if ok && !transforms.is_empty() {
                    let tf_size = (transforms.len() as u64) * 48;
                    if let Some((aligned_va, ptr)) = upload_arena.alloc(backend, tf_size, 16) {
                        for (idx, (gi, bytes)) in transforms.into_iter().enumerate() {
                            let off = idx * 48;
                            unsafe {
                                std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<u8>(), ptr.add(off), 48);
                            }
                            geometries[gi].transform_va = aligned_va + off as u64;
                        }
                    } else {
                        ok = false;
                    }
                }
                if !ok {
                    continue;
                }
            }

            let accel_inputs = if h.top {
                AccelStructInputs::TopLevel { num_instances: h.count, instance_descs_va: instance_va }
            } else {
                AccelStructInputs::BottomLevel { geometries }
            };
            let src_key = if source != 0 { source } else { dest };
            let mut updating = (h.flags & PERFORM_UPDATE) != 0;
            if updating {
                let can_update = {
                    let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
                    m.get(&src_key).is_some_and(|s| s.top == h.top && (s.flags & ALLOW_UPDATE) != 0)
                };
                if can_update {
                    h.flags |= ALLOW_UPDATE;
                } else {
                    h.flags &= !PERFORM_UPDATE;
                    updating = false;
                }
            }
            let Ok(info) = backend.rt_prebuild_info(&accel_inputs, h.flags) else { continue };
            let result_size = info.result_data_max_size.max(256).next_multiple_of(256);

            let in_place = if updating && src_key == dest {
                let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
                m.get(&dest).filter(|s| s.top == h.top && (s.flags & ALLOW_UPDATE) != 0 && s.size >= result_size).cloned()
            } else {
                None
            };
            if updating && src_key == dest && in_place.is_none() {
                h.flags &= !PERFORM_UPDATE;
                updating = false;
            }
            let src_struct = if let Some(ref existing) = in_place {
                Some(existing.clone())
            } else if updating {
                let found = MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&src_key).filter(|s| s.top == h.top && (s.flags & ALLOW_UPDATE) != 0).cloned();
                if found.is_none() {
                    h.flags &= !PERFORM_UPDATE;
                    updating = false;
                }
                found
            } else {
                None
            };
            let src_handle = src_struct.as_ref().map(|s| s.owned.handle);
            if let Some(ref src_s) = src_struct {
                l.hold(Box::new(src_s.clone()));
            }

            let (owned, gpu, size, created_new) = if let Some(ref existing) = in_place {
                (existing.owned.clone(), existing.gpu, existing.size, false)
            } else {
                let (backing, offset) = match find_block_offset(dest) {
                    Some((b, off, avail)) if avail >= result_size && off.is_multiple_of(256) => (b, off),
                    _ => {
                        let fallbacks = note_as_fallback(h.top);
                        if fallbacks.is_power_of_two() {
                            tracing::warn!(dest, size = result_size, top = h.top, fallbacks, "host ray tracing: no arena block at dest, using a private acceleration structure buffer");
                        }
                        match backend.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, result_size, true, true) {
                            Ok(b) => (OwnedBuffer::new(b), 0),
                            Err(e) => {
                                let skips = note_as_build_skip();
                                if skips.is_power_of_two() {
                                    tracing::warn!(dest, size = result_size, top = h.top, skips, error = ?e, "host ray tracing: acceleration structure buffer allocation failed, build skipped");
                                }
                                continue;
                            }
                        }
                    }
                };
                let level = if h.top { AccelStructLevel::TopLevel } else { AccelStructLevel::BottomLevel };
                let handle = match backend.create_accel_struct(level, backing.id(), offset, result_size) {
                    Ok(handle) => handle,
                    Err(e) => {
                        let skips = note_as_build_skip();
                        if skips.is_power_of_two() {
                            tracing::warn!(dest, size = result_size, top = h.top, skips, error = ?e, "host ray tracing: create_accel_struct failed, build skipped");
                        }
                        continue;
                    }
                };
                let gpu = backend.accel_struct_gpu_address(handle);
                (Arc::new(AccelOwned { handle, backing }), gpu, result_size, true)
            };
            let handle = owned.handle;

            let raw_scratch = if updating {
                info.scratch_data_size.max(info.update_scratch_data_size)
            } else {
                info.scratch_data_size
            };
            let need = raw_scratch.max(256).next_multiple_of(256);
            let scratch_offset = scratch_len;
            scratch_len += need;

            let post = match &shared_post {
                Some(shared) if wants_post => {
                    next_slot += 1;
                    Some((shared.clone(), next_slot - 1))
                }
                _ => None,
            };

            let mut tri_range = None;
            let mut blas_changed = created_new && !h.top;
            if let AccelStructInputs::BottomLevel { geometries } = &accel_inputs {
                let tris: u64 = geometries
                    .iter()
                    .map(|g| u64::from(if g.index_format == DxgiFormat::UNKNOWN { g.vertex_count / 3 } else { g.index_count / 3 }))
                    .sum();
                if tris > 0 {
                    let need_tri = 4 * (geometries.len() as u64 + 2) + 36 * tris;
                    let reused = in_place
                        .as_ref()
                        .and_then(|s| s.range.clone())
                        .filter(|r| r.len >= need_tri);
                    tri_range = reused.or_else(|| {
                        blas_changed = true;
                        allocate_range(need_tri)
                    });
                }
            }

            let new_s = Arc::new(Structure {
                owned,
                gpu,
                top: h.top,
                flags: h.flags,
                size,
                range: if h.top { tlas_range } else { tri_range.clone() },
                post: post.clone(),
                holds: tlas_holds,
            });
            if let Some(old_s) = MAP.lock().unwrap_or_else(|e| e.into_inner()).insert(dest, new_s.clone()) {
                replaced.push((dest, old_s, new_s.clone()));
            }
            l.hold(Box::new(new_s.clone()));
            if blas_changed {
                bump_blas_gen();
            }
            if h.top {
                remake_titles.push(dest);
            }

            pending.push(PendingBuild {
                dest,
                source: if updating { src_key } else { 0 },
                top: h.top,
                count: h.count,
                flags: h.flags,
                handle,
                src_handle,
                inputs: accel_inputs,
                scratch_offset,
                post,
                posts,
                tri_range,
                structure: new_s,
                created_new,
            });
        }

        if !pending.is_empty() {
            match card_arena.alloc(backend, scratch_len.max(256), 256) {
                Some((scratch_base, _)) => {
                    emit_barrier(
                        backend,
                        l.list,
                        BarrierSync::ALL.0,
                        BarrierAccess::COMMON.0,
                        BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
                        BarrierAccess::RTAS_READ.0
                            | BarrierAccess::RTAS_WRITE.0
                            | BarrierAccess::SHADER_RESOURCE.0
                            | BarrierAccess::UNORDERED_ACCESS.0,
                    );
                    for job in &pending {
                        if let (AccelStructInputs::BottomLevel { geometries }, Some(range)) = (&job.inputs, &job.tri_range) {
                            let mut first = 0u32;
                            for (gi, g) in geometries.iter().enumerate() {
                                let gt = if g.index_format == DxgiFormat::UNKNOWN { g.vertex_count / 3 } else { g.index_count / 3 };
                                if gt > 0 && g.vertex_buffer_va != 0 {
                                    let params = RtTrianglesPassDesc {
                                        triangles: gt,
                                        first,
                                        geometry: gi as u32,
                                        geometries: geometries.len() as u32,
                                        format: g.vertex_format.0,
                                        stride: g.vertex_stride as u32,
                                        vertices: g.vertex_count,
                                        vbias: 0,
                                        index_size: if g.index_format == DxgiFormat::R32_UINT { 4 } else if g.index_format == DxgiFormat::R16_UINT { 2 } else { 0 },
                                        ibias: 0,
                                        transform: u32::from(g.transform_va != 0),
                                        tbias: 0,
                                        threads: gt,
                                        vb_va: g.vertex_buffer_va,
                                        ib_va: g.index_buffer_va,
                                        tf_va: g.transform_va,
                                        out_va: ready.pool_gpu + range.at,
                                    };
                                    backend.cmd_rt_copy_triangles(l.list, &params);
                                    ran_compute = true;
                                    first += gt;
                                }
                            }
                        }
                    }
                    let keys: Vec<(u64, u64, bool)> = pending.iter().map(|j| (j.dest, j.source, j.top)).collect();
                    for (run, barrier) in plan_build_runs(&keys) {
                        match barrier {
                            RunBarrier::None => {}
                            RunBarrier::BlasToTlas => emit_barrier(
                                backend,
                                l.list,
                                BarrierSync::BUILD_RTAS.0,
                                BarrierAccess::RTAS_WRITE.0,
                                BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
                                BarrierAccess::RTAS_READ.0
                                    | BarrierAccess::RTAS_WRITE.0
                                    | BarrierAccess::SHADER_RESOURCE.0,
                            ),
                            RunBarrier::Conflict => emit_barrier(
                                backend,
                                l.list,
                                BarrierSync::BUILD_RTAS.0,
                                BarrierAccess::RTAS_WRITE.0,
                                BarrierSync::BUILD_RTAS.0,
                                BarrierAccess::RTAS_READ.0 | BarrierAccess::RTAS_WRITE.0,
                            ),
                        }
                        let jobs = &pending[run];
                        if trace_ops() {
                            for job in jobs {
                                l.note_pipeline(&format!(
                                    "[bvh build top={} count={} flags={:#x} scratch_va={:#x} posts={}]",
                                    job.top, job.count, job.flags, scratch_base + job.scratch_offset, job.posts.len()
                                ));
                            }
                        }
                        if crate::host::breadcrumbs_on() {
                            let kind = if jobs[0].top { "tlas" } else { "blas" };
                            backend.cmd_set_marker(l.list, &format!("rt:build:{kind} batch={} flags={:#x}", jobs.len(), jobs[0].flags));
                        }
                        let builds: Vec<AccelStructBuild> = jobs
                            .iter()
                            .map(|job| AccelStructBuild {
                                dst: job.handle,
                                src: job.src_handle,
                                inputs: &job.inputs,
                                flags: job.flags,
                                scratch_va: scratch_base + job.scratch_offset,
                            })
                            .collect();
                        backend.cmd_build_accel_structs(l.list, &builds);
                        // The size query runs per run so a dest rebuilt by a later run still reports this build's size.
                        let posted: Vec<(AccelStructHandle, BufferId, u32)> =
                            jobs.iter().filter_map(|j| j.post.as_ref().map(|(pb, slot)| (j.handle, pb.buf, *slot))).collect();
                        let slots: Vec<u32> = posted.iter().map(|p| p.2).collect();
                        for seg in slot_segments(&slots) {
                            let handles: Vec<AccelStructHandle> = posted[seg.clone()].iter().map(|p| p.0).collect();
                            let (_, buf, first_slot) = posted[seg.start];
                            backend.cmd_write_accel_struct_compacted_sizes(l.list, &handles, buf, 8 * u64::from(first_slot));
                        }
                        for job in jobs {
                            if let Some((pb, slot)) = &job.post {
                                let mut pm = POST_MAP.lock().unwrap_or_else(|e| e.into_inner());
                                for &post_addr in &job.posts {
                                    pm.insert(post_addr as usize, (pb.clone(), *slot));
                                }
                            }
                            if job.top {
                                TLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
                            } else {
                                BLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
                            }
                            BUILDS.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    emit_barrier(
                        backend,
                        l.list,
                        BarrierSync::BUILD_RTAS.0 | BarrierSync::COPY_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
                        BarrierAccess::RTAS_WRITE.0 | BarrierAccess::UNORDERED_ACCESS.0,
                        BarrierSync::BUILD_RTAS.0 | BarrierSync::COPY_RTAS.0 | BarrierSync::ALL_SHADING.0,
                        BarrierAccess::RTAS_READ.0
                            | BarrierAccess::RTAS_WRITE.0
                            | BarrierAccess::SHADER_RESOURCE.0
                            | BarrierAccess::UNORDERED_ACCESS.0,
                    );
                }
                None => {
                    let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
                    let restored = restore_replaced_entries(&mut m, std::mem::take(&mut replaced));
                    let removed_blas = rollback_created_entries(
                        &mut m,
                        pending
                            .iter()
                            .filter(|job| job.created_new)
                            .map(|job| (job.dest, job.structure.clone(), job.top)),
                    );
                    drop(m);
                    if removed_blas || restored > 0 {
                        bump_blas_gen();
                    }
                    remake_titles.clear();
                }
            }
        }
        for title in removed_titles.into_iter().chain(remake_titles) {
            remake_shown(title);
        }
        let mut displaced = displaced_early;
        displaced.extend(replaced.into_iter().map(|(_, old_s, _)| old_s));
        if !displaced.is_empty() {
            l.hold(Box::new(displaced));
        }
        if ran_compute {
            state.host_compute_lost();
        }
        let mut held_bufs = Vec::new();
        card_arena.drain_into(&mut held_bufs);
        upload_arena.drain_into(&mut held_bufs);
        if !held_bufs.is_empty() {
            l.hold(Box::new(PooledTempBufs(held_bufs)));
        }
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum RunBarrier {
    None,
    BlasToTlas,
    Conflict,
}

// keys are (dest, source with 0 = none, top) in build order; returns each independent run and the barrier emitted before it.
pub(super) fn plan_build_runs(keys: &[(u64, u64, bool)]) -> Vec<(std::ops::Range<usize>, RunBarrier)> {
    let mut runs = Vec::new();
    let mut start = 0usize;
    let mut barrier = RunBarrier::None;
    let mut seen_blas = false;
    let mut tlas_barrier_done = false;
    let mut written = BTreeSet::new();
    let mut read = BTreeSet::new();
    for (j, &(dest, source, top)) in keys.iter().enumerate() {
        let cut = if top && seen_blas && !tlas_barrier_done {
            // The first TLAS reads every BLAS recorded so far.
            tlas_barrier_done = true;
            Some(RunBarrier::BlasToTlas)
        } else if written.contains(&dest) || (source != 0 && written.contains(&source)) || read.contains(&dest) {
            // WAW on dest, RAW on source, or WAR when dest is a source an earlier build of this run still reads.
            Some(RunBarrier::Conflict)
        } else {
            None
        };
        if let Some(next) = cut {
            runs.push((start..j, barrier));
            start = j;
            barrier = next;
            written.clear();
            read.clear();
        }
        written.insert(dest);
        // An in-place update (source == dest) reads and writes one structure inside a single build.
        if source != 0 && source != dest {
            read.insert(source);
        }
        seen_blas |= !top;
    }
    if start < keys.len() {
        runs.push((start..keys.len(), barrier));
    }
    runs
}

// Splits ascending readback slots into maximal consecutive segments, as index ranges into `slots`.
pub(super) fn slot_segments(slots: &[u32]) -> Vec<std::ops::Range<usize>> {
    let mut segments = Vec::new();
    let mut start = 0usize;
    for i in 1..=slots.len() {
        if i == slots.len() || slots[i] != slots[i - 1] + 1 {
            if start < i {
                segments.push(start..i);
            }
            start = i;
        }
    }
    segments
}

#[cfg(test)]
mod plan_tests {
    use super::{plan_build_runs, slot_segments, RunBarrier};

    #[test]
    fn independent_blases_form_one_run() {
        let keys = [(1, 0, false), (2, 0, false), (3, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..3, RunBarrier::None)]);
    }

    #[test]
    fn blas_then_tlas_splits_with_blas_to_tlas_barrier() {
        let keys = [(1, 0, false), (2, 0, false), (10, 0, true), (11, 0, true)];
        assert_eq!(plan_build_runs(&keys), vec![(0..2, RunBarrier::None), (2..4, RunBarrier::BlasToTlas)]);
    }

    #[test]
    fn tlas_only_batch_is_one_run() {
        let keys = [(10, 0, true), (11, 0, true)];
        assert_eq!(plan_build_runs(&keys), vec![(0..2, RunBarrier::None)]);
    }

    #[test]
    fn duplicate_dest_splits() {
        let keys = [(1, 0, false), (2, 0, false), (1, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..2, RunBarrier::None), (2..3, RunBarrier::Conflict)]);
    }

    #[test]
    fn source_written_earlier_splits() {
        let keys = [(1, 0, false), (2, 1, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..2, RunBarrier::Conflict)]);
    }

    #[test]
    fn dest_equal_to_earlier_source_splits() {
        let keys = [(2, 1, false), (1, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..2, RunBarrier::Conflict)]);
    }

    #[test]
    fn in_place_update_stays_in_one_run() {
        let keys = [(1, 1, false), (2, 2, false), (3, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..3, RunBarrier::None)]);
    }

    #[test]
    fn conflict_barrier_resets_hazard_tracking() {
        let keys = [(1, 0, false), (1, 0, false), (2, 0, false)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..3, RunBarrier::Conflict)]);
    }

    #[test]
    fn tlas_barrier_is_emitted_once() {
        let keys = [(1, 0, false), (10, 0, true), (11, 0, true)];
        assert_eq!(plan_build_runs(&keys), vec![(0..1, RunBarrier::None), (1..3, RunBarrier::BlasToTlas)]);
    }

    #[test]
    fn empty_plan() {
        assert!(plan_build_runs(&[]).is_empty());
    }

    #[test]
    fn slot_segments_split_on_gaps() {
        assert_eq!(slot_segments(&[3, 4, 5]), vec![0..3]);
        assert_eq!(slot_segments(&[0, 1, 3, 4, 7]), vec![0..2, 2..4, 4..5]);
        assert_eq!(slot_segments(&[2]), vec![0..1]);
        assert!(slot_segments(&[]).is_empty());
    }
}
