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
        created_new: bool,
    }
    crate::list::with_recording(list as crate::object::This, |l, state| {
        let mut card_arena = BatchArena::new(false);
        let mut upload_arena = BatchArena::new(true);
        let mut remake_titles: Vec<u64> = Vec::new();
        let mut pending: Vec<PendingBuild> = Vec::new();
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
        for (dest, mut h, source, posts) in raw_blas.into_iter().chain(raw_tlas.into_iter()) {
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
                        if MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&dest).is_some() {
                            remake_titles.push(dest);
                        }
                        continue;
                    };
                    let Some((entries, table_va, copies_va, tbl_buf, cpy_buf, blas_holds)) = blas_table(backend) else {
                        if MAP.lock().unwrap_or_else(|e| e.into_inner()).remove(&dest).is_some() {
                            remake_titles.push(dest);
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
                    _ => match backend.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, result_size, true, true) {
                        Ok(b) => (OwnedBuffer::new(b), 0),
                        Err(_) => continue,
                    },
                };
                let level = if h.top { AccelStructLevel::TopLevel } else { AccelStructLevel::BottomLevel };
                let Ok(handle) = backend.create_accel_struct(level, backing.id(), offset, result_size) else {
                    continue;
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

            let post = if !posts.is_empty() && (h.flags & ALLOW_COMPACTION) != 0 {
                backend
                    .create_buffer(MemoryKind::ReadBack, MemoryPool::RayTracing, 8, false, false)
                    .ok()
                    .and_then(|pb| {
                        let ptr = backend.buffer_mapped_ptr(pb)?;
                        unsafe { std::ptr::write_bytes(ptr, 0, 8) };
                        Some((Arc::new(PostBuild { buf: pb, data: ptr.cast() }), 0u32))
                    })
            } else {
                None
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
            MAP.lock().unwrap_or_else(|e| e.into_inner()).insert(dest, new_s.clone());
            l.hold(Box::new(new_s));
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
                    let mut has_blas = false;
                    let mut emitted_tlas_barrier = false;
                    let mut written_dests = BTreeSet::new();
                    for job in &pending {
                        if job.top && has_blas && !emitted_tlas_barrier {
                            emitted_tlas_barrier = true;
                            emit_barrier(
                                backend,
                                l.list,
                                BarrierSync::BUILD_RTAS.0,
                                BarrierAccess::RTAS_WRITE.0,
                                BarrierSync::BUILD_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
                                BarrierAccess::RTAS_READ.0
                                    | BarrierAccess::RTAS_WRITE.0
                                    | BarrierAccess::SHADER_RESOURCE.0,
                            );
                            written_dests.clear();
                        } else if written_dests.contains(&job.dest)
                            || (job.source != 0 && written_dests.contains(&job.source))
                        {
                            emit_barrier(
                                backend,
                                l.list,
                                BarrierSync::BUILD_RTAS.0,
                                BarrierAccess::RTAS_WRITE.0,
                                BarrierSync::BUILD_RTAS.0,
                                BarrierAccess::RTAS_READ.0 | BarrierAccess::RTAS_WRITE.0,
                            );
                            written_dests.clear();
                        }
                        let scratch_va = scratch_base + job.scratch_offset;
                        let post_arg = job.post.as_ref().map(|(pb, slot)| (pb.buf, u64::from(*slot) * 8));
                        if trace_ops() {
                            l.note_pipeline(&format!(
                                "[bvh build top={} count={} flags={:#x} scratch_va={:#x} posts={}]",
                                job.top, job.count, job.flags, scratch_va, job.posts.len()
                            ));
                        }
                        if crate::host::breadcrumbs_on() {
                            let kind = if job.top { "tlas" } else { "blas" };
                            backend.cmd_set_marker(l.list, &format!("rt:build:{kind} count={} flags={:#x}", job.count, job.flags));
                        }
                        backend.cmd_build_accel_struct(
                            l.list,
                            job.handle,
                            job.src_handle,
                            &job.inputs,
                            job.flags,
                            scratch_va,
                            post_arg,
                        );
                        if let Some((pb, slot)) = &job.post {
                            let mut pm = POST_MAP.lock().unwrap_or_else(|e| e.into_inner());
                            for &post_addr in &job.posts {
                                pm.insert(post_addr as usize, (pb.clone(), *slot));
                            }
                        }
                        written_dests.insert(job.dest);
                        if !job.top {
                            has_blas = true;
                            BLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
                        } else {
                            TLAS_BUILDS.fetch_add(1, Ordering::Relaxed);
                        }
                        BUILDS.fetch_add(1, Ordering::Relaxed);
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
                    let mut removed_blas = false;
                    for job in &pending {
                        if job.created_new && m.remove(&job.dest).is_some_and(|s| !s.top) {
                            removed_blas = true;
                        }
                    }
                    drop(m);
                    if removed_blas {
                        bump_blas_gen();
                    }
                    remake_titles.clear();
                }
            }
        }
        for title in remake_titles {
            remake_shown(title);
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
