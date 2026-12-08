#[allow(unused_imports)]
use super::*;

pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    let Some(ready) = ready() else { return };
    let Some(backend) = crate::backend::backend() else { return };
    let Some(src) = MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&source).cloned() else { return };
    let compact = if mode == 1 && (src.flags & ALLOW_COMPACTION) != 0 {
        src.compacted_size()
    } else {
        None
    };
    let copy_mode = if compact.is_some() { AccelStructCopyMode::Compact } else { AccelStructCopyMode::Clone };
    let size = compact.unwrap_or(src.size);
    let (backing, offset) = match find_block_offset(dest) {
        Some((b, off, avail)) if avail >= size && off.is_multiple_of(256) => (b, off),
        _ => {
            let fallbacks = note_as_fallback(src.top);
            if fallbacks.is_power_of_two() {
                tracing::warn!(dest, size, top = src.top, fallbacks, "host ray tracing: no arena block at copy dest, using a private acceleration structure buffer");
            }
            match backend.create_buffer(MemoryKind::Card, MemoryPool::RayTracing, size, true, true) {
                Ok(b) => (OwnedBuffer::new(b), 0),
                Err(e) => {
                    let skips = note_as_build_skip();
                    if skips.is_power_of_two() {
                        tracing::warn!(dest, size, top = src.top, skips, error = ?e, "host ray tracing: copy buffer allocation failed, copy skipped");
                    }
                    return;
                }
            }
        }
    };
    let level = if src.top { AccelStructLevel::TopLevel } else { AccelStructLevel::BottomLevel };
    let dst_handle = match backend.create_accel_struct(level, backing.id(), offset, size) {
        Ok(h) => h,
        Err(e) => {
            let skips = note_as_build_skip();
            if skips.is_power_of_two() {
                tracing::warn!(dest, size, top = src.top, skips, error = ?e, "host ray tracing: create_accel_struct failed on copy, copy skipped");
            }
            return;
        }
    };
    let gpu = backend.accel_struct_gpu_address(dst_handle);
    let dst_range = src.range.as_ref().and_then(|r| {
        let new_r = allocate_range(r.len)?;
        Some((r.at, new_r))
    });
    let dst = Arc::new(Structure {
        owned: Arc::new(AccelOwned { handle: dst_handle, backing }),
        gpu,
        top: src.top,
        flags: if compact.is_some() { src.flags & !ALLOW_COMPACTION } else { src.flags },
        size,
        range: dst_range.as_ref().map(|(_, r)| r.clone()),
        post: if compact.is_some() { None } else { src.post.clone() },
        holds: src.holds.clone(),
    });
    let recorded = crate::list::with_recording(list as crate::object::This, |l, state| {
        l.hold(Box::new(src.clone()));
        l.hold(Box::new(dst.clone()));
        if trace_ops() {
            l.note_pipeline(&format!("[bvh copy top={} mode={}]", src.top, mode));
        }
        emit_barrier(
            backend,
            l.list,
            BarrierSync::ALL.0,
            BarrierAccess::COMMON.0,
            BarrierSync::COPY_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
            BarrierAccess::RTAS_READ.0
                | BarrierAccess::RTAS_WRITE.0
                | BarrierAccess::SHADER_RESOURCE.0
                | BarrierAccess::UNORDERED_ACCESS.0,
        );
        if crate::host::breadcrumbs_on() {
            let kind = if src.top { "tlas" } else { "blas" };
            backend.cmd_set_marker(l.list, &format!("rt:copy:{kind} mode={mode}"));
        }
        backend.cmd_copy_accel_struct(l.list, dst_handle, src.owned.handle, copy_mode);
        if let Some((src_at, ref new_r)) = dst_range {
            backend.cmd_rt_copy_pool(l.list, new_r.at as u32, src_at as u32, (new_r.len / 4) as u32, ready.pool_gpu);
            state.host_compute_lost();
        }
        emit_barrier(
            backend,
            l.list,
            BarrierSync::COPY_RTAS.0 | BarrierSync::COMPUTE_SHADING.0,
            BarrierAccess::RTAS_WRITE.0 | BarrierAccess::UNORDERED_ACCESS.0,
            BarrierSync::BUILD_RTAS.0 | BarrierSync::COPY_RTAS.0 | BarrierSync::ALL_SHADING.0,
            BarrierAccess::RTAS_READ.0
                | BarrierAccess::RTAS_WRITE.0
                | BarrierAccess::SHADER_RESOURCE.0
                | BarrierAccess::UNORDERED_ACCESS.0,
        );
        let top = dst.top;
        let displaced = MAP.lock().unwrap_or_else(|e| e.into_inner()).insert(dest, dst);
        if top {
            remake_shown(dest);
        } else {
            bump_blas_gen();
        }
        if let Some(old_s) = displaced {
            l.hold(Box::new(old_s));
        }
    });
    if recorded.is_none() {
        return;
    }
    COPIES.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn size_copied(l: &HostList, to: usize, from: usize, len: u64) -> bool {
    if len != 8 {
        return false;
    }
    let found = POST_MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&from).cloned();
    let Some((pb, slot)) = found else {
        return false;
    };
    let ptr = unsafe { pb.data.add(slot as usize) } as usize;
    l.defer_write(to as *mut u8, crate::queue::Written::Mapped(ptr), 8);
    l.hold(Box::new(pb));
    true
}

pub(crate) fn released(at: usize, len: usize) {
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let mut m = MAP.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<u64> = m.range(start..end).map(|(&k, _)| k).collect();
    let mut removed_blas = false;
    for k in keys {
        if m.remove(&k).is_some_and(|s| !s.top) {
            removed_blas = true;
        }
    }
    drop(m);
    if removed_blas {
        bump_blas_gen();
    }
    let mut pm = POST_MAP.lock().unwrap_or_else(|e| e.into_inner());
    let pkeys: Vec<usize> = pm.range(at..at.saturating_add(len)).map(|(&k, _)| k).collect();
    for k in pkeys {
        pm.remove(&k);
    }
}

pub(crate) fn window_opened(_base: u64, _len: u64) {}

pub(crate) fn structure(list: &HostList, title: Option<u64>, _hash: &str, _view: u32) -> Option<(u64, u64)> {
    let ready = made()?;
    let pool = ready.pool_gpu;
    if let Some(title) = title {
        let found = MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&title).filter(|s| s.top).cloned();
        if let Some(s) = found {
            let array = match &s.range {
                Some(r) => pool + r.at,
                None => pool,
            };
            let gpu = s.gpu;
            list.hold(Box::new(s));
            note_live_tlas_bind();
            return Some((gpu, array));
        }
    }
    Some((ready.empty_gpu, pool))
}

pub(crate) fn structure_bda(
    list: &HostList,
    title: Option<u64>,
    _hash: &str,
    _view: u32,
) -> Option<(u64, u64, u32)> {
    let ready = made()?;
    let pool = ready.pool_gpu;
    let full = ready.pool_size.min(u64::from(u32::MAX)) as u32;
    if let Some(title) = title {
        let found = MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&title).filter(|s| s.top).cloned();
        if let Some(s) = found {
            let (array, size) = match &s.range {
                Some(r) => (pool + r.at, r.len.min(u64::from(u32::MAX)) as u32),
                None => (pool, full),
            };
            let gpu = s.gpu;
            list.hold(Box::new(s));
            note_live_tlas_bind();
            return Some((gpu, array, size));
        }
    }
    Some((ready.empty_gpu, pool, full))
}

pub(super) fn note_live_tlas_bind() {
    if LIVE_TLAS_BINDS.fetch_add(1, Ordering::Relaxed) == 0 {
        log_stats("first_live_tlas");
    }
}

pub(crate) fn log_stats(reason: &str) {
    let shown_slots = SHOWN.lock().unwrap_or_else(|e| e.into_inner()).len();
    tracing::info!(
        reason,
        blas_builds = BLAS_BUILDS.load(Ordering::Relaxed),
        tlas_builds = TLAS_BUILDS.load(Ordering::Relaxed),
        shown_slots,
        live_tlas_binds = LIVE_TLAS_BINDS.load(Ordering::Relaxed),
        as_fallback_buffers = AS_FALLBACK_BUFFERS.load(Ordering::Relaxed),
        tlas_fallback_buffers = TLAS_FALLBACK_BUFFERS.load(Ordering::Relaxed),
        as_build_skips = AS_BUILD_SKIPS.load(Ordering::Relaxed),
        drawn = crate::draw::drawn(),
        dispatched = crate::draw::dispatched(),
        dropped = crate::draw::dropped_now(),
        "host ray tracing: live status"
    );
}

pub(crate) fn show(handle: u64, title: u64, heap: DescHeapHandle, slot: u32) -> Option<BufferId> {
    let Some(ready) = made() else {
        if handle != 0 {
            SHOWN.lock().unwrap_or_else(|e| e.into_inner()).insert(handle, (title, None));
        }
        return None;
    };
    let backend = crate::backend::backend()?;
    let (accel, gpu, buf, is_live) = {
        let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        m.get(&title)
            .filter(|s| s.top)
            .map_or((ready.empty, ready.empty_gpu, ready.empty_buf, false), |s| (s.owned.handle, s.gpu, s.owned.backing.id(), true))
    };
    if handle != 0 {
        SHOWN.lock().unwrap_or_else(|e| e.into_inner()).insert(handle, (title, Some(accel)));
    }
    if is_live {
        note_live_tlas_bind();
    }
    backend.write_srv_accel_struct(heap, slot, gpu);
    Some(buf)
}

pub(crate) fn show_on(list: &HostList, title: u64, heap: DescHeapHandle, slot: u32) -> Option<BufferId> {
    let ready = made()?;
    let backend = crate::backend::backend()?;
    let found = MAP.lock().unwrap_or_else(|e| e.into_inner()).get(&title).filter(|s| s.top).cloned();
    let (gpu, buf) = if let Some(s) = found {
        let gpu = s.gpu;
        let buf = s.owned.backing.id();
        list.hold(Box::new(s));
        note_live_tlas_bind();
        (gpu, buf)
    } else {
        (ready.empty_gpu, ready.empty_buf)
    };
    backend.write_srv_accel_struct(heap, slot, gpu);
    Some(buf)
}

pub(crate) fn heap_structures(list: &HostList, _hash: &str) -> bool {
    let Some(ready) = made() else {
        return false;
    };
    let entries: Vec<(u64, u64, Option<AccelStructHandle>)> = {
        let shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        shown.iter().map(|(&h, &(t, a))| (h, t, a)).collect()
    };
    let mut stale = Vec::new();
    let mut unmade = Vec::new();
    let mut titles = Vec::new();
    {
        let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        for &(h, title, last_handle) in &entries {
            if crate::descriptor::structure_view_at(h) != Some(title) {
                stale.push(h);
                continue;
            }
            let live_handle = m.get(&title).filter(|s| s.top).map(|s| s.owned.handle).or(Some(ready.empty));
            if last_handle.is_none() || last_handle != live_handle {
                unmade.push(h);
            }
            if !titles.contains(&title) {
                titles.push(title);
            }
        }
    }
    if !stale.is_empty() {
        let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        for h in stale {
            shown.remove(&h);
        }
    }
    for handle in unmade {
        crate::descriptor::remake(handle, crate::descriptor::host::By::Write);
    }
    if !titles.is_empty() {
        let m = MAP.lock().unwrap_or_else(|e| e.into_inner());
        for title in titles {
            if let Some(s) = m.get(&title).filter(|s| s.top) {
                list.hold(Box::new(s.clone()));
            }
        }
    }
    true
}

pub(crate) fn pool() -> Option<u64> {
    Some(made()?.pool_gpu)
}

pub(crate) fn pool_bda() -> Option<(u64, u32)> {
    let r = made()?;
    Some((r.pool_gpu, r.pool_size.min(u64::from(u32::MAX)) as u32))
}

pub(crate) fn counters() -> Option<u64> {
    Some(made()?.counts_gpu)
}

pub(crate) fn counts_bda() -> Option<(u64, u32)> {
    let r = made()?;
    Some((r.counts_gpu, COUNTS_DWORDS * 4))
}

pub(crate) fn walks_bound(_hash: &str) {}
pub(crate) fn walks_unbuilt(_hash: &str) {}

#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    let b = BUILDS.swap(0, Ordering::Relaxed) as f64 / frames;
    let c = COPIES.swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!("  host ray tracing (HostBackend): {:.1} builds, {:.1} copies per frame", b, c);
}
