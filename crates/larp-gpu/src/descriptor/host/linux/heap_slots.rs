#[allow(unused_imports)]
use super::*;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let backend = host.backend();
        if !sampler {
            probe_view_limit();
        }
        let kind = if sampler { DescHeapKind::Sampler } else { DescHeapKind::View };
        let null = if sampler { 0 } else { larp_shader::emit::view_heap_limit() };
        let (fitted, size, singles, staged) = if sampler {
            (count, count.max(SAMPLERS), 0, 0)
        } else if null == 0 {
            (count, count + 1 + SINGLES + STAGED, SINGLES, STAGED)
        } else {
            let size = null + 1;
            let (singles, staged) = region_sizes(size);
            let end = title_end(size);
            (count.min(end), size, singles, staged)
        };
        let (handle, info) = match backend.create_descriptor_heap(kind, size) {
            Ok(made) => made,
            Err(e) => {
                tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                return None;
            }
        };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            info.gpu_base,
            u64::from(size) * u64::from(info.descriptor_stride),
            u64::from(info.descriptor_stride),
            sampler,
        ));
        let table = |what: &'static str| -> Option<(BufferId, u64, usize)> {
            if sampler {
                return None;
            }
            let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
            let (buf, ptr) = host
                .card_mapped_buffer(MemoryPool::Bind, bytes)
                .or_else(|| host.upload_buffer(MemoryPool::Bind, bytes))?;
            unsafe { std::ptr::write_bytes(ptr, 0, bytes as usize) };
            let gpu = backend.buffer_gpu_address(buf);
            backend.set_buffer_debug_name(buf, what);
            Some((buf, gpu, ptr as usize))
        };
        let strides = table("element strides by view heap slot");
        let shifts = table("raw view shifts by view heap slot")
            .map(|(buf, gpu, ptr)| (buf, gpu, Arc::new(Shifts::new(ptr as *mut u32))));
        let (dynamic, dynamic_base) = if sampler {
            (0, fitted)
        } else {
            let end = if null == 0 { fitted } else { title_end(size) };
            (singles, end + 1)
        };
        let slots_end = if sampler { fitted } else { dynamic_base + singles + staged };
        let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
        let h = HostHeap {
            handle,
            gpu: info.gpu_base,
            step: info.descriptor_stride,
            count: fitted,
            dynamic,
            dynamic_base,
            sampler,
            heap_view: Default::default(),
            made: (0..fitted).map(|_| AtomicU64::new(0)).collect(),
            failed_key: (0..fitted).map(|_| AtomicU64::new(0)).collect(),
            failed_frame: (0..fitted).map(|_| AtomicU32::new(0)).collect(),
            written: (0..(size as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            kept_bits: (0..(slots_end as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            buf_bits: (0..(fitted as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            shadow_bits: (0..(fitted as usize).div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            buf_count: AtomicU32::new(0),
            #[cfg(test)]
            null_writes: AtomicU32::new(0),
            write_lock: RwLock::new(()),
            slot_locks: Box::new(std::array::from_fn(|_| Mutex::new(()))),
            kept: (0..slots_end).map(|_| Mutex::new(None)).collect(),
            next: Mutex::new((0, (0..dynamic).map(|at| at < fixed).collect())),
            free: AtomicU32::new(dynamic.saturating_sub(fixed)),
            too_long: AtomicU32::new(u32::MAX),
            strides,
            shifts,
            buffers: Mutex::default(),
            changed: Mutex::default(),
            has_changes: std::sync::atomic::AtomicBool::new(false),
            buffer_shadows: Mutex::default(),
            inval_seq: AtomicU64::new(0),
            refresh_frame_ro: AtomicU64::new(0),
            refresh_frame_rw: AtomicU64::new(0),
        };
        if !sampler {
            let shifts = h.shifts.as_ref().map(|s| s.2.clone());
            crate::descriptor::stage::use_region(handle, dynamic_base + singles, staged, shifts);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(handle, dynamic_base);
            let title_null = h.title_null();
            let limit = size.saturating_sub(1);
            for slot in [0u32, title_null, limit] {
                if slot < size {
                    init_null_slot(backend, handle, slot);
                    h.mark_written(slot);
                }
            }
        }
        Some(h)
    }

    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        static EXHAUSTED: AtomicU64 = AtomicU64::new(0);
        if n == 0 || n > self.dynamic || self.free.load(Relaxed) < n || n >= self.too_long.load(Relaxed) {
            if n > 0 {
                let c = EXHAUSTED.fetch_add(1, Relaxed) + 1;
                if c <= 8 || c.is_power_of_two() {
                    tracing::warn!(
                        count = c,
                        requested = n,
                        free = self.free.load(Relaxed),
                        capacity = self.dynamic,
                        too_long = self.too_long.load(Relaxed),
                        "host descriptor dynamic slots exhausted"
                    );
                }
            }
            return None;
        }
        let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (cursor, taken) = &mut *next;
        let len = taken.len() as u32;
        let mut run = 0u32;
        let mut start = *cursor;
        for step in 0..len {
            let i = (*cursor + step) % len;
            if i == 0 {
                run = 0;
                start = 0;
            }
            if taken[i as usize] {
                run = 0;
                start = (i + 1) % len;
            } else {
                if run == 0 {
                    start = i;
                }
                run += 1;
                if run == n {
                    for k in 0..n {
                        taken[(start + k) as usize] = true;
                    }
                    *cursor = (start + n) % len;
                    self.free.fetch_sub(n, Relaxed);
                    return Some(self.dynamic_base + start);
                }
            }
        }
        self.too_long.fetch_min(n, Relaxed);
        None
    }

    pub(crate) fn release(&self, first: u32, n: u32) {
        if n == 0 || first < self.dynamic_base {
            return;
        }
        let start = first - self.dynamic_base;
        if start >= self.dynamic {
            return;
        }
        let end = start.saturating_add(n).min(self.dynamic);
        let mut old = Vec::new();
        let mut freed = 0u32;
        {
            let mut next = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let (_, taken) = &mut *next;
            for k in start..end {
                let Some(slot_taken) = taken.get_mut(k as usize) else {
                    continue;
                };
                if !*slot_taken {
                    continue;
                }
                let slot = self.dynamic_base + k;
                let idx = slot as usize;
                if let Some(kept_slot) = self.kept.get(idx)
                    && self.keeps(slot)
                {
                    let mut guard = kept_slot.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(prev) = guard.take() {
                        old.push(prev);
                    }
                    if let Some(w) = self.kept_bits.get(idx / 64) {
                        w.fetch_and(!(1u64 << (slot % 64)), Release);
                    }
                }
                self.set_shift(slot, 0);
                self.set_buffer_shadow(slot, None);
                *slot_taken = false;
                freed += 1;
            }
        }
        drop(old);
        if freed != 0 {
            self.free.fetch_add(freed, Relaxed);
            self.too_long.store(u32::MAX, Relaxed);
        }
    }

    pub(crate) fn apart<R>(&self, _index: u32, f: impl FnOnce() -> R) -> R {
        let _held = self.write_lock.write().unwrap_or_else(|e| e.into_inner());
        f()
    }

    #[inline]
    pub(crate) fn keeps(&self, index: u32) -> bool {
        self.kept_bits
            .get(index as usize / 64)
            .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
    }

    #[inline]
    pub(super) fn is_buf(&self, index: u32) -> bool {
        self.buf_bits
            .get(index as usize / 64)
            .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
    }

    #[inline]
    pub(super) fn has_buffer_shadow(&self, index: u32) -> bool {
        self.shadow_bits
            .get(index as usize / 64)
            .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
    }

    pub(super) fn set_buffer_shadow(&self, index: u32, next: Option<(Arc<crate::shadow::Shadow>, bool)>) {
        if index >= self.count {
            return;
        }
        if next.is_none() && !self.has_buffer_shadow(index) {
            return;
        }
        let mut guard = self.buffer_shadows.lock().unwrap_or_else(|e| e.into_inner());
        let shadows = &mut *guard;
        let idx = index as usize;
        let bit = 1u64 << (index % 64);
        match next {
            Some((shadow, is_uav)) => {
                let new_id = shadow.id();
                if shadows.slot_shadow.get(&index) == Some(&(new_id, is_uav)) {
                    return;
                }
                if let Some((old_id, old_uav)) = shadows.slot_shadow.insert(index, (new_id, is_uav))
                    && let Some(entry) = shadows.unique_shadows.get_mut(&old_id)
                {
                    entry.1 = entry.1.saturating_sub(1);
                    if old_uav {
                        entry.2 = entry.2.saturating_sub(1);
                    }
                    if entry.1 == 0 {
                        shadows.unique_shadows.remove(&old_id);
                    }
                }
                match shadows.unique_shadows.get_mut(&new_id) {
                    Some(entry) => {
                        entry.1 = entry.1.saturating_add(1);
                        if is_uav {
                            entry.2 = entry.2.saturating_add(1);
                        }
                    }
                    None => {
                        shadows.unique_shadows.insert(new_id, (shadow, 1, u32::from(is_uav)));
                    }
                }
                if let Some(w) = self.shadow_bits.get(idx / 64) {
                    w.fetch_or(bit, Release);
                }
            }
            None => {
                if let Some((old_id, old_uav)) = shadows.slot_shadow.remove(&index)
                    && let Some(entry) = shadows.unique_shadows.get_mut(&old_id)
                {
                    entry.1 = entry.1.saturating_sub(1);
                    if old_uav {
                        entry.2 = entry.2.saturating_sub(1);
                    }
                    if entry.1 == 0 {
                        shadows.unique_shadows.remove(&old_id);
                    }
                }
                if let Some(w) = self.shadow_bits.get(idx / 64) {
                    w.fetch_and(!bit, Release);
                }
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn active_buffer_shadows(&self, out: &mut Vec<Arc<crate::shadow::Shadow>>) {
        out.clear();
        let shadows = self.buffer_shadows.lock().unwrap_or_else(|e| e.into_inner());
        out.reserve(shadows.unique_shadows.len());
        for (shadow, _, _) in shadows.unique_shadows.values() {
            out.push(Arc::clone(shadow));
        }
    }

    pub(crate) fn active_buffer_shadows_access(&self, out: &mut Vec<(Arc<crate::shadow::Shadow>, bool)>) {
        out.clear();
        let shadows = self.buffer_shadows.lock().unwrap_or_else(|e| e.into_inner());
        out.reserve(shadows.unique_shadows.len());
        for (shadow, _, uav_refs) in shadows.unique_shadows.values() {
            out.push((Arc::clone(shadow), *uav_refs > 0));
        }
    }

    #[inline]
    pub(crate) fn inval_seq(&self) -> u64 {
        self.inval_seq.load(Acquire)
    }

    #[inline]
    pub(crate) fn claim_frame_refresh(&self, frame: u64, stores: bool) -> bool {
        let gate = if stores { &self.refresh_frame_rw } else { &self.refresh_frame_ro };
        gate.swap(frame, AcqRel) != frame
    }

    #[inline]
    pub(super) fn is_failed_this_frame(&self, idx: usize, key: u64) -> bool {
        let frame = fail_frame_stamp();
        self.failed_frame[idx].load(Acquire) == frame
            && self.failed_key[idx].load(Acquire) == key
            && self.failed_frame[idx].load(Acquire) == frame
    }

    #[inline]
    pub(super) fn note_failed(&self, idx: usize, key: u64) {
        let frame = fail_frame_stamp();
        self.failed_frame[idx].store(0, Release);
        self.failed_key[idx].store(key, Release);
        self.failed_frame[idx].store(frame, Release);
    }

    #[inline]
    pub(super) fn clear_failed(&self, idx: usize) {
        if self.failed_frame[idx].load(Relaxed) != 0 {
            self.failed_frame[idx].store(0, Release);
            self.failed_key[idx].store(0, Release);
        }
    }

    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        if self.buf_count.load(Acquire) == 0 {
            return Vec::new();
        }
        self.buffers.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().collect()
    }

    pub(crate) fn has_buffer_changes(&self) -> bool {
        self.has_changes.load(Acquire)
    }

    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        let mut changed = self.changed.lock().unwrap_or_else(|e| e.into_inner());
        self.has_changes.store(false, Release);
        std::mem::take(&mut *changed).into_iter().collect()
    }

    pub(crate) fn buffer_slot_freed(&self, index: u32) {
        FREED_SLOTS[0].fetch_add(1, Relaxed);
        self.set_buffer_shadow(index, None);
        if !self.is_buf(index) {
            return;
        }
        if self.buffers.lock().unwrap_or_else(|e| e.into_inner()).contains(&index) {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
            self.changed.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
            self.has_changes.store(true, Release);
        }
    }

    pub(super) fn is_written(&self, index: u32) -> bool {
        self.written
            .get(index as usize / 64)
            .is_some_and(|w| (w.load(Acquire) & (1u64 << (index % 64))) != 0)
    }

    pub(super) fn mark_written(&self, index: u32) {
        if let Some(w) = self.written.get(index as usize / 64) {
            w.fetch_or(1u64 << (index % 64), Release);
        }
    }

    pub(super) fn note_buffer(&self, index: u32, view: Option<&View>, mark_changed: bool) {
        if self.sampler {
            return;
        }
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, Relaxed);
            }
            Some(View::Shader(r, _)) if crate::resource::buffer_bytes(*r as crate::object::This).is_none() => {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, Relaxed);
            }
            _ => {}
        }
        let stride = view.and_then(view_stride);
        if let Some(stride_val) = stride {
            if let Some((_, _, data)) = &self.strides
                && index < larp_shader::emit::SLOT_STRIDES_COUNT
            {
                unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride_val) };
            }
            if !self.is_buf(index) {
                let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
                if buffers.insert(index) {
                    self.buf_count.fetch_add(1, Release);
                }
                if let Some(w) = self.buf_bits.get(index as usize / 64) {
                    w.fetch_or(1u64 << (index % 64), Release);
                }
            }
            if mark_changed {
                self.changed.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
                self.has_changes.store(true, Release);
            }
        } else if self.is_buf(index) {
            if let Some((_, _, data)) = &self.strides
                && index < larp_shader::emit::SLOT_STRIDES_COUNT
            {
                unsafe { (*data as *mut u32).add(index as usize).write_volatile(0) };
            }
            let was = {
                let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
                let removed = buffers.remove(&index);
                if removed {
                    self.buf_count.fetch_sub(1, Release);
                }
                if let Some(w) = self.buf_bits.get(index as usize / 64) {
                    w.fetch_and(!(1u64 << (index % 64)), Release);
                }
                removed
            };
            if was && mark_changed {
                self.changed.lock().unwrap_or_else(|e| e.into_inner()).insert(index);
                self.has_changes.store(true, Release);
            }
        }
    }

    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base.saturating_sub(1)
    }

    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.1)
    }

    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.1)
    }

    pub(crate) fn strides_bda(&self) -> Option<(u64, u32)> {
        self.strides.as_ref().map(|s| (s.1, larp_shader::emit::SLOT_STRIDES_COUNT * 4))
    }

    pub(crate) fn shifts_bda(&self) -> Option<(u64, u32)> {
        self.shifts.as_ref().map(|s| (s.1, larp_shader::emit::SLOT_STRIDES_COUNT * 4))
    }

    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        write_shift(self.shifts.as_ref().map(|s| &*s.2), index, shift);
    }

    pub(super) fn keep(&self, index: u32, resource: Kept) {
        let idx = index as usize;
        let Some(slot) = self.kept.get(idx) else {
            return;
        };
        let has = resource.is_some();
        if !has && !self.keeps(index) {
            return;
        }
        let prev = {
            let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
            let prev = std::mem::replace(&mut *guard, resource);
            if let Some(w) = self.kept_bits.get(idx / 64) {
                let bit = 1u64 << (index % 64);
                if has {
                    w.fetch_or(bit, Release);
                } else {
                    w.fetch_and(!bit, Release);
                }
            }
            prev
        };
        drop(prev);
    }

    pub(crate) fn make_null(&self, index: u32) {
        if !self.sampler {
            null_view(self.handle, index);
            self.mark_written(index);
        }
        self.set_shift(index, 0);
        if index < self.count {
            self.clear_failed(index as usize);
            self.keep(index, None);
            self.set_buffer_shadow(index, None);
        }
    }

    pub(crate) fn make_dynamic(&self, index: u32, view: &View) {
        let kept = make(view, self.handle, index);
        if kept.is_none() && !self.sampler {
            null_for(view, self.handle, index);
        }
        if !self.sampler || kept.is_some() {
            self.mark_written(index);
        }
        if let Some((_, _, data)) = &self.strides
            && index < larp_shader::emit::SLOT_STRIDES_COUNT
        {
            let stride = view_stride(view).unwrap_or(0);
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride) };
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        self.keep(index, kept.and_then(|k| k.0));
    }

    pub(crate) fn make_dynamic_on(
        &self,
        list: &crate::host::HostList,
        index: u32,
        handle: u64,
        key: u64,
        view: &View,
    ) -> bool {
        let mut reusable = true;
        let kept = match view {
            View::Constant(addr, size) => {
                let bytes = constant_bytes(*size);
                if let Some(shadow) = crate::shadow::find(*addr, u64::from(*size))
                    && shadow.gpu(*addr).is_multiple_of(16)
                {
                    let gpu = shadow.gpu(*addr);
                    if let Some(b) = crate::backend::backend() {
                        b.write_cbv(self.handle, index, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
                        Some((Some(KeptResource::Buffer(KeptBuffer::new(shadow.buffer))), 0))
                    } else {
                        None
                    }
                } else {
                    reusable = false;
                    crate::backend::backend().and_then(|backend| {
                        let raw = backend
                            .create_buffer(larp_gpu_abi::MemoryKind::Upload, MemoryPool::Upload, u64::from(bytes), false, false)
                            .ok()?;
                        let Some(ptr) = backend.buffer_mapped_ptr(raw) else {
                            backend.destroy_buffer(raw);
                            return None;
                        };
                        let copy_len = usize::min(*size as usize, bytes as usize);
                        let ok = unsafe {
                            std::ptr::write_bytes(ptr, 0, bytes as usize);
                            let dst = std::slice::from_raw_parts_mut(ptr, copy_len);
                            crate::host::read_into(*addr as *const u8, dst)
                        };
                        if !ok {
                            backend.destroy_buffer(raw);
                            return None;
                        }
                        list.defer_fill(ptr, *addr as *const u8, copy_len, crate::host::StepFrom::FillTable);
                        let gpu = backend.buffer_gpu_address(raw);
                        backend.write_cbv(self.handle, index, &CbvDesc { buffer_location: gpu, size_in_bytes: bytes });
                        Some((Some(KeptResource::Owned(crate::host::OwnedBuffer::new(raw))), 0))
                    })
                }
            }
            _ if crate::descriptor::structure_address(view).is_some() => {
                reusable = false;
                crate::descriptor::structure_address(view)
                    .and_then(|va| crate::rt::show_on(list, va, self.handle, index))
                    .map(|b| (Some(KeptResource::Buffer(KeptBuffer::new(b))), 0))
            }
            _ if crate::texevents::takes(view) => {
                match crate::texevents::hold(handle, key, view, true) {
                    crate::texevents::Hold::Keep => make_event(view, self.handle, index).map(|(k, _)| (k, 0)),
                    crate::texevents::Hold::Make(m, found) => {
                        let event = make_event_found(self.handle, index, found.take());
                        match (&event, m) {
                            (None, _) => crate::texevents::unshown(handle),
                            (Some(_), Some(m)) => crate::texevents::slot_made(m),
                            (Some(_), None) => {}
                        }
                        event.map(|(k, _)| (k, 0))
                    }
                }
            }
            _ => make(view, self.handle, index),
        };
        if kept.is_none() && !self.sampler {
            null_for(view, self.handle, index);
        }
        if !self.sampler || kept.is_some() {
            self.mark_written(index);
        }
        if let Some((_, _, data)) = &self.strides
            && index < larp_shader::emit::SLOT_STRIDES_COUNT
        {
            let stride = view_stride(view).unwrap_or(0);
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(stride) };
        }
        self.set_shift(index, kept.as_ref().map_or(0, |k| k.1));
        self.keep(index, kept.and_then(|k| k.0));
        reusable
    }

    pub(crate) fn write_cbv_at(&self, index: u32, gpu: u64, size_in_bytes: u32) {
        if let Some(b) = crate::backend::backend() {
            b.write_cbv(self.handle, index, &CbvDesc { buffer_location: gpu, size_in_bytes });
        }
        self.mark_written(index);
        self.set_shift(index, 0);
        self.keep(index, None);
    }

    pub(crate) fn raw_at(&self, index: u32, buffer: &BufferId, offset: u64, len: u64) {
        if let Some(b) = crate::backend::backend() {
            let desc = BufferSrvDesc {
                format: DxgiFormat(39),
                first_element: offset / 4,
                num_elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
                structure_byte_stride: 0,
                flags: 1,
                byte_offset: 0,
            };
            b.write_srv_buffer(self.handle, index, *buffer, &desc);
        }
        self.mark_written(index);
        self.set_shift(index, 0);
        self.keep(index, Some(KeptResource::Buffer(KeptBuffer::new(*buffer))));
    }

    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let (range, tried) = &self.heap_view;
        let within = |start: u64, end: u64| {
            (address >= start && address + u64::from(size) <= end && (address - start).is_multiple_of(16))
                .then(|| ((address - start) / 16) as u32)
        };
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end != 0 {
            return within(start, end);
        }
        if start == u64::MAX || self.sampler || self.dynamic == 0 {
            return None;
        }
        if self.dynamic_base != larp_shader::emit::heap_view_slot() {
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
            return if end != 0 { within(start, end) } else { None };
        }
        let (buffer, from, len) = crate::heapfeed::card_buffer()?;
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.dynamic_base, &buffer, 0, len);
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    pub(crate) fn made_key(&self, index: u32) -> u64 {
        self.made.get(index as usize).map_or(0, |s| s.load(Acquire))
    }

    pub(crate) fn mirror_if_needed(&self, index: u32, handle: u64) -> Option<View> {
        if index >= self.count {
            return None;
        }
        let idx = index as usize;
        let [tag, i, generation] = crate::descriptor::read_record::<3>(handle);
        let made = self.made[idx].load(Acquire);
        if tag == VIEW_TAG {
            let key = (u64::from(generation) << 32) | u64::from(i);
            if made == key && key != 0 {
                if self.sampler {
                    return None;
                }
                if let Some(view) = view_at(i, generation) {
                    return Some(view);
                }
            } else if made == 0 && key != 0 && self.is_failed_this_frame(idx, key) {
                return None;
            }
        } else if made == 0 {
            if !self.sampler && self.is_buf(index) {
                return self.mirror_by(index, handle, By::Draw);
            }
            return None;
        }
        self.mirror_by(index, handle, By::Draw)
    }

    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &BufferId, offset: u64, len: u64) {
        if let Some(b) = crate::backend::backend() {
            let desc = BufferUavDesc {
                format: DxgiFormat(39),
                first_element: offset / 4,
                num_elements: (len / 4).clamp(1, u64::from(u32::MAX)) as u32,
                structure_byte_stride: 0,
                counter_offset_in_bytes: 0,
                flags: 1,
                counter_buffer: None,
            };
            b.write_uav_buffer(self.handle, index, *buffer, &desc);
        }
        self.mark_written(index);
        self.set_shift(index, 0);
        self.keep(index, Some(KeptResource::Buffer(KeptBuffer::new(*buffer))));
    }

    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        if let Some(b) = crate::backend::backend() {
            b.write_null_uav(self.handle, index, 1, DxgiFormat::UNKNOWN);
        }
        self.mark_written(index);
    }

    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from(index, handle, by, false)
    }
}
