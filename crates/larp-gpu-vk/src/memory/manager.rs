use super::*;

impl MemoryManager {
    pub fn new(device: Arc<VkDevice>) -> Self {
        let mem_props = unsafe {
            device
                .instance
                .instance
                .get_physical_device_memory_properties(device.instance.physical_device)
        };
        let rebar = detect_rebar_memory_type(&mem_props);
        let rebar_mem_type = rebar.map(|(idx, _)| idx);
        if let Some((mem_type, heap_bytes)) = rebar {
            tracing::info!(
                target: "larp_gpu_vk::memory",
                mem_type,
                heap_mib = heap_bytes >> 20,
                "ReBAR UploadCard active (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT >= 1 GiB)"
            );
        } else {
            tracing::info!(
                target: "larp_gpu_vk::memory",
                "ReBAR UploadCard unavailable (< 1 GiB or missing flags); falling back to Upload heap"
            );
        }
        Self {
            device,
            mem_props,
            rebar_mem_type,
            slabs: Mutex::new(SlabPoolInner {
                next_slab_id: 1,
                slabs: HashMap::new(),
                by_bucket: HashMap::new(),
            }),
            heaps: RwLock::new(HeapTableInner::new()),
            pool_card: [const { AtomicU64::new(0) }; MemoryPool::COUNT],
            pool_pc: [const { AtomicU64::new(0) }; MemoryPool::COUNT],
            streamed_heaps_bytes: AtomicU64::new(0),
            streamed_taken_bytes: AtomicU64::new(0),
            streamed_block_count: AtomicU64::new(0),
            streamed_pooled_bytes: AtomicU64::new(0),
        }
    }

    pub fn has_rebar_upload_card(&self) -> bool {
        self.rebar_mem_type.is_some()
    }

    pub fn rebar_memory_type(&self) -> Option<u32> {
        self.rebar_mem_type
    }

    pub fn allocate(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        req: vk::MemoryRequirements,
        need_bda: bool,
    ) -> BackendResult<AllocToken> {
        let size = req.size.max(1);
        let align = req.alignment.max(1);
        let (mem_type, host_visible) = self.select_memory_type(req.memory_type_bits, kind)?;
        let want_map = host_visible && wants_mapping(kind);

        if size > BUFFER_SLAB_SIZE / 2 {
            let (memory, mapped) = self.alloc_raw_memory(size, mem_type, need_bda, want_map)?;
            self.record_alloc(kind, pool, size);
            return Ok(AllocToken {
                memory,
                offset: 0,
                size,
                mapped,
                slab_id: None,
                pool,
                kind,
            });
        }

        let bucket_key = (mem_type, need_bda, want_map, BUCKET_GENERAL);
        let mut guard = self.slabs.lock().unwrap();
        let SlabPoolInner {
            by_bucket, slabs, ..
        } = &mut *guard;
        if let Some(ids) = by_bucket.get(&bucket_key) {
            for &slab_id in ids {
                if let Some(slab) = slabs.get_mut(&slab_id)
                    && let Some(offset) = slab.try_alloc(size, align)
                {
                    let mapped = slab.mapped.map(|p| unsafe { p.add(offset as usize) });
                    let memory = slab.memory;
                    drop(guard);
                    self.record_alloc(kind, pool, size);
                    return Ok(AllocToken {
                        memory,
                        offset,
                        size,
                        mapped,
                        slab_id: Some(slab_id),
                        pool,
                        kind,
                    });
                }
            }
        }
        drop(guard);

        let slab_size = BUFFER_SLAB_SIZE.max(align_up(size, align));
        let (memory, base_mapped) =
            self.alloc_raw_memory(slab_size, mem_type, need_bda, want_map)?;
        let mut slab = Slab::new(
            memory,
            slab_size,
            mem_type,
            base_mapped,
            need_bda,
            BUCKET_GENERAL,
        );
        let Some(offset) = slab.try_alloc(size, align) else {
            unsafe {
                if base_mapped.is_some() {
                    self.device.raw.unmap_memory(memory);
                }
                self.device.raw.free_memory(memory, None);
            }
            return Err(BackendError::OutOfMemory(
                "fresh slab allocation failed".into(),
            ));
        };
        let mapped = base_mapped.map(|p| unsafe { p.add(offset as usize) });

        let mut guard = self.slabs.lock().unwrap();
        let slab_id = guard.next_slab_id;
        guard.next_slab_id += 1;
        guard.slabs.insert(slab_id, slab);
        guard.by_bucket.entry(bucket_key).or_default().push(slab_id);
        drop(guard);

        self.record_alloc(kind, pool, size);
        Ok(AllocToken {
            memory,
            offset,
            size,
            mapped,
            slab_id: Some(slab_id),
            pool,
            kind,
        })
    }

    pub fn allocate_streamed_texture(
        &self,
        req: vk::MemoryRequirements,
        may_grow: bool,
    ) -> BackendResult<(AllocToken, StreamedAllocInfo)> {
        let size = req.size.max(1);
        let align = req.alignment.max(1);
        let (mem_type, _) = self.select_memory_type(req.memory_type_bits, MemoryKind::Card)?;

        if size > STREAMED_LARGE_BLOCK {
            let (memory, _) = self.alloc_raw_memory(size, mem_type, false, false)?;
            self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
            self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
            let token = AllocToken {
                memory,
                offset: 0,
                size,
                mapped: None,
                slab_id: None,
                pool: MemoryPool::Streamed,
                kind: MemoryKind::Card,
            };
            let info = StreamedAllocInfo {
                bytes: size,
                how: 3,
                saved: 0,
            };
            return Ok((token, info));
        }

        let small = size <= STREAMED_SMALL_THRESHOLD && align <= 4096;
        let (bucket, block_size) = if small {
            (BUCKET_STREAMED_SMALL, STREAMED_SMALL_BLOCK)
        } else {
            (BUCKET_STREAMED_LARGE, STREAMED_LARGE_BLOCK)
        };
        let saved = if small {
            (64u64 << 10).saturating_sub(size)
        } else {
            0
        };
        let bucket_key = (mem_type, false, false, bucket);

        let mut guard = self.slabs.lock().unwrap();
        let SlabPoolInner {
            by_bucket, slabs, ..
        } = &mut *guard;
        if let Some(ids) = by_bucket.get(&bucket_key) {
            for &slab_id in ids {
                if let Some(slab) = slabs.get_mut(&slab_id)
                    && let Some(offset) = slab.try_alloc(size, align)
                {
                    let memory = slab.memory;
                    drop(guard);
                    self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
                    self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
                    self.streamed_pooled_bytes
                        .fetch_add(size, Ordering::Relaxed);
                    let token = AllocToken {
                        memory,
                        offset,
                        size,
                        mapped: None,
                        slab_id: Some(slab_id),
                        pool: MemoryPool::Streamed,
                        kind: MemoryKind::Card,
                    };
                    let info = StreamedAllocInfo {
                        bytes: size,
                        how: if small { 2 } else { 0 },
                        saved,
                    };
                    return Ok((token, info));
                }
            }
        }
        drop(guard);

        let (memory, _) = self.alloc_raw_memory(block_size, mem_type, false, false)?;
        let mut slab = Slab::new(memory, block_size, mem_type, None, false, bucket);
        let Some(offset) = slab.try_alloc(size, align) else {
            unsafe {
                self.device.raw.free_memory(memory, None);
            }
            return Err(BackendError::OutOfMemory(
                "fresh streamed slab allocation failed".into(),
            ));
        };

        let mut guard = self.slabs.lock().unwrap();
        let slab_id = guard.next_slab_id;
        guard.next_slab_id += 1;
        guard.slabs.insert(slab_id, slab);
        guard.by_bucket.entry(bucket_key).or_default().push(slab_id);
        drop(guard);

        self.record_alloc(MemoryKind::Card, MemoryPool::Streamed, size);
        self.streamed_heaps_bytes
            .fetch_add(block_size, Ordering::Relaxed);
        self.streamed_block_count.fetch_add(1, Ordering::Relaxed);
        self.streamed_taken_bytes.fetch_add(size, Ordering::Relaxed);
        self.streamed_pooled_bytes
            .fetch_add(size, Ordering::Relaxed);

        let token = AllocToken {
            memory,
            offset,
            size,
            mapped: None,
            slab_id: Some(slab_id),
            pool: MemoryPool::Streamed,
            kind: MemoryKind::Card,
        };
        let how = if !may_grow {
            1
        } else if small {
            2
        } else {
            0
        };
        Ok((
            token,
            StreamedAllocInfo {
                bytes: size,
                how,
                saved,
            },
        ))
    }

    pub fn free(&self, token: AllocToken) {
        self.record_free(token.kind, token.pool, token.size);

        let Some(slab_id) = token.slab_id else {
            if token.pool == MemoryPool::Streamed {
                self.streamed_taken_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
            }
            unsafe {
                if token.mapped.is_some() {
                    self.device.raw.unmap_memory(token.memory);
                }
                self.device.raw.free_memory(token.memory, None);
            }
            return;
        };

        let mut evict: Option<(vk::DeviceMemory, bool, u64, bool)> = None;
        {
            let mut guard = self.slabs.lock().unwrap();
            let mut bucket_key = None;
            let mut is_streamed = false;
            if let Some(slab) = guard.slabs.get_mut(&slab_id) {
                slab.free_range(token.offset, token.size);
                is_streamed = slab.bucket != BUCKET_GENERAL;
                if slab.alloc_count == 0 {
                    bucket_key = Some((
                        slab.memory_type,
                        slab.bda,
                        slab.mapped.is_some(),
                        slab.bucket,
                    ));
                }
            }
            if is_streamed {
                self.streamed_taken_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
                self.streamed_pooled_bytes
                    .fetch_sub(token.size, Ordering::Relaxed);
            }
            if let Some(key) = bucket_key {
                // Keep one spare empty slab per bucket to avoid churn.
                let empty_count = guard
                    .by_bucket
                    .get(&key)
                    .map(|ids| {
                        ids.iter()
                            .filter(|&&id| guard.slabs.get(&id).is_some_and(|s| s.alloc_count == 0))
                            .count()
                    })
                    .unwrap_or(0);
                if empty_count > 1
                    && let Some(slab) = guard.slabs.remove(&slab_id)
                {
                    if let Some(ids) = guard.by_bucket.get_mut(&key) {
                        ids.retain(|&id| id != slab_id);
                    }
                    evict = Some((
                        slab.memory,
                        slab.mapped.is_some(),
                        slab.size,
                        slab.bucket != BUCKET_GENERAL,
                    ));
                }
            }
        }

        if let Some((memory, was_mapped, size, is_streamed)) = evict {
            if is_streamed {
                self.streamed_heaps_bytes.fetch_sub(size, Ordering::Relaxed);
                self.streamed_block_count.fetch_sub(1, Ordering::Relaxed);
            }
            unsafe {
                if was_mapped {
                    self.device.raw.unmap_memory(memory);
                }
                self.device.raw.free_memory(memory, None);
            }
        }
    }

    pub fn create_heap(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        _allow_textures: bool,
    ) -> BackendResult<HeapId> {
        let alloc_size = size.max(1);
        let (mem_type, host_visible) = self.select_memory_type(u32::MAX, kind)?;
        let want_map = host_visible && wants_mapping(kind);
        let (memory, mapped) = self.alloc_raw_memory(alloc_size, mem_type, true, want_map)?;
        self.record_alloc(kind, pool, alloc_size);
        let entry = HeapEntry {
            memory,
            size: alloc_size,
            kind,
            pool,
            mapped,
        };
        Ok(self.heaps.write().unwrap().insert(entry))
    }

    pub fn destroy_heap(&self, heap: HeapId) {
        let Some(entry) = self.heaps.write().unwrap().remove(heap) else {
            return;
        };
        self.record_free(entry.kind, entry.pool, entry.size);
        unsafe {
            if entry.mapped.is_some() {
                self.device.raw.unmap_memory(entry.memory);
            }
            self.device.raw.free_memory(entry.memory, None);
        }
    }

    pub fn get_heap(&self, heap: HeapId) -> Option<HeapEntry> {
        self.heaps.read().unwrap().get(heap)
    }

    pub fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        if !self.device.has_memory_budget {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.device
                .instance
                .instance
                .get_physical_device_memory_properties2(
                    self.device.instance.physical_device,
                    &mut props2,
                );
        }
        let mem = props2.memory_properties;
        let mut info = VideoMemoryInfo::default();
        for i in 0..(mem.memory_heap_count as usize) {
            let heap = mem.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                info.local_budget = info.local_budget.saturating_add(budget.heap_budget[i]);
                info.local_usage = info.local_usage.saturating_add(budget.heap_usage[i]);
                info.local_avail_res = info.local_avail_res.saturating_add(heap.size);
            } else {
                info.non_local_budget = info.non_local_budget.saturating_add(budget.heap_budget[i]);
                info.non_local_usage = info.non_local_usage.saturating_add(budget.heap_usage[i]);
                info.non_local_avail_res = info.non_local_avail_res.saturating_add(heap.size);
            }
        }
        Some(info)
    }

    pub fn streamed_allocator_stats(&self) -> Option<StreamedStats> {
        Some(StreamedStats {
            heaps_bytes: self.streamed_heaps_bytes.load(Ordering::Relaxed),
            taken_bytes: self.streamed_taken_bytes.load(Ordering::Relaxed),
            block_count: self.streamed_block_count.load(Ordering::Relaxed),
            pooled_bytes: self.streamed_pooled_bytes.load(Ordering::Relaxed),
        })
    }

    pub fn queue_bind_sparse(
        &self,
        queue: QueueKind,
        ops: &[(vk::Buffer, u32, u32, Option<(vk::DeviceMemory, u32)>)],
        wait_fence: Option<(FenceHandle, u64)>,
        signal_fence: Option<(FenceHandle, u64)>,
    ) -> BackendResult<()> {
        if ops.is_empty() && wait_fence.is_none() && signal_fence.is_none() {
            return Ok(());
        }
        if !self.device.has_sparse_buffer && !ops.is_empty() {
            return Err(BackendError::Unsupported(
                "sparse buffer residency not supported".into(),
            ));
        }

        let mut grouped: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        for &(buffer, tile_offset, tile_count, heap_opt) in ops {
            let (memory, memory_offset) = match heap_opt {
                Some((mem, heap_tile)) => (mem, u64::from(heap_tile) * SPARSE_TILE_BYTES),
                None => (vk::DeviceMemory::null(), 0),
            };
            let bind = vk::SparseMemoryBind {
                resource_offset: u64::from(tile_offset) * SPARSE_TILE_BYTES,
                size: u64::from(tile_count) * SPARSE_TILE_BYTES,
                memory,
                memory_offset,
                flags: vk::SparseMemoryBindFlags::empty(),
            };
            if let Some((_, list)) = grouped.iter_mut().find(|(b, _)| *b == buffer) {
                list.push(bind);
            } else {
                grouped.push((buffer, vec![bind]));
            }
        }

        let buffer_binds: Vec<vk::SparseBufferMemoryBindInfo<'_>> = grouped
            .iter()
            .map(|(buffer, binds)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*buffer)
                    .binds(binds)
            })
            .collect();

        let mut wait_sems = Vec::with_capacity(1);
        let mut wait_vals = Vec::with_capacity(1);
        if let Some((fence, val)) = wait_fence {
            let sem = self
                .device
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            wait_sems.push(sem);
            wait_vals.push(val);
        }

        let mut signal_sems = Vec::with_capacity(1);
        let mut signal_vals = Vec::with_capacity(1);
        if let Some((fence, val)) = signal_fence {
            let sem = self
                .device
                .fence_semaphore(fence)
                .ok_or(BackendError::InvalidHandle("fence"))?;
            signal_sems.push(sem);
            signal_vals.push(val);
        }

        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals)
            .signal_semaphore_values(&signal_vals);
        let mut bind_info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_sems)
            .signal_semaphores(&signal_sems)
            .buffer_binds(&buffer_binds);
        if !wait_vals.is_empty() || !signal_vals.is_empty() {
            bind_info = bind_info.push_next(&mut timeline_info);
        }

        let bind_queue = if queue == QueueKind::Copy && !self.device.copy_queue_supports_sparse {
            QueueKind::Graphics
        } else {
            queue
        };
        let already_lost = self.device.diag.is_device_lost();
        let res = {
            let vk_queue = self
                .device
                .queue(bind_queue)
                .queue
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            unsafe {
                self.device
                    .raw
                    .queue_bind_sparse(*vk_queue, &[bind_info], vk::Fence::null())
            }
        };
        if !(already_lost && res == Err(vk::Result::ERROR_DEVICE_LOST)) {
            let rec = self.device.submit_record(
                bind_queue,
                &[],
                wait_fence.as_slice(),
                signal_fence.as_slice(),
                0,
                0,
                res,
            );
            self.device
                .busy_tracker
                .record_ring_and_submit(Some(rec), None);
        }
        if res == Err(vk::Result::ERROR_DEVICE_LOST) {
            self.device
                .dump_gpu_hang_diagnostics_for(larp_gpu_abi::HangReason::DeviceLost);
        }
        res.map_err(|e| vk_err(e, "vkQueueBindSparse"))
    }

    pub(super) fn alloc_raw_memory(
        &self,
        size: u64,
        memory_type_index: u32,
        need_bda: bool,
        want_map: bool,
    ) -> BackendResult<(vk::DeviceMemory, Option<*mut u8>)> {
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type_index);
        if need_bda {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }

        let memory = unsafe {
            self.device
                .raw
                .allocate_memory(&alloc_info, None)
                .map_err(|e| vk_err(e, "vkAllocateMemory"))?
        };

        let mapped = if want_map {
            match unsafe {
                self.device
                    .raw
                    .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => Some(ptr.cast::<u8>()),
                Err(e) => {
                    unsafe {
                        self.device.raw.free_memory(memory, None);
                    }
                    return Err(vk_err(e, "vkMapMemory"));
                }
            }
        } else {
            None
        };

        Ok((memory, mapped))
    }

    pub(super) fn select_memory_type(&self, type_bits: u32, kind: MemoryKind) -> BackendResult<(u32, bool)> {
        select_memory_type_from_props(&self.mem_props, self.rebar_mem_type, type_bits, kind)
    }

    pub(super) fn record_alloc(&self, kind: MemoryKind, pool: MemoryPool, bytes: u64) {
        let table = if is_card_place(kind, self.rebar_mem_type.is_some()) {
            &self.pool_card
        } else {
            &self.pool_pc
        };
        table[pool as usize].fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn record_free(&self, kind: MemoryKind, pool: MemoryPool, bytes: u64) {
        let table = if is_card_place(kind, self.rebar_mem_type.is_some()) {
            &self.pool_card
        } else {
            &self.pool_pc
        };
        table[pool as usize].fetch_sub(bytes, Ordering::Relaxed);
    }
}
