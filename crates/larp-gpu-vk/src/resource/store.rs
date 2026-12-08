use super::*;

impl ResourceStore {
    pub fn new(device: Arc<VkDevice>, memory: Arc<MemoryManager>) -> Self {
        let dummy_zero = alloc_dummy_zero(&device, &memory);
        Self {
            device,
            memory,
            buffers: HandleTable::new(),
            images: HandleTable::new(),
            bda_index: RwLock::new(BTreeMap::new()),
            dummy_zero,
            has_pending_inits: AtomicBool::new(false),
            pending_init_images: Mutex::new(Vec::new()),
            pending_zero_buffers: Mutex::new(Vec::new()),
            rt_buffer_pool: Mutex::new(RtBufferPool::new()),
        }
    }

    pub fn drain_pending_inits(&self) -> (Vec<VkImageEntry>, Vec<VkBufferEntry>) {
        if !self.has_pending_inits.swap(false, Ordering::AcqRel) {
            return (Vec::new(), Vec::new());
        }
        let img_ids = {
            let mut g = self
                .pending_init_images
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        let buf_ids = {
            let mut g = self
                .pending_zero_buffers
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *g)
        };
        let images = img_ids
            .into_iter()
            .filter_map(|id| self.images.with(id, image_parts, |r| r.entry))
            .collect();
        let buffers = buf_ids
            .into_iter()
            .filter_map(|id| self.buffers.with(id, buffer_parts, |r| r.entry))
            .collect();
        (images, buffers)
    }

    pub fn take_swapchain_first_use(&self, id: ImageId) -> bool {
        self.images
            .with(id, image_parts, |r| {
                r.swapchain_uninit.swap(false, Ordering::AcqRel)
            })
            .unwrap_or(false)
    }

    pub fn resolve_buffer_va(&self, va: u64) -> Option<(vk::Buffer, u64, u64)> {
        if va == 0 {
            return None;
        }
        let bda = self.bda_index.read().unwrap();
        let (&base, &(buffer, size)) = bda.range(..=va).next_back()?;
        let offset = va.checked_sub(base)?;
        if offset < size {
            Some((buffer, offset, size - offset))
        } else {
            None
        }
    }

    pub fn va_neighbors(&self, va: u64) -> crate::diag::LiveNeighbors {
        use ash::vk::Handle as _;
        let live_hit = |base: u64, (buffer, size): (vk::Buffer, u64)| crate::diag::LiveHit {
            kind: crate::diag::VaKind::Buffer,
            handle: buffer.as_raw(),
            base,
            size,
            label: "buffer",
        };
        let Ok(bda) = self.bda_index.try_read() else {
            return crate::diag::LiveNeighbors {
                hit: None,
                below: None,
                above: None,
                busy: true,
            };
        };
        let (mut hit, mut below) = (None, None);
        if let Some((&base, &entry)) = bda.range(..=va).next_back() {
            let found = live_hit(base, entry);
            if va - base < entry.1 {
                hit = Some(found);
            } else {
                below = Some(found);
            }
        }
        let above = bda
            .range((std::ops::Bound::Excluded(va), std::ops::Bound::Unbounded))
            .next()
            .map(|(&base, &entry)| live_hit(base, entry));
        crate::diag::LiveNeighbors {
            hit,
            below,
            above,
            busy: false,
        }
    }

    fn record_buffer_tombstone(&self, record: &BufferRecord, kind: crate::diag::VaKind) {
        use ash::vk::Handle as _;
        let entry = &record.entry;
        let size = entry.desc.width;
        if entry.gpu_va == 0 || size == 0 {
            return;
        }
        self.device.va_tombs.record(crate::diag::Tombstone {
            kind,
            handle: entry.buffer.as_raw(),
            va_start: entry.gpu_va,
            va_end: entry.gpu_va.saturating_add(size),
            label: pool_label(entry.pool),
            destroyed_at_submit_seq: self.device.diag.last_submit_seq(),
        });
    }

    pub fn dummy_zero_buffer(&self) -> (vk::Buffer, u64) {
        self.dummy_zero
            .map_or((vk::Buffer::null(), 0), |(buf, _, size)| (buf, size))
    }

    pub fn create_buffer(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.create_buffer_impl(kind, pool, size, uav, accel_struct, true)
    }

    pub fn create_buffer_no_zero(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
    ) -> BackendResult<BufferId> {
        self.create_buffer_impl(kind, pool, size, uav, accel_struct, false)
    }

    pub(super) fn create_buffer_impl(
        &self,
        kind: MemoryKind,
        pool: MemoryPool,
        size: u64,
        uav: bool,
        accel_struct: bool,
        zero_init: bool,
    ) -> BackendResult<BufferId> {
        let byte_size = size.max(1);
        let vk_size = if kind == MemoryKind::Card {
            align_up(byte_size, 4)
        } else {
            byte_size
        };
        if buffer_uses_rt_pool(kind, pool, self.device.caps.raytracing_tier, vk_size)
            && let Some(reused) = self
                .rt_buffer_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_pop(vk_size)
        {
            if reused.gpu_va != 0 {
                self.bda_index
                    .write()
                    .unwrap()
                    .insert(reused.gpu_va, (reused.buffer, byte_size));
            }
            let entry = VkBufferEntry {
                buffer: reused.buffer,
                alloc: Some(reused.alloc),
                gpu_va: reused.gpu_va,
                mapped: reused.alloc.mapped,
                desc: buffer_resource_desc(byte_size, uav),
                vk_size: reused.vk_size,
                pool,
                sparse: false,
            };
            let id = self
                .buffers
                .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)));
            return Ok(id);
        }
        let usage = self.buffer_usage(accel_struct);
        let buffer = self.create_vk_buffer(
            vk_size,
            usage,
            vk::BufferCreateFlags::empty(),
            "vkCreateBuffer",
        )?;
        let req = unsafe { self.device.raw.get_buffer_memory_requirements(buffer) };
        let token = match self.memory.allocate(kind, pool, req, true) {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_buffer(buffer, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_buffer_memory(buffer, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            return Err(vk_err(e, "vkBindBufferMemory"));
        }
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.bda_index
                .write()
                .unwrap()
                .insert(gpu_va, (buffer, byte_size));
        }
        let entry = VkBufferEntry {
            buffer,
            alloc: Some(token),
            gpu_va,
            mapped: token.mapped,
            desc: buffer_resource_desc(byte_size, uav),
            vk_size,
            pool,
            sparse: false,
        };
        let id = self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)));
        // Only GPU-only Card buffers are GPU-zeroed; host-mapped UploadCard/CardMapped must keep CPU writes intact.
        if buffer_needs_gpu_zero_init(kind, zero_init, size, accel_struct, pool) {
            self.pending_zero_buffers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(id);
            self.has_pending_inits.store(true, Ordering::Release);
        }
        Ok(id)
    }

    pub fn create_placed_buffer(
        &self,
        heap: HeapId,
        offset: u64,
        size: u64,
        uav: bool,
    ) -> BackendResult<BufferId> {
        let heap_entry = self
            .memory
            .get_heap(heap)
            .ok_or(BackendError::InvalidHandle("heap"))?;
        let byte_size = size.max(1);
        let usage = self.buffer_usage(false);
        let buffer = self.create_vk_buffer(
            byte_size,
            usage,
            vk::BufferCreateFlags::empty(),
            "vkCreateBuffer(placed)",
        )?;
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_buffer_memory(buffer, heap_entry.memory, offset)
        } {
            unsafe {
                self.device.raw.destroy_buffer(buffer, None);
            }
            return Err(vk_err(e, "vkBindBufferMemory(placed)"));
        }
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.bda_index
                .write()
                .unwrap()
                .insert(gpu_va, (buffer, byte_size));
        }
        let mapped = heap_entry.mapped.map(|p| unsafe { p.add(offset as usize) });
        let entry = VkBufferEntry {
            buffer,
            alloc: None,
            gpu_va,
            mapped,
            desc: buffer_resource_desc(byte_size, uav),
            vk_size: byte_size,
            pool: heap_entry.pool,
            sparse: false,
        };
        Ok(self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry))))
    }

    pub(crate) fn register_imported_buffer(
        &self,
        buffer: vk::Buffer,
        alloc: AllocToken,
        gpu_va: u64,
        host_ptr: *mut u8,
        len: u64,
    ) -> BufferId {
        if gpu_va != 0 {
            self.bda_index
                .write()
                .unwrap()
                .insert(gpu_va, (buffer, len));
        }
        let entry = VkBufferEntry {
            buffer,
            alloc: Some(alloc),
            gpu_va,
            mapped: Some(host_ptr),
            desc: buffer_resource_desc(len, true),
            vk_size: len,
            pool: MemoryPool::Copies,
            sparse: false,
        };
        self.buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry)))
    }

    pub(crate) fn destroy_imported_buffer(&self, id: BufferId) {
        self.destroy_buffer_as(id, Some(crate::diag::VaKind::Imported));
    }

    pub fn create_reserved_buffer(
        &self,
        size: u64,
        _initial_state: u32,
    ) -> BackendResult<BufferId> {
        if !self.device.has_sparse_buffer {
            return Err(BackendError::Unsupported(
                "sparse buffer residency not supported".into(),
            ));
        }
        let byte_size = size.max(1);
        let usage = self.buffer_usage(true);
        let flags = vk::BufferCreateFlags::SPARSE_BINDING
            | vk::BufferCreateFlags::SPARSE_RESIDENCY
            | vk::BufferCreateFlags::SPARSE_ALIASED;
        let buffer = self.create_vk_buffer(byte_size, usage, flags, "vkCreateBuffer(sparse)")?;
        let gpu_va = self.query_buffer_bda(buffer);
        if gpu_va != 0 {
            self.bda_index
                .write()
                .unwrap()
                .insert(gpu_va, (buffer, byte_size));
        }
        let entry = VkBufferEntry {
            buffer,
            alloc: None,
            gpu_va,
            mapped: None,
            desc: buffer_resource_desc(byte_size, true),
            vk_size: byte_size,
            pool: MemoryPool::RayTracing,
            sparse: true,
        };
        Ok(self
            .buffers
            .insert(BufferId::from_parts, Arc::new(BufferRecord::new(entry))))
    }

    pub(super) fn destroy_buffer_views(&self, record: &BufferRecord) {
        record.views.destroy_all(|view| unsafe {
            self.device.raw.destroy_buffer_view(view, None);
        });
    }

    pub(super) fn destroy_image_views(&self, record: &ImageRecord) {
        record.views.destroy_all(|view| unsafe {
            self.device.raw.destroy_image_view(view, None);
        });
    }

    pub(super) fn destroy_image_record(&self, record: &ImageRecord) {
        self.destroy_image_views(record);
        if !record.entry.swapchain_owned {
            unsafe {
                self.device.raw.destroy_image(record.entry.image, None);
            }
            if let Some(token) = record.entry.alloc {
                self.memory.free(token);
            }
        }
    }

    pub fn destroy_buffer(&self, id: BufferId) {
        self.destroy_buffer_as(id, None);
    }

    fn destroy_buffer_as(&self, id: BufferId, kind_override: Option<crate::diag::VaKind>) {
        let Some(record) = self.buffers.remove(id, buffer_parts) else {
            return;
        };
        if record.entry.gpu_va != 0 {
            let mut bda = self.bda_index.write().unwrap();
            if bda
                .get(&record.entry.gpu_va)
                .is_some_and(|&(b, _)| b == record.entry.buffer)
            {
                bda.remove(&record.entry.gpu_va);
            }
        }
        let tomb_kind = kind_override.unwrap_or_else(|| {
            if record
                .entry
                .alloc
                .is_some_and(|t| t.kind == MemoryKind::UploadCard)
            {
                crate::diag::VaKind::UploadCard
            } else {
                crate::diag::VaKind::Buffer
            }
        });
        self.destroy_buffer_views(&record);
        if !record.entry.sparse
            && let Some(token) = record.entry.alloc
            && buffer_uses_rt_pool(
                token.kind,
                record.entry.pool,
                self.device.caps.raytracing_tier,
                record.entry.vk_size,
            )
        {
            let candidate = PooledRtBuffer {
                buffer: record.entry.buffer,
                alloc: token,
                gpu_va: record.entry.gpu_va,
                vk_size: record.entry.vk_size,
            };
            if self
                .rt_buffer_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .try_push(candidate)
                .is_none()
            {
                self.record_buffer_tombstone(
                    &record,
                    kind_override.unwrap_or(crate::diag::VaKind::BufferRtPooled),
                );
                return;
            }
        }
        self.record_buffer_tombstone(&record, tomb_kind);
        unsafe {
            self.device.raw.destroy_buffer(record.entry.buffer, None);
        }
        if let Some(token) = record.entry.alloc {
            self.memory.free(token);
        }
    }

    pub fn get_buffer(&self, id: BufferId) -> Option<VkBufferEntry> {
        self.buffers.with(id, buffer_parts, |r| r.entry)
    }

    pub fn buffer_gpu_address(&self, id: BufferId) -> u64 {
        self.get_buffer(id).map_or(0, |e| e.gpu_va)
    }

    pub fn buffer_mapped_ptr(&self, id: BufferId) -> Option<*mut u8> {
        self.get_buffer(id).and_then(|e| e.mapped)
    }

    pub fn buffer_desc(&self, id: BufferId) -> ResourceDesc {
        self.get_buffer(id).map_or_default(|e| e.desc)
    }

    pub fn create_image(
        &self,
        pool: MemoryPool,
        desc: &ResourceDesc,
        _initial_layout: u32,
        castable_formats: &[DxgiFormat],
        _clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, castable_formats, false)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        let token = match self.memory.allocate(MemoryKind::Card, pool, req, false) {
            Ok(t) => t,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory"));
        }
        let mip_levels = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let entry = VkImageEntry {
            image,
            alloc: Some(token),
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        let id = self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)));
        self.pending_init_images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(id);
        self.has_pending_inits.store(true, Ordering::Release);
        Ok(id)
    }

    pub fn create_placed_image(
        &self,
        heap: HeapId,
        offset: u64,
        desc: &ResourceDesc,
        _initial_layout: u32,
        castable_formats: &[DxgiFormat],
        _clear_value: Option<ClearValue>,
    ) -> BackendResult<ImageId> {
        let heap_entry = self
            .memory
            .get_heap(heap)
            .ok_or(BackendError::InvalidHandle("heap"))?;
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, castable_formats, true)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        if (req.alignment > 0 && offset % req.alignment != 0)
            || offset
                .checked_add(req.size)
                .is_none_or(|end| end > heap_entry.size)
        {
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(BackendError::InvalidArgument(format!(
                "placed image offset={offset} size={} alignment={} out of bounds for heap size={}",
                req.size, req.alignment, heap_entry.size
            )));
        }
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, heap_entry.memory, offset)
        } {
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory(placed)"));
        }
        let mip_levels = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let entry = VkImageEntry {
            image,
            alloc: None,
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        Ok(self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry))))
    }

    pub fn alloc_streamed_image(
        &self,
        desc: &ResourceDesc,
        _initial_state: u32,
        may_grow: bool,
    ) -> BackendResult<(ImageId, StreamedAllocInfo)> {
        let (image, vk_format, aspect, usage, can_clear) =
            self.create_vk_image(desc, &[], false)?;
        let req = unsafe { self.device.raw.get_image_memory_requirements(image) };
        let (token, info) = match self.memory.allocate_streamed_texture(req, may_grow) {
            Ok(res) => res,
            Err(e) => {
                unsafe {
                    self.device.raw.destroy_image(image, None);
                }
                return Err(e);
            }
        };
        if let Err(e) = unsafe {
            self.device
                .raw
                .bind_image_memory(image, token.memory, token.offset)
        } {
            self.memory.free(token);
            unsafe {
                self.device.raw.destroy_image(image, None);
            }
            return Err(vk_err(e, "vkBindImageMemory(streamed)"));
        }
        let mip_levels = effective_mip_levels(desc);
        let array_layers = if desc.dimension == DIM_TEXTURE3D {
            1
        } else {
            u32::from(desc.depth_or_array_size).max(1)
        };
        let entry = VkImageEntry {
            image,
            alloc: Some(token),
            desc: *desc,
            vk_format,
            aspect,
            usage,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear,
        };
        let id = self
            .images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)));
        self.pending_init_images
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(id);
        self.has_pending_inits.store(true, Ordering::Release);
        Ok((id, info))
    }

    pub fn register_swapchain_image(
        &self,
        image: vk::Image,
        desc: ResourceDesc,
        vk_format: vk::Format,
    ) -> ImageId {
        let entry = VkImageEntry {
            image,
            alloc: None,
            desc,
            vk_format,
            aspect: vk_format_aspect(vk_format),
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            mip_levels: effective_mip_levels(&desc),
            array_layers: u32::from(desc.depth_or_array_size).max(1),
            swapchain_owned: true,
            can_clear: false,
        };
        self.images
            .insert(ImageId::from_parts, Arc::new(ImageRecord::new(entry)))
    }

    pub fn unregister_swapchain_image(&self, id: ImageId) {
        let Some(record) = self.images.remove(id, image_parts) else {
            return;
        };
        self.destroy_image_views(&record);
    }

    pub fn destroy_image(&self, id: ImageId) {
        let Some(record) = self.images.remove(id, image_parts) else {
            return;
        };
        self.destroy_image_record(&record);
    }

    pub fn get_image(&self, id: ImageId) -> Option<VkImageEntry> {
        self.images.with(id, image_parts, |r| r.entry)
    }

    pub fn image_desc(&self, id: ImageId) -> ResourceDesc {
        self.get_image(id).map_or_default(|e| e.desc)
    }
}

fn pool_label(pool: MemoryPool) -> &'static str {
    match pool {
        MemoryPool::Streamed => "buf:streamed",
        MemoryPool::Textures => "buf:textures",
        MemoryPool::Copies => "buf:copies",
        MemoryPool::FedHeap => "buf:fed_heap",
        MemoryPool::Geometry => "buf:geometry",
        MemoryPool::RayTracing => "buf:ray_tracing",
        MemoryPool::Bind => "buf:bind",
        MemoryPool::FrameGen => "buf:frame_gen",
        MemoryPool::Sharpen => "buf:sharpen",
        MemoryPool::Upload => "buf:upload",
        MemoryPool::ReadBack => "buf:readback",
        MemoryPool::Diagnostics => "buf:diagnostics",
        MemoryPool::AliasPool => "buf:alias_pool",
    }
}
