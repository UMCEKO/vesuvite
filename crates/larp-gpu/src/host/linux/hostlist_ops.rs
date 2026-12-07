#[allow(unused_imports)]
use super::*;

impl HostList {
    pub(crate) fn new(list: CmdListHandle) -> Self {
        HostList {
            list,
            zones: crate::cardzones::OnList::default(),
            queries: crate::query::OnList::default(),
            id: AtomicU64::new(fresh_id()),
            last_submit: AtomicU64::new(0),
            untouched: AtomicBool::new(true),
            ends_at_write: AtomicBool::new(false),
            pass_state: AtomicBool::new(false),
            pipelines_full: AtomicBool::new(false),
            repeat: AtomicU8::new(0),
            deferred: Mutex::new(LinuxDeferred::default()),
            indirect_budget: OnceLock::new(),
            indirect_scratch: Mutex::new(LinuxIndirectScratch::default()),
            #[cfg(feature = "diagnostics")]
            barrier_marks: Mutex::new(crate::barriers::Marks::default()),
        }
    }

    pub(super) fn note_submitted(&self, fence_val: u64) {
        self.last_submit.fetch_max(fence_val, Ordering::Release);
    }

    pub(super) fn wait_submitted(&self) {
        let v = self.last_submit.load(Ordering::Acquire);
        if v > 0
            && let Some(h) = host()
            && h.reaped_fence.load(Ordering::Acquire) < v
        {
            let wt = Instant::now();
            h.wait_reaped(v);
            PROF_WAIT_RESET_NS.fetch_add(wt.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    pub(super) fn has_dump_or_probe(&self) -> bool {
        let d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        !d.dump_targets.is_empty() || !d.probe_targets.is_empty() || !d.probe_buffers.is_empty()
    }

    pub(crate) fn cmd(&self) -> CmdListHandle {
        self.list
    }

    pub(crate) fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }

    pub(crate) fn note_pipeline(&self, name: &str) {
        if self.pipelines_full.load(Ordering::Relaxed) {
            return;
        }
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.pipelines.len() >= 256 {
            self.pipelines_full.store(true, Ordering::Relaxed);
            return;
        }
        if d.pipeline_seen.contains(name) {
            return;
        }
        let interned = intern_pipeline_name(name);
        d.pipeline_seen.insert(Arc::clone(&interned));
        d.pipelines.push(interned);
        if d.pipelines.len() >= 256 {
            self.pipelines_full.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn pipeline_names(&self) -> Vec<String> {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pipelines
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    pub(crate) fn note_dump_target(&self, image: ImageId, width: u32, height: u32, format: DxgiFormat, label: String) {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.dump_targets.len() < 64 && !d.dump_targets.iter().any(|t| t.0 == image) {
            d.dump_targets.push((image, width, height, format, label));
        }
    }

    pub(crate) fn take_dump_targets(&self) -> Vec<(ImageId, u32, u32, DxgiFormat, String)> {
        std::mem::take(&mut self.deferred.lock().unwrap_or_else(|e| e.into_inner()).dump_targets)
    }

    pub(crate) fn note_probe_target(
        &self,
        image: ImageId,
        width: u32,
        height: u32,
        format: DxgiFormat,
        label: String,
    ) {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.probe_targets.push((image, width, height, format, label));
    }

    pub(crate) fn take_probe_targets(&self) -> Vec<(ImageId, u32, u32, DxgiFormat, String)> {
        std::mem::take(&mut self.deferred.lock().unwrap_or_else(|e| e.into_inner()).probe_targets)
    }

    pub(crate) fn note_probe_buffer(
        &self,
        label: String,
        addr: u64,
        size: u32,
        gpu_src: Option<(BufferId, u64)>,
        cpu_bytes: Vec<u8>,
    ) {
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.probe_buffers.push((label, addr, size, gpu_src, cpu_bytes));
    }

    pub(crate) fn take_probe_buffers(&self) -> Vec<(String, u64, u32, Option<(BufferId, u64)>, Vec<u8>)> {
        std::mem::take(&mut self.deferred.lock().unwrap_or_else(|e| e.into_inner()).probe_buffers)
    }

    pub(crate) fn open(&self) {
        self.wait_submitted();
        if let Some(b) = crate::backend::backend() {
            let _ = b.open_cmd_list(self.list);
        }
    }

    pub(crate) fn close(&self) {
        if let Some(b) = crate::backend::backend() {
            let _ = b.close_cmd_list(self.list);
        }
    }

    pub(crate) fn reset(&self) {
        self.wait_submitted();
        self.last_submit.store(0, Ordering::Relaxed);
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.zones.reset();
        self.id.store(fresh_id(), Ordering::Relaxed);
        self.untouched.store(true, Ordering::Relaxed);
        self.ends_at_write.store(false, Ordering::Relaxed);
        self.pass_state.store(false, Ordering::Relaxed);
        self.pipelines_full.store(false, Ordering::Relaxed);
        self.repeat.store(0, Ordering::Relaxed);
        self.open();
    }

    pub(crate) fn release(&self) {
        self.pipelines_full.store(false, Ordering::Relaxed);
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    pub(crate) fn scratch_kept(&self) -> u64 {
        self.indirect_scratch.lock().unwrap_or_else(|e| e.into_inner()).cap
    }

    pub(crate) fn indirect_budget_va(&self) -> Option<u64> {
        let backend = crate::backend::backend()?;
        let budget = self
            .indirect_budget
            .get_or_init(|| Some(OwnedBuffer::new(host()?.uav_buffer(MemoryPool::Bind, 64)?)))
            .as_ref()?
            .id();
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if !d.indirect_budget_zeroed {
            let zero = zero_budget_src()?;
            d.indirect_budget_zeroed = true;
            drop(d);
            self.untouched.store(false, Ordering::Relaxed);
            backend.cmd_copy_buffer_region(self.list, budget, 0, zero, 0, 64);
            backend.cmd_legacy_barriers(
                self.list,
                &[larp_gpu_abi::LegacyBarrier::BufferTransition {
                    buffer: budget,
                    before: larp_gpu_abi::ResourceState::COPY_DEST.0,
                    after: larp_gpu_abi::ResourceState::UNORDERED_ACCESS.0,
                }],
            );
        }
        Some(backend.buffer_gpu_address(budget))
    }

    pub(crate) fn indirect_slot(&self, size: u64) -> Option<(BufferId, u64)> {
        let size = size.next_multiple_of(4);
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let at = d.indirect_used;
        let end = at.checked_add(size)?;
        let mut s = self.indirect_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if s.buffer.is_none() || end > s.cap {
            let cap = end.max(4096).next_power_of_two();
            let fresh = OwnedBuffer::new(host()?.uav_buffer(MemoryPool::Bind, cap)?);
            if let Some(old) = s.buffer.replace(fresh) {
                d.held.push(Box::new(old));
            }
            s.cap = cap;
        }
        let id = s.buffer.as_ref()?.id();
        d.indirect_used = end;
        self.untouched.store(false, Ordering::Relaxed);
        Some((id, at))
    }

    pub(crate) fn untouched(&self) -> bool {
        self.untouched.load(Ordering::Relaxed)
    }

    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits = (repeat.syncs as u8) | ((repeat.again as u8) << 1) | ((repeat.worked as u8) << 2);
        self.repeat.store(bits, Ordering::Relaxed);
    }

    pub(crate) fn end_at_write(&self) {
        self.ends_at_write.store(true, Ordering::Relaxed);
    }

    pub(crate) fn ends_at_write(&self) -> bool {
        self.ends_at_write.load(Ordering::Relaxed)
    }

    pub(crate) fn uses(
        &self,
        resource: crate::object::This,
        copy: &Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> bool {
        self.untouched.store(false, Ordering::Relaxed);
        let write = (wanted & WRITE_STATES) != 0;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let key = Arc::as_ptr(copy) as usize;
        d.textures_held.entry(key).or_insert_with(|| copy.clone());
        if write {
            d.wrote.insert(resource as usize, copy.clone());
        }
        let prev = d.use_class.insert(key, write);
        prev.is_some_and(|was_write| was_write != write)
    }

    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).held.push(thing);
    }

    pub(crate) fn holds_twin(&self, twin: &Arc<crate::resource::Twin>) {
        let key = Arc::as_ptr(twin) as usize;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        d.twins_held.entry(key).or_insert_with(|| twin.clone());
    }

    pub(crate) fn hold_dyn_slot(&self, heap: usize, slot: u32) {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).dyn_slots.0.push((heap, slot));
    }

    pub(crate) fn hold_copy(&self, shadow: &Arc<crate::shadow::Shadow>) -> bool {
        let key = Arc::as_ptr(shadow) as usize;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.copies_held.contains_key(&key) {
            return false;
        }
        d.copies_held.insert(key, shadow.clone());
        true
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_copy(&self, shadow: &Arc<crate::shadow::Shadow>) -> bool {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .copies_held
            .contains_key(&(Arc::as_ptr(shadow) as usize))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(&self, _shadow: &Arc<crate::shadow::Shadow>, _at: usize, _len: usize) -> bool {
        false
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn fed_read(&self, _address: u64, _len: u64, _ask: crate::askwhy::Ask) {}

    pub(crate) fn note_open_use(&self, object: &Arc<crate::bufobj::Object>) -> bool {
        let key = Arc::as_ptr(object) as usize;
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        if d.open_objects.contains_key(&key) {
            return false;
        }
        d.open_objects.insert(key, object.clone());
        true
    }

    pub(super) fn take_open_uses(&self) -> Vec<Arc<crate::bufobj::Object>> {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .open_objects
            .drain()
            .map(|(_, o)| o)
            .collect()
    }

    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).first_uses.insert(key)
    }

    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred.lock().unwrap_or_else(|e| e.into_inner()).work.push(Box::new(work));
    }

    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize, _from: StepFrom) {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .steps
            .push(LinuxStep::Copy(dst as usize, src as usize, len));
    }

    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, _from: StepFrom) {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .steps
            .push(LinuxStep::Fill(dst as usize, src as usize, len));
    }

    pub(crate) fn defer_refresh(
        &self,
        shadow: &Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: crate::askwhy::Ask,
    ) {
        self.untouched.store(false, Ordering::Relaxed);
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let key = (Arc::as_ptr(shadow) as usize, address, len);
        if d.refreshed.insert(key) {
            d.steps.push(LinuxStep::Refresh(shadow.clone(), address, len, ask));
        }
    }

    pub(crate) fn defer_exact(
        &self,
        shadow: &Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: crate::askwhy::Ask,
    ) {
        self.untouched.store(false, Ordering::Relaxed);
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        let key = (Arc::as_ptr(shadow) as usize, address, len | (1 << 63));
        if d.refreshed.insert(key) {
            d.steps.push(LinuxStep::Exact(shadow.clone(), address, len, ask));
        }
    }

    pub(crate) fn defer_gpu_write(&self, shadow: &Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .steps
            .push(LinuxStep::GpuWrite(shadow.clone(), address, len));
    }

    pub(crate) fn defer_read_back(&self, buffer: BufferId, dst: *mut u8, layout: [usize; 3]) {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .backs
            .push((OwnedBuffer::new(buffer), dst as usize, layout));
    }

    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.untouched.store(false, Ordering::Relaxed);
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .writes
            .push((dst as usize, what, bytes));
    }

    pub(crate) fn wrote(&self) -> Vec<(usize, Arc<crate::resource::HostTexture>)> {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .wrote
            .iter()
            .map(|(&k, c)| (k, c.clone()))
            .collect()
    }

    pub(crate) fn record_behind(&self, record: impl FnOnce(CmdListHandle)) -> Option<CmdListHandle> {
        let backend = crate::backend::backend()?;
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).ok()?;
        record(cmd);
        let _ = backend.close_cmd_list(cmd);
        Some(cmd)
    }

    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .texture_backs
            .extend(backs);
    }

    pub(crate) fn note_readback(&self, shadow: &Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        let mut d = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
        match d.readbacks.iter_mut().find(|writes| Arc::ptr_eq(&writes.shadow, shadow)) {
            Some(writes) => writes.insert(address, end),
            None => d.readbacks.push(crate::copyback::readbacks::Writes {
                shadow: shadow.clone(),
                ranges: vec![(address, end)],
            }),
        }
    }

    pub(crate) fn readback_writes(&self) -> Vec<crate::copyback::readbacks::Writes> {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .readbacks
            .clone()
    }

    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        self.deferred
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .readback_backs
            .extend(backs);
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_for_test(&self) {
        let backs = std::mem::take(
            &mut self
                .deferred
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .readback_backs,
        );
        if !backs.is_empty() {
            crate::copyback::readbacks::land(backs);
        }
    }
}
