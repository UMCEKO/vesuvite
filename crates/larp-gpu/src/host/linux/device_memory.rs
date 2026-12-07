#[allow(unused_imports)]
use super::*;

impl Host {
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let info = self.backend.video_memory_info()?;
        Some([info.local_budget, info.local_usage, info.local_avail_res, info.local_cur_res])
    }

    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let info = self.backend.video_memory_info()?;
        Some([
            [info.local_budget, info.local_usage, info.local_avail_res, info.local_cur_res],
            [info.non_local_budget, info.non_local_usage, info.non_local_avail_res, info.non_local_cur_res],
        ])
    }

    pub(crate) fn log_video_memory(&self, when: &str) {
        if let Some(info) = self.backend.video_memory_info() {
            tracing::debug!(
                when,
                local_usage_mb = info.local_usage / (1 << 20),
                local_budget_mb = info.local_budget / (1 << 20),
                "host video memory"
            );
        }
    }

    pub(crate) fn upload_buffer(&self, pool: MemoryPool, size: u64) -> Option<(BufferId, *mut u8)> {
        let id = self.backend.create_buffer(MemoryKind::UploadCard, pool, size, false, false).ok()?;
        let Some(ptr) = self.backend.buffer_mapped_ptr(id) else {
            self.backend.destroy_buffer(id);
            return None;
        };
        Some((id, ptr))
    }

    pub(crate) fn card_mapped_buffer(&self, pool: MemoryPool, size: u64) -> Option<(BufferId, *mut u8)> {
        let id = self.backend.create_buffer(MemoryKind::CardMapped, pool, size, false, false).ok()?;
        let ptr = self.backend.buffer_mapped_ptr(id)?;
        Some((id, ptr))
    }

    pub(crate) fn read_back_buffer(&self, pool: MemoryPool, size: u64) -> Option<BufferId> {
        self.backend.create_buffer(MemoryKind::ReadBack, pool, size, false, false).ok()
    }

    pub(crate) fn uav_buffer(&self, pool: MemoryPool, size: u64) -> Option<BufferId> {
        self.backend.create_buffer(MemoryKind::Card, pool, size, true, false).ok()
    }

    pub(crate) fn create_heap(&self, kind: MemoryKind, pool: MemoryPool, size: u64, allow_textures: bool) -> Option<HeapId> {
        self.backend.create_heap(kind, pool, size, allow_textures).ok()
    }

    pub(crate) fn new_list(&self) -> BackendResult<HostList> {
        let cmd = self.backend.create_cmd_list(QueueKind::Graphics, true)?;
        Ok(HostList::new(cmd))
    }

    pub(crate) fn new_closed_list(&self) -> BackendResult<HostList> {
        let cmd = self.backend.create_cmd_list(QueueKind::Graphics, true)?;
        let _ = self.backend.close_cmd_list(cmd);
        Ok(HostList::new(cmd))
    }

    pub(crate) fn flush_debug_messages(&self) {
        self.backend.flush_debug_messages();
    }
}
