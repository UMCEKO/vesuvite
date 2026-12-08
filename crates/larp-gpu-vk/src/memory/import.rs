use larp_gpu_abi::{BufferId, ImportedRange};

use super::*;
use crate::resource::ResourceStore;

impl MemoryManager {
    pub fn import_host(
        &self,
        _resources: &ResourceStore,
        _ptr: *mut u8,
        _len: u64,
    ) -> BackendResult<ImportedRange> {
        Err(BackendError::Unsupported(
            "VK_EXT_external_memory_host import".into(),
        ))
    }

    pub fn release_import(&self, _resources: &ResourceStore, _buffer: BufferId) {}
}
