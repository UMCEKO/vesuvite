use larp_gpu_abi::{BufferId, ImportedRange};

use super::*;

impl MemoryManager {
    pub fn import_host(&self, _ptr: *mut u8, _len: u64) -> BackendResult<ImportedRange> {
        Err(BackendError::Unsupported(
            "VK_EXT_external_memory_host import".into(),
        ))
    }

    pub fn release_import(&self, _buffer: BufferId) {}
}
