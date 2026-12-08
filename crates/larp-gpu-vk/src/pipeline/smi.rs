use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct SmiId {
    pub(super) bytes: [u8; vk::MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT],
    pub(super) len: u32,
}

type SmiEntry = Option<(SmiId, Option<u32>)>;

pub(super) struct SmiCache {
    map: RwLock<FxHashMap<u64, SmiEntry>>,
}

impl SmiCache {
    pub(super) fn new() -> Self {
        Self {
            map: RwLock::new(FxHashMap::default()),
        }
    }

    pub(super) fn get_or_compute(&self, hash: u64, f: impl FnOnce() -> SmiEntry) -> SmiEntry {
        if let Some(v) = self.map.read().unwrap_or_else(|e| e.into_inner()).get(&hash) {
            return *v;
        }
        let computed = f();
        *self
            .map
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(hash)
            .or_insert(computed)
    }

    pub(super) fn len(&self) -> usize {
        self.map.read().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl PipelineManager {
    pub(super) fn smi_compute_lookup(&self, cs: &ShaderBytecode) -> SmiEntry {
        let ext = self.device.ext_smi.as_ref()?;
        if !probe_active() {
            return None;
        }
        self.smi.get_or_compute(cs.hash, || {
            let words = spirv_words(cs).ok()?;
            let wg_x = spirv_workgroup_size_x(&words);
            let sm_ci = vk::ShaderModuleCreateInfo::default().code(&words);
            let mut raw_id = vk::ShaderModuleIdentifierEXT::default();
            unsafe {
                (ext.fp().get_shader_module_create_info_identifier_ext)(
                    self.device.raw.handle(),
                    &sm_ci,
                    &mut raw_id,
                );
            }
            let len = raw_id.identifier_size;
            if len == 0 || (len as usize) > vk::MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT {
                return None;
            }
            Some((
                SmiId {
                    bytes: raw_id.identifier,
                    len,
                },
                wg_x,
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn id(tag: u8, len: u32) -> SmiId {
        let mut bytes = [0u8; vk::MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT];
        bytes[0] = tag;
        SmiId { bytes, len }
    }

    #[test]
    fn get_or_compute_memoizes_positive_result() {
        let cache = SmiCache::new();
        let calls = Cell::new(0u32);
        let compute = || {
            calls.set(calls.get() + 1);
            Some((id(7, 32), Some(64)))
        };
        let first = cache.get_or_compute(0xAB, compute).expect("positive entry");
        let second = cache
            .get_or_compute(0xAB, || panic!("closure must not rerun"))
            .expect("cached entry");
        assert_eq!(calls.get(), 1);
        assert_eq!(first.0.bytes, second.0.bytes);
        assert_eq!(first.0.len, 32);
        assert_eq!(second.0.len, 32);
        assert_eq!(first.1, Some(64));
        assert_eq!(second.1, Some(64));
    }

    #[test]
    fn get_or_compute_caches_negative_result() {
        let cache = SmiCache::new();
        let calls = Cell::new(0u32);
        let first = cache.get_or_compute(0xCD, || {
            calls.set(calls.get() + 1);
            None
        });
        let second = cache.get_or_compute(0xCD, || {
            calls.set(calls.get() + 1);
            Some((id(1, 16), None))
        });
        assert!(first.is_none());
        assert!(second.is_none());
        assert_eq!(calls.get(), 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn get_or_compute_separates_distinct_hashes_and_tracks_len() {
        let cache = SmiCache::new();
        assert_eq!(cache.len(), 0);
        let a = cache.get_or_compute(1, || Some((id(1, 16), Some(8)))).unwrap();
        let b = cache.get_or_compute(2, || Some((id(2, 32), None))).unwrap();
        let c = cache.get_or_compute(3, || None);
        assert_eq!(cache.len(), 3);
        assert_eq!((a.0.bytes[0], a.0.len, a.1), (1, 16, Some(8)));
        assert_eq!((b.0.bytes[0], b.0.len, b.1), (2, 32, None));
        assert!(c.is_none());
        let a_again = cache.get_or_compute(1, || panic!("cached")).unwrap();
        assert_eq!(a_again.0.bytes[0], 1);
        assert_eq!(cache.len(), 3);
    }
}
