// Per-stage/compute VK_KHR_pipeline_binary disk store; ported from lobomfz/PengVIn#1370 (GPL-3).
use std::ffi::c_void;
use std::io::Write as _;

use super::*;
use crate::device::pipeline_binary::{
    CAPTURE_DATA_BIT_KHR, MAX_PIPELINE_BINARY_KEY_SIZE_KHR, PipelineBinaryCreateInfoKHR,
    PipelineBinaryDataInfoKHR, PipelineBinaryDataKHR, PipelineBinaryDevice, PipelineBinaryFns,
    PipelineBinaryHandlesInfoKHR, PipelineBinaryInfoKHR, PipelineBinaryKHR, PipelineBinaryKeyKHR,
    PipelineBinaryKeysAndDataKHR, PipelineCreateInfoKHR, ReleaseCapturedPipelineDataInfoKHR,
    STYPE_PIPELINE_BINARY_CREATE_INFO_KHR, STYPE_PIPELINE_BINARY_DATA_INFO_KHR,
    STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR, STYPE_PIPELINE_BINARY_INFO_KHR,
    STYPE_PIPELINE_CREATE_INFO_KHR, STYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR,
    describe_result, hex_lower, query_pipeline_key,
};

const KEY_LEN: usize = MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
const FILE_MAGIC: &[u8; 8] = b"LARPVKB1";
const FILE_VERSION: u32 = 1;
const ENTRY_DOMAIN: &[u8] = b"larp-vk-pbin-v1";
const VERSION_OFFSET: usize = 8;
const COUNT_OFFSET: usize = 12;
const GLOBAL_KEY_SIZE_OFFSET: usize = 16;
const GLOBAL_KEY_OFFSET: usize = 20;
const ENTRY_ID_OFFSET: usize = GLOBAL_KEY_OFFSET + KEY_LEN;
const CHECKSUM_OFFSET: usize = ENTRY_ID_OFFSET + 32;
const HEADER_LEN: usize = CHECKSUM_OFFSET + 32;
const RECORD_HEADER_LEN: usize = 4 + KEY_LEN + 8;
pub(super) const MAX_BINARIES_PER_ENTRY: usize = 64;
pub(super) const MAX_BINARY_BYTES: u64 = 512 << 20;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum StoredKind {
    Compute = 1,
    Monolithic = 2,
    PreRastLib = 3,
    FragLib = 4,
    LtoLink = 5,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CapturedBinary {
    pub key_size: u32,
    pub key: [u8; KEY_LEN],
    pub data: Vec<u8>,
}

impl CapturedBinary {
    fn vk_key(&self) -> PipelineBinaryKeyKHR {
        PipelineBinaryKeyKHR {
            key_size: self.key_size,
            key: self.key,
            ..Default::default()
        }
    }

    fn is_storable(&self) -> bool {
        (1..=KEY_LEN).contains(&(self.key_size as usize))
            && !self.data.is_empty()
            && self.data.len() as u64 <= MAX_BINARY_BYTES
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BinaryStoreStats {
    pub hits: u64,
    pub misses: u64,
    pub stores: u64,
    pub corrupt: u64,
    pub fallbacks: u64,
    pub bytes: u64,
}

pub(super) struct PipelineBinaryStore {
    root: PathBuf,
    global_key: [u8; KEY_LEN],
    global_key_size: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    stores: AtomicU64,
    corrupt: AtomicU64,
    fallbacks: AtomicU64,
    bytes: AtomicU64,
}

pub(super) fn store_root(dir: &Path, global_key: &[u8]) -> PathBuf {
    dir.join("pipeline-binaries").join(hex_lower(global_key))
}

pub(super) fn entry_path(root: &Path, entry_id: &[u8; 32]) -> PathBuf {
    let hex = hex_lower(entry_id);
    root.join(&hex[..2]).join(format!("{hex}.pbin"))
}

pub(super) fn entry_id(kind: StoredKind, pipeline_key: &[u8]) -> [u8; 32] {
    *blake3::Hasher::new()
        .update(ENTRY_DOMAIN)
        .update(&[kind as u8])
        .update(pipeline_key)
        .finalize()
        .as_bytes()
}

impl PipelineBinaryStore {
    pub(super) fn open(dir: &Path, pb: &PipelineBinaryDevice) -> io::Result<Self> {
        Self::open_with_key(dir, pb.global_key_bytes())
    }

    pub(super) fn open_with_key(dir: &Path, global_key: &[u8]) -> io::Result<Self> {
        if !(1..=KEY_LEN).contains(&global_key.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid global pipeline key size",
            ));
        }
        let root = store_root(dir, global_key);
        std::fs::create_dir_all(&root)?;
        let mut padded = [0u8; KEY_LEN];
        padded[..global_key.len()].copy_from_slice(global_key);
        Ok(Self {
            root,
            global_key: padded,
            global_key_size: global_key.len(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stores: AtomicU64::new(0),
            corrupt: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        })
    }

    pub(super) fn root(&self) -> &Path {
        &self.root
    }

    fn global_key_bytes(&self) -> &[u8] {
        &self.global_key[..self.global_key_size]
    }

    pub(super) fn entry_path(&self, entry_id: &[u8; 32]) -> PathBuf {
        entry_path(&self.root, entry_id)
    }

    pub(super) fn load(&self, entry_id: &[u8; 32]) -> Option<Vec<CapturedBinary>> {
        let path = self.entry_path(entry_id);
        let raw = match std::fs::read(&path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Err(e) => {
                self.corrupt.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(path = %path.display(), error = %e, "unreadable pipeline binary");
                return None;
            }
        };
        match decode_entry(&raw, self.global_key_bytes(), entry_id) {
            Ok(binaries) => Some(binaries),
            Err(why) => {
                self.corrupt.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(path = %path.display(), why = %why, "corrupt pipeline binary");
                None
            }
        }
    }

    pub(super) fn save(&self, entry_id: &[u8; 32], binaries: &[CapturedBinary]) -> io::Result<u64> {
        if !(1..=MAX_BINARIES_PER_ENTRY).contains(&binaries.len())
            || !binaries.iter().all(CapturedBinary::is_storable)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "pipeline binaries are not storable",
            ));
        }
        let encoded = encode_entry(self.global_key_bytes(), entry_id, binaries);
        let path = self.entry_path(entry_id);
        let shard = path.parent().unwrap_or(self.root.as_path());
        std::fs::create_dir_all(shard)?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = shard.join(format!("{}.{}.{seq}.tmp", hex_lower(entry_id), std::process::id()));
        let written = std::fs::File::create(&tmp)
            .and_then(|mut file| file.write_all(&encoded))
            .and_then(|()| std::fs::rename(&tmp, &path));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        let len = encoded.len() as u64;
        self.stores.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(len, Ordering::Relaxed);
        Ok(len)
    }

    pub(super) fn stats(&self) -> BinaryStoreStats {
        let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
        BinaryStoreStats {
            hits: n(&self.hits),
            misses: n(&self.misses),
            stores: n(&self.stores),
            corrupt: n(&self.corrupt),
            fallbacks: n(&self.fallbacks),
            bytes: n(&self.bytes),
        }
    }
}

fn read_u32(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(buf[at..at + 4].try_into().expect("4 bytes"))
}

fn read_u64(buf: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(buf[at..at + 8].try_into().expect("8 bytes"))
}

pub(super) fn encode_entry(
    global_key: &[u8],
    entry_id: &[u8; 32],
    binaries: &[CapturedBinary],
) -> Vec<u8> {
    let payload_len: usize = binaries.iter().map(|b| RECORD_HEADER_LEN + b.data.len()).sum();
    let mut padded_key = [0u8; KEY_LEN];
    let key_len = global_key.len().min(KEY_LEN);
    padded_key[..key_len].copy_from_slice(&global_key[..key_len]);
    let mut out = Vec::with_capacity(HEADER_LEN + payload_len);
    out.extend_from_slice(FILE_MAGIC);
    out.extend_from_slice(&FILE_VERSION.to_le_bytes());
    out.extend_from_slice(&(binaries.len() as u32).to_le_bytes());
    out.extend_from_slice(&(key_len as u32).to_le_bytes());
    out.extend_from_slice(&padded_key);
    out.extend_from_slice(entry_id);
    out.extend_from_slice(&[0u8; 32]);
    for b in binaries {
        out.extend_from_slice(&b.key_size.to_le_bytes());
        out.extend_from_slice(&b.key);
        out.extend_from_slice(&(b.data.len() as u64).to_le_bytes());
        out.extend_from_slice(&b.data);
    }
    let digest = blake3::hash(&out[HEADER_LEN..]);
    out[CHECKSUM_OFFSET..HEADER_LEN].copy_from_slice(digest.as_bytes());
    out
}

pub(super) fn decode_entry(
    raw: &[u8],
    global_key: &[u8],
    entry_id: &[u8; 32],
) -> Result<Vec<CapturedBinary>, &'static str> {
    if raw.len() < HEADER_LEN {
        return Err("truncated header");
    }
    if raw[..VERSION_OFFSET] != FILE_MAGIC[..] {
        return Err("bad magic");
    }
    if read_u32(raw, VERSION_OFFSET) != FILE_VERSION {
        return Err("unsupported version");
    }
    let count = read_u32(raw, COUNT_OFFSET) as usize;
    if !(1..=MAX_BINARIES_PER_ENTRY).contains(&count) {
        return Err("invalid binary count");
    }
    let key_size = read_u32(raw, GLOBAL_KEY_SIZE_OFFSET) as usize;
    if !(1..=KEY_LEN).contains(&key_size) {
        return Err("invalid global key size");
    }
    let stored_key = &raw[GLOBAL_KEY_OFFSET..ENTRY_ID_OFFSET];
    if key_size != global_key.len()
        || stored_key[..key_size] != *global_key
        || stored_key[key_size..].iter().any(|&b| b != 0)
    {
        return Err("global key mismatch");
    }
    if raw[ENTRY_ID_OFFSET..CHECKSUM_OFFSET] != entry_id[..] {
        return Err("entry id mismatch");
    }
    let payload = &raw[HEADER_LEN..];
    if blake3::hash(payload).as_bytes()[..] != raw[CHECKSUM_OFFSET..HEADER_LEN] {
        return Err("checksum mismatch");
    }
    let mut cursor = 0usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let Some(header) = payload.get(cursor..cursor + RECORD_HEADER_LEN) else {
            return Err("truncated record header");
        };
        let key_size = read_u32(header, 0);
        if !(1..=KEY_LEN).contains(&(key_size as usize)) {
            return Err("invalid key size");
        }
        let mut key = [0u8; KEY_LEN];
        key.copy_from_slice(&header[4..4 + KEY_LEN]);
        let data_len = read_u64(header, 4 + KEY_LEN);
        if data_len == 0 || data_len > MAX_BINARY_BYTES {
            return Err("invalid data length");
        }
        cursor += RECORD_HEADER_LEN;
        let data = cursor
            .checked_add(data_len as usize)
            .and_then(|end| payload.get(cursor..end))
            .ok_or("truncated record data")?;
        cursor += data.len();
        out.push(CapturedBinary {
            key_size,
            key,
            data: data.to_vec(),
        });
    }
    if cursor != payload.len() {
        return Err("trailing bytes");
    }
    Ok(out)
}

// Legacy flag bits map 1:1 onto flags2; with the struct chained the legacy flags member is ignored.
pub(super) fn capture_flags2(legacy: vk::PipelineCreateFlags) -> vk::PipelineCreateFlags2KHR {
    let base = legacy & !vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    vk::PipelineCreateFlags2KHR::from_raw(u64::from(base.as_raw()) | CAPTURE_DATA_BIT_KHR)
}

pub(super) fn strip_probe_fail(
    flags: vk::PipelineCreateFlags,
    binaries_on: bool,
) -> vk::PipelineCreateFlags {
    if binaries_on {
        flags & !vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    } else {
        flags
    }
}

struct BinaryHandleGuard<'a> {
    device: vk::Device,
    fns: &'a PipelineBinaryFns,
    handles: Vec<PipelineBinaryKHR>,
}

impl Drop for BinaryHandleGuard<'_> {
    fn drop(&mut self) {
        for &handle in &self.handles {
            if handle != PipelineBinaryKHR::NULL {
                let destroy = self.fns.destroy_pipeline_binary;
                unsafe { destroy(self.device, handle, std::ptr::null()) };
            }
        }
    }
}

struct CapturedDataGuard<'a> {
    device: vk::Device,
    fns: &'a PipelineBinaryFns,
    pipeline: vk::Pipeline,
}

impl Drop for CapturedDataGuard<'_> {
    fn drop(&mut self) {
        let info = ReleaseCapturedPipelineDataInfoKHR {
            s_type: STYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR,
            p_next: std::ptr::null(),
            pipeline: self.pipeline,
        };
        let res = unsafe {
            (self.fns.release_captured_pipeline_data)(self.device, &info, std::ptr::null())
        };
        if res != vk::Result::SUCCESS {
            tracing::debug!(result = %describe_result(res), "captured data release failed");
        }
    }
}

trait StoredInfo: Copy {
    fn create_flags(&self) -> vk::PipelineCreateFlags;
    fn set_create_flags(&mut self, flags: vk::PipelineCreateFlags);
    fn next_ptr(&self) -> *const c_void;
    fn set_next_ptr(&mut self, next: *const c_void);
    unsafe fn create_one(
        &self,
        raw: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result>;
}

fn first_pipeline(
    res: Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>,
) -> Result<vk::Pipeline, vk::Result> {
    match res {
        Ok(pipes) => pipes
            .first()
            .copied()
            .filter(|p| *p != vk::Pipeline::null())
            .ok_or(vk::Result::ERROR_UNKNOWN),
        Err((_, e)) => Err(e),
    }
}

impl StoredInfo for vk::GraphicsPipelineCreateInfo<'_> {
    fn create_flags(&self) -> vk::PipelineCreateFlags {
        self.flags
    }

    fn set_create_flags(&mut self, flags: vk::PipelineCreateFlags) {
        self.flags = flags;
    }

    fn next_ptr(&self) -> *const c_void {
        self.p_next
    }

    fn set_next_ptr(&mut self, next: *const c_void) {
        self.p_next = next;
    }

    unsafe fn create_one(
        &self,
        raw: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        first_pipeline(unsafe {
            raw.create_graphics_pipelines(cache, std::slice::from_ref(self), None)
        })
    }
}

impl StoredInfo for vk::ComputePipelineCreateInfo<'_> {
    fn create_flags(&self) -> vk::PipelineCreateFlags {
        self.flags
    }

    fn set_create_flags(&mut self, flags: vk::PipelineCreateFlags) {
        self.flags = flags;
    }

    fn next_ptr(&self) -> *const c_void {
        self.p_next
    }

    fn set_next_ptr(&mut self, next: *const c_void) {
        self.p_next = next;
    }

    unsafe fn create_one(
        &self,
        raw: &ash::Device,
        cache: vk::PipelineCache,
    ) -> Result<vk::Pipeline, vk::Result> {
        first_pipeline(unsafe {
            raw.create_compute_pipelines(cache, std::slice::from_ref(self), None)
        })
    }
}

unsafe fn import_binaries<'a>(
    device: vk::Device,
    fns: &'a PipelineBinaryFns,
    binaries: &[CapturedBinary],
) -> Result<BinaryHandleGuard<'a>, vk::Result> {
    let keys: Vec<PipelineBinaryKeyKHR> = binaries.iter().map(CapturedBinary::vk_key).collect();
    let data: Vec<PipelineBinaryDataKHR> = binaries
        .iter()
        .map(|b| PipelineBinaryDataKHR {
            data_size: b.data.len(),
            p_data: b.data.as_ptr().cast(),
        })
        .collect();
    let keys_and_data = PipelineBinaryKeysAndDataKHR {
        binary_count: binaries.len() as u32,
        p_pipeline_binary_keys: keys.as_ptr(),
        p_pipeline_binary_data: data.as_ptr(),
    };
    let info = PipelineBinaryCreateInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
        p_next: std::ptr::null(),
        p_keys_and_data_info: &keys_and_data,
        pipeline: vk::Pipeline::null(),
        p_pipeline_create_info: std::ptr::null(),
    };
    let mut guard = BinaryHandleGuard {
        device,
        fns,
        handles: vec![PipelineBinaryKHR::NULL; binaries.len()],
    };
    let mut handles_info = PipelineBinaryHandlesInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
        p_next: std::ptr::null_mut(),
        pipeline_binary_count: binaries.len() as u32,
        p_pipeline_binaries: guard.handles.as_mut_ptr(),
    };
    let res = unsafe {
        (fns.create_pipeline_binaries)(device, &info, std::ptr::null(), &mut handles_info)
    };
    if res != vk::Result::SUCCESS {
        return Err(res);
    }
    if handles_info.pipeline_binary_count as usize != binaries.len()
        || guard.handles.contains(&PipelineBinaryKHR::NULL)
    {
        return Err(vk::Result::ERROR_UNKNOWN);
    }
    Ok(guard)
}

unsafe fn create_from_binaries<I: StoredInfo>(
    raw: &ash::Device,
    fns: &PipelineBinaryFns,
    base: &I,
    binaries: &[CapturedBinary],
) -> Result<vk::Pipeline, vk::Result> {
    let handles = unsafe { import_binaries(raw.handle(), fns, binaries) }?;
    let binary_info = PipelineBinaryInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_INFO_KHR,
        p_next: base.next_ptr(),
        binary_count: handles.handles.len() as u32,
        p_pipeline_binaries: handles.handles.as_ptr(),
    };
    let mut info = *base;
    info.set_next_ptr(std::ptr::from_ref(&binary_info).cast());
    let res = unsafe { info.create_one(raw, vk::PipelineCache::null()) };
    drop(handles);
    res
}

unsafe fn read_binary(
    device: vk::Device,
    fns: &PipelineBinaryFns,
    binary: PipelineBinaryKHR,
) -> Result<CapturedBinary, String> {
    if binary == PipelineBinaryKHR::NULL {
        return Err("null pipeline binary handle".to_owned());
    }
    let info = PipelineBinaryDataInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_DATA_INFO_KHR,
        p_next: std::ptr::null(),
        pipeline_binary: binary,
    };
    let mut key = PipelineBinaryKeyKHR::default();
    let mut size = 0usize;
    let res = unsafe {
        (fns.get_pipeline_binary_data)(device, &info, &mut key, &mut size, std::ptr::null_mut())
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary size query: {}", describe_result(res)));
    }
    if size == 0 || size as u64 > MAX_BINARY_BYTES {
        return Err(format!("unsupported binary size {size}"));
    }
    let mut data = vec![0u8; size];
    let res = unsafe {
        (fns.get_pipeline_binary_data)(device, &info, &mut key, &mut size, data.as_mut_ptr().cast())
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary data read: {}", describe_result(res)));
    }
    data.truncate(size);
    let captured = CapturedBinary {
        key_size: key.key_size,
        key: key.key,
        data,
    };
    if !captured.is_storable() {
        return Err(format!(
            "invalid captured binary (key_size={}, data_len={})",
            captured.key_size,
            captured.data.len()
        ));
    }
    Ok(captured)
}

unsafe fn capture_binaries(
    device: vk::Device,
    fns: &PipelineBinaryFns,
    pipeline: vk::Pipeline,
) -> Result<Vec<CapturedBinary>, String> {
    let info = PipelineBinaryCreateInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_CREATE_INFO_KHR,
        p_next: std::ptr::null(),
        p_keys_and_data_info: std::ptr::null(),
        pipeline,
        p_pipeline_create_info: std::ptr::null(),
    };
    let mut handles_info = PipelineBinaryHandlesInfoKHR {
        s_type: STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR,
        p_next: std::ptr::null_mut(),
        pipeline_binary_count: 0,
        p_pipeline_binaries: std::ptr::null_mut(),
    };
    let res = unsafe {
        (fns.create_pipeline_binaries)(device, &info, std::ptr::null(), &mut handles_info)
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary count query: {}", describe_result(res)));
    }
    let count = handles_info.pipeline_binary_count as usize;
    if !(1..=MAX_BINARIES_PER_ENTRY).contains(&count) {
        return Err(format!("unsupported binary count {count}"));
    }
    let mut guard = BinaryHandleGuard {
        device,
        fns,
        handles: vec![PipelineBinaryKHR::NULL; count],
    };
    handles_info.p_pipeline_binaries = guard.handles.as_mut_ptr();
    let res = unsafe {
        (fns.create_pipeline_binaries)(device, &info, std::ptr::null(), &mut handles_info)
    };
    if res != vk::Result::SUCCESS {
        return Err(format!("binary capture: {}", describe_result(res)));
    }
    let created = (handles_info.pipeline_binary_count as usize).min(count);
    let mut out = Vec::with_capacity(created);
    for &binary in &guard.handles[..created] {
        out.push(unsafe { read_binary(device, fns, binary) }?);
    }
    drop(guard);
    if out.is_empty() {
        return Err("driver captured no binaries".to_owned());
    }
    Ok(out)
}

#[derive(Clone, Copy)]
pub(super) struct StoredRequest {
    pub kind: StoredKind,
    pub op: &'static str,
    pub probing: bool,
    pub acquire_slot: Option<fn() -> ComputeCompileGuard>,
}

fn compile_uncaptured<I: StoredInfo>(
    device: &VkDevice,
    req: StoredRequest,
    base: &I,
) -> BackendResult<vk::Pipeline> {
    if req.probing {
        return Err(vk_err(req.op, vk::Result::PIPELINE_COMPILE_REQUIRED));
    }
    let _slot = req.acquire_slot.map(|acquire| acquire());
    unsafe { base.create_one(&device.raw, vk::PipelineCache::null()) }
        .map_err(|e| vk_err(req.op, e))
}

fn create_stored<I: StoredInfo, L>(
    device: &VkDevice,
    store: Option<&PipelineBinaryStore>,
    req: StoredRequest,
    info: &I,
    legacy_cache: impl FnOnce() -> (L, vk::PipelineCache),
) -> BackendResult<vk::Pipeline> {
    let Some(pb) = device.pipeline_binary.as_ref() else {
        let _slot = req.acquire_slot.map(|acquire| acquire());
        let (_lease, cache) = legacy_cache();
        return unsafe { info.create_one(&device.raw, cache) }.map_err(|e| vk_err(req.op, e));
    };
    let mut base = *info;
    base.set_create_flags(
        base.create_flags() & !vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
    );
    let Some(store) = store else {
        return compile_uncaptured(device, req, &base);
    };
    let handle = device.raw.handle();
    let key_info = PipelineCreateInfoKHR {
        s_type: STYPE_PIPELINE_CREATE_INFO_KHR,
        p_next: std::ptr::from_ref(&base).cast(),
    };
    let Some((pipeline_key, key_size)) =
        (unsafe { query_pipeline_key(&pb.fns, handle, &key_info) })
    else {
        store.fallbacks.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(op = req.op, "vkGetPipelineKeyKHR failed; compiling without capture");
        return compile_uncaptured(device, req, &base);
    };
    let id = entry_id(req.kind, &pipeline_key[..key_size]);
    if let Some(binaries) = store.load(&id) {
        match unsafe { create_from_binaries(&device.raw, &pb.fns, &base, &binaries) } {
            Ok(pipeline) => {
                store.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(pipeline);
            }
            Err(e) => {
                store.fallbacks.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(
                    op = req.op,
                    kind = ?req.kind,
                    result = %describe_result(e),
                    "pipeline binary load failed; recompiling"
                );
            }
        }
    }
    if req.probing {
        return Err(vk_err(req.op, vk::Result::PIPELINE_COMPILE_REQUIRED));
    }
    let mut flags2 =
        vk::PipelineCreateFlags2CreateInfoKHR::default().flags(capture_flags2(base.create_flags()));
    flags2.p_next = base.next_ptr();
    let mut capture_info = base;
    capture_info.set_next_ptr(std::ptr::from_ref(&flags2).cast());
    let pipeline = {
        let _slot = req.acquire_slot.map(|acquire| acquire());
        unsafe { capture_info.create_one(&device.raw, vk::PipelineCache::null()) }
            .map_err(|e| vk_err(req.op, e))?
    };
    let captured = {
        let _release = CapturedDataGuard {
            device: handle,
            fns: &pb.fns,
            pipeline,
        };
        unsafe { capture_binaries(handle, &pb.fns, pipeline) }
    };
    match captured {
        Ok(binaries) => {
            if let Err(e) = store.save(&id, &binaries) {
                tracing::warn!(op = req.op, error = %e, "failed to persist pipeline binary entry");
            }
        }
        Err(why) => {
            tracing::debug!(
                op = req.op,
                kind = ?req.kind,
                why = %why,
                "pipeline binary capture failed"
            );
        }
    }
    Ok(pipeline)
}

pub(super) fn create_graphics_stored<L>(
    device: &VkDevice,
    store: Option<&PipelineBinaryStore>,
    req: StoredRequest,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
    legacy_cache: impl FnOnce() -> (L, vk::PipelineCache),
) -> BackendResult<vk::Pipeline> {
    create_stored(device, store, req, info, legacy_cache)
}

pub(super) fn create_compute_stored<L>(
    device: &VkDevice,
    store: Option<&PipelineBinaryStore>,
    req: StoredRequest,
    info: &vk::ComputePipelineCreateInfo<'_>,
    legacy_cache: impl FnOnce() -> (L, vk::PipelineCache),
) -> BackendResult<vk::Pipeline> {
    create_stored(device, store, req, info, legacy_cache)
}

impl PipelineManager {
    pub(super) fn create_graphics_binary(
        &self,
        kind: StoredKind,
        op: &'static str,
        info: &vk::GraphicsPipelineCreateInfo<'_>,
    ) -> BackendResult<vk::Pipeline> {
        let req = StoredRequest {
            kind,
            op,
            probing: probe_active(),
            acquire_slot: Some(acquire_gfx_compile_slot),
        };
        create_graphics_stored(&self.device, self.binary_store.get(), req, info, || {
            self.current_cache()
        })
    }

    pub(super) fn create_compute_binary(
        &self,
        op: &'static str,
        info: &vk::ComputePipelineCreateInfo<'_>,
    ) -> BackendResult<vk::Pipeline> {
        let req = StoredRequest {
            kind: StoredKind::Compute,
            op,
            probing: probe_active(),
            acquire_slot: Some(acquire_compute_compile_slot),
        };
        create_compute_stored(&self.device, self.binary_store.get(), req, info, || {
            self.current_cache()
        })
    }

    pub(super) fn helper_lib_flags(
        &self,
        flags: vk::PipelineCreateFlags,
    ) -> vk::PipelineCreateFlags {
        strip_probe_fail(flags, self.device.pipeline_binary.is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GLOBAL_KEY: &[u8] = &[0xab, 0xcd, 0xef, 0x01, 0x23];

    fn bin(tag: u8, key_size: u32, data: &[u8]) -> CapturedBinary {
        CapturedBinary {
            key_size,
            key: [tag; KEY_LEN],
            data: data.to_vec(),
        }
    }

    fn reseal(raw: &mut [u8]) {
        let digest = blake3::hash(&raw[HEADER_LEN..]);
        raw[CHECKSUM_OFFSET..HEADER_LEN].copy_from_slice(digest.as_bytes());
    }

    fn patch_u32(raw: &mut [u8], at: usize, value: u32) {
        raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn decode(raw: &[u8], id: &[u8; 32]) -> Result<Vec<CapturedBinary>, &'static str> {
        decode_entry(raw, GLOBAL_KEY, id)
    }

    fn scratch_dir(label: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "larp-vk-pbin-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn stored_kind_discriminants_are_stable() {
        assert_eq!(StoredKind::Compute as u8, 1);
        assert_eq!(StoredKind::Monolithic as u8, 2);
        assert_eq!(StoredKind::PreRastLib as u8, 3);
        assert_eq!(StoredKind::FragLib as u8, 4);
        assert_eq!(StoredKind::LtoLink as u8, 5);
        assert_eq!(HEADER_LEN, 116);
        assert_eq!(RECORD_HEADER_LEN, 44);
    }

    #[test]
    fn entry_ids_separate_kinds_and_pipeline_keys() {
        let key = [7u8; 20];
        let kinds = [
            StoredKind::Compute,
            StoredKind::Monolithic,
            StoredKind::PreRastLib,
            StoredKind::FragLib,
            StoredKind::LtoLink,
        ];
        let ids: Vec<[u8; 32]> = kinds.iter().map(|&k| entry_id(k, &key)).collect();
        for (i, a) in ids.iter().enumerate() {
            for b in &ids[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(entry_id(StoredKind::FragLib, &key), ids[3]);
        assert_ne!(entry_id(StoredKind::FragLib, &key[..19]), ids[3]);
        assert_ne!(entry_id(StoredKind::FragLib, &[8u8; 20]), ids[3]);
        assert_ne!(&ids[0], blake3::hash(&key).as_bytes());
    }

    #[test]
    fn paths_are_sharded_under_global_key_hex() {
        let root = store_root(Path::new("/cache"), &[0xab, 0x01, 0xff]);
        assert_eq!(root, Path::new("/cache/pipeline-binaries/ab01ff"));
        let mut id = [0x5au8; 32];
        id[0] = 0x0c;
        let hex = hex_lower(&id);
        assert!(hex.starts_with("0c5a5a"));
        assert_eq!(hex.len(), 64);
        assert_eq!(entry_path(&root, &id), root.join("0c").join(format!("{hex}.pbin")));
    }

    #[test]
    fn single_binary_roundtrip() {
        let id = entry_id(StoredKind::Compute, b"compute-key");
        let bins = vec![bin(0x11, 32, b"compute-isa")];
        let raw = encode_entry(GLOBAL_KEY, &id, &bins);
        assert_eq!(raw.len(), HEADER_LEN + RECORD_HEADER_LEN + b"compute-isa".len());
        assert_eq!(&raw[..8], b"LARPVKB1");
        assert_eq!(decode(&raw, &id), Ok(bins));
    }

    #[test]
    fn multi_binary_roundtrip_preserves_order() {
        let id = entry_id(StoredKind::Monolithic, b"gfx-key");
        let bins = vec![
            bin(0xaa, 32, b"vertex"),
            bin(0xbb, 1, &[1, 2, 3]),
            bin(0xcc, 16, b"pixel"),
        ];
        let decoded = decode(&encode_entry(GLOBAL_KEY, &id, &bins), &id).expect("decode");
        assert_eq!(decoded, bins);
        assert_eq!(decoded[1].key_size, 1);
        assert_eq!(decoded[2].data, b"pixel");
    }

    #[test]
    fn decode_rejects_header_corruption() {
        let id = entry_id(StoredKind::FragLib, b"frag-key");
        let good = encode_entry(GLOBAL_KEY, &id, &[bin(0x22, 32, b"payload")]);
        assert_eq!(decode(&good[..HEADER_LEN - 1], &id), Err("truncated header"));
        let mut raw = good.clone();
        raw[0] = b'X';
        assert_eq!(decode(&raw, &id), Err("bad magic"));
        let mut raw = good.clone();
        patch_u32(&mut raw, VERSION_OFFSET, 2);
        assert_eq!(decode(&raw, &id), Err("unsupported version"));
        assert_eq!(decode(&encode_entry(GLOBAL_KEY, &id, &[]), &id), Err("invalid binary count"));
        let too_many: Vec<CapturedBinary> = (0..65).map(|i| bin(i as u8, 32, b"x")).collect();
        assert_eq!(
            decode(&encode_entry(GLOBAL_KEY, &id, &too_many), &id),
            Err("invalid binary count")
        );
        let max: Vec<CapturedBinary> = (0..64).map(|i| bin(i as u8, 32, b"x")).collect();
        assert_eq!(decode(&encode_entry(GLOBAL_KEY, &id, &max), &id).map(|b| b.len()), Ok(64));
        for bad_size in [0, 33] {
            let mut raw = good.clone();
            patch_u32(&mut raw, GLOBAL_KEY_SIZE_OFFSET, bad_size);
            assert_eq!(decode(&raw, &id), Err("invalid global key size"));
        }
        assert_eq!(
            decode_entry(&good, &[0xab, 0xcd, 0xef, 0x01, 0x24], &id),
            Err("global key mismatch")
        );
        assert_eq!(decode_entry(&good, &GLOBAL_KEY[..4], &id), Err("global key mismatch"));
        let mut raw = good.clone();
        raw[GLOBAL_KEY_OFFSET + 31] = 1;
        assert_eq!(decode(&raw, &id), Err("global key mismatch"));
        let other_id = entry_id(StoredKind::PreRastLib, b"frag-key");
        assert_eq!(decode(&good, &other_id), Err("entry id mismatch"));
        let mut raw = good.clone();
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        assert_eq!(decode(&raw, &id), Err("checksum mismatch"));
        assert_eq!(decode(&good[..good.len() - 1], &id), Err("checksum mismatch"));
        assert!(decode(&good, &id).is_ok());
    }

    #[test]
    fn decode_rejects_record_corruption_behind_valid_checksum() {
        let id = entry_id(StoredKind::PreRastLib, b"vs-key");
        for (key_size, data, why) in [
            (0, &b"x"[..], "invalid key size"),
            (33, &b"x"[..], "invalid key size"),
            (32, &b""[..], "invalid data length"),
        ] {
            let raw = encode_entry(GLOBAL_KEY, &id, &[bin(1, key_size, data)]);
            assert_eq!(decode(&raw, &id), Err(why), "key_size={key_size}");
        }
        let good = encode_entry(GLOBAL_KEY, &id, &[bin(1, 32, b"abc"), bin(2, 32, b"defg")]);
        let mut raw = good.clone();
        raw[HEADER_LEN + 4 + KEY_LEN..HEADER_LEN + RECORD_HEADER_LEN]
            .copy_from_slice(&(MAX_BINARY_BYTES + 1).to_le_bytes());
        reseal(&mut raw);
        assert_eq!(decode(&raw, &id), Err("invalid data length"));
        let mut raw = good[..good.len() - 1].to_vec();
        reseal(&mut raw);
        assert_eq!(decode(&raw, &id), Err("truncated record data"));
        let mut raw = good.clone();
        raw.push(0);
        reseal(&mut raw);
        assert_eq!(decode(&raw, &id), Err("trailing bytes"));
        let mut raw = good.clone();
        patch_u32(&mut raw, COUNT_OFFSET, 3);
        assert_eq!(decode(&raw, &id), Err("truncated record header"));
        let mut raw = good.clone();
        patch_u32(&mut raw, COUNT_OFFSET, 1);
        assert_eq!(decode(&raw, &id), Err("trailing bytes"));
        assert_eq!(decode(&good, &id).map(|b| b.len()), Ok(2));
    }

    #[test]
    fn store_roundtrip_corrupt_fallback_and_overwrite_recovery() {
        let dir = scratch_dir("store");
        assert!(PipelineBinaryStore::open_with_key(&dir, &[]).is_err());
        assert!(PipelineBinaryStore::open_with_key(&dir, &[0u8; 33]).is_err());
        let store = PipelineBinaryStore::open_with_key(&dir, GLOBAL_KEY).expect("open store");
        let expected_root = dir.join("pipeline-binaries").join("abcdef0123");
        assert_eq!(store.root(), expected_root.as_path());
        assert!(store.root().is_dir());

        let id = entry_id(StoredKind::FragLib, b"pipeline-key");
        assert!(store.load(&id).is_none());
        assert_eq!(store.stats().misses, 1);

        let bins = vec![bin(1, 32, b"stage-a"), bin(2, 16, b"stage-b")];
        let written = store.save(&id, &bins).expect("save");
        let path = store.entry_path(&id);
        assert_eq!(path, entry_path(&expected_root, &id));
        assert_eq!(std::fs::metadata(&path).expect("entry metadata").len(), written);
        let shard: Vec<std::ffi::OsString> = std::fs::read_dir(path.parent().expect("shard"))
            .expect("read shard")
            .map(|e| e.expect("dir entry").file_name())
            .collect();
        assert_eq!(shard, vec![path.file_name().expect("file name").to_owned()]);
        assert_eq!(store.load(&id), Some(bins.clone()));

        let reopened = PipelineBinaryStore::open_with_key(&dir, GLOBAL_KEY).expect("reopen");
        assert_eq!(reopened.load(&id), Some(bins.clone()));
        let other_driver = PipelineBinaryStore::open_with_key(&dir, &[0x11; 32]).expect("other");
        assert_ne!(other_driver.root(), store.root());
        assert!(other_driver.load(&id).is_none());

        let mut raw = std::fs::read(&path).expect("read entry");
        let last = raw.len() - 1;
        raw[last] ^= 0xff;
        std::fs::write(&path, &raw).expect("corrupt entry");
        assert!(store.load(&id).is_none());
        assert_eq!(store.stats().corrupt, 1);
        std::fs::write(&path, b"LARPVKB1").expect("truncate entry");
        assert!(store.load(&id).is_none());
        assert_eq!(store.stats().corrupt, 2);

        let fresh = vec![bin(3, 8, b"recompiled")];
        store.save(&id, &fresh).expect("overwrite");
        assert_eq!(store.load(&id), Some(fresh));

        assert!(store.save(&id, &[]).is_err());
        assert!(store.save(&id, &[bin(1, 0, b"x")]).is_err());
        assert!(store.save(&id, &[bin(1, 32, b"")]).is_err());
        let stats = store.stats();
        assert_eq!(stats.stores, 2);
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.fallbacks, 0);
        assert!(stats.bytes >= written);

        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}
