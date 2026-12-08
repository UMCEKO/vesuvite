#[allow(unused_imports)]
use super::*;
#[cfg(target_os = "linux")]
use larp_gpu_abi::backend::PipelineCacheFlush;

#[cfg(target_os = "linux")]
pub(super) const VK_CACHE_FILE: &str = "vk-pipeline-cache.bin";
#[cfg(target_os = "linux")]
pub(super) const VK_WARMED_FILE: &str = "vk-warmed-names.txt";
#[cfg(target_os = "linux")]
// Outermost suffix first; stripped repeatedly until none matches.
const MODE_SUFFIXES: [&str; 4] = ["-descbuf", "-maint8", "-drv", "-pbin"];
#[cfg(target_os = "linux")]
pub(super) static LINUX_WARMED: OnceLock<RwLock<WarmedNames>> = OnceLock::new();
#[cfg(target_os = "linux")]
pub(super) static LINUX_WARMED_DIRTY: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
static LINUX_UNFLUSHED: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

#[cfg(target_os = "linux")]
static FLUSH_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
fn linux_unflushed() -> &'static Mutex<HashMap<String, u64>> {
    LINUX_UNFLUSHED.get_or_init(Default::default)
}

#[cfg(target_os = "linux")]
pub(super) fn unflushed() -> std::sync::MutexGuard<'static, HashMap<String, u64>> {
    linux_unflushed().lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(target_os = "linux")]
fn current_cache_epoch() -> u64 {
    crate::backend::backend().map_or(0, |b| b.pipeline_cache_epoch())
}

#[cfg(target_os = "linux")]
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct WarmedNames {
    pub(super) trusted: HashMap<String, Option<[u8; 16]>>,
    pub(super) candidates: HashMap<String, [u8; 16]>,
}

#[cfg(target_os = "linux")]
pub(super) fn fp_hex(fp: &[u8; 16]) -> String {
    use std::fmt::Write as _;
    fp.iter().fold(String::with_capacity(32), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

#[cfg(target_os = "linux")]
fn parse_fp(hex: &str) -> Option<[u8; 16]> {
    if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut fp = [0u8; 16];
    for (i, byte) in fp.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(fp)
}

#[cfg(target_os = "linux")]
impl WarmedNames {
    pub(super) fn is_empty(&self) -> bool {
        self.trusted.is_empty() && self.candidates.is_empty()
    }

    pub(super) fn parse(text: &str, expected_build: &str) -> Option<Self> {
        let mut lines = text.lines();
        let same_build = lines.next()?.trim().strip_prefix("#build=") == Some(expected_build);
        let mut names = Self::default();
        for line in lines.map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            let (key, fp) = match line.split_once('\t') {
                Some((key, fp)) => (key.trim(), parse_fp(fp.trim())),
                None => (line, None),
            };
            if key.is_empty() {
                continue;
            }
            if same_build {
                names.trusted.insert(key.to_owned(), fp);
            } else if let Some(fp) = fp {
                names.candidates.insert(key.to_owned(), fp);
            }
        }
        Some(names)
    }

    pub(super) fn render(&self, build_hex: &str) -> String {
        let mut keys: Vec<&String> = self.trusted.keys().collect();
        keys.sort_unstable();
        let mut out = format!("#build={build_hex}\n#v=2\n");
        for key in keys {
            out.push_str(key);
            if let Some(fp) = self.trusted[key] {
                out.push('\t');
                out.push_str(&fp_hex(&fp));
            }
            out.push('\n');
        }
        out
    }

    pub(super) fn note(&mut self, key: &str, fp: Option<[u8; 16]>) -> bool {
        self.candidates.remove(key);
        match self.trusted.get_mut(key) {
            Some(old) if fp.is_some() && *old != fp => {
                *old = fp;
                true
            }
            Some(_) => false,
            None => {
                self.trusted.insert(key.to_owned(), fp);
                true
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn vk_cache_uuid_hex() -> Option<String> {
    crate::backend::backend().and_then(|b| b.pipeline_cache_uuid_hex())
}

#[cfg(target_os = "linux")]
pub(super) fn vk_cache_path(dir: &Path, uuid_hex: Option<&str>) -> PathBuf {
    match uuid_hex {
        Some(u) if !u.is_empty() => dir.join(format!("vk-pipeline-cache-{u}.bin")),
        _ => dir.join(VK_CACHE_FILE),
    }
}

#[cfg(target_os = "linux")]
pub(super) fn vk_warmed_path(dir: &Path, uuid_hex: Option<&str>) -> PathBuf {
    match uuid_hex {
        Some(u) if !u.is_empty() => dir.join(format!("vk-warmed-names-{u}.txt")),
        _ => dir.join(VK_WARMED_FILE),
    }
}

#[cfg(target_os = "linux")]
pub(super) fn strip_mode_suffixes(mut u: &str) -> &str {
    while let Some(stripped) = MODE_SUFFIXES.iter().find_map(|s| u.strip_suffix(s)) {
        u = stripped;
    }
    u
}

#[cfg(target_os = "linux")]
pub(super) fn vk_cache_file_matches(path: &Path, uuid_hex: Option<&str>) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    if !file.metadata().is_ok_and(|m| m.len() > 32) {
        return false;
    }
    let mut hdr = [0u8; 32];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    if u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) != 1 {
        return false;
    }
    let expected = uuid_hex.map(strip_mode_suffixes);
    if let Some(expected) = expected.filter(|s| s.len() == 32) {
        let mut got = String::with_capacity(32);
        for &b in &hdr[16..32] {
            use std::fmt::Write as _;
            let _ = write!(got, "{b:02x}");
        }
        return got == expected;
    }
    true
}

#[cfg(target_os = "linux")]
pub(super) fn vk_cache_valid_for(dir: &Path, uuid_hex: Option<&str>) -> bool {
    if uuid_hex.is_some_and(|u| u.ends_with("-drv") || u.ends_with("-pbin")) {
        return true;
    }
    let primary = vk_cache_path(dir, uuid_hex);
    if vk_cache_file_matches(&primary, uuid_hex) {
        return true;
    }
    let legacy_allowed = uuid_hex.is_some_and(|u| u == strip_mode_suffixes(u));
    legacy_allowed && vk_cache_file_matches(&dir.join(VK_CACHE_FILE), uuid_hex)
}

#[cfg(target_os = "linux")]
pub(super) fn load_warmed_names_from_uuid(dir: &Path, expected_build: &str, uuid_hex: Option<&str>) -> WarmedNames {
    let path = vk_warmed_path(dir, uuid_hex);
    if !vk_cache_valid_for(dir, uuid_hex) {
        let _ = std::fs::remove_file(&path);
        return WarmedNames::default();
    }
    let Ok(text) = std::fs::read_to_string(&path) else {
        return WarmedNames::default();
    };
    WarmedNames::parse(&text, expected_build).unwrap_or_else(|| {
        let _ = std::fs::remove_file(&path);
        WarmedNames::default()
    })
}

#[cfg(target_os = "linux")]
pub(super) fn load_warmed_names_from(dir: &Path, expected_build: &str) -> WarmedNames {
    load_warmed_names_from_uuid(dir, expected_build, vk_cache_uuid_hex().as_deref())
}

#[cfg(target_os = "linux")]
pub(super) fn save_warmed_names_to_uuid(dir: &Path, build_hex: &str, names: &WarmedNames, uuid_hex: Option<&str>) -> std::io::Result<()> {
    use std::io::Write;
    let path = vk_warmed_path(dir, uuid_hex);
    if !vk_cache_valid_for(dir, uuid_hex) {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!("vk-warmed-names.{}.tmp", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        writer.write_all(names.render(build_hex).as_bytes())?;
        writer.flush()?;
        drop(writer);
        std::fs::rename(&tmp, &path)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[cfg(target_os = "linux")]
pub(super) fn save_warmed_names_to(dir: &Path, build_hex: &str, names: &WarmedNames) -> std::io::Result<()> {
    save_warmed_names_to_uuid(dir, build_hex, names, vk_cache_uuid_hex().as_deref())
}

#[cfg(target_os = "linux")]
pub(super) fn linux_warmed() -> &'static RwLock<WarmedNames> {
    LINUX_WARMED.get_or_init(|| {
        let build_hex = crate::shader_cache::build_hash_hex();
        RwLock::new(DIR.get().map_or_else(WarmedNames::default, |d| load_warmed_names_from(d, build_hex)))
    })
}

#[cfg(target_os = "linux")]
pub(super) fn linux_on_disk(name: &str) -> bool {
    linux_warmed().read().unwrap_or_else(|e| e.into_inner()).trusted.contains_key(name)
}

#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn linux_key_warmed(key: &str) -> bool {
    linux_on_disk(key)
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_count_passed_over() {
    PASSED_OVER.fetch_add(1, Relaxed);
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_note_warmed(name: &str) {
    note_warmed(name, None);
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_invalidate_warmed(key: &str) {
    let mut names = linux_warmed().write().unwrap_or_else(|e| e.into_inner());
    names.trusted.remove(key);
    names.candidates.remove(key);
    unflushed().remove(key);
}

#[cfg(target_os = "linux")]
fn note_warmed(key: &str, fp: Option<[u8; 16]>) {
    note_key_warmed_in(linux_warmed(), key, fp);
}

#[cfg(target_os = "linux")]
pub(super) fn note_key_warmed_in(state: &RwLock<WarmedNames>, key: &str, fp: Option<[u8; 16]>) {
    let known = state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .trusted
        .get(key)
        .is_some_and(|old| fp.is_none() || *old == fp);
    if known {
        return;
    }
    note_tagged(state, key, fp, current_cache_epoch());
}

#[cfg(target_os = "linux")]
fn note_tagged(state: &RwLock<WarmedNames>, key: &str, fp: Option<[u8; 16]>, epoch: u64) {
    let mut names = state.write().unwrap_or_else(|e| e.into_inner());
    if names.note(key, fp) {
        unflushed().insert(key.to_owned(), epoch);
        LINUX_WARMED_DIRTY.store(true, Relaxed);
    }
}

#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn linux_note_key_warmed(key: &str) {
    linux_note_key_warmed_fp(key, None);
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_note_key_warmed_fp(key: &str, fp: Option<[u8; 16]>) {
    note_warmed(key, fp);
    if NOTED.fetch_add(1, Relaxed) & 1023 == 0 {
        save_soon();
    }
}

#[cfg(target_os = "linux")]
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WarmCheck {
    Trusted,
    Verified,
    Compile,
}

#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn linux_warm_check(key: &str, fp: impl FnOnce() -> Option<[u8; 16]>) -> WarmCheck {
    let state = linux_warmed();
    let expected = {
        let names = state.read().unwrap_or_else(|e| e.into_inner());
        if names.trusted.contains_key(key) {
            return WarmCheck::Trusted;
        }
        names.candidates.get(key).copied()
    };
    let Some(expected) = expected else { return WarmCheck::Compile };
    match fp() {
        Some(actual) if actual == expected => {
            note_tagged(state, key, Some(actual), 0);
            WarmCheck::Verified
        }
        _ => WarmCheck::Compile,
    }
}

#[allow(dead_code)]
pub(crate) struct CompileScopeGuard(larp_gpu_abi::pipeline::CompileScope);

impl CompileScopeGuard {
    #[allow(dead_code)]
    pub(crate) fn new(scope: larp_gpu_abi::pipeline::CompileScope) -> Self {
        let prev = crate::backend::backend().map_or_else(Default::default, |b| b.set_compile_scope(scope));
        Self(prev)
    }
}

impl Drop for CompileScopeGuard {
    fn drop(&mut self) {
        if let Some(b) = crate::backend::backend() {
            b.set_compile_scope(self.0);
        }
    }
}

#[cfg(target_os = "linux")]
static NOTED: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
static PROBE_HITS: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
static PROBE_MISSES: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn linux_count_warm_compiled() {
    MADE.fetch_add(1, Relaxed);
    save_soon();
}

#[cfg(target_os = "linux")]
#[allow(dead_code)]
pub(crate) fn linux_probe_counts() -> (u64, u64) {
    (PROBE_HITS.load(Relaxed), PROBE_MISSES.load(Relaxed))
}

#[cfg(target_os = "linux")]
thread_local! {
    static PROBING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(target_os = "linux")]
pub(crate) enum Probe<T> {
    Hit(T),
    Miss,
    Unsupported,
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_probing() -> bool {
    PROBING.with(std::cell::Cell::get)
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_probe<T>(f: impl FnOnce() -> Option<T>) -> Probe<T> {
    struct Guard {
        backend: &'static dyn larp_gpu_abi::HostBackend,
        prev_backend: bool,
        prev_tls: bool,
        prev_warming: (bool, bool),
    }
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = self.backend.set_compile_probe(self.prev_backend);
            PROBING.with(|p| p.set(self.prev_tls));
            WARMING.set(self.prev_warming);
        }
    }
    let Some(backend) = crate::backend::backend() else {
        return Probe::Unsupported;
    };
    let Some(prev_backend) = backend.set_compile_probe(true) else {
        return Probe::Unsupported;
    };
    let prev_tls = PROBING.with(|p| p.replace(true));
    let prev_warming = WARMING.get();
    WARMING.set((false, false));
    let _guard = Guard { backend, prev_backend, prev_tls, prev_warming };
    match f() {
        Some(v) => {
            PROBE_HITS.fetch_add(1, Relaxed);
            Probe::Hit(v)
        }
        None => {
            PROBE_MISSES.fetch_add(1, Relaxed);
            Probe::Miss
        }
    }
}

#[cfg(target_os = "linux")]
static LAST_FLUSH_MS: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
pub(super) fn last_flush_ms() -> u64 {
    LAST_FLUSH_MS.load(Relaxed)
}

#[cfg(target_os = "linux")]
fn flushed_bound(flushed: PipelineCacheFlush) -> u64 {
    match flushed {
        PipelineCacheFlush::Complete => u64::MAX,
        PipelineCacheFlush::Partial { flushed_before_epoch } => flushed_before_epoch,
        PipelineCacheFlush::Skipped => 0,
    }
}

#[cfg(target_os = "linux")]
fn persistable(mut names: WarmedNames, tags: &HashMap<String, u64>, bound: u64) -> (WarmedNames, Vec<(String, u64)>) {
    let mut confirmed = Vec::new();
    names.trusted.retain(|key, _| match tags.get(key) {
        Some(&tag) if tag >= bound => false,
        Some(&tag) => {
            confirmed.push((key.clone(), tag));
            true
        }
        None => true,
    });
    (names, confirmed)
}

#[cfg(target_os = "linux")]
fn confirm_flushed(pending: &Mutex<HashMap<String, u64>>, dirty: &AtomicBool, confirmed: &[(String, u64)]) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    for (key, tag) in confirmed {
        if pending.get(key) == Some(tag) {
            pending.remove(key);
        }
    }
    dirty.store(!pending.is_empty(), Relaxed);
}

#[cfg(target_os = "linux")]
pub(super) struct FlushState<'a> {
    pub(super) lock: &'a Mutex<()>,
    pub(super) warmed: &'a RwLock<WarmedNames>,
    pub(super) pending: &'a Mutex<HashMap<String, u64>>,
    pub(super) dirty: &'a AtomicBool,
}

#[cfg(target_os = "linux")]
pub(super) fn flush_linux_cache_with<F, S>(
    state: &FlushState<'_>,
    final_: bool,
    dir: Option<&Path>,
    flush_backend: F,
    save_names: S,
) -> PipelineCacheFlush
where
    F: FnOnce(bool) -> PipelineCacheFlush,
    S: FnOnce(&Path, &str, &WarmedNames) -> std::io::Result<()>,
{
    let _guard = if final_ {
        state.lock.lock().unwrap_or_else(|e| e.into_inner())
    } else {
        match state.lock.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return PipelineCacheFlush::Skipped,
        }
    };
    let (snapshot, tags) = {
        let names = state.warmed.read().unwrap_or_else(|e| e.into_inner());
        let tags = state.pending.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let snapshot = WarmedNames {
            trusted: names.trusted.clone(),
            candidates: HashMap::new(),
        };
        (snapshot, tags)
    };
    let began = Instant::now();
    let flushed = flush_backend(final_);
    if flushed == PipelineCacheFlush::Skipped {
        return flushed;
    }
    LAST_FLUSH_MS.store(began.elapsed().as_millis() as u64, Relaxed);
    let Some(dir) = dir else {
        return PipelineCacheFlush::Skipped;
    };
    let (safe, confirmed) = persistable(snapshot, &tags, flushed_bound(flushed));
    if confirmed.is_empty() {
        return flushed;
    }
    let build_hex = crate::shader_cache::build_hash_hex();
    match save_names(dir, build_hex, &safe) {
        Ok(()) => {
            confirm_flushed(state.pending, state.dirty, &confirmed);
            flushed
        }
        Err(e) => {
            tracing::warn!(error = %e, "pipeline blobs: failed to save vk-warmed-names.txt");
            PipelineCacheFlush::Skipped
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn flush_linux_cache(final_: bool) -> PipelineCacheFlush {
    let Some(b) = crate::backend::backend() else {
        return PipelineCacheFlush::Skipped;
    };
    if final_ {
        let (hits, misses) = (PROBE_HITS.load(Relaxed), PROBE_MISSES.load(Relaxed));
        if hits + misses > 0 {
            tracing::info!(hits, misses, "pipeline blobs: driver cache probe");
        }
    }
    let state = FlushState {
        lock: &FLUSH_LOCK,
        warmed: linux_warmed(),
        pending: linux_unflushed(),
        dirty: &LINUX_WARMED_DIRTY,
    };
    flush_linux_cache_with(
        &state,
        final_,
        DIR.get().map(PathBuf::as_path),
        |is_final| {
            if is_final {
                b.pipeline_cache_flush_final()
            } else {
                b.pipeline_cache_flush_opportunistic()
            }
        },
        |dir, build_hex, names| {
            let uuid = vk_cache_uuid_hex();
            if !vk_cache_valid_for(dir, uuid.as_deref()) {
                let _ = std::fs::remove_file(vk_warmed_path(dir, uuid.as_deref()));
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "pipeline cache missing or mismatched",
                ));
            }
            save_warmed_names_to_uuid(dir, build_hex, names, uuid.as_deref())
        },
    )
}

#[cfg(all(test, target_os = "linux"))]
mod epoch_tests {
    use super::*;

    fn names(keys: &[&str]) -> WarmedNames {
        WarmedNames {
            trusted: keys.iter().map(|k| ((*k).to_owned(), None)).collect(),
            candidates: HashMap::new(),
        }
    }

    fn tags(pairs: &[(&str, u64)]) -> HashMap<String, u64> {
        pairs.iter().map(|(k, t)| ((*k).to_owned(), *t)).collect()
    }

    fn sorted_keys(names: &WarmedNames) -> Vec<&str> {
        let mut keys: Vec<&str> = names.trusted.keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn partial_persists_only_names_before_the_epoch() {
        let tags = tags(&[("old", 1), ("busy", 2), ("late", 3)]);
        let (safe, confirmed) = persistable(names(&["disk", "old", "busy", "late"]), &tags, 2);
        assert_eq!(sorted_keys(&safe), vec!["disk", "old"]);
        assert_eq!(confirmed, vec![("old".to_owned(), 1)]);
    }

    #[test]
    fn complete_persists_every_name() {
        let tags = tags(&[("a", 1), ("b", 7)]);
        let (safe, confirmed) = persistable(names(&["disk", "a", "b"]), &tags, flushed_bound(PipelineCacheFlush::Complete));
        assert_eq!(sorted_keys(&safe), vec!["a", "b", "disk"]);
        assert_eq!(confirmed.len(), 2);
    }

    #[test]
    fn partial_with_nothing_before_the_epoch_confirms_nothing() {
        let tags = tags(&[("a", 4)]);
        let (safe, confirmed) = persistable(names(&["disk", "a"]), &tags, 4);
        assert_eq!(sorted_keys(&safe), vec!["disk"]);
        assert!(confirmed.is_empty());
    }

    #[test]
    fn confirm_keeps_names_renoted_since_the_snapshot() {
        let (stale, renoted, held) = ("epoch_stale_key", "epoch_renoted_key", "epoch_held_key");
        {
            let mut pending = unflushed();
            pending.insert(stale.to_owned(), 1);
            pending.insert(renoted.to_owned(), 5);
            pending.insert(held.to_owned(), 9);
        }
        confirm_flushed(linux_unflushed(), &LINUX_WARMED_DIRTY, &[(stale.to_owned(), 1), (renoted.to_owned(), 1)]);
        let pending = unflushed();
        assert!(!pending.contains_key(stale));
        assert_eq!(pending.get(renoted), Some(&5));
        assert_eq!(pending.get(held), Some(&9));
        assert!(LINUX_WARMED_DIRTY.load(Relaxed));
    }
}
