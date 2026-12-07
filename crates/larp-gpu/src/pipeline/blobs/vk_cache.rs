#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
pub(super) const VK_CACHE_FILE: &str = "vk-pipeline-cache.bin";
#[cfg(target_os = "linux")]
pub(super) const VK_WARMED_FILE: &str = "vk-warmed-names.txt";
#[cfg(target_os = "linux")]
const MAINT8_SUFFIX: &str = "-maint8";
#[cfg(target_os = "linux")]
pub(super) static LINUX_WARMED: OnceLock<RwLock<WarmedNames>> = OnceLock::new();
#[cfg(target_os = "linux")]
pub(super) static LINUX_WARMED_DIRTY: AtomicBool = AtomicBool::new(false);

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
pub(super) fn vk_cache_file_matches(path: &Path, uuid_hex: Option<&str>) -> bool {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    if file.metadata().is_err_and(|_| true) || file.metadata().is_ok_and(|m| m.len() <= 32) {
        return false;
    }
    let mut hdr = [0u8; 32];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    if u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) != 1 {
        return false;
    }
    let expected = uuid_hex.map(|u| u.strip_suffix(MAINT8_SUFFIX).unwrap_or(u));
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
    let primary = vk_cache_path(dir, uuid_hex);
    if vk_cache_file_matches(&primary, uuid_hex) {
        return true;
    }
    let legacy_allowed = uuid_hex.is_some_and(|u| !u.ends_with(MAINT8_SUFFIX));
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
fn note_warmed(key: &str, fp: Option<[u8; 16]>) {
    let state = linux_warmed();
    let known = state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .trusted
        .get(key)
        .is_some_and(|old| fp.is_none() || *old == fp);
    if known {
        return;
    }
    if state.write().unwrap_or_else(|e| e.into_inner()).note(key, fp) {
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
    if MADE.fetch_add(1, Relaxed) & 1023 == 0 {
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
            if state.write().unwrap_or_else(|e| e.into_inner()).note(key, Some(actual)) {
                LINUX_WARMED_DIRTY.store(true, Relaxed);
            }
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
pub(super) fn flush_linux_cache() {
    if let Some(b) = crate::backend::backend() {
        b.pipeline_cache_flush();
    }
    if !LINUX_WARMED_DIRTY.swap(false, Relaxed) {
        return;
    }
    let Some(dir) = DIR.get() else { return };
    let build_hex = crate::shader_cache::build_hash_hex();
    let snapshot = WarmedNames {
        trusted: linux_warmed().read().unwrap_or_else(|e| e.into_inner()).trusted.clone(),
        candidates: HashMap::new(),
    };
    if let Err(e) = save_warmed_names_to(dir, build_hex, &snapshot) {
        LINUX_WARMED_DIRTY.store(true, Relaxed);
        tracing::warn!(error = %e, "pipeline blobs: failed to save vk-warmed-names.txt");
    }
}
