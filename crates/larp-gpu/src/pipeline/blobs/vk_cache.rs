#[allow(unused_imports)]
use super::*;

#[cfg(target_os = "linux")]
pub(super) const VK_CACHE_FILE: &str = "vk-pipeline-cache.bin";
#[cfg(target_os = "linux")]
pub(super) const VK_WARMED_FILE: &str = "vk-warmed-names.txt";
#[cfg(target_os = "linux")]
pub(super) static LINUX_WARMED: OnceLock<RwLock<HashSet<String>>> = OnceLock::new();
#[cfg(target_os = "linux")]
pub(super) static LINUX_WARMED_DIRTY: AtomicBool = AtomicBool::new(false);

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
    if let Some(expected) = uuid_hex.filter(|s| s.len() == 32) {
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
    uuid_hex.is_some() && vk_cache_file_matches(&dir.join(VK_CACHE_FILE), uuid_hex)
}

#[cfg(target_os = "linux")]
pub(super) fn load_warmed_names_from_uuid(dir: &Path, expected_build: &str, uuid_hex: Option<&str>) -> HashSet<String> {
    let path = vk_warmed_path(dir, uuid_hex);
    if !vk_cache_valid_for(dir, uuid_hex) {
        let _ = std::fs::remove_file(&path);
        return HashSet::new();
    }
    let Ok(text) = std::fs::read_to_string(&path) else {
        return HashSet::new();
    };
    let mut lines = text.lines();
    let Some(first) = lines.next() else {
        let _ = std::fs::remove_file(&path);
        return HashSet::new();
    };
    if first.trim().strip_prefix("#build=") != Some(expected_build) {
        let _ = std::fs::remove_file(&path);
        return HashSet::new();
    }
    lines.map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
}

#[cfg(target_os = "linux")]
pub(super) fn load_warmed_names_from(dir: &Path, expected_build: &str) -> HashSet<String> {
    load_warmed_names_from_uuid(dir, expected_build, vk_cache_uuid_hex().as_deref())
}

#[cfg(target_os = "linux")]
pub(super) fn save_warmed_names_to_uuid(dir: &Path, build_hex: &str, names: &HashSet<String>, uuid_hex: Option<&str>) -> std::io::Result<()> {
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
        writer.write_all(b"#build=")?;
        writer.write_all(build_hex.as_bytes())?;
        writer.write_all(b"\n")?;
        for name in names {
            writer.write_all(name.as_bytes())?;
            writer.write_all(b"\n")?;
        }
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
pub(super) fn save_warmed_names_to(dir: &Path, build_hex: &str, names: &HashSet<String>) -> std::io::Result<()> {
    save_warmed_names_to_uuid(dir, build_hex, names, vk_cache_uuid_hex().as_deref())
}

#[cfg(target_os = "linux")]
pub(super) fn linux_warmed() -> &'static RwLock<HashSet<String>> {
    LINUX_WARMED.get_or_init(|| {
        let build_hex = crate::shader_cache::build_hash_hex();
        RwLock::new(DIR.get().map_or_else(HashSet::new, |d| load_warmed_names_from(d, build_hex)))
    })
}

#[cfg(target_os = "linux")]
pub(super) fn linux_on_disk(name: &str) -> bool {
    linux_warmed().read().unwrap_or_else(|e| e.into_inner()).contains(name)
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_key_warmed(key: &str) -> bool {
    linux_on_disk(key)
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_count_passed_over() {
    PASSED_OVER.fetch_add(1, Relaxed);
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_note_warmed(name: &str) {
    let set = linux_warmed();
    if set.read().unwrap_or_else(|e| e.into_inner()).contains(name) {
        return;
    }
    if set.write().unwrap_or_else(|e| e.into_inner()).insert(name.to_owned()) {
        LINUX_WARMED_DIRTY.store(true, Relaxed);
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn linux_note_key_warmed(key: &str) {
    linux_note_warmed(key);
    if MADE.fetch_add(1, Relaxed) & 1023 == 0 {
        save_soon();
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
    let snapshot: HashSet<String> = linux_warmed().read().unwrap_or_else(|e| e.into_inner()).clone();
    if let Err(e) = save_warmed_names_to(dir, build_hex, &snapshot) {
        LINUX_WARMED_DIRTY.store(true, Relaxed);
        tracing::warn!(error = %e, "pipeline blobs: failed to save vk-warmed-names.txt");
    }
}
