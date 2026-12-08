use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};

use crate::Converter;

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    pub fn new(converter: &dyn Converter, input: &[u8]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(converter.id().as_bytes());
        h.update(&[0]);
        h.update(&converter.version().to_le_bytes());
        h.update(input);
        CacheKey(h.finalize())
    }

    pub fn of_parts(id: &str, version: u32, parts: &[&[u8]]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(id.as_bytes());
        h.update(&[0]);
        h.update(&version.to_le_bytes());
        for part in parts {
            h.update(part);
        }
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
    journal: Arc<OnceLock<Journal>>,
}

impl Cache {
    /// Opens (creating) a cache at `root`, journaling this executable's keys and collecting stale entries in the background unless `LARP_SHADER_CACHE_GC=0`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let cache = Self::open_deferred(root)?;
        match exe_id() {
            Ok(id) => cache.bind_generation(&id),
            Err(e) => {
                tracing::debug!(error = %e, "cache: no executable identity, journal and collection off")
            }
        }
        Ok(cache)
    }

    /// Opens (creating) a cache at `root` with no generation yet: nothing is journaled or collected until [`Self::bind_generation`].
    pub fn open_deferred(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache {
            root,
            journal: Arc::default(),
        })
    }

    /// Journals this cache's keys under `gen_id` (32 lowercase hex) and starts collection unless `LARP_SHADER_CACHE_GC=0`; only the first binding counts.
    pub fn bind_generation(&self, gen_id: &str) {
        if !self.bind_journal(gen_id)
            || std::env::var_os("LARP_SHADER_CACHE_GC").is_some_and(|v| v == "0")
        {
            return;
        }
        let (root, id) = (self.root.clone(), gen_id.to_owned());
        let spawned = std::thread::Builder::new()
            .name("larp-cache-gc".into())
            .spawn(move || collect(&root, SystemTime::now(), &id));
        if let Err(e) = spawned {
            tracing::debug!(error = %e, "cache: collection thread did not start");
        }
    }

    /// Loads the journal of `gen_id`, returning whether this call is the one that bound it.
    fn bind_journal(&self, gen_id: &str) -> bool {
        if self.journal.get().is_some() {
            return false;
        }
        if !is_hex_len(gen_id, 32) {
            static WARNED: AtomicBool = AtomicBool::new(false);
            if !WARNED.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    gen_id,
                    "cache: invalid generation id, journal and collection off"
                );
            }
            return false;
        }
        let mut bound = false;
        self.journal.get_or_init(|| {
            bound = true;
            Journal::load(&self.root, gen_id.to_owned())
        });
        bound
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Returns the cached output for `input`, converting it first if needed.
    pub fn get_or_convert(&self, converter: &dyn Converter, input: &[u8]) -> Result<PathBuf> {
        let key = CacheKey::new(converter, input);
        self.get_or_fill(&key, converter.id(), converter.version(), || {
            converter.convert(input)
        })
    }

    /// Like [`Self::get_or_convert`] for an input given as parts, keyed as their concatenation.
    pub fn get_or_convert_parts<F>(
        &self,
        id: &str,
        version: u32,
        parts: &[&[u8]],
        convert: F,
    ) -> Result<PathBuf>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        let key = CacheKey::of_parts(id, version, parts);
        self.get_or_fill(&key, id, version, convert)
    }

    /// Marks the bound generation's key journal complete, letting collection drop entries it never used.
    pub fn mark_generation_complete(&self) {
        if let Some(journal) = self.journal.get() {
            journal.complete();
        }
    }

    fn get_or_fill(
        &self,
        key: &CacheKey,
        id: &str,
        version: u32,
        convert: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<PathBuf> {
        let path = self.fill(key, id, version, convert)?;
        if let Some(journal) = self.journal.get() {
            journal.record(key.0.as_bytes());
        }
        Ok(path)
    }

    fn fill(
        &self,
        key: &CacheKey,
        id: &str,
        version: u32,
        convert: impl FnOnce() -> Result<Vec<u8>>,
    ) -> Result<PathBuf> {
        let looking = larp_tracy::zone!("cache: look up");
        let path = self.path_for(key);
        let found = path.is_file();
        drop(looking);
        if found {
            tracing::trace!(converter = id, key = %key.to_hex(), "cache: hit");
            return Ok(path);
        }
        // Skip the registry on hits; coalesce only concurrent misses for this path.
        let flight = Flight::new(&path);
        let _guard = flight.lock().lock().unwrap_or_else(|e| e.into_inner());
        if path.is_file() {
            return Ok(path.clone());
        }
        let output = convert().with_context(|| format!("converter {id} v{version}"))?;
        let _zone = larp_tracy::zone!("cache: write");
        let dir = path.parent().expect("hashed path has a parent");
        std::fs::create_dir_all(dir)?;
        // Write-then-rename so readers never see partial output.
        let tmp = tempfile_in(dir);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let written = file.write_all(&output);
        drop(file);
        let published = written.and_then(|()| std::fs::rename(&tmp, &path));
        if published.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        published?;
        Ok(path.clone())
    }
}

type FlightMap = HashMap<PathBuf, Arc<Mutex<()>>>;

fn flights() -> &'static Mutex<FlightMap> {
    static FLIGHTS: OnceLock<Mutex<FlightMap>> = OnceLock::new();
    FLIGHTS.get_or_init(Mutex::default)
}

struct Flight<'a> {
    path: &'a Path,
    lock: Option<Arc<Mutex<()>>>,
}

impl<'a> Flight<'a> {
    fn new(path: &'a Path) -> Self {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        let lock = match active.get(path) {
            Some(lock) => Arc::clone(lock),
            None => Arc::clone(active.entry(path.to_path_buf()).or_default()),
        };
        Self {
            path,
            lock: Some(lock),
        }
    }

    fn lock(&self) -> &Mutex<()> {
        self.lock.as_deref().expect("live flight")
    }
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        let mut active = flights().lock().unwrap_or_else(|e| e.into_inner());
        // Release our Arc under the registry lock, otherwise two departing callers
        // could both see a remaining caller and neither remove the entry.
        drop(self.lock.take());
        if active
            .get(self.path)
            .is_some_and(|lock| Arc::strong_count(lock) == 1)
        {
            active.remove(self.path);
        }
    }
}

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

const JOURNAL_DIR: &str = ".journal";
const JOURNAL_HEADER: &[u8] = b"#larp-cache-journal v1\n";
const JOURNAL_FLUSH_EVERY: usize = 1024;
const GC_LOCK: &str = ".gc.lock";
const GC_STAMP: &str = ".gc-stamp";
const GC_LOCK_STALE: Duration = Duration::from_secs(3600);
const GC_MIN_AGE: Duration = Duration::from_secs(24 * 3600);

/// Names this build: its path, size and modification time.
fn exe_id() -> std::io::Result<String> {
    let exe = std::env::current_exe()?;
    let meta = exe.metadata()?;
    let mtime = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map_err(std::io::Error::other)?;
    let mut h = blake3::Hasher::new();
    h.update(exe.as_os_str().as_encoded_bytes());
    h.update(&meta.len().to_le_bytes());
    h.update(&mtime.as_nanos().to_le_bytes());
    Ok(h.finalize().to_hex()[..32].to_owned())
}

/// The keys one executable has used, appended to `<dir>/<id>.keys`.
struct Journal {
    dir: PathBuf,
    id: String,
    state: Mutex<JournalState>,
}

struct JournalState {
    seen: HashSet<[u8; 32]>,
    writer: Option<BufWriter<File>>,
    pending: usize,
    intact: bool,
}

impl std::fmt::Debug for Journal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Journal")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

impl Journal {
    fn load(root: &Path, id: String) -> Self {
        let dir = root.join(JOURNAL_DIR);
        let seen = read_keys(&dir.join(format!("{id}.keys"))).unwrap_or_default();
        let state = JournalState {
            seen,
            writer: None,
            pending: 0,
            intact: true,
        };
        Journal {
            dir,
            id,
            state: Mutex::new(state),
        }
    }

    fn path(&self, ext: &str) -> PathBuf {
        self.dir.join(format!("{}.{ext}", self.id))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, JournalState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn record(&self, key: &[u8; 32]) {
        let mut state = self.lock();
        if !state.seen.insert(*key) {
            return;
        }
        let mut line = [b'\n'; 65];
        line[..64].copy_from_slice(blake3::Hash::from_bytes(*key).to_hex().as_bytes());
        if let Err(e) = state.append(&line, &self.path("keys")) {
            state.writer = None;
            if std::mem::replace(&mut state.intact, false) {
                tracing::debug!(error = %e, "cache: journal write failed, this generation stays incomplete");
            }
        }
    }

    fn complete(&self) {
        let mut state = self.lock();
        state.pending = 0;
        if let Some(Err(e)) = state.writer.as_mut().map(|w| w.flush()) {
            state.writer = None;
            state.intact = false;
            tracing::debug!(error = %e, "cache: journal flush failed, this generation stays incomplete");
        }
        if !state.intact {
            return;
        }
        let done = std::fs::create_dir_all(&self.dir)
            .and_then(|()| touch(&self.path("done"), SystemTime::now()));
        if let Err(e) = done {
            tracing::debug!(error = %e, "cache: cannot mark the journal complete");
        }
    }
}

impl JournalState {
    fn append(&mut self, line: &[u8], path: &Path) -> std::io::Result<()> {
        let writer = match self.writer.take() {
            Some(writer) => writer,
            None => open_journal(path)?,
        };
        let writer = self.writer.insert(writer);
        writer.write_all(line)?;
        self.pending += 1;
        if self.pending >= JOURNAL_FLUSH_EVERY {
            self.pending = 0;
            writer.flush()?;
        }
        Ok(())
    }
}

fn open_journal(path: &Path) -> std::io::Result<BufWriter<File>> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)?;
    if file.metadata()?.len() == 0 {
        file.write_all(JOURNAL_HEADER)?;
    } else {
        let mut last = [0u8];
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
        // A torn tail must not swallow the next key.
        if last != *b"\n" {
            file.write_all(b"\n")?;
        }
    }
    Ok(BufWriter::new(file))
}

fn read_keys(path: &Path) -> std::io::Result<HashSet<[u8; 32]>> {
    let bytes = std::fs::read(path)?;
    Ok(bytes.split(|&b| b == b'\n').filter_map(parse_key).collect())
}

fn parse_key(hex: &[u8]) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let mut key = [0u8; 32];
    for (byte, pair) in key.iter_mut().zip(hex.chunks_exact(2)) {
        *byte = (hex_digit(pair[0])? << 4) | hex_digit(pair[1])?;
    }
    Some(key)
}

fn hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    }
}

fn is_hex_len(name: &str, len: usize) -> bool {
    name.len() == len && name.bytes().all(|c| hex_digit(c).is_some())
}

/// Matches [`tempfile_in`]'s `.tmp-<pid>-<n>`.
fn is_temp_name(name: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    name.strip_prefix(".tmp-")
        .and_then(|rest| rest.split_once('-'))
        .is_some_and(|(pid, n)| digits(pid) && digits(n))
}

fn touch(path: &Path, at: SystemTime) -> std::io::Result<()> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?
        .set_modified(at)
}

fn older(time: SystemTime, now: SystemTime, limit: Duration) -> bool {
    now.duration_since(time).is_ok_and(|age| age > limit)
}

fn modified_before(meta: &std::fs::Metadata, now: SystemTime, limit: Duration) -> bool {
    meta.modified().is_ok_and(|time| older(time, now, limit))
}

/// Holds `.gc.lock` until dropped.
struct GcLock(PathBuf);

impl GcLock {
    fn acquire(root: &Path, now: SystemTime) -> Option<Self> {
        let path = root.join(GC_LOCK);
        let create = || OpenOptions::new().write(true).create_new(true).open(&path);
        match create() {
            Ok(_) => return Some(GcLock(path)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(_) => return None,
        }
        let stale =
            std::fs::symlink_metadata(&path).is_ok_and(|m| modified_before(&m, now, GC_LOCK_STALE));
        if !stale {
            return None;
        }
        let _ = std::fs::remove_file(&path);
        create().ok().map(|_| GcLock(path))
    }
}

impl Drop for GcLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[derive(Debug)]
struct GcStats {
    files_deleted: u64,
    bytes_deleted: u64,
    generations_kept: usize,
    elapsed_ms: u64,
}

impl GcStats {
    fn remove_if_old(&mut self, path: &Path, now: SystemTime) {
        let Ok(meta) = std::fs::symlink_metadata(path) else {
            return;
        };
        if meta.is_file()
            && modified_before(&meta, now, GC_MIN_AGE)
            && std::fs::remove_file(path).is_ok()
        {
            self.files_deleted += 1;
            self.bytes_deleted += meta.len();
        }
    }
}

/// Modification times of one journal's `.keys` and `.done`, if present.
#[derive(Default)]
struct Generation {
    keys: Option<SystemTime>,
    done: Option<SystemTime>,
}

fn generations(journals: &Path, exe_id: &str, now: SystemTime) -> HashMap<String, Generation> {
    let mut found: HashMap<String, Generation> = HashMap::new();
    for entry in std::fs::read_dir(journals).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some((id, ext)) = name.to_str().and_then(|n| n.rsplit_once('.')) else {
            continue;
        };
        if !(ext == "keys" || ext == "done") || !(is_hex_len(id, 32) || id == exe_id) {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(entry.path()) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        // An unknown time counts as recent, which keeps the journal.
        let time = Some(meta.modified().unwrap_or(now));
        let generation = found.entry(id.to_owned()).or_default();
        if ext == "keys" {
            generation.keys = time;
        } else {
            generation.done = time;
        }
    }
    found
}

/// Deletes entries older than a day that neither this build, the newest other complete build, nor any build active within a day has used.
fn collect(root: &Path, now: SystemTime, exe_id: &str) -> Option<GcStats> {
    let started = Instant::now();
    let _lock = GcLock::acquire(root, now)?;
    let stamp = root.join(GC_STAMP);
    if std::fs::metadata(&stamp).is_ok_and(|m| !modified_before(&m, now, GC_MIN_AGE)) {
        return None;
    }
    let journals = root.join(JOURNAL_DIR);
    if !journals.join(format!("{exe_id}.done")).is_file() {
        return None;
    }
    let generations = generations(&journals, exe_id, now);
    let newest_other = generations
        .iter()
        .filter(|(id, g)| id.as_str() != exe_id && g.keys.is_some())
        .filter_map(|(id, g)| Some((g.done?, id.as_str())))
        .max()
        .map(|(_, id)| id);
    let mut kept_ids: HashSet<&str> = generations
        .iter()
        .filter(|(_, g)| {
            g.keys
                .into_iter()
                .chain(g.done)
                .any(|t| !older(t, now, GC_MIN_AGE))
        })
        .map(|(id, _)| id.as_str())
        .collect();
    kept_ids.insert(exe_id);
    kept_ids.extend(newest_other);

    let mut kept = HashSet::new();
    for id in &kept_ids {
        match read_keys(&journals.join(format!("{id}.keys"))) {
            Ok(keys) => kept.extend(keys),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && *id != exe_id => {}
            Err(e) => {
                tracing::debug!(error = %e, journal = *id, "cache: collection skipped, a kept journal is unreadable");
                return None;
            }
        }
    }

    let mut stats = GcStats {
        files_deleted: 0,
        bytes_deleted: 0,
        generations_kept: kept_ids.len(),
        elapsed_ms: 0,
    };
    // Shard directories stay: removing one races a writer creating its temp file inside.
    for shard in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let shard_name = shard.file_name();
        let Some(prefix) = shard_name.to_str().filter(|n| is_hex_len(n, 2)) else {
            continue;
        };
        if !shard.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        for entry in std::fs::read_dir(shard.path())
            .into_iter()
            .flatten()
            .flatten()
        {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            let removable = if is_hex_len(name, 62) {
                parse_key(format!("{prefix}{name}").as_bytes())
                    .is_some_and(|key| !kept.contains(&key))
            } else {
                is_temp_name(name)
            };
            if removable {
                stats.remove_if_old(&entry.path(), now);
            }
        }
    }
    for (id, generation) in &generations {
        if kept_ids.contains(id.as_str()) {
            continue;
        }
        if generation.done.is_some() {
            stats.remove_if_old(&journals.join(format!("{id}.done")), now);
        }
        if generation.keys.is_some() {
            stats.remove_if_old(&journals.join(format!("{id}.keys")), now);
        }
    }

    if let Err(e) = touch(&stamp, now) {
        tracing::debug!(error = %e, "cache: cannot stamp the collection");
    }
    stats.elapsed_ms = started.elapsed().as_millis() as u64;
    tracing::info!(
        files = stats.files_deleted,
        bytes = stats.bytes_deleted,
        generations = stats.generations_kept,
        elapsed_ms = stats.elapsed_ms,
        "cache: collected stale entries"
    );
    Some(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Barrier, Condvar};
    use std::time::Duration;

    struct TestDir(Cache);

    impl TestDir {
        fn new() -> Self {
            let root = tempfile_in(&std::env::temp_dir());
            std::fs::create_dir(&root).unwrap();
            Self(Cache {
                root,
                journal: Arc::default(),
            })
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0.root);
        }
    }

    struct TestConverter<F>(F);

    impl<F: Fn(&[u8]) -> Result<Vec<u8>> + Send + Sync> Converter for TestConverter<F> {
        fn id(&self) -> &'static str {
            "test.cache"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, input: &[u8]) -> Result<Vec<u8>> {
            (self.0)(input)
        }
    }

    #[test]
    fn one_cold_conversion_for_concurrent_requests() {
        const WORKERS: usize = 16;
        let dir = TestDir::new();
        let cache = &dir.0;
        let start = Barrier::new(WORKERS);
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            calls.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(50));
            Ok(input.iter().rev().copied().collect())
        });
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                let (start, converter) = (&start, &converter);
                scope.spawn(move || {
                    start.wait();
                    let path = cache.get_or_convert(converter, b"test").unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), b"tset");
                });
            }
        });
        let warm = cache.get_or_convert(&converter, b"test").unwrap();
        assert_eq!(std::fs::read(&warm).unwrap(), b"tset");
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(!flights().lock().unwrap().contains_key(&warm));
    }

    #[test]
    fn different_keys_can_convert_in_parallel() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let entered = (Mutex::new(0usize), Condvar::new());
        let converter = TestConverter(|input: &[u8]| {
            let (count, ready) = &entered;
            let mut count = count.lock().unwrap();
            *count += 1;
            ready.notify_all();
            let (_count, deadline) = ready
                .wait_timeout_while(count, Duration::from_secs(3), |n| *n < 2)
                .unwrap();
            assert!(!deadline.timed_out(), "independent keys were serialized");
            Ok(input.to_vec())
        });
        std::thread::scope(|scope| {
            for input in [b"one", b"two"] {
                let converter = &converter;
                scope.spawn(move || {
                    let path = cache.get_or_convert(converter, input).unwrap();
                    assert_eq!(std::fs::read(path).unwrap(), input);
                });
            }
        });
    }

    #[test]
    fn failed_conversion_can_be_retried() {
        let dir = TestDir::new();
        let calls = AtomicUsize::new(0);
        let converter = TestConverter(|input: &[u8]| {
            anyhow::ensure!(calls.fetch_add(1, Ordering::Relaxed) != 0, "first attempt");
            Ok(input.to_vec())
        });
        assert!(dir.0.get_or_convert(&converter, b"retry").is_err());
        let path = dir.0.get_or_convert(&converter, b"retry").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"retry");
        assert!(!flights().lock().unwrap().contains_key(&path));
    }

    const HOUR: Duration = Duration::from_secs(3600);
    const DAY: Duration = Duration::from_secs(24 * 3600);
    const CUR: &str = "11111111111111111111111111111111";
    const NEWEST: &str = "22222222222222222222222222222222";
    const OLDER: &str = "33333333333333333333333333333333";
    const ACTIVE: &str = "44444444444444444444444444444444";

    fn key(name: &str) -> [u8; 32] {
        *CacheKey::of_parts("test.gc", 1, &[name.as_bytes()])
            .0
            .as_bytes()
    }

    fn hex(key: &[u8; 32]) -> String {
        blake3::Hash::from_bytes(*key).to_hex().to_string()
    }

    fn entry(root: &Path, key: &[u8; 32]) -> PathBuf {
        let hex = hex(key);
        root.join(&hex[..2]).join(&hex[2..])
    }

    fn set_age(path: &Path, age: Duration, now: SystemTime) {
        File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(now - age)
            .unwrap();
    }

    fn put(path: &Path, bytes: &[u8], age: Duration, now: SystemTime) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
        set_age(path, age, now);
    }

    fn put_journal(
        root: &Path,
        id: &str,
        keys: &[[u8; 32]],
        age: Duration,
        done: Option<Duration>,
        now: SystemTime,
    ) {
        let mut text = JOURNAL_HEADER.to_vec();
        for key in keys {
            text.extend_from_slice(hex(key).as_bytes());
            text.push(b'\n');
        }
        let journals = root.join(JOURNAL_DIR);
        put(&journals.join(format!("{id}.keys")), &text, age, now);
        if let Some(done) = done {
            put(&journals.join(format!("{id}.done")), b"", done, now);
        }
    }

    fn bound(root: &Path, id: &str) -> Cache {
        let cache = Cache::open_deferred(root).unwrap();
        assert!(cache.bind_journal(id));
        cache
    }

    fn record_all(cache: &Cache, names: &[&str]) -> Vec<[u8; 32]> {
        let converter = TestConverter(|input: &[u8]| -> Result<Vec<u8>> { Ok(input.to_vec()) });
        names
            .iter()
            .map(|name| {
                cache.get_or_convert(&converter, name.as_bytes()).unwrap();
                *CacheKey::new(&converter, name.as_bytes()).0.as_bytes()
            })
            .collect()
    }

    fn age_journal(root: &Path, id: &str, age: Duration, now: SystemTime) {
        for ext in ["keys", "done"] {
            set_age(
                &root.join(JOURNAL_DIR).join(format!("{id}.{ext}")),
                age,
                now,
            );
        }
    }

    #[test]
    fn deferred_generation_preserves_keys_across_sparse_warm_runs() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let full = bound(root, CUR);
        let keys = record_all(&full, &["one", "two", "three"]);
        full.mark_generation_complete();
        drop(full);
        let orphan = entry(root, &key("orphan"));
        put(&orphan, b"entry", Duration::ZERO, SystemTime::now());

        let warm = bound(root, CUR);
        record_all(&warm, &["one"]);
        warm.mark_generation_complete();

        collect(root, SystemTime::now() + 2 * DAY, CUR).expect("collection runs");

        for k in &keys {
            assert!(entry(root, k).is_file());
        }
        assert!(!orphan.exists());
        assert_eq!(
            read_keys(&root.join(JOURNAL_DIR).join(format!("{CUR}.keys"))).unwrap(),
            keys.iter().copied().collect::<HashSet<_>>()
        );
    }

    #[test]
    fn deferred_generation_keeps_current_and_previous_full_builds() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let now = SystemTime::now();
        let mut runs = Vec::new();
        for (id, names) in [
            (OLDER, &["gone", "shared"][..]),
            (NEWEST, &["kept", "shared"]),
            (CUR, &["cur"]),
        ] {
            let cache = bound(root, id);
            runs.push(record_all(&cache, names));
            cache.mark_generation_complete();
        }
        age_journal(root, OLDER, DAY, now);

        collect(root, now + 2 * DAY, CUR).expect("collection runs");

        let (gone, shared) = (runs[0][0], runs[0][1]);
        assert!(!entry(root, &gone).exists());
        for k in [shared, runs[1][0], runs[2][0]] {
            assert!(entry(root, &k).is_file());
        }
        let journals = root.join(JOURNAL_DIR);
        for ext in ["keys", "done"] {
            assert!(!journals.join(format!("{OLDER}.{ext}")).exists());
            for id in [NEWEST, CUR] {
                assert!(journals.join(format!("{id}.{ext}")).is_file());
            }
        }
    }

    #[test]
    fn bind_generation_ignores_invalid_id() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let cache = Cache::open_deferred(root).unwrap();
        let doubled = format!("{CUR}{CUR}");
        let invalid = [
            "",
            "1111",
            "ABCDEF0123456789ABCDEF0123456789",
            &doubled,
            "../../../../../../../../../../ab",
            "1111111111111111111111111111111/",
        ];
        for id in invalid {
            cache.bind_generation(id);
            assert!(!cache.bind_journal(id), "{id}");
        }
        assert!(cache.journal.get().is_none());
        record_all(&cache, &["one"]);
        cache.mark_generation_complete();
        assert!(!root.join(JOURNAL_DIR).exists());
    }

    #[test]
    fn bind_generation_binds_once() {
        let dir = TestDir::new();
        let cache = &dir.0;
        let start = Barrier::new(8);
        let winners = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let (start, winners) = (&start, &winners);
                scope.spawn(move || {
                    start.wait();
                    if cache.bind_journal(CUR) {
                        winners.fetch_add(1, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(winners.load(Ordering::Relaxed), 1);
        assert!(!cache.bind_journal(NEWEST));
        assert!(!cache.clone().bind_journal(NEWEST));
        assert_eq!(cache.journal.get().unwrap().id, CUR);
    }

    #[test]
    fn parts_key_equals_concatenated_key() {
        let parts: [&[u8]; 4] = [b"abc", b"", b"de", b"fgh"];
        let converter = TestConverter(|_: &[u8]| -> Result<Vec<u8>> { Ok(Vec::new()) });
        let whole = CacheKey::new(&converter, &parts.concat());
        assert_eq!(CacheKey::of_parts("test.cache", 1, &parts), whole);
        assert_eq!(CacheKey::of_parts("test.cache", 1, &[b"abcdefgh"]), whole);
        assert_ne!(CacheKey::of_parts("test.cache", 2, &parts), whole);
    }

    #[test]
    fn journal_round_trips_and_ignores_torn_lines() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let (k1, k2, k3, k4) = (key("one"), key("two"), key("three"), key("four"));
        let torn = &hex(&k3)[..40];
        let mut text = JOURNAL_HEADER.to_vec();
        text.extend_from_slice(format!("{}\n", hex(&k1)).as_bytes());
        text.extend_from_slice(format!("{}\n", "z".repeat(64)).as_bytes());
        text.extend_from_slice(format!("{}\n", hex(&k2).to_uppercase()).as_bytes());
        text.extend_from_slice(torn.as_bytes());
        let path = root.join(JOURNAL_DIR).join(format!("{CUR}.keys"));
        put(&path, &text, Duration::ZERO, SystemTime::now());

        let journal = Journal::load(root, CUR.into());
        assert_eq!(journal.lock().seen, HashSet::from([k1]));
        journal.record(&k1);
        journal.record(&k4);
        journal.record(&k4);
        journal.complete();
        drop(journal);

        let written = std::fs::read_to_string(&path).unwrap();
        assert!(
            written.ends_with(&format!("{torn}\n{}\n", hex(&k4))),
            "{written}"
        );
        assert_eq!(
            Journal::load(root, CUR.into()).lock().seen,
            HashSet::from([k1, k4])
        );
        assert!(root.join(JOURNAL_DIR).join(format!("{CUR}.done")).is_file());

        let fresh = Journal::load(root, NEWEST.into());
        fresh.record(&k2);
        fresh.complete();
        let written = std::fs::read(root.join(JOURNAL_DIR).join(format!("{NEWEST}.keys"))).unwrap();
        assert_eq!(
            written,
            [JOURNAL_HEADER, format!("{}\n", hex(&k2)).as_bytes()].concat()
        );
    }

    #[test]
    fn both_entry_points_journal_hits_and_misses() {
        let dir = TestDir::new();
        let root = dir.0.root.clone();
        let converter = TestConverter(|input: &[u8]| -> Result<Vec<u8>> { Ok(input.to_vec()) });
        let first = bound(&root, CUR);
        let one = first.get_or_convert(&converter, b"one").unwrap();
        assert_eq!(first.get_or_convert(&converter, b"one").unwrap(), one);
        let two = first
            .get_or_convert_parts("test.cache", 1, &[b"tw", b"o"], || Ok(b"two".to_vec()))
            .unwrap();
        assert_eq!(first.get_or_convert(&converter, b"two").unwrap(), two);
        first.mark_generation_complete();

        let key_of = |input: &[u8]| *CacheKey::new(&converter, input).0.as_bytes();
        let lines =
            std::fs::read_to_string(root.join(JOURNAL_DIR).join(format!("{CUR}.keys"))).unwrap();
        assert_eq!(lines.lines().count(), 3, "{lines}");
        assert_eq!(
            read_keys(&root.join(JOURNAL_DIR).join(format!("{CUR}.keys"))).unwrap(),
            HashSet::from([key_of(b"one"), key_of(b"two")])
        );
        assert!(root.join(JOURNAL_DIR).join(format!("{CUR}.done")).is_file());

        let second = bound(&root, NEWEST);
        let hit = second
            .get_or_convert_parts("test.cache", 1, &[b"one"], || panic!("expected a hit"))
            .unwrap();
        assert_eq!(hit, one);
        second.mark_generation_complete();
        assert_eq!(
            read_keys(&root.join(JOURNAL_DIR).join(format!("{NEWEST}.keys"))).unwrap(),
            HashSet::from([key_of(b"one")])
        );
    }

    #[test]
    fn collect_keeps_used_generations_and_deletes_stale_entries() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let now = SystemTime::now();
        let (cur, newest, older, active, orphan, fresh) = (
            key("cur"),
            key("newest"),
            key("older"),
            key("active"),
            key("orphan"),
            key("fresh"),
        );
        put_journal(root, CUR, &[cur], 3 * DAY, Some(3 * DAY), now);
        put_journal(root, NEWEST, &[newest], 5 * DAY, Some(2 * DAY), now);
        put_journal(root, OLDER, &[older], 6 * DAY, Some(4 * DAY), now);
        put_journal(root, ACTIVE, &[active], HOUR, None, now);
        for k in [cur, newest, older, active, orphan] {
            put(&entry(root, &k), b"entry", 3 * DAY, now);
        }
        put(&entry(root, &fresh), b"entry", HOUR, now);
        let (tmp_old, tmp_fresh) = (
            root.join("ab").join(".tmp-12-3"),
            root.join("ab").join(".tmp-12-4"),
        );
        put(&tmp_old, b"tmp", 3 * DAY, now);
        put(&tmp_fresh, b"tmp", HOUR, now);

        let stats = collect(root, now, CUR).expect("collection runs");

        for k in [cur, newest, active, fresh] {
            assert!(entry(root, &k).is_file());
        }
        assert!(tmp_fresh.is_file());
        for gone in [entry(root, &older), entry(root, &orphan), tmp_old] {
            assert!(!gone.exists(), "{}", gone.display());
        }
        let journals = root.join(JOURNAL_DIR);
        assert!(!journals.join(format!("{OLDER}.keys")).exists());
        assert!(!journals.join(format!("{OLDER}.done")).exists());
        for id in [CUR, NEWEST, ACTIVE] {
            assert!(journals.join(format!("{id}.keys")).is_file());
        }
        assert!(journals.join(format!("{NEWEST}.done")).is_file());
        assert_eq!(stats.files_deleted, 5);
        assert_eq!(
            stats.bytes_deleted,
            (2 * 5 + 3 + JOURNAL_HEADER.len() + 65) as u64
        );
        assert_eq!(stats.generations_kept, 3);
        assert!(root.join(GC_STAMP).is_file());
        assert!(!root.join(GC_LOCK).exists());
    }

    #[test]
    fn collect_touches_only_known_names_and_keeps_shard_dirs() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let now = SystemTime::now();
        put_journal(root, CUR, &[], 3 * DAY, Some(3 * DAY), now);
        let tail = hex(&key("unknown"))[2..].to_owned();
        let unknown = [
            root.join("zz").join(&tail),
            root.join("abc").join(&tail),
            root.join("ab").join("notakey"),
            root.join("ab").join("sub").join(&tail),
            root.join("ab").join(tail.to_uppercase()),
            root.join("ab").join(".tmp-x-1"),
            root.join("ab").join(".tmp-12-"),
            root.join("stray.bin"),
            root.join(JOURNAL_DIR).join("notes.txt"),
            root.join(JOURNAL_DIR).join(format!("{OLDER}.txt")),
        ];
        for path in &unknown {
            put(path, b"keep", 3 * DAY, now);
        }
        std::fs::create_dir_all(root.join("cd")).unwrap();
        let orphan = entry(root, &key("orphan"));
        put(&orphan, b"entry", 3 * DAY, now);

        let stats = collect(root, now, CUR).expect("collection runs");

        assert_eq!(stats.files_deleted, 1);
        assert!(!orphan.exists());
        assert!(orphan.parent().unwrap().is_dir());
        assert!(root.join("cd").is_dir());
        assert!(root.join("ab").join("sub").is_dir());
        for path in &unknown {
            assert!(path.is_file(), "{}", path.display());
        }
    }

    #[test]
    fn collect_waits_for_the_current_generation() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let now = SystemTime::now();
        put_journal(root, CUR, &[], 3 * DAY, None, now);
        put_journal(root, NEWEST, &[], 3 * DAY, Some(3 * DAY), now);
        let orphan = entry(root, &key("orphan"));
        put(&orphan, b"entry", 3 * DAY, now);

        assert!(collect(root, now, CUR).is_none());
        assert!(orphan.is_file());
        assert!(!root.join(GC_STAMP).exists());
        assert!(!root.join(GC_LOCK).exists());
    }

    #[test]
    fn collect_respects_lock_and_stamp() {
        let dir = TestDir::new();
        let root = &dir.0.root;
        let now = SystemTime::now();
        put_journal(root, CUR, &[], 3 * DAY, Some(3 * DAY), now);
        let orphan = entry(root, &key("orphan"));
        put(&orphan, b"entry", 3 * DAY, now);
        let lock = root.join(GC_LOCK);
        put(&lock, b"", Duration::from_secs(600), now);

        assert!(
            collect(root, now, CUR).is_none(),
            "a fresh lock is held by another process"
        );
        assert!(orphan.is_file());
        assert!(lock.is_file());

        set_age(&lock, 2 * HOUR, now);
        assert!(
            collect(root, now, CUR).is_some(),
            "a stale lock is taken over"
        );
        assert!(!orphan.exists());
        assert!(!lock.exists());

        let later = entry(root, &key("later"));
        put(&later, b"entry", 3 * DAY, now);
        assert!(
            collect(root, now, CUR).is_none(),
            "a fresh stamp skips collection"
        );
        assert!(later.is_file());
        assert!(!lock.exists());

        set_age(&root.join(GC_STAMP), 2 * DAY, now);
        assert!(collect(root, now, CUR).is_some());
        assert!(!later.exists());
    }
}
