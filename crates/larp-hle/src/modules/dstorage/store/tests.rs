use super::*;

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Relaxed);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "larp-dstorage-store-{label}-{}-{stamp}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = READER.try_with(|cell| {
            if let Ok(mut reader) = cell.try_borrow_mut()
                && reader.open.as_ref().is_some_and(|(p, _)| p.starts_with(&self.0))
            {
                reader.open = None;
            }
        });
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fake_file(path: &str) -> FileId {
    let lower: Box<str> = path.to_lowercase().into();
    FileId {
        path_hash: fnv(lower.as_bytes()),
        path: lower,
        size: 123_456,
        time: 789_012,
    }
}

fn fake_key(file: &FileId, offset: u64, len: u32) -> Key {
    let req = Request {
        options: BCPACK,
        destination: std::ptr::null_mut(),
        _page_offset: 0,
        destination_size: len,
        source: std::ptr::null(),
        offset,
        source_size: len / 2,
        intermediate_size: 0,
        tag: 0,
        name: std::ptr::null(),
    };
    Key::of(file, &req)
}

fn make_entry(file: &FileId, offset: u64, payload: Vec<u8>) -> Entry {
    let key = fake_key(file, offset, payload.len() as u32);
    PENDING.fetch_add(payload.len() as u64, Relaxed);
    Entry {
        key,
        path: file.path.clone(),
        bytes: Kept(payload),
    }
}

#[test]
fn cap_parsing_saturates_without_overflow() {
    assert_eq!(parse_cap_bytes(None), DEFAULT_CAP_GB << 30);
    assert_eq!(parse_cap_bytes(Some("0")), 0);
    assert_eq!(parse_cap_bytes(Some(" 64 ")), 64 << 30);
    assert_eq!(parse_cap_bytes(Some("not-a-number")), DEFAULT_CAP_GB << 30);
    assert_eq!(parse_cap_bytes(Some("18446744073709551615")), u64::MAX);
}

#[test]
fn roundtrip_write_reload_and_read_small_and_large_entries() {
    let dir = TempDir::new("roundtrip");
    let store = Store::new(&dir.0, 64 << 20);
    let mut files = load(&store, &dir.0).expect("load new store");
    let file = fake_file("G:\\data\\textures.rpf");

    let small: Vec<u8> = (0..4096u32).map(|i| (i.wrapping_mul(31) & 0xff) as u8).collect();
    let large: Vec<u8> = (0..(WRITE_MERGE_MAX + 8192))
        .map(|i| ((i * 17 + 3) & 0xff) as u8)
        .collect();

    let e_small = make_entry(&file, 0x1000, small.clone());
    let e_large = make_entry(&file, 0x2000, large.clone());
    let mut write_buf = Vec::new();
    assert!(matches!(
        append_entry(&store, &mut files, &e_small, &mut write_buf).expect("write small"),
        WriteOutcome::Stored
    ));
    assert!(matches!(
        append_entry(&store, &mut files, &e_small, &mut write_buf).expect("dup small"),
        WriteOutcome::Duplicate
    ));
    assert!(matches!(
        append_entry(&store, &mut files, &e_large, &mut write_buf).expect("write large"),
        WriteOutcome::Stored
    ));

    let w_small = Wanted { key: e_small.key, file: &file };
    let w_large = Wanted { key: e_large.key, file: &file };
    assert_eq!(w_small.get_from(&store).expect("hit small").bytes(), small.as_slice());
    assert_eq!(w_large.get_from(&store).expect("hit large").bytes(), large.as_slice());

    // Append torn trailing bytes to both files and verify reload truncates cleanly.
    write_all_at(&files.index, &[0xAB; 13], files.index_end).expect("torn index");
    write_all_at(&files.data, &[0xCD; 77], files.data_end).expect("unindexed data");
    let expected_index_end = files.index_end;
    let expected_data_end = files.data_end;
    drop(files);
    READER.with(|c| c.borrow_mut().open = None);

    let reloaded = Store::new(&dir.0, 64 << 20);
    let reloaded_files = load(&reloaded, &dir.0).expect("reload store");
    assert_eq!(reloaded_files.index_end, expected_index_end);
    assert_eq!(reloaded_files.data_end, expected_data_end);
    assert_eq!(w_small.get_from(&reloaded).expect("reloaded small").bytes(), small.as_slice());
    assert_eq!(w_large.get_from(&reloaded).expect("reloaded large").bytes(), large.as_slice());
}

#[test]
fn reader_scratch_buffer_reused_and_outlier_not_retained() {
    let dir = TempDir::new("scratch");
    let store = Store::new(&dir.0, 64 << 20);
    let mut files = load(&store, &dir.0).expect("load store");
    let file = fake_file("G:\\data\\mips.rpf");

    let normal = vec![0x5Au8; 256 << 10];
    let outlier = vec![0xA5u8; SCRATCH_RETAIN_CAP + 4096];
    let e_normal = make_entry(&file, 0x100, normal.clone());
    let e_outlier = make_entry(&file, 0x200, outlier.clone());
    let mut write_buf = Vec::new();
    append_entry(&store, &mut files, &e_normal, &mut write_buf).expect("write normal");
    append_entry(&store, &mut files, &e_outlier, &mut write_buf).expect("write outlier");

    READER.with(|c| c.borrow_mut().scratch.clear());
    READER.with(|c| c.borrow_mut().scratch.shrink_to_fit());

    let w_normal = Wanted { key: e_normal.key, file: &file };
    let first_ptr = {
        let s = w_normal.get_from(&store).expect("first read");
        assert_eq!(s.bytes(), normal.as_slice());
        s.record.as_ptr() as usize
    };
    let second_ptr = {
        let s = w_normal.get_from(&store).expect("second read");
        assert_eq!(s.bytes(), normal.as_slice());
        s.record.as_ptr() as usize
    };
    assert_eq!(first_ptr, second_ptr, "steady-state cache hits must reuse the scratch buffer");

    let w_outlier = Wanted { key: e_outlier.key, file: &file };
    {
        let s = w_outlier.get_from(&store).expect("outlier read");
        assert_eq!(s.bytes(), outlier.as_slice());
        assert!(s.record.capacity() > SCRATCH_RETAIN_CAP);
    }
    let retained_cap = READER.with(|c| c.borrow().scratch.capacity());
    assert!(
        retained_cap <= SCRATCH_RETAIN_CAP,
        "oversized buffer ({retained_cap}) must not be retained in TLS"
    );
}

#[test]
fn reader_recovers_after_transient_open_failure() {
    let dir = TempDir::new("recover");
    let store = Store::new(&dir.0, 16 << 20);
    let file = fake_file("G:\\data\\transient.rpf");
    let payload = vec![0x33u8; 4096];
    let entry = make_entry(&file, 0x400, payload.clone());
    let wanted = Wanted { key: entry.key, file: &file };

    // Before `data.bin` exists, `read` returns `NoReader` without permanently
    // poisoning the thread-local reader handle.
    let dummy_loc = Loc {
        offset: HEADER,
        path_len: file.path.len() as u32,
        len: payload.len() as u32,
        crc: zlib_rs::crc32::crc32(0, &payload),
    };
    assert!(matches!(wanted.read(&store, dummy_loc), Err(Unread::NoReader)));

    // Once the store is created, the same thread immediately succeeds.
    let mut files = load(&store, &dir.0).expect("load store");
    let mut write_buf = Vec::new();
    append_entry(&store, &mut files, &entry, &mut write_buf).expect("write entry");
    let stored = wanted.get_from(&store).expect("reader must recover and hit");
    assert_eq!(stored.bytes(), payload.as_slice());
}

#[test]
fn corrupt_record_evicted_without_affecting_other_keys() {
    let dir = TempDir::new("corrupt");
    let store = Store::new(&dir.0, 16 << 20);
    let mut files = load(&store, &dir.0).expect("load store");
    let file = fake_file("G:\\data\\crc.rpf");

    let a = vec![0x11u8; 1024];
    let b = vec![0x22u8; 1024];
    let e_a = make_entry(&file, 0x10, a);
    let e_b = make_entry(&file, 0x20, b.clone());
    let mut write_buf = Vec::new();
    append_entry(&store, &mut files, &e_a, &mut write_buf).expect("write a");
    append_entry(&store, &mut files, &e_b, &mut write_buf).expect("write b");

    // Flip one byte inside `a`'s payload.
    let loc_a = store.index.read().unwrap()[&e_a.key];
    let payload_at = loc_a.offset + (RECORD_HEAD + loc_a.path_len as usize) as u64;
    write_all_at(&files.data, &[0xFF], payload_at).expect("corrupt a");

    let w_a = Wanted { key: e_a.key, file: &file };
    let w_b = Wanted { key: e_b.key, file: &file };
    assert!(w_a.get_from(&store).is_none());
    assert!(!store.index.read().unwrap().contains_key(&e_a.key));
    assert_eq!(w_b.get_from(&store).expect("b intact").bytes(), b.as_slice());
}

#[test]
fn streaming_index_load_spans_multiple_chunks() {
    let dir = TempDir::new("chunks");
    let count = INDEX_CHUNK_RECORDS + 37;
    let store = Store::new(&dir.0, 64 << 20);
    let mut files = load(&store, &dir.0).expect("load store");
    let file = fake_file("G:\\data\\many.rpf");
    let mut write_buf = Vec::new();
    let mut keys = Vec::with_capacity(count);
    for i in 0..count {
        let payload = vec![(i & 0xff) as u8; 64];
        let entry = make_entry(&file, (i as u64) * 64, payload);
        keys.push(entry.key);
        append_entry(&store, &mut files, &entry, &mut write_buf).expect("write");
    }
    drop(files);
    READER.with(|c| c.borrow_mut().open = None);

    let reloaded = Store::new(&dir.0, 64 << 20);
    let _files = load(&reloaded, &dir.0).expect("reload store");
    assert_eq!(reloaded.index.read().unwrap().len(), count);
    for &idx in &[0, INDEX_CHUNK_RECORDS - 1, INDEX_CHUNK_RECORDS, count - 1] {
        let w = Wanted { key: keys[idx], file: &file };
        let got = w.get_from(&reloaded).expect("entry present");
        assert_eq!(got.bytes(), vec![(idx & 0xff) as u8; 64].as_slice());
    }
}

#[test]
#[ignore = "benchmark"]
fn benchmark_read_and_write_throughput() {
    use std::time::Instant;

    let dir = TempDir::new("bench");
    let store = Store::new(&dir.0, 256 << 20);
    let mut files = load(&store, &dir.0).expect("load store");
    let file = fake_file("G:\\data\\bench.rpf");

    // 1. Read benchmark: 512 KiB entry, 1,000 hits (512 MiB total).
    let payload_len = 512 << 10;
    let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 73 + 11) & 0xff) as u8).collect();
    let entry = make_entry(&file, 0x1000, payload);
    let mut write_buf = Vec::new();
    append_entry(&store, &mut files, &entry, &mut write_buf).expect("seed");
    let loc = store.index.read().unwrap()[&entry.key];
    let wanted = Wanted { key: entry.key, file: &file };
    let iters = 1000usize;

    // Baseline read (old implementation: fresh `vec![0u8; need]` every hit).
    let mut reader_opts = OpenOptions::new();
    reader_opts.read(true);
    crate::os::fs::open_shared(&mut reader_opts, true, true);
    let reader_file = reader_opts.open(&store.data).expect("open data");
    let start = RECORD_HEAD + loc.path_len as usize;
    let need = loc.record_len() as usize;
    let t0 = Instant::now();
    let mut sink = 0u64;
    for _ in 0..iters {
        let mut record = vec![0u8; need];
        read_all_at(&reader_file, &mut record, loc.offset).unwrap();
        assert_eq!(zlib_rs::crc32::crc32(0, &record[start..]), loc.crc);
        sink = sink.wrapping_add(u64::from(record[start]));
    }
    let old_read = t0.elapsed();

    // Optimized read (reused thread-local scratch buffer).
    let _ = wanted.get_from(&store).expect("warmup");
    let t1 = Instant::now();
    for _ in 0..iters {
        let s = wanted.get_from(&store).expect("hit");
        sink = sink.wrapping_add(u64::from(s.bytes()[0]));
    }
    let new_read = t1.elapsed();

    // 1b. Concurrent read benchmark: 8 worker threads x 250 hits x 512 KiB (1000 MiB total).
    let threads = 8usize;
    let per_thread = 250usize;
    let t_mt_old = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let mut opts = OpenOptions::new();
                opts.read(true);
                crate::os::fs::open_shared(&mut opts, true, true);
                let f = opts.open(&store.data).expect("open data");
                let mut local = 0u64;
                for _ in 0..per_thread {
                    let mut record = vec![0u8; need];
                    read_all_at(&f, &mut record, loc.offset).unwrap();
                    assert_eq!(zlib_rs::crc32::crc32(0, &record[start..]), loc.crc);
                    local = local.wrapping_add(u64::from(record[start]));
                }
                std::hint::black_box(local);
            });
        }
    });
    let old_mt_read = t_mt_old.elapsed();

    let t_mt_new = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let w = Wanted { key: entry.key, file: &file };
                let mut local = 0u64;
                for _ in 0..per_thread {
                    let st = w.get_from(&store).expect("hit");
                    local = local.wrapping_add(u64::from(st.bytes()[0]));
                }
                std::hint::black_box(local);
            });
        }
    });
    let new_mt_read = t_mt_new.elapsed();

    // 2. Fair write benchmark (including index insert in both): 500 x 64 KiB + 1000 x 4 KiB.
    let run_write_bench = |label: &str, count: usize, bytes_len: usize| {
        let chunk = vec![0x42u8; bytes_len];
        let dir_old = TempDir::new(&format!("bench-old-{label}"));
        let store_old = Store::new(&dir_old.0, 256 << 20);
        let mut files_old = load(&store_old, &dir_old.0).expect("load old");
        let mut old_index: HashMap<u64, Loc> = HashMap::new();
        let t2 = Instant::now();
        for i in 0..count {
            let key = fake_key(&file, (i as u64 + 1) * 0x10000, chunk.len() as u32);
            let h = fnv(&key.0);
            let loc = Loc {
                offset: files_old.data_end,
                path_len: file.path.len() as u32,
                len: chunk.len() as u32,
                crc: zlib_rs::crc32::crc32(0, &chunk),
            };
            let mut head = Vec::with_capacity(RECORD_HEAD + file.path.len());
            head.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
            head.extend_from_slice(&loc.path_len.to_le_bytes());
            head.extend_from_slice(&key.0);
            head.extend_from_slice(file.path.as_bytes());
            let mut rec = Vec::with_capacity(INDEX_RECORD);
            rec.extend_from_slice(&key.0);
            rec.extend_from_slice(&loc.offset.to_le_bytes());
            for w in [loc.path_len, loc.len, loc.crc] {
                rec.extend_from_slice(&w.to_le_bytes());
            }
            rec.extend_from_slice(&zlib_rs::crc32::crc32(0, &rec).to_le_bytes());
            write_all_at(&files_old.data, &head, loc.offset).unwrap();
            write_all_at(&files_old.data, &chunk, loc.offset + head.len() as u64).unwrap();
            write_all_at(&files_old.index, &rec, files_old.index_end).unwrap();
            files_old.data_end += loc.record_len();
            files_old.index_end += INDEX_RECORD as u64;
            old_index.insert(h, loc);
        }
        let old_write = t2.elapsed();

        let dir_new = TempDir::new(&format!("bench-new-{label}"));
        let store_new = Store::new(&dir_new.0, 256 << 20);
        let mut files_new = load(&store_new, &dir_new.0).expect("load new");
        let entries_new: Vec<Entry> = (0..count)
            .map(|i| make_entry(&file, (i as u64 + 1) * 0x10000, chunk.clone()))
            .collect();
        let mut wbuf = Vec::new();
        let t3 = Instant::now();
        for e in &entries_new {
            append_entry(&store_new, &mut files_new, e, &mut wbuf).unwrap();
        }
        let new_write = t3.elapsed();
        let mb = (count * bytes_len) as f64 / (1024.0 * 1024.0);
        eprintln!(
            "write {label} ({mb:.1} MiB): old={:.2} ms ({:.0} MiB/s) -> new={:.2} ms ({:.0} MiB/s), speedup={:.2}x",
            old_write.as_secs_f64() * 1e3,
            mb / old_write.as_secs_f64(),
            new_write.as_secs_f64() * 1e3,
            mb / new_write.as_secs_f64(),
            old_write.as_secs_f64() / new_write.as_secs_f64(),
        );
    };

    let read_mb = (iters * payload_len) as f64 / (1024.0 * 1024.0);
    let mt_read_mb = (threads * per_thread * payload_len) as f64 / (1024.0 * 1024.0);
    eprintln!(
        "sink={sink}\n\
         read 1T ({read_mb:.0} MiB): old={:.2} ms ({:.0} MiB/s) -> new={:.2} ms ({:.0} MiB/s), speedup={:.2}x\n\
         read 8T ({mt_read_mb:.0} MiB): old={:.2} ms ({:.0} MiB/s) -> new={:.2} ms ({:.0} MiB/s), speedup={:.2}x",
        old_read.as_secs_f64() * 1e3,
        read_mb / old_read.as_secs_f64(),
        new_read.as_secs_f64() * 1e3,
        read_mb / new_read.as_secs_f64(),
        old_read.as_secs_f64() / new_read.as_secs_f64(),
        old_mt_read.as_secs_f64() * 1e3,
        mt_read_mb / old_mt_read.as_secs_f64(),
        new_mt_read.as_secs_f64() * 1e3,
        mt_read_mb / new_mt_read.as_secs_f64(),
        old_mt_read.as_secs_f64() / new_mt_read.as_secs_f64(),
    );
    run_write_bench("4K", 1000, 4 << 10);
    run_write_bench("64K", 500, 64 << 10);
}
