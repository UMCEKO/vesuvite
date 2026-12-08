use super::*;

use crate::dxbc::Container;
use crate::emit::by_hash;
use crate::native::HwStage;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const CORPUS: &str = "/home/umceko/.cache/larp/cache/pipelines/created-shaders.bin";
const HEADER: &str = "hash\tstage\tstatus\tus\tbytes\tblake3_16\ttotal_ops\tfnvars\tstore\tload\tselect_bool\tselect_other\tbitcast\tphi\tnocontraction\tsubgroup\twg_x\tpaired";
const NO_CONTRACTION: u32 = 42;
const EXEC_MODE_SUBGROUP_SIZE: u32 = 35;

#[derive(Default, Clone)]
struct Counts {
    total_ops: u64,
    fnvars: u64,
    store: u64,
    load: u64,
    select_bool: u64,
    select_other: u64,
    bitcast: u64,
    phi: u64,
    nocontraction: u64,
    subgroup: u32,
    wg_x: u32,
}

#[derive(Default, Clone)]
struct Row {
    hash: u64,
    stage: String,
    status: String,
    us: u64,
    bytes: u64,
    b3: String,
    c: Counts,
    paired: bool,
}

impl Row {
    fn ok(&self) -> bool {
        self.status == "ok"
    }

    fn to_tsv(&self) -> String {
        let c = &self.c;
        format!(
            "{:016x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.hash,
            self.stage,
            self.status,
            self.us,
            self.bytes,
            self.b3,
            c.total_ops,
            c.fnvars,
            c.store,
            c.load,
            c.select_bool,
            c.select_other,
            c.bitcast,
            c.phi,
            c.nocontraction,
            c.subgroup,
            c.wg_x,
            u8::from(self.paired),
        )
    }
}

fn count_module(w: &[u32]) -> Counts {
    let mut c = Counts::default();
    let mut bool_ids: Vec<u32> = Vec::new();
    let mut i = 5usize;
    while i < w.len() {
        let wc = (w[i] >> 16) as usize;
        let opc = (w[i] & 0xffff) as u16;
        if wc == 0 || i + wc > w.len() {
            break;
        }
        c.total_ops += 1;
        match opc {
            op::TYPE_BOOL if wc >= 2 => bool_ids.push(w[i + 1]),
            op::VARIABLE if wc >= 4 && w[i + 3] == storage::FUNCTION => c.fnvars += 1,
            op::STORE => c.store += 1,
            op::LOAD => c.load += 1,
            op::SELECT if wc >= 2 => {
                if bool_ids.contains(&w[i + 1]) {
                    c.select_bool += 1;
                } else {
                    c.select_other += 1;
                }
            }
            op::BITCAST => c.bitcast += 1,
            op::PHI => c.phi += 1,
            op::DECORATE if wc >= 3 && w[i + 2] == NO_CONTRACTION => c.nocontraction += 1,
            op::EXECUTION_MODE if wc >= 4 => match w[i + 2] {
                exec_mode::LOCAL_SIZE => c.wg_x = w[i + 3],
                EXEC_MODE_SUBGROUP_SIZE => c.subgroup = w[i + 3],
                _ => {}
            },
            _ => {}
        }
        i += wc;
    }
    c
}

fn sanitize(s: &str) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    flat.chars().take(200).collect()
}

fn spirv_val(bytes: &[u8]) -> Result<(), String> {
    let mut child = Command::new("/usr/bin/spirv-val")
        .args(["--target-env", "vulkan1.4"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn spirv-val: {e}"))?;
    child
        .stdin
        .take()
        .ok_or("spirv-val stdin")?
        .write_all(bytes)
        .map_err(|e| format!("write spirv-val: {e}"))?;
    let out = child.wait_with_output().map_err(|e| e.to_string())?;
    if out.status.success() {
        Ok(())
    } else {
        Err(sanitize(&String::from_utf8_lossy(&out.stderr)))
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

fn measure(rec: &[u8], wave: u32, validate: bool) -> (Row, Option<String>) {
    let mut row = Row::default();
    let Ok(cont) = Container::parse(rec) else {
        unreachable!("records are prefiltered");
    };
    row.hash = by_hash::hash(&cont);
    let t0 = Instant::now();
    let res = std::panic::catch_unwind(|| crate::emit_spirv::translate_spirv(rec));
    row.us = t0.elapsed().as_micros() as u64;
    let native = crate::emit::translated_program(&cont).ok();
    if let Some(n) = &native {
        row.stage = format!("{:?}", n.stage);
    }
    let mut val_err = None;
    match res {
        Ok(Ok(sh)) => {
            row.status = "ok".into();
            row.stage = format!("{:?}", sh.stage);
            let bytes = sh.spirv_bytes();
            row.bytes = bytes.len() as u64;
            row.b3 = blake3::hash(bytes).to_hex()[..16].to_string();
            row.c = count_module(&sh.spirv);
            if row.c.subgroup == 0 {
                row.c.subgroup = sh.required_subgroup_size.unwrap_or(0);
            }
            row.paired = wave == 32
                && sh.stage == HwStage::Cs
                && native.as_ref().is_some_and(|n| n.wave64)
                && by_hash::rule(&cont) == Some(by_hash::Rule::LanePairs)
                && sh.required_subgroup_size != Some(64);
            if validate && let Err(e) = spirv_val(bytes) {
                val_err = Some(e);
            }
        }
        Ok(Err(e)) => row.status = format!("err:{}", sanitize(&e.to_string())),
        Err(_) => row.status = "err:panic".into(),
    }
    if row.stage.is_empty() {
        row.stage = "?".into();
    }
    (row, val_err)
}

fn pct(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 * p).ceil() as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

fn totals(rows: &[Row]) -> [(&'static str, u64); 11] {
    let ok = || rows.iter().filter(|r| r.ok());
    [
        ("bytes", ok().map(|r| r.bytes).sum()),
        ("total_ops", ok().map(|r| r.c.total_ops).sum()),
        ("fnvars", ok().map(|r| r.c.fnvars).sum()),
        ("store", ok().map(|r| r.c.store).sum()),
        ("load", ok().map(|r| r.c.load).sum()),
        ("select_bool", ok().map(|r| r.c.select_bool).sum()),
        ("select_other", ok().map(|r| r.c.select_other).sum()),
        ("bitcast", ok().map(|r| r.c.bitcast).sum()),
        ("phi", ok().map(|r| r.c.phi).sum()),
        ("nocontraction", ok().map(|r| r.c.nocontraction).sum()),
        ("paired", ok().filter(|r| r.paired).count() as u64),
    ]
}

fn parse_base(path: &str) -> Vec<Row> {
    let text = std::fs::read_to_string(path).expect("read BENCH_BASE");
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    fn pick<'a>(head: &[&str], f: &[&'a str], n: &str) -> &'a str {
        head.iter()
            .position(|h| *h == n)
            .and_then(|i| f.get(i))
            .copied()
            .unwrap_or("")
    }
    let get = |f: &[&'_ str], n: &str| -> String { pick(&head, f, n).to_string() };
    let num = |f: &[&str], n: &str| pick(&head, f, n).parse::<u64>().unwrap_or(0);
    lines
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Row {
                hash: u64::from_str_radix(&get(&f, "hash"), 16).unwrap_or(0),
                stage: get(&f, "stage"),
                status: get(&f, "status"),
                us: num(&f, "us"),
                bytes: num(&f, "bytes"),
                b3: get(&f, "blake3_16"),
                c: Counts {
                    total_ops: num(&f, "total_ops"),
                    fnvars: num(&f, "fnvars"),
                    store: num(&f, "store"),
                    load: num(&f, "load"),
                    select_bool: num(&f, "select_bool"),
                    select_other: num(&f, "select_other"),
                    bitcast: num(&f, "bitcast"),
                    phi: num(&f, "phi"),
                    nocontraction: num(&f, "nocontraction"),
                    subgroup: num(&f, "subgroup") as u32,
                    wg_x: num(&f, "wg_x") as u32,
                },
                paired: num(&f, "paired") != 0,
            }
        })
        .collect()
}

fn keyed(rows: &[Row]) -> std::collections::HashMap<(u64, usize), &Row> {
    let mut seen: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    let mut out = std::collections::HashMap::new();
    for r in rows {
        let n = seen.entry(r.hash).or_default();
        out.insert((r.hash, *n), r);
        *n += 1;
    }
    out
}

fn print_diff(base_path: &str, base: &[Row], rows: &[Row]) {
    let b = keyed(base);
    let (mut same, mut changed, mut newly_err, mut newly_ok, mut missing) = (0, 0, 0, 0, 0);
    let mut regress: Vec<(u64, u64, u64)> = Vec::new();
    for ((h, n), r) in keyed(rows) {
        let Some(o) = b.get(&(h, n)) else {
            missing += 1;
            continue;
        };
        match (o.ok(), r.ok()) {
            (true, false) => newly_err += 1,
            (false, true) => newly_ok += 1,
            _ => {}
        }
        if o.status == r.status && o.b3 == r.b3 {
            same += 1;
        } else {
            changed += 1;
        }
        if o.ok() && r.ok() && r.bytes > o.bytes {
            regress.push((h, o.bytes, r.bytes));
        }
    }
    println!("== diff vs {base_path} ==");
    println!(
        "identical={same} changed={changed} newly_erroring={newly_err} newly_ok={newly_ok} not_in_base={missing}"
    );
    let (tb, tn) = (totals(base), totals(rows));
    for ((name, bv), (_, nv)) in tb.iter().zip(tn.iter()) {
        let d = *nv as i64 - *bv as i64;
        let p = if *bv == 0 { 0.0 } else { d as f64 * 100.0 / *bv as f64 };
        println!("{name:<14} base={bv} new={nv} delta={d:+} ({p:+.3}%)");
    }
    regress.sort_by_key(|&(h, o, n)| (std::cmp::Reverse(n - o), h));
    println!("== 20 largest byte regressions ==");
    for (h, o, n) in regress.iter().take(20) {
        println!("{h:016x} base_bytes={o} new_bytes={n} delta={:+}", *n as i64 - *o as i64);
    }
}

fn print_summary(rows: &[Row], wall_ms: u128, val_failures: Option<usize>) {
    let ok_n = rows.iter().filter(|r| r.ok()).count();
    let mut us: Vec<u64> = rows.iter().map(|r| r.us).collect();
    us.sort_unstable();
    let mut bytes: Vec<u64> = rows.iter().filter(|r| r.ok()).map(|r| r.bytes).collect();
    bytes.sort_unstable();
    println!("== comp3 corpus bench ==");
    println!("shaders={} ok={ok_n} err={}", rows.len(), rows.len() - ok_n);
    println!(
        "wall_ms={wall_ms} sum_translate_ms={}",
        us.iter().sum::<u64>() / 1000
    );
    println!(
        "translate_us p50={} p90={} p99={} max={}",
        pct(&us, 0.50),
        pct(&us, 0.90),
        pct(&us, 0.99),
        pct(&us, 1.0)
    );
    if let Some(v) = val_failures {
        println!("val_failures={v}");
    }
    println!(
        "bytes total={} median={} p90={} p99={} max={}",
        bytes.iter().sum::<u64>(),
        pct(&bytes, 0.50),
        pct(&bytes, 0.90),
        pct(&bytes, 0.99),
        pct(&bytes, 1.0)
    );
    let t = totals(rows);
    let ops = t[1].1.max(1) as f64;
    for (name, v) in t.iter().skip(1) {
        if *name == "paired" {
            println!("paired={v}");
        } else {
            println!("{name:<14} {v} ({:.3}% of total_ops)", *v as f64 * 100.0 / ops);
        }
    }
    let mut slow: Vec<&Row> = rows.iter().collect();
    slow.sort_by_key(|r| (std::cmp::Reverse(r.us), r.hash));
    println!("== 10 slowest ==");
    for r in slow.iter().take(10) {
        println!("{:016x} {} us={} bytes={}", r.hash, r.stage, r.us, r.bytes);
    }
}

#[test]
#[ignore]
fn comp3_corpus_bench() {
    let wave = env_usize("BENCH_WAVE").map_or(32, |w| w as u32);
    assert!(wave == 32 || wave == 64, "BENCH_WAVE must be 32 or 64");
    let jobs = env_usize("BENCH_JOBS")
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1)
        .max(1);
    let limit = env_usize("BENCH_LIMIT").unwrap_or(usize::MAX);
    let validate = std::env::var("BENCH_VAL").is_ok_and(|v| v == "1");
    let strict = std::env::var("BENCH_STRICT").is_ok_and(|v| v == "1");
    crate::emit::set_host_max_wave(wave);

    let data = std::fs::read(CORPUS).expect("read created-shaders.bin");
    assert!(data.starts_with(b"VICPSHD1"));
    let mut recs: Vec<&[u8]> = Vec::new();
    let mut off = 8usize;
    while off + 4 <= data.len() && recs.len() < limit {
        let len = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if off + len > data.len() {
            break;
        }
        let slice = &data[off..off + len];
        off += len;
        if Container::parse(slice).is_ok() {
            recs.push(slice);
        }
    }

    let next = AtomicUsize::new(0);
    let t0 = Instant::now();
    let mut out: Vec<(usize, Row, Option<String>)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..jobs)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(rec) = recs.get(i) else { break };
                        let (row, ve) = measure(rec, wave, validate);
                        mine.push((i, row, ve));
                    }
                    mine
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("bench worker"))
            .collect()
    });
    let wall_ms = t0.elapsed().as_millis();
    out.sort_by_key(|(i, _, _)| *i);

    let mut val_failures = 0usize;
    for (_, row, ve) in &out {
        if let Some(e) = ve {
            val_failures += 1;
            println!("VAL FAIL {:016x} {}: {e}", row.hash, row.stage);
        }
    }
    let rows: Vec<Row> = out.into_iter().map(|(_, r, _)| r).collect();

    if let Ok(path) = std::env::var("BENCH_OUT") {
        let mut text = String::from(HEADER);
        text.push('\n');
        for r in &rows {
            text.push_str(&r.to_tsv());
            text.push('\n');
        }
        let path = Path::new(&path);
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let tmp = path.with_extension("tsv.tmp");
        std::fs::write(&tmp, text).expect("write BENCH_OUT tmp");
        std::fs::rename(&tmp, path).expect("rename BENCH_OUT");
    }

    print_summary(&rows, wall_ms, validate.then_some(val_failures));
    if let Ok(base_path) = std::env::var("BENCH_BASE") {
        print_diff(&base_path, &parse_base(&base_path), &rows);
    }
    if strict {
        assert_eq!(val_failures, 0, "spirv-val failures");
    }
}
