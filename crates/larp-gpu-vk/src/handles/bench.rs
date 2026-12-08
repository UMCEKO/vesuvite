use std::hint::black_box;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

use super::HandleTable;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BenchHandle(u32, u32);

fn make_handle(idx: u32, generation: u32) -> BenchHandle {
    BenchHandle(idx, generation)
}

fn handle_parts(h: BenchHandle) -> (u32, u32) {
    (h.0, h.1)
}

// Mirrors the size of `VkBufferEntry` so `with` copies a realistic payload out of the record.
#[derive(Clone, Copy)]
struct Entry([u64; 11]);

struct Record {
    entry: Entry,
}

const OPS_PER_THREAD: usize = 4_000_000;

fn run<F>(threads: usize, op: F) -> f64
where
    F: Fn(usize, usize) + Send + Sync + 'static,
{
    let op = Arc::new(op);
    let barrier = Arc::new(Barrier::new(threads));
    let joins: Vec<_> = (0..threads)
        .map(|tid| {
            let op = Arc::clone(&op);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                let start = Instant::now();
                for i in 0..OPS_PER_THREAD {
                    op(tid, i);
                }
                start.elapsed().as_secs_f64()
            })
        })
        .collect();
    let worst = joins
        .into_iter()
        .map(|j| j.join().expect("bench thread"))
        .fold(0.0f64, f64::max);
    worst * 1e9 / OPS_PER_THREAD as f64
}

fn table_with(n: usize) -> (Arc<HandleTable<Arc<Record>>>, Arc<Vec<BenchHandle>>) {
    let table = Arc::new(HandleTable::new());
    let handles = (0..n)
        .map(|i| {
            table.insert(
                make_handle,
                Arc::new(Record {
                    entry: Entry([i as u64; 11]),
                }),
            )
        })
        .collect();
    (table, Arc::new(handles))
}

fn bench_case(label: &str, threads: usize, working_set: usize, use_get: bool) {
    let (table, handles) = table_with(working_set.max(1));
    let mask = handles.len() - 1;
    let ns = run(threads, move |tid, i| {
        let h = handles[(i.wrapping_mul(7).wrapping_add(tid * 13)) & mask];
        if use_get {
            black_box(table.get(h, handle_parts).map(|r| r.entry.0[0]));
        } else {
            black_box(table.with(h, handle_parts, |r| r.entry));
        }
    });
    println!(
        "handle_table {label:<4} threads={threads} working_set={working_set:<5} {ns:>8.2} ns/op"
    );
}

#[test]
#[ignore = "microbench: cargo test --release -p larp-gpu-vk --lib -- --ignored --nocapture handle_table_microbench"]
fn handle_table_microbench() {
    for &(threads, working_set) in &[(1, 1), (1, 4096), (8, 1), (8, 64), (8, 4096)] {
        bench_case("with", threads, working_set, false);
        bench_case("get", threads, working_set, true);
    }
}
